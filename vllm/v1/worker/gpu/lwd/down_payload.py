# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import NamedTuple, cast

import numpy as np
import torch

from vllm.config.lwd import LwdConnectionId
from vllm.v1.worker.gpu.lwd.pinned_staging import LwdPinnedStaging
from vllm.v1.worker.gpu.lwd.token_rank import LwdTokenRankEncoder


class LwdDownGrammar(NamedTuple):
    bitmask: torch.Tensor
    req_ids: tuple[str, ...]
    mask_stride: int


class LwdDownBatch(NamedTuple):
    sample_hidden_states: torch.Tensor
    logits: torch.Tensor
    sampled_token_ids: torch.Tensor
    req_ids: list[str]
    valid_rows: np.ndarray
    num_draft_tokens_per_req: np.ndarray | None = None
    num_sampled_tokens: torch.Tensor | None = None
    grammar: LwdDownGrammar | None = None
    connection: LwdConnectionId = LwdConnectionId(0, 0, 0)


class LwdDownPayload(NamedTuple):
    hidden: torch.Tensor
    meta_dev: torch.Tensor
    seg_lens_host: list[int] | None
    ready_event: torch.cuda.Event
    req_ids: list[str]
    connection: LwdConnectionId = LwdConnectionId(0, 0, 0)


class LwdDownSelection(NamedTuple):
    hidden_packet: torch.Tensor
    ranks: list[torch.Tensor]
    counts_dev: torch.Tensor | None
    seg_lens_host: list[int] | None


class LwdDownSpecIndices(NamedTuple):
    data: np.ndarray | torch.Tensor
    n_rows: int
    valid_lens: np.ndarray


@dataclass
class LwdDownPayloadBuilder:
    device: torch.device

    def __post_init__(self) -> None:
        self._rank_encoder = LwdTokenRankEncoder()
        self._index_staging = LwdPinnedStaging(
            dtype=torch.int64,
            min_capacity=1024,
            device=self.device,
        )

    def build(self, batch: LwdDownBatch) -> LwdDownPayload | None:
        payloads = self.build_many([batch])
        return payloads[0] if payloads else None

    def build_many(self, batches: list[LwdDownBatch]) -> list[LwdDownPayload]:
        prepared_batches: list[tuple[LwdDownBatch, np.ndarray]] = []
        spec_indices: dict[int, LwdDownSpecIndices] = {}
        for batch in batches:
            sampled = batch.sampled_token_ids
            if sampled.dim() != 2:
                continue
            if batch.num_sampled_tokens is not None:
                positions = torch.arange(sampled.shape[1], device=sampled.device)
                sampled = sampled.masked_fill(
                    positions.unsqueeze(0) >= batch.num_sampled_tokens.unsqueeze(1), -1
                )
                batch = batch._replace(sampled_token_ids=sampled)
            valid = batch.valid_rows[: len(batch.req_ids)].astype(bool)
            batch_index = len(prepared_batches)
            prepared_batches.append((batch, valid))
            if batch.num_draft_tokens_per_req is not None:
                indices = self._prepare_spec_indices(batch, valid)
                if indices is not None:
                    spec_indices[batch_index] = indices

        if spec_indices:
            self._stage_spec_indices(spec_indices)

        ready_event = torch.cuda.Event()
        payloads = []
        for batch_index, (batch, valid) in enumerate(prepared_batches):
            if batch.num_draft_tokens_per_req is None:
                selection = self._pack_plain_rows(batch, valid)
            else:
                indices = spec_indices.get(batch_index)
                if indices is None:
                    continue
                selection = self._pack_spec_rows(batch, indices)
            if selection is not None:
                payloads.append(
                    self._build_payload(batch, valid, selection, ready_event)
                )
        if payloads:
            ready_event.record()
        return payloads

    def _build_payload(
        self,
        batch: LwdDownBatch,
        valid: np.ndarray,
        selection: LwdDownSelection,
        ready_event: torch.cuda.Event,
    ) -> LwdDownPayload:
        hidden_packet, ranks_list, counts_dev, seg_lens_host = selection
        if seg_lens_host is not None:
            assert counts_dev is not None
            meta_dev = torch.cat(ranks_list + [counts_dev])
        else:
            n_req = int(valid.sum())
            counts_dev = torch.ones(n_req, dtype=torch.int32, device=self.device)
            meta_dev = torch.cat(ranks_list + [counts_dev, counts_dev])
        req_ids = [req_id for req_id, keep in zip(batch.req_ids, valid) if keep]
        return LwdDownPayload(
            hidden_packet,
            meta_dev,
            seg_lens_host,
            ready_event,
            req_ids,
            batch.connection,
        )

    def _stage_spec_indices(self, spec_indices: dict[int, LwdDownSpecIndices]) -> None:
        host_indices = [
            cast(np.ndarray, indices.data) for indices in spec_indices.values()
        ]
        merged = (
            host_indices[0] if len(host_indices) == 1 else np.concatenate(host_indices)
        )
        device_data = self._index_staging.stage_to_device(merged, merged.size)
        offset = 0
        for batch_index, indices in spec_indices.items():
            size = cast(np.ndarray, indices.data).size
            spec_indices[batch_index] = indices._replace(
                data=device_data[offset : offset + size]
            )
            offset += size
        assert offset == device_data.numel()

    def _pack_plain_rows(
        self, batch: LwdDownBatch, valid: np.ndarray
    ) -> LwdDownSelection | None:
        idx = np.nonzero(valid)[0].tolist()
        if not idx:
            return None
        full_cover = bool(valid.all())
        logits = batch.logits if full_cover else batch.logits[idx]
        sampled = batch.sampled_token_ids
        sampled = sampled[:, 0] if full_cover else sampled[idx][:, 0]
        allowed = self._allowed_bitmask(
            batch,
            np.asarray(idx, dtype=np.int64),
            np.zeros(len(idx), dtype=np.int64),
        )
        ranks = [self._rank_encoder.encode(logits, sampled, allowed)]
        hidden_packet = torch.cat([batch.sample_hidden_states[i : i + 1] for i in idx])
        return LwdDownSelection(hidden_packet, ranks, None, None)

    def _allowed_bitmask(
        self,
        batch: LwdDownBatch,
        req_indices: np.ndarray | torch.Tensor,
        positions: np.ndarray | torch.Tensor,
    ) -> torch.Tensor | None:
        grammar = batch.grammar
        if grammar is None:
            return None
        grammar_indices = {
            req_id: index for index, req_id in enumerate(grammar.req_ids)
        }
        rows = np.full(req_indices.shape, -1, dtype=np.int64)
        for index, (req_index, position) in enumerate(
            zip(req_indices.tolist(), positions.tolist())
        ):
            grammar_index = grammar_indices.get(batch.req_ids[req_index])
            if grammar_index is None:
                continue
            if position >= grammar.mask_stride:
                raise ValueError("grammar position exceeds mask stride")
            rows[index] = grammar_index * grammar.mask_stride + position
        selected = np.nonzero(rows >= 0)[0]
        if selected.size == 0:
            return None
        allowed = torch.full(
            (len(rows), grammar.bitmask.shape[1]),
            -1,
            dtype=grammar.bitmask.dtype,
            device=grammar.bitmask.device,
        )
        destination = self._index_staging.stage_to_device(selected, selected.size)
        source = self._index_staging.stage_to_device(rows[selected], selected.size)
        allowed.index_copy_(0, destination, grammar.bitmask.index_select(0, source))
        return allowed

    def _prepare_spec_indices(
        self, batch: LwdDownBatch, valid: np.ndarray
    ) -> LwdDownSpecIndices | None:
        assert batch.num_draft_tokens_per_req is not None
        seg_lens_np = batch.num_draft_tokens_per_req.astype(np.int32) + 1
        seg_starts = np.cumsum(seg_lens_np) - seg_lens_np
        total_rows = batch.sample_hidden_states.shape[0]
        rows_per_req = np.minimum(seg_lens_np, np.maximum(total_rows - seg_starts, 0))
        valid_indices = np.nonzero(valid & (rows_per_req >= 1))[0].astype(np.int64)
        if valid_indices.size == 0:
            return None
        valid_lens = rows_per_req[valid_indices].astype(np.int64)
        starts = seg_starts[valid_indices].astype(np.int64)
        n_rows = int(valid_lens.sum())
        req_idx_np = np.repeat(valid_indices, valid_lens)
        pos_idx_np = np.arange(n_rows, dtype=np.int64) - np.repeat(
            np.cumsum(valid_lens) - valid_lens, valid_lens
        )
        row_sel_np = np.repeat(starts, valid_lens) + pos_idx_np
        indices = np.concatenate(
            [req_idx_np, pos_idx_np, row_sel_np, valid_indices, valid_lens]
        )
        return LwdDownSpecIndices(indices, n_rows, valid_lens)

    def _pack_spec_rows(
        self, batch: LwdDownBatch, indices: LwdDownSpecIndices
    ) -> LwdDownSelection:
        buf = cast(torch.Tensor, indices.data)
        n_rows = indices.n_rows
        valid_lens = indices.valid_lens
        n_valid = valid_lens.size
        total_rows = batch.sample_hidden_states.shape[0]
        req_d, pos_d = buf[:n_rows], buf[n_rows : 2 * n_rows]
        sel_d = buf[2 * n_rows : 3 * n_rows]
        vidx_d = buf[3 * n_rows : 3 * n_rows + n_valid]
        vlen_d = buf[3 * n_rows + n_valid :]
        sampled = batch.sampled_token_ids
        sampled_rows = sampled[req_d, pos_d]
        if n_rows == total_rows:
            logits = batch.logits[:n_rows]
            hidden_packet = batch.sample_hidden_states[:n_rows]
        else:
            logits = batch.logits[sel_d]
            hidden_packet = batch.sample_hidden_states[sel_d]
        allowed = self._allowed_bitmask(batch, req_d, pos_d)
        ranks = [self._rank_encoder.encode(logits, sampled_rows, allowed)]
        counts_all = (sampled != -1).sum(dim=1)
        counts_dev = torch.minimum(counts_all[vidx_d], vlen_d).to(torch.int32)
        return LwdDownSelection(
            hidden_packet,
            ranks,
            counts_dev,
            valid_lens.tolist(),
        )
