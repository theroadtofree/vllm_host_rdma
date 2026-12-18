# LWD Cloud Prefill Context Parallelism (PCP)

LWD (layerwise disaggregated) keeps the embedding and the LM head on the edge and runs the decoder layers on the cloud. This document describes how the cloud instance runs [prefill context parallelism](model_runner_v2.md) (PCP): the decoder layers of a long prefill are computed by several PCP ranks at once, each taking a head and a tail chunk of every request's query (DualChunkSwap) over a replicated KV cache. The edge embeds the prompt token by token and has no sequence attention, so PCP applies to the cloud only.

Delivery unit D1 of the PCP/DCP feature and LWD support assessment implements this in two PRs that land in the same window: `feat/lwd-cloud-pcp` in vllm (groups, input chain, sampling guard, speculator) and in vllm-ascend (UP fan-out, hash context, host endpoint). The two repos must move together: once vllm accepts PCP, the Ascend side has to lift its hash-routing gate and fan the UP payload out to every PCP rank, and the other way round the Ascend changes do nothing while vllm still rejects PCP.

## Scope of this version

| Area | Status |
| --- | --- |
| Cloud models | DeepSeek-family text-only DSA (the hash-MoE V4 line) and the Engram V4.1 line. A multimodal model is accepted only with `--language-model-only`, which sets every per-prompt modality limit to 0. MM inputs are rejected at startup |
| Speculative decoding | standard MTP. DSpark with PCP is rejected at startup |
| Membership | static topologies. Dynamic membership with cloud PCP is rejected at startup |
| Parallel layout | PCP on the cloud DP only; PP, DCP and elastic EP stay rejected; prefix caching stays rejected (MR5) |
| Data plane | `device` and `host` transports; the edge runs without PCP |
| Runner | MRV2 (`LwdAscendCloudModelRunnerV2`) only; the V1 cloud runner keeps rejecting PCP through the platform check and its hash gate |

The PCP manager's own `validate_config` (upstream `PCPManager`, Ascend `AscendPCPManager`) still applies on top of these rules.

## Rank layout and groups

A cloud DP that runs PCP lists `tensor parallel size x prefill context parallel size` ranks, ordered as a `[pcp, tp]` grid: the TP ranks of PCP rank 0 first. That is the native rank layout (`ExternalDP x DP x PP x PCP x TP`), so the groups mean what they mean natively. The topology declares the PCP size per cloud instance; the field is device-comm only, because host comm has no topology ranks and the cloud's own launch builds its groups.

```yaml
clouds:
  - id: 0
    prefill_context_parallel_size: 2   # optional, default 1
    dp:
      - dp_idx: 0
        addr: 10.1.0.1
        ranks: [2, 3, 4, 5]            # (pcp0, tp0), (pcp0, tp1), (pcp1, tp0), (pcp1, tp1)
        ctrl_port: 5550
```

`LwdParallelGroupsSpec.from_topology` derives the groups from the grid; group creation is a world collective, and the edge process creates the cloud's groups too, which is why the grid lives in the shared topology rather than in the cloud's launch arguments.

```mermaid
flowchart LR
    subgraph Cloud["cloud DP: tp=2, pcp=2"]
        direction TB
        C20["rank 2<br/>(pcp0, tp0)"]
        C21["rank 3<br/>(pcp0, tp1)"]
        C10["rank 4<br/>(pcp1, tp0)"]
        C11["rank 5<br/>(pcp1, tp1)"]
    end
    E0["edge rank 0"] -- "UP / DOWN" --> C20
    C20 -. "PCP group [2, 4]" .- C10
    C21 -. "PCP group [3, 5]" .- C11
    C20 == "TP group [2, 3]" == C21
    C10 == "TP group [4, 5]" == C11
```

| Group | Ranks in the example | Rule |
| --- | --- | --- |
| TP | `[2, 3]`, `[4, 5]` | one row of the grid, per PCP rank |
| PCP | `[2, 4]`, `[3, 5]` | one column of the grid, per TP position; `rank_in_group` is the PCP rank |
| DP | by grid position across the DPs | unchanged: same `(pcp, tp)` position of every DP |
| Engram DP | `[2, 4]`, `[3, 5]`; the same positions of the co-located DPs join | new: the DP replicas and PCP ranks of one TP position on one host, which map one host table |
| EP, MC2 | every rank of the instance | unchanged: experts sharded over dp x pcp x tp |
| UP, DOWN | `[0, 2]` | the first rank of each side (`cloud_leader_rank`), the `(PCP 0, TP 0)` rank |

An instance that leaves `prefill_context_parallel_size` at 1 keeps the groups it had: the PCP groups are singletons and the TP group is the whole allocation. The field is left out of the topology digest when it is 1, so a topology written before the field existed keeps its digest.

The endpoint is the DP's leader rank whatever the edge id. It used to rotate over the DP's ranks by edge id, which landed connections from several edges on ranks where the V2 runner never collects the DOWN payload; with PCP the mismatch would grow from `TP != 0` to `PCP != 0 or TP != 0`, so the rotation is gone (the MR0 fix of the assessment, folded into this change). The cost is that the UP and DOWN traffic of a DP is handled by one rank.

## Configuration checks

`lwd_check_parallel_config` runs in `VllmConfig.__post_init__` on both sides, before any worker starts:

- the edge must not enable PCP: the edge embeds the prompt and has nothing to split;
- in device comm, the launched tensor parallel size must equal `ranks per DP / prefill_context_parallel_size` of the local instance;
- DCP, PP and elastic EP stay rejected as before.

The launched PCP size itself is compared to the topology in `_lwd_initialize_model_parallel`, next to the existing TP check, where only launch configs arrive. vLLM derives draft execution configs from the launch config with `replace` (the Ascend replicated draft runs with PCP=1), and those derived configs run through `__post_init__` again; comparing the PCP size there would reject the MTP draft. A cloud started without `--prefill-context-parallel-size` on a PCP topology therefore fails when its workers build the groups, with a message naming the launched size and the topology's, instead of at config parse time.

The MRV2 runner adds the scope of this version in `_validate_lwd_v2_config`: with PCP it rejects DSpark, MM inputs and dynamic membership. Dynamic membership names the early-recv endpoint by TP rank alone, which under PCP is one rank per PCP group rather than the DP's `(PCP 0, TP 0)` leader. The MM rule keys on the launch flag, not on the architecture: a multimodal model started with `--language-model-only` cannot receive an MM input, so only its text path runs, and the cloud does not load the vision tower at all (the edge owns it). G2 (`[LWD] MRV2 PCP support is deferred`) is removed by that same change. The Engram rule that used to be here (`MRV2 PCP with Engram layers is deferred`) is lifted together with the Ascend Engram inputs below: the two land together, because the vllm gate alone would let a cloud hash the wrong rows without an error.

## Input chain: plan globally, scatter prompt rows

Without PCP the cloud plans the prompt window on the batch the model runs on: `LwdCloudInputAssembler.prompt_plan` reads each request's `num_computed_tokens` and original prompt length (`prompt_len_np`) off the batch view, harvests the window rows from the host stage into a contiguous payload and copies them into `inputs_embeds` at the request's rows. The host stage (`LwdHostStager`) accounts rows of the whole prompt linearly: `consume(req, n)` advances, `_stage_one_request` fails unless `consumed == window.start`.

PCP breaks both halves of that. `PCPManager.partition_batch` rewrites the batch into rank-local rows, so `num_computed_tokens` becomes the start of this rank's chunk and `query_start_loc` counts local rows; a request appears twice on a rank (head and tail chunk); and the chunks a rank owns are anything but a prefix of the prompt.

The design keeps the host stage ignorant of PCP and moves only the mapping:

1. **Plan, harvest and consume on the global batch.** `prepare_inputs_embeds` builds the `LwdCloudBatchView` from `pcp_manager.global_batch` and stages into `global_prompt_embeds`, a buffer in global-batch rows (allocated only under PCP). `_prompt_plan`, the stage position check and the linear consume see exactly what they saw without PCP: one request, one window, prompt-row numbers.
2. **Embed the rank-local rows.** `embed_input_ids` still runs on this rank's token rows, prompt rows zeroed as before. This must stay rank-local: with the Ascend PCP x TP vocabulary sharding the embedding lookup is a collective over the PCP group in which every rank contributes its own rows at one common padded length. Embedding global rows on every rank would both break the row correspondence and violate that collective.
3. **Scatter the prompt rows.** The rank-local prompt rows are overwritten with `global_prompt_embeds.index_select(0, pcp_manager.local_gather_idx)`, masked to the rows that are prompt rows of this rank (`torch.where`). `local_gather_idx` is the index `partition_batch` gathered the token ids with, so the head and the tail chunk follow for free. Decode rows keep their local embedding; padding rows keep whatever the buffer holds, as before.

```mermaid
sequenceDiagram
    participant S as Scheduler (global SchedulerOutput)
    participant P as PCPManager
    participant M as LwdCloudModelState (this PCP rank)
    participant H as Host stage (endpoint rank)
    participant A as Model (rank-local rows)

    S->>P: global InputBatch
    P->>M: rank-local InputBatch + local_gather_idx
    M->>A: embed_input_ids(rank-local ids, prompt rows zeroed)
    M->>H: window on global rows: req, start, rows
    H-->>M: window rows (TP0 ranks over the PCP group, then each TP group)
    M->>M: global_prompt_embeds[global rows] = window rows
    M->>M: remote_inputs_embeds[prompt rows] = global_prompt_embeds[local_gather_idx]
    M->>A: inputs_embeds = remote_inputs_embeds
```

Two companions of the batch follow the same split:

- **Hash routing context (Ascend, V4).** `LwdAscendCloudInputAssembler` writes the expert ids and the prompt mask the edge routed into its step buffers as it injects the window's rows. The window is global now, so the inject writes the global buffers (`_hash_context_buffers`) and `_gather_hash_rows` gathers this rank's rows with the same `local_gather_idx` once the inject is done; the token ids come from the rank-local `input_ids`, which is what the hash layers read. `LwdCloudBatchView.pcp_layout` carries the gather index and the local row count to the assembler.
- **Engram inputs (Ascend, V4.1).** The edge's bucket indices of the window's prompt rows are written with `LwdEngramInputs.write_prompt_hashes` at the view's rows, global under PCP, and `plan_step` gathers this rank's rows with `pcp_layout` before the model reads them. Everything else the native hash gets stays in rank-local rows: the model input ids, the positions, the request offsets and the lookback window. A prompt row takes the edge's hash whatever its own history, and a decode row's history is the window plus the generated tokens, so the hash needs no row beyond the model's own; `LwdAscendCloudEngramModelState._engram_hash_batch` returns the local batch where the native state hands over the global one. Since the hash kernel indexes the window by the request's ordinal in the batch it hashes, the window holds `max_num_local_reqs` rows (two per prefill) under PCP.
- **Draft inputs (MTP).** See below.

`align_consumed` needs no change: it works on request-level `num_computed_tokens` from the scheduler output, and a cloud preemption rewind moves the global window, which is what the stage consumed.

## Sampling and the DOWN payload

`restore_for_sampling` all-gathers the hidden states back to global order on every PCP rank before `sample`, so the LWD `sample` and the DOWN builder keep their global semantics. Under PCP every PCP rank's TP0 restores the full batch, so the guard that collects the DOWN payload becomes `TP rank 0 and PCP rank 0`: the rank the executor reports (`_get_output_rank`) and the data-plane endpoint that sends. The other ranks still run the sampler and its collectives; they only skip collecting the payload, as non-TP0 ranks already did.

## Speculative decoding (MTP)

The draft's inputs are the target's prompt embeddings shifted by one row, plus the lookahead row past the window. Where those embeddings live depends on how the draft runs under PCP:

| Draft | Where | Rows it runs on | Source of the prompt embeddings |
| --- | --- | --- | --- |
| Replicated (Ascend, `AscendTargetDependentARSpeculator`) | every PCP rank runs the whole batch with logical PCP=1 | the global batch | `global_prompt_embeds` |
| Follows the target partition (upstream GPU speculators) | each PCP rank runs its own rows | rank-local rows, gathered by `prepare_draft_prefill` | overlay in global rows, then `index_select(0, local_gather_idx)` |

`LwdCloudMTPSpeculatorMixin` picks the branch from `pcp_manager.draft_prefill_batch`: a draft that follows the partition has one, a replicated draft does not. Without PCP neither exists and the path is the previous one. The prompt-embedding source is `model_state.prompt_embeds_by_batch_rows`, which is `global_prompt_embeds` when the target runs PCP and `remote_inputs_embeds` otherwise; it must not be derived from `model_state.pcp_manager`, which the Ascend replicated draft detaches while it runs.

## Ascend data plane

- **UP fan-out.** The endpoint receives the UP frame and fans it out in two hops: first to the TP0 rank of every other PCP rank over the PCP group, then each TP group from its own TP0 (`_fan_out_from_endpoint`). The order matters: the TP broadcast of a PCP slice needs the payload first. The lookahead rows take the same path. At PCP=1 and TP=1 both hops disappear, and at PCP=1 the TP broadcast is the previous one from the endpoint.
- **Host transport endpoint.** Host links terminate at one rank per cloud DP. `lwd_dp_endpoint_rank()` names it as the `(PCP 0, TP 0)` rank of the DP; "TP rank 0" alone would let every PCP slice claim the endpoint and start its own stager on the same connections.
- **Hash routing gate.** `LWD Hash routing requires DP=PCP=DCP=1` becomes `DP=DCP=1`.
- **Embedding length.** The LWD model state embeds outside the forward context; it publishes the common padded length the way the native Ascend state does (`publish_embedding_num_tokens_padded`), so a model with PCP x TP vocabulary sharding exchanges the batch's rows rather than the whole static capacity.

The prompt tail lookup of the Engram path (`LwdEmbedLookup`) replicates its digest index over the TP group and then over the PCP group when the model loads: with the PCP x TP vocabulary sharding one TP group holds only part of the vocabulary, and a rank whose index lacked the other PCP groups' shards would report their rows as missing and leave a window cell empty. The lookup itself stays on the device and enters no collective.

The Engram group of the device data plane takes the PCP ranks as well: the DP replicas and PCP ranks of one TP position that share a host map one host table, as they do natively under host comm, instead of one table per PCP rank. On the device data plane the cloud passes `--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'` whenever it runs PCP: the LWD config check runs before Ascend resolves its default, which leaves sharing off at one DP, and it rejects a launch without the flag.

## Alternatives considered

- **Translate the window into rank-local rows** (keep planning on the local batch, map global row intervals through `RankSegment`). It touches the host stage's accounting (`consumed_rows`, `skip_consumed`, rewind on preemption), which is linear by request, and the preemption rewind would have to be re-derived per chunk. The global plan leaves that protocol untouched.
- **Embed in global rows and gather.** One code path for both the target and the draft, but it breaks the PCP x TP embedding collective (above) and costs every rank the embedding of the whole batch.
- **Send each PCP rank only its chunks over UP.** Less traffic, but the UP layout would change from whole-prompt rows to per-rank segments and the host stage's linear accounting would go with it. The endpoint fans the whole window out instead; the window is one batch's prompt rows.
- **DOWN endpoint alternatives** (collect on every rank, or broadcast to the endpoint). They keep the rotation's load spreading but cost either a payload per TP rank or a broadcast per connection; the V2 runner collects on one rank, so the endpoint is that rank.

## Impact

**PCP=1 is unchanged by construction**: the PCP groups are the previous singletons, the endpoint is `ranks[0]` as the single-edge case already produced, the PCP buffers are not allocated, `prepare_inputs_embeds` takes its previous branch, the sampling guard reduces to `TP rank 0`, the speculator finds no draft batch to follow, and the Ascend fan-out is the previous single TP broadcast.

**Costs under PCP**: one more `max_num_tokens x hidden` buffer per cloud rank (`global_prompt_embeds`, PCP only) plus two small hash-context buffers and one Engram hash buffer on Ascend; a gather and a masked select of the local rows per step; on Ascend, the Engram prompt tail lookup holds the digest index of the whole vocabulary instead of one PCP group's part of it, exchanged once at load time; the UP window delivered to every PCP rank; UP and DOWN handled by one rank per DP. The host Engram table stays at one per host: the PCP ranks of a TP position share it with the DP replicas.

**Risks** (from the assessment): the mapping seams (window rows, gather index, hash context, draft overlay) fail silently as wrong numbers rather than errors, which is what the unit tests below pin and what the parity check on hardware has to confirm; host comm builds its PCP groups natively and is only covered by the endpoint and fan-out unit tests; multi-DP clouds with PCP rely on the position-built DP and EP groups.

**Verification so far**: CPU unit tests with a real `PCPManager` partition (head/tail chunks, continued prefill, a decode row and graph padding in one batch; the two Ascend fan-out hops; the host endpoint rank; the hash context gather; the Engram hash gather, rank-local hash inputs and tail lookup; the topology and group rules). Not run yet: anything that needs an NPU (HCCL broadcast over the PCP group, PCP x TP embedding exchange, MTP x PCP end to end, V4.1 with PCP end to end and its PCP=1 regression, an Engram group with PCP ranks, the PCP=1 regression on 910B/C) and multi-process runs of `_lwd_initialize_model_parallel`.

## Rollout

vllm, in this order so that every commit but the last is a no-op at PCP=1 and the feature stays unreachable until the last one:

1. topology field, `[pcp, tp]` grid, PCP groups, leader endpoint, config checks;
2. the input chain: global plan, prompt-row scatter, `local_gather_idx`, `pcp_layout`;
3. sampling guard and the MTP mixin;
4. scope checks replacing G2;
5. the PCP ranks of a TP position in the Engram group, with the shared-table requirement of the config check covering them.

vllm-ascend, in any order after the vllm input chain is agreed: the host endpoint rank, the UP fan-out, the hash gate and context gather with the embedding length publication. The Engram inputs (hash gather, rank-local hash rows, tail lookup over PCP) precede the lifting of vllm's Engram rule.
