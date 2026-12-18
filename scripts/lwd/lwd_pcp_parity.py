#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the greedy outputs of two edge-cloud deployments.

Written for the PCP on/off check of the LWD cloud: collect a run against the
edge API with the cloud started one way, restart the cloud the other way,
collect again against the same prompts, and compare the two files. The prompts
are deterministic and every request is sent alone at temperature 0, so two
runs of the same configuration differ by numeric noise only. Collect that
comparison first (collect twice without changing anything): it is the noise
floor the PCP comparison has to be read against.

The LWD edge refuses a request that asks for logprobs, because it does not
carry them to the cloud that samples. ``collect`` therefore asks for none by
default and ``compare`` then measures the generated text: where two answers
first differ and how many are identical. ``--top-k`` asks for the top-k
logprobs of every sampled token on an edge that reports them, and the
comparison adds their overlap and their mean difference.

The prompt lengths bracket the DualChunkSwap boundaries of a PCP size N,
where every prefill is cut into 2N chunks: 2N*k - 1, 2N*k and 2N*k + 1 tokens.
The tokenizer decides the real length; the API reports it and the comparison
lists it next to every prompt.

Usage:
    python scripts/lwd/lwd_pcp_parity.py collect --url http://<edge>:8000 \\
        --model <served name> --pcp-size 2 --out pcp2.json
    python scripts/lwd/lwd_pcp_parity.py compare pcp1.json pcp2.json \\
        --report parity.md

Exit codes of ``collect``: 0 every prompt was answered, 2 some were not (the
file then lists them under ``failures``). Exit codes of ``compare``: 0 the
runs agree, 1 they disagree, 2 they do not pair up.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

BASE_SENTENCE = "The quick brown fox jumps over the lazy dog. "
LONG_TARGETS = (511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049)
CHARS_PER_TOKEN = 4
# Prompts in a row that go unanswered before the rest of the set is skipped.
STOP_AFTER_FAILURES = 3
# Prompts between two progress lines; a collection can take an hour.
PROGRESS_EVERY = 100


def prompt_targets(pcp_size: int, max_prompt_tokens: int) -> list[int]:
    """Token counts around the chunk boundaries of ``pcp_size`` PCP ranks."""
    chunks = 2 * pcp_size
    targets = {1}
    for boundary in range(chunks, max(LONG_TARGETS) + 1, chunks):
        if boundary > max_prompt_tokens:
            break
        targets.update((boundary - 1, boundary, boundary + 1))
    return sorted(length for length in targets if length <= max_prompt_tokens)


def build_prompt(target_tokens: int) -> str:
    """A deterministic prompt of roughly ``target_tokens`` tokens."""
    repetitions = target_tokens * CHARS_PER_TOKEN // len(BASE_SENTENCE) + 1
    return (BASE_SENTENCE * repetitions)[: target_tokens * CHARS_PER_TOKEN]


def request_completion(
    url: str, model: str, prompt: str, max_tokens: int, top_k: int, timeout: float
) -> dict[str, Any]:
    """One greedy completion, with the top-k logprobs of every sampled token
    when ``top_k`` is positive."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 0,
    }
    if top_k:
        payload["logprobs"] = top_k
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def failure(exc: OSError) -> str:
    """Why one request failed. An HTTP error carries the server's message."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}: {exc.read()[:300].decode('utf-8', 'replace')}"
    return f"{type(exc).__name__}: {exc}"


def collect_run(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the prompt set from one deployment.

    A prompt the edge does not answer is reported at once and listed under
    ``failures`` instead of being collected, so that one failing length does
    not hide the answers of the others. After ``STOP_AFTER_FAILURES`` prompts
    in a row go unanswered the rest of the set is skipped: each of them would
    only wait for its own timeout.
    """
    if args.prompts:
        lines = Path(args.prompts).read_text(encoding="utf-8").splitlines()
        prompts = [line for line in lines if line]
    else:
        targets = prompt_targets(args.pcp_size, args.max_prompt_tokens)
        prompts = [build_prompt(target) for target in targets]
    records, failures = [], []
    streak = 0
    for index, prompt in enumerate(prompts):
        if index and index % PROGRESS_EVERY == 0:
            print(
                f"{index} of {len(prompts)} prompts done", file=sys.stderr, flush=True
            )
        try:
            response = request_completion(
                args.url, args.model, prompt, args.max_tokens, args.top_k, args.timeout
            )
        except OSError as exc:
            streak += 1
            reason = failure(exc)
            failures.append({"id": index, "error": reason})
            print(f"error: prompt {index} was not answered: {reason}", file=sys.stderr)
            if streak == STOP_AFTER_FAILURES:
                break
            continue
        streak = 0
        choice = response["choices"][0]
        record = {
            "id": index,
            "prompt_tokens": response["usage"]["prompt_tokens"],
            "text": choice["text"],
        }
        if args.top_k:
            logprobs = choice["logprobs"]
            record["tokens"] = logprobs["tokens"]
            record["top_logprobs"] = [
                sorted(
                    ((token, value) for token, value in top.items()),
                    key=lambda item: -item[1],
                )
                for top in logprobs["top_logprobs"]
            ]
        records.append(record)
    run = {
        "url": args.url,
        "model": args.model,
        "pcp_size": args.pcp_size,
        "max_tokens": args.max_tokens,
        "top_k": args.top_k,
        "prompts": records,
        "failures": failures,
        # Never sent, because the prompts before them went unanswered.
        "skipped": len(prompts) - len(records) - len(failures),
    }
    Path(args.out).write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    return run


def collect_command(args: argparse.Namespace) -> int:
    """Collect a run; a prompt that went unanswered was reported as it happened."""
    run = collect_run(args)
    print(f"collected {len(run['prompts'])} prompts into {args.out}")
    if run["skipped"]:
        print(
            f"error: {run['skipped']} prompts were not attempted after "
            f"{STOP_AFTER_FAILURES} in a row were not answered",
            file=sys.stderr,
        )
    return 2 if run["failures"] else 0


def compare_text(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Agreement of one prompt pair by the generated text alone. The compared
    length and the first divergence are counted in characters."""
    text_a, text_b = first["text"], second["text"]
    compared = min(len(text_a), len(text_b))
    divergence = next(
        (
            position
            for position in range(compared)
            if text_a[position] != text_b[position]
        ),
        None,
    )
    return {
        "id": first["id"],
        "prompt_tokens": first["prompt_tokens"],
        "compared": compared,
        "divergence": divergence,
        "topk_overlap": None,
        "logprob_delta": None,
    }


def compare_prompt(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Agreement of one prompt pair, measured up to the first differing token.

    Past a differing token the two continuations are conditioned on different
    contexts, so their logprobs are not comparable any more. Without collected
    logprobs only the text is compared.
    """
    if not first.get("top_logprobs"):
        return compare_text(first, second)
    tokens_a, tokens_b = first["tokens"], second["tokens"]
    compared = min(len(tokens_a), len(tokens_b))
    divergence = next(
        (
            position
            for position in range(compared)
            if tokens_a[position] != tokens_b[position]
        ),
        None,
    )
    positions = compared if divergence is None else divergence + 1
    overlaps, deltas = [], []
    for position in range(positions):
        top_a, top_b = (
            dict(first["top_logprobs"][position]),
            dict(second["top_logprobs"][position]),
        )
        overlaps.append(
            len(top_a.keys() & top_b.keys()) / max(len(top_a.keys() | top_b.keys()), 1)
        )
        shared = top_a.keys() & top_b.keys()
        deltas.extend(abs(top_a[token] - top_b[token]) for token in shared)
    return {
        "id": first["id"],
        "prompt_tokens": first["prompt_tokens"],
        "compared": compared,
        "divergence": divergence,
        "topk_overlap": statistics.fmean(overlaps) if overlaps else 1.0,
        "logprob_delta": statistics.fmean(deltas) if deltas else 0.0,
    }


def compare_runs(first: dict[str, Any], second: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare every prompt pair of two runs; fail if the runs do not pair up."""
    if first["max_tokens"] != second["max_tokens"] or first["top_k"] != second["top_k"]:
        raise ValueError("the runs were collected with different max_tokens or top_k")
    by_id = {record["id"]: record for record in second["prompts"]}
    if [record["id"] for record in first["prompts"]] != sorted(by_id):
        raise ValueError(
            "the runs were collected with different prompt sets "
            f"({len(first['prompts'])} and {len(second['prompts'])} prompts)"
        )
    return [
        compare_prompt(record, by_id[record["id"]])
        for record in sorted(first["prompts"], key=lambda record: record["id"])
    ]


def summarize(results: list[dict[str, Any]]) -> dict[str, float | None]:
    """Identical rate over every prompt; the logprob metrics over the prompts
    that carry them, or None when the runs were collected without logprobs."""
    identical = [result for result in results if result["divergence"] is None]
    overlaps = [
        result["topk_overlap"]
        for result in results
        if result["topk_overlap"] is not None
    ]
    deltas = [
        result["logprob_delta"]
        for result in results
        if result["logprob_delta"] is not None
    ]
    return {
        "identical_rate": len(identical) / len(results),
        "topk_overlap": statistics.fmean(overlaps) if overlaps else None,
        "logprob_delta": statistics.fmean(deltas) if deltas else None,
    }


def _shown(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_report(
    results: list[dict[str, Any]], summary: dict[str, float | None]
) -> str:
    columns = (
        "id",
        "prompt tokens",
        "compared",
        "first divergence",
        "overlap",
        "delta",
    )
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for result in results:
        divergence = (
            result["divergence"] if result["divergence"] is not None else "none"
        )
        lines.append(
            f"| {result['id']} | {result['prompt_tokens']} | {result['compared']} | "
            f"{divergence} | {_shown(result['topk_overlap'], 3)} | "
            f"{_shown(result['logprob_delta'], 4)} |"
        )
    lines.append(
        f"\nIdentical greedy output: {summary['identical_rate']:.1%}; mean top-k "
        f"overlap {_shown(summary['topk_overlap'], 3)}; mean logprob delta "
        f"{_shown(summary['logprob_delta'], 4)}."
    )
    return "\n".join(lines) + "\n"


def compare_command(args: argparse.Namespace) -> int:
    first = json.loads(Path(args.first).read_text(encoding="utf-8"))
    second = json.loads(Path(args.second).read_text(encoding="utf-8"))
    try:
        results = compare_runs(first, second)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    summary = summarize(results)
    report = render_report(results, summary)
    print(report)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    # Without collected logprobs only the identical rate decides.
    agrees = (
        summary["identical_rate"] >= args.min_identical_rate
        and (
            summary["topk_overlap"] is None
            or summary["topk_overlap"] >= args.min_topk_overlap
        )
        and (
            summary["logprob_delta"] is None
            or summary["logprob_delta"] <= args.max_logprob_delta
        )
    )
    return 0 if agrees else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="collect one run from the edge API")
    collect.add_argument("--url", required=True, help="edge API base URL")
    collect.add_argument("--model", required=True, help="served model name")
    collect.add_argument(
        "--pcp-size",
        type=int,
        default=1,
        help="PCP size of the cloud; sets the prompt lengths",
    )
    collect.add_argument(
        "--max-prompt-tokens", type=int, default=512, help="longest generated prompt"
    )
    collect.add_argument(
        "--prompts", help="file with one prompt per line; replaces the generated set"
    )
    collect.add_argument(
        "--max-tokens", type=int, default=32, help="generated tokens per prompt"
    )
    collect.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="logprobs kept per generated token; 0 asks for none, which the "
        "LWD edge requires",
    )
    collect.add_argument(
        "--timeout", type=float, default=600.0, help="seconds per request"
    )
    collect.add_argument("--out", required=True, help="JSON file of the run")
    collect.set_defaults(function=collect_command)

    compare = commands.add_parser("compare", help="compare two collected runs")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--min-identical-rate", type=float, default=0.8)
    compare.add_argument("--min-topk-overlap", type=float, default=0.5)
    compare.add_argument("--max-logprob-delta", type=float, default=0.5)
    compare.add_argument("--report", help="also write the comparison as markdown")
    compare.set_defaults(function=compare_command)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
