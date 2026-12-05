"""Compare next-token loss and completion time on a running Qwen3 MoE worker."""

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from pathlib import Path

from pie_client import PieClient

SCORER = Path(__file__).resolve().parents[2] / "examples/preference-scoring-py/main.py"


def check(out, sequences):
    counts = [len(seq) - 1 for seq in sequences]
    scores = out["log_probs"]
    assert counts == out["tokens_per_sequence"] and len(scores) == len(counts)
    assert all(math.isfinite(score) and score <= 0 for score in scores)
    loss = -math.fsum(scores) / sum(counts)
    assert math.isclose(loss, out["log_perplexity"], abs_tol=1e-9)
    return scores


async def compare(client, program, sequences, args):
    async def submit(group, mode, schedule, rows, lanes):
        process = await client.launch_process(
            program,
            input={
                "sequences": group,
                "mode": mode,
                "schedule": schedule,
                "block_rows": rows,
                "head_rows": args.head_rows,
                "max_lanes": lanes,
            },
        )
        return await process.result()

    ref = await submit(sequences, "full", "serial", args.packed_rows, 1)
    reference = check(ref, sequences)
    counts = ref["tokens_per_sequence"]
    total = sum(counts)
    print(f"{len(counts)} sequences, {total} targets, log perplexity {ref['log_perplexity']:.7f}")

    methods = [
        ("packed", "serial", args.packed_rows, 1),
        ("packed", "serial", args.packed_rows, 2),
        ("packed", "split", args.block_rows, 1),
        ("packed", "interleaved", args.block_rows, 1),
        ("tiled", "split", args.block_rows, 1),
        ("tiled", "interleaved", args.block_rows, 1),
    ]
    elapsed = {method: [] for method in methods}
    errors = dict.fromkeys(methods, 0.0)
    order = methods.copy()
    rng = random.Random(1)
    for trial in range(args.rounds + 1):
        rng.shuffle(order)
        for method in order:
            mode, schedule, rows, requests = method
            groups = [sequences[i::requests] for i in range(requests)]
            start = time.perf_counter()
            outputs = await asyncio.gather(
                *(submit(group, mode, schedule, rows, args.max_lanes) for group in groups)
            )
            duration = time.perf_counter() - start
            if trial:
                elapsed[method].append(duration)
            for i, out in enumerate(outputs):
                for j, score in enumerate(check(out, groups[i])):
                    index = i + j * requests
                    delta = abs(score - reference[index]) / counts[index]
                    errors[method] = max(errors[method], delta)

    print("mode schedule requested_rows requests median_ms targets/s max_error_nats/token check")
    for method in methods:
        seconds = statistics.median(elapsed[method])
        status = "pass" if errors[method] <= args.atol else "FAIL"
        print(
            *method,
            f"{seconds * 1000:.2f}",
            f"{total / seconds:.1f}",
            f"{errors[method]:.8g}",
            status,
        )
    if max(errors.values()) > args.atol:
        raise SystemExit(f"Scoring error exceeded {args.atol} nats per token")


async def main(args):
    sequences = json.loads(args.sequences.read_text())
    if (
        not isinstance(sequences, list)
        or len(sequences) < 2
        or any(not isinstance(seq, list) or len(seq) < 2 for seq in sequences)
    ):
        raise ValueError("supply at least two tokenized sequences of length two or more")
    sequences.sort(key=len, reverse=True)
    client = PieClient(args.uri)
    await client.connect()
    try:
        program = await client.install_program(SCORER)
        await compare(client, program, sequences, args)
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", type=Path, help="JSON array of token ID arrays")
    parser.add_argument("--uri", default="ws://127.0.0.1:8080/v1/ws")
    parser.add_argument("--block-rows", type=int, default=128)
    parser.add_argument("--packed-rows", type=int, default=512)
    parser.add_argument("--head-rows", type=int, default=32)
    parser.add_argument("--max-lanes", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--atol", type=float, required=True, help="max error in nats per token")
    args = parser.parse_args()
    if args.rounds < 1 or not math.isfinite(args.atol) or args.atol < 0:
        parser.error("rounds must be positive and atol finite and nonnegative")
    asyncio.run(main(args))
