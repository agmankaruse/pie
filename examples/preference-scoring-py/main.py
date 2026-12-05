"""Score preference pairs or evaluate next-token loss on independent sequences."""

import json
import math
from collections import deque
from dataclasses import dataclass
from functools import partial

from inferlet import model
from inferlet.eta import (
    Channel,
    ForwardPass,
    Pipeline,
    StateGeometry,
    WorkingSet,
    constant,
    dtype,
    gather,
    intrinsics,
    iota,
    log_softmax,
    reduce_sum,
    reshape,
    scalar_gather,
)


@dataclass
class Span:
    """consecutive predictions from one answer"""

    sample: int
    answer: str
    state: WorkingSet
    inputs: list[int]
    targets: list[int]


def tokens(value, vocab):
    """check token ids before they reach the embedding or vocabulary head"""
    if not isinstance(value, list) or any(type(t) is not int or not 0 <= t < vocab for t in value):
        raise ValueError("expected a list of token ids in the model vocabulary")
    return value


def positive(value, name):
    """read a positive row or lane limit"""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def output_decl(reading, name):
    """look up the limits advertised by the active model"""
    switches = [("reading", reading)] if reading else []
    for output in model.lane(switches).outputs:
        if output.name == name:
            return output
    raise ValueError(f"model does not expose {name} for {reading or 'default'} scoring")


def samples(args, vocab):
    if ("pairs" in args) == ("sequences" in args):
        raise ValueError("supply either pairs or sequences")
    corpus = "sequences" in args
    items = args["sequences"] if corpus else args["pairs"]
    if isinstance(items, str):
        items = json.loads(items)
    if not isinstance(items, list):
        raise TypeError("expected a list of pairs or sequences")
    if corpus and not items:
        raise ValueError("expected at least one sequence")
    for index, item in enumerate(items):
        if corpus:
            ids = tokens(model.encode(item) if isinstance(item, str) else item, vocab)
            if len(ids) < 2:
                raise ValueError("each sequence needs at least two tokens")
            yield index, ids[:1], {"text": ids[1:]}
        else:
            prefix = tokens(item["prompt"], vocab)
            if not prefix:
                raise ValueError("each pair needs at least one prompt token")
            yield index, prefix, {key: tokens(item[key], vocab) for key in ("chosen", "rejected")}


async def blocks(items, pipe, block_rows, lane_rows, max_lanes):
    """pack answer rows while keeping each continuation on its own working set"""
    pending = []
    space = block_rows
    for index, prefix, choices in items:
        if not any(choices.values()):
            continue

        parent = WorkingSet()
        # the last prompt token predicts the first token of either answer
        for start in range(0, len(prefix) - 1, block_rows):
            prefill = ForwardPass()
            prefill.embed(prefix[start : min(start + block_rows, len(prefix) - 1)])
            prefill.state([parent], StateGeometry.folding())
            done = prefill.epilogue(lambda: constant([1], dtype.i32))
            pipe.submit(prefill)
            await done.take_scalar()

        for key, answer in choices.items():
            if not answer:
                continue
            state = parent.fork(pipe) if len(choices) > 1 else parent
            inputs = [prefix[-1]] + answer[:-1]
            start = 0
            while start < len(answer):
                end = min(len(answer), start + space, start + lane_rows)
                pending.append(Span(index, key, state, inputs[start:end], answer[start:end]))
                space -= end - start
                start = end
                # two spans from the same answer must run in causal order
                if not space or len(pending) == max_lanes or start < len(answer):
                    yield pending
                    pending = []
                    space = block_rows
    if pending:
        yield pending


def answer_pass(spans, start=0, end=None):
    """bind each span to its own contiguous run of token rows"""
    fwd = ForwardPass()
    ids = []
    offsets = [0]
    for span in spans:
        ids.extend(span.inputs[start:end])
        offsets.append(len(ids))
    fwd.embed(ids, offsets)
    fwd.state([span.state for span in spans], StateGeometry.folding())
    return fwd


def sum_scores(name, targets, lanes, rows_per_lane, vocab, first=0):
    count = lanes * rows_per_lane
    logits = intrinsics.output_rows(first, name, count)
    rows = log_softmax(reshape(logits, [count, vocab]))
    chosen = scalar_gather(rows, targets.take())
    return reduce_sum(reshape(chosen, [lanes, rows_per_lane]))


def submit_packed(pipe, spans, vocab):
    """Keep unequal lengths in one ordinary forward pass."""
    fwd = answer_pass(spans)
    count = sum(len(span.targets) for span in spans)
    fwd.readout(Channel.from_(range(count), dtype.u32))
    targets = [Channel.from_(span.targets, dtype.u32) for span in spans]
    totals = [(span, Channel([1], dtype.f32)) for span in spans]

    @fwd.epilogue
    def collect():
        for lane, (span, total) in enumerate(totals):
            total.put(sum_scores("logits", targets[lane], 1, len(span.targets), vocab, lane))

    pipe.submit(fwd)
    return totals


async def full_scores(pipe, spans, vocab):
    """batch ordinary readouts until the shortest remaining answer ends"""
    totals = [0.0] * len(spans)
    start = 0
    for end in sorted({len(span.targets) for span in spans}):
        lanes = [i for i, span in enumerate(spans) if len(span.targets) >= end]
        active = [spans[i] for i in lanes]
        fwd = answer_pass(active, start, end)
        ids = [token for span in active for token in span.targets[start:end]]
        fwd.readout(Channel.from_(range(len(ids)), dtype.u32))
        targets = Channel.from_(ids, dtype.u32)

        scores = fwd.epilogue(
            partial(sum_scores, "logits", targets, len(lanes), end - start, vocab)
        )
        pipe.submit(fwd)
        for lane, score in zip(lanes, await scores.take_host()):
            totals[lane] += score
        start = end
    return totals


def submit_head(pipe, cell, ids, vocab):
    """score one tile with the vocabulary head from the checkpoint"""
    head = ForwardPass()
    head.switch(0, "reading", "head")
    head.input(0, "hidden", cell)
    head.readout(Channel.from_(range(len(ids)), dtype.u32))
    targets = Channel.from_(ids, dtype.u32)

    def collect():
        """release the hidden rows after the head has read them"""
        cell.take()
        return sum_scores("head_logits", targets, 1, len(ids), vocab)

    score = head.epilogue(collect)
    pipe.submit(head)
    return score


def submit_trunk(pipe, spans, width, head_rows):
    trunk = answer_pass(spans)
    tiles = []
    for lane, span in enumerate(spans):
        trunk.switch(lane, "reading", "hidden")
        for start in range(0, len(span.targets), head_rows):
            ids = span.targets[start : start + head_rows]
            tiles.append((lane, start, ids, Channel([len(ids), width], dtype.f32).queued()))

    @trunk.epilogue
    def keep_hidden():
        """write each hidden tile into the channel the head will read"""
        rows = [
            intrinsics.output_rows(lane, "hidden", len(span.targets))
            for lane, span in enumerate(spans)
        ]
        for lane, start, ids, cell in tiles:
            cell.put(gather(rows[lane], iota(len(ids)) + start))

    pipe.submit(trunk)
    return tiles


async def accumulate(pending, results):
    for span, score in pending:
        results[span.sample][span.answer] += await score.take_scalar()


async def round_robin(items, pipes, block_rows, lane_rows, max_lanes):
    streams = deque(
        (pipe, blocks(items[i :: len(pipes)], pipe, block_rows, lane_rows, max_lanes))
        for i, pipe in enumerate(pipes)
    )
    while streams:
        pipe, stream = streams.popleft()
        spans = await anext(stream, None)
        if spans is None:
            pipe.park()
            continue
        streams.append((pipe, stream))
        yield pipe, spans


async def main(input: dict) -> dict:
    vocab = model.output_vocab_size()
    items = list(samples(input, vocab))
    mode = input.get("mode", "packed" if "sequences" in input else "tiled")
    schedule = input.get("schedule", "serial")
    if schedule not in ("serial", "split", "interleaved"):
        raise ValueError("schedule must be serial, split or interleaved")
    if mode == "full" and schedule != "serial":
        raise ValueError("use packed or tiled with a two-group schedule")
    block_rows = min(positive(input.get("block_rows", 512), "block_rows"), model.max_pass_rows())
    max_lanes = positive(input.get("max_lanes", 2), "max_lanes")
    if mode == "tiled":
        hidden = output_decl("hidden", "hidden")
        head_rows = positive(input.get("head_rows", 32), "head_rows")
        head_rows = min(head_rows, block_rows, output_decl("head", "head_logits").max_rows)
        lane_rows = hidden.max_rows
    elif mode in ("packed", "full"):
        lane_rows = output_decl(None, "logits").max_rows
        block_rows = min(block_rows, lane_rows)
    else:
        raise ValueError("mode must be packed, tiled or full")

    results = [dict.fromkeys(choices, 0.0) for _, _, choices in items]
    groups = 1 if schedule == "serial" else 2
    pipes = [Pipeline() for _ in range(groups)]
    pending = []
    try:
        async for pipe, spans in round_robin(items, pipes, block_rows, lane_rows, max_lanes):
            if mode == "full":
                for span, score in zip(spans, await full_scores(pipe, spans, vocab)):
                    results[span.sample][span.answer] += score
                continue
            if mode == "tiled":
                tiles = submit_trunk(pipe, spans, hidden.width, head_rows)
            else:
                scores = submit_packed(pipe, spans, vocab)

            # Put the next forward pass in flight before taking the previous scores.
            if pending:
                await accumulate(pending, results)
            if mode == "tiled":
                scores = [
                    (spans[lane], submit_head(pipe, cell, ids, vocab))
                    for lane, _, ids, cell in tiles
                ]
            if schedule == "interleaved":
                pending = scores
            else:
                await accumulate(scores, results)
        await accumulate(pending, results)
    finally:
        for pipe in pipes:
            pipe.close()
    if "sequences" in input:
        counts = [len(choices["text"]) for _, _, choices in items]
        log_probs = [r["text"] for r in results]
        return {
            "log_probs": log_probs,
            "tokens_per_sequence": counts,
            "log_perplexity": -math.fsum(log_probs) / sum(counts),
        }
    return {"scores": results}
