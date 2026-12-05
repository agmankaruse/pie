"""score both answers in a preference pair with a frozen reference model"""

import json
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

    pair: int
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


async def blocks(pairs, pipe, vocab, block_rows, lane_rows, max_lanes):
    """pack answer rows while keeping each continuation on its own working set"""
    pending = []
    space = block_rows
    for index, pair in enumerate(pairs):
        prefix = tokens(pair["prompt"], vocab)
        if not prefix:
            raise ValueError("each pair needs at least one prompt token")
        choices = [(key, tokens(pair[key], vocab)) for key in ("chosen", "rejected")]
        if not any(answer for _, answer in choices):
            continue

        parent = WorkingSet()
        # the last prompt token predicts the first token of either answer
        for start in range(0, len(prefix) - 1, block_rows):
            prefill = ForwardPass()
            prefill.embed(prefix[start:min(start + block_rows, len(prefix) - 1)])
            prefill.state([parent], StateGeometry.folding())
            done = prefill.epilogue(lambda: constant([1], dtype.i32))
            pipe.submit(prefill)
            await done.take_scalar()

        for key, answer in choices:
            if not answer:
                continue
            state = parent.fork(pipe)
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


def sum_scores(name, targets, lanes, rows_per_lane, vocab):
    """sum the observed token log probabilities for each answer"""
    count = lanes * rows_per_lane
    logits = intrinsics.output_rows(0, name, count)
    rows = log_softmax(reshape(logits, [count, vocab]))
    chosen = scalar_gather(rows, targets.take())
    return reduce_sum(reshape(chosen, [lanes, rows_per_lane]))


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

        scores = fwd.epilogue(partial(sum_scores, "logits", targets, len(lanes), end - start, vocab))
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


async def tiled_scores(pipe, spans, width, head_rows, vocab):
    """run the experts once and score the hidden rows a tile at a time"""
    trunk = answer_pass(spans)
    tiles = []
    for lane, span in enumerate(spans):
        trunk.switch(lane, "reading", "hidden")
        for start in range(0, len(span.targets), head_rows):
            ids = span.targets[start:start + head_rows]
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
    pending = [(lane, submit_head(pipe, cell, ids, vocab)) for lane, _, ids, cell in tiles]
    totals = [0.0] * len(spans)
    for lane, score in pending:
        totals[lane] += await score.take_scalar()
    return totals


async def main(input: dict) -> dict:
    """return the summed log probability of each chosen and rejected answer"""
    pairs = input["pairs"]
    if isinstance(pairs, str):
        pairs = json.loads(pairs)
    if not isinstance(pairs, list):
        raise TypeError("pairs must be a list of prompt, chosen and rejected token sequences")
    mode = input.get("mode", "tiled")
    block_rows = min(positive(input.get("block_rows", 512), "block_rows"), model.max_pass_rows())
    max_lanes = positive(input.get("max_lanes", 2), "max_lanes")
    vocab = model.output_vocab_size()
    if mode == "tiled":
        hidden = output_decl("hidden", "hidden")
        head_rows = positive(input.get("head_rows", 32), "head_rows")
        head_rows = min(head_rows, block_rows, output_decl("head", "head_logits").max_rows)
        lane_rows = hidden.max_rows
    elif mode == "full":
        lane_rows = output_decl(None, "logits").max_rows
        block_rows = min(block_rows, lane_rows)
    else:
        raise ValueError("mode must be tiled or full")

    results = [{"chosen": 0.0, "rejected": 0.0} for _ in pairs]
    pipe = Pipeline()
    try:
        async for spans in blocks(pairs, pipe, vocab, block_rows, lane_rows, max_lanes):
            if mode == "tiled":
                scores = await tiled_scores(pipe, spans, hidden.width, head_rows, vocab)
            else:
                scores = await full_scores(pipe, spans, vocab)
            for span, score in zip(spans, scores):
                results[span.pair][span.answer] += score
    finally:
        pipe.close()
    return {"scores": results}
