"""Exercise the example with the SDK's WIT test host and a deterministic readout."""

import asyncio
import runpy
import struct
from pathlib import Path

import pytest

from conftest import ChannelStub, Dtype, WorkingSetStub
from wit_world.imports import forward


@pytest.fixture
def guest(monkeypatch):
    package = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(package / "src"))
    example = package.parents[2] / "examples" / "paired-moe-prefill-py" / "main.py"
    return runpy.run_path(str(example))["main"]


def unpack(cell, fmt):
    return [value for value, in struct.iter_unpack("<" + fmt, cell)]


def score(tokens):
    return sum(i * token for i, token in enumerate(tokens, start=1)) % 1009


@pytest.mark.parametrize(("mode", "branch_events"), [
    ("packed", ["submit 2", "take 2"]),
    ("queued", ["submit 1", "submit 1", "take 1", "take 1"]),
    ("serial", ["submit 1", "take 1", "submit 1", "take 1"]),
])
def test_prefix_and_branch_order(guest, monkeypatch, mode, branch_events):
    events = []
    pipes = []
    original_take = ChannelStub.take

    def fork(parent, pipe):
        assert pipe is pipes[0] and not pipe.closed
        child = WorkingSetStub()
        child.tokens = list(parent.tokens)
        events.append("fork")
        return child

    def submit(pipe, slots):
        assert not pipe.closed and pipe not in pipes
        pipes.append(pipe)
        fwd, = slots
        assert fwd.program_bytes and fwd.final_stated == 1
        tokens, indptr = fwd.embedded
        tokens = unpack(tokens.cells[0], "i")
        offsets = unpack(indptr.cells[0], "I")
        states, geometry = fwd.state_args
        assert len(offsets) == len(states) + 1
        assert offsets[0] == 0 and offsets[-1] == len(tokens)
        assert len({id(s) for s in states}) == len(states)
        for i, state in enumerate(states):
            state.tokens = getattr(state, "tokens", []) + tokens[offsets[i]:offsets[i + 1]]
        outputs = [c for c in fwd.program_channels if c.dtype == Dtype.I32 and not c.cells]
        if geometry.fold is not None:
            assert unpack(geometry.fold.cells[0], "I") == [0xffff_ffff]
            assert not outputs and len(states) == 1
            events.append("prefix")
            return
        out, = outputs
        assert out.shape == [len(states)]
        out.put(b"".join(struct.pack("<i", score(s.tokens)) for s in states))
        events.append(f"submit {len(states)}")

    async def take(channel):
        events.append(f"take {channel.shape[0]}")
        return await original_take(channel)

    monkeypatch.setattr(WorkingSetStub, "fork", fork)
    monkeypatch.setattr(forward, "submit", submit)
    monkeypatch.setattr(ChannelStub, "take", take)
    left, right = " A", " a longer B"
    args = {"prefix": "Root", "left": left, "right": right}
    if mode != "packed":
        args["mode"] = mode  # The omitted mode selects packed.
    got = asyncio.run(guest(args))
    root = [0, *map(ord, "Root")]
    assert got == {"mode": mode, "suffix_tokens": [len(left), len(right)],
                   "next_ids": [score(root + list(map(ord, s))) for s in (left, right)]}
    assert events == ["prefix", "fork", "fork", *branch_events]
    assert all(pipe.closed for pipe in pipes)


@pytest.mark.parametrize("args", [{"mode": "bogus"}, {"left": ""}, {"right": ""}])
def test_invalid_arguments(guest, args):
    with pytest.raises(ValueError):
        asyncio.run(guest(args))
