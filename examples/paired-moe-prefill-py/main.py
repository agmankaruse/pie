"""Compare three ways to submit the same two prefix-sharing branches to Pie."""

from contextlib import closing

from inferlet import chat, model
from inferlet.eta import ForwardPass, Pipeline, StateGeometry, WorkingSet
from inferlet.eta import intrinsics, iota, reduce_argmax, reshape


class BranchPass:
    def __init__(self, lanes: list[tuple[WorkingSet, list[int]]]):
        tokens = []
        offsets = [0]
        states = []
        for state, suffix in lanes:
            if not suffix:
                raise ValueError("each lane needs at least one input token")
            states.append(state)
            tokens.extend(suffix)
            offsets.append(len(tokens))

        count = len(lanes)
        vocab = model.output_vocab_size()
        self.forward = ForwardPass()
        self.forward.embed(tokens, offsets)
        self.forward.state(states)

        def pick():
            logits = reshape(intrinsics.output(0, "logits"), [count, vocab])
            return reshape(reduce_argmax(logits), [count])

        self.output = self.forward.epilogue(pick)

    def submit_once(self) -> None:
        with closing(Pipeline()) as pipe:
            pipe.submit(self.forward)


async def fork_prefix(tokens: list[int]) -> tuple[WorkingSet, WorkingSet]:
    root = WorkingSet()
    warm = ForwardPass()
    warm.embed(tokens)
    warm.state([root], StateGeometry.folding())
    ready = warm.epilogue(lambda: iota(1))
    with closing(Pipeline()) as pipe:
        pipe.submit(warm)
        # A new pipeline can claim the children after the prefix fire settles.
        await ready.take_scalar()
        return root.fork(pipe), root.fork(pipe)


async def main(input: dict) -> dict:
    mode = input.get("mode", "packed")
    if mode not in ("serial", "queued", "packed"):
        raise ValueError("mode must be serial, queued, or packed")

    prefix = input.get("prefix", "The engineer repeated the experiment.")
    left = model.encode(input.get("left", " With a warm cache, the result was"))
    right = model.encode(input.get("right", " With a cold cache, the result was"))
    root_tokens = chat.prefix() + model.encode(prefix)
    if not root_tokens or not left or not right:
        raise ValueError("the prefix and both continuations need at least one token")

    a, b = await fork_prefix(root_tokens)

    if mode == "packed":
        pair = BranchPass([(a, left), (b, right)])
        pair.submit_once()
        ids = await pair.output.take_host()
    else:
        first = BranchPass([(a, left)])
        second = BranchPass([(b, right)])
        first.submit_once()
        if mode == "queued":
            second.submit_once()
            ids = await first.output.take_host()
        else:
            ids = await first.output.take_host()
            second.submit_once()
        ids.extend(await second.output.take_host())

    return {"mode": mode, "suffix_tokens": [len(left), len(right)], "next_ids": ids}
