"""Verify prompt-lookup drafts against a JSON grammar, with one mask per draft position.

Set packed_only to compare against vocabulary-wide selection on the same drafts.
"""

import json
import struct

from inferlet import chat, grammar, model
from inferlet.eta import (
    Channel,
    ForwardPass,
    Pipeline,
    StateGeometry,
    WorkingSet,
    cast,
    dtype,
    gather,
    intrinsics,
    mask_apply_packed,
    reduce_argmax,
    reshape,
)
from inferlet.mask import mask_words

MAX_CANDIDATES = 32
MAX_CACHED_PASSES = 8
DEFAULT_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "skills": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        },
        "required": ["name", "age", "skills"],
        "additionalProperties": False,
    }
)


def mask_bits(matcher, vocab):
    words = matcher.mask()
    if not words:
        return (1 << vocab) - 1
    # Convert the packed words in native code. Membership, population counts
    # and singleton checks no longer traverse the vocabulary in Python.
    bits = int.from_bytes(struct.pack(f"<{len(words)}I", *words), "little")
    return bits if bits.bit_length() <= vocab else bits & ((1 << vocab) - 1)


class MaskBatch:
    def __init__(self, masks, vocab, packed_only):
        self.rows = len(masks)
        total = self.rows * vocab
        if not self.rows or not vocab or total > 0xFFFFFFFF:
            raise ValueError("verification requires a nonempty u32-addressable logits tensor")
        words = mask_words(vocab)
        width = min(MAX_CANDIDATES, words - 1)
        self.candidates = []
        self.width = 0
        if (
            not packed_only
            and 0 < self.rows * width < mask_words(total)
            and all(0 < m.bit_count() <= width for m in masks)
        ):
            self.width = width
            addresses = []
            for row, bits in enumerate(masks):
                ids = []
                while bits:
                    bit = bits & -bits
                    ids.append(bit.bit_length() - 1)
                    bits ^= bit
                hole = next((i for i, token in enumerate(ids) if token != i), len(ids))
                self.candidates.append((ids, hole))
                padded = ids + [ids[-1]] * (width - len(ids))
                addresses.extend(row * vocab + token for token in padded)
            self.payload = struct.pack(f"<{len(addresses)}I", *addresses)
        elif self.rows == 1 or vocab % 32 == 0:
            self.payload = b"".join(m.to_bytes(4 * words, "little") for m in masks)
        else:
            # Pack adjacent rows across their word boundary, without padding.
            flat = sum(m << (r * vocab) for r, m in enumerate(masks))
            self.payload = flat.to_bytes(4 * mask_words(total), "little")

    def decode(self, values):
        if not self.width:
            return values
        picks = []
        for row, (ids, hole) in enumerate(self.candidates):
            # The first forbidden token can win when all legal scores are NaN
            # or -infinity. Resolve equal scores in vocabulary order.
            best, score = hole, float("-inf")
            start = row * self.width
            for token, value in zip(ids, values[start : start + len(ids)], strict=True):
                if value > score or (value == score and token < best):
                    best, score = token, value
            picks.append(best)
        return picks


def read_logits(logits, data, rows, vocab, width):
    flat = reshape(logits, [rows * vocab])
    if width:
        return cast(gather(flat, data), dtype.f32)
    masked = mask_apply_packed(flat, data)
    return reshape(reduce_argmax(reshape(masked, [rows, vocab])), [rows])


def lookup(history, limit, max_ngram):
    for size in range(min(max_ngram, len(history) - 1), 0, -1):
        suffix = history[-size:]
        for start in range(len(history) - size - 1, -1, -1):
            if history[start : start + size] == suffix:
                return history[start + size : start + size + limit]
    return []


def draft_window(matcher, committed, limit, max_ngram, vocab, initial_mask):
    masks = [initial_mask]
    draft = []
    if limit:
        trial = matcher.fork()
        proposal = lookup(committed, limit, max_ngram)
        for i in range(limit):
            if i < len(proposal) and (masks[-1] >> proposal[i]) & 1:
                token = proposal[i]
            else:
                bits = masks[-1]
                if bits.bit_count() != 1:
                    break
                token = bits.bit_length() - 1
                proposal = []
            trial.accept_tokens([token])
            if trial.is_terminated():
                break  # The final token is picked by the target's bonus row.
            draft.append(token)
            masks.append(mask_bits(trial, vocab))
    return draft, masks


class Target:
    def __init__(self):
        self.ws = WorkingSet()
        self.pipe = Pipeline()
        self.folded = self.written = 0
        self.passes = {}

    async def verify(self, start, window, batch, vocab):
        length, rows, width = len(window), batch.rows, batch.width
        folding = length == 1 and self.folded == self.written == start
        end = start + length
        fold_to = end if rows == 1 else start
        # Pie consumes slots but peeks the fold count on every submission.
        fold_count = None if folding else fold_to - self.folded
        key = length, rows, width, fold_count
        if key not in self.passes:
            tokens = Channel([length], dtype.i32)
            data = Channel([len(batch.payload) // 4], dtype.u32)
            output = Channel([rows * width], dtype.f32) if width else Channel([rows], dtype.i32)
            fwd = ForwardPass()
            fwd.embed(tokens, Channel.from_([0, length], dtype.u32))
            slots = None
            if folding:
                fwd.state([self.ws], StateGeometry.folding())
            else:
                fwd.retractable()
                fwd.readout(Channel.from_(list(range(length - rows, length)), dtype.u32))
                slots = Channel([length], dtype.u32)
                fold = Channel.from_([fold_count], dtype.u32)
                fwd.state([self.ws], StateGeometry(slots=slots, fold=fold))

            @fwd.epilogue
            def choose():
                output.put(
                    read_logits(intrinsics.output(0, "logits"), data.take(), rows, vocab, width)
                )

            if len(self.passes) == MAX_CACHED_PASSES:
                del self.passes[next(iter(self.passes))]
            self.passes[key] = fwd, tokens, data, output, slots

        fwd, tokens, data, output, slots = self.passes[key]
        if slots is not None:
            slots.put(list(range(start, end)))
        tokens.put(window)
        data.put(batch.payload)
        self.pipe.submit(fwd)
        self.written, self.folded = end, fold_to
        return batch.decode(await output.take_host())


async def main(input: dict) -> dict:
    vocab = model.output_vocab_size()
    prompt = input.get(
        "prompt", "Generate a profile for a fictional software engineer named Alice."
    )
    max_tokens = int(input.get("max_tokens", 256))
    draft_length = int(input.get("draft_length", 4))
    max_ngram = int(input.get("max_ngram", 8))
    if max_tokens < 1 or min(draft_length, max_ngram) < 0:
        raise ValueError("max_tokens must be positive and draft_length and max_ngram nonnegative")
    readouts = next((o.max_rows for o in model.lane([]).outputs if o.name == "logits"), 1)
    draft_length = min(draft_length, max(0, min(readouts, model.max_pass_rows()) - 1))
    schema = input.get("schema", DEFAULT_SCHEMA)
    matcher = grammar.Matcher(grammar.Grammar.from_json_schema(schema))
    committed = (
        chat.system_user(
            "Generate only the requested JSON value, with no markdown or explanation.", prompt
        )
        + chat.cue_without_thinking()
    )
    committed = committed or [0]
    prompt_len = len(committed)
    start = steps = sparse_rows = packed_rows = 0
    target = Target()
    try:
        while len(committed) - prompt_len < max_tokens and not matcher.is_terminated():
            mask = mask_bits(matcher, vocab)
            if draft_length:
                # Only one legal token means there is no choice for the target.
                # Its KV state is computed with the next verification window.
                for _ in range(16):
                    if mask.bit_count() != 1:
                        break
                    forced = mask.bit_length() - 1
                    matcher.accept_tokens([forced])
                    committed.append(forced)
                    if matcher.is_terminated() or len(committed) - prompt_len == max_tokens:
                        break
                    mask = mask_bits(matcher, vocab)
                if matcher.is_terminated() or len(committed) - prompt_len == max_tokens:
                    break
            room = max_tokens - (len(committed) - prompt_len) - 1
            draft, masks = draft_window(
                matcher, committed, min(room, draft_length), max_ngram, vocab, mask
            )
            batch = MaskBatch(masks, vocab, input.get("packed_only", False))
            verified = await target.verify(start, committed[start:] + draft, batch, vocab)
            sparse_rows += len(batch.candidates)
            packed_rows += batch.rows - len(batch.candidates)
            steps += 1
            for i, token in enumerate(verified):
                matcher.accept_tokens([token])
                committed.append(token)
                if matcher.is_terminated() or i == len(draft) or token != draft[i]:
                    break
            start = len(committed) - 1
    finally:
        target.pipe.close()
    if not matcher.is_terminated():
        raise RuntimeError(f"JSON generation did not terminate within {max_tokens} tokens")
    tokens = committed[prompt_len:]
    text = model.decode(tokens)
    json.loads(text)
    return {
        "text": text,
        "tokens": tokens,
        "count": len(tokens),
        "verification_steps": steps,
        "sparse_rows": sparse_rows,
        "packed_rows": packed_rows,
    }
