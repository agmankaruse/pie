"""verify drafts from the token history against a json schema"""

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
MAX_FORCED_TOKENS_PER_STEP = 16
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
    """read the legal token bits and drop any padding past the vocabulary"""
    words = matcher.mask()
    if not words:
        return (1 << vocab) - 1
    bits = int.from_bytes(struct.pack(f"<{len(words)}I", *words), "little")
    return bits if bits.bit_length() <= vocab else bits & ((1 << vocab) - 1)


class MaskBatch:
    """hold the grammar masks and selector inputs for one draft window"""

    def __init__(self, masks, vocab, packed_only):
        """choose a mask layout that every row in the window can use"""
        self.masks = masks
        self.rows = len(masks)
        total = self.rows * vocab
        if not self.rows or not vocab or total > 0xFFFFFFFF:
            raise ValueError("verification requires a nonempty u32-addressable logits tensor")
        if not all(masks):
            raise ValueError("the grammar allows no next token")
        words = mask_words(vocab)
        # packed masks return one token id per row
        # each sparse slot sends an index and gets a score back
        # a fixed width lets different masks reuse the same pass
        packed_words = mask_words(total) + self.rows
        width = min(MAX_CANDIDATES, (packed_words - 1) // (2 * self.rows))
        self.candidates = []
        self.width = 0
        if not packed_only and all(mask.bit_count() <= width for mask in masks):
            self.width = width
            addresses = []
            for row, bits in enumerate(masks):
                ids = []
                while bits:
                    bit = bits & -bits
                    ids.append(bit.bit_length() - 1)
                    bits ^= bit
                first_masked = next((i for i, token in enumerate(ids) if token != i), len(ids))
                self.candidates.append((ids, first_masked))
                padded = ids + [ids[-1]] * (width - len(ids))
                addresses.extend(row * vocab + token for token in padded)
            self.payload = struct.pack(f"<{len(addresses)}I", *addresses)
        elif self.rows == 1 or vocab % 32 == 0:
            self.payload = b"".join(m.to_bytes(4 * words, "little") for m in masks)
        else:
            # adjacent rows share a word when the vocabulary ends partway through it
            flat = sum(m << (r * vocab) for r, m in enumerate(masks))
            self.payload = flat.to_bytes(4 * mask_words(total), "little")

    def decode(self, values):
        """pick a legal token for each row from its gathered scores or packed result"""
        if self.width:
            picks = []
            for row, (ids, first_masked) in enumerate(self.candidates):
                # masked tokens also take part in ties at negative infinity on the device
                best, score = first_masked, float("-inf")
                start = row * self.width
                for token, value in zip(ids, values[start : start + len(ids)], strict=True):
                    if value > score or (value == score and token < best):
                        best, score = token, value
                picks.append(best)
        else:
            picks = values

        # use the lowest legal token only if the winner is masked
        return [
            token if (mask >> token) & 1 else (mask & -mask).bit_length() - 1
            for token, mask in zip(picks, self.masks, strict=True)
        ]


def read_logits(logits, data, rows, vocab, width):
    """gather candidate scores or pick one token per packed row"""
    flat = reshape(logits, [rows * vocab])
    if width:
        return cast(gather(flat, data), dtype.f32)
    masked = mask_apply_packed(flat, data)
    return reshape(reduce_argmax(reshape(masked, [rows, vocab])), [rows])


def lookup(history, limit, max_ngram, first_mask):
    """find the longest repeated suffix with a legal next token and prefer newer matches"""
    for size in range(min(max_ngram, len(history) - 1), 0, -1):
        suffix = history[-size:]
        for start in range(len(history) - size - 1, -1, -1):
            end = start + size
            if history[start:end] == suffix and (first_mask >> history[end]) & 1:
                return history[end : end + limit]
    return []


def draft_window(matcher, committed, limit, max_ngram, vocab, initial_mask):
    """try the draft on a copy of the grammar and keep the mask for each prediction"""
    masks = [initial_mask]
    draft = []
    if limit:
        trial = matcher.fork()
        proposal = lookup(committed, limit, max_ngram, initial_mask)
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
                break  # leave the final token for the model since no row follows it
            next_mask = mask_bits(trial, vocab)
            if not next_mask:
                break  # let the model pick here before committing to a dead end
            draft.append(token)
            masks.append(next_mask)
    return draft, masks


class Target:
    """keep the model state and reusable verification passes for one request"""

    def __init__(self, max_rows):
        self.ws = WorkingSet()
        self.pipe = Pipeline()
        self.max_rows = max_rows
        self.folded = self.written = 0
        self.passes = {}

    def prefill(self, start, tokens):
        """fold known tokens into their slots in chunks that fit in one pass"""
        for offset in range(0, len(tokens), self.max_rows):
            chunk = tokens[offset : offset + self.max_rows]
            end = start + len(chunk)
            fwd = ForwardPass()
            fwd.embed(chunk)
            slots = Channel.from_(list(range(start, end)), dtype.u32)
            fwd.state([self.ws], StateGeometry.folding(slots=slots))
            self.pipe.submit(fwd)
            start = end
        self.folded = self.written = start

    async def verify(self, start, window, batch, vocab):
        """score the draft and one extra token while folding only the known prefix"""
        if len(window) > self.max_rows:
            prefix_rows = len(window) - batch.rows
            self.prefill(start, window[:prefix_rows])
            start += prefix_rows
            window = window[prefix_rows:]

        length, rows, width = len(window), batch.rows, batch.width
        folding = length == 1 and self.folded == self.written == start
        end = start + length
        # the first readout uses the last committed token to score the first guess
        # keep that token even if the guess is wrong
        fold_to = end - (rows - 1)
        # cached passes take fresh slot positions but keep their original fold count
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
    """generate a json value that fits the schema and report the verification counts"""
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
    max_rows = model.max_pass_rows()
    draft_length = min(draft_length, max(0, min(readouts, max_rows) - 1))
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
    target = Target(max_rows)
    try:
        while len(committed) - prompt_len < max_tokens and not matcher.is_terminated():
            mask = mask_bits(matcher, vocab)
            if draft_length:
                # forced tokens still need model state so let the forward pass catch up
                # after a short stretch
                for _ in range(MAX_FORCED_TOKENS_PER_STEP):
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
            # later rows assume the guess was right so stop at the first mismatch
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
