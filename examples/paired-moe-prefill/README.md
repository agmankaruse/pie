# Paired branch prefill

The Rust and Python inferlets prefill one prompt, then predict the next token for two different continuations. Both return the suffix token counts and greedy next-token IDs in left-to-right order. Use a text model with logits and enough room for both suffixes in one pass.

| Mode | How the branches run |
| --- | --- |
| `packed` (default) | One pass carries two working sets and the token offsets that delimit each suffix. |
| `serial` | Submit the left branch, wait for its result, then submit the right branch. |
| `queued` | Submit the branches on separate pipelines before reading either result. The worker chooses the execution order. |

The prefix pass folds its state and forks both children on that same pipeline. Forking waits for the prefix writes it needs, so this pass has no logits epilogue or host token read. Each suffix writes its own state. Its epilogue reduces logits on the device and sends back one ID per lane. The prefix and each suffix are encoded separately in every mode. Include a leading space in a suffix when it belongs to the continuation.

## Run either implementation

From the repository root, with a running Pie server, build the Rust guest for WASI 0.3. The Python guest uses the server's Python language component.

```bash
cargo build --locked --manifest-path examples/Cargo.toml -p paired-moe-prefill --target wasm32-wasip3 --release
pie run examples/target/wasm32-wasip3/release/paired_moe_prefill.wasm -- --mode packed
pie run examples/paired-moe-prefill-py/main.py -- --mode queued
```

Both accept the same `prefix`, `left`, `right`, and `mode` arguments. Compare their `suffix_tokens` and `next_ids` on identical inputs. Timings from these controls describe how the current engine handles whole forward passes.
