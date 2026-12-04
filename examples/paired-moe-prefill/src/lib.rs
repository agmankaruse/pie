//! Compare three submission orders for two continuations of one shared prefix.

use inferlet::chat;
use inferlet::eta::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Serial,
    Queued,
    #[default]
    Packed,
}

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    mode: Mode,
    prefix: String,
    left: String,
    right: String,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            mode: Mode::Packed,
            prefix: "The engineer repeated the experiment.".into(),
            left: " With a warm cache, the result was".into(),
            right: " With a cold cache, the result was".into(),
        }
    }
}

#[derive(Serialize)]
struct Output {
    mode: Mode,
    suffix_tokens: [usize; 2],
    next_ids: Vec<i32>,
}

struct BranchPass {
    forward: ForwardPass,
    output: Channel,
}

impl BranchPass {
    fn new(lanes: &[(&WorkingSet, &[u32])]) -> Result<Self> {
        let mut states = Vec::with_capacity(lanes.len());
        let mut tokens = Vec::<i32>::new();
        let mut offsets = vec![0u32];
        for &(state, suffix) in lanes {
            if suffix.is_empty() {
                return Err("each lane needs at least one input token".into());
            }
            states.push(state);
            tokens.extend(suffix.iter().map(|&token| token as i32));
            offsets.push(u32::try_from(tokens.len()).map_err(|_| "too many input tokens")?);
        }
        let count = u32::try_from(lanes.len()).map_err(|_| "too many lanes")?;
        let vocab = model::output_vocab_size();
        let forward = ForwardPass::new();
        forward.embed(&Channel::from(tokens), &Channel::from(offsets))?;
        forward.state(&states, StateGeometry::default())?;
        forward.release_on_drop();
        let output = Channel::new([count], dtype::i32);
        forward.epilogue(move || {
            let logits = reshape(intrinsics::output(0, "logits"), [count, vocab]);
            output.put(reshape(reduce_argmax(logits), [count]));
        });
        Ok(Self { forward, output })
    }

    fn submit_once(&self) -> Result<()> {
        let pipe = Pipeline::new();
        let submitted = self.forward.submit(&pipe);
        pipe.close();
        submitted
    }

    async fn ids(&self) -> Result<Vec<i32>> {
        self.output.take_host::<Vec<i32>>().await
    }
}

async fn fork_prefix(tokens: &[u32]) -> Result<(WorkingSet, WorkingSet)> {
    let root = WorkingSet::new();
    let pipe = Pipeline::new();
    let warm = ForwardPass::new();
    warm.release_on_drop();
    let end = u32::try_from(tokens.len()).map_err(|_| "prefix exceeds u32 token count")?;
    let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    warm.embed(&Channel::from(ids), &Channel::from([0u32, end]))?;
    warm.state(&[&root], StateGeometry::folding())?;
    let ready = Channel::new([1], dtype::u32);
    warm.epilogue(move || ready.put(iota(1)));
    warm.submit(&pipe)?;
    // A new pipeline can claim the children after the prefix fire settles.
    ready.take_host::<u32>().await?;
    let children = (root.fork(&pipe)?, root.fork(&pipe)?);
    pipe.close();
    Ok(children)
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let mut prefix = chat::prefix();
    prefix.extend(model::encode(&input.prefix));
    let left = model::encode(&input.left);
    let right = model::encode(&input.right);
    if prefix.is_empty() || left.is_empty() || right.is_empty() {
        return Err("the prefix and both continuations need at least one token".into());
    }

    let (a, b) = fork_prefix(&prefix).await?;

    let next_ids = if input.mode == Mode::Packed {
        let pair = BranchPass::new(&[(&a, &left), (&b, &right)])?;
        pair.submit_once()?;
        pair.ids().await?
    } else {
        let first = BranchPass::new(&[(&a, &left)])?;
        let second = BranchPass::new(&[(&b, &right)])?;
        first.submit_once()?;
        let mut ids = if input.mode == Mode::Queued {
            second.submit_once()?;
            first.ids().await?
        } else {
            let ids = first.ids().await?;
            second.submit_once()?;
            ids
        };
        ids.extend(second.ids().await?);
        ids
    };

    Ok(Output {
        mode: input.mode,
        suffix_tokens: [left.len(), right.len()],
        next_ids,
    })
}
