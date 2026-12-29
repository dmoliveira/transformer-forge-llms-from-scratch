use anyhow::{ensure, Result};
use serde::Deserialize;
use tch::{nn, Kind, Tensor};

#[derive(Deserialize)]
pub struct Config {
    pub architecture: String,
    pub vocab_size: i64,
    pub context: i64,
    pub layers: usize,
    pub width: i64,
    pub heads: i64,
    pub dropout: f64,
    pub peak_lr: f64,
    pub warmup: usize,
    pub batch_size: usize,
    pub epochs: usize,
    #[serde(default)]
    pub rotary: bool,
    #[serde(default = "one")]
    pub passes: usize,
    #[serde(default)]
    pub scale_residual: bool,
}

fn one() -> usize {
    1
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            matches!(self.architecture.as_str(), "gpt1" | "gpt2") && self.vocab_size == 40478,
            "Expected GPT-1 or GPT-2 Mini"
        );
        ensure!(
            self.context > 0
                && self.layers > 0
                && self.width > 0
                && self.heads > 0
                && self.width % self.heads == 0,
            "Invalid model dimensions"
        );
        ensure!(
            (0.0..1.0).contains(&self.dropout)
                && self.peak_lr > 0.
                && self.batch_size > 0
                && self.epochs > 0,
            "Invalid training settings"
        );
        ensure!((1..=8).contains(&self.passes), "Invalid pass count");
        ensure!(
            !self.rotary || self.width / self.heads % 2 == 0,
            "RoPE requires an even head dimension"
        );
        Ok(())
    }
}

const INIT: nn::Init = nn::Init::Randn {
    mean: 0.,
    stdev: 0.02,
};

pub type Cache = Vec<Option<(Tensor, Tensor)>>;

fn rotate(x: &Tensor, offset: i64) -> Tensor {
    let (_, _, time, width) = x.size4().unwrap();
    let options = (Kind::Float, x.device());
    let frequency =
        (Tensor::arange(width / 2, options) * (-2. * 10000_f64.ln() / width as f64)).exp();
    let angle = Tensor::arange_start(offset, offset + time, options).unsqueeze(1) * frequency;
    let (cos, sin) = (angle.cos(), angle.sin());
    let a = x.slice(-1, 0, width, 2);
    let b = x.slice(-1, 1, width, 2);
    Tensor::stack(&[&a * &cos - &b * &sin, a * sin + b * cos], -1).flatten(-2, -1)
}

struct Block {
    pre: bool,
    rotary: bool,
    qkv: nn::Linear,
    qv: Option<crate::adapt::Update>,
    projection: nn::Linear,
    norm1: nn::LayerNorm,
    expand: nn::Linear,
    contract: nn::Linear,
    norm2: nn::LayerNorm,
    heads: i64,
    dropout: f64,
}

impl Block {
    fn new(path: nn::Path, config: &Config) -> Self {
        let width = config.width;
        let linear = nn::LinearConfig {
            ws_init: INIT,
            bs_init: Some(nn::Init::Const(0.)),
            bias: true,
        };
        let pre = config.architecture == "gpt2";
        let mut residual = linear;
        if config.scale_residual {
            residual.ws_init = nn::Init::Randn {
                mean: 0.,
                stdev: 0.02 / (2. * config.layers as f64).sqrt(),
            };
        }
        Self {
            pre,
            rotary: config.rotary,
            qv: None,
            qkv: nn::linear(&path / "qkv", width, 3 * width, linear),
            projection: nn::linear(&path / "projection", width, width, residual),
            norm1: nn::layer_norm(&path / "norm1", vec![width], Default::default()),
            expand: nn::linear(&path / "expand", width, 4 * width, linear),
            contract: nn::linear(&path / "contract", 4 * width, width, residual),
            norm2: nn::layer_norm(&path / "norm2", vec![width], Default::default()),
            heads: config.heads,
            dropout: config.dropout,
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        train: bool,
        memory: Option<&mut Option<(Tensor, Tensor)>>,
    ) -> Tensor {
        let (batch, time, width) = x.size3().unwrap();
        let input = if self.pre {
            x.apply(&self.norm1)
        } else {
            x.shallow_clone()
        };
        let packed = input.apply(&self.qkv);
        let packed = match &self.qv {
            None => packed,
            Some(update) => update.project(&input, &packed),
        };
        let mut qkv = packed
            .view([batch, time, 3, self.heads, width / self.heads])
            .permute([2, 0, 3, 1, 4])
            .unbind(0);
        let previous = memory
            .as_deref()
            .and_then(|slot| slot.as_ref())
            .map_or(0, |(k, _)| k.size()[2]);
        if self.rotary {
            qkv[0] = rotate(&qkv[0], previous);
            qkv[1] = rotate(&qkv[1], previous);
        }
        if let Some(slot) = memory {
            if let Some((k, v)) = slot.take() {
                qkv[1] = Tensor::cat(&[&k, &qkv[1]], 2);
                qkv[2] = Tensor::cat(&[&v, &qkv[2]], 2);
            }
            *slot = Some((qkv[1].shallow_clone(), qkv[2].shallow_clone()));
        }
        let p = if train { self.dropout } else { 0. };
        let attention = Tensor::scaled_dot_product_attention(
            &qkv[0],
            &qkv[1],
            &qkv[2],
            None::<&Tensor>,
            p,
            previous == 0,
            None,
            false,
        );
        let mixed = attention.transpose(1, 2).reshape([batch, time, width]);
        let x = x + mixed.apply(&self.projection).dropout(p, train);
        let x = if self.pre { x } else { x.apply(&self.norm1) };
        let input = if self.pre {
            x.apply(&self.norm2)
        } else {
            x.shallow_clone()
        };
        let hidden = input.apply(&self.expand).gelu("tanh").apply(&self.contract);
        let x = x + hidden.dropout(p, train);
        if self.pre {
            x
        } else {
            x.apply(&self.norm2)
        }
    }
}

pub struct Decoder {
    final_norm: Option<nn::LayerNorm>,
    rotary: bool,
    passes: usize,
    tokens: nn::Embedding,
    positions: nn::Embedding,
    blocks: Vec<Block>,
    dropout: f64,
    context: i64,
}

impl Decoder {
    pub fn new(path: nn::Path, config: &Config) -> Self {
        let embedding = nn::EmbeddingConfig {
            ws_init: INIT,
            ..Default::default()
        };
        Self {
            rotary: config.rotary,
            final_norm: (config.architecture == "gpt2").then(|| {
                nn::layer_norm(&path / "final_norm", vec![config.width], Default::default())
            }),
            passes: config.passes,
            tokens: nn::embedding(&path / "tokens", config.vocab_size, config.width, embedding),
            positions: nn::embedding(&path / "positions", config.context, config.width, embedding),
            blocks: (0..config.layers)
                .map(|i| Block::new(&path / "blocks" / i, config))
                .collect(),
            dropout: config.dropout,
            context: config.context,
        }
    }

    pub(crate) fn attach_qv(&mut self, updates: Vec<crate::adapt::Update>) -> Result<()> {
        ensure!(
            updates.len() == self.blocks.len() && self.blocks.iter().all(|b| b.qv.is_none()),
            "Expected exactly one new Q/V update per block"
        );
        for (block, update) in self.blocks.iter_mut().zip(updates) {
            block.qv = Some(update);
        }
        Ok(())
    }

    pub(crate) fn merge_qv(&mut self) -> Result<()> {
        ensure!(
            self.blocks.iter().all(|b| b.qv.is_some()),
            "Expected attached Q/V updates"
        );
        tch::no_grad(|| {
            for block in &mut self.blocks {
                block.qv.take().unwrap().merge(&mut block.qkv.ws);
            }
        });
        Ok(())
    }

    pub fn forward(&self, ids: &Tensor, train: bool, last_only: bool) -> Tensor {
        self.project(ids, train, last_only, None)
    }

    pub fn project(
        &self,
        ids: &Tensor,
        train: bool,
        last_only: bool,
        candidates: Option<&Tensor>,
    ) -> Tensor {
        self.decode(ids, train, last_only, candidates, None, 0)
    }

    fn decode(
        &self,
        ids: &Tensor,
        train: bool,
        last_only: bool,
        candidates: Option<&Tensor>,
        mut cache: Option<&mut Cache>,
        offset: i64,
    ) -> Tensor {
        let time = ids.size()[1];
        let tokens = ids.apply(&self.tokens);
        let input = if self.rotary {
            tokens
        } else {
            let positions =
                Tensor::arange_start(offset, offset + time, (Kind::Int64, ids.device()));
            tokens + positions.apply(&self.positions)
        };
        let mut x = input.dropout(self.dropout, train);
        for repeat in 0..self.passes {
            for (i, block) in self.blocks.iter().enumerate() {
                let memory = cache
                    .as_deref_mut()
                    .map(|slots| &mut slots[repeat * self.blocks.len() + i]);
                x = block.forward(&x, train, memory);
            }
        }
        if last_only {
            x = x.narrow(1, time - 1, 1);
        }
        if let Some(norm) = &self.final_norm {
            x = x.apply(norm);
        }
        match candidates {
            Some(ids) => x.linear(&self.tokens.ws.index_select(0, ids), None::<&Tensor>),
            None => x.linear(&self.tokens.ws, None::<&Tensor>),
        }
    }

    /// One cache per request. Pre-fill a prefix, then append one token at a time.
    pub fn next_logits(&self, ids: &Tensor, cache: Option<&mut Cache>) -> Tensor {
        let n = ids.size()[1];
        if let Some(slots) = cache {
            if n > self.context {
                // Eviction also changes earlier hidden states. Re-evaluate the window.
                slots.clear();
            } else if slots.is_empty() {
                slots.resize_with(self.passes * self.blocks.len(), || None);
                return self
                    .decode(ids, false, true, None, Some(slots), 0)
                    .squeeze_dim(1);
            } else {
                let prior = &slots[0].as_ref().unwrap().0;
                assert_eq!(prior.size()[2], n - 1);
                assert_eq!(prior.size()[0], ids.size()[0]);
                return self
                    .decode(
                        &ids.narrow(1, n - 1, 1),
                        false,
                        true,
                        None,
                        Some(slots),
                        n - 1,
                    )
                    .squeeze_dim(1);
            }
        }
        let input = ids.narrow(1, (n - self.context).max(0), n.min(self.context));
        self.forward(&input, false, true).squeeze_dim(1)
    }

    pub fn loss(&self, window: &Tensor, train: bool) -> Tensor {
        let length = window.size()[1] - 1;
        let logits = self.forward(&window.narrow(1, 0, length), train, false);
        logits
            .flatten(0, 1)
            .cross_entropy_for_logits(&window.narrow(1, 1, length).reshape([-1]))
    }

    pub fn sample(&self, ids: Tensor, count: usize, temperature: f64, top_k: i64) -> Tensor {
        self.sample_with_cache(ids, count, temperature, top_k, None)
    }

    pub fn sample_with_cache(
        &self,
        mut ids: Tensor,
        count: usize,
        temperature: f64,
        top_k: i64,
        mut cache: Option<&mut Cache>,
    ) -> Tensor {
        for _ in 0..count {
            let scores = self.next_logits(&ids, cache.as_deref_mut()) / temperature;
            let (scores, indices) = scores.topk(top_k, -1, true, true);
            let choice = scores.softmax(-1, Kind::Float).multinomial(1, false);
            ids = Tensor::cat(&[ids, indices.gather(1, &choice, false)], 1);
        }
        ids
    }
}
