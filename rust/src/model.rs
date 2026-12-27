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
}

fn one() -> usize {
    1
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.architecture == "gpt1" && self.vocab_size == 40478,
            "Expected GPT-1"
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

fn rotate(x: &Tensor) -> Tensor {
    let (_, _, time, width) = x.size4().unwrap();
    let options = (Kind::Float, x.device());
    let frequency =
        (Tensor::arange(width / 2, options) * (-2. * 10000_f64.ln() / width as f64)).exp();
    let angle = Tensor::arange(time, options).unsqueeze(1) * frequency;
    let (cos, sin) = (angle.cos(), angle.sin());
    let a = x.slice(-1, 0, width, 2);
    let b = x.slice(-1, 1, width, 2);
    Tensor::stack(&[&a * &cos - &b * &sin, a * sin + b * cos], -1).flatten(-2, -1)
}

struct Block {
    rotary: bool,
    qkv: nn::Linear,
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
        Self {
            rotary: config.rotary,
            qkv: nn::linear(&path / "qkv", width, 3 * width, linear),
            projection: nn::linear(&path / "projection", width, width, linear),
            norm1: nn::layer_norm(&path / "norm1", vec![width], Default::default()),
            expand: nn::linear(&path / "expand", width, 4 * width, linear),
            contract: nn::linear(&path / "contract", 4 * width, width, linear),
            norm2: nn::layer_norm(&path / "norm2", vec![width], Default::default()),
            heads: config.heads,
            dropout: config.dropout,
        }
    }

    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let (batch, time, width) = x.size3().unwrap();
        let mut qkv = x
            .apply(&self.qkv)
            .view([batch, time, 3, self.heads, width / self.heads])
            .permute([2, 0, 3, 1, 4])
            .unbind(0);
        if self.rotary {
            qkv[0] = rotate(&qkv[0]);
            qkv[1] = rotate(&qkv[1]);
        }
        let p = if train { self.dropout } else { 0. };
        let attention = Tensor::scaled_dot_product_attention(
            &qkv[0],
            &qkv[1],
            &qkv[2],
            None::<&Tensor>,
            p,
            true,
            None,
            false,
        );
        let mixed = attention.transpose(1, 2).reshape([batch, time, width]);
        let x = (x + mixed.apply(&self.projection).dropout(p, train)).apply(&self.norm1);
        let hidden = x.apply(&self.expand).gelu("tanh").apply(&self.contract);
        (x + hidden.dropout(p, train)).apply(&self.norm2)
    }
}

pub struct Gpt1 {
    rotary: bool,
    passes: usize,
    tokens: nn::Embedding,
    positions: nn::Embedding,
    blocks: Vec<Block>,
    dropout: f64,
    context: i64,
}

impl Gpt1 {
    pub fn new(path: nn::Path, config: &Config) -> Self {
        let embedding = nn::EmbeddingConfig {
            ws_init: INIT,
            ..Default::default()
        };
        Self {
            rotary: config.rotary,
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

    pub fn forward(&self, ids: &Tensor, train: bool, last_only: bool) -> Tensor {
        let time = ids.size()[1];
        let positions = Tensor::arange(time, (Kind::Int64, ids.device()));
        let mut x = ids.apply(&self.tokens);
        if !self.rotary {
            x = x + positions.apply(&self.positions);
        }
        x = x.dropout(self.dropout, train);
        for _ in 0..self.passes {
            for block in &self.blocks {
                x = block.forward(&x, train);
            }
        }
        if last_only {
            x = x.narrow(1, time - 1, 1);
        }
        x.linear(&self.tokens.ws, None::<&Tensor>)
    }

    pub fn loss(&self, window: &Tensor, train: bool) -> Tensor {
        let length = window.size()[1] - 1;
        let logits = self.forward(&window.narrow(1, 0, length), train, false);
        logits
            .flatten(0, 1)
            .cross_entropy_for_logits(&window.narrow(1, 1, length).reshape([-1]))
    }

    pub fn sample(&self, mut ids: Tensor, count: usize, temperature: f64, top_k: i64) -> Tensor {
        for _ in 0..count {
            let current = ids.size()[1];
            let input = ids.narrow(
                1,
                (current - self.context).max(0),
                current.min(self.context),
            );
            let scores = self.forward(&input, false, true).squeeze_dim(1) / temperature;
            let (scores, indices) = scores.topk(top_k, -1, true, true);
            let choice = scores.softmax(-1, Kind::Float).multinomial(1, false);
            ids = Tensor::cat(&[ids, indices.gather(1, &choice, false)], 1);
        }
        ids
    }
}
