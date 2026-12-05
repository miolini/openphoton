//! HuggingFace Llama-architecture `config.json` parser.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct LlamaHfConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
}

fn default_rms_eps() -> f64 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_true() -> bool {
    true
}
fn default_eos() -> u32 {
    2
}
fn default_max_pos() -> usize {
    8192
}

impl LlamaHfConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}
