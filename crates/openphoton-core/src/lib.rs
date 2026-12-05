//! Core pure-Rust tensor, reverse-mode autograd, Transformer primitives, and KV-cache engine.

pub mod checkpoint;
pub mod kv_cache;
pub mod rng;
pub mod tensor;

pub use checkpoint::{load_checkpoint, save_checkpoint, NamedTensor};
pub use kv_cache::{KvCache, KvStats, LayerKvCache};
pub use rng::Rng;
pub use tensor::{apply_rope_slice, MaskMode, Tensor};

pub fn crate_name() -> &'static str {
    "openphoton-core"
}
