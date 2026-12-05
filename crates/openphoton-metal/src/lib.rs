//! Apple Silicon Metal-accelerated real pretrained Transformer & PHOTON-converted engine.

pub mod config;
pub mod engine;

pub use config::LlamaHfConfig;
pub use engine::{ExecutionMode, GenerationResult, MetalPhotonEngine};
