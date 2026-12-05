//! Apple Silicon Metal-accelerated real pretrained Transformer & PHOTON-converted engine.

pub mod config;
pub mod engine;
pub mod stq;

pub use config::LlamaHfConfig;
pub use engine::{ExecutionMode, GenerationResult, MetalPhotonEngine};
pub use stq::{
    mlx_affine_8bit_matvec, mlx_affine_8bit_row, stq_decode_dense, stq_matvec, StqCodebook,
};
