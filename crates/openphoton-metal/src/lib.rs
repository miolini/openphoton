//! Apple Silicon Metal-accelerated real pretrained Transformer & PHOTON-converted engine.

pub mod config;
pub mod engine;
pub mod metal_gpu;
pub mod photon_derived;
pub mod photon_train_gpu;
pub mod qwen4;
pub mod qwen4_gpu;
pub mod stq;

pub use config::LlamaHfConfig;
pub use engine::{ExecutionMode, GenerationResult, MetalPhotonEngine};
pub use photon_derived::{
    default_distill_corpus, distill_qwen4_to_photon, DistillReport, PhotonShell, PhotonShellConfig,
    Qwen4PhotonDerivedEngine,
};
pub use photon_train_gpu::{distill_qwen4_to_photon_gpu, TeacherChunkCache};
pub use qwen4::{CoarseTrunkState, LoopManifest, Qwen4PhotonEngine};
pub use stq::{
    mlx_affine_8bit_matvec, mlx_affine_8bit_row, stq_decode_dense, stq_matvec, StqCodebook,
};
