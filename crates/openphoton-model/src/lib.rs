//! Baseline Transformer and PHOTON hierarchical autoregressive model (`HierGen` & `RecGen`).

pub mod baseline;
pub mod block;
pub mod photon;

pub use baseline::{sample_last_logit, BaselineConfig, BaselineTransformer};
pub use block::{BlockConfig, TransformerBlock};
pub use photon::{
    ContextChunker, ContextConverter, DecoderLevel, EncoderLevel, PhotonConfig,
    PhotonForwardOutput, PhotonModel,
};

pub fn crate_name() -> &'static str {
    "openphoton-model"
}
