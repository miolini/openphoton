//! Training loop, PHOTON objective (`L_token + alpha * L_rec`), AdamW optimizer, and tokenizer.

pub mod optim;
pub mod tokenizer;
pub mod trainer;

pub use optim::{AdamW, AdamWConfig};
pub use tokenizer::ByteTokenizer;
pub use trainer::{sample_window, train_baseline, train_photon, StepMetrics, TrainConfig};

pub fn crate_name() -> &'static str {
    "openphoton-train"
}
