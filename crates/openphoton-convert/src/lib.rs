//! Transformer-to-PHOTON conversion strategies (H1-H4) and two-stage distillation pipeline.

pub mod distill;
pub mod strategies;

pub use distill::{convert_and_distill, ConversionReport, DistillConfig};
pub use strategies::{
    structural_convert, ConversionStrategy, DynamicSemanticChunker, HybridSurgeryModel,
};

pub fn crate_name() -> &'static str {
    "openphoton-convert"
}
