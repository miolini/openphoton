//! Pure-Rust OpenAI-compatible HTTP inference server for OpenPhoton & `prime-agent` integration.

pub mod json;
pub mod metrics;
pub mod server;

pub use metrics::{ModelMetrics, ServerMetrics};
pub use server::{
    http_request, prime_agent_models_json, serve_blocking, start_server, start_server_with_backend,
    InferenceBackend, ModelBlueprint, ServerHandle, MODEL_BASELINE, MODEL_HIERGEN, MODEL_RECGEN,
};

pub fn crate_name() -> &'static str {
    "openphoton-serve"
}
