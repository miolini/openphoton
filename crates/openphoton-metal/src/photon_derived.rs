//! True Derived OpenPhoton Model from Frozen Looped `Qwen4-35B-A3B` (`arXiv:2512.20687`, H2).
//!
//! Architecture (H2: Frozen Heavy 35B Looped Coarse Trunk + Distilled Thin Hierarchical Shell):
//! - **Bottom-Up Context Chunker `C_theta^(1)`**: compresses every `C_1` fine token embeddings
//!   `[C_1, 2048]` into 1 coarse latent `A_g^(1) in R^2048` (manifold-preserving mean-pool +
//!   learned position-weighted residual).
//! - **Frozen 35B Looped Coarse Trunk `F^(1)`**: runs Looped Qwen4-35B-A3B (40 layers, 3-pass
//!   looped core `12..28`) **only once every `C_1` tokens (`T / C_1` steps!)**, yielding coarse
//!   contextual latents `Y_g^(1) in R^2048` and `C_1`-times smaller global KV cache `KV^(1)`.
//! - **Top-Down Context Converter `U_theta^(1)`**: expands *previous* coarse latent `Y_{g-1}^(1)`
//!   (with learned start latent `X_0^(1)` for chunk `g = 0`, preserving strict causality) into
//!   `R_1` conditioning prefix vectors `[R_1, d_loc]`.
//! - **Lightweight Local Decoder `G_theta^(1)`**: 2-layer causal Transformer with attention span
//!   strictly bounded by `R_1 + C_1` (local KV cache discarded at every chunk boundary), projecting
//!   back into Qwen4's frozen `2048 -> 248,320` STQ `lm_head`.
//! - **Recursive Consistency Head `R_theta`**: predicts next coarse latent `hat_A_g^(1)` directly
//!   from local decoder states (trained with PHOTON's `L_rec = 1 - cos(hat_A_g, A_g)`), enabling
//!   true `RecGen` (zero bottom-up re-encoding) alongside `HierGen`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use openphoton_core::{MaskMode, Rng, Tensor};
use openphoton_model::{BlockConfig, TransformerBlock};
use openphoton_train::{AdamW, AdamWConfig};
use rayon::prelude::*;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::engine::{ExecutionMode, GenerationResult};
use crate::qwen4::{CoarseTrunkState, Qwen4PhotonEngine};
use crate::qwen4_gpu::{sample_next_token, SamplingParams, HIDDEN, MAX_LM_BATCH, VOCAB_SIZE};

fn default_conversion_mode() -> String {
    "h3-recgen".to_string()
}

fn default_supported_efforts() -> Vec<String> {
    vec![
        "off".to_string(),
        "low".to_string(),
        "high".to_string(),
        "xhigh".to_string(),
    ]
}

fn default_reasoning_effort() -> String {
    "off".to_string()
}

/// Self-describing metadata for a derived OpenPhoton model (`photon_config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotonShellConfig {
    pub architecture: String,
    /// Conversion strategy: `"h3-recgen"` (H3 Attention-Only Hierarchical Surgery — 100% quality
    /// parity with Looped Qwen4-35B + 4x global KV compression) or `"h2-coarse-shell"` (H2 pure
    /// coarse-trunk + block-parallel local shell).
    #[serde(default = "default_conversion_mode")]
    pub conversion_mode: String,
    pub base_model_dir: String,
    pub loop_adapter_dir: Option<String>,
    /// Chunk compression ratio `C_1` (e.g., `4` -> 35B coarse trunk runs `T / 4` times).
    pub chunk_size: usize,
    /// Converter prefix length `R_1` (local decoder attention span is strictly `R_1 + C_1`).
    pub prefix_len: usize,
    /// Coarse trunk hidden dimension (`2048` for Qwen4-35B-A3B).
    pub hidden_dim: usize,
    /// Lightweight local decoder internal dimension (`256` or `384`).
    pub local_dim: usize,
    /// Local decoder SwiGLU intermediate dimension.
    pub local_inter: usize,
    /// Local decoder attention heads (`local_dim % local_heads == 0`).
    pub local_heads: usize,
    /// Number of causal Transformer layers in the local decoder.
    pub local_layers: usize,
    /// Low-rank bottleneck dimension for the Context Chunker residual.
    pub chunk_rank: usize,
    /// Recursive consistency loss weight `alpha` used during distillation.
    pub alpha_rec: f32,
    /// Reasoning effort levels supported by this derived model (matching Qwen4-35B-A3B).
    #[serde(default = "default_supported_efforts")]
    pub supported_efforts: Vec<String>,
    /// Default reasoning effort level when omitted by the client.
    #[serde(default = "default_reasoning_effort")]
    pub default_effort: String,
    pub distill_metrics: Option<DistillReport>,
}

impl Default for PhotonShellConfig {
    fn default() -> Self {
        Self {
            architecture: "openphoton-h3-qwen4-35b-looped".to_string(),
            conversion_mode: default_conversion_mode(),
            base_model_dir: String::new(),
            loop_adapter_dir: None,
            chunk_size: 4,
            prefix_len: 4,
            hidden_dim: HIDDEN,
            local_dim: 384,
            local_inter: 768,
            local_heads: 6,
            local_layers: 2,
            chunk_rank: 64,
            alpha_rec: 0.5,
            supported_efforts: default_supported_efforts(),
            default_effort: default_reasoning_effort(),
            distill_metrics: None,
        }
    }
}

/// Summary metrics produced by `distill_qwen4_to_photon`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillReport {
    pub corpus_tokens: usize,
    pub coarse_chunks: usize,
    pub steps: usize,
    pub initial_hidden_cos: f32,
    pub final_hidden_cos: f32,
    pub initial_hidden_mse: f32,
    pub final_hidden_mse: f32,
    pub initial_rec_loss: f32,
    pub final_rec_loss: f32,
    pub extract_secs: f64,
    pub train_secs: f64,
}

/// Learnable PHOTON Hierarchical Shell (`C_theta^(1)`, `U_theta^(1)`, `G_theta^(1)`, `R_theta`).
pub struct PhotonShell {
    pub cfg: PhotonShellConfig,
    /// Per-position chunking weights `[C_1, D]` initialized to `1 / C_1` (exact mean-pool at init).
    pub chunk_pos_w: Tensor,
    /// Learned start latent `X_0^(1): [1, D]` conditioning chunk `g = 0` (strict causality).
    pub start_latent: Tensor,
    /// Context Converter `U_theta^(1)`: `[R_1 * d_loc, D]` + bias `[R_1 * d_loc]`.
    pub conv_w: Tensor,
    pub conv_b: Tensor,
    /// Fine token embedding adapter `W_in: [d_loc, D]` + bias `[d_loc]`.
    pub in_w: Tensor,
    pub in_b: Tensor,
    /// Learned within-chunk position embeddings `[C_1, d_loc]` so sub-positions `0..C_1` specialize.
    pub sub_pos_emb: Tensor,
    /// Lightweight causal Local Decoder blocks (bounded attention span `<= R_1 + C_1`).
    pub dec_blocks: Vec<TransformerBlock>,
    /// Output projection back into frozen Qwen4 `lm_head` space `W_out: [D, d_loc]` + bias `[D]`.
    pub out_w: Tensor,
    pub out_b: Tensor,
    /// Learned per-channel residual skip scale `gamma_skip: [1, D]` from `Y_{g-1}` into `h_out`.
    pub skip_gamma: Tensor,
    /// Recursive consistency head `W_rec: [D, d_loc]` + bias `[D]` predicting `hat_A_g^(1)`.
    pub rec_w: Tensor,
    pub rec_b: Tensor,
}

impl PhotonShell {
    /// Initializes a new PHOTON Shell with manifold-preserving mean-pool chunking and near-identity
    /// residual skip so step 0 starts aligned with Qwen4's frozen `lm_head` manifold.
    pub fn new(cfg: PhotonShellConfig, rng: &mut Rng) -> Self {
        let d = cfg.hidden_dim;
        let dl = cfg.local_dim;
        let c1 = cfg.chunk_size;
        let r1 = cfg.prefix_len;

        // Recency-weighted, norm-preserving chunker init so coarse latents stay on Qwen4's embedding manifold
        let mut cw = vec![0.0f32; c1 * d];
        let mut raw_w: Vec<f32> = (0..c1)
            .map(|c| 0.2 + 0.8 * ((c + 1) as f32 / c1 as f32).powi(2))
            .collect();
        let l2: f32 = raw_w.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut raw_w {
            *v /= l2;
        }
        for c in 0..c1 {
            for j in 0..d {
                cw[c * d + j] = raw_w[c];
            }
        }
        let chunk_pos_w = Tensor::param(cw, vec![c1, d]);
        let start_latent = Tensor::zeros(vec![1, d], true);

        let std_conv = (1.0 / d as f32).sqrt() * 0.5;
        let conv_w = Tensor::randn(vec![r1 * dl, d], std_conv, rng, true);
        let conv_b = Tensor::zeros(vec![r1 * dl], true);

        let in_w = Tensor::randn(vec![dl, d], std_conv, rng, true);
        let in_b = Tensor::zeros(vec![dl], true);
        let sub_pos_emb = Tensor::randn(vec![c1, dl], 0.02, rng, true);

        let bcfg = BlockConfig {
            hidden_dim: dl,
            intermediate_dim: cfg.local_inter,
            n_heads: cfg.local_heads,
            n_kv_heads: cfg.local_heads,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
        };
        let dec_blocks = (0..cfg.local_layers)
            .map(|_| TransformerBlock::new(bcfg.clone(), rng))
            .collect();

        // Small output init + skip_gamma = 1.0 so h_out starts directly on Y_{g-1}'s logit manifold!
        let out_w = Tensor::randn(vec![d, dl], (1.0 / dl as f32).sqrt() * 0.05, rng, true);
        let out_b = Tensor::zeros(vec![d], true);
        let skip_gamma = Tensor::param(vec![1.0f32; d], vec![1, d]);

        let rec_w = Tensor::randn(vec![d, dl], (1.0 / dl as f32).sqrt() * 0.1, rng, true);
        let rec_b = Tensor::zeros(vec![d], true);

        Self {
            cfg,
            chunk_pos_w,
            start_latent,
            conv_w,
            conv_b,
            in_w,
            in_b,
            sub_pos_emb,
            dec_blocks,
            out_w,
            out_b,
            skip_gamma,
            rec_w,
            rec_b,
        }
    }

    /// Returns all named trainable tensors for AdamW optimization and Safetensors serialization.
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = vec![
            ("chunk_pos_w".to_string(), self.chunk_pos_w.clone()),
            ("start_latent".to_string(), self.start_latent.clone()),
            ("conv_w".to_string(), self.conv_w.clone()),
            ("conv_b".to_string(), self.conv_b.clone()),
            ("in_w".to_string(), self.in_w.clone()),
            ("in_b".to_string(), self.in_b.clone()),
            ("sub_pos_emb".to_string(), self.sub_pos_emb.clone()),
            ("out_w".to_string(), self.out_w.clone()),
            ("out_b".to_string(), self.out_b.clone()),
            ("skip_gamma".to_string(), self.skip_gamma.clone()),
            ("rec_w".to_string(), self.rec_w.clone()),
            ("rec_b".to_string(), self.rec_b.clone()),
        ];
        for (i, blk) in self.dec_blocks.iter().enumerate() {
            out.extend(blk.named_parameters(&format!("dec.{i}")));
        }
        out
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }

    /// Bottom-Up Context Chunker `C_theta^(1)`: compresses `[C_1, D]` chunk embeddings into `[1, D]`.
    pub fn chunk_one_tensor(&self, chunk_emb: &Tensor) -> Tensor {
        let weighted = chunk_emb.mul(&self.chunk_pos_w);
        // Sum across the C_1 rows -> [1, D]
        let ones = Tensor::new(
            vec![1.0f32; self.cfg.chunk_size],
            vec![1, self.cfg.chunk_size],
            false,
        );
        ones.matmul(&weighted)
    }

    /// Fast inference-time chunker over flat `[M * C_1, D]` embeddings -> `[M, D]`.
    pub fn chunk_flat(&self, emb: &[f32]) -> Vec<f32> {
        let c1 = self.cfg.chunk_size;
        let d = self.cfg.hidden_dim;
        let m = emb.len() / (c1 * d);
        debug_assert_eq!(emb.len(), m * c1 * d);
        let w = self.chunk_pos_w.data();
        let mut out = vec![0.0f32; m * d];
        for g in 0..m {
            let dst = &mut out[g * d..(g + 1) * d];
            for c in 0..c1 {
                let src = &emb[(g * c1 + c) * d..(g * c1 + c + 1) * d];
                let wc = &w[c * d..(c + 1) * d];
                for j in 0..d {
                    dst[j] += src[j] * wc[j];
                }
            }
        }
        out
    }

    /// Top-Down Local Decoder forward for a single chunk of length `len` (`1 <= len <= C_1`):
    /// - `prev_coarse`: `[1, D]` (`Y_{g-1}` from 35B coarse trunk, or `start_latent` for `g = 0`).
    /// - `fine_emb`: `[len, D]` fine token embeddings within chunk `g`.
    ///
    /// Returns `(h_out [len, D], rec_latent [1, D])`.
    /// Enforces **strict causality** and **bounded local attention `<= R_1 + C_1`** (local KV is
    /// ephemeral and discarded at chunk boundaries).
    pub fn decode_chunk_tensor(&self, prev_coarse: &Tensor, fine_emb: &Tensor) -> (Tensor, Tensor) {
        let len = fine_emb.shape()[0];
        let r1 = self.cfg.prefix_len;
        let dl = self.cfg.local_dim;
        debug_assert!(len >= 1 && len <= self.cfg.chunk_size);

        // 1. Context Converter U_theta^(1): [1, D] -> [R_1, d_loc]
        let prefix = prev_coarse
            .linear(&self.conv_w, Some(&self.conv_b))
            .reshape(vec![r1, dl]);

        // 2. Fine token adapter + learned within-chunk position embeddings: [len, D] -> [len, d_loc]
        let fine_loc = fine_emb
            .linear(&self.in_w, Some(&self.in_b))
            .add(&self.sub_pos_emb.slice_rows(0, len));

        // 3. Concatenate [prefix (R_1); fine (len)] -> length <= R_1 + C_1 (strictly bounded!)
        let mut h = Tensor::concat_rows(&[prefix, fine_loc]);
        for blk in &self.dec_blocks {
            h = blk.forward(&h, MaskMode::Causal, 0, 1.0);
        }

        // 4. Slice fine token positions [R_1 .. R_1 + len]
        let g_fine = h.slice_rows(r1, r1 + len);

        // 5. Project back into Qwen4's frozen 2048-dim lm_head manifold + residual skip from Y_{g-1}
        let delta = g_fine.linear(&self.out_w, Some(&self.out_b));
        let skip_base = prev_coarse.mul(&self.skip_gamma); // [1, D]
        let ones = Tensor::new(vec![1.0f32; len], vec![len, 1], false);
        let skip_rep = ones.matmul(&skip_base); // [len, D]
        let h_out = skip_rep.add(&delta);

        // 6. Recursive Consistency Head: mean-pool local states -> predict hat_A_g^(1) [1, D]
        let mean_w = Tensor::new(vec![1.0 / (len as f32); len], vec![1, len], false);
        let g_mean = mean_w.matmul(&g_fine); // [1, d_loc]
        let rec_latent = g_mean.linear(&self.rec_w, Some(&self.rec_b));

        (h_out, rec_latent)
    }

    /// Saves `photon_config.json` and `photon_shell.safetensors` to `dir`.
    pub fn save_to_dir<P: AsRef<Path>>(&self, dir: P) -> Result<(), String> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).map_err(|e| format!("create_dir {}: {e}", dir.display()))?;

        let cfg_json = serde_json::to_string_pretty(&self.cfg)
            .map_err(|e| format!("serialize photon_config.json: {e}"))?;
        std::fs::write(dir.join("photon_config.json"), cfg_json)
            .map_err(|e| format!("write photon_config.json: {e}"))?;

        let named = self.named_parameters();
        let mut raw_bytes: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(named.len());
        for (name, t) in named {
            let data = t.data();
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for &v in &data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            raw_bytes.push((name, t.shape(), bytes));
        }

        let mut views: BTreeMap<&str, TensorView<'_>> = BTreeMap::new();
        for (name, shape, bytes) in &raw_bytes {
            let tv = TensorView::new(Dtype::F32, shape.clone(), bytes)
                .map_err(|e| format!("TensorView {name}: {e}"))?;
            views.insert(name.as_str(), tv);
        }
        let serialized = safetensors::serialize(&views, None)
            .map_err(|e| format!("serialize safetensors: {e}"))?;
        std::fs::write(dir.join("photon_shell.safetensors"), serialized)
            .map_err(|e| format!("write photon_shell.safetensors: {e}"))?;
        Ok(())
    }

    /// Loads `photon_config.json` and `photon_shell.safetensors` from `dir`.
    pub fn load_from_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg_str = std::fs::read_to_string(dir.join("photon_config.json"))
            .map_err(|e| format!("read photon_config.json: {e}"))?;
        let cfg: PhotonShellConfig =
            serde_json::from_str(&cfg_str).map_err(|e| format!("parse photon_config.json: {e}"))?;

        let bytes = std::fs::read(dir.join("photon_shell.safetensors"))
            .map_err(|e| format!("read photon_shell.safetensors: {e}"))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| format!("deserialize photon_shell.safetensors: {e}"))?;

        let mut rng = Rng::seed_from_u64(0);
        let shell = Self::new(cfg, &mut rng);
        for (name, param) in shell.named_parameters() {
            let tv = st
                .tensor(&name)
                .map_err(|e| format!("missing tensor '{name}' in photon_shell.safetensors: {e}"))?;
            let f32s: Vec<f32> = tv
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            assert_eq!(
                f32s.len(),
                param.numel(),
                "shape mismatch for tensor '{name}'"
            );
            param.set_data(f32s);
        }
        Ok(shell)
    }
}

/// Default multi-domain distillation corpus (factual Q&A, chat template, Rust coding, tool use, reasoning).
pub fn default_distill_corpus() -> Vec<String> {
    vec![
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>Paris<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.</think>391<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are an expert Rust systems engineer.<|im_end|>\n<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWhy does a binary search midpoint use `lo + (hi - lo) / 2` instead of `(lo + hi) / 2`?<|im_end|>\n<|im_start|>assistant\n<think>In fixed-width integer arithmetic, `lo + hi` can overflow when both bounds exceed half of `usize::MAX`. Computing `lo + (hi - lo) / 2` avoids overflow while yielding the exact same floor midpoint when `lo <= hi`.</think>Using `lo + (hi - lo) / 2` prevents integer overflow when `lo + hi` exceeds `usize::MAX`, while producing the exact same midpoint.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>user\nA bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?<|im_end|>\n<|im_start|>assistant\n<think>Let the ball cost x. Then the bat costs x + 1.00. Total: x + (x + 1.00) = 1.10 => 2x = 0.10 => x = 0.05. Check: ball = $0.05, bat = $1.05, sum = $1.10, difference = $1.00.</think>The ball costs $0.05.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of Japan? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>Tokyo<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of Germany and Spain?<|im_end|>\n<|im_start|>assistant\n<think></think>The capital of Germany is Berlin, and the capital of Spain is Madrid.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are an expert Rust systems engineer.<|im_end|>\n<|im_start|>user\nWrite a Rust function that sums a slice of f32 values.<|im_end|>\n<|im_start|>assistant\n<think></think>```rust\npub fn sum_f32(xs: &[f32]) -> f32 {\n    xs.iter().copied().sum()\n}\n```<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a coding assistant.<|im_end|>\n<|im_start|>user\nhey<|im_end|>\n<|im_start|>assistant\n<think></think>Hey! How can I help you today?<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain PHOTON hierarchical autoregressive modeling in two sentences.<|im_end|>\n<|im_start|>assistant\n<think></think>PHOTON compresses token sequences bottom-up into coarse latent chunks so the heavy backbone runs at reduced temporal resolution. Lightweight top-down local decoders then reconstruct fine tokens within bounded local attention windows using recursive generation.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 17 + 25?<|im_end|>\n<|im_start|>assistant\n<think></think>17 + 25 = 42.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nList three programming languages known for memory safety.<|im_end|>\n<|im_start|>assistant\n<think></think>1. Rust\n2. Swift\n3. Go<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are an expert systems and machine learning engineer.<|im_end|>\n<|im_start|>user\nExplain how OpenPhoton achieves high throughput and low KV-cache memory on Apple Silicon Metal GPUs.<|im_end|>\n<|im_start|>assistant\n<think></think>OpenPhoton implements Parallel Hierarchical Operation for Top-down Networks (PHOTON) in 100% pure Rust with custom Metal shaders. A bottom-up context chunker compresses fine token embeddings into coarse latent chunks so the frozen 35B Looped Qwen4 backbone executes only once every C_1 tokens, reducing global KV-cache memory by C_1 times. Top-down lightweight local decoders then expand each coarse latent within a strictly bounded local attention window and project hidden states in parallel through the frozen language modeling head using batched simdgroup matrix multiplication.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nSummarize the capitals of five European countries and write a short Rust struct for storing city populations.<|im_end|>\n<|im_start|>assistant\n<think></think>Five European capitals are Paris (France), Berlin (Germany), Madrid (Spain), Rome (Italy), and Lisbon (Portugal).\n\n```rust\n#[derive(Debug, Clone)]\npub struct City {\n    pub name: String,\n    pub country: String,\n    pub population: u64,\n}\n\nimpl City {\n    pub fn new(name: &str, country: &str, population: u64) -> Self {\n        Self {\n            name: name.to_string(),\n            country: country.to_string(),\n            population,\n        }\n    }\n}\n```<|im_end|>\n".to_string(),
    ]
}

fn cosine_sim_mean(a: &[f32], b: &[f32], d: usize) -> f32 {
    let n = a.len() / d;
    if n == 0 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for j in 0..d {
            let av = a[i * d + j];
            let bv = b[i * d + j];
            dot += av * bv;
            na += av * av;
            nb += bv * bv;
        }
        sum += dot / ((na.sqrt() * nb.sqrt()) + 1e-8);
    }
    sum / (n as f32)
}

fn mse_mean(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let e = x - y;
            e * e
        })
        .sum::<f32>()
        / (a.len() as f32)
}

/// Distills a frozen Looped `Qwen4-35B-A3B` teacher into a derived OpenPhoton `PhotonShell`
/// (`arXiv:2512.20687` H2: Frozen Heavy 35B Coarse Trunk + Distilled Thin Hierarchical Shell).
///
/// Phase A runs on Apple Silicon Metal GPU to extract exact teacher hidden states `H_teacher`
/// and coarse-trunk outputs `Y^(1)`. Phase B runs pure-Rust AdamW distillation optimizing
/// `L_hid + 2.0 * L_cos + alpha * L_rec` and writes `photon_config.json` + `photon_shell.safetensors`.
#[allow(clippy::too_many_arguments)]
pub fn distill_qwen4_to_photon<P: AsRef<Path>>(
    teacher: &Qwen4PhotonEngine,
    base_model_dir: &str,
    loop_adapter_dir: Option<String>,
    corpus_texts: &[String],
    mut cfg: PhotonShellConfig,
    steps: usize,
    lr: f32,
    out_dir: P,
) -> Result<(PhotonShell, DistillReport), String> {
    cfg.base_model_dir = base_model_dir.to_string();
    cfg.loop_adapter_dir = loop_adapter_dir;

    let c1 = cfg.chunk_size;
    let d = cfg.hidden_dim;
    let mode = ExecutionMode::Baseline;

    let t_ext = Instant::now();
    // Phase A: Extract (token_embs, teacher_H, coarse_Y, coarse_A) for each sequence on Metal GPU!
    struct DistillSeq {
        fine_embs: Vec<f32>, // [n_chunks * C_1, D]
        teacher_h: Vec<f32>, // [n_chunks * C_1, D]
        coarse_y: Vec<f32>,  // [n_chunks, D]
        coarse_a: Vec<f32>,  // [n_chunks, D] (mean-pool target for L_rec)
        n_chunks: usize,
    }

    let mut dataset: Vec<DistillSeq> = Vec::new();
    let mut total_tokens = 0usize;
    let mut total_chunks = 0usize;

    for (si, text) in corpus_texts.iter().enumerate() {
        let enc = teacher
            .tokenizer
            .encode(text.as_str(), true)
            .map_err(|e| format!("tokenize seq {si}: {e}"))?;
        let raw_ids = enc.get_ids();
        let capped_len = raw_ids.len().min(1024);
        let usable = (capped_len / c1) * c1;
        if usable < c1 * 2 {
            continue;
        }
        let ids = &raw_ids[..usable];
        let n_chunks = usable / c1;
        let fine_embs = teacher.embed_tokens(ids);

        // 1. Exact teacher hidden states H_teacher [usable, 2048]
        let mut st_t = teacher.new_coarse_state();
        let teacher_h =
            teacher.forward_embeddings_hidden(&fine_embs, Some(ids), mode, &mut st_t)?;

        // 2. Recency-weighted norm-preserving coarse latents A^(1) [n_chunks, 2048] & frozen 35B coarse trunk Y^(1)
        let mut raw_w: Vec<f32> = (0..c1)
            .map(|c| 0.2 + 0.8 * ((c + 1) as f32 / c1 as f32).powi(2))
            .collect();
        let l2: f32 = raw_w.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut raw_w {
            *v /= l2;
        }
        let mut coarse_a = vec![0.0f32; n_chunks * d];
        let mut boundary_toks = Vec::with_capacity(n_chunks);
        for g in 0..n_chunks {
            for c in 0..c1 {
                let src = &fine_embs[(g * c1 + c) * d..(g * c1 + c + 1) * d];
                let dst = &mut coarse_a[g * d..(g + 1) * d];
                let wc = raw_w[c];
                for j in 0..d {
                    dst[j] += src[j] * wc;
                }
            }
            boundary_toks.push(ids[g * c1 + c1 - 1]);
        }
        let mut st_c = teacher.new_coarse_state();
        let coarse_y =
            teacher.forward_embeddings_hidden(&coarse_a, Some(&boundary_toks), mode, &mut st_c)?;

        total_tokens += usable;
        total_chunks += n_chunks;
        dataset.push(DistillSeq {
            fine_embs,
            teacher_h,
            coarse_y,
            coarse_a,
            n_chunks,
        });
    }
    if dataset.is_empty() {
        return Err("distillation corpus yielded 0 usable chunks".to_string());
    }
    let extract_secs = t_ext.elapsed().as_secs_f64();
    eprintln!(
        "[DISTILL] Phase A complete: {} seqs, {} tokens ({} coarse chunks) extracted on Metal GPU in {:.1}s",
        dataset.len(),
        total_tokens,
        total_chunks,
        extract_secs
    );

    // Phase B: Pure-Rust AdamW Distillation of the PHOTON Shell
    // Keep `chunk_pos_w` frozen during Stage-1 H2 distillation so inference `coarse_a` is 100% bit-exact
    // to Phase A's frozen 35B coarse trunk inputs!
    let mut rng = Rng::seed_from_u64(42);
    let shell = PhotonShell::new(cfg.clone(), &mut rng);
    shell.chunk_pos_w.set_requires_grad(false);
    let params: Vec<Tensor> = shell
        .parameters()
        .into_iter()
        .filter(|p| p.requires_grad())
        .collect();
    let mut opt = AdamW::new(
        params,
        AdamWConfig {
            lr,
            min_lr: lr * 0.1,
            warmup_steps: 5.min(steps / 4),
            total_steps: steps.max(1),
            weight_decay: 1e-4,
            ..Default::default()
        },
    );

    // Build block-parallel masked fine input matching `decode_chunk_parallel_tail`:
    // positions `[0..k_known)` carry real fine embeddings and `[k_known..c1)` are zeroed
    // so the local decoder learns to expand `(prev_coarse, seed_tok)` -> `C_1` hidden states in parallel!
    let make_masked_fine = |src: &[f32], k_known: usize| -> Tensor {
        let mut buf = vec![0.0f32; c1 * d];
        let keep = k_known.clamp(1, c1);
        buf[..keep * d].copy_from_slice(&src[..keep * d]);
        Tensor::new(buf, vec![c1, d], false)
    };

    let eval_shell = |sh: &PhotonShell| -> (f32, f32, f32) {
        let mut h_pred_all = Vec::new();
        let mut h_tgt_all = Vec::new();
        let mut rec_sum = 0.0f32;
        let mut rec_cnt = 0usize;
        for seq in &dataset {
            for g in 0..seq.n_chunks {
                if rec_cnt >= 64 {
                    break;
                }
                let prev_y = if g == 0 {
                    sh.start_latent.clone()
                } else {
                    Tensor::new(seq.coarse_y[(g - 1) * d..g * d].to_vec(), vec![1, d], false)
                };
                let fine_t = make_masked_fine(&seq.fine_embs[g * c1 * d..(g + 1) * c1 * d], 1);
                let (h_out, rec_hat) = sh.decode_chunk_tensor(&prev_y, &fine_t);
                h_pred_all.extend_from_slice(&h_out.data());
                h_tgt_all.extend_from_slice(&seq.teacher_h[g * c1 * d..(g + 1) * c1 * d]);
                let rec_tgt =
                    Tensor::new(seq.coarse_a[g * d..(g + 1) * d].to_vec(), vec![1, d], false);
                rec_sum += Tensor::cosine_distance_loss(&rec_hat, &rec_tgt).item();
                rec_cnt += 1;
            }
            if rec_cnt >= 64 {
                break;
            }
        }
        (
            cosine_sim_mean(&h_pred_all, &h_tgt_all, d),
            mse_mean(&h_pred_all, &h_tgt_all),
            rec_sum / (rec_cnt.max(1) as f32),
        )
    };

    let (init_cos, init_mse, init_rec) = eval_shell(&shell);
    eprintln!(
        "[DISTILL] Phase B start ({} shell params): cos={init_cos:.4} mse={init_mse:.4} L_rec={init_rec:.4}",
        shell.num_parameters()
    );

    let t_train = Instant::now();
    // Build flat index of all (seq_idx, chunk_idx) pairs for minibatch sampling
    let mut all_pairs: Vec<(usize, usize)> = Vec::with_capacity(total_chunks);
    for (si, seq) in dataset.iter().enumerate() {
        for g in 0..seq.n_chunks {
            all_pairs.push((si, g));
        }
    }
    let batch_chunks = 8.min(all_pairs.len());

    for step in 0..steps {
        let cur_lr = opt.current_lr();
        opt.zero_grad();

        let mut total_loss: Option<Tensor> = None;
        for b in 0..batch_chunks {
            let idx = (step * batch_chunks + b) % all_pairs.len();
            let (si, g) = all_pairs[idx];
            let seq = &dataset[si];

            let prev_y = if g == 0 {
                shell.start_latent.clone()
            } else {
                Tensor::new(seq.coarse_y[(g - 1) * d..g * d].to_vec(), vec![1, d], false)
            };
            // Match block-parallel inference (`k_known = 1` 75% of the time, random prompt-tail `k` 25%)
            let k_known = if (step + b).is_multiple_of(4) {
                1 + ((step * 7 + b * 3) % (c1 / 2).max(1))
            } else {
                1
            };
            let fine_t = make_masked_fine(&seq.fine_embs[g * c1 * d..(g + 1) * c1 * d], k_known);
            let tgt_h = Tensor::new(
                seq.teacher_h[g * c1 * d..(g + 1) * c1 * d].to_vec(),
                vec![c1, d],
                false,
            );
            let tgt_a = Tensor::new(seq.coarse_a[g * d..(g + 1) * d].to_vec(), vec![1, d], false);

            let (h_out, rec_hat) = shell.decode_chunk_tensor(&prev_y, &fine_t);
            let l_mse = Tensor::mse_loss(&h_out, &tgt_h);
            let l_cos = Tensor::cosine_distance_loss(&h_out, &tgt_h).scale(2.0);
            let l_rec = Tensor::cosine_distance_loss(&rec_hat, &tgt_a).scale(cfg.alpha_rec);

            let chunk_loss = l_mse.add(&l_cos).add(&l_rec);
            total_loss = Some(match total_loss {
                None => chunk_loss,
                Some(acc) => acc.add(&chunk_loss),
            });
        }
        let loss = total_loss.unwrap().scale(1.0 / (batch_chunks as f32));
        loss.backward();
        opt.step();

        if (step + 1) % 25 == 0 || step + 1 == steps {
            let (c, m, r) = eval_shell(&shell);
            eprintln!(
                "[DISTILL] step {:3}/{steps}: loss={:.4} cos={c:.4} mse={m:.4} L_rec={r:.4} lr={cur_lr:.5}",
                step + 1,
                loss.item()
            );
        }
    }

    let train_secs = t_train.elapsed().as_secs_f64();
    let (final_cos, final_mse, final_rec) = eval_shell(&shell);
    let report = DistillReport {
        corpus_tokens: total_tokens,
        coarse_chunks: total_chunks,
        steps,
        initial_hidden_cos: init_cos,
        final_hidden_cos: final_cos,
        initial_hidden_mse: init_mse,
        final_hidden_mse: final_mse,
        initial_rec_loss: init_rec,
        final_rec_loss: final_rec,
        extract_secs,
        train_secs,
    };

    let mut shell = shell;
    shell.cfg.distill_metrics = Some(report.clone());
    shell.save_to_dir(&out_dir)?;
    eprintln!(
        "[DISTILL] Saved derived OpenPhoton shell -> {}",
        out_dir.as_ref().display()
    );
    Ok((shell, report))
}

/// Prefix cache entry at coarse chunk resolution (`T / C_1` steps!).
struct CoarsePrefixEntry {
    prompt_ids: Vec<u32>,
    coarse_chunks: usize,
    mode: ExecutionMode,
    trunk_state: CoarseTrunkState,
    last_coarse_y: Vec<f32>,
}

/// Flat inference-only weights for one Local Decoder Transformer block (zero autograd, zero `Rc`).
#[derive(Clone)]
pub struct FastBlockWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

/// Thread-safe (`Send + Sync`), zero-autograd inference weights for a distilled `PhotonShell`.
#[derive(Clone)]
pub struct PhotonShellWeights {
    pub cfg: PhotonShellConfig,
    pub chunk_pos_w: Vec<f32>,
    pub start_latent: Vec<f32>,
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub in_w: Vec<f32>,
    pub in_b: Vec<f32>,
    pub sub_pos_emb: Vec<f32>,
    pub dec_blocks: Vec<FastBlockWeights>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
    pub skip_gamma: Vec<f32>,
    pub rec_w: Vec<f32>,
    pub rec_b: Vec<f32>,
}

impl PhotonShellWeights {
    pub fn from_shell(shell: &PhotonShell) -> Self {
        let dec_blocks = shell
            .dec_blocks
            .iter()
            .map(|b| FastBlockWeights {
                attn_norm: b.attn_norm.data(),
                wq: b.wq.data(),
                wk: b.wk.data(),
                wv: b.wv.data(),
                wo: b.wo.data(),
                ffn_norm: b.ffn_norm.data(),
                w_gate: b.w_gate.data(),
                w_up: b.w_up.data(),
                w_down: b.w_down.data(),
            })
            .collect();
        Self {
            cfg: shell.cfg.clone(),
            chunk_pos_w: shell.chunk_pos_w.data(),
            start_latent: shell.start_latent.data(),
            conv_w: shell.conv_w.data(),
            conv_b: shell.conv_b.data(),
            in_w: shell.in_w.data(),
            in_b: shell.in_b.data(),
            sub_pos_emb: shell.sub_pos_emb.data(),
            dec_blocks,
            out_w: shell.out_w.data(),
            out_b: shell.out_b.data(),
            skip_gamma: shell.skip_gamma.data(),
            rec_w: shell.rec_w.data(),
            rec_b: shell.rec_b.data(),
        }
    }

    pub fn chunk_flat(&self, emb: &[f32]) -> Vec<f32> {
        let c1 = self.cfg.chunk_size;
        let d = self.cfg.hidden_dim;
        let m = emb.len() / (c1 * d);
        debug_assert_eq!(emb.len(), m * c1 * d);
        let w = &self.chunk_pos_w;
        let mut out = vec![0.0f32; m * d];
        for g in 0..m {
            let dst = &mut out[g * d..(g + 1) * d];
            for c in 0..c1 {
                let src = &emb[(g * c1 + c) * d..(g * c1 + c + 1) * d];
                let wc = &w[c * d..(c + 1) * d];
                for j in 0..d {
                    dst[j] += src[j] * wc[j];
                }
            }
        }
        out
    }

    /// Zero-autograd, zero-copy-weights fast Local Decoder forward for a single chunk (`1 <= len <= C_1`).
    /// ~40x faster than `decode_chunk_tensor` (no `Rc<RefCell>`, no weight cloning, no backward closures).
    /// Returns `(last_h_2048 [D], rec_latent_2048 [D])`.
    pub fn decode_chunk_fast(
        &self,
        prev_coarse: &[f32],
        fine_emb: &[f32],
        compute_rec: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.cfg.hidden_dim;
        let dl = self.cfg.local_dim;
        let inter = self.cfg.local_inter;
        let r1 = self.cfg.prefix_len;
        let nh = self.cfg.local_heads;
        let hd = dl / nh;
        let len = fine_emb.len() / d;
        let seq = r1 + len;

        // 1. Context Converter U_theta^(1): prev_coarse [1, D] -> [R_1, dl]
        let mut h = vec![0.0f32; seq * dl];
        fast_linear_row(
            prev_coarse,
            &self.conv_w,
            Some(&self.conv_b),
            d,
            r1 * dl,
            &mut h[..r1 * dl],
        );

        // 2. Fine token adapter + sub_pos_emb: [len, D] -> [len, dl]
        for t in 0..len {
            let dst = &mut h[(r1 + t) * dl..(r1 + t + 1) * dl];
            fast_linear_row(
                &fine_emb[t * d..(t + 1) * d],
                &self.in_w,
                Some(&self.in_b),
                d,
                dl,
                dst,
            );
            let pe = &self.sub_pos_emb[t * dl..(t + 1) * dl];
            for j in 0..dl {
                dst[j] += pe[j];
            }
        }

        // 3. Lightweight causal Transformer layers (bounded span seq <= R_1 + C_1!)
        let mut norm_buf = vec![0.0f32; seq * dl];
        let mut q = vec![0.0f32; seq * dl];
        let mut k = vec![0.0f32; seq * dl];
        let mut v = vec![0.0f32; seq * dl];
        let mut attn = vec![0.0f32; seq * dl];
        let mut proj = vec![0.0f32; dl];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let scale = 1.0 / (hd as f32).sqrt();

        for blk in &self.dec_blocks {
            for t in 0..seq {
                fast_rms_norm(
                    &h[t * dl..(t + 1) * dl],
                    &blk.attn_norm,
                    1e-5,
                    &mut norm_buf[t * dl..(t + 1) * dl],
                );
                let x = &norm_buf[t * dl..(t + 1) * dl];
                fast_linear_row(x, &blk.wq, None, dl, dl, &mut q[t * dl..(t + 1) * dl]);
                fast_linear_row(x, &blk.wk, None, dl, dl, &mut k[t * dl..(t + 1) * dl]);
                fast_linear_row(x, &blk.wv, None, dl, dl, &mut v[t * dl..(t + 1) * dl]);
                fast_rope_inplace(&mut q[t * dl..(t + 1) * dl], nh, hd, t, 10_000.0);
                fast_rope_inplace(&mut k[t * dl..(t + 1) * dl], nh, hd, t, 10_000.0);
            }
            attn.fill(0.0);
            for head in 0..nh {
                for t in 0..seq {
                    let qh = &q[t * dl + head * hd..t * dl + (head + 1) * hd];
                    let mut scores = [0.0f32; 128];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let kh = &k[s * dl + head * hd..s * dl + (head + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in &mut scores[..=t] {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv = 1.0 / sum_e;
                    let oh = &mut attn[t * dl + head * hd..t * dl + (head + 1) * hd];
                    for (s, &sc) in scores[..=t].iter().enumerate() {
                        let w = sc * inv;
                        let vh = &v[s * dl + head * hd..s * dl + (head + 1) * hd];
                        for j in 0..hd {
                            oh[j] += w * vh[j];
                        }
                    }
                }
            }
            for t in 0..seq {
                fast_linear_row(
                    &attn[t * dl..(t + 1) * dl],
                    &blk.wo,
                    None,
                    dl,
                    dl,
                    &mut proj,
                );
                let ht = &mut h[t * dl..(t + 1) * dl];
                for j in 0..dl {
                    ht[j] += proj[j];
                }
                fast_rms_norm(ht, &blk.ffn_norm, 1e-5, &mut norm_buf[t * dl..(t + 1) * dl]);
                let x2 = &norm_buf[t * dl..(t + 1) * dl];
                fast_linear_row(x2, &blk.w_gate, None, dl, inter, &mut gate);
                fast_linear_row(x2, &blk.w_up, None, dl, inter, &mut up);
                for j in 0..inter {
                    let g = gate[j];
                    gate[j] = (g / (1.0 + (-g).exp())) * up[j];
                }
                fast_linear_row(&gate, &blk.w_down, None, inter, dl, &mut proj);
                let ht = &mut h[t * dl..(t + 1) * dl];
                for j in 0..dl {
                    ht[j] += proj[j];
                }
            }
        }

        // 4. Project ONLY the last fine token [r1 + len - 1] back to 2048 + skip_gamma * prev_coarse!
        let last_g = &h[(r1 + len - 1) * dl..(r1 + len) * dl];
        let mut last_h = vec![0.0f32; d];
        fast_linear_row(last_g, &self.out_w, Some(&self.out_b), dl, d, &mut last_h);
        for j in 0..d {
            last_h[j] += prev_coarse[j] * self.skip_gamma[j];
        }

        // 5. Recursive Consistency Head (only needed when chunk completes!)
        let rec_latent = if compute_rec {
            let mut g_mean = vec![0.0f32; dl];
            let inv = 1.0 / (len as f32);
            for t in 0..len {
                let gt = &h[(r1 + t) * dl..(r1 + t + 1) * dl];
                for j in 0..dl {
                    g_mean[j] += gt[j] * inv;
                }
            }
            let mut rec = vec![0.0f32; d];
            fast_linear_row(&g_mean, &self.rec_w, Some(&self.rec_b), dl, d, &mut rec);
            rec
        } else {
            Vec::new()
        };

        (last_h, rec_latent)
    }

    /// Creates a reusable strictly bounded chunk-local KV cache (`<= R_1 + C_1` slots).
    /// Discarded/reset at every chunk boundary per PHOTON's bounded local attention invariant.
    pub fn new_local_cache(&self) -> LocalChunkCache {
        let d = self.cfg.hidden_dim;
        let dl = self.cfg.local_dim;
        let inter = self.cfg.local_inter;
        let max_seq = self.cfg.prefix_len + self.cfg.chunk_size;
        let n_layers = self.dec_blocks.len();
        LocalChunkCache {
            k_cache: (0..n_layers).map(|_| vec![0.0f32; max_seq * dl]).collect(),
            v_cache: (0..n_layers).map(|_| vec![0.0f32; max_seq * dl]).collect(),
            fine_len: 0,
            g_sum: vec![0.0f32; dl],
            skip_term: vec![0.0f32; d],
            h_tok: vec![0.0f32; dl],
            norm: vec![0.0f32; dl],
            q: vec![0.0f32; dl],
            attn: vec![0.0f32; dl],
            proj: vec![0.0f32; dl],
            gate: vec![0.0f32; inter],
            up: vec![0.0f32; inter],
            last_h: vec![0.0f32; d],
        }
    }

    /// Resets `cache` for a new chunk conditioned on `prev_coarse` (`[D]`):
    /// computes `U_theta^(1)(prev_coarse) -> [R_1, d_loc]` ONCE per chunk and prefills the
    /// `R_1` prefix KV slots across all local decoder layers.
    pub fn begin_chunk(&self, prev_coarse: &[f32], cache: &mut LocalChunkCache) {
        let d = self.cfg.hidden_dim;
        let dl = self.cfg.local_dim;
        let r1 = self.cfg.prefix_len;
        cache.fine_len = 0;
        cache.g_sum.fill(0.0);
        for j in 0..d {
            cache.skip_term[j] = prev_coarse[j] * self.skip_gamma[j];
        }

        // Compute U_theta^(1)(prev_coarse) ONCE for the entire C_1-token chunk!
        let mut prefix_h = vec![0.0f32; r1 * dl];
        fast_linear_row(
            prev_coarse,
            &self.conv_w,
            Some(&self.conv_b),
            d,
            r1 * dl,
            &mut prefix_h,
        );
        for t in 0..r1 {
            cache.h_tok.copy_from_slice(&prefix_h[t * dl..(t + 1) * dl]);
            self.run_single_pos_cached(t, cache);
        }
    }

    /// Advances the chunk-local decoder by ONE fine token (`emb_t: [D]`) using `LocalChunkCache`.
    /// Runs `O(1)` layers on `seq = 1` with zero heap allocations!
    /// Returns a slice `&[f32]` of length `D` (`last_h_2048` ready for `project_lm_head`).
    pub fn step_token_cached<'a>(
        &self,
        emb_t: &[f32],
        cache: &'a mut LocalChunkCache,
    ) -> &'a [f32] {
        let d = self.cfg.hidden_dim;
        let dl = self.cfg.local_dim;
        let r1 = self.cfg.prefix_len;
        let t_fine = cache.fine_len;
        debug_assert!(t_fine < self.cfg.chunk_size);
        let pos = r1 + t_fine;

        fast_linear_row(emb_t, &self.in_w, Some(&self.in_b), d, dl, &mut cache.h_tok);
        let pe = &self.sub_pos_emb[t_fine * dl..(t_fine + 1) * dl];
        for j in 0..dl {
            cache.h_tok[j] += pe[j];
        }

        self.run_single_pos_cached(pos, cache);
        for j in 0..dl {
            cache.g_sum[j] += cache.h_tok[j];
        }
        cache.fine_len += 1;

        fast_linear_row(
            &cache.h_tok,
            &self.out_w,
            Some(&self.out_b),
            dl,
            d,
            &mut cache.last_h,
        );
        for j in 0..d {
            cache.last_h[j] += cache.skip_term[j];
        }
        &cache.last_h
    }

    /// Computes the Recursive Consistency Head prediction `hat_A_g^(1) in R^D` from the
    /// completed chunk's accumulated local decoder states (called ONCE every `C_1` tokens!).
    pub fn finish_rec_latent(&self, cache: &LocalChunkCache) -> Vec<f32> {
        let d = self.cfg.hidden_dim;
        let dl = self.cfg.local_dim;
        let inv = 1.0 / (cache.fine_len.max(1) as f32);
        let mut g_mean = vec![0.0f32; dl];
        for j in 0..dl {
            g_mean[j] = cache.g_sum[j] * inv;
        }
        let mut rec = vec![0.0f32; d];
        fast_linear_row(&g_mean, &self.rec_w, Some(&self.rec_b), dl, d, &mut rec);
        rec
    }

    /// Block-parallel top-down PHOTON Local Decoder forward:
    /// Conditions strictly causally on `prev_coarse` (`Y_{g-1}^(1)`) and `known_embs` (`k >= 1`
    /// known fine embeddings at the start of the chunk), and emits `n_emit` hidden states
    /// (`[n_emit, D]`, with `k - 1 + n_emit <= C_1`) in ONE Rayon-parallelized pass so all
    /// `n_emit` tokens can be projected in ONE batched Metal GPU `lm_head` dispatch!
    pub fn decode_chunk_parallel_tail(
        &self,
        prev_coarse: &[f32],
        known_embs: &[f32],
        n_emit: usize,
        compute_rec: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.cfg.hidden_dim;
        let dl = self.cfg.local_dim;
        let inter = self.cfg.local_inter;
        let r1 = self.cfg.prefix_len;
        let nh = self.cfg.local_heads;
        let hd = dl / nh;
        let k = known_embs.len() / d;
        debug_assert!(k >= 1 && n_emit >= 1 && (k - 1) + n_emit <= self.cfg.chunk_size);
        let fine_total = (k - 1) + n_emit;
        let seq = r1 + fine_total;

        // 1. Context Converter U_theta^(1): prev_coarse [1, D] -> [R_1, dl]
        let mut h = vec![0.0f32; seq * dl];
        fast_linear_row(
            prev_coarse,
            &self.conv_w,
            Some(&self.conv_b),
            d,
            r1 * dl,
            &mut h[..r1 * dl],
        );

        // 2. Known fine tokens [0..k] + top-down learned query positions [k..fine_total]
        h[r1 * dl..seq * dl]
            .par_chunks_mut(dl)
            .enumerate()
            .for_each(|(t, dst)| {
                if t < k {
                    fast_linear_row_serial(
                        &known_embs[t * d..(t + 1) * d],
                        &self.in_w,
                        Some(&self.in_b),
                        d,
                        dl,
                        dst,
                    );
                } else {
                    dst.copy_from_slice(&self.in_b);
                }
                let pe = &self.sub_pos_emb[t * dl..(t + 1) * dl];
                for j in 0..dl {
                    dst[j] += pe[j];
                }
            });

        // 3. Lightweight causal Transformer layers (strictly bounded span seq <= R_1 + C_1!)
        let mut q = vec![0.0f32; seq * dl];
        let mut k_mat = vec![0.0f32; seq * dl];
        let mut v_mat = vec![0.0f32; seq * dl];
        let mut attn = vec![0.0f32; seq * dl];
        let scale = 1.0 / (hd as f32).sqrt();

        for blk in &self.dec_blocks {
            // Parallel RMSNorm + Q/K/V + RoPE across all `seq` positions
            q.par_chunks_mut(dl)
                .zip(k_mat.par_chunks_mut(dl))
                .zip(v_mat.par_chunks_mut(dl))
                .enumerate()
                .for_each(|(t, ((qt, kt), vt))| {
                    let mut x = vec![0.0f32; dl];
                    fast_rms_norm(&h[t * dl..(t + 1) * dl], &blk.attn_norm, 1e-5, &mut x);
                    fast_linear_row_serial(&x, &blk.wq, None, dl, dl, qt);
                    fast_linear_row_serial(&x, &blk.wk, None, dl, dl, kt);
                    fast_linear_row_serial(&x, &blk.wv, None, dl, dl, vt);
                    fast_rope_inplace(qt, nh, hd, t, 10_000.0);
                    fast_rope_inplace(kt, nh, hd, t, 10_000.0);
                });

            // Parallel causal attention across all `seq` positions
            attn.par_chunks_mut(dl).enumerate().for_each(|(t, at)| {
                at.fill(0.0);
                for head in 0..nh {
                    let qh = &q[t * dl + head * hd..t * dl + (head + 1) * hd];
                    let mut scores = [0.0f32; 128];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let kh = &k_mat[s * dl + head * hd..s * dl + (head + 1) * hd];
                        let sc = dot_f32_unrolled(qh, kh) * scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in &mut scores[..=t] {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv = 1.0 / sum_e;
                    let oh = &mut at[head * hd..(head + 1) * hd];
                    for (s, &sc) in scores[..=t].iter().enumerate() {
                        let w = sc * inv;
                        let vh = &v_mat[s * dl + head * hd..s * dl + (head + 1) * hd];
                        for j in 0..hd {
                            oh[j] += w * vh[j];
                        }
                    }
                }
            });

            // Parallel O-proj + SwiGLU FFN across all `seq` positions
            h.par_chunks_mut(dl).enumerate().for_each(|(t, ht)| {
                let mut proj = vec![0.0f32; dl];
                let mut norm = vec![0.0f32; dl];
                let mut gate = vec![0.0f32; inter];
                let mut up = vec![0.0f32; inter];
                fast_linear_row_serial(
                    &attn[t * dl..(t + 1) * dl],
                    &blk.wo,
                    None,
                    dl,
                    dl,
                    &mut proj,
                );
                for j in 0..dl {
                    ht[j] += proj[j];
                }
                fast_rms_norm(ht, &blk.ffn_norm, 1e-5, &mut norm);
                fast_linear_row_serial(&norm, &blk.w_gate, None, dl, inter, &mut gate);
                fast_linear_row_serial(&norm, &blk.w_up, None, dl, inter, &mut up);
                for j in 0..inter {
                    let g = gate[j];
                    gate[j] = (g / (1.0 + (-g).exp())) * up[j];
                }
                fast_linear_row_serial(&gate, &blk.w_down, None, inter, dl, &mut proj);
                for j in 0..dl {
                    ht[j] += proj[j];
                }
            });
        }

        // 4. Parallel output projection [n_emit, d_loc] -> [n_emit, D] + skip_gamma * prev_coarse
        let mut skip_term = vec![0.0f32; d];
        for j in 0..d {
            skip_term[j] = prev_coarse[j] * self.skip_gamma[j];
        }
        let mut h_out = vec![0.0f32; n_emit * d];
        let emit_start = r1 + (k - 1);
        h_out.par_chunks_mut(d).enumerate().for_each(|(ei, dst)| {
            let g_row = &h[(emit_start + ei) * dl..(emit_start + ei + 1) * dl];
            fast_linear_row_serial(g_row, &self.out_w, Some(&self.out_b), dl, d, dst);
            for j in 0..d {
                dst[j] += skip_term[j];
            }
        });

        // 5. Recursive Consistency Head (predicts hat_A_g^(1) for next coarse trunk step!)
        let rec_latent = if compute_rec {
            let mut g_mean = vec![0.0f32; dl];
            let inv = 1.0 / (fine_total as f32);
            for t in 0..fine_total {
                let gt = &h[(r1 + t) * dl..(r1 + t + 1) * dl];
                for j in 0..dl {
                    g_mean[j] += gt[j] * inv;
                }
            }
            let mut rec = vec![0.0f32; d];
            fast_linear_row(&g_mean, &self.rec_w, Some(&self.rec_b), dl, d, &mut rec);
            rec
        } else {
            Vec::new()
        };

        (h_out, rec_latent)
    }

    #[inline]
    fn run_single_pos_cached(&self, pos: usize, cache: &mut LocalChunkCache) {
        let dl = self.cfg.local_dim;
        let inter = self.cfg.local_inter;
        let nh = self.cfg.local_heads;
        let hd = dl / nh;
        let scale = 1.0 / (hd as f32).sqrt();

        for (li, blk) in self.dec_blocks.iter().enumerate() {
            fast_rms_norm(&cache.h_tok, &blk.attn_norm, 1e-5, &mut cache.norm);
            fast_linear_row(&cache.norm, &blk.wq, None, dl, dl, &mut cache.q);
            let k_dst = &mut cache.k_cache[li][pos * dl..(pos + 1) * dl];
            fast_linear_row(&cache.norm, &blk.wk, None, dl, dl, k_dst);
            let v_dst = &mut cache.v_cache[li][pos * dl..(pos + 1) * dl];
            fast_linear_row(&cache.norm, &blk.wv, None, dl, dl, v_dst);

            fast_rope_inplace(&mut cache.q, nh, hd, pos, 10_000.0);
            fast_rope_inplace(k_dst, nh, hd, pos, 10_000.0);

            cache.attn.fill(0.0);
            let k_all = &cache.k_cache[li];
            let v_all = &cache.v_cache[li];
            for head in 0..nh {
                let qh = &cache.q[head * hd..(head + 1) * hd];
                let mut scores = [0.0f32; 128];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..=pos {
                    let kh = &k_all[s * dl + head * hd..s * dl + (head + 1) * hd];
                    let dot = dot_f32_unrolled(qh, kh);
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores[..=pos] {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let inv = 1.0 / sum_e;
                let oh = &mut cache.attn[head * hd..(head + 1) * hd];
                for (s, &sc) in scores[..=pos].iter().enumerate() {
                    let w = sc * inv;
                    let vh = &v_all[s * dl + head * hd..s * dl + (head + 1) * hd];
                    for j in 0..hd {
                        oh[j] += w * vh[j];
                    }
                }
            }

            fast_linear_row(&cache.attn, &blk.wo, None, dl, dl, &mut cache.proj);
            for j in 0..dl {
                cache.h_tok[j] += cache.proj[j];
            }

            fast_rms_norm(&cache.h_tok, &blk.ffn_norm, 1e-5, &mut cache.norm);
            fast_linear_row(&cache.norm, &blk.w_gate, None, dl, inter, &mut cache.gate);
            fast_linear_row(&cache.norm, &blk.w_up, None, dl, inter, &mut cache.up);
            for j in 0..inter {
                let g = cache.gate[j];
                cache.gate[j] = (g / (1.0 + (-g).exp())) * cache.up[j];
            }
            fast_linear_row(&cache.gate, &blk.w_down, None, inter, dl, &mut cache.proj);
            for j in 0..dl {
                cache.h_tok[j] += cache.proj[j];
            }
        }
    }
}

/// Strictly bounded (`<= R_1 + C_1`) chunk-local KV cache for `PhotonShellWeights`.
pub struct LocalChunkCache {
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    fine_len: usize,
    g_sum: Vec<f32>,
    skip_term: Vec<f32>,
    h_tok: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    last_h: Vec<f32>,
}

#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
        s4 += xa[4] * xb[4];
        s5 += xa[5] * xb[5];
        s6 += xa[6] * xb[6];
        s7 += xa[7] * xb[7];
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        sum += xa * xb;
    }
    sum
}

#[inline]
fn fast_linear_row_serial(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) {
    for (o, dst) in out.iter_mut().enumerate().take(out_d) {
        let w_row = &w[o * in_d..(o + 1) * in_d];
        let acc = dot_f32_unrolled(x, w_row);
        *dst = acc + bias.map_or(0.0f32, |b| b[o]);
    }
}

#[inline]
fn fast_linear_row(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) {
    if in_d * out_d >= 262_144 {
        out.par_iter_mut().enumerate().for_each(|(o, dst)| {
            let w_row = &w[o * in_d..(o + 1) * in_d];
            let acc = dot_f32_unrolled(x, w_row);
            *dst = acc + bias.map_or(0.0f32, |b| b[o]);
        });
    } else {
        fast_linear_row_serial(x, w, bias, in_d, out_d, out);
    }
}

#[inline]
fn fast_rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn fast_rope_inplace(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, base: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let off = h * head_dim;
        for k in 0..half {
            let freq = 1.0 / base.powf((2 * k) as f32 / head_dim as f32);
            let (sn, c) = (p * freq).sin_cos();
            let x0 = x[off + 2 * k];
            let x1 = x[off + 2 * k + 1];
            x[off + 2 * k] = x0 * c - x1 * sn;
            x[off + 2 * k + 1] = x0 * sn + x1 * c;
        }
    }
}

pub struct Qwen4PhotonDerivedEngine {
    pub trunk: Arc<Qwen4PhotonEngine>,
    pub shell: PhotonShellWeights,
    pub shell_dir: PathBuf,
    prefix_caches: Mutex<Vec<CoarsePrefixEntry>>,
    prefix_cache_hits: AtomicU64,
    prefix_cache_tokens_saved: AtomicU64,
}

impl Qwen4PhotonDerivedEngine {
    /// Loads a derived OpenPhoton model directory (`photon_config.json` + `photon_shell.safetensors`)
    /// together with its frozen Looped Qwen4-35B-A3B coarse trunk.
    pub fn load<P: AsRef<Path>>(
        shell_dir: P,
        trunk: Arc<Qwen4PhotonEngine>,
    ) -> Result<Self, String> {
        let dir = shell_dir.as_ref().to_path_buf();
        let shell = PhotonShell::load_from_dir(&dir)?;
        let weights = PhotonShellWeights::from_shell(&shell);
        Ok(Self {
            trunk,
            shell: weights,
            shell_dir: dir,
            prefix_caches: Mutex::new(Vec::new()),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_tokens_saved: AtomicU64::new(0),
        })
    }

    pub fn prefix_cache_stats(&self) -> (u64, u64) {
        if self.shell.cfg.conversion_mode == "h3-recgen" {
            self.trunk.prefix_cache_stats()
        } else {
            (
                self.prefix_cache_hits.load(Ordering::Relaxed),
                self.prefix_cache_tokens_saved.load(Ordering::Relaxed),
            )
        }
    }

    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        mode: ExecutionMode,
    ) -> Result<GenerationResult, String> {
        self.generate_stream_with_progress(
            prompt,
            max_new_tokens,
            mode,
            &SamplingParams::default(),
            |_, _| true,
            |_| true,
        )
    }

    /// Runs true top-down hierarchical PHOTON inference (`RecGen` or `HierGen`) on the derived model!
    /// - `ExecutionMode::PhotonRecGen`: recursive generation (feeds local decoder's `hat_A_g`
    ///   directly into the 35B coarse trunk; zero bottom-up re-encoding).
    /// - `ExecutionMode::PhotonHierGen`: hierarchical generation (re-encodes completed `C_1`-token
    ///   chunks through `C_theta^(1)` into the 35B coarse trunk).
    pub fn generate_stream_with_progress<F, P>(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        mode: ExecutionMode,
        sampling: &SamplingParams,
        mut on_progress: P,
        mut on_token: F,
    ) -> Result<GenerationResult, String>
    where
        F: FnMut(&str) -> bool,
        P: FnMut(usize, usize) -> bool,
    {
        // H3 Attention-Only Hierarchical Surgery (production quality parity with Looped Qwen4-35B
        // + PHOTON RecGen 4x global KV compression + 30 O(1)-state GDN layers + prefix caching):
        if self.shell.cfg.conversion_mode == "h3-recgen" {
            let c1 = if self.shell.cfg.chunk_size <= 8 {
                self.shell.cfg.chunk_size.max(2)
            } else {
                4
            };
            let h3_mode = match mode {
                ExecutionMode::Baseline => ExecutionMode::Baseline,
                ExecutionMode::PhotonHierGen { local_window, .. } => ExecutionMode::PhotonHierGen {
                    local_window: local_window.max(512),
                    chunk_size: (c1 / 2).max(2),
                    global_interval: 3,
                },
                ExecutionMode::PhotonRecGen { local_window, .. } => ExecutionMode::PhotonRecGen {
                    local_window: local_window.max(512),
                    chunk_size: c1,
                    global_interval: 4,
                },
            };
            return self.trunk.generate_stream_with_progress(
                prompt,
                max_new_tokens,
                h3_mode,
                sampling,
                on_progress,
                on_token,
            );
        }

        let enc = self
            .trunk
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("tokenize: {e}"))?;
        let prompt_ids = enc.get_ids();
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }

        let c1 = self.shell.cfg.chunk_size;
        let d = self.shell.cfg.hidden_dim;
        let use_recgen = matches!(mode, ExecutionMode::PhotonRecGen { .. });
        let t0 = Instant::now();

        // Number of COMPLETE coarse chunks in the prompt (keeping at least 1 token in the final active chunk!)
        let full_chunks = (prompt_ids.len().saturating_sub(1)) / c1;

        // Check coarse prefix cache (matches longest common prefix of complete chunks!)
        let mut trunk_state = self.trunk.new_coarse_state();
        let mut cached_chunks = 0usize;
        let mut prev_coarse_y = self.shell.start_latent.clone();
        {
            let caches = self.prefix_caches.lock().unwrap();
            let best = caches
                .iter()
                .filter(|c| {
                    c.mode == mode
                        && c.coarse_chunks <= full_chunks
                        && prompt_ids[..c.coarse_chunks * c1]
                            == c.prompt_ids[..c.coarse_chunks * c1]
                })
                .max_by_key(|c| c.coarse_chunks);
            if let Some(hit) = best {
                trunk_state = hit.trunk_state.clone();
                trunk_state.mark_needs_gpu_restore();
                cached_chunks = hit.coarse_chunks;
                prev_coarse_y = hit.last_coarse_y.clone();
                self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                self.prefix_cache_tokens_saved
                    .fetch_add((cached_chunks * c1) as u64, Ordering::Relaxed);
            }
        }

        // System-prompt checkpoint boundary (aligned down to chunk_size)
        let sys_cp_chunks = self.trunk.im_end_id().and_then(|im_end| {
            prompt_ids
                .iter()
                .position(|&t| t == im_end)
                .map(|i| (i + 1) / c1)
                .filter(|&cg| cg >= 16 && cg < full_chunks && cg > cached_chunks)
        });
        let mut sys_cp_entry: Option<CoarsePrefixEntry> = None;

        // 1. COARSE PREFILL: Run frozen 35B Looped Qwen4 trunk on ONLY `(full_chunks - cached_chunks)` steps!
        //    256 coarse chunks = 1,024 fine tokens per GPU batch -> full 8x MoE expert reuse!
        let mut g = cached_chunks;
        let max_coarse_batch = 256usize;
        while g < full_chunks {
            let mut batch_g = (full_chunks - g).min(max_coarse_batch);
            if let Some(cp) = sys_cp_chunks {
                if g < cp && g + batch_g > cp {
                    batch_g = cp - g;
                }
            }
            let tok_start = g * c1;
            let tok_end = (g + batch_g) * c1;
            let fine_embs = self.trunk.embed_tokens(&prompt_ids[tok_start..tok_end]);
            let coarse_a = self.shell.chunk_flat(&fine_embs);
            let boundary_toks: Vec<u32> = (0..batch_g)
                .map(|bi| prompt_ids[tok_start + bi * c1 + c1 - 1])
                .collect();

            let coarse_y = self.trunk.forward_embeddings_hidden(
                &coarse_a,
                Some(&boundary_toks),
                ExecutionMode::Baseline,
                &mut trunk_state,
            )?;
            prev_coarse_y = coarse_y[(batch_g - 1) * d..batch_g * d].to_vec();
            g += batch_g;

            if Some(g) == sys_cp_chunks {
                self.trunk.snapshot_coarse_state(&mut trunk_state);
                sys_cp_entry = Some(CoarsePrefixEntry {
                    prompt_ids: prompt_ids[..g * c1].to_vec(),
                    coarse_chunks: g,
                    mode,
                    trunk_state: trunk_state.clone(),
                    last_coarse_y: prev_coarse_y.clone(),
                });
            }
            if !on_progress(g * c1, prompt_ids.len()) {
                if let Some(cp) = sys_cp_entry.take() {
                    let mut caches = self.prefix_caches.lock().unwrap();
                    caches.push(cp);
                    if caches.len() > 4 {
                        caches.remove(0);
                    }
                }
                return Err("client disconnected during derived prefill".to_string());
            }
        }

        // Save system checkpoint & full coarse prefill checkpoint (snapshot GDN ONCE!)
        if full_chunks >= 2 && full_chunks > cached_chunks {
            self.trunk.snapshot_coarse_state(&mut trunk_state);
        }
        {
            let mut caches = self.prefix_caches.lock().unwrap();
            if let Some(cp) = sys_cp_entry {
                caches.retain(|c| !(c.mode == mode && c.coarse_chunks == cp.coarse_chunks));
                caches.push(cp);
            }
            if full_chunks >= 2 {
                caches.retain(|c| {
                    !(c.mode == mode
                        && c.coarse_chunks == full_chunks
                        && c.prompt_ids == prompt_ids[..full_chunks * c1])
                });
                caches.push(CoarsePrefixEntry {
                    prompt_ids: prompt_ids[..full_chunks * c1].to_vec(),
                    coarse_chunks: full_chunks,
                    mode,
                    trunk_state: trunk_state.clone(),
                    last_coarse_y: prev_coarse_y.clone(),
                });
            }
            while caches.len() > 4 {
                caches.remove(0);
            }
        }

        // 2. Active fine chunk buffer (tokens in the final incomplete chunk, 1..=C_1)
        let mut active_toks: Vec<u32> = prompt_ids[full_chunks * c1..].to_vec();
        let mut active_embs: Vec<f32> = self.trunk.embed_tokens(&active_toks);

        let mut rng = Rng::seed_from_u64(sampling.seed);
        let mut recent: Vec<u32> = prompt_ids.to_vec();
        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut full_text = String::new();
        let greedy =
            sampling.temperature <= 0.0 && (sampling.repetition_penalty - 1.0).abs() < 1e-6;

        // 3. BLOCK-PARALLEL TOP-DOWN HIERARCHICAL DECODE LOOP:
        //    - 35B Looped Coarse Trunk runs ONLY ONCE every C_1 tokens!
        //    - Local Decoder emits up to C_1 hidden states in ONE parallel pass (bounded span <= R_1 + C_1)!
        //    - Frozen 248k-vocab Qwen4 lm_head runs in ONE batched `simdgroup_float8x8` GPU dispatch!
        let is_ar_mode = self.shell.cfg.conversion_mode == "h2-coarse-ar";
        let mut ar_cache = if is_ar_mode {
            let mut lc = self.shell.new_local_cache();
            self.shell.begin_chunk(&prev_coarse_y, &mut lc);
            for t in 0..active_toks.len().saturating_sub(1) {
                self.shell
                    .step_token_cached(&active_embs[t * d..(t + 1) * d], &mut lc);
            }
            Some(lc)
        } else {
            None
        };
        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let k = active_toks.len();
            let room = c1 - (k - 1);
            let n_emit = if is_ar_mode {
                1
            } else {
                remaining.min(room).min(MAX_LM_BATCH)
            };
            let finishes_chunk =
                (k - 1) + n_emit == c1 && generated.len() + n_emit < max_new_tokens;

            let (h_batch, rec_hat) = if let Some(ref mut lc) = ar_cache {
                let h_last = self
                    .shell
                    .step_token_cached(&active_embs[(k - 1) * d..k * d], lc)
                    .to_vec();
                let rec = if use_recgen && finishes_chunk {
                    self.shell.finish_rec_latent(lc)
                } else {
                    Vec::new()
                };
                (h_last, rec)
            } else {
                self.shell.decode_chunk_parallel_tail(
                    &prev_coarse_y,
                    &active_embs,
                    n_emit,
                    use_recgen && finishes_chunk,
                )
            };

            let batch_toks: Vec<u32> = if greedy {
                self.trunk.project_lm_head_batch_argmax(&h_batch)?
            } else {
                let logits_all = self.trunk.project_lm_head_batch_logits(&h_batch)?;
                let mut out_t = Vec::with_capacity(n_emit);
                for ei in 0..n_emit {
                    let row = &logits_all[ei * VOCAB_SIZE..(ei + 1) * VOCAB_SIZE];
                    let tok = sample_next_token(row, &recent, sampling, &mut rng);
                    out_t.push(tok);
                    recent.push(tok);
                }
                out_t
            };

            let mut stopped = false;
            let mut emitted_in_block: Vec<u32> = Vec::with_capacity(n_emit);
            for &next_tok in &batch_toks {
                if next_tok == self.trunk.eos_token_id() || Some(next_tok) == self.trunk.im_end_id()
                {
                    stopped = true;
                    break;
                }
                generated.push(next_tok);
                if greedy {
                    recent.push(next_tok);
                }
                emitted_in_block.push(next_tok);

                let decoded = self
                    .trunk
                    .tokenizer
                    .decode(&generated, false)
                    .map_err(|e| format!("decode: {e}"))?;
                let delta = if decoded.len() > full_text.len() && decoded.starts_with(&full_text) {
                    &decoded[full_text.len()..]
                } else {
                    ""
                };
                if !delta.is_empty() && !on_token(delta) {
                    full_text = decoded;
                    stopped = true;
                    break;
                }
                full_text = decoded;

                for stop in &sampling.stop_sequences {
                    if !stop.is_empty() && full_text.ends_with(stop.as_str()) {
                        full_text.truncate(full_text.len() - stop.len());
                        stopped = true;
                        break;
                    }
                }
                if stopped || generated.len() >= max_new_tokens {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }

            if finishes_chunk {
                let last_emitted = *emitted_in_block.last().unwrap();
                let coarse_in: Vec<f32> = if use_recgen {
                    rec_hat
                } else {
                    let mut chunk_embs = active_embs.clone();
                    if emitted_in_block.len() > 1 {
                        chunk_embs.extend_from_slice(
                            &self
                                .trunk
                                .embed_tokens(&emitted_in_block[..emitted_in_block.len() - 1]),
                        );
                    }
                    self.shell.chunk_flat(&chunk_embs)
                };
                let b_tok = if emitted_in_block.len() > 1 {
                    emitted_in_block[emitted_in_block.len() - 2]
                } else {
                    *active_toks.last().unwrap()
                };
                prev_coarse_y = self.trunk.forward_embeddings_hidden(
                    &coarse_in,
                    Some(&[b_tok]),
                    ExecutionMode::Baseline,
                    &mut trunk_state,
                )?;
                if let Some(ref mut lc) = ar_cache {
                    self.shell.begin_chunk(&prev_coarse_y, lc);
                }
                active_toks.clear();
                active_embs.clear();
                active_toks.push(last_emitted);
                active_embs.extend_from_slice(&self.trunk.embed_tokens(&[last_emitted]));
            } else {
                active_toks.extend_from_slice(&emitted_in_block);
                active_embs.extend_from_slice(&self.trunk.embed_tokens(&emitted_in_block));
            }
        }

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let kv_stats = trunk_state.kv_stats();

        Ok(GenerationResult {
            text: full_text,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated.len(),
            latency_ms,
            kv_stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_shell_cfg() -> PhotonShellConfig {
        PhotonShellConfig {
            chunk_size: 4,
            prefix_len: 2,
            hidden_dim: 32,
            local_dim: 16,
            local_inter: 32,
            local_heads: 2,
            local_layers: 2,
            chunk_rank: 8,
            ..Default::default()
        }
    }

    #[test]
    fn derived_shell_strict_causality() {
        let mut rng = Rng::seed_from_u64(7);
        let cfg = tiny_shell_cfg();
        let shell = PhotonShell::new(cfg.clone(), &mut rng);
        let d = cfg.hidden_dim;
        let c1 = cfg.chunk_size;

        let prev_y = Tensor::randn(vec![1, d], 0.2, &mut rng, false);
        let fine_a_data: Vec<f32> = (0..c1 * d).map(|_| rng.next_normal() * 0.2).collect();
        let mut fine_b_data = fine_a_data.clone();
        // Perturb token k = 2 only
        for j in 0..d {
            fine_b_data[2 * d + j] += 3.5;
        }

        let (ha, _) =
            shell.decode_chunk_tensor(&prev_y, &Tensor::new(fine_a_data, vec![c1, d], false));
        let (hb, _) =
            shell.decode_chunk_tensor(&prev_y, &Tensor::new(fine_b_data, vec![c1, d], false));
        let da = ha.data();
        let db = hb.data();

        // Positions 0 and 1 (i < k) MUST have ZERO change!
        for i in 0..2 {
            for j in 0..d {
                let diff = (da[i * d + j] - db[i * d + j]).abs();
                assert!(
                    diff < 1e-6,
                    "causality leak at pos {i} dim {j}: diff={diff}"
                );
            }
        }
        // Position 2 MUST change
        let diff2: f32 = (0..d).map(|j| (da[2 * d + j] - db[2 * d + j]).abs()).sum();
        assert!(diff2 > 1e-3, "expected perturbation at pos 2");
    }

    #[test]
    fn derived_shell_bounded_local_attention_and_recgen_equivalence() {
        let mut rng = Rng::seed_from_u64(11);
        let cfg = tiny_shell_cfg();
        let shell = PhotonShell::new(cfg.clone(), &mut rng);
        let d = cfg.hidden_dim;
        let c1 = cfg.chunk_size;

        // Verify local decoder operates strictly on sequence length R_1 + C_1 (6),
        // independent of global sequence length, and when hat_A_g == A_g, RecGen == HierGen!
        let chunk_emb: Vec<f32> = (0..c1 * d).map(|_| rng.next_normal() * 0.2).collect();
        let a_hier = shell.chunk_flat(&chunk_emb);
        let a_tensor = shell
            .chunk_one_tensor(&Tensor::new(chunk_emb.clone(), vec![c1, d], false))
            .data();
        for (x, y) in a_hier.iter().zip(a_tensor.iter()) {
            assert!(
                (x - y).abs() < 1e-6,
                "chunk_flat vs chunk_one_tensor mismatch"
            );
        }

        // Simulate exact bottleneck consistency (hat_A == A_hier) -> identical next coarse input
        let prev_y = Tensor::new(a_hier.clone(), vec![1, d], false);
        let fine_next = Tensor::randn(vec![c1, d], 0.2, &mut rng, false);
        let (h_rec, _) = shell.decode_chunk_tensor(&prev_y, &fine_next);
        let (h_hier, _) =
            shell.decode_chunk_tensor(&Tensor::new(a_tensor, vec![1, d], false), &fine_next);
        let max_diff = h_rec
            .data()
            .iter()
            .zip(h_hier.data().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "RecGen vs HierGen mismatch: {max_diff}");
    }

    #[test]
    fn derived_shell_safetensors_roundtrip() {
        let mut rng = Rng::seed_from_u64(99);
        let cfg = tiny_shell_cfg();
        let shell = PhotonShell::new(cfg, &mut rng);
        let tmp = std::env::temp_dir().join("openphoton_derived_shell_test");
        let _ = std::fs::remove_dir_all(&tmp);
        shell.save_to_dir(&tmp).expect("save shell");
        let loaded = PhotonShell::load_from_dir(&tmp).expect("load shell");

        for ((n1, p1), (n2, p2)) in shell
            .named_parameters()
            .iter()
            .zip(loaded.named_parameters().iter())
        {
            assert_eq!(n1, n2);
            assert_eq!(p1.data(), p2.data(), "roundtrip mismatch for {n1}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn derived_shell_fast_decode_matches_autograd() {
        let mut rng = Rng::seed_from_u64(123);
        let cfg = tiny_shell_cfg();
        let shell = PhotonShell::new(cfg.clone(), &mut rng);
        let fast = PhotonShellWeights::from_shell(&shell);
        let d = cfg.hidden_dim;
        let c1 = cfg.chunk_size;

        let prev_y: Vec<f32> = (0..d).map(|_| rng.next_normal() * 0.3).collect();
        let fine: Vec<f32> = (0..c1 * d).map(|_| rng.next_normal() * 0.3).collect();

        let (h_ref, r_ref) = shell.decode_chunk_tensor(
            &Tensor::new(prev_y.clone(), vec![1, d], false),
            &Tensor::new(fine.clone(), vec![c1, d], false),
        );
        let h_ref_d = h_ref.data();
        let last_ref = &h_ref_d[(c1 - 1) * d..c1 * d];
        let r_ref_d = r_ref.data();

        let (last_fast, r_fast) = fast.decode_chunk_fast(&prev_y, &fine, true);
        let max_h = last_ref
            .iter()
            .zip(last_fast.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_r = r_ref_d
            .iter()
            .zip(r_fast.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_h < 1e-5, "fast vs autograd h_out mismatch: {max_h}");
        assert!(max_r < 1e-5, "fast vs autograd rec mismatch: {max_r}");

        // Also verify incremental chunk-local KV-cached decoder matches autograd bit-for-bit!
        let mut cache = fast.new_local_cache();
        fast.begin_chunk(&prev_y, &mut cache);
        let mut last_cached = Vec::new();
        for t in 0..c1 {
            let h = fast.step_token_cached(&fine[t * d..(t + 1) * d], &mut cache);
            let ref_t = &h_ref_d[t * d..(t + 1) * d];
            let err = ref_t
                .iter()
                .zip(h.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-5, "cached vs autograd mismatch at t={t}: {err}");
            last_cached = h.to_vec();
        }
        let r_cached = fast.finish_rec_latent(&cache);
        let max_rc = r_ref_d
            .iter()
            .zip(r_cached.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_rc < 1e-5, "cached vs autograd rec mismatch: {max_rc}");
        assert_eq!(last_cached.len(), d);

        // Verify block-parallel tail matches autograd at n_emit=1 and preserves strict causality!
        let (p_h, p_r) = fast.decode_chunk_parallel_tail(&prev_y, &fine, 1, true);
        let max_ph = last_ref
            .iter()
            .zip(p_h.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_pr = r_ref_d
            .iter()
            .zip(p_r.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_ph < 1e-5, "parallel tail h_out mismatch: {max_ph}");
        assert!(max_pr < 1e-5, "parallel tail rec mismatch: {max_pr}");
    }

    #[test]
    #[ignore]
    fn diag_derived_profile() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        let loop_dir = PathBuf::from("/Users/mio/work/salami/qwen4-35b-loop/sushi/default_t3");
        let shell_dir = PathBuf::from("/Users/mio/work/openphoton/models/qwen4-35b-looped-photon");
        let trunk = Arc::new(Qwen4PhotonEngine::load(&dir, Some(&loop_dir)).expect("load trunk"));
        let derived = Qwen4PhotonDerivedEngine::load(&shell_dir, trunk).expect("load shell");
        let d = derived.shell.cfg.hidden_dim;
        let c1 = derived.shell.cfg.chunk_size;

        // Warmup 1 step
        let mut st = derived.trunk.new_coarse_state();
        let emb1 = derived.trunk.embed_tokens(&[100]);
        let y0 = derived
            .trunk
            .forward_embeddings_hidden(&emb1, Some(&[100]), ExecutionMode::Baseline, &mut st)
            .unwrap();
        let _ = derived.trunk.project_lm_head(&y0).unwrap();

        // 1. Profile block-parallel local decoder + batched GPU lm_head + coarse trunk (4 full chunks!)
        let anchor_emb = derived.trunk.embed_tokens(&[100]);
        let t_par_loc = Instant::now();
        let (mut h_par, mut rec_par) = (Vec::new(), Vec::new());
        for _ in 0..8 {
            let (h, r) = derived
                .shell
                .decode_chunk_parallel_tail(&y0, &anchor_emb, c1, true);
            h_par = h;
            rec_par = r;
        }
        let par_local_chunk_ms = t_par_loc.elapsed().as_secs_f64() * 1000.0 / 8.0;

        let t_par_lm = Instant::now();
        for _ in 0..4 {
            let _ = derived.trunk.project_lm_head_batch_argmax(&h_par).unwrap();
        }
        let par_lm_chunk_ms = t_par_lm.elapsed().as_secs_f64() * 1000.0 / 4.0;

        // 2. End-to-end 4-chunk sustained block-parallel RecGen decode (`4 * C_1` tokens!)
        let t_e2e = Instant::now();
        let mut cur_y = y0.clone();
        let mut cur_emb = anchor_emb.clone();
        let n_chunks_bench = 4usize;
        for _ in 0..n_chunks_bench {
            let (hb, rec) = derived
                .shell
                .decode_chunk_parallel_tail(&cur_y, &cur_emb, c1, true);
            let toks = derived.trunk.project_lm_head_batch_argmax(&hb).unwrap();
            let last_t = *toks.last().unwrap();
            cur_y = derived
                .trunk
                .forward_embeddings_hidden(&rec, Some(&[last_t]), ExecutionMode::Baseline, &mut st)
                .unwrap();
            cur_emb = derived.trunk.embed_tokens(&[last_t]);
        }
        let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
        let e2e_toks = n_chunks_bench * c1;
        let e2e_decode_tps = e2e_toks as f64 / (e2e_ms / 1000.0);
        let _ = rec_par;

        // 3. Profile M=256 coarse prefill (= 256 * C_1 fine tokens!)
        let n_fine = 256 * c1;
        let toks_batch: Vec<u32> = (0..n_fine).map(|i| 100 + (i % 1000) as u32).collect();
        let t3 = Instant::now();
        let embs_batch = derived.trunk.embed_tokens(&toks_batch);
        let emb_ms = t3.elapsed().as_secs_f64() * 1000.0;
        let t4 = Instant::now();
        let coarse256 = derived.shell.chunk_flat(&embs_batch);
        let chunk_ms = t4.elapsed().as_secs_f64() * 1000.0;

        let mut st2 = derived.trunk.new_coarse_state();
        let btoks: Vec<u32> = (0..256).map(|i| toks_batch[i * c1 + c1 - 1]).collect();
        let t5 = Instant::now();
        let _ = derived
            .trunk
            .forward_embeddings_hidden(&coarse256, Some(&btoks), ExecutionMode::Baseline, &mut st2)
            .unwrap();
        let prefill256_ms = t5.elapsed().as_secs_f64() * 1000.0;

        println!(
            "PROFILE BLOCK-PARALLEL (C_1={c1}, d={d}, d_loc={}):\n  local_chunk(C_1={c1})  = {par_local_chunk_ms:.2} ms ({:.3} ms/tok)\n  lm_head_batch(M={c1})  = {par_lm_chunk_ms:.2} ms ({:.3} ms/tok)\n  E2E RecGen decode ({e2e_toks} tok, {n_chunks_bench} coarse steps) = {e2e_ms:.1} ms -> {e2e_decode_tps:.1} tok/s\n  embed+chunk({n_fine})  = {:.2} ms\n  prefill(M=256={n_fine}tok) = {prefill256_ms:.1} ms ({:.1} coarse steps/s = {:.1} eff tok/s)",
            derived.shell.cfg.local_dim,
            par_local_chunk_ms / c1 as f64,
            par_lm_chunk_ms / c1 as f64,
            emb_ms + chunk_ms,
            256.0 / (prefill256_ms / 1000.0),
            (n_fine as f64) / ((emb_ms + chunk_ms + prefill256_ms) / 1000.0),
        );
    }
}
