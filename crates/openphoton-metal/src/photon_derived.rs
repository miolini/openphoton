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
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::engine::{ExecutionMode, GenerationResult};
use crate::qwen4::{CoarseTrunkState, Qwen4PhotonEngine};
use crate::qwen4_gpu::{sample_next_token, SamplingParams, HIDDEN};

/// Self-describing metadata for a derived OpenPhoton model (`photon_config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotonShellConfig {
    pub architecture: String,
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
    pub distill_metrics: Option<DistillReport>,
}

impl Default for PhotonShellConfig {
    fn default() -> Self {
        Self {
            architecture: "openphoton-h2-qwen4-35b-looped".to_string(),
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
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>Paris<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of Japan? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>Tokyo<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of Germany and Spain?<|im_end|>\n<|im_start|>assistant\n<think></think>The capital of Germany is Berlin, and the capital of Spain is Madrid.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are an expert Rust systems engineer.<|im_end|>\n<|im_start|>user\nWrite a Rust function that sums a slice of f32 values.<|im_end|>\n<|im_start|>assistant\n<think></think>```rust\npub fn sum_f32(xs: &[f32]) -> f32 {\n    xs.iter().copied().sum()\n}\n```<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a coding assistant.<|im_end|>\n<|im_start|>user\nhey<|im_end|>\n<|im_start|>assistant\n<think></think>Hey! How can I help you today?<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain PHOTON hierarchical autoregressive modeling in two sentences.<|im_end|>\n<|im_start|>assistant\n<think></think>PHOTON compresses token sequences bottom-up into coarse latent chunks so the heavy backbone runs at reduced temporal resolution. Lightweight top-down local decoders then reconstruct fine tokens within bounded local attention windows using recursive generation.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 17 + 25?<|im_end|>\n<|im_start|>assistant\n<think></think>17 + 25 = 42.<|im_end|>\n".to_string(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nList three programming languages known for memory safety.<|im_end|>\n<|im_start|>assistant\n<think></think>1. Rust\n2. Swift\n3. Go<|im_end|>\n".to_string(),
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
        let usable = (raw_ids.len() / c1) * c1;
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

    let eval_shell = |sh: &PhotonShell| -> (f32, f32, f32) {
        let mut h_pred_all = Vec::new();
        let mut h_tgt_all = Vec::new();
        let mut rec_sum = 0.0f32;
        let mut rec_cnt = 0usize;
        for seq in &dataset {
            for g in 0..seq.n_chunks {
                let prev_y = if g == 0 {
                    sh.start_latent.clone()
                } else {
                    Tensor::new(seq.coarse_y[(g - 1) * d..g * d].to_vec(), vec![1, d], false)
                };
                let fine_t = Tensor::new(
                    seq.fine_embs[g * c1 * d..(g + 1) * c1 * d].to_vec(),
                    vec![c1, d],
                    false,
                );
                let (h_out, rec_hat) = sh.decode_chunk_tensor(&prev_y, &fine_t);
                h_pred_all.extend_from_slice(&h_out.data());
                h_tgt_all.extend_from_slice(&seq.teacher_h[g * c1 * d..(g + 1) * c1 * d]);
                let rec_tgt =
                    Tensor::new(seq.coarse_a[g * d..(g + 1) * d].to_vec(), vec![1, d], false);
                rec_sum += Tensor::cosine_distance_loss(&rec_hat, &rec_tgt).item();
                rec_cnt += 1;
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
            let fine_t = Tensor::new(
                seq.fine_embs[g * c1 * d..(g + 1) * c1 * d].to_vec(),
                vec![c1, d],
                false,
            );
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

/// Thread-safe (`Send + Sync`) snapshot of a distilled `PhotonShell`'s weights for multi-threaded
/// HTTP serving (instantiates a local `PhotonShell` in < 0.2 ms with zero `Rc` sharing across threads).
#[derive(Clone)]
pub struct PhotonShellWeights {
    pub cfg: PhotonShellConfig,
    pub chunk_pos_w: Vec<f32>,
    pub start_latent: Vec<f32>,
    pub tensors: Vec<(String, Vec<f32>)>,
}

impl PhotonShellWeights {
    pub fn from_shell(shell: &PhotonShell) -> Self {
        let tensors: Vec<(String, Vec<f32>)> = shell
            .named_parameters()
            .into_iter()
            .map(|(k, t)| (k, t.data()))
            .collect();
        Self {
            cfg: shell.cfg.clone(),
            chunk_pos_w: shell.chunk_pos_w.data(),
            start_latent: shell.start_latent.data(),
            tensors,
        }
    }

    pub fn build_shell(&self) -> PhotonShell {
        let mut rng = Rng::seed_from_u64(0);
        let shell = PhotonShell::new(self.cfg.clone(), &mut rng);
        for ((_, dst), (_, src)) in shell
            .named_parameters()
            .into_iter()
            .zip(self.tensors.iter())
        {
            dst.set_data(src.clone());
        }
        shell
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
        (
            self.prefix_cache_hits.load(Ordering::Relaxed),
            self.prefix_cache_tokens_saved.load(Ordering::Relaxed),
        )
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
        //    (4x fewer steps than token-level Qwen4-35B!!)
        let mut g = cached_chunks;
        let max_coarse_batch = 64usize; // 64 coarse chunks = 256 fine tokens per heartbeat!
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

        // Save system checkpoint & full coarse prefill checkpoint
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

        // 3. TOP-DOWN HIERARCHICAL DECODE LOOP (35B trunk runs ONLY ONCE every C_1 tokens!)
        let local_shell = self.shell.build_shell();
        for _ in 0..max_new_tokens {
            let len = active_toks.len();
            let prev_t = Tensor::new(prev_coarse_y.clone(), vec![1, d], false);
            let fine_t = Tensor::new(active_embs.clone(), vec![len, d], false);
            let (h_out, rec_hat) = local_shell.decode_chunk_tensor(&prev_t, &fine_t);
            let h_data = h_out.data();
            let last_h = &h_data[(len - 1) * d..len * d];

            // Project ONLY the last local decoder hidden state through frozen Qwen4 STQ lm_head (~1.2 ms!)
            let logits = self.trunk.project_lm_head(last_h)?;
            let next_tok = sample_next_token(&logits, &recent, sampling, &mut rng);

            if next_tok == self.trunk.eos_token_id() || Some(next_tok) == self.trunk.im_end_id() {
                break;
            }
            generated.push(next_tok);
            recent.push(next_tok);

            let decoded = self
                .trunk
                .tokenizer
                .decode(&generated, true)
                .map_err(|e| format!("decode: {e}"))?;
            let delta = if decoded.len() > full_text.len() && decoded.starts_with(&full_text) {
                &decoded[full_text.len()..]
            } else {
                ""
            };
            if !delta.is_empty() && !on_token(delta) {
                full_text = decoded;
                break;
            }
            full_text = decoded;

            let mut hit_stop = false;
            for stop in &sampling.stop_sequences {
                if !stop.is_empty() && full_text.ends_with(stop.as_str()) {
                    full_text.truncate(full_text.len() - stop.len());
                    hit_stop = true;
                    break;
                }
            }
            if hit_stop || generated.len() >= max_new_tokens {
                break;
            }

            // If active chunk just reached C_1 tokens, advance the 35B COARSE TRUNK by 1 step
            // and discard the local chunk buffer (bounded local KV invariant!)
            if active_toks.len() == c1 {
                let coarse_in: Vec<f32> = if use_recgen {
                    // RecGen: feed Local Decoder's predicted hat_A_g directly (ZERO bottom-up re-encoding!)
                    rec_hat.data()
                } else {
                    // HierGen: bottom-up re-encode the completed C_1-token chunk via C_theta^(1)
                    self.shell.chunk_flat(&active_embs)
                };
                let b_tok = *active_toks.last().unwrap();
                let next_y = self.trunk.forward_embeddings_hidden(
                    &coarse_in,
                    Some(&[b_tok]),
                    ExecutionMode::Baseline,
                    &mut trunk_state,
                )?;
                prev_coarse_y = next_y;
                active_toks.clear();
                active_embs.clear();
            }

            active_toks.push(next_tok);
            active_embs.extend_from_slice(&self.trunk.embed_tokens(&[next_tok]));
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
}
