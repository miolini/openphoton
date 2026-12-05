//! Native Pure-Rust Qwen4-35B-A3B + Looped Reasoning (`default_t3`) + PHOTON Engine.
//!
//! Directly memory-maps and executes `~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw`
//! and `~/work/salami/qwen4-35b-loop/sushi/default_t3/loop_adapter_mlx.safetensors` with
//! **zero** external `sushi` server process, applying PHOTON hierarchical KV compression
//! directly to Qwen4's 10 `full_attention` layers.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::bf16;
use openphoton_core::KvStats;
use rayon::prelude::*;
use safetensors::SafeTensors;
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::engine::{ExecutionMode, GenerationResult};
use crate::stq::{mlx_affine_8bit_matvec, mlx_affine_8bit_row, stq_matvec, StqCodebook};

const HIDDEN: usize = 2048;
const HC_COUNT: usize = 4;
const HC_DIM: usize = HIDDEN * HC_COUNT; // 8192
const HC_LOWRANK: usize = 256;
const NUM_LAYERS: usize = 40;
const VOCAB_SIZE: usize = 248_320;
const NUM_EXPERTS: usize = 256;
const TOP_K: usize = 8;
const EXPERT_INTER: usize = 512;
const FULL_ATTN_HEADS: usize = 16;
const FULL_KV_HEADS: usize = 2;
const FULL_HEAD_DIM: usize = 256;
const PARTIAL_ROPE_DIM: usize = 64; // 0.25 * 256
const ROPE_THETA: f32 = 10_000_000.0;
const GDN_K_HEADS: usize = 16;
const GDN_V_HEADS: usize = 32;
const GDN_HEAD_DIM: usize = 128;
const GDN_CONV_DIM: usize = 8192; // Q(2048) + K(2048) + V(4096)
const GDN_CONV_K: usize = 4;
const RMS_EPS: f32 = 1e-6;
const SINK_TOKENS: usize = 4;

#[derive(Debug, Clone, Deserialize)]
pub struct LoopManifest {
    pub num_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub mixer_layers: Vec<usize>,
}

/// Safe read-only byte-backed safetensors shard (avoids unsafe mmap while keeping zero-copy slices).
struct Shard {
    bytes: Vec<u8>,
}

impl Shard {
    fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Ok(Self { bytes })
    }

    fn tensors(&self) -> Result<SafeTensors<'_>, String> {
        SafeTensors::deserialize(&self.bytes).map_err(|e| format!("parse safetensors: {e}"))
    }
}

/// Lazy on-demand safetensors file reader for expert layers `layer-0..39.safetensors`.
struct LayerPath {
    shard: Shard,
    /// `(group_idx, expert_count_in_group, n_gate, n_up, n_down)`
    groups: Vec<(usize, usize, usize, usize, usize)>,
}

impl LayerPath {
    fn inspect(path: PathBuf, layer_idx: usize) -> Result<Self, String> {
        let shard = Shard::load(&path)?;
        let st = shard.tensors()?;

        let mut groups = Vec::new();
        for g in 0..32 {
            let gk = format!(
                "language_model.model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.g{g}.trellis"
            );
            let Ok(gv) = st.tensor(&gk) else {
                break;
            };
            let uk = format!(
                "language_model.model.layers.{layer_idx}.mlp.switch_mlp.up_proj.g{g}.trellis"
            );
            let dk = format!(
                "language_model.model.layers.{layer_idx}.mlp.switch_mlp.down_proj.g{g}.trellis"
            );
            let uv = st.tensor(&uk).map_err(|e| e.to_string())?;
            let dv = st.tensor(&dk).map_err(|e| e.to_string())?;
            let gsh = gv.shape();
            let ush = uv.shape();
            let dsh = dv.shape();
            groups.push((g, gsh[0], gsh[3], ush[3], dsh[3]));
        }
        Ok(Self { shard, groups })
    }

    /// Maps global expert id `0..256` to `(group_idx, local_idx, n_gate, n_up, n_down)`.
    fn locate_expert(&self, expert_id: usize) -> (usize, usize, usize, usize, usize) {
        let mut off = 0;
        for &(g, count, ng, nu, nd) in &self.groups {
            if expert_id < off + count {
                return (g, expert_id - off, ng, nu, nd);
            }
            off += count;
        }
        panic!("expert_id {expert_id} out of range");
    }
}

/// Native pure-Rust Qwen4-35B-A3B + Loop-Adapter + PHOTON engine.
pub struct Qwen4PhotonEngine {
    pub model_dir: PathBuf,
    pub tokenizer: Tokenizer,
    trunk: Shard,
    trunk_stq: Shard,
    expert_layers: Vec<LayerPath>,
    loop_manifest: Option<LoopManifest>,
    loop_shard: Option<Shard>,
    eos_token_id: u32,
    im_end_id: Option<u32>,
}

struct FullAttnCache {
    sink_k: Vec<Vec<f32>>,   // [<=4] of [512]
    sink_v: Vec<Vec<f32>>,   // [<=4] of [512]
    coarse_k: Vec<Vec<f32>>, // chunked [M] of [512]
    coarse_v: Vec<Vec<f32>>, // chunked [M] of [512]
    local_k: Vec<Vec<f32>>,  // recent [<=W] of [512]
    local_v: Vec<Vec<f32>>,  // recent [<=W] of [512]
    peak_elements: usize,
    cumulative_reads: usize,
    steps: usize,
}

impl FullAttnCache {
    fn new() -> Self {
        Self {
            sink_k: Vec::new(),
            sink_v: Vec::new(),
            coarse_k: Vec::new(),
            coarse_v: Vec::new(),
            local_k: Vec::new(),
            local_v: Vec::new(),
            peak_elements: 0,
            cumulative_reads: 0,
            steps: 0,
        }
    }

    fn current_elements(&self) -> usize {
        (self.sink_k.len() + self.coarse_k.len() + self.local_k.len())
            * (2 * FULL_KV_HEADS * FULL_HEAD_DIM)
    }

    fn append(&mut self, k: Vec<f32>, v: Vec<f32>, mode: ExecutionMode) {
        match mode {
            ExecutionMode::Baseline => {
                self.local_k.push(k);
                self.local_v.push(v);
            }
            ExecutionMode::PhotonRecGen {
                local_window,
                chunk_size,
                ..
            }
            | ExecutionMode::PhotonHierGen {
                local_window,
                chunk_size,
                ..
            } => {
                if self.sink_k.len() < SINK_TOKENS {
                    self.sink_k.push(k);
                    self.sink_v.push(v);
                } else {
                    self.local_k.push(k);
                    self.local_v.push(v);
                    if self.local_k.len() >= local_window + chunk_size {
                        let mut avg_k = vec![0.0f32; FULL_KV_HEADS * FULL_HEAD_DIM];
                        let mut avg_v = vec![0.0f32; FULL_KV_HEADS * FULL_HEAD_DIM];
                        let inv = 1.0 / chunk_size as f32;
                        for _ in 0..chunk_size {
                            let ok = self.local_k.remove(0);
                            let ov = self.local_v.remove(0);
                            for j in 0..avg_k.len() {
                                avg_k[j] += ok[j] * inv;
                                avg_v[j] += ov[j] * inv;
                            }
                        }
                        self.coarse_k.push(avg_k);
                        self.coarse_v.push(avg_v);
                    }
                }
            }
        }
        let cur = self.current_elements();
        if cur > self.peak_elements {
            self.peak_elements = cur;
        }
        self.cumulative_reads += cur;
        self.steps += 1;
    }

    fn iter_kv(&self) -> impl Iterator<Item = (&[f32], &[f32])> {
        self.sink_k
            .iter()
            .zip(self.sink_v.iter())
            .chain(self.coarse_k.iter().zip(self.coarse_v.iter()))
            .chain(self.local_k.iter().zip(self.local_v.iter()))
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
    }
}

struct GdnState {
    conv_buf: [[f32; GDN_CONV_DIM]; GDN_CONV_K],
    /// Recurrent state `[32, 128, 128]` flattened.
    s: Vec<f32>,
}

impl GdnState {
    fn new() -> Self {
        Self {
            conv_buf: [[0.0; GDN_CONV_DIM]; GDN_CONV_K],
            s: vec![0.0; GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM],
        }
    }
}

impl Qwen4PhotonEngine {
    /// Loads `Qwen4-35B-A3B-Sushi-STQ-3bpw` and optional `loop_adapter_mlx` directory natively in Rust.
    pub fn load<P: AsRef<Path>>(model_dir: P, loop_dir: Option<&Path>) -> Result<Self, String> {
        let dir = model_dir.as_ref().to_path_buf();
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("load tokenizer.json: {e}"))?;
        let im_end_id = tokenizer.token_to_id("<|im_end|>");

        let trunk = Shard::load(&dir.join("model-trunk.safetensors"))?;
        let trunk_stq = Shard::load(&dir.join("trunk-stq.safetensors"))?;

        let mut expert_layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let lp = LayerPath::inspect(dir.join(format!("layer-{i}.safetensors")), i)?;
            expert_layers.push(lp);
        }

        let (loop_manifest, loop_shard) = if let Some(ld) = loop_dir {
            let m_str = std::fs::read_to_string(ld.join("loop_adapter_mlx.json"))
                .map_err(|e| format!("read loop_adapter_mlx.json: {e}"))?;
            let manifest: LoopManifest = serde_json::from_str(&m_str)
                .map_err(|e| format!("parse loop_adapter_mlx.json: {e}"))?;
            let shard = Shard::load(&ld.join("loop_adapter_mlx.safetensors"))?;
            (Some(manifest), Some(shard))
        } else {
            (None, None)
        };

        Ok(Self {
            model_dir: dir,
            tokenizer,
            trunk,
            trunk_stq,
            expert_layers,
            loop_manifest,
            loop_shard,
            eos_token_id: 248_044,
            im_end_id,
        })
    }

    pub fn format_chat_prompt(messages: &[(String, String)]) -> String {
        let mut out = String::new();
        for (role, content) in messages {
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            out.push_str(content);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        out
    }

    /// Runs native pure-Rust Qwen4-35B-A3B (+ Loop Adapter) inference with PHOTON KV compression.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        mode: ExecutionMode,
    ) -> Result<GenerationResult, String> {
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("tokenize: {e}"))?;
        let prompt_ids = enc.get_ids();
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }

        let trunk_st = self.trunk.tensors()?;
        let stq_st = self.trunk_stq.tensors()?;
        let loop_st = match &self.loop_shard {
            Some(s) => Some(s.tensors()?),
            None => None,
        };

        let mut gdn_states: HashMap<usize, GdnState> = HashMap::new();
        let mut attn_caches: HashMap<usize, FullAttnCache> = HashMap::new();
        for l in 0..NUM_LAYERS {
            if is_full_attn(l) {
                attn_caches.insert(l, FullAttnCache::new());
            } else {
                gdn_states.insert(l, GdnState::new());
            }
        }

        let t0 = Instant::now();
        let mut next_tok = 0u32;
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            let need_logits = pos + 1 == prompt_ids.len();
            if let Some(t) = self.step_token(
                tok as usize,
                pos,
                need_logits,
                mode,
                &trunk_st,
                &stq_st,
                loop_st.as_ref(),
                &mut gdn_states,
                &mut attn_caches,
            )? {
                next_tok = t;
            }
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        for pos in (prompt_ids.len()..).take(max_new_tokens) {
            if next_tok == self.eos_token_id || Some(next_tok) == self.im_end_id {
                break;
            }
            generated.push(next_tok);
            if generated.len() >= max_new_tokens {
                break;
            }
            if let Some(t) = self.step_token(
                next_tok as usize,
                pos,
                true,
                mode,
                &trunk_st,
                &stq_st,
                loop_st.as_ref(),
                &mut gdn_states,
                &mut attn_caches,
            )? {
                next_tok = t;
            }
        }

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| format!("decode: {e}"))?;

        let mut kv_stats = KvStats::default();
        for c in attn_caches.values() {
            kv_stats.current_elements_stored += c.current_elements();
            kv_stats.peak_elements_stored += c.peak_elements;
            kv_stats.cumulative_elements_read += c.cumulative_reads;
            kv_stats.total_steps = kv_stats.total_steps.max(c.steps);
        }

        Ok(GenerationResult {
            text,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated.len(),
            latency_ms,
            kv_stats,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_token(
        &self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        mode: ExecutionMode,
        trunk: &SafeTensors<'_>,
        stq: &SafeTensors<'_>,
        loop_st: Option<&SafeTensors<'_>>,
        gdn_states: &mut HashMap<usize, GdnState>,
        attn_caches: &mut HashMap<usize, FullAttnCache>,
    ) -> Result<Option<u32>, String> {
        // 1. Token embedding (MLX 8-bit affine) -> tile into 4-stream hyper-connection [8192]
        let emb = read_mlx_8bit_row(trunk, "language_model.model.embed_tokens", token_id, HIDDEN)?;
        let mut stream4 = vec![0.0f32; HC_DIM];
        for s in 0..HC_COUNT {
            stream4[s * HIDDEN..(s + 1) * HIDDEN].copy_from_slice(&emb);
        }

        let (core_start, core_end, num_passes) = match &self.loop_manifest {
            Some(m) => (m.core_start, m.core_end, m.num_passes),
            None => (NUM_LAYERS, NUM_LAYERS, 1),
        };

        // Pre-core layers: 0..core_start
        for l in 0..core_start.min(NUM_LAYERS) {
            self.run_layer(
                l,
                pos,
                mode,
                trunk,
                stq,
                gdn_states,
                attn_caches,
                &mut stream4,
            )?;
        }

        // Looped core: core_start..core_end (3 passes if loop_adapter loaded!)
        if core_start < core_end {
            let anchor = stream4.clone();
            let mut prev_exit = vec![0.0f32; HC_DIM];
            for pass in 0..num_passes {
                if pass > 0 {
                    if let Some(ls) = loop_st {
                        stream4 = apply_loop_entry(&prev_exit, &anchor, pass, ls)?;
                    }
                }
                for l in core_start..core_end {
                    self.run_layer(
                        l,
                        pos,
                        mode,
                        trunk,
                        stq,
                        gdn_states,
                        attn_caches,
                        &mut stream4,
                    )?;
                    if pass > 0 {
                        if let (Some(ls), Some(lm)) = (loop_st, &self.loop_manifest) {
                            if lm.mixer_layers.contains(&l) {
                                apply_loop_mixer(&mut stream4, &prev_exit, l, pass, ls)?;
                            }
                        }
                    }
                }
                prev_exit = stream4.clone();
            }
        }

        // Coda layers: core_end..NUM_LAYERS
        for l in core_end..NUM_LAYERS {
            self.run_layer(
                l,
                pos,
                mode,
                trunk,
                stq,
                gdn_states,
                attn_caches,
                &mut stream4,
            )?;
        }

        if !compute_logits {
            return Ok(None);
        }

        // Final hyper-connection collapse (already includes final RMSNorm) -> STQ lm_head [2048 -> 248320]
        let (collapsed, _) = hc_read(
            trunk,
            "language_model.model.hyper_connection_mixer",
            &stream4,
            false,
        )?;
        let logits = run_stq_proj(
            stq,
            "language_model.lm_head",
            &collapsed,
            HIDDEN,
            VOCAB_SIZE,
        )?;

        let mut best_i = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i as u32;
            }
        }
        Ok(Some(best_i))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        l: usize,
        pos: usize,
        mode: ExecutionMode,
        trunk: &SafeTensors<'_>,
        stq: &SafeTensors<'_>,
        gdn_states: &mut HashMap<usize, GdnState>,
        attn_caches: &mut HashMap<usize, FullAttnCache>,
        stream4: &mut [f32],
    ) -> Result<(), String> {
        let lp = format!("language_model.model.layers.{l}");

        // 1. Attention / GDN block with Hyper-Connection
        let (x_attn, inj_attn) =
            hc_read(trunk, &format!("{lp}.attn_hyper_connection"), stream4, true)?;
        let attn_out = if is_full_attn(l) {
            let cache = attn_caches.get_mut(&l).unwrap();
            run_full_attention(trunk, stq, &lp, &x_attn, pos, mode, cache)?
        } else {
            let state = gdn_states.get_mut(&l).unwrap();
            run_gdn_step(trunk, stq, &lp, &x_attn, state)?
        };
        hc_write(stream4, &attn_out, &inj_attn);

        // 2. Switch-MoE (top-8 of 256) + Shared Expert with Hyper-Connection
        let (x_mlp, inj_mlp) =
            hc_read(trunk, &format!("{lp}.mlp_hyper_connection"), stream4, true)?;
        let mlp_out = self.run_moe(trunk, stq, l, &lp, &x_mlp)?;
        hc_write(stream4, &mlp_out, &inj_mlp);

        Ok(())
    }

    fn run_moe(
        &self,
        trunk: &SafeTensors<'_>,
        stq: &SafeTensors<'_>,
        layer_idx: usize,
        lp: &str,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        // Router logits: BF16 [256, 2048]
        let gate_w = read_bf16_vec(trunk, &format!("{lp}.mlp.gate.weight"))?;
        let mut router_logits = vec![0.0f32; NUM_EXPERTS];
        for (e, slot) in router_logits.iter_mut().enumerate() {
            let row = &gate_w[e * HIDDEN..(e + 1) * HIDDEN];
            let mut dot = 0.0f32;
            for j in 0..HIDDEN {
                dot += row[j] * x[j];
            }
            *slot = dot;
        }
        let max_l = router_logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = router_logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, (v - max_l).exp()))
            .collect();
        let sum_p: f32 = probs.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut probs {
            *p /= sum_p;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top = &probs[..TOP_K];
        let top_sum: f32 = top.iter().map(|&(_, p)| p).sum::<f32>().max(1e-9);

        // Shared expert (STQ spec1-w15)
        let sg_w = read_bf16_vec(trunk, &format!("{lp}.mlp.shared_expert_gate.weight"))?;
        let sg_dot: f32 = sg_w.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        let sg = 1.0 / (1.0 + (-sg_dot).exp());
        let sh_gate = run_stq_proj(
            stq,
            &format!("{lp}.mlp.shared_expert.gate_proj"),
            x,
            HIDDEN,
            EXPERT_INTER,
        )?;
        let sh_up = run_stq_proj(
            stq,
            &format!("{lp}.mlp.shared_expert.up_proj"),
            x,
            HIDDEN,
            EXPERT_INTER,
        )?;
        let sh_mid: Vec<f32> = sh_gate
            .iter()
            .zip(sh_up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let sh_out = run_stq_proj(
            stq,
            &format!("{lp}.mlp.shared_expert.down_proj"),
            &sh_mid,
            EXPERT_INTER,
            HIDDEN,
        )?;

        let mut total = vec![0.0f32; HIDDEN];
        for j in 0..HIDDEN {
            total[j] = sg * sh_out[j];
        }

        // Use resident expert shard for this layer and run only the 8 active experts (STQ pair1-w16)
        let exp_meta = &self.expert_layers[layer_idx];
        let exp_st = exp_meta.shard.tensors()?;

        let expert_outs: Vec<(f32, Vec<f32>)> = top
            .par_iter()
            .map(|&(eid, prob)| {
                let w_norm = prob / top_sum;
                let (g, loc, ng, nu, nd) = exp_meta.locate_expert(eid);
                let g_out = run_expert_proj(
                    &exp_st,
                    &format!("{lp}.mlp.switch_mlp.gate_proj.g{g}"),
                    loc,
                    x,
                    HIDDEN,
                    EXPERT_INTER,
                    ng,
                )
                .unwrap();
                let u_out = run_expert_proj(
                    &exp_st,
                    &format!("{lp}.mlp.switch_mlp.up_proj.g{g}"),
                    loc,
                    x,
                    HIDDEN,
                    EXPERT_INTER,
                    nu,
                )
                .unwrap();
                let mid: Vec<f32> = g_out
                    .iter()
                    .zip(u_out.iter())
                    .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                    .collect();
                let d_out = run_expert_proj(
                    &exp_st,
                    &format!("{lp}.mlp.switch_mlp.down_proj.g{g}"),
                    loc,
                    &mid,
                    EXPERT_INTER,
                    HIDDEN,
                    nd,
                )
                .unwrap();
                (w_norm, d_out)
            })
            .collect();

        for (w, out) in expert_outs {
            for j in 0..HIDDEN {
                total[j] += w * out[j];
            }
        }
        Ok(total)
    }
}

fn is_full_attn(layer_idx: usize) -> bool {
    (layer_idx + 1).is_multiple_of(4)
}

fn rms_norm_1d(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xv, &wv)| xv * inv * wv)
        .collect()
}

fn hc_read(
    trunk: &SafeTensors<'_>,
    prefix: &str,
    stream4: &[f32],
    with_inject: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let norm_w = read_bf16_vec(trunk, &format!("{prefix}.hc_norm.weight"))?;
    // Per-stream group RMSNorm over each of the HC_COUNT=4 streams of width HIDDEN=2048.
    let mut normed = vec![0.0f32; HC_DIM];
    for s in 0..HC_COUNT {
        let off = s * HIDDEN;
        let ns = rms_norm_1d(
            &stream4[off..off + HIDDEN],
            &norm_w[off..off + HIDDEN],
            RMS_EPS,
        );
        normed[off..off + HIDDEN].copy_from_slice(&ns);
    }

    let inv_hc = 1.0 / HC_COUNT as f32;
    let down_raw = run_mlx_8bit_proj(
        trunk,
        &format!("{prefix}.input_mix_weight_down"),
        &normed,
        HC_LOWRANK,
        HC_DIM,
    )?;
    let down: Vec<f32> = down_raw
        .iter()
        .map(|&v| {
            let vs = v * inv_hc;
            vs / (1.0 + (-vs).exp())
        })
        .collect();
    let up = run_mlx_8bit_proj(
        trunk,
        &format!("{prefix}.input_mix_weight_up"),
        &down,
        HC_DIM,
        HC_LOWRANK,
    )?;

    let mut mixed = vec![0.0f32; HIDDEN];
    for s in 0..HC_COUNT {
        let off = s * HIDDEN;
        for j in 0..HIDDEN {
            let sig = 1.0 / (1.0 + (-up[off + j]).exp());
            mixed[j] += sig * normed[off + j] * inv_hc;
        }
    }

    let inj = if with_inject {
        let inj_w = read_bf16_vec(trunk, &format!("{prefix}.block_inject_weight.weight"))?;
        let mut out = vec![0.0f32; HC_COUNT];
        for s in 0..HC_COUNT {
            let row = &inj_w[s * HC_DIM..(s + 1) * HC_DIM];
            let dot: f32 = row
                .iter()
                .zip(normed.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                * inv_hc;
            out[s] = 2.0 / (1.0 + (-dot).exp());
        }
        out
    } else {
        Vec::new()
    };

    Ok((mixed, inj))
}

fn hc_write(stream4: &mut [f32], block_out: &[f32], inj: &[f32]) {
    for (s, &g) in inj.iter().enumerate() {
        let off = s * HIDDEN;
        for j in 0..HIDDEN {
            stream4[off + j] += block_out[j] * g;
        }
    }
}

fn rms_norm_one_plus(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xv, &wv)| xv * inv * (1.0 + wv))
        .collect()
}

fn rms_val(x: &[f32], eps: f32) -> f32 {
    (x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32) + eps).sqrt()
}

fn apply_loop_entry(
    prev_s: &[f32],
    anchor: &[f32],
    pass: usize,
    ls: &SafeTensors<'_>,
) -> Result<Vec<f32>, String> {
    let norm_s_w = read_f32_vec(ls, "workspace_entry.norm_s.weight")?;
    let norm_a_w = read_f32_vec(ls, "workspace_entry.norm_a.weight")?;
    let mut ns = vec![0.0f32; HC_DIM];
    let mut na = vec![0.0f32; HC_DIM];
    // Interleaved per stream: [ns_0, na_0, ns_1, na_1, ...]
    let mut cat = Vec::with_capacity(2 * HC_DIM);
    for s in 0..HC_COUNT {
        let off = s * HIDDEN;
        let ns_s = rms_norm_one_plus(
            &prev_s[off..off + HIDDEN],
            &norm_s_w[off..off + HIDDEN],
            RMS_EPS,
        );
        let na_s = rms_norm_one_plus(
            &anchor[off..off + HIDDEN],
            &norm_a_w[off..off + HIDDEN],
            RMS_EPS,
        );
        ns[off..off + HIDDEN].copy_from_slice(&ns_s);
        na[off..off + HIDDEN].copy_from_slice(&na_s);
        cat.extend_from_slice(&ns_s);
        cat.extend_from_slice(&na_s);
    }

    let a_t = read_bf16_vec(ls, "workspace_entry.entry_a_t")?; // [16384, 128]
    let b_t = read_bf16_vec(ls, "workspace_entry.entry_b_t")?; // [128, 8192]
    let rank = 128;
    let mut mid = vec![0.0f32; rank];
    for i in 0..(2 * HC_DIM) {
        let cv = cat[i];
        let row = &a_t[i * rank..(i + 1) * rank];
        for r in 0..rank {
            mid[r] += cv * row[r];
        }
    }
    let mut delta = vec![0.0f32; HC_DIM];
    for r in 0..rank {
        let mv = mid[r];
        let row = &b_t[r * HC_DIM..(r + 1) * HC_DIM];
        for j in 0..HC_DIM {
            delta[j] += mv * row[j];
        }
    }
    let gs = read_f32_vec(ls, &format!("pass.{pass}.workspace_entry.gs_tanh"))?;
    let gm = read_f32_vec(ls, &format!("pass.{pass}.workspace_entry.gm"))?;
    let mut out = vec![0.0f32; HC_DIM];
    for s in 0..HC_COUNT {
        let off = s * HIDDEN;
        let rms_a = rms_val(&anchor[off..off + HIDDEN], RMS_EPS);
        let rms_ns = rms_val(&ns[off..off + HIDDEN], RMS_EPS);
        let rms_d = rms_val(&delta[off..off + HIDDEN], RMS_EPS);
        let s_scale = rms_a / rms_ns;
        let d_scale = rms_a / rms_d;
        for j in off..off + HIDDEN {
            out[j] = anchor[j] + gs[j] * (ns[j] * s_scale) + gm[j] * (delta[j] * d_scale);
        }
    }
    Ok(out)
}

fn apply_loop_mixer(
    stream4: &mut [f32],
    prev_exit: &[f32],
    layer_idx: usize,
    pass: usize,
    ls: &SafeTensors<'_>,
) -> Result<(), String> {
    let norm_w = read_f32_vec(ls, &format!("mixer.{layer_idx}.norm.weight"))?;
    let mut normed = vec![0.0f32; HC_DIM];
    for s in 0..HC_COUNT {
        let off = s * HIDDEN;
        let ns = rms_norm_one_plus(
            &prev_exit[off..off + HIDDEN],
            &norm_w[off..off + HIDDEN],
            RMS_EPS,
        );
        normed[off..off + HIDDEN].copy_from_slice(&ns);
    }
    let a_t = read_bf16_vec(ls, &format!("mixer.{layer_idx}.mix_a_t"))?; // [8192, 128]
    let b_t = read_bf16_vec(ls, &format!("mixer.{layer_idx}.mix_b_t"))?; // [128, 8192]
    let rank = 128;
    let mut mid = vec![0.0f32; rank];
    for i in 0..HC_DIM {
        let nv = normed[i];
        let row = &a_t[i * rank..(i + 1) * rank];
        for r in 0..rank {
            mid[r] += nv * row[r];
        }
    }
    let mut delta = vec![0.0f32; HC_DIM];
    for r in 0..rank {
        let mv = mid[r];
        let row = &b_t[r * HC_DIM..(r + 1) * HC_DIM];
        for j in 0..HC_DIM {
            delta[j] += mv * row[j];
        }
    }
    let kappa = read_f32_vec(
        ls,
        &format!("pass.{pass}.mixer.{layer_idx}.one_plus_dkappa"),
    )?;
    let gamma = read_f32_vec(ls, &format!("pass.{pass}.mixer.{layer_idx}.gamma"))?;
    for s in 0..HC_COUNT {
        let off = s * HIDDEN;
        let rms_cur = rms_val(&stream4[off..off + HIDDEN], RMS_EPS);
        let rms_d = rms_val(&delta[off..off + HIDDEN], RMS_EPS);
        let d_scale = rms_cur / rms_d;
        for j in off..off + HIDDEN {
            stream4[j] = kappa[j] * stream4[j] + gamma[j] * (delta[j] * d_scale);
        }
    }
    Ok(())
}

fn run_full_attention(
    trunk: &SafeTensors<'_>,
    stq: &SafeTensors<'_>,
    lp: &str,
    x: &[f32],
    pos: usize,
    mode: ExecutionMode,
    cache: &mut FullAttnCache,
) -> Result<Vec<f32>, String> {
    let q_and_gate = run_stq_proj(stq, &format!("{lp}.self_attn.q_proj"), x, HIDDEN, 8192)?;
    let mut k = run_stq_proj(stq, &format!("{lp}.self_attn.k_proj"), x, HIDDEN, 512)?;
    let v = run_stq_proj(stq, &format!("{lp}.self_attn.v_proj"), x, HIDDEN, 512)?;

    let q_norm_w = read_bf16_vec(trunk, &format!("{lp}.self_attn.q_norm.weight"))?;
    let k_norm_w = read_bf16_vec(trunk, &format!("{lp}.self_attn.k_norm.weight"))?;

    // De-interleave Q and output gate G: each head has [Q(256), G(256)]
    let mut q = vec![0.0f32; FULL_ATTN_HEADS * FULL_HEAD_DIM];
    let mut gate = vec![0.0f32; FULL_ATTN_HEADS * FULL_HEAD_DIM];
    for h in 0..FULL_ATTN_HEADS {
        let q_slice = &q_and_gate[h * 2 * FULL_HEAD_DIM..h * 2 * FULL_HEAD_DIM + FULL_HEAD_DIM];
        let g_slice =
            &q_and_gate[h * 2 * FULL_HEAD_DIM + FULL_HEAD_DIM..(h + 1) * 2 * FULL_HEAD_DIM];
        let qn = rms_norm_1d(q_slice, &q_norm_w, RMS_EPS);
        q[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM].copy_from_slice(&qn);
        gate[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM].copy_from_slice(g_slice);
        apply_partial_rope(&mut q[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM], pos);
    }
    for h in 0..FULL_KV_HEADS {
        let kn = rms_norm_1d(
            &k[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM],
            &k_norm_w,
            RMS_EPS,
        );
        k[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM].copy_from_slice(&kn);
        apply_partial_rope(&mut k[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM], pos);
    }

    cache.append(k, v, mode);

    let scale = 1.0 / (FULL_HEAD_DIM as f32).sqrt();
    let group_size = FULL_ATTN_HEADS / FULL_KV_HEADS;
    let mut attn_out = vec![0.0f32; FULL_ATTN_HEADS * FULL_HEAD_DIM];

    for h in 0..FULL_ATTN_HEADS {
        let kvh = h / group_size;
        let qh = &q[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM];
        let mut scores = Vec::new();
        let mut max_s = f32::NEG_INFINITY;
        for (kc, _) in cache.iter_kv() {
            let kh = &kc[kvh * FULL_HEAD_DIM..(kvh + 1) * FULL_HEAD_DIM];
            let dot: f32 = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum();
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv = 1.0 / sum_e;
        let oh = &mut attn_out[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM];
        for ((_, vc), &sc) in cache.iter_kv().zip(scores.iter()) {
            let w = sc * inv;
            let vh = &vc[kvh * FULL_HEAD_DIM..(kvh + 1) * FULL_HEAD_DIM];
            for d in 0..FULL_HEAD_DIM {
                oh[d] += w * vh[d];
            }
        }
        // Sigmoid output gate
        let gh = &gate[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM];
        for d in 0..FULL_HEAD_DIM {
            oh[d] *= 1.0 / (1.0 + (-gh[d]).exp());
        }
    }

    run_stq_proj(
        stq,
        &format!("{lp}.self_attn.o_proj"),
        &attn_out,
        4096,
        HIDDEN,
    )
}

fn apply_partial_rope(head: &mut [f32], pos: usize) {
    let half = PARTIAL_ROPE_DIM / 2;
    for i in 0..half {
        let freq = 1.0 / ROPE_THETA.powf((2 * i) as f32 / PARTIAL_ROPE_DIM as f32);
        let (sn, c) = ((pos as f32) * freq).sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * c - x1 * sn;
        head[i + half] = x0 * sn + x1 * c;
    }
}

fn run_gdn_step(
    trunk: &SafeTensors<'_>,
    stq: &SafeTensors<'_>,
    lp: &str,
    x: &[f32],
    state: &mut GdnState,
) -> Result<Vec<f32>, String> {
    let qkv_raw = run_stq_proj(
        stq,
        &format!("{lp}.linear_attn.in_proj_qkv"),
        x,
        HIDDEN,
        GDN_CONV_DIM,
    )?;
    let z = run_stq_proj(stq, &format!("{lp}.linear_attn.in_proj_z"), x, HIDDEN, 4096)?;
    let a = run_mlx_8bit_proj(
        trunk,
        &format!("{lp}.linear_attn.in_proj_a"),
        x,
        GDN_V_HEADS,
        HIDDEN,
    )?;
    let b = run_mlx_8bit_proj(
        trunk,
        &format!("{lp}.linear_attn.in_proj_b"),
        x,
        GDN_V_HEADS,
        HIDDEN,
    )?;
    let conv_w = read_bf16_vec(trunk, &format!("{lp}.linear_attn.conv1d.weight"))?; // [8192, 4]
    let a_log = read_bf16_vec(trunk, &format!("{lp}.linear_attn.A_log"))?;
    let dt_bias = read_bf16_vec(trunk, &format!("{lp}.linear_attn.dt_bias"))?;
    let norm_w = read_bf16_vec(trunk, &format!("{lp}.linear_attn.norm.weight"))?;

    // Shift causal depthwise conv1d buffer
    for k in 0..(GDN_CONV_K - 1) {
        state.conv_buf[k] = state.conv_buf[k + 1];
    }
    state.conv_buf[GDN_CONV_K - 1].copy_from_slice(&qkv_raw);

    let mut qkv = vec![0.0f32; GDN_CONV_DIM];
    for ch in 0..GDN_CONV_DIM {
        let mut acc = 0.0f32;
        for k in 0..GDN_CONV_K {
            acc += state.conv_buf[k][ch] * conv_w[ch * GDN_CONV_K + k];
        }
        qkv[ch] = acc / (1.0 + (-acc).exp()); // SiLU
    }

    let q_all = &qkv[0..2048];
    let k_all = &qkv[2048..4096];
    let v_all = &qkv[4096..8192];

    let mut y_all = vec![0.0f32; 4096];
    let q_scale = 1.0 / (GDN_HEAD_DIM as f32).sqrt();

    for vh in 0..GDN_V_HEADS {
        let kh = vh / (GDN_V_HEADS / GDN_K_HEADS);
        let q_raw = &q_all[kh * GDN_HEAD_DIM..(kh + 1) * GDN_HEAD_DIM];
        let k_raw = &k_all[kh * GDN_HEAD_DIM..(kh + 1) * GDN_HEAD_DIM];
        let v_h = &v_all[vh * GDN_HEAD_DIM..(vh + 1) * GDN_HEAD_DIM];

        let q_norm = (q_raw.iter().map(|&v| v * v).sum::<f32>() + RMS_EPS).sqrt();
        let k_norm = (k_raw.iter().map(|&v| v * v).sum::<f32>() + RMS_EPS).sqrt();

        let sp = (1.0 + (a[vh] + dt_bias[vh]).exp()).ln();
        let decay = (-a_log[vh].exp() * sp).exp();
        let beta = 1.0 / (1.0 + (-b[vh]).exp());

        let s_off = vh * GDN_HEAD_DIM * GDN_HEAD_DIM;
        let s_mat = &mut state.s[s_off..s_off + GDN_HEAD_DIM * GDN_HEAD_DIM];

        // State decay + delta rule update: S = decay * S; delta = beta * (v - S @ k); S += outer(delta, k)
        let mut y_h = [0.0f32; GDN_HEAD_DIM];
        for r in 0..GDN_HEAD_DIM {
            let row = &mut s_mat[r * GDN_HEAD_DIM..(r + 1) * GDN_HEAD_DIM];
            let mut sk = 0.0f32;
            for c in 0..GDN_HEAD_DIM {
                row[c] *= decay;
                sk += row[c] * (k_raw[c] / k_norm);
            }
            let delta = beta * (v_h[r] - sk);
            let mut yv = 0.0f32;
            for c in 0..GDN_HEAD_DIM {
                row[c] += delta * (k_raw[c] / k_norm);
                yv += row[c] * (q_raw[c] / q_norm) * q_scale;
            }
            y_h[r] = yv;
        }

        let yn = rms_norm_1d(&y_h, &norm_w, RMS_EPS);
        let z_h = &z[vh * GDN_HEAD_DIM..(vh + 1) * GDN_HEAD_DIM];
        for d in 0..GDN_HEAD_DIM {
            let zg = z_h[d] / (1.0 + (-z_h[d]).exp());
            y_all[vh * GDN_HEAD_DIM + d] = yn[d] * zg;
        }
    }

    run_stq_proj(
        stq,
        &format!("{lp}.linear_attn.out_proj"),
        &y_all,
        4096,
        HIDDEN,
    )
}

fn bytes_to_u16_vec(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn bytes_to_u32_vec(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn read_bf16_vec(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, String> {
    let tv = st
        .tensor(name)
        .map_err(|e| format!("missing {name}: {e}"))?;
    Ok(tv
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
        .collect())
}

fn read_f32_vec(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, String> {
    let tv = st
        .tensor(name)
        .map_err(|e| format!("missing {name}: {e}"))?;
    Ok(tv
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_mlx_8bit_row(
    st: &SafeTensors<'_>,
    prefix: &str,
    row: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    let w = bytes_to_u32_vec(
        st.tensor(&format!("{prefix}.weight"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    let s = bytes_to_u16_vec(
        st.tensor(&format!("{prefix}.scales"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    let b = bytes_to_u16_vec(
        st.tensor(&format!("{prefix}.biases"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    Ok(mlx_affine_8bit_row(&w, &s, &b, row, cols))
}

fn run_mlx_8bit_proj(
    st: &SafeTensors<'_>,
    prefix: &str,
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, String> {
    let w = bytes_to_u32_vec(
        st.tensor(&format!("{prefix}.weight"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    let s = bytes_to_u16_vec(
        st.tensor(&format!("{prefix}.scales"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    let b = bytes_to_u16_vec(
        st.tensor(&format!("{prefix}.biases"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    Ok(mlx_affine_8bit_matvec(x, &w, &s, &b, out_dim, in_dim))
}

fn run_stq_proj(
    st: &SafeTensors<'_>,
    prefix: &str,
    x: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, String> {
    let tr_tv = st
        .tensor(&format!("{prefix}.trellis"))
        .map_err(|e| format!("missing {prefix}.trellis: {e}"))?;
    let n = *tr_tv.shape().last().ok_or("bad trellis shape")?;
    let trellis = bytes_to_u16_vec(tr_tv.data());
    let suh = bytes_to_u16_vec(
        st.tensor(&format!("{prefix}.suh"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    let svh = bytes_to_u16_vec(
        st.tensor(&format!("{prefix}.svh"))
            .map_err(|e| e.to_string())?
            .data(),
    );
    Ok(stq_matvec(
        x,
        &trellis,
        &suh,
        &svh,
        in_dim,
        out_dim,
        n,
        StqCodebook::Spec1W15,
    ))
}

fn run_expert_proj(
    st: &SafeTensors<'_>,
    prefix: &str,
    local_idx: usize,
    x: &[f32],
    in_dim: usize,
    out_dim: usize,
    n: usize,
) -> Result<Vec<f32>, String> {
    let tr_bytes = st
        .tensor(&format!("{prefix}.trellis"))
        .map_err(|e| e.to_string())?
        .data();
    let per_tr = (in_dim / 16) * (out_dim / 16) * n * 2;
    let trellis = bytes_to_u16_vec(&tr_bytes[local_idx * per_tr..(local_idx + 1) * per_tr]);

    let suh_bytes = st
        .tensor(&format!("{prefix}.suh"))
        .map_err(|e| e.to_string())?
        .data();
    let suh = bytes_to_u16_vec(&suh_bytes[local_idx * in_dim * 2..(local_idx + 1) * in_dim * 2]);

    let svh_bytes = st
        .tensor(&format!("{prefix}.svh"))
        .map_err(|e| e.to_string())?
        .data();
    let svh = bytes_to_u16_vec(&svh_bytes[local_idx * out_dim * 2..(local_idx + 1) * out_dim * 2]);

    Ok(stq_matvec(
        x,
        &trellis,
        &suh,
        &svh,
        in_dim,
        out_dim,
        n,
        StqCodebook::Pair1W16,
    ))
}
