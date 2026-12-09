//! Resident Apple Silicon Metal GPU Arena, Pipelined Forward Pass, Sampling & Prefix Cache
//! for Native Pure-Rust Looped `Qwen4-35B-A3B` (`default_t3`) + PHOTON.

use std::collections::HashMap;
use std::path::Path;

use candle_metal_kernels::metal::Buffer;
use half::bf16;
use openphoton_core::Rng;

use crate::metal_gpu::MetalGpuContext;

pub const HIDDEN: usize = 2048;
pub const HC_COUNT: usize = 4;
pub const HC_DIM: usize = HIDDEN * HC_COUNT; // 8192
pub const HC_LOWRANK: usize = 256;
pub const NUM_LAYERS: usize = 40;
pub const VOCAB_SIZE: usize = 248_320;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const EXPERT_INTER: usize = 512;
pub const FULL_ATTN_HEADS: usize = 16;
pub const FULL_KV_HEADS: usize = 2;
pub const FULL_HEAD_DIM: usize = 256;
pub const PARTIAL_ROPE_DIM: usize = 64;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_CONV_DIM: usize = 8192;
pub const RMS_EPS: f32 = 1e-6;

/// OpenAI-compatible sampling configuration.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 42,
            stop_sequences: Vec::new(),
        }
    }
}

/// Samples the next token ID from `logits` with optional repetition penalty, temperature, top-k, and top-p.
pub fn sample_next_token(
    logits: &[f32],
    recent_tokens: &[u32],
    params: &SamplingParams,
    rng: &mut Rng,
) -> u32 {
    let has_rep = (params.repetition_penalty - 1.0).abs() > 1e-5 && !recent_tokens.is_empty();
    // Build a tiny stack-allocated list of penalized tokens (<= 64 entries) — ZERO 1 MB `logits.to_vec()` copy!
    let mut pen_ids = [0u32; 64];
    let mut pen_vals = [0.0f32; 64];
    let mut pen_len = 0usize;
    if has_rep {
        let rep = params.repetition_penalty;
        let inv_rep = 1.0 / rep;
        let window_start = recent_tokens.len().saturating_sub(64);
        for &tok in &recent_tokens[window_start..] {
            let idx = tok as usize;
            if idx < logits.len() {
                if let Some(pos) = pen_ids[..pen_len].iter().position(|&id| id == tok) {
                    let v = pen_vals[pos];
                    pen_vals[pos] = if v > 0.0 { v * inv_rep } else { v * rep };
                } else {
                    let v = logits[idx];
                    pen_ids[pen_len] = tok;
                    pen_vals[pen_len] = if v > 0.0 { v * inv_rep } else { v * rep };
                    pen_len += 1;
                }
            }
        }
    }

    if params.temperature <= 1e-5 {
        let mut best_i = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        // 4-way NEON-vectorizable fast scan: skip all 4 elements at once when max <= best_v!
        let (chunks, rem) = logits.as_chunks::<4>();
        let mut base = 0usize;
        if pen_len == 0 {
            for ch in chunks {
                let m = ch[0].max(ch[1]).max(ch[2].max(ch[3]));
                if m > best_v {
                    for (j, &v) in ch.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_i = (base + j) as u32;
                        }
                    }
                }
                base += 4;
            }
            for (j, &v) in rem.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = (base + j) as u32;
                }
            }
        } else {
            let pen_slice = &pen_ids[..pen_len];
            for ch in chunks {
                let m = ch[0].max(ch[1]).max(ch[2].max(ch[3]));
                if m > best_v {
                    for (j, &v) in ch.iter().enumerate() {
                        let id = (base + j) as u32;
                        if v > best_v && !pen_slice.contains(&id) {
                            best_v = v;
                            best_i = id;
                        }
                    }
                }
                base += 4;
            }
            for (j, &v) in rem.iter().enumerate() {
                let id = (base + j) as u32;
                if v > best_v && !pen_slice.contains(&id) {
                    best_v = v;
                    best_i = id;
                }
            }
            for p in 0..pen_len {
                if pen_vals[p] > best_v || (pen_vals[p] == best_v && pen_ids[p] < best_i) {
                    best_v = pen_vals[p];
                    best_i = pen_ids[p];
                }
            }
        }
        return best_i;
    }

    let inv_t = 1.0 / params.temperature;
    let k = if params.top_k > 0 {
        params.top_k.min(logits.len())
    } else {
        128.min(logits.len())
    };
    // Single-pass zero-copy top-K scan on raw logits (NEON 4-wide skip + penalty check ONLY when raw > min_v!)
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut min_v = f32::NEG_INFINITY;
    let mut min_pos = 0usize;
    #[inline(always)]
    fn push_cand(
        pairs: &mut Vec<(u32, f32)>,
        k: usize,
        min_v: &mut f32,
        min_pos: &mut usize,
        id: u32,
        raw: f32,
    ) {
        if pairs.len() < k {
            pairs.push((id, raw));
            if pairs.len() == k {
                *min_v = pairs[0].1;
                *min_pos = 0;
                for (j, &(_, pv)) in pairs.iter().enumerate().skip(1) {
                    if pv < *min_v {
                        *min_v = pv;
                        *min_pos = j;
                    }
                }
            }
        } else if raw > *min_v {
            pairs[*min_pos] = (id, raw);
            *min_v = pairs[0].1;
            *min_pos = 0;
            for (j, &(_, pv)) in pairs.iter().enumerate().skip(1) {
                if pv < *min_v {
                    *min_v = pv;
                    *min_pos = j;
                }
            }
        }
    }
    let (chunks, rem) = logits.as_chunks::<4>();
    let mut base = 0usize;
    if pen_len == 0 {
        for ch in chunks {
            if pairs.len() < k || ch[0].max(ch[1]).max(ch[2].max(ch[3])) > min_v {
                for (j, &raw) in ch.iter().enumerate() {
                    if pairs.len() < k || raw > min_v {
                        push_cand(
                            &mut pairs,
                            k,
                            &mut min_v,
                            &mut min_pos,
                            (base + j) as u32,
                            raw,
                        );
                    }
                }
            }
            base += 4;
        }
        for (j, &raw) in rem.iter().enumerate() {
            if pairs.len() < k || raw > min_v {
                push_cand(
                    &mut pairs,
                    k,
                    &mut min_v,
                    &mut min_pos,
                    (base + j) as u32,
                    raw,
                );
            }
        }
    } else {
        let pen_slice = &pen_ids[..pen_len];
        for ch in chunks {
            if pairs.len() < k || ch[0].max(ch[1]).max(ch[2].max(ch[3])) > min_v {
                for (j, &raw) in ch.iter().enumerate() {
                    if pairs.len() < k || raw > min_v {
                        let id = (base + j) as u32;
                        if !pen_slice.contains(&id) {
                            push_cand(&mut pairs, k, &mut min_v, &mut min_pos, id, raw);
                        }
                    }
                }
            }
            base += 4;
        }
        for (j, &raw) in rem.iter().enumerate() {
            if pairs.len() < k || raw > min_v {
                let id = (base + j) as u32;
                if !pen_slice.contains(&id) {
                    push_cand(&mut pairs, k, &mut min_v, &mut min_pos, id, raw);
                }
            }
        }
        for p in 0..pen_len {
            push_cand(
                &mut pairs,
                k,
                &mut min_v,
                &mut min_pos,
                pen_ids[p],
                pen_vals[p],
            );
        }
    }
    for (_, v) in &mut pairs {
        *v *= inv_t;
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = pairs[0].1;
    let mut probs: Vec<(u32, f32)> = pairs
        .iter()
        .map(|&(id, v)| (id, (v - max_l).exp()))
        .collect();
    let sum_p: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum_p;
    }

    // Nucleus (top-p) truncation
    if params.top_p < 1.0 && params.top_p > 0.0 {
        let mut cum = 0.0f32;
        let mut cut = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut.max(1));
        let renorm: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }

    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if u <= acc {
            return id;
        }
    }
    probs[0].0
}

/// Safetensors file loaded directly into an Apple Silicon `StorageModeShared` Metal buffer.
/// Zero duplicate host copy — both CPU and Metal GPU read the same unified memory pages.
pub struct GpuShard {
    pub buf: Buffer,
    pub len: usize,
    /// `tensor_name -> (abs_byte_offset_in_buf, shape)`
    pub index: HashMap<String, (usize, Vec<usize>)>,
}

impl GpuShard {
    pub fn load(gpu: &MetalGpuContext, path: &Path) -> Result<Self, String> {
        let (buf, len) = gpu.load_file_shared(path)?;
        let bytes = MetalGpuContext::buffer_bytes(&buf, len);
        if bytes.len() < 8 {
            return Err(format!("truncated safetensors {}", path.display()));
        }
        let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_base = 8 + hlen;
        let hdr: serde_json::Value = serde_json::from_slice(&bytes[8..data_base])
            .map_err(|e| format!("parse header {}: {e}", path.display()))?;
        let obj = hdr.as_object().ok_or("safetensors header is not object")?;
        let mut index = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let off0 = v["data_offsets"][0]
                .as_u64()
                .ok_or_else(|| format!("bad offset for {k}"))? as usize;
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| format!("bad shape for {k}"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            index.insert(k.clone(), (data_base + off0, shape));
        }
        Ok(Self { buf, len, index })
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        MetalGpuContext::buffer_bytes(&self.buf, self.len)
    }

    pub fn offset(&self, name: &str) -> Result<usize, String> {
        self.index
            .get(name)
            .map(|(off, _)| *off)
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn info(&self, name: &str) -> Result<(usize, &[usize]), String> {
        self.index
            .get(name)
            .map(|(off, sh)| (*off, sh.as_slice()))
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn read_bf16_vec(&self, off: usize, count: usize) -> Vec<f32> {
        let b = &self.bytes()[off..off + count * 2];
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
            .collect()
    }

    pub fn read_f32_vec(&self, off: usize, count: usize) -> Vec<f32> {
        let b = &self.bytes()[off..off + count * 4];
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    pub fn read_i64_vec(&self, off: usize, count: usize) -> Vec<i64> {
        let b = &self.bytes()[off..off + count * 8];
        b.as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect()
    }
}

#[derive(Clone, Copy)]
pub struct StqOff {
    pub trellis: usize,
    pub suh: usize,
    pub svh: usize,
    pub n: usize,
}

#[derive(Clone, Copy)]
pub struct Mlx8Off {
    pub weight: usize,
    pub scales: usize,
    pub biases: usize,
}

#[derive(Clone, Copy)]
pub struct HcOff {
    pub norm: usize,
    pub down: Mlx8Off,
    pub up: Mlx8Off,
    pub inject: Option<usize>,
}

#[derive(Clone, Copy)]
pub enum AttnOff {
    Gdn {
        qkv: StqOff,
        z: StqOff,
        a: Mlx8Off,
        b: Mlx8Off,
        conv_w: usize,
        a_log: usize,
        dt_bias: usize,
        norm_w: usize,
        out_proj: StqOff,
    },
    Full {
        q_proj: StqOff,
        k_proj: StqOff,
        v_proj: StqOff,
        q_norm: usize,
        k_norm: usize,
        o_proj: StqOff,
    },
}

#[derive(Clone, Copy)]
pub struct ExpertGroupOff {
    pub count: usize,
    pub gate: StqOff,
    pub up: StqOff,
    pub down: StqOff,
}

pub struct LayerOff {
    pub hc_attn: HcOff,
    pub attn: AttnOff,
    pub hc_mlp: HcOff,
    pub router_w: usize,
    pub sh_gate_w: usize,
    pub sh_gate: StqOff,
    pub sh_up: StqOff,
    pub sh_down: StqOff,
    pub expert_groups: Vec<ExpertGroupOff>,
}

impl LayerOff {
    /// Maps global expert id `0..256` to `(group_ref, local_idx)`.
    #[inline]
    pub fn locate_expert(&self, expert_id: usize) -> (&ExpertGroupOff, usize) {
        let mut off = 0;
        for g in &self.expert_groups {
            if expert_id < off + g.count {
                return (g, expert_id - off);
            }
            off += g.count;
        }
        panic!("expert_id {expert_id} out of range");
    }
}

pub fn resolve_stq(shard: &GpuShard, prefix: &str) -> Result<StqOff, String> {
    let (trellis, sh) = shard.info(&format!("{prefix}.trellis"))?;
    let n = *sh.last().ok_or("bad trellis shape")?;
    let suh = shard.offset(&format!("{prefix}.suh"))?;
    let svh = shard.offset(&format!("{prefix}.svh"))?;
    Ok(StqOff {
        trellis,
        suh,
        svh,
        n,
    })
}

pub fn resolve_mlx8(shard: &GpuShard, prefix: &str) -> Result<Mlx8Off, String> {
    Ok(Mlx8Off {
        weight: shard.offset(&format!("{prefix}.weight"))?,
        scales: shard.offset(&format!("{prefix}.scales"))?,
        biases: shard.offset(&format!("{prefix}.biases"))?,
    })
}

pub fn resolve_hc(shard: &GpuShard, prefix: &str, with_inject: bool) -> Result<HcOff, String> {
    let inject = if with_inject {
        Some(shard.offset(&format!("{prefix}.block_inject_weight.weight"))?)
    } else {
        None
    };
    Ok(HcOff {
        norm: shard.offset(&format!("{prefix}.hc_norm.weight"))?,
        down: resolve_mlx8(shard, &format!("{prefix}.input_mix_weight_down"))?,
        up: resolve_mlx8(shard, &format!("{prefix}.input_mix_weight_up"))?,
        inject,
    })
}

/// Persistent Metal GPU recurrent state for one `(pass, layer)` Gated-DeltaNet block.
pub struct GpuGdnState {
    pub conv_buf: Buffer, // [4, 8192] f32
    pub state_s: Buffer,  // [32, 128, 128] f32 (kept FP32 to prevent long-context >65504 overflow!)
}

impl GpuGdnState {
    pub fn new(gpu: &MetalGpuContext) -> Result<Self, String> {
        let conv_buf = gpu.alloc_shared(4 * GDN_CONV_DIM * 4)?;
        let state_s = gpu.alloc_shared(GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4)?;
        MetalGpuContext::zero_bytes(&conv_buf, 4 * GDN_CONV_DIM * 4);
        MetalGpuContext::zero_bytes(&state_s, GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4);
        Ok(Self { conv_buf, state_s })
    }

    pub fn snapshot(&self) -> (Vec<f32>, Vec<f32>) {
        (
            MetalGpuContext::read_f32(&self.conv_buf, 4 * GDN_CONV_DIM),
            MetalGpuContext::read_f32(&self.state_s, GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM),
        )
    }

    pub fn restore(&self, conv: &[f32], s: &[f32]) {
        MetalGpuContext::write_f32(&self.conv_buf, conv);
        MetalGpuContext::write_f32(&self.state_s, s);
    }
}

/// Persistent growable Metal GPU TileKV Engine-Native INT8 KV cache buffers for one `(pass, layer)`
/// Full-Attention block (`arXiv:2612.12029` §3.3 + 32-dim simdgroup scaling for Qwen4 outliers).
/// Stores symmetric INT8 values (`[cap, 512]` `i8`) + 1 `f16` scale per 32-dim group (`[cap, 16]` `f16`,
/// `8.50 bits/val`), cutting GPU KV cache memory & DRAM bandwidth by 1.88x vs FP16 (3.76x vs FP32)!
pub struct GpuKvState {
    pub k_buf: Buffer,   // [cap, 512] i8 (TileKV INT8 K)
    pub v_buf: Buffer,   // [cap, 512] i8 (TileKV INT8 V)
    pub k_scale: Buffer, // [cap, 16] f16 (8 groups of 32 dims per KV head)
    pub v_scale: Buffer, // [cap, 16] f16 (8 groups of 32 dims per KV head)
    pub cap: usize,
}

impl GpuKvState {
    pub const INITIAL_CAP: usize = 1024;
    pub const KV_STRIDE: usize = FULL_KV_HEADS * FULL_HEAD_DIM; // 512
    pub const SCALE_STRIDE: usize = FULL_KV_HEADS * (FULL_HEAD_DIM / 32); // 16 f16 scales = 32 bytes/tok

    pub fn new(gpu: &MetalGpuContext) -> Result<Self, String> {
        let cap = Self::INITIAL_CAP;
        let kv_bytes = cap * Self::KV_STRIDE; // 1 byte per i8 element!
        let sc_bytes = cap * Self::SCALE_STRIDE * 2; // 2 bytes per f16 scale
        let k_buf = gpu.alloc_shared(kv_bytes)?;
        let v_buf = gpu.alloc_shared(kv_bytes)?;
        let k_scale = gpu.alloc_shared(sc_bytes)?;
        let v_scale = gpu.alloc_shared(sc_bytes)?;
        Ok(Self {
            k_buf,
            v_buf,
            k_scale,
            v_scale,
            cap,
        })
    }

    /// Ensures `k_buf`/`v_buf` and scale buffers hold at least `needed` KV entries, preserving
    /// `[0..preserve_len]` if a resize is needed.
    pub fn ensure_capacity(
        &mut self,
        gpu: &MetalGpuContext,
        needed: usize,
        preserve_len: usize,
    ) -> Result<(), String> {
        if needed <= self.cap {
            return Ok(());
        }
        let mut new_cap = self.cap.max(1024);
        while new_cap < needed {
            new_cap *= 2;
        }
        let kv_bytes = new_cap * Self::KV_STRIDE;
        let sc_bytes = new_cap * Self::SCALE_STRIDE * 2;
        let new_k = gpu.alloc_shared(kv_bytes)?;
        let new_v = gpu.alloc_shared(kv_bytes)?;
        let new_ks = gpu.alloc_shared(sc_bytes)?;
        let new_vs = gpu.alloc_shared(sc_bytes)?;
        if preserve_len > 0 {
            let keep = preserve_len.min(self.cap);
            MetalGpuContext::copy_bytes(&new_k, &self.k_buf, keep * Self::KV_STRIDE);
            MetalGpuContext::copy_bytes(&new_v, &self.v_buf, keep * Self::KV_STRIDE);
            MetalGpuContext::copy_bytes(&new_ks, &self.k_scale, keep * Self::SCALE_STRIDE * 2);
            MetalGpuContext::copy_bytes(&new_vs, &self.v_scale, keep * Self::SCALE_STRIDE * 2);
        }
        self.k_buf = new_k;
        self.v_buf = new_v;
        self.k_scale = new_ks;
        self.v_scale = new_vs;
        self.cap = new_cap;
        Ok(())
    }
}

/// Reusable pre-allocated GPU scratch buffers for single-token decode (and small batched ops).
pub struct GpuScratch {
    pub stream4: Buffer,   // [4 * 2048] GPU-resident 4-stream hyper-connection state!
    pub hc_normed: Buffer, // [8192]
    pub hc_down: Buffer,   // [256]
    pub hc_up: Buffer,     // [8192]
    pub hc_inj_raw: Buffer, // [4]
    pub hc_inj: Buffer,    // [4]
    pub x_in: Buffer,      // [4096] (holds 2048 or 4096)
    pub sc: Buffer,        // [4096]
    pub sc2: Buffer,       // [4096] (concurrent wave scratch!)
    pub sc3: Buffer,       // [4096] (concurrent wave scratch!)
    pub qkv: Buffer,       // [8192]
    pub z: Buffer,         // [4096]
    pub a: Buffer,         // [32]
    pub b: Buffer,         // [32]
    pub gdn_y: Buffer,     // [4096]
    pub out_2048: Buffer,  // [2048]
    pub k_512: Buffer,     // [512]
    pub v_512: Buffer,     // [512]
    pub router_256: Buffer, // [256]
    pub top_ids: Buffer,   // [8] u32
    pub top_weights: Buffer, // [8] f32
    pub sh_gate_1: Buffer, // [1]
    pub sh_gate: Buffer,   // [512]
    pub sh_up: Buffer,     // [512]
    pub sh_mid: Buffer,    // [512]
    pub sh_out: Buffer,    // [2048]
    pub exp_sc: Buffer,    // [8 * 2048]
    pub exp_gate: Buffer,  // [8 * 512]
    pub exp_up: Buffer,    // [8 * 512]
    pub exp_mid: Buffer,   // [8 * 512]
    pub exp_out: Buffer,   // [8 * 2048]
    pub partials: Buffer,  // [16 * 8192]
    pub partials2: Buffer, // [16 * 4096] (concurrent wave partials!)
    pub partials3: Buffer, // [16 * 512]  (concurrent wave partials!)
    pub exp_partials: Buffer, // [8 * 16 * 2048]
    pub logits: Buffer,    // [248320]
    pub loop_anchor: Buffer, // [8192]
    pub loop_prev_exit: Buffer, // [8192]
}

impl GpuScratch {
    pub fn new(gpu: &MetalGpuContext) -> Result<Self, String> {
        Ok(Self {
            stream4: gpu.alloc_shared(HC_DIM * 4)?,
            hc_normed: gpu.alloc_shared(HC_DIM * 4)?,
            hc_down: gpu.alloc_shared(HC_LOWRANK * 4)?,
            hc_up: gpu.alloc_shared(HC_DIM * 4)?,
            hc_inj_raw: gpu.alloc_shared(HC_COUNT * 4)?,
            hc_inj: gpu.alloc_shared(HC_COUNT * 4)?,
            x_in: gpu.alloc_shared(4096 * 4)?,
            sc: gpu.alloc_shared(4096 * 4)?,
            sc2: gpu.alloc_shared(4096 * 4)?,
            sc3: gpu.alloc_shared(4096 * 4)?,
            qkv: gpu.alloc_shared(GDN_CONV_DIM * 4)?,
            z: gpu.alloc_shared(4096 * 4)?,
            a: gpu.alloc_shared(GDN_V_HEADS * 4)?,
            b: gpu.alloc_shared(GDN_V_HEADS * 4)?,
            gdn_y: gpu.alloc_shared(4096 * 4)?,
            out_2048: gpu.alloc_shared(HIDDEN * 4)?,
            k_512: gpu.alloc_shared(512 * 4)?,
            v_512: gpu.alloc_shared(512 * 4)?,
            router_256: gpu.alloc_shared(NUM_EXPERTS * 4)?,
            top_ids: gpu.alloc_shared(TOP_K * 4)?,
            top_weights: gpu.alloc_shared(TOP_K * 4)?,
            sh_gate_1: gpu.alloc_shared(16)?,
            sh_gate: gpu.alloc_shared(EXPERT_INTER * 4)?,
            sh_up: gpu.alloc_shared(EXPERT_INTER * 4)?,
            sh_mid: gpu.alloc_shared(EXPERT_INTER * 4)?,
            sh_out: gpu.alloc_shared(HIDDEN * 4)?,
            exp_sc: gpu.alloc_shared(2 * TOP_K * HIDDEN * 4)?,
            exp_gate: gpu.alloc_shared(TOP_K * EXPERT_INTER * 4)?,
            exp_up: gpu.alloc_shared(TOP_K * EXPERT_INTER * 4)?,
            exp_mid: gpu.alloc_shared(TOP_K * EXPERT_INTER * 4)?,
            exp_out: gpu.alloc_shared(TOP_K * HIDDEN * 4)?,
            partials: gpu.alloc_shared(16 * GDN_CONV_DIM * 4)?,
            partials2: gpu.alloc_shared(16 * 4096 * 4)?,
            partials3: gpu.alloc_shared(16 * 512 * 4)?,
            exp_partials: gpu.alloc_shared(TOP_K * 16 * HIDDEN * 4)?,
            logits: gpu.alloc_shared(VOCAB_SIZE * 4)?,
            loop_anchor: gpu.alloc_shared(HC_DIM * 4)?,
            loop_prev_exit: gpu.alloc_shared(HC_DIM * 4)?,
        })
    }
}

/// Maximum number of prompt tokens processed in a single batched GPU prefill chunk.
/// 512 tokens amortizes 40-layer Switch-MoE 3-bit STQ expert weight reads (~12 GB) over 2x more tokens (~12 slots/expert).
pub const MAX_PREFILL_CHUNK: usize = 512;

/// Pre-allocated Metal shared scratch buffers for batched GPU prompt prefill (`M <= MAX_PREFILL_CHUNK`).
pub struct PrefillScratch {
    pub stream4: Buffer,    // [M, 8192]
    pub hc_normed: Buffer,  // [M, 8192]
    pub hc_down: Buffer,    // [M, 256]
    pub hc_up: Buffer,      // [M, 8192]
    pub hc_inj_raw: Buffer, // [M, 4]
    pub hc_inj: Buffer,     // [M, 4]
    pub x_in: Buffer,       // [M, 4096]
    pub sc: Buffer,         // [M, 4096]
    pub y_raw: Buffer,      // [M, 8192]
    pub qkv: Buffer,        // [M, 8192]
    pub z: Buffer,          // [M, 4096]
    pub a: Buffer,          // [M, 32]
    pub b: Buffer,          // [M, 32]
    pub gdn_y: Buffer,      // [M, 4096]
    pub out_2048: Buffer,   // [M, 2048]
    pub k_512: Buffer,      // [M, 512]
    pub v_512: Buffer,      // [M, 512]
    pub router_256: Buffer, // [M, 256]
    pub sh_gate_1: Buffer,  // [M]
    pub sh_gate: Buffer,    // [M, 512]
    pub sh_up: Buffer,      // [M, 512]
    pub sh_mid: Buffer,     // [M, 512]
    pub sh_out: Buffer,     // [M, 2048]
    /// Packed expert inputs sorted by expert_id (`[M * 8, 2048]`).
    pub exp_x: Buffer,
    /// Packed expert outputs sorted by expert_id (`[M * 8, 2048]`).
    pub exp_out: Buffer,
    /// Parallel all-expert scratch buffers (`[M * 8, 2048]` / `[M * 8, 512]`).
    pub exp_sc: Buffer,
    pub exp_y_raw: Buffer,
    pub exp_gate: Buffer,
    pub exp_up: Buffer,
    pub exp_mid: Buffer,
    /// Active expert descriptors (`[256]` of `ActiveExpert`), slot-to-expert map (`[M * 8]` u32),
    /// and GPU scatter-add tables (`tok_slots [M * 8]` u32, `tok_weights [M * 8]` f32).
    pub active_experts: Buffer,
    pub slot_expert: Buffer,
    pub slot_tok: Buffer,
    pub tok_slots: Buffer,
    pub tok_weights: Buffer,
    /// Batched `lm_head` (`[MAX_LM_BATCH, VOCAB_SIZE]` in-place) + 2-stage GPU argmax scratch!
    pub lm_logits: Buffer,
    pub lm_part_vals: Buffer,
    pub lm_part_idxs: Buffer,
    pub lm_out_idxs: Buffer,
    pub loop_anchor: Buffer,    // [M, 8192]
    pub loop_prev_exit: Buffer, // [M, 8192]
    /// TileKV §3.2 Split-K Hit Attention scratch (`<= 2 MB` total: `num_splits * M <= 128`).
    pub attn_part_out: Buffer, // [128, 4096] f32 = 2 MB
    pub attn_part_m: Buffer,    // [128, 16] f32 = 8 KB
    pub attn_part_l: Buffer,    // [128, 16] f32 = 8 KB
}

pub const MAX_LM_BATCH: usize = 64;

impl PrefillScratch {
    pub fn new(gpu: &MetalGpuContext, has_loop: bool) -> Result<Self, String> {
        let m = MAX_PREFILL_CHUNK;
        let slots = m * TOP_K;
        let loop_bytes = if has_loop { m * HC_DIM * 4 } else { 64 };
        Ok(Self {
            stream4: gpu.alloc_shared(m * HC_DIM * 4)?,
            hc_normed: gpu.alloc_shared(m * HC_DIM * 4)?,
            hc_down: gpu.alloc_shared(m * HC_LOWRANK * 4)?,
            hc_up: gpu.alloc_shared(m * HC_DIM * 4)?,
            hc_inj_raw: gpu.alloc_shared(m * HC_COUNT * 4)?,
            hc_inj: gpu.alloc_shared(m * HC_COUNT * 4)?,
            x_in: gpu.alloc_shared(m * 4096 * 4)?,
            sc: gpu.alloc_shared(m * 4096 * 4)?,
            y_raw: gpu.alloc_shared(m * GDN_CONV_DIM * 4)?,
            qkv: gpu.alloc_shared(m * GDN_CONV_DIM * 4)?,
            z: gpu.alloc_shared(m * 4096 * 4)?,
            a: gpu.alloc_shared(m * GDN_V_HEADS * 4)?,
            b: gpu.alloc_shared(m * GDN_V_HEADS * 4)?,
            gdn_y: gpu.alloc_shared(m * 4096 * 4)?,
            out_2048: gpu.alloc_shared(m * HIDDEN * 4)?,
            k_512: gpu.alloc_shared(m * 512 * 4)?,
            v_512: gpu.alloc_shared(m * 512 * 4)?,
            router_256: gpu.alloc_shared(m * NUM_EXPERTS * 4)?,
            sh_gate_1: gpu.alloc_shared(m * 4)?,
            sh_gate: gpu.alloc_shared(m * EXPERT_INTER * 4)?,
            sh_up: gpu.alloc_shared(m * EXPERT_INTER * 4)?,
            sh_mid: gpu.alloc_shared(m * EXPERT_INTER * 4)?,
            sh_out: gpu.alloc_shared(m * HIDDEN * 4)?,
            // Only needed by loop_entry when `has_loop`; MoE gathers directly from `x_in` via `slot_tok`.
            exp_x: gpu.alloc_shared(loop_bytes)?,
            // Unused placeholder (MoE down-proj writes directly into `exp_sc` after `p16` finishes reading it!).
            exp_out: gpu.alloc_shared(64)?,
            exp_sc: gpu.alloc_shared(slots * HIDDEN * 4)?,
            exp_y_raw: gpu.alloc_shared(slots * HIDDEN * 4)?,
            exp_gate: gpu.alloc_shared(slots * EXPERT_INTER * 4)?,
            exp_up: gpu.alloc_shared(slots * EXPERT_INTER * 4)?,
            exp_mid: gpu.alloc_shared(slots * EXPERT_INTER * 4)?,
            active_experts: gpu.alloc_shared(NUM_EXPERTS * 16)?,
            slot_expert: gpu.alloc_shared(slots * 4)?,
            slot_tok: gpu.alloc_shared(slots * 4)?,
            tok_slots: gpu.alloc_shared(slots * 4)?,
            tok_weights: gpu.alloc_shared(slots * 4)?,
            lm_logits: gpu.alloc_shared(MAX_LM_BATCH * VOCAB_SIZE * 4)?,
            lm_part_vals: gpu.alloc_shared(MAX_LM_BATCH * 256 * 4)?,
            lm_part_idxs: gpu.alloc_shared(MAX_LM_BATCH * 256 * 4)?,
            lm_out_idxs: gpu.alloc_shared(MAX_LM_BATCH * 4)?,
            loop_anchor: gpu.alloc_shared(loop_bytes)?,
            loop_prev_exit: gpu.alloc_shared(loop_bytes)?,
            attn_part_out: gpu.alloc_shared(128 * 4096 * 4)?,
            attn_part_m: gpu.alloc_shared(128 * 16 * 4)?,
            attn_part_l: gpu.alloc_shared(128 * 16 * 4)?,
        })
    }
}
