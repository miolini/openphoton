//! Native Pure-Rust Apple Silicon Metal GPU-Offloaded `Qwen4-35B-A3B` + Looped Reasoning
//! (`default_t3`) + PHOTON Engine.
//!
//! Directly loads `~/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw` and
//! `~/work/salami/qwen4-35b-loop/sushi/default_t3/loop_adapter_mlx.safetensors` into
//! Apple Silicon Unified Memory (`MTLResourceStorageModeShared`) with **zero** external
//! `sushi` server process, applying PHOTON hierarchical KV compression (`RecGen` / `HierGen`)
//! directly to Qwen4's 10 `full_attention` layers.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder};
use half::bf16;
use memmap2::Mmap;
use openphoton_core::{KvStats, Rng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::engine::{ExecutionMode, GenerationResult};
use crate::metal_gpu::{ActiveExpert, ExpertMeta, MetalGpuContext};
use crate::qwen4_gpu::{
    resolve_hc, resolve_mlx8, resolve_stq, sample_next_token, AttnOff, ExpertGroupOff, GpuGdnState,
    GpuKvState, GpuScratch, GpuShard, HcOff, LayerOff, Mlx8Off, PrefillScratch, SamplingParams,
    StqOff, EXPERT_INTER, FULL_ATTN_HEADS, FULL_HEAD_DIM, FULL_KV_HEADS, GDN_CONV_DIM, HC_COUNT,
    HC_DIM, HIDDEN, MAX_PREFILL_CHUNK, NUM_EXPERTS, NUM_LAYERS, PARTIAL_ROPE_DIM, RMS_EPS,
    ROPE_THETA, TOP_K, VOCAB_SIZE,
};
use crate::stq::{mlx_affine_8bit_row, pair1_w16_params};

const SINK_TOKENS: usize = 64;

#[derive(Debug, Clone, Deserialize)]
pub struct LoopManifest {
    pub num_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub mixer_layers: Vec<usize>,
}

/// On-disk BF16 n-gram embedding table for Layer 1 PLE (`ngram-00000..00010.safetensors`).
/// Keeps shard file descriptors open and reads 16 × 128 BF16 = 4 KB per token via lock-free `pread`
/// (`FileExt::read_exact_at`) with zero RAM overhead and zero per-token `open()`/`close()` syscalls.
struct PleNgramStore {
    open_files: Vec<File>,
    shards: Vec<(usize, u64)>,
    rows_per_shard: u64,
    dim: usize,
    multipliers: [i64; 3],
    vocab_sizes: [i64; 16],
    offsets: [i64; 16],
    key_proj: Mlx8Off,
    value_proj: Mlx8Off,
    norm_key_w: Vec<f32>,
    norm_query_w: Vec<f32>,
    norm_conv_w: Vec<f32>,
    conv_w: Vec<f32>,
}

impl PleNgramStore {
    fn open(dir: &Path, trunk: &GpuShard) -> Result<Option<Self>, String> {
        let idx_path = dir.join("model.safetensors.index.json");
        if !idx_path.exists() {
            return Ok(None);
        }
        let idx_str = std::fs::read_to_string(&idx_path).map_err(|e| e.to_string())?;
        let idx_json: serde_json::Value =
            serde_json::from_str(&idx_str).map_err(|e| e.to_string())?;
        let Some(wm) = idx_json.get("weight_map").and_then(|v| v.as_object()) else {
            return Ok(None);
        };

        let mut shard_files: HashMap<usize, String> = HashMap::new();
        for (k, v) in wm {
            if let Some(rest) = k.strip_prefix(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_",
            ) {
                if let Some(num_s) = rest.strip_suffix(".weight") {
                    if let (Ok(sid), Some(fname)) = (num_s.parse::<usize>(), v.as_str()) {
                        shard_files.insert(sid, fname.to_string());
                    }
                }
            }
        }
        if shard_files.is_empty() {
            return Ok(None);
        }
        let num_shards = shard_files.len();
        let mut open_files: Vec<File> = Vec::new();
        let mut file_map: HashMap<String, usize> = HashMap::new();
        let mut headers: Vec<(u64, serde_json::Value)> = Vec::new();
        let mut shards = vec![(0usize, 0u64); num_shards];
        let mut rows_per_shard = 0u64;
        let mut dim = 0usize;

        for (sid, shard_slot) in shards.iter_mut().enumerate().take(num_shards) {
            let fname = shard_files
                .get(&sid)
                .ok_or_else(|| format!("missing ngram shard {sid}"))?;
            let fidx = if let Some(&i) = file_map.get(fname) {
                i
            } else {
                let p = dir.join(fname);
                let mut f = File::open(&p).map_err(|e| format!("open {}: {e}", p.display()))?;
                let mut len_b = [0u8; 8];
                f.read_exact(&mut len_b).map_err(|e| e.to_string())?;
                let hlen = u64::from_le_bytes(len_b);
                let mut hbuf = vec![0u8; hlen as usize];
                f.read_exact(&mut hbuf).map_err(|e| e.to_string())?;
                let hdr: serde_json::Value =
                    serde_json::from_slice(&hbuf).map_err(|e| e.to_string())?;
                let i = open_files.len();
                open_files.push(f);
                file_map.insert(fname.clone(), i);
                headers.push((8 + hlen, hdr));
                i
            };
            let (base_off, ref hdr) = headers[fidx];
            let key = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sid}.weight"
            );
            let info = hdr.get(&key).ok_or_else(|| format!("missing {key}"))?;
            let start = info["data_offsets"][0].as_u64().ok_or("bad offset")?;
            if sid == 0 {
                rows_per_shard = info["shape"][0].as_u64().ok_or("bad shape")?;
                dim = info["shape"][1].as_u64().ok_or("bad shape")? as usize;
            }
            *shard_slot = (fidx, base_off + start);
        }

        let p = "language_model.model.layers.1.ple";
        let mult_off = trunk.offset(&format!("{p}.ple_embedding.layer_multipliers"))?;
        let vocab_off = trunk.offset(&format!("{p}.ple_embedding.ngram_heads_vocab_sizes"))?;
        let off_off = trunk.offset(&format!("{p}.ple_embedding.ngram_heads_offsets"))?;
        let mult_v = trunk.read_i64_vec(mult_off, 3);
        let vocab_v = trunk.read_i64_vec(vocab_off, 16);
        let off_v = trunk.read_i64_vec(off_off, 16);
        let mut multipliers = [0i64; 3];
        multipliers.copy_from_slice(&mult_v);
        let mut vocab_sizes = [0i64; 16];
        vocab_sizes.copy_from_slice(&vocab_v);
        let mut offsets = [0i64; 16];
        offsets.copy_from_slice(&off_v);

        let norm_key_off = trunk.offset(&format!("{p}.norm_key.weight"))?;
        let norm_query_off = trunk.offset(&format!("{p}.norm_query.weight"))?;
        let norm_conv_off = trunk.offset(&format!("{p}.norm_conv.weight"))?;
        let conv_w_off = trunk.offset(&format!("{p}.conv1d.weight"))?;

        Ok(Some(Self {
            open_files,
            shards,
            rows_per_shard,
            dim,
            multipliers,
            vocab_sizes,
            offsets,
            key_proj: resolve_mlx8(trunk, &format!("{p}.key_proj"))?,
            value_proj: resolve_mlx8(trunk, &format!("{p}.value_proj"))?,
            norm_key_w: trunk.read_bf16_vec(norm_key_off, HC_DIM),
            norm_query_w: trunk.read_bf16_vec(norm_query_off, HC_DIM),
            norm_conv_w: trunk.read_bf16_vec(norm_conv_off, HC_DIM),
            conv_w: trunk.read_bf16_vec(conv_w_off, HC_DIM * 4),
        }))
    }

    #[inline]
    fn next_row_ids(&self, tok: u32, eos: u32, state: &mut PleState) -> [i64; 16] {
        let mut mixed = (tok as i64).wrapping_mul(self.multipliers[0]);
        let t1 = if state.seg_pos >= 1 {
            state.prev[1]
        } else {
            eos
        };
        mixed ^= (t1 as i64).wrapping_mul(self.multipliers[1]);
        let mut row_ids = [0i64; 16];
        for h in 0..8 {
            row_ids[h] = mixed.rem_euclid(self.vocab_sizes[h]) + self.offsets[h];
        }
        let t2 = if state.seg_pos >= 2 {
            state.prev[0]
        } else {
            eos
        };
        mixed ^= (t2 as i64).wrapping_mul(self.multipliers[2]);
        for h in 8..16 {
            row_ids[h] = mixed.rem_euclid(self.vocab_sizes[h]) + self.offsets[h];
        }
        state.prev = [state.prev[1], tok];
        if tok == eos {
            state.seg_pos = 0;
        } else {
            state.seg_pos += 1;
        }
        row_ids
    }

    fn read_rows_into(&self, row_ids: &[i64; 16], dst_all: &mut [f32]) -> Result<(), String> {
        let row_bytes = self.dim * 2;
        let mut raw = vec![0u8; row_bytes];
        for (h, &rid) in row_ids.iter().enumerate() {
            let row = rid as u64;
            let sid = (row / self.rows_per_shard) as usize;
            let local = row % self.rows_per_shard;
            let (fidx, base) = self.shards[sid];
            self.open_files[fidx]
                .read_exact_at(&mut raw, base + local * row_bytes as u64)
                .map_err(|e| e.to_string())?;
            let dst = &mut dst_all[h * self.dim..(h + 1) * self.dim];
            for (d, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                dst[d] = bf16::from_bits(u16::from_le_bytes(*chunk)).to_f32();
            }
        }
        Ok(())
    }

    fn gather_token(&self, tok: u32, eos: u32, state: &mut PleState) -> Result<Vec<f32>, String> {
        let row_ids = self.next_row_ids(tok, eos, state);
        let mut out = vec![0.0f32; 16 * self.dim];
        self.read_rows_into(&row_ids, &mut out)?;
        Ok(out)
    }

    fn gather_batch(
        &self,
        token_ids: &[u32],
        eos: u32,
        state: &mut PleState,
    ) -> Result<Vec<f32>, String> {
        let m = token_ids.len();
        let mut all_row_ids = Vec::with_capacity(m);
        for &tok in token_ids {
            all_row_ids.push(self.next_row_ids(tok, eos, state));
        }
        let stride = 16 * self.dim;
        let mut out = vec![0.0f32; m * stride];
        out.par_chunks_mut(stride)
            .zip(all_row_ids.par_iter())
            .try_for_each(|(dst, rids)| self.read_rows_into(rids, dst))?;
        Ok(out)
    }
}

#[derive(Clone)]
struct PleState {
    prev: [u32; 2],
    seg_pos: usize,
    conv_buf: Vec<Vec<f32>>,
}

impl PleState {
    fn new(eos: u32) -> Self {
        Self {
            prev: [eos, eos],
            seg_pos: 0,
            conv_buf: vec![vec![0.0f32; HC_DIM]; 9],
        }
    }
}

/// Flat contiguous PHOTON hierarchical KV cache (zero `Vec<Vec<f32>>` pointer chasing!).
/// Tracks `gpu_dirty_from` so `sync_to_gpu` uploads ONLY the newly appended/compressed tail
/// (2 KB per normal decode step!) into the persistent Metal GPU `GpuKvState`.
struct FullAttnCache {
    sink_k: Vec<f32>,
    sink_v: Vec<f32>,
    coarse_k: Vec<f32>,
    coarse_v: Vec<f32>,
    local_k: Vec<f32>,
    local_v: Vec<f32>,
    gpu_dirty_from: usize,
    peak_elements: usize,
    cumulative_reads: usize,
    steps: usize,
}

impl Clone for FullAttnCache {
    fn clone(&self) -> Self {
        Self {
            sink_k: self.sink_k.clone(),
            sink_v: self.sink_v.clone(),
            coarse_k: self.coarse_k.clone(),
            coarse_v: self.coarse_v.clone(),
            local_k: self.local_k.clone(),
            local_v: self.local_v.clone(),
            // Force one-time GPU re-sync whenever restored from a prefix cache snapshot!
            gpu_dirty_from: 0,
            peak_elements: self.peak_elements,
            cumulative_reads: self.cumulative_reads,
            steps: self.steps,
        }
    }
}

impl FullAttnCache {
    const STRIDE: usize = FULL_KV_HEADS * FULL_HEAD_DIM; // 512

    fn new() -> Self {
        Self {
            sink_k: Vec::new(),
            sink_v: Vec::new(),
            coarse_k: Vec::new(),
            coarse_v: Vec::new(),
            local_k: Vec::new(),
            local_v: Vec::new(),
            gpu_dirty_from: 0,
            peak_elements: 0,
            cumulative_reads: 0,
            steps: 0,
        }
    }

    #[inline]
    fn n_sink(&self) -> usize {
        self.sink_k.len() / Self::STRIDE
    }

    #[inline]
    fn n_coarse(&self) -> usize {
        self.coarse_k.len() / Self::STRIDE
    }

    #[inline]
    fn n_local(&self) -> usize {
        self.local_k.len() / Self::STRIDE
    }

    #[inline]
    fn len(&self) -> usize {
        self.n_sink() + self.n_coarse() + self.n_local()
    }

    fn current_elements(&self) -> usize {
        self.len() * (2 * Self::STRIDE)
    }

    /// Appends one `[512]` `(k, v)` vector. Returns `true` if `local` compressed into `coarse`.
    fn append(&mut self, k: &[f32], v: &[f32], mode: ExecutionMode) -> bool {
        debug_assert_eq!(k.len(), Self::STRIDE);
        debug_assert_eq!(v.len(), Self::STRIDE);
        let prev_len = self.len();
        let mut compressed = false;
        match mode {
            ExecutionMode::Baseline => {
                self.local_k.extend_from_slice(k);
                self.local_v.extend_from_slice(v);
                self.gpu_dirty_from = self.gpu_dirty_from.min(prev_len);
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
                if self.n_sink() < SINK_TOKENS {
                    self.sink_k.extend_from_slice(k);
                    self.sink_v.extend_from_slice(v);
                    self.gpu_dirty_from = self.gpu_dirty_from.min(prev_len);
                } else {
                    self.local_k.extend_from_slice(k);
                    self.local_v.extend_from_slice(v);
                    // Batch compression hysteresis (64 tokens = 16 chunks of C_1=4): keeps n_local
                    // strictly bounded in [local_window, local_window + 64] while cutting GPU KV
                    // re-sync frequency by 16x (once every 64 tokens instead of every 4 tokens!).
                    let trigger = local_window + chunk_size.max(64);
                    if self.n_local() >= trigger {
                        let dirty_idx = self.n_sink() + self.n_coarse();
                        let inv = 1.0 / chunk_size as f32;
                        while self.n_local() >= local_window + chunk_size {
                            let mut avg_k = [0.0f32; Self::STRIDE];
                            let mut avg_v = [0.0f32; Self::STRIDE];
                            for c in 0..chunk_size {
                                let off = c * Self::STRIDE;
                                let lk = &self.local_k[off..off + Self::STRIDE];
                                let lv = &self.local_v[off..off + Self::STRIDE];
                                for j in 0..Self::STRIDE {
                                    avg_k[j] += lk[j];
                                    avg_v[j] += lv[j];
                                }
                            }
                            for j in 0..Self::STRIDE {
                                avg_k[j] *= inv;
                                avg_v[j] *= inv;
                            }
                            self.local_k.drain(..chunk_size * Self::STRIDE);
                            self.local_v.drain(..chunk_size * Self::STRIDE);
                            self.coarse_k.extend_from_slice(&avg_k);
                            self.coarse_v.extend_from_slice(&avg_v);
                        }
                        self.gpu_dirty_from = self.gpu_dirty_from.min(dirty_idx);
                        compressed = true;
                    } else {
                        self.gpu_dirty_from = self.gpu_dirty_from.min(prev_len);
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
        compressed
    }

    /// Incrementally syncs ONLY dirty slots `[gpu_dirty_from..len]` to persistent Metal GPU `gkv`!
    fn sync_to_gpu(
        &mut self,
        gpu: &MetalGpuContext,
        gkv: &mut GpuKvState,
    ) -> Result<usize, String> {
        let total = self.len();
        if total == 0 {
            self.gpu_dirty_from = 0;
            return Ok(0);
        }
        gkv.ensure_capacity(gpu, total, self.gpu_dirty_from)?;
        let from = self.gpu_dirty_from;
        if from < total {
            let ns = self.n_sink();
            let nc = self.n_coarse();
            let s_end = ns;
            let c_end = ns + nc;
            // Region 1: sink [0..s_end)
            if from < s_end {
                let start_in = from;
                MetalGpuContext::write_kv_i8_from_f32_at(
                    &gkv.k_buf,
                    &gkv.k_scale,
                    start_in,
                    &self.sink_k[start_in * Self::STRIDE..],
                );
                MetalGpuContext::write_kv_i8_from_f32_at(
                    &gkv.v_buf,
                    &gkv.v_scale,
                    start_in,
                    &self.sink_v[start_in * Self::STRIDE..],
                );
            }
            // Region 2: coarse [s_end..c_end)
            if from < c_end && nc > 0 {
                let start_global = from.max(s_end);
                let start_in = start_global - s_end;
                MetalGpuContext::write_kv_i8_from_f32_at(
                    &gkv.k_buf,
                    &gkv.k_scale,
                    start_global,
                    &self.coarse_k[start_in * Self::STRIDE..],
                );
                MetalGpuContext::write_kv_i8_from_f32_at(
                    &gkv.v_buf,
                    &gkv.v_scale,
                    start_global,
                    &self.coarse_v[start_in * Self::STRIDE..],
                );
            }
            // Region 3: local [c_end..total)
            if self.n_local() > 0 {
                let start_global = from.max(c_end);
                let start_in = start_global - c_end;
                MetalGpuContext::write_kv_i8_from_f32_at(
                    &gkv.k_buf,
                    &gkv.k_scale,
                    start_global,
                    &self.local_k[start_in * Self::STRIDE..],
                );
                MetalGpuContext::write_kv_i8_from_f32_at(
                    &gkv.v_buf,
                    &gkv.v_scale,
                    start_global,
                    &self.local_v[start_in * Self::STRIDE..],
                );
            }
            self.gpu_dirty_from = total;
        }
        Ok(total)
    }
}

/// Reusable coarse-resolution recurrent & attention state for the frozen Looped Qwen4-35B trunk.
/// Used by `Qwen4PhotonDerivedEngine` so the 35B trunk operates strictly at coarse chunk rate (`T / C`).
#[derive(Clone)]
pub struct CoarseTrunkState {
    ple_state: PleState,
    attn_caches: HashMap<(usize, usize), FullAttnCache>,
    gdn_snapshots: HashMap<(usize, usize), (Vec<f32>, Vec<f32>)>,
    gdn_initialized: bool,
    /// When `true`, the live GDN states are already resident on the Metal GPU (zero-copy!).
    gdn_live_on_gpu: bool,
    pub steps: usize,
}

impl CoarseTrunkState {
    /// Marks this cloned state as needing a GPU restore on next forward (used when restoring from prefix cache).
    pub fn mark_needs_gpu_restore(&mut self) {
        self.gdn_live_on_gpu = false;
    }

    /// Returns aggregated KV-cache telemetry across all Full-Attention layers at coarse resolution.
    pub fn kv_stats(&self) -> KvStats {
        let mut s = KvStats::default();
        for c in self.attn_caches.values() {
            s.current_elements_stored += c.current_elements();
            s.peak_elements_stored += c.peak_elements;
            s.cumulative_elements_read += c.cumulative_reads;
            s.total_steps = s.total_steps.max(c.steps);
        }
        s
    }
}

/// Cached post-prefill state for instant multi-turn prefix reuse (e.g., `prime-agent` system prompts).
struct PrefixCacheEntry {
    prompt_ids: Vec<u32>,
    mode: ExecutionMode,
    ple_state: PleState,
    gdn_snapshots: HashMap<(usize, usize), (Vec<f32>, Vec<f32>)>,
    attn_caches: HashMap<(usize, usize), FullAttnCache>,
    first_logits: Vec<f32>,
}

/// Native pure-Rust Apple Silicon Metal GPU-offloaded Qwen4-35B-A3B + Loop-Adapter + PHOTON engine.
pub struct Qwen4PhotonEngine {
    pub model_dir: PathBuf,
    pub tokenizer: Tokenizer,
    gpu: MetalGpuContext,
    trunk: GpuShard,
    trunk_stq: GpuShard,
    expert_shards: Vec<GpuShard>,
    expert_tables: Vec<Buffer>,
    layers: Vec<LayerOff>,
    embed_off: Mlx8Off,
    final_hc: HcOff,
    lm_head: StqOff,
    ple_store: Option<PleNgramStore>,
    loop_manifest: Option<LoopManifest>,
    loop_shard: Option<GpuShard>,
    eos_token_id: u32,
    im_end_id: Option<u32>,
    /// Serializes GPU execution & holds reusable scratch + prefix cache across concurrent HTTP requests.
    runtime: Mutex<RuntimeState>,
    /// Lock-free prefix cache telemetry so `/v1/metrics` never blocks on an active prefill/decode.
    prefix_cache_hits: AtomicU64,
    prefix_cache_tokens_saved: AtomicU64,
    /// Active Switch-MoE top-k experts per token (`1..=8`, default `8` or `OPENPHOTON_TOP_K`).
    active_top_k: AtomicUsize,
    /// Lossless Prompt-Lookup Speculative Decoding draft length (`0..=8`, default `4` or `OPENPHOTON_SPEC_K`).
    spec_k: AtomicUsize,
    /// Optional disk path for persisting pinned `sys_prefix_caches` across server restarts.
    prefix_cache_path: Option<PathBuf>,
    /// Optional disk path for persisting rolling multi-turn `prefix_caches` across server restarts.
    rolling_prefix_cache_path: Option<PathBuf>,
    /// Compatibility signature (`model_dir|loop_dir|top_k`) validated when loading disk prefix cache.
    prefix_cache_sig: String,
}

struct RuntimeState {
    scratch: GpuScratch,
    prefill: PrefillScratch,
    gdn_states: HashMap<(usize, usize), GpuGdnState>,
    gpu_kv_states: HashMap<(usize, usize), GpuKvState>,
    /// Memory-mapped pinned system-prompt + tools prefix checkpoints (zero idle heap RAM!).
    sys_prefix_mmap: Option<MmapSysPrefixCache>,
    /// Memory-mapped rolling multi-turn conversation checkpoints (survives server restarts, 0 MB heap!).
    rolling_prefix_mmap: Option<MmapSysPrefixCache>,
    /// Fallback in-memory pinned system checkpoints when `OPENPHOTON_PREFIX_CACHE=off`.
    sys_prefix_caches: Vec<PrefixCacheEntry>,
    /// Multi-entry rolling turn prefix cache (keeps recent prompt & post-gen snapshots, max 2).
    prefix_caches: Vec<PrefixCacheEntry>,
}

impl Qwen4PhotonEngine {
    /// Loads `Qwen4-35B-A3B-Sushi-STQ-3bpw` and optional `loop_adapter_mlx` directly into
    /// Apple Silicon Metal `StorageModeShared` GPU memory (zero duplicate host copy).
    pub fn load<P: AsRef<Path>>(model_dir: P, loop_dir: Option<&Path>) -> Result<Self, String> {
        let dir = model_dir.as_ref().to_path_buf();
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("load tokenizer.json: {e}"))?;
        let im_end_id = tokenizer.token_to_id("<|im_end|>");

        let gpu = MetalGpuContext::new()?;
        let trunk = GpuShard::load(&gpu, &dir.join("model-trunk.safetensors"))?;
        let trunk_stq = GpuShard::load(&gpu, &dir.join("trunk-stq.safetensors"))?;

        let embed_off = resolve_mlx8(&trunk, "language_model.model.embed_tokens")?;
        let final_hc = resolve_hc(&trunk, "language_model.model.hyper_connection_mixer", false)?;
        let lm_head = resolve_stq(&trunk_stq, "language_model.lm_head")?;
        let ple_store = PleNgramStore::open(&dir, &trunk)?;

        let mut expert_shards = Vec::with_capacity(NUM_LAYERS);
        let mut expert_tables = Vec::with_capacity(NUM_LAYERS);
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let es = GpuShard::load(&gpu, &dir.join(format!("layer-{l}.safetensors")))?;
            let lp = format!("language_model.model.layers.{l}");
            let hc_attn = resolve_hc(&trunk, &format!("{lp}.attn_hyper_connection"), true)?;
            let hc_mlp = resolve_hc(&trunk, &format!("{lp}.mlp_hyper_connection"), true)?;

            let attn = if is_full_attn(l) {
                AttnOff::Full {
                    q_proj: resolve_stq(&trunk_stq, &format!("{lp}.self_attn.q_proj"))?,
                    k_proj: resolve_stq(&trunk_stq, &format!("{lp}.self_attn.k_proj"))?,
                    v_proj: resolve_stq(&trunk_stq, &format!("{lp}.self_attn.v_proj"))?,
                    q_norm: trunk.offset(&format!("{lp}.self_attn.q_norm.weight"))?,
                    k_norm: trunk.offset(&format!("{lp}.self_attn.k_norm.weight"))?,
                    o_proj: resolve_stq(&trunk_stq, &format!("{lp}.self_attn.o_proj"))?,
                }
            } else {
                AttnOff::Gdn {
                    qkv: resolve_stq(&trunk_stq, &format!("{lp}.linear_attn.in_proj_qkv"))?,
                    z: resolve_stq(&trunk_stq, &format!("{lp}.linear_attn.in_proj_z"))?,
                    a: resolve_mlx8(&trunk, &format!("{lp}.linear_attn.in_proj_a"))?,
                    b: resolve_mlx8(&trunk, &format!("{lp}.linear_attn.in_proj_b"))?,
                    conv_w: trunk.offset(&format!("{lp}.linear_attn.conv1d.weight"))?,
                    a_log: trunk.offset(&format!("{lp}.linear_attn.A_log"))?,
                    dt_bias: trunk.offset(&format!("{lp}.linear_attn.dt_bias"))?,
                    norm_w: trunk.offset(&format!("{lp}.linear_attn.norm.weight"))?,
                    out_proj: resolve_stq(&trunk_stq, &format!("{lp}.linear_attn.out_proj"))?,
                }
            };

            let router_w = trunk.offset(&format!("{lp}.mlp.gate.weight"))?;
            let sh_gate_w = trunk.offset(&format!("{lp}.mlp.shared_expert_gate.weight"))?;
            let sh_gate = resolve_stq(&trunk_stq, &format!("{lp}.mlp.shared_expert.gate_proj"))?;
            let sh_up = resolve_stq(&trunk_stq, &format!("{lp}.mlp.shared_expert.up_proj"))?;
            let sh_down = resolve_stq(&trunk_stq, &format!("{lp}.mlp.shared_expert.down_proj"))?;

            let mut expert_groups = Vec::new();
            for g in 0..32 {
                let gk = format!("{lp}.mlp.switch_mlp.gate_proj.g{g}.trellis");
                let Ok((_, gsh)) = es.info(&gk) else {
                    break;
                };
                let count = gsh[0];
                expert_groups.push(ExpertGroupOff {
                    count,
                    gate: resolve_stq(&es, &format!("{lp}.mlp.switch_mlp.gate_proj.g{g}"))?,
                    up: resolve_stq(&es, &format!("{lp}.mlp.switch_mlp.up_proj.g{g}"))?,
                    down: resolve_stq(&es, &format!("{lp}.mlp.switch_mlp.down_proj.g{g}"))?,
                });
            }

            let mut table_vec = Vec::with_capacity(NUM_EXPERTS);
            for grp in &expert_groups {
                let g_per_tr = (HIDDEN / 16) * (EXPERT_INTER / 16) * grp.gate.n * 2;
                let u_per_tr = (HIDDEN / 16) * (EXPERT_INTER / 16) * grp.up.n * 2;
                let d_per_tr = (EXPERT_INTER / 16) * (HIDDEN / 16) * grp.down.n * 2;
                let (gm, gr, gm0, gm1) = pair1_w16_params(grp.gate.n);
                let (um, ur, um0, um1) = pair1_w16_params(grp.up.n);
                let (dm, dr, dm0, dm1) = pair1_w16_params(grp.down.n);
                for loc in 0..grp.count {
                    table_vec.push(ExpertMeta {
                        gate_tr_off: (grp.gate.trellis + loc * g_per_tr) as u64,
                        gate_suh_off: (grp.gate.suh + loc * HIDDEN * 2) as u64,
                        gate_svh_off: (grp.gate.svh + loc * EXPERT_INTER * 2) as u64,
                        gate_n: grp.gate.n as u32,
                        gate_mult: gm,
                        gate_rot: gr,
                        gate_mask0: gm0,
                        gate_mask1: gm1,
                        up_tr_off: (grp.up.trellis + loc * u_per_tr) as u64,
                        up_suh_off: (grp.up.suh + loc * HIDDEN * 2) as u64,
                        up_svh_off: (grp.up.svh + loc * EXPERT_INTER * 2) as u64,
                        up_n: grp.up.n as u32,
                        up_mult: um,
                        up_rot: ur,
                        up_mask0: um0,
                        up_mask1: um1,
                        down_tr_off: (grp.down.trellis + loc * d_per_tr) as u64,
                        down_suh_off: (grp.down.suh + loc * EXPERT_INTER * 2) as u64,
                        down_svh_off: (grp.down.svh + loc * HIDDEN * 2) as u64,
                        down_n: grp.down.n as u32,
                        down_mult: dm,
                        down_rot: dr,
                        down_mask0: dm0,
                        down_mask1: dm1,
                    });
                }
            }
            expert_tables.push(gpu.upload_slice(&table_vec)?);
            expert_shards.push(es);
            layers.push(LayerOff {
                hc_attn,
                attn,
                hc_mlp,
                router_w,
                sh_gate_w,
                sh_gate,
                sh_up,
                sh_down,
                expert_groups,
            });
        }

        let (loop_manifest, loop_shard) = if let Some(ld) = loop_dir {
            let m_str = std::fs::read_to_string(ld.join("loop_adapter_mlx.json"))
                .map_err(|e| format!("read loop_adapter_mlx.json: {e}"))?;
            let manifest: LoopManifest = serde_json::from_str(&m_str)
                .map_err(|e| format!("parse loop_adapter_mlx.json: {e}"))?;
            let shard = GpuShard::load(&gpu, &ld.join("loop_adapter_mlx.safetensors"))?;
            (Some(manifest), Some(shard))
        } else {
            (None, None)
        };

        let num_passes = loop_manifest.as_ref().map_or(1, |m| m.num_passes);
        let mut gdn_states = HashMap::new();
        let mut gpu_kv_states = HashMap::new();
        for pass in 0..num_passes {
            for l in 0..NUM_LAYERS {
                if !is_full_attn(l) {
                    gdn_states.insert((pass, l), GpuGdnState::new(&gpu)?);
                } else {
                    gpu_kv_states.insert((pass, l), GpuKvState::new(&gpu)?);
                }
            }
        }
        let scratch = GpuScratch::new(&gpu)?;
        let prefill = PrefillScratch::new(&gpu, loop_dir.is_some())?;

        let active_top_k = std::env::var("OPENPHOTON_TOP_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|k| k.clamp(1, TOP_K))
            .unwrap_or(TOP_K);
        let spec_k = std::env::var("OPENPHOTON_SPEC_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .min(8);
        let prefix_cache_path = resolve_prefix_cache_path();
        let loop_sig = loop_dir
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_string());
        let prefill_k = std::env::var("OPENPHOTON_PREFILL_TOP_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|k| k.clamp(1, TOP_K))
            .unwrap_or(active_top_k);
        let prefix_cache_sig = if prefill_k == active_top_k {
            format!("{}|loop={loop_sig}|top_k={active_top_k}", dir.display())
        } else {
            format!(
                "{}|loop={loop_sig}|top_k={active_top_k}|pf_k={prefill_k}",
                dir.display()
            )
        };
        let sys_prefix_mmap = match &prefix_cache_path {
            Some(p) if p.exists() => match MmapSysPrefixCache::open(p, &prefix_cache_sig) {
                Ok(mc) => {
                    if !mc.index.entries.is_empty() {
                        let toks: Vec<usize> = mc
                            .index
                            .entries
                            .iter()
                            .map(|e| e.prompt_ids.len())
                            .collect();
                        eprintln!(
                            "[PREFIX-CACHE] Memory-mapped {} pinned system prefix(es) from {} (tokens={:?}, 0 MB heap RAM)",
                            mc.index.entries.len(),
                            p.display(),
                            toks
                        );
                    }
                    Some(mc)
                }
                Err(e) => {
                    eprintln!("[PREFIX-CACHE] Ignoring disk cache {} ({e})", p.display());
                    None
                }
            },
            _ => None,
        };

        let rolling_prefix_cache_path = prefix_cache_path
            .as_ref()
            .map(|p| p.with_file_name("rolling_prefix_cache.bin"));
        let rolling_prefix_mmap = match rolling_prefix_cache_path {
            Some(ref p) if p.exists() => match MmapSysPrefixCache::open(p, &prefix_cache_sig) {
                Ok(mc) => {
                    if !mc.index.entries.is_empty() {
                        let toks: Vec<usize> = mc
                            .index
                            .entries
                            .iter()
                            .map(|e| e.prompt_ids.len())
                            .collect();
                        eprintln!(
                            "[PREFIX-CACHE] Memory-mapped {} rolling turn prefix(es) from {} (tokens={:?}, 0 MB heap RAM)",
                            mc.index.entries.len(),
                            p.display(),
                            toks
                        );
                    }
                    Some(mc)
                }
                Err(e) => {
                    eprintln!(
                        "[PREFIX-CACHE] Ignoring rolling disk cache {} ({e})",
                        p.display()
                    );
                    None
                }
            },
            _ => None,
        };

        Ok(Self {
            model_dir: dir,
            tokenizer,
            gpu,
            trunk,
            trunk_stq,
            expert_shards,
            expert_tables,
            layers,
            embed_off,
            final_hc,
            lm_head,
            ple_store,
            loop_manifest,
            loop_shard,
            eos_token_id: 248_044,
            im_end_id,
            runtime: Mutex::new(RuntimeState {
                scratch,
                prefill,
                gdn_states,
                gpu_kv_states,
                sys_prefix_mmap,
                rolling_prefix_mmap,
                sys_prefix_caches: Vec::new(),
                prefix_caches: Vec::new(),
            }),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_tokens_saved: AtomicU64::new(0),
            active_top_k: AtomicUsize::new(active_top_k),
            spec_k: AtomicUsize::new(spec_k),
            prefix_cache_path,
            rolling_prefix_cache_path,
            prefix_cache_sig,
        })
    }

    /// Returns the active Switch-MoE top-k expert count (`1..=8`).
    #[inline]
    pub fn active_top_k(&self) -> usize {
        self.active_top_k.load(Ordering::Relaxed).clamp(1, TOP_K)
    }

    /// Sets the active Switch-MoE top-k expert count (`1..=8`).
    pub fn set_active_top_k(&self, k: usize) {
        self.active_top_k
            .store(k.clamp(1, TOP_K), Ordering::Relaxed);
    }

    /// Returns the Lossless Prompt-Lookup Speculative Decoding draft length (`0..=8`).
    #[inline]
    pub fn spec_k(&self) -> usize {
        self.spec_k.load(Ordering::Relaxed).min(8)
    }

    /// Sets the Lossless Prompt-Lookup Speculative Decoding draft length (`0..=8`, `0` disables).
    pub fn set_spec_k(&self, k: usize) {
        self.spec_k.store(k.min(8), Ordering::Relaxed);
    }

    /// Returns the Switch-MoE top-k expert count for prefill chunks (configurable via
    /// `OPENPHOTON_PREFILL_TOP_K`; defaults to `active_top_k()`).
    #[inline]
    pub fn prefill_top_k(&self) -> usize {
        static ENV_PREFILL_K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let env_k = *ENV_PREFILL_K.get_or_init(|| {
            std::env::var("OPENPHOTON_PREFILL_TOP_K")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|k| k.clamp(1, TOP_K))
        });
        env_k.unwrap_or_else(|| self.active_top_k()).clamp(1, TOP_K)
    }

    fn pin_sys_prefix_entry(&self, rt: &mut RuntimeState, cp_entry: PrefixCacheEntry) {
        if let Some(ref p) = self.prefix_cache_path {
            let t0 = Instant::now();
            match MmapSysPrefixCache::upsert_and_open(
                p,
                &self.prefix_cache_sig,
                rt.sys_prefix_mmap.as_ref(),
                &cp_entry,
                4,
            ) {
                Ok((mc, bytes)) => {
                    eprintln!(
                        "[PREFIX-CACHE] Memory-mapped {} pinned system prefix(es) -> {} ({:.1} MB in {:.0}ms, 0 MB heap RAM)",
                        mc.index.entries.len(),
                        p.display(),
                        bytes as f64 / (1024.0 * 1024.0),
                        t0.elapsed().as_secs_f64() * 1000.0,
                    );
                    rt.sys_prefix_mmap = Some(mc);
                    return;
                }
                Err(e) => eprintln!("[PREFIX-CACHE] Mmap save failed ({}): {e}", p.display()),
            }
        }
        // Fallback: in-memory pinned cache when disk cache is disabled
        rt.sys_prefix_caches
            .retain(|c| !(c.mode == cp_entry.mode && c.prompt_ids == cp_entry.prompt_ids));
        rt.sys_prefix_caches.push(cp_entry);
        while rt.sys_prefix_caches.len() > 8 {
            rt.sys_prefix_caches.remove(0);
        }
    }

    fn save_rolling_prefix_entry(&self, rt: &mut RuntimeState, entry: PrefixCacheEntry) {
        // Persist latest rolling multi-turn conversation to mmap disk cache (F_NOCACHE, max 2)
        // so long 27k+ prime-agent sessions survive server restarts with <2s TTFT!
        if let Some(ref p) = self.rolling_prefix_cache_path {
            let t0 = Instant::now();
            match MmapSysPrefixCache::upsert_and_open(
                p,
                &self.prefix_cache_sig,
                rt.rolling_prefix_mmap.as_ref(),
                &entry,
                2,
            ) {
                Ok((mc, bytes)) => {
                    eprintln!(
                        "[PREFIX-CACHE] Saved {} rolling turn prefix(es) -> {} ({:.1} MB in {:.0}ms, 0 MB heap RAM)",
                        mc.index.entries.len(),
                        p.display(),
                        bytes as f64 / (1024.0 * 1024.0),
                        t0.elapsed().as_secs_f64() * 1000.0,
                    );
                    rt.rolling_prefix_mmap = Some(mc);
                }
                Err(e) => eprintln!(
                    "[PREFIX-CACHE] Rolling mmap save failed ({}): {e}",
                    p.display()
                ),
            }
        }
        rt.prefix_caches
            .retain(|c| !(c.mode == entry.mode && c.prompt_ids == entry.prompt_ids));
        rt.prefix_caches.push(entry);
        while rt.prefix_caches.len() > 2 {
            rt.prefix_caches.remove(0);
        }
    }

    pub fn format_chat_prompt(messages: &[(String, String)]) -> String {
        Self::format_chat_prompt_with_tools(messages, None, false)
    }

    /// Normalizes OpenAI `reasoning_effort` + `enable_thinking` into Qwen4-35B's exact 4 efforts:
    /// `"off"`, `"low"`, `"high"`, or `"xhigh"`.
    pub fn normalize_reasoning_effort(
        reasoning_effort: Option<&str>,
        enable_thinking: Option<bool>,
    ) -> &'static str {
        if let Some(raw) = reasoning_effort {
            match raw.trim().to_ascii_lowercase().as_str() {
                "xhigh" | "max" => return "xhigh",
                "high" | "medium" => return "high",
                "low" | "minimal" => return "low",
                "off" | "none" => return "off",
                _ => {}
            }
        }
        match enable_thinking {
            Some(true) => "high",
            _ => "off",
        }
    }

    /// Formats OpenAI chat messages + optional tool definitions into Qwen4's exact chat template.
    pub fn format_chat_prompt_with_tools(
        messages: &[(String, String)],
        tools_json: Option<&str>,
        enable_thinking: bool,
    ) -> String {
        let effort = if enable_thinking { "high" } else { "off" };
        Self::format_chat_prompt_with_effort(messages, tools_json, effort)
    }

    /// Formats OpenAI chat messages + optional tool definitions + Qwen4-35B reasoning effort
    /// (`"off"`, `"low"`, `"high"`, `"xhigh"`).
    /// Places `Reasoning effort is set to {effort}.` after the first static `<|im_end|>` so
    /// switching effort levels in `prime-agent` reuses 100% of the `mmap` static system prefix cache!
    pub fn format_chat_prompt_with_effort(
        messages: &[(String, String)],
        tools_json: Option<&str>,
        effort: &str,
    ) -> String {
        let effort = Self::normalize_reasoning_effort(Some(effort), None);
        let enable_thinking = effort != "off";
        let effort_line = format!("Reasoning effort is set to {effort}.");
        let mut out = String::new();
        let has_system = messages.first().is_some_and(|(r, _)| r == "system");
        if let Some(tools) = tools_json {
            // Pin concise tool names at the very top of the system prompt (inside SINK_TOKENS=64)
            // so H3 PHOTON RecGen preserves exact tool signatures at 100% resolution at any context length!
            let mut tool_names = Vec::new();
            let mut rem = tools;
            while let Some(idx) = rem.find("\"name\"") {
                let after = &rem[idx + 6..];
                if let Some(colon) = after.find(':') {
                    let v = after[colon + 1..].trim_start();
                    if let Some(rest_q) = v.strip_prefix('"') {
                        if let Some(end_q) = rest_q.find('"') {
                            let name = &rest_q[..end_q];
                            if !name.is_empty() && !tool_names.contains(&name.to_string()) {
                                tool_names.push(name.to_string());
                            }
                            rem = &rest_q[end_q + 1..];
                            continue;
                        }
                    }
                }
                rem = after;
            }
            let pin_header = if tool_names.is_empty() {
                String::new()
            } else {
                format!(
                    "Available tools: {}. Always call ONLY these exact tool names using <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>.\n\n",
                    tool_names.join(", ")
                )
            };
            let (static_sys, mut dynamic_tail) = if has_system {
                split_static_and_dynamic_system(&messages[0].1)
            } else {
                ("You are a helpful assistant.".to_string(), String::new())
            };
            let sys_body = format!(
                "{pin_header}{static_sys}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a function call within <tool_call></tool_call> XML tags:\n<tool_call>\n<function=FUNCTION_NAME>\n<parameter=PARAM_NAME>\nPARAM_VALUE\n</parameter>\n</function>\n</tool_call>"
            );
            out.push_str("<|im_start|>system\n");
            out.push_str(&sys_body);
            out.push_str("<|im_end|>\n");
            // If `messages[1]` is a large static workspace/project context message (e.g., prime-agent's
            // AGENTS.md / skills injection), emit its static body BEFORE the dynamic effort/date block
            // so the mmap prefix cache captures BOTH system+tools AND workspace context (~12.4k tokens)!
            let mut start = if has_system { 1 } else { 0 };
            if has_system && messages.len() >= 3 && messages[1].1.len() >= 512 {
                let (static_m1, dyn_m1) = split_static_and_dynamic_system(&messages[1].1);
                out.push_str("<|im_start|>");
                out.push_str(&messages[1].0);
                out.push('\n');
                out.push_str(&static_m1);
                out.push_str("<|im_end|>\n");
                if !dyn_m1.is_empty() {
                    if !dynamic_tail.is_empty() {
                        dynamic_tail.push('\n');
                    }
                    dynamic_tail.push_str(&dyn_m1);
                }
                start = 2;
            }
            // Placed AFTER static system+tools (+ static workspace context) so switching efforts
            // or starting a new session hits 99%+ of the mmap prefix cache (<1s prefill)!
            out.push_str("<|im_start|>system\n");
            out.push_str(&effort_line);
            if !dynamic_tail.is_empty() {
                out.push('\n');
                out.push_str(&dynamic_tail);
            }
            out.push_str("<|im_end|>\n");
            for (role, content) in &messages[start..] {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                if role == "assistant" {
                    out.push_str("<think></think>");
                }
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        } else {
            if has_system {
                let (static_sys, dynamic_tail) = split_static_and_dynamic_system(&messages[0].1);
                out.push_str("<|im_start|>system\n");
                out.push_str(&static_sys);
                out.push_str("<|im_end|>\n");
                out.push_str("<|im_start|>system\n");
                out.push_str(&effort_line);
                if !dynamic_tail.is_empty() {
                    out.push('\n');
                    out.push_str(&dynamic_tail);
                }
                out.push_str("<|im_end|>\n");
            } else {
                out.push_str("<|im_start|>system\n");
                out.push_str(&effort_line);
                out.push_str("<|im_end|>\n");
            }
            let start = if has_system { 1 } else { 0 };
            for (role, content) in &messages[start..] {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                if role == "assistant" {
                    out.push_str("<think></think>");
                }
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        }
        if enable_thinking {
            out.push_str("<|im_start|>assistant\n<think>");
        } else {
            out.push_str("<|im_start|>assistant\n<think></think>\n");
        }
        out
    }

    /// Returns `(prefix_cache_hits, prefix_cache_tokens_saved)` telemetry without blocking GPU execution.
    pub fn prefix_cache_stats(&self) -> (u64, u64) {
        (
            self.prefix_cache_hits.load(Ordering::Relaxed),
            self.prefix_cache_tokens_saved.load(Ordering::Relaxed),
        )
    }

    /// Returns the EOS token ID (`<|endoftext|>`).
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Returns the `<|im_end|>` token ID if present.
    pub fn im_end_id(&self) -> Option<u32> {
        self.im_end_id
    }

    /// Looks up frozen Qwen4 token embeddings `[token_ids.len(), 2048]` (`f32`).
    pub fn embed_tokens(&self, token_ids: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(token_ids.len() * HIDDEN);
        for &tok in token_ids {
            let row = read_mlx_8bit_row_fast(&self.trunk, self.embed_off, tok as usize, HIDDEN);
            out.extend_from_slice(&row);
        }
        out
    }

    /// Creates a fresh coarse-trunk state (zeroed GDN + empty FullAttnCache + fresh PLE).
    pub fn new_coarse_state(&self) -> CoarseTrunkState {
        let num_passes = self.loop_manifest.as_ref().map_or(1, |m| m.num_passes);
        let mut attn_caches = HashMap::new();
        for pass in 0..num_passes {
            for l in 0..NUM_LAYERS {
                if is_full_attn(l) {
                    attn_caches.insert((pass, l), FullAttnCache::new());
                }
            }
        }
        CoarseTrunkState {
            ple_state: PleState::new(self.eos_token_id),
            attn_caches,
            gdn_snapshots: HashMap::new(),
            gdn_initialized: false,
            gdn_live_on_gpu: false,
            steps: 0,
        }
    }

    /// Snapshots GPU-resident GDN states into `state.gdn_snapshots` (call ONLY when saving a prefix cache entry!).
    pub fn snapshot_coarse_state(&self, state: &mut CoarseTrunkState) {
        let rt = self.runtime.lock().unwrap();
        state.gdn_snapshots.clear();
        for (&k, gs) in &rt.gdn_states {
            state.gdn_snapshots.insert(k, gs.snapshot());
        }
    }

    /// Projects a single `[2048]` hidden vector through Qwen4's frozen Metal GPU STQ `lm_head [2048 -> 248,320]`.
    pub fn project_lm_head(&self, h_2048: &[f32]) -> Result<Vec<f32>, String> {
        assert_eq!(h_2048.len(), HIDDEN, "project_lm_head expects 2048 dims");
        let rt = self.runtime.lock().unwrap();
        MetalGpuContext::write_f32(&rt.scratch.x_in, h_2048);
        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.gpu.encode_stq_spec1(
            &enc,
            &rt.scratch.x_in,
            0,
            &rt.scratch.sc,
            &self.trunk_stq.buf,
            self.lm_head.trellis,
            &self.trunk_stq.buf,
            self.lm_head.suh,
            &self.trunk_stq.buf,
            self.lm_head.svh,
            &rt.scratch.logits,
            0,
            None,
            HIDDEN,
            VOCAB_SIZE,
            self.lm_head.n,
            1,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        Ok(MetalGpuContext::read_f32(&rt.scratch.logits, VOCAB_SIZE))
    }

    /// Projects `[2048]` through Qwen4's frozen Metal GPU STQ `lm_head` AND runs 2-stage GPU argmax
    /// inside the same CommandBuffer, reading back ONLY 4 bytes (`u32`) instead of 1 MB of logits!
    pub fn project_lm_head_argmax(&self, h_2048: &[f32]) -> Result<u32, String> {
        assert_eq!(
            h_2048.len(),
            HIDDEN,
            "project_lm_head_argmax expects 2048 dims"
        );
        let rt = self.runtime.lock().unwrap();
        MetalGpuContext::write_f32(&rt.scratch.x_in, h_2048);
        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.gpu.encode_stq_spec1(
            &enc,
            &rt.scratch.x_in,
            0,
            &rt.scratch.sc,
            &self.trunk_stq.buf,
            self.lm_head.trellis,
            &self.trunk_stq.buf,
            self.lm_head.suh,
            &self.trunk_stq.buf,
            self.lm_head.svh,
            &rt.scratch.logits,
            0,
            None,
            HIDDEN,
            VOCAB_SIZE,
            self.lm_head.n,
            1,
        );
        self.gpu.encode_argmax_f32(
            &enc,
            &rt.scratch.logits,
            &rt.scratch.router_256,
            &rt.scratch.k_512,
            &rt.scratch.top_ids,
            VOCAB_SIZE,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        Ok(MetalGpuContext::read_u32_first(&rt.scratch.top_ids))
    }

    /// Projects `[M, 2048]` (`1 <= M <= 64`) through Qwen4's frozen Metal GPU STQ `lm_head` in ONE
    /// batched `simdgroup_float8x8` GPU dispatch + 2-stage batched GPU argmax, reading back ONLY
    /// `M * 4` bytes (`Vec<u32>`)! Amortizes the 380 MB `lm_head` weight read across all `M` tokens.
    pub fn project_lm_head_batch_argmax(&self, h_batch: &[f32]) -> Result<Vec<u32>, String> {
        let m = h_batch.len() / HIDDEN;
        assert_eq!(h_batch.len(), m * HIDDEN);
        if m == 0 {
            return Ok(Vec::new());
        }
        if m == 1 {
            return Ok(vec![self.project_lm_head_argmax(h_batch)?]);
        }
        assert!(
            m <= crate::qwen4_gpu::MAX_LM_BATCH,
            "project_lm_head_batch_argmax: m={m} > {}",
            crate::qwen4_gpu::MAX_LM_BATCH
        );
        let rt = self.runtime.lock().unwrap();
        let pf = &rt.prefill;
        MetalGpuContext::write_f32(&pf.x_in, h_batch);
        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        // `stq_post_hadamard128` is 100% in-place safe on `pf.lm_logits`!
        self.gpu.encode_stq_spec1_prefill(
            &enc,
            &pf.x_in,
            &pf.sc,
            &self.trunk_stq.buf,
            self.lm_head.trellis,
            &self.trunk_stq.buf,
            self.lm_head.suh,
            &self.trunk_stq.buf,
            self.lm_head.svh,
            &pf.lm_logits,
            &pf.lm_logits,
            HIDDEN,
            VOCAB_SIZE,
            self.lm_head.n,
            m,
        );
        self.gpu.encode_argmax_batch_f32(
            &enc,
            &pf.lm_logits,
            &pf.lm_part_vals,
            &pf.lm_part_idxs,
            &pf.lm_out_idxs,
            VOCAB_SIZE,
            m,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        Ok(MetalGpuContext::read_u32_vec(&pf.lm_out_idxs, m))
    }

    /// Projects `[M, 2048]` (`1 <= M <= 64`) through Qwen4's frozen Metal GPU STQ `lm_head` in ONE
    /// batched `simdgroup_float8x8` GPU dispatch and returns `[M, VOCAB_SIZE]` logits for sampling.
    pub fn project_lm_head_batch_logits(&self, h_batch: &[f32]) -> Result<Vec<f32>, String> {
        let m = h_batch.len() / HIDDEN;
        assert_eq!(h_batch.len(), m * HIDDEN);
        if m == 0 {
            return Ok(Vec::new());
        }
        if m == 1 {
            return self.project_lm_head(h_batch);
        }
        assert!(
            m <= crate::qwen4_gpu::MAX_LM_BATCH,
            "project_lm_head_batch_logits: m={m} > {}",
            crate::qwen4_gpu::MAX_LM_BATCH
        );
        let rt = self.runtime.lock().unwrap();
        let pf = &rt.prefill;
        MetalGpuContext::write_f32(&pf.x_in, h_batch);
        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.gpu.encode_stq_spec1_prefill(
            &enc,
            &pf.x_in,
            &pf.sc,
            &self.trunk_stq.buf,
            self.lm_head.trellis,
            &self.trunk_stq.buf,
            self.lm_head.suh,
            &self.trunk_stq.buf,
            self.lm_head.svh,
            &pf.lm_logits,
            &pf.lm_logits,
            HIDDEN,
            VOCAB_SIZE,
            self.lm_head.n,
            m,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        Ok(MetalGpuContext::read_f32(&pf.lm_logits, m * VOCAB_SIZE))
    }

    /// Dequantizes a requested subset of `lm_head` vocabulary rows `[tok_ids.len(), 2048]` directly
    /// from the mmap'd STQ shard in parallel, with exact parity to `project_lm_head`.
    pub fn dequantize_lm_head_rows(&self, tok_ids: &[u32]) -> Vec<f32> {
        let bytes = MetalGpuContext::buffer_bytes(&self.trunk_stq.buf, self.trunk_stq.len);
        let trellis_len = (HIDDEN / 16) * (VOCAB_SIZE / 16) * self.lm_head.n * 2;
        let trellis_b = &bytes[self.lm_head.trellis..self.lm_head.trellis + trellis_len];
        let suh_b = &bytes[self.lm_head.suh..self.lm_head.suh + HIDDEN * 2];
        let svh_b = &bytes[self.lm_head.svh..self.lm_head.svh + VOCAB_SIZE * 2];
        crate::stq::stq_decode_out_rows_bytes(
            tok_ids,
            trellis_b,
            suh_b,
            svh_b,
            HIDDEN,
            VOCAB_SIZE,
            self.lm_head.n,
            crate::stq::StqCodebook::Spec1W15,
        )
    }

    /// Runs a sequence of arbitrary `[M, 2048]` embeddings (either fine token embeddings for
    /// teacher extraction OR coarse chunked latents `A^(1)` for derived PHOTON inference) through
    /// the frozen 40-layer 3-pass Looped Qwen4-35B trunk + `final_hc` on Metal GPU, returning
    /// `[M, 2048]` post-`final_hc` contextual hidden states.
    pub fn forward_embeddings_hidden(
        &self,
        emb_batch: &[f32],
        ple_tokens: Option<&[u32]>,
        mode: ExecutionMode,
        state: &mut CoarseTrunkState,
    ) -> Result<Vec<f32>, String> {
        let m_total = emb_batch.len() / HIDDEN;
        assert_eq!(emb_batch.len(), m_total * HIDDEN);
        if m_total == 0 {
            return Ok(Vec::new());
        }
        let mut rt = self.runtime.lock().unwrap();
        let RuntimeState {
            ref scratch,
            ref prefill,
            ref gdn_states,
            ref mut gpu_kv_states,
            ..
        } = *rt;

        // Zero-copy GPU-resident GDN reuse: only zero/restore if not already live on GPU!
        if !state.gdn_initialized {
            for gs in gdn_states.values() {
                MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
                MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
            }
            state.gdn_initialized = true;
            state.gdn_live_on_gpu = true;
        } else if !state.gdn_live_on_gpu {
            for (k, (conv, s)) in &state.gdn_snapshots {
                if let Some(gs) = gdn_states.get(k) {
                    gs.restore(conv, s);
                }
            }
            state.gdn_live_on_gpu = true;
        }

        let mut all_hiddens = Vec::with_capacity(m_total * HIDDEN);
        let mut off = 0usize;
        while off < m_total {
            let chunk_len = (m_total - off).min(MAX_PREFILL_CHUNK);
            let emb_slice = &emb_batch[off * HIDDEN..(off + chunk_len) * HIDDEN];
            let ple_slice = ple_tokens.map(|pt| &pt[off..off + chunk_len]);
            let h_chunk = self.run_embeddings_chunk_hidden_gpu(
                emb_slice,
                ple_slice,
                state.steps,
                mode,
                scratch,
                prefill,
                &mut state.ple_state,
                gdn_states,
                gpu_kv_states,
                &mut state.attn_caches,
            )?;
            all_hiddens.extend_from_slice(&h_chunk);
            state.steps += chunk_len;
            off += chunk_len;
        }

        Ok(all_hiddens)
    }

    /// Runs native Metal GPU-offloaded Qwen4-35B-A3B (+ Loop Adapter) inference with PHOTON KV compression.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        mode: ExecutionMode,
    ) -> Result<GenerationResult, String> {
        self.generate_stream(
            prompt,
            max_new_tokens,
            mode,
            &SamplingParams::default(),
            |_| true,
        )
    }

    /// Runs Metal GPU-offloaded inference with full sampling, prefix-state caching, and live
    /// token-by-token streaming via `on_token(&delta) -> bool` (return `false` to abort early).
    pub fn generate_stream<F>(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        mode: ExecutionMode,
        sampling: &SamplingParams,
        on_token: F,
    ) -> Result<GenerationResult, String>
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_stream_with_progress(
            prompt,
            max_new_tokens,
            mode,
            sampling,
            |_, _| true,
            on_token,
        )
    }

    /// Runs Metal GPU-offloaded inference with **batched GPU prompt prefill**, prefill progress
    /// callbacks (`on_progress(done, total) -> bool`, return `false` to abort immediately on
    /// client disconnect), prefix-state caching, and live token-by-token streaming.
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
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("tokenize: {e}"))?;
        let prompt_ids = enc.get_ids();
        if prompt_ids.is_empty() {
            return Err("empty prompt".to_string());
        }

        let mut rt = self.runtime.lock().unwrap();
        let num_passes = self.loop_manifest.as_ref().map_or(1, |m| m.num_passes);

        let mut attn_caches: HashMap<(usize, usize), FullAttnCache> = HashMap::new();
        for pass in 0..num_passes {
            for l in 0..NUM_LAYERS {
                if is_full_attn(l) {
                    attn_caches.insert((pass, l), FullAttnCache::new());
                }
            }
        }
        let mut ple_state = PleState::new(self.eos_token_id);

        // Find longest matching prefix cache entry across mmap pinned system checkpoints,
        // fallback in-memory pinned system checkpoints, & rolling turns!
        let mut start_pos = 0usize;
        let mut last_logits: Option<Vec<f32>> = None;
        #[derive(Clone, Copy)]
        enum CacheSrc {
            MmapSys(usize),
            MmapRolling(usize),
            MemSys(usize),
            Rolling(usize),
        }
        let mut best_match: Option<(CacheSrc, usize)> = None;
        if let Some(ref mc) = rt.sys_prefix_mmap {
            for (i, e) in mc.index.entries.iter().enumerate() {
                let emode = e.mode.to_exec_mode();
                if emode == mode
                    && prompt_ids.len() >= e.prompt_ids.len()
                    && prompt_ids[..e.prompt_ids.len()] == e.prompt_ids[..]
                    && (e.prompt_ids.len() < prompt_ids.len() || e.first_logits.len > 0)
                    && best_match.is_none_or(|(_, bl)| e.prompt_ids.len() > bl)
                {
                    best_match = Some((CacheSrc::MmapSys(i), e.prompt_ids.len()));
                }
            }
        }
        if let Some(ref mc) = rt.rolling_prefix_mmap {
            for (i, e) in mc.index.entries.iter().enumerate() {
                let emode = e.mode.to_exec_mode();
                if emode == mode
                    && prompt_ids.len() >= e.prompt_ids.len()
                    && prompt_ids[..e.prompt_ids.len()] == e.prompt_ids[..]
                    && (e.prompt_ids.len() < prompt_ids.len() || e.first_logits.len > 0)
                    && best_match.is_none_or(|(_, bl)| e.prompt_ids.len() > bl)
                {
                    best_match = Some((CacheSrc::MmapRolling(i), e.prompt_ids.len()));
                }
            }
        }
        for (i, c) in rt.sys_prefix_caches.iter().enumerate() {
            if c.mode == mode
                && prompt_ids.len() >= c.prompt_ids.len()
                && prompt_ids[..c.prompt_ids.len()] == c.prompt_ids[..]
                && (c.prompt_ids.len() < prompt_ids.len() || !c.first_logits.is_empty())
                && best_match.is_none_or(|(_, bl)| c.prompt_ids.len() > bl)
            {
                best_match = Some((CacheSrc::MemSys(i), c.prompt_ids.len()));
            }
        }
        for (i, c) in rt.prefix_caches.iter().enumerate() {
            if c.mode == mode
                && prompt_ids.len() >= c.prompt_ids.len()
                && prompt_ids[..c.prompt_ids.len()] == c.prompt_ids[..]
                && (c.prompt_ids.len() < prompt_ids.len() || !c.first_logits.is_empty())
                && best_match.is_none_or(|(_, bl)| c.prompt_ids.len() > bl)
            {
                best_match = Some((CacheSrc::Rolling(i), c.prompt_ids.len()));
            }
        }
        if let Some((src, matched_len)) = best_match {
            match src {
                CacheSrc::MmapSys(idx) | CacheSrc::MmapRolling(idx) => {
                    let mc = match src {
                        CacheSrc::MmapSys(_) => rt.sys_prefix_mmap.as_ref().unwrap(),
                        _ => rt.rolling_prefix_mmap.as_ref().unwrap(),
                    };
                    let (ps, ac, fl) = mc.restore_entry(idx, &rt.gdn_states);
                    ple_state = ps;
                    attn_caches = ac;
                    start_pos = matched_len;
                    if start_pos == prompt_ids.len() {
                        last_logits = Some(fl);
                    }
                }
                CacheSrc::MemSys(idx) | CacheSrc::Rolling(idx) => {
                    let cached = match src {
                        CacheSrc::MemSys(_) => &rt.sys_prefix_caches[idx],
                        _ => &rt.prefix_caches[idx],
                    };
                    ple_state = cached.ple_state.clone();
                    attn_caches = cached.attn_caches.clone();
                    for (key, (conv, s)) in &cached.gdn_snapshots {
                        if let Some(gs) = rt.gdn_states.get(key) {
                            gs.restore(conv, s);
                        }
                    }
                    start_pos = cached.prompt_ids.len();
                    if start_pos == prompt_ids.len() {
                        last_logits = Some(cached.first_logits.clone());
                    }
                }
            }
            self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.prefix_cache_tokens_saved
                .fetch_add(start_pos as u64, Ordering::Relaxed);
        }

        if start_pos == 0 {
            for gs in rt.gdn_states.values() {
                MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
                MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
            }
        }

        // PHOTON Hierarchical Multi-Boundary Prefix Checkpointing:
        // Checkpoint intermediate 4,096-token boundaries, the first `<|im_end|>` (system+tools),
        // AND the second `<|im_end|>` when it spans a large static workspace context block (>= 256 tok)
        // so brand-new prime-agent sessions hit 99%+ of the prompt (< 1s prefill)!
        let im_end_positions: Vec<usize> = self
            .im_end_id
            .map(|im_end| {
                prompt_ids
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &t)| (t == im_end).then_some(i + 1))
                    .filter(|&p| p >= 64 && p < prompt_ids.len())
                    .collect()
            })
            .unwrap_or_default();
        // Each entry is `(token_pos, pin_to_disk)`:
        // - Pinned (`true`): first `<|im_end|>` (system+tools) and second `<|im_end|>` (workspace context)
        //   (skipping 4096-token intermediate disk flushes avoids 2.9 GB of redundant disk writes & RAM eviction!)
        // - Rolling (`false`): final `<|im_end|>` before `<|im_start|>assistant\n<think>...` so EVERY
        //   multi-turn `prime-agent` follow-up (across off/low/high/xhigh & tool loops) hits 100% of prior turns!
        let mut checkpoint_positions: Vec<(usize, bool)> = Vec::new();
        if let Some(&sys_end) = im_end_positions.first() {
            if sys_end > start_pos {
                checkpoint_positions.push((sys_end, true));
            }
            if let Some(&second_end) = im_end_positions.get(1) {
                if second_end >= sys_end + 256 && second_end > start_pos {
                    checkpoint_positions.push((second_end, true));
                }
            }
        }
        let mut saved_last_im_end = false;
        if let Some(&last_im_end) = im_end_positions.last() {
            if last_im_end > start_pos
                && last_im_end < prompt_ids.len()
                && !checkpoint_positions.iter().any(|&(p, _)| p == last_im_end)
            {
                checkpoint_positions.push((last_im_end, false));
            }
        }
        let mut next_cp_idx = 0usize;
        let t0 = Instant::now();

        // Prefill uncached prompt tokens in 512-token GPU batches (hardware simdgroup_float8x8 + FlashAttention-2!)
        let mut pos = start_pos;
        while pos < prompt_ids.len() {
            let remaining = prompt_ids.len() - pos;
            let mut chunk_len = remaining.min(MAX_PREFILL_CHUNK);
            if let Some(&(cp, _)) = checkpoint_positions.get(next_cp_idx) {
                if pos < cp && pos + chunk_len > cp {
                    chunk_len = cp - pos;
                }
            }
            let need_logits = pos + chunk_len == prompt_ids.len();
            let logits_opt = {
                let RuntimeState {
                    ref scratch,
                    ref prefill,
                    ref gdn_states,
                    ref mut gpu_kv_states,
                    ..
                } = *rt;
                if chunk_len == 1 {
                    self.step_token_gpu(
                        prompt_ids[pos] as usize,
                        pos,
                        need_logits,
                        mode,
                        scratch,
                        &mut ple_state,
                        gdn_states,
                        gpu_kv_states,
                        &mut attn_caches,
                    )?
                } else {
                    self.prefill_chunk_gpu(
                        &prompt_ids[pos..pos + chunk_len],
                        pos,
                        need_logits,
                        mode,
                        scratch,
                        prefill,
                        &mut ple_state,
                        gdn_states,
                        gpu_kv_states,
                        &mut attn_caches,
                    )?
                }
            };
            if let Some(logits) = logits_opt {
                last_logits = Some(logits);
            }
            pos += chunk_len;
            if let Some(&(cp_pos, pin_to_disk)) = checkpoint_positions.get(next_cp_idx) {
                if cp_pos == pos {
                    next_cp_idx += 1;
                    let mut gdn_snapshots = HashMap::with_capacity(rt.gdn_states.len());
                    for (&k, gs) in &rt.gdn_states {
                        gdn_snapshots.insert(k, gs.snapshot());
                    }
                    let cp_entry = PrefixCacheEntry {
                        prompt_ids: prompt_ids[..pos].to_vec(),
                        mode,
                        ple_state: ple_state.clone(),
                        gdn_snapshots,
                        attn_caches: attn_caches.clone(),
                        first_logits: Vec::new(),
                    };
                    if pin_to_disk {
                        // Stream-flush pinned system/workspace checkpoint directly to mmap disk cache (0 MB heap!)
                        self.pin_sys_prefix_entry(&mut rt, cp_entry);
                    } else {
                        // Rolling multi-turn checkpoint at final `<|im_end|>` (persisted to disk with F_NOCACHE!)
                        self.save_rolling_prefix_entry(&mut rt, cp_entry);
                        saved_last_im_end = true;
                    }
                }
            }
            if !on_progress(pos, prompt_ids.len()) {
                return Err("client disconnected during prefill".to_string());
            }
        }

        // Snapshot full prompt only for raw non-chat prompts without a `last_im_end` boundary
        if !saved_last_im_end && prompt_ids.len() >= 2 {
            if let Some(logits_0) = last_logits.as_ref() {
                let mut gdn_snapshots = HashMap::with_capacity(rt.gdn_states.len());
                for (&k, gs) in &rt.gdn_states {
                    gdn_snapshots.insert(k, gs.snapshot());
                }
                let entry = PrefixCacheEntry {
                    prompt_ids: prompt_ids.to_vec(),
                    mode,
                    ple_state: ple_state.clone(),
                    gdn_snapshots,
                    attn_caches: attn_caches.clone(),
                    first_logits: logits_0.clone(),
                };
                rt.prefix_caches
                    .retain(|c| !(c.mode == mode && c.prompt_ids == entry.prompt_ids));
                rt.prefix_caches.push(entry);
                while rt.prefix_caches.len() > 2 {
                    rt.prefix_caches.remove(0);
                }
            }
        }

        let mut rng = Rng::seed_from_u64(sampling.seed);
        let mut recent: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
        recent.extend_from_slice(prompt_ids);
        let mut processed_ids: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
        processed_ids.extend_from_slice(prompt_ids);
        let mut next_tok = sample_next_token(
            last_logits.as_deref().ok_or("missing prefill logits")?,
            &recent,
            sampling,
            &mut rng,
        );

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut full_text = String::with_capacity(max_new_tokens.min(4096) * 4);
        let has_stop_sequences = sampling.stop_sequences.iter().any(|s| !s.is_empty());
        // O(1) incremental sliding-window detokenization (eliminates O(N^2) decode on long thinking runs!)
        let mut dec_anchor = 0usize;
        let mut dec_emitted = 0usize;

        let greedy =
            sampling.temperature <= 0.0 && (sampling.repetition_penalty - 1.0).abs() < 1e-6;
        let spec_k: usize = if greedy { self.spec_k() } else { 0 };

        let mut cur_pos = prompt_ids.len();
        let mut pending_emit: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        while generated.len() < max_new_tokens {
            if next_tok == self.eos_token_id || Some(next_tok) == self.im_end_id {
                break;
            }
            generated.push(next_tok);
            recent.push(next_tok);

            let chunk = self
                .tokenizer
                .decode(&generated[dec_anchor..], false)
                .map_err(|e| format!("decode: {e}"))?;
            if chunk.len() > dec_emitted && !chunk.ends_with('\u{FFFD}') {
                let delta = &chunk[dec_emitted..];
                full_text.push_str(delta);
                dec_emitted = chunk.len();
                if !delta.is_empty() && !on_token(delta) {
                    break;
                }
                if generated.len() - dec_anchor >= 16 {
                    dec_anchor = generated.len() - 2;
                    dec_emitted = self
                        .tokenizer
                        .decode(&generated[dec_anchor..], false)
                        .map_err(|e| format!("decode: {e}"))?
                        .len();
                }
            }

            // Check stop sequences (skip loop entirely when none configured)
            let mut hit_stop = false;
            if has_stop_sequences {
                for stop in &sampling.stop_sequences {
                    if !stop.is_empty() && full_text.ends_with(stop.as_str()) {
                        let keep = full_text.len() - stop.len();
                        full_text.truncate(keep);
                        hit_stop = true;
                        break;
                    }
                }
            }
            if hit_stop || generated.len() >= max_new_tokens {
                break;
            }

            if let Some(queued) = pending_emit.pop_front() {
                next_tok = queued;
                continue;
            }

            let remaining = max_new_tokens - generated.len();
            let draft = if spec_k >= 2 && remaining >= 2 {
                prompt_lookup_draft(
                    &recent,
                    spec_k.min(remaining - 1),
                    self.eos_token_id,
                    self.im_end_id,
                )
            } else {
                Vec::new()
            };

            if draft.len() >= 2 {
                // Lossless Prompt-Lookup Speculative Verification: verify `[next_tok, draft...]`
                // in ONE batched Metal GPU pass (amortizing 35B MoE & trunk DRAM reads across 1+K tokens!).
                let mut verify_ids = Vec::with_capacity(1 + draft.len());
                verify_ids.push(next_tok);
                verify_ids.extend_from_slice(&draft);

                let ple_snap = ple_state.clone();
                let mut gdn_snaps = HashMap::with_capacity(rt.gdn_states.len());
                for (&k, gs) in &rt.gdn_states {
                    gdn_snaps.insert(k, gs.snapshot());
                }
                let mut attn_snap = attn_caches.clone();
                // Preserve exact pre-verify KV lengths so non-compressed rollback does ZERO GPU re-upload!
                let pre_kv_lens: HashMap<(usize, usize), usize> =
                    attn_caches.iter().map(|(&k, c)| (k, c.len())).collect();

                let RuntimeState {
                    ref scratch,
                    ref prefill,
                    ref gdn_states,
                    ref mut gpu_kv_states,
                    ..
                } = *rt;
                let preds = self.verify_spec_batch_argmax_gpu(
                    &verify_ids,
                    cur_pos,
                    mode,
                    scratch,
                    prefill,
                    &mut ple_state,
                    gdn_states,
                    gpu_kv_states,
                    &mut attn_caches,
                )?;

                let mut accepted = 0usize;
                while accepted < draft.len() && preds[accepted] == draft[accepted] {
                    accepted += 1;
                }

                if accepted == draft.len() {
                    // Full accept: ZERO rollback! Keep live GPU GDN/KV/PLE state directly!
                    processed_ids.extend_from_slice(&verify_ids);
                    cur_pos += verify_ids.len();
                } else {
                    // Partial/zero accept: restore exact state and advance ONLY the accepted prefix!
                    ple_state = ple_snap;
                    for (&k, (conv, s)) in &gdn_snaps {
                        if let Some(gs) = gdn_states.get(&k) {
                            gs.restore(conv, s);
                        }
                    }
                    // If no H3 compression rewrote [0..pre_len), GPU KV [0..pre_len) is still untouched!
                    for (&k, c) in &mut attn_snap {
                        let pre_len = pre_kv_lens.get(&k).copied().unwrap_or(0);
                        let post_dirty =
                            attn_caches.get(&k).map(|pc| pc.gpu_dirty_from).unwrap_or(0);
                        if post_dirty >= pre_len {
                            c.gpu_dirty_from = pre_len;
                        }
                    }
                    attn_caches = attn_snap;
                    let keep_ids = &verify_ids[..1 + accepted];
                    if keep_ids.len() == 1 {
                        self.step_token_gpu_into_scratch(
                            keep_ids[0] as usize,
                            cur_pos,
                            false,
                            mode,
                            scratch,
                            &mut ple_state,
                            gdn_states,
                            gpu_kv_states,
                            &mut attn_caches,
                        )?;
                    } else {
                        self.prefill_chunk_gpu(
                            keep_ids,
                            cur_pos,
                            false,
                            mode,
                            scratch,
                            prefill,
                            &mut ple_state,
                            gdn_states,
                            gpu_kv_states,
                            &mut attn_caches,
                        )?;
                    }
                    processed_ids.extend_from_slice(keep_ids);
                    cur_pos += keep_ids.len();
                }

                for &d_tok in &draft[..accepted] {
                    pending_emit.push_back(d_tok);
                }
                pending_emit.push_back(preds[accepted]);
                next_tok = pending_emit.pop_front().unwrap();
                continue;
            }

            let RuntimeState {
                ref scratch,
                ref gdn_states,
                ref mut gpu_kv_states,
                ..
            } = *rt;
            self.step_token_gpu_into_scratch(
                next_tok as usize,
                cur_pos,
                true,
                mode,
                scratch,
                &mut ple_state,
                gdn_states,
                gpu_kv_states,
                &mut attn_caches,
            )?;
            processed_ids.push(next_tok);
            cur_pos += 1;
            // Zero-copy slice directly into Apple Silicon unified-memory `scratch.logits` (eliminates 1 MB alloc+copy/tok!)
            let logits = MetalGpuContext::buffer_f32_slice(&scratch.logits, VOCAB_SIZE);
            next_tok = sample_next_token(logits, &recent, sampling, &mut rng);
        }

        // Save post-generation state (`processed_ids`) so multi-turn follow-ups skip re-prefilling our own reply!
        if processed_ids.len() > prompt_ids.len() + 3 {
            let mut gdn_snapshots = HashMap::with_capacity(rt.gdn_states.len());
            for (&k, gs) in &rt.gdn_states {
                gdn_snapshots.insert(k, gs.snapshot());
            }
            let post_entry = PrefixCacheEntry {
                prompt_ids: processed_ids,
                mode,
                ple_state,
                gdn_snapshots,
                attn_caches: attn_caches.clone(),
                first_logits: Vec::new(),
            };
            self.save_rolling_prefix_entry(&mut rt, post_entry);
        }

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut kv_stats = KvStats::default();
        for c in attn_caches.values() {
            kv_stats.current_elements_stored += c.current_elements();
            kv_stats.peak_elements_stored += c.peak_elements;
            kv_stats.cumulative_elements_read += c.cumulative_reads;
            kv_stats.total_steps = kv_stats.total_steps.max(c.steps);
        }

        Ok(GenerationResult {
            text: full_text,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated.len(),
            latency_ms,
            kv_stats,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_token_gpu(
        &self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        mode: ExecutionMode,
        scratch: &GpuScratch,
        ple_state: &mut PleState,
        gdn_states: &HashMap<(usize, usize), GpuGdnState>,
        gpu_kv_states: &mut HashMap<(usize, usize), GpuKvState>,
        attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
    ) -> Result<Option<Vec<f32>>, String> {
        self.step_token_gpu_into_scratch(
            token_id,
            pos,
            compute_logits,
            mode,
            scratch,
            ple_state,
            gdn_states,
            gpu_kv_states,
            attn_caches,
        )?;
        if compute_logits {
            Ok(Some(MetalGpuContext::read_f32(&scratch.logits, VOCAB_SIZE)))
        } else {
            Ok(None)
        }
    }

    /// Runs a single decode token and leaves logits (when `compute_logits` is true) directly in
    /// `scratch.logits` (`StorageModeShared`) with ZERO 1 MB host allocation/copy!
    #[allow(clippy::too_many_arguments)]
    fn step_token_gpu_into_scratch(
        &self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        mode: ExecutionMode,
        scratch: &GpuScratch,
        ple_state: &mut PleState,
        gdn_states: &HashMap<(usize, usize), GpuGdnState>,
        gpu_kv_states: &mut HashMap<(usize, usize), GpuKvState>,
        attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
    ) -> Result<(), String> {
        // 1. Single-row token embedding -> write directly into GPU-resident 4-stream hyper-connection [8192] (ZERO heap alloc!)
        MetalGpuContext::with_buffer_f32_slice_mut(&scratch.stream4, HC_DIM, |s4_dst| {
            read_mlx_8bit_row_into(&self.trunk, self.embed_off, token_id, &mut s4_dst[..HIDDEN]);
            for s in 1..HC_COUNT {
                s4_dst.copy_within(0..HIDDEN, s * HIDDEN);
            }
        });

        // Pre-sync any dirty compressed KV tails & ensure +1 slot capacity BEFORE opening
        // the single zero-flush CommandBuffer so 100% of decode tokens run with ZERO mid-token stalls!
        for (&key, cache) in attn_caches.iter_mut() {
            if let Some(gkv) = gpu_kv_states.get_mut(&key) {
                let len = cache.len();
                if cache.gpu_dirty_from != len || gkv.cap <= len {
                    let cur = cache.sync_to_gpu(&self.gpu, gkv)?;
                    gkv.ensure_capacity(&self.gpu, cur + 1, cur)?;
                }
            }
        }

        let (core_start, core_end, num_passes) = match &self.loop_manifest {
            Some(m) => (m.core_start, m.core_end, m.num_passes),
            None => (NUM_LAYERS, NUM_LAYERS, 1),
        };

        // Persistent active CommandBuffer across pre-core, looped passes, coda, and final lm_head!
        // Only Layer-1 PLE and Full-Attention KV sync flush the encoder; loop_entry, loop_mixer,
        // anchor/prev_exit copies, and all consecutive GDN layers stay 100% GPU-resident.
        let mut active: Option<(
            candle_metal_kernels::metal::CommandBuffer,
            ComputeCommandEncoder,
        )> = None;

        let flush = |active: &mut Option<(
            candle_metal_kernels::metal::CommandBuffer,
            ComputeCommandEncoder,
        )>| {
            if let Some((cmd, enc)) = active.take() {
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            }
        };

        let ensure_active = |active: &mut Option<(
            candle_metal_kernels::metal::CommandBuffer,
            ComputeCommandEncoder,
        )>|
         -> Result<(), String> {
            if active.is_none() {
                let cmd = self.gpu.new_command_buffer()?;
                let enc = cmd.compute_command_encoder_no_fence();
                *active = Some((cmd, enc));
            }
            Ok(())
        };

        // Track Full-Attention layers updated on GPU without mid-token flush so we sync 2 KB
        // back into CPU `FullAttnCache` once after the end-of-token CommandBuffer completes (zero heap alloc!).
        let mut deferred_kv_sync = [(0usize, 0usize, 0usize); 32];
        let mut deferred_kv_len = 0usize;

        // Helper to run a range of layers reusing `active` CommandBuffer
        let mut run_range = |pass: usize,
                             range: std::ops::Range<usize>,
                             ple_state: &mut PleState,
                             attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
                             deferred_kv_sync: &mut [(usize, usize, usize); 32],
                             deferred_kv_len: &mut usize,
                             active: &mut Option<(
            candle_metal_kernels::metal::CommandBuffer,
            ComputeCommandEncoder,
        )>|
         -> Result<(), String> {
            for l in range {
                // Pre-layer hooks: Layer 1 PLE (CPU gather + GPU proj) or pass>0 GPU loop mixer (zero flush!)
                if pass == 0 && l == 1 {
                    if let Some(ref ple) = self.ple_store {
                        flush(active);
                        let mut s4 = MetalGpuContext::read_f32(&scratch.stream4, HC_DIM);
                        self.run_ple_step_gpu(ple, token_id as u32, ple_state, scratch, &mut s4)?;
                        MetalGpuContext::write_f32(&scratch.stream4, &s4);
                    }
                }
                if pass > 0 {
                    if let (Some(_), Some(ref lm)) = (&self.loop_shard, &self.loop_manifest) {
                        if lm.mixer_layers.contains(&l) {
                            ensure_active(active)?;
                            let (_, ref enc) = active.as_ref().unwrap();
                            self.encode_loop_mixer_gpu(
                                enc,
                                l,
                                pass,
                                &scratch.stream4,
                                &scratch.loop_prev_exit,
                                &scratch.hc_normed,
                                &scratch.hc_down,
                                &scratch.qkv,
                                1,
                            )?;
                        }
                    }
                }

                let layer = &self.layers[l];
                match layer.attn {
                    AttnOff::Gdn {
                        qkv,
                        z,
                        a,
                        b,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    } => {
                        ensure_active(active)?;
                        let (_, ref enc) = active.as_ref().unwrap();
                        let gs = gdn_states.get(&(pass, l)).unwrap();
                        self.encode_hc_read_gpu(enc, layer.hc_attn, scratch);
                        self.encode_gdn_core_gpu(
                            enc, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, out_proj, gs,
                            scratch,
                        );
                        self.encode_moe_block_gpu(enc, l, layer, scratch);
                    }
                    AttnOff::Full {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                    } => {
                        ensure_active(active)?;
                        {
                            let (_, ref enc) = active.as_ref().unwrap();
                            // Concurrent Wave 1: fused triple q+k+v prerot (1 x_in read instead of 3!)
                            self.encode_hc_read_gpu(enc, layer.hc_attn, scratch);
                            self.gpu.encode_stq_spec1_prerot_triple(
                                enc,
                                &scratch.x_in,
                                0,
                                &self.trunk_stq.buf,
                                q_proj.suh,
                                k_proj.suh,
                                v_proj.suh,
                                &scratch.sc,
                                &scratch.sc2,
                                &scratch.sc3,
                                HIDDEN,
                            );
                            // Concurrent Wave 2: fused triple q+k+v matmul in 1 GPU wave (-10 dispatches/tok)!
                            let ks_qkv = self.gpu.encode_stq_spec1_matmul_triple(
                                enc,
                                &scratch.sc,
                                &self.trunk_stq.buf,
                                q_proj.trellis,
                                &scratch.partials,
                                8192,
                                q_proj.n,
                                &scratch.sc2,
                                k_proj.trellis,
                                &scratch.partials2,
                                512,
                                k_proj.n,
                                &scratch.sc3,
                                v_proj.trellis,
                                &scratch.partials3,
                                512,
                                v_proj.n,
                                HIDDEN,
                            );
                            let (ks_q, ks_k, ks_v) = (ks_qkv, ks_qkv, ks_qkv);
                            // Concurrent Wave 3: fused triple q+k+v finish in 1 dispatch (-20 dispatches/tok)!
                            self.gpu.encode_stq_spec1_finish_triple(
                                enc,
                                &scratch.partials,
                                &self.trunk_stq.buf,
                                q_proj.svh,
                                &scratch.qkv,
                                8192,
                                ks_q,
                                &scratch.partials2,
                                k_proj.svh,
                                &scratch.k_512,
                                512,
                                ks_k,
                                &scratch.partials3,
                                v_proj.svh,
                                &scratch.v_512,
                                512,
                                ks_v,
                            );
                        }
                        let cache = attn_caches.get_mut(&(pass, l)).unwrap();
                        let gkv = gpu_kv_states.get_mut(&(pass, l)).unwrap();
                        if cache.gpu_dirty_from == cache.len() && gkv.cap > cache.len() {
                            // ZERO-FLUSH FAST PATH (100% of tokens!): Q/K RMSNorm + partial RoPE + direct GPU KV append +
                            // GQA Split-K FlashDecoding + o_proj + hc_write + MoE ALL in the SAME CommandBuffer!
                            let kv_idx = cache.len();
                            let kv_len = kv_idx + 1;
                            deferred_kv_sync[*deferred_kv_len] = (pass, l, kv_idx);
                            *deferred_kv_len += 1;
                            let (_, ref enc) = active.as_ref().unwrap();
                            self.gpu.encode_full_attn_qkv_rope_append(
                                enc,
                                &scratch.qkv,
                                &scratch.k_512,
                                &scratch.v_512,
                                &self.trunk.buf,
                                q_norm,
                                k_norm,
                                &scratch.z,
                                &scratch.gdn_y,
                                &gkv.k_buf,
                                &gkv.v_buf,
                                &gkv.k_scale,
                                &gkv.v_scale,
                                pos,
                                kv_idx,
                                RMS_EPS,
                                ROPE_THETA,
                                true,
                            );
                            self.gpu.encode_full_attn_decode_gqa_fused_prerot(
                                enc,
                                &scratch.z,
                                &scratch.qkv,
                                &gkv.k_buf,
                                &gkv.v_buf,
                                &gkv.k_scale,
                                &gkv.v_scale,
                                &scratch.partials,
                                &scratch.v_512,
                                &scratch.k_512,
                                &self.trunk_stq.buf,
                                o_proj.suh,
                                &scratch.sc,
                                kv_len,
                                1.0 / (FULL_HEAD_DIM as f32).sqrt(),
                            );
                            let ks_o = self.gpu.encode_stq_spec1_matmul_only(
                                enc,
                                &scratch.sc,
                                &self.trunk_stq.buf,
                                o_proj.trellis,
                                &self.trunk_stq.buf,
                                o_proj.svh,
                                &scratch.out_2048,
                                0,
                                Some((&scratch.partials, 0)),
                                4096,
                                HIDDEN,
                                o_proj.n,
                                1,
                            );
                            self.gpu.encode_stq_finish_hc_write(
                                enc,
                                &scratch.partials,
                                &self.trunk_stq.buf,
                                o_proj.svh,
                                &scratch.stream4,
                                &scratch.hc_inj,
                                ks_o,
                            );
                            self.encode_moe_block_gpu(enc, l, layer, scratch);
                        } else {
                            // Slow path (compression boundary or GPU buffer resize): flush & sync once
                            flush(active);
                            let kv_len = self.prepare_single_full_attn_kv_gpu(
                                q_norm, k_norm, pos, mode, cache, gkv, scratch,
                            )?;

                            let cmd = self.gpu.new_command_buffer()?;
                            let enc = cmd.compute_command_encoder_no_fence();
                            self.gpu.encode_full_attn_decode_gqa(
                                &enc,
                                &scratch.z,
                                &scratch.gdn_y,
                                &gkv.k_buf,
                                &gkv.v_buf,
                                &gkv.k_scale,
                                &gkv.v_scale,
                                &scratch.partials,
                                &scratch.v_512,
                                &scratch.k_512,
                                &scratch.x_in,
                                kv_len,
                                1.0 / (FULL_HEAD_DIM as f32).sqrt(),
                            );
                            let pbuf = Some((&scratch.partials, 0usize));
                            self.gpu.encode_stq_spec1(
                                &enc,
                                &scratch.x_in,
                                0,
                                &scratch.sc,
                                &self.trunk_stq.buf,
                                o_proj.trellis,
                                &self.trunk_stq.buf,
                                o_proj.suh,
                                &self.trunk_stq.buf,
                                o_proj.svh,
                                &scratch.out_2048,
                                0,
                                pbuf,
                                4096,
                                HIDDEN,
                                o_proj.n,
                                1,
                            );
                            self.gpu.encode_hc_write(
                                &enc,
                                &scratch.stream4,
                                &scratch.out_2048,
                                &scratch.hc_inj,
                            );
                            self.encode_moe_block_gpu(&enc, l, layer, scratch);
                            *active = Some((cmd, enc));
                        }
                    }
                }
            }
            Ok(())
        };

        // Pre-core layers: 0..core_start
        run_range(
            0,
            0..core_start.min(NUM_LAYERS),
            ple_state,
            attn_caches,
            &mut deferred_kv_sync,
            &mut deferred_kv_len,
            &mut active,
        )?;

        // Looped core: core_start..core_end (3 passes for default_t3) — 100% GPU-resident!
        if core_start < core_end {
            ensure_active(&mut active)?;
            self.gpu.encode_copy_f32(
                &active.as_ref().unwrap().1,
                &scratch.stream4,
                &scratch.loop_anchor,
                HC_DIM,
            );
            for pass in 0..num_passes {
                if pass > 0 && self.loop_shard.is_some() {
                    ensure_active(&mut active)?;
                    self.encode_loop_entry_gpu(
                        &active.as_ref().unwrap().1,
                        pass,
                        &scratch.loop_prev_exit,
                        &scratch.loop_anchor,
                        &scratch.hc_normed,
                        &scratch.exp_sc,
                        &scratch.hc_down,
                        &scratch.qkv,
                        &scratch.stream4,
                        1,
                    )?;
                }
                run_range(
                    pass,
                    core_start..core_end,
                    ple_state,
                    attn_caches,
                    &mut deferred_kv_sync,
                    &mut deferred_kv_len,
                    &mut active,
                )?;
                if pass + 1 < num_passes {
                    ensure_active(&mut active)?;
                    self.gpu.encode_copy_f32(
                        &active.as_ref().unwrap().1,
                        &scratch.stream4,
                        &scratch.loop_prev_exit,
                        HC_DIM,
                    );
                }
            }
        }

        // Coda layers: core_end..NUM_LAYERS
        run_range(
            0,
            core_end..NUM_LAYERS,
            ple_state,
            attn_caches,
            &mut deferred_kv_sync,
            &mut deferred_kv_len,
            &mut active,
        )?;

        let sync_deferred =
            |deferred: &[(usize, usize, usize)],
             attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
             gpu_kv_states: &HashMap<(usize, usize), GpuKvState>| {
                let mut k_buf = [0.0f32; 512];
                let mut v_buf = [0.0f32; 512];
                for &(pass, l, kv_idx) in deferred {
                    let gkv = gpu_kv_states.get(&(pass, l)).unwrap();
                    let cache = attn_caches.get_mut(&(pass, l)).unwrap();
                    MetalGpuContext::read_kv_f32_from_i8_into(
                        &gkv.k_buf,
                        &gkv.k_scale,
                        kv_idx,
                        &mut k_buf,
                    );
                    MetalGpuContext::read_kv_f32_from_i8_into(
                        &gkv.v_buf,
                        &gkv.v_scale,
                        kv_idx,
                        &mut v_buf,
                    );
                    let compressed = cache.append(&k_buf, &v_buf, mode);
                    if !compressed {
                        cache.gpu_dirty_from = cache.len();
                    }
                }
            };

        if !compute_logits {
            flush(&mut active);
            sync_deferred(
                &deferred_kv_sync[..deferred_kv_len],
                attn_caches,
                gpu_kv_states,
            );
            return Ok(());
        }

        // Chain final hyper-connection collapse + Metal GPU STQ lm_head [2048 -> 248320] into active encoder!
        ensure_active(&mut active)?;
        {
            let (_, ref enc) = active.as_ref().unwrap();
            self.encode_hc_read_gpu(enc, self.final_hc, scratch);
            self.gpu.encode_stq_spec1(
                enc,
                &scratch.x_in,
                0,
                &scratch.sc,
                &self.trunk_stq.buf,
                self.lm_head.trellis,
                &self.trunk_stq.buf,
                self.lm_head.suh,
                &self.trunk_stq.buf,
                self.lm_head.svh,
                &scratch.logits,
                0,
                None,
                HIDDEN,
                VOCAB_SIZE,
                self.lm_head.n,
                1,
            );
        }
        flush(&mut active);
        sync_deferred(
            &deferred_kv_sync[..deferred_kv_len],
            attn_caches,
            gpu_kv_states,
        );

        Ok(())
    }

    fn encode_hc_read_gpu(&self, enc: &ComputeCommandEncoder, hc: HcOff, scratch: &GpuScratch) {
        self.gpu.encode_hc_read(
            enc,
            &scratch.stream4,
            &self.trunk.buf,
            hc.norm,
            hc.down.weight,
            hc.down.scales,
            hc.down.biases,
            hc.up.weight,
            hc.up.scales,
            hc.up.biases,
            hc.inject,
            &scratch.hc_normed,
            &scratch.hc_down,
            &scratch.hc_up,
            &scratch.hc_inj_raw,
            &scratch.x_in,
            &scratch.hc_inj,
            RMS_EPS,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_core_gpu(
        &self,
        enc: &ComputeCommandEncoder,
        qkv: StqOff,
        z: StqOff,
        a: Mlx8Off,
        b: Mlx8Off,
        conv_w: usize,
        a_log: usize,
        dt_bias: usize,
        norm_w: usize,
        out_proj: StqOff,
        gs: &GpuGdnState,
        scratch: &GpuScratch,
    ) {
        // Concurrent Wave 1: fused dual qkv+z prerot + a + b ALL in parallel!
        self.gpu.encode_stq_spec1_prerot_dual(
            enc,
            &scratch.x_in,
            0,
            &self.trunk_stq.buf,
            qkv.suh,
            z.suh,
            &scratch.sc,
            &scratch.sc2,
            HIDDEN,
        );
        self.gpu.encode_mlx_8bit_gdn_ab(
            enc,
            &scratch.x_in,
            &self.trunk.buf,
            a.weight,
            a.scales,
            a.biases,
            b.weight,
            b.scales,
            b.biases,
            &scratch.a,
            &scratch.b,
            HIDDEN,
        );
        // Concurrent Wave 2: fused dual qkv+z matmul in 1 dispatch (-30 dispatches/tok)!
        let ks_qkvz = self.gpu.encode_stq_spec1_matmul_dual(
            enc,
            &scratch.sc,
            &self.trunk_stq.buf,
            qkv.trellis,
            &scratch.partials,
            GDN_CONV_DIM,
            qkv.n,
            &scratch.sc2,
            z.trellis,
            &scratch.partials2,
            4096,
            z.n,
            HIDDEN,
            None,
        );
        let (ks_qkv, ks_z) = (ks_qkvz, ks_qkvz);
        // Concurrent Wave 3: fused dual qkv+z finish in 1 dispatch (-30 dispatches/tok)!
        self.gpu.encode_stq_spec1_finish_dual(
            enc,
            &scratch.partials,
            &self.trunk_stq.buf,
            qkv.svh,
            &scratch.qkv,
            GDN_CONV_DIM,
            ks_qkv,
            &scratch.partials2,
            z.svh,
            &scratch.z,
            4096,
            ks_z,
        );
        self.gpu.encode_gdn_step_fused_prerot(
            enc,
            &scratch.qkv,
            &scratch.z,
            &scratch.a,
            &scratch.b,
            &self.trunk.buf,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            &gs.conv_buf,
            &gs.state_s,
            &scratch.gdn_y,
            &self.trunk_stq.buf,
            out_proj.suh,
            &scratch.sc,
            RMS_EPS,
        );
        let ks_out = self.gpu.encode_stq_spec1_matmul_only(
            enc,
            &scratch.sc,
            &self.trunk_stq.buf,
            out_proj.trellis,
            &self.trunk_stq.buf,
            out_proj.svh,
            &scratch.out_2048,
            0,
            Some((&scratch.partials, 0)),
            4096,
            HIDDEN,
            out_proj.n,
            1,
        );
        self.gpu.encode_stq_finish_hc_write(
            enc,
            &scratch.partials,
            &self.trunk_stq.buf,
            out_proj.svh,
            &scratch.stream4,
            &scratch.hc_inj,
            ks_out,
        );
    }

    /// Prepares single-token `q` (RMSNorm + partial RoPE -> `scratch.z`), `gate` (`scratch.gdn_y`),
    /// appends `(k, v)` to flat `FullAttnCache`, and incrementally syncs ONLY dirty KV slots
    /// (2 KB on normal steps!) into persistent Metal GPU `gkv` — ZERO CPU attention!
    #[allow(clippy::too_many_arguments)]
    fn prepare_single_full_attn_kv_gpu(
        &self,
        q_norm_off: usize,
        k_norm_off: usize,
        pos: usize,
        mode: ExecutionMode,
        cache: &mut FullAttnCache,
        gkv: &mut GpuKvState,
        scratch: &GpuScratch,
    ) -> Result<usize, String> {
        let q_and_gate = MetalGpuContext::read_f32(&scratch.qkv, 8192);
        let mut k = MetalGpuContext::read_f32(&scratch.k_512, 512);
        let v = MetalGpuContext::read_f32(&scratch.v_512, 512);
        let q_norm_w = self.trunk.read_bf16_vec(q_norm_off, FULL_HEAD_DIM);
        let k_norm_w = self.trunk.read_bf16_vec(k_norm_off, FULL_HEAD_DIM);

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

        cache.append(&k, &v, mode);
        let kv_len = cache.sync_to_gpu(&self.gpu, gkv)?;
        MetalGpuContext::write_f32(&scratch.z, &q);
        MetalGpuContext::write_f32(&scratch.gdn_y, &gate);
        Ok(kv_len)
    }

    fn encode_moe_block_gpu(
        &self,
        enc: &ComputeCommandEncoder,
        layer_idx: usize,
        layer: &LayerOff,
        scratch: &GpuScratch,
    ) {
        self.encode_hc_read_gpu(enc, layer.hc_mlp, scratch);
        let ak = self.active_top_k();
        let exp_raw = &self.expert_shards[layer_idx].buf;
        let exp_tbl = &self.expert_tables[layer_idx];

        // Concurrent Wave 1: fused (router_w + sh_gate_w) + fused dual (sh_gate + sh_up prerot)!
        self.gpu.encode_bf16_router_and_shgate(
            enc,
            &scratch.x_in,
            &self.trunk.buf,
            layer.router_w,
            layer.sh_gate_w,
            &scratch.router_256,
            &scratch.sh_gate_1,
            HIDDEN,
        );
        self.gpu.encode_stq_spec1_prerot_dual(
            enc,
            &scratch.x_in,
            0,
            &self.trunk_stq.buf,
            layer.sh_gate.suh,
            layer.sh_up.suh,
            &scratch.sc,
            &scratch.sc2,
            HIDDEN,
        );

        // Concurrent Wave 2: router_topk8 + sh_gate_matmul + sh_up_matmul ALL in parallel!
        self.gpu.encode_router_topk8(
            enc,
            &scratch.router_256,
            &scratch.top_ids,
            &scratch.top_weights,
            ak,
        );
        let ks_shgu = self.gpu.encode_stq_spec1_matmul_dual(
            enc,
            &scratch.sc,
            &self.trunk_stq.buf,
            layer.sh_gate.trellis,
            &scratch.partials,
            EXPERT_INTER,
            layer.sh_gate.n,
            &scratch.sc2,
            layer.sh_up.trellis,
            &scratch.partials2,
            EXPERT_INTER,
            layer.sh_up.n,
            HIDDEN,
            Some(8),
        );
        let (ks_shg, ks_shu) = (ks_shgu, ks_shgu);

        // Concurrent Waves 3..6: interleave sh_expert with moe8_experts (sh_down_finish fused into Wave 7)!
        let ks_shd = self.gpu.encode_moe8_interleaved_with_shared(
            enc,
            &scratch.x_in,
            &self.trunk_stq.buf,
            layer.sh_gate.svh,
            layer.sh_up.svh,
            layer.sh_down.trellis,
            layer.sh_down.suh,
            layer.sh_down.svh,
            layer.sh_down.n,
            ks_shg,
            ks_shu,
            &scratch.sc,
            &scratch.partials,
            &scratch.partials2,
            &scratch.sh_gate,
            &scratch.sh_up,
            &scratch.sh_mid,
            &scratch.sh_out,
            exp_raw,
            exp_tbl,
            &scratch.top_ids,
            &scratch.exp_sc,
            &scratch.exp_partials,
            &scratch.exp_out,
            HIDDEN,
            EXPERT_INTER,
            8,
            8,
            ak,
        );
        self.gpu.encode_moe8_finish_down_accum_hc_write(
            enc,
            &scratch.stream4,
            &scratch.exp_partials,
            exp_raw,
            exp_tbl,
            &scratch.top_ids,
            &scratch.top_weights,
            &scratch.partials,
            &self.trunk_stq.buf,
            layer.sh_down.svh,
            &scratch.sh_gate_1,
            &scratch.hc_inj,
            ks_shd,
            8,
            ak,
        );
    }

    /// Batched GPU prompt prefill for `M = token_ids.len()` (`2 <= M <= MAX_PREFILL_CHUNK`).
    /// Shares every 16x16 STQ weight tile across up to 16 tokens in registers (16x less dense
    /// weight bandwidth) and buckets Switch-MoE tokens by expert ID so each active expert is
    /// read once per chunk instead of once per token.
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk_gpu(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
        mode: ExecutionMode,
        scratch: &GpuScratch,
        pf: &PrefillScratch,
        ple_state: &mut PleState,
        gdn_states: &HashMap<(usize, usize), GpuGdnState>,
        gpu_kv_states: &mut HashMap<(usize, usize), GpuKvState>,
        attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
    ) -> Result<Option<Vec<f32>>, String> {
        let m = token_ids.len();
        debug_assert!(m > 0 && m <= MAX_PREFILL_CHUNK);

        // 1. Embed all M tokens into GPU-resident 4-stream hyper-connection [M, 8192]
        let mut stream4_init = vec![0.0f32; m * HC_DIM];
        for (t, &tok) in token_ids.iter().enumerate() {
            let emb = read_mlx_8bit_row_fast(&self.trunk, self.embed_off, tok as usize, HIDDEN);
            let base = t * HC_DIM;
            for s in 0..HC_COUNT {
                stream4_init[base + s * HIDDEN..base + (s + 1) * HIDDEN].copy_from_slice(&emb);
            }
        }
        MetalGpuContext::write_f32(&pf.stream4, &stream4_init);

        let (core_start, core_end, num_passes) = match &self.loop_manifest {
            Some(lm) => (lm.core_start, lm.core_end, lm.num_passes),
            None => (NUM_LAYERS, NUM_LAYERS, 1),
        };

        let prof = std::env::var_os("OPENPHOTON_PROFILE").is_some();
        let mut t_ple = 0.0f64;
        let mut t_loop_mix = 0.0f64;
        let mut t_loop_ent = 0.0f64;
        let mut t_gdn = 0.0f64;
        let mut t_full = 0.0f64;
        let mut t_moe_gpu = 0.0f64;
        let mut t_moe_cpu = 0.0f64;

        let mut run_range = |pass: usize,
                             range: std::ops::Range<usize>,
                             ple_state: &mut PleState,
                             attn_caches: &mut HashMap<(usize, usize), FullAttnCache>|
         -> Result<(), String> {
            for l in range {
                // Pre-layer hooks: Layer 1 PLE (pass 0) or pass > 0 GPU loop mixer
                if pass == 0 && l == 1 {
                    if let Some(ref ple) = self.ple_store {
                        let tp = Instant::now();
                        let mut s4_all = MetalGpuContext::read_f32(&pf.stream4, m * HC_DIM);
                        self.run_ple_batch_gpu(ple, token_ids, ple_state, pf, &mut s4_all)?;
                        MetalGpuContext::write_f32(&pf.stream4, &s4_all);
                        t_ple += tp.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                if pass > 0 {
                    if let (Some(_), Some(ref lm)) = (&self.loop_shard, &self.loop_manifest) {
                        if lm.mixer_layers.contains(&l) {
                            let tp = Instant::now();
                            let cmd = self.gpu.new_command_buffer()?;
                            let enc = cmd.compute_command_encoder_no_fence();
                            self.encode_loop_mixer_gpu(
                                &enc,
                                l,
                                pass,
                                &pf.stream4,
                                &pf.loop_prev_exit,
                                &pf.hc_normed,
                                &pf.hc_down,
                                &pf.qkv,
                                m,
                            )?;
                            enc.end_encoding();
                            cmd.commit();
                            cmd.wait_until_completed();
                            t_loop_mix += tp.elapsed().as_secs_f64() * 1000.0;
                        }
                    }
                }

                let layer = &self.layers[l];
                match layer.attn {
                    AttnOff::Gdn {
                        qkv,
                        z,
                        a,
                        b,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    } => {
                        let tp = Instant::now();
                        let gs = gdn_states.get(&(pass, l)).unwrap();
                        let cmd = self.gpu.new_command_buffer()?;
                        let enc = cmd.compute_command_encoder_no_fence();
                        self.encode_hc_read_batch_gpu(&enc, layer.hc_attn, pf, m);
                        self.encode_gdn_core_batch_gpu(
                            &enc, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, out_proj, gs, pf, m,
                        );
                        self.gpu.encode_hc_write_batch(
                            &enc,
                            &pf.stream4,
                            &pf.out_2048,
                            &pf.hc_inj,
                            m,
                        );
                        self.encode_moe_shared_batch_gpu(&enc, layer, pf, m);
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();
                        t_gdn += tp.elapsed().as_secs_f64() * 1000.0;
                    }
                    AttnOff::Full {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                    } => {
                        let tp = Instant::now();
                        let cache = attn_caches.get_mut(&(pass, l)).unwrap();
                        let gkv = gpu_kv_states.get_mut(&(pass, l)).unwrap();
                        let base_kv = cache.sync_to_gpu(&self.gpu, gkv)?;
                        gkv.ensure_capacity(&self.gpu, base_kv + m, base_kv)?;

                        // Single zero-stall CommandBuffer: QKV proj -> GPU RMSNorm+RoPE+KV append ->
                        // Hardware simdgroup_float8x8 FlashAttention-2 -> O proj -> HC write -> MoE shared!
                        let cmd = self.gpu.new_command_buffer()?;
                        let enc = cmd.compute_command_encoder_no_fence();
                        self.encode_hc_read_batch_gpu(&enc, layer.hc_attn, pf, m);
                        self.gpu.encode_stq_spec1_prefill(
                            &enc,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            q_proj.trellis,
                            &self.trunk_stq.buf,
                            q_proj.suh,
                            &self.trunk_stq.buf,
                            q_proj.svh,
                            &pf.y_raw,
                            &pf.qkv,
                            HIDDEN,
                            8192,
                            q_proj.n,
                            m,
                        );
                        self.gpu.encode_stq_spec1_prefill(
                            &enc,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            k_proj.trellis,
                            &self.trunk_stq.buf,
                            k_proj.suh,
                            &self.trunk_stq.buf,
                            k_proj.svh,
                            &pf.y_raw,
                            &pf.k_512,
                            HIDDEN,
                            512,
                            k_proj.n,
                            m,
                        );
                        self.gpu.encode_stq_spec1_prefill(
                            &enc,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            v_proj.trellis,
                            &self.trunk_stq.buf,
                            v_proj.suh,
                            &self.trunk_stq.buf,
                            v_proj.svh,
                            &pf.y_raw,
                            &pf.v_512,
                            HIDDEN,
                            512,
                            v_proj.n,
                            m,
                        );
                        self.gpu.encode_full_attn_qkv_rope_batch(
                            &enc,
                            &pf.qkv,
                            &pf.k_512,
                            &pf.v_512,
                            &self.trunk.buf,
                            q_norm,
                            k_norm,
                            &pf.z,
                            &pf.gdn_y,
                            &gkv.k_buf,
                            &gkv.v_buf,
                            &gkv.k_scale,
                            &gkv.v_scale,
                            start_pos,
                            base_kv,
                            m,
                            RMS_EPS,
                            ROPE_THETA,
                        );
                        self.gpu.encode_full_attn_prefill_auto(
                            &enc,
                            &pf.z,
                            &pf.gdn_y,
                            &gkv.k_buf,
                            &gkv.v_buf,
                            &gkv.k_scale,
                            &gkv.v_scale,
                            &pf.attn_part_out,
                            &pf.attn_part_m,
                            &pf.attn_part_l,
                            &pf.x_in,
                            base_kv,
                            m,
                            1.0 / (FULL_HEAD_DIM as f32).sqrt(),
                        );
                        self.gpu.encode_stq_spec1_prefill(
                            &enc,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            o_proj.trellis,
                            &self.trunk_stq.buf,
                            o_proj.suh,
                            &self.trunk_stq.buf,
                            o_proj.svh,
                            &pf.y_raw,
                            &pf.out_2048,
                            4096,
                            HIDDEN,
                            o_proj.n,
                            m,
                        );
                        self.gpu.encode_hc_write_batch(
                            &enc,
                            &pf.stream4,
                            &pf.out_2048,
                            &pf.hc_inj,
                            m,
                        );
                        self.encode_moe_shared_batch_gpu(&enc, layer, pf, m);
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();

                        // Mirror only the M newly appended post-RoPE (k, v) entries into FullAttnCache
                        // so PHOTON H3 compression & MmapSysPrefixCache stay exact.
                        let mut k_new = vec![0.0f32; m * 512];
                        let mut v_new = vec![0.0f32; m * 512];
                        MetalGpuContext::read_kv_f32_from_i8_into(
                            &gkv.k_buf,
                            &gkv.k_scale,
                            base_kv,
                            &mut k_new,
                        );
                        MetalGpuContext::read_kv_f32_from_i8_into(
                            &gkv.v_buf,
                            &gkv.v_scale,
                            base_kv,
                            &mut v_new,
                        );
                        let mut any_compressed = false;
                        for t in 0..m {
                            if cache.append(
                                &k_new[t * 512..(t + 1) * 512],
                                &v_new[t * 512..(t + 1) * 512],
                                mode,
                            ) {
                                any_compressed = true;
                            }
                        }
                        if !any_compressed {
                            cache.gpu_dirty_from = cache.len();
                        }
                        t_full += tp.elapsed().as_secs_f64() * 1000.0;
                    }
                }

                let tp = Instant::now();
                let gpu_ms = self.run_moe_experts_batch_gpu(l, layer, pf, m)?;
                let tot_ms = tp.elapsed().as_secs_f64() * 1000.0;
                t_moe_gpu += gpu_ms;
                t_moe_cpu += tot_ms - gpu_ms;
            }
            Ok(())
        };

        run_range(0, 0..core_start.min(NUM_LAYERS), ple_state, attn_caches)?;

        if core_start < core_end {
            {
                let cmd = self.gpu.new_command_buffer()?;
                let enc = cmd.compute_command_encoder_no_fence();
                self.gpu
                    .encode_copy_f32(&enc, &pf.stream4, &pf.loop_anchor, m * HC_DIM);
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            }
            for pass in 0..num_passes {
                if pass > 0 && self.loop_shard.is_some() {
                    let tp = Instant::now();
                    let cmd = self.gpu.new_command_buffer()?;
                    let enc = cmd.compute_command_encoder_no_fence();
                    self.encode_loop_entry_gpu(
                        &enc,
                        pass,
                        &pf.loop_prev_exit,
                        &pf.loop_anchor,
                        &pf.hc_normed,
                        &pf.exp_x,
                        &pf.hc_down,
                        &pf.qkv,
                        &pf.stream4,
                        m,
                    )?;
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    t_loop_ent += tp.elapsed().as_secs_f64() * 1000.0;
                }
                run_range(pass, core_start..core_end, ple_state, attn_caches)?;
                if pass + 1 < num_passes {
                    let cmd = self.gpu.new_command_buffer()?;
                    let enc = cmd.compute_command_encoder_no_fence();
                    self.gpu
                        .encode_copy_f32(&enc, &pf.stream4, &pf.loop_prev_exit, m * HC_DIM);
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                }
            }
        }

        run_range(0, core_end..NUM_LAYERS, ple_state, attn_caches)?;

        if prof {
            eprintln!(
                "[PROFILE M={m}] ple={t_ple:.1}ms loop_ent={t_loop_ent:.1}ms loop_mix={t_loop_mix:.1}ms gdn+sh={t_gdn:.1}ms full+sh={t_full:.1}ms moe_gpu={t_moe_gpu:.1}ms moe_cpu={t_moe_cpu:.1}ms"
            );
        }

        if !compute_last_logits {
            return Ok(None);
        }

        // Compute final_hc + lm_head on ONLY the last token in the chunk!
        let all_s4 = MetalGpuContext::read_f32(&pf.stream4, m * HC_DIM);
        MetalGpuContext::write_f32(&scratch.stream4, &all_s4[(m - 1) * HC_DIM..m * HC_DIM]);

        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.encode_hc_read_gpu(&enc, self.final_hc, scratch);
        self.gpu.encode_stq_spec1(
            &enc,
            &scratch.x_in,
            0,
            &scratch.sc,
            &self.trunk_stq.buf,
            self.lm_head.trellis,
            &self.trunk_stq.buf,
            self.lm_head.suh,
            &self.trunk_stq.buf,
            self.lm_head.svh,
            &scratch.logits,
            0,
            None,
            HIDDEN,
            VOCAB_SIZE,
            self.lm_head.n,
            1,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        Ok(Some(MetalGpuContext::read_f32(&scratch.logits, VOCAB_SIZE)))
    }

    /// Lossless Prompt-Lookup Speculative Verification: runs `[next_tok, draft_0, ..., draft_{K-1}]`
    /// (`m = 1 + K <= MAX_LM_BATCH`) through the batched Metal GPU trunk and fuses batched
    /// `final_hc + lm_head + 2-stage GPU argmax` in ONE CommandBuffer, returning `m` greedy
    /// predicted next-token IDs.
    #[allow(clippy::too_many_arguments)]
    fn verify_spec_batch_argmax_gpu(
        &self,
        verify_ids: &[u32],
        start_pos: usize,
        mode: ExecutionMode,
        scratch: &GpuScratch,
        pf: &PrefillScratch,
        ple_state: &mut PleState,
        gdn_states: &HashMap<(usize, usize), GpuGdnState>,
        gpu_kv_states: &mut HashMap<(usize, usize), GpuKvState>,
        attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
    ) -> Result<Vec<u32>, String> {
        let m = verify_ids.len();
        debug_assert!(m > 0 && m <= crate::qwen4_gpu::MAX_LM_BATCH);
        self.prefill_chunk_gpu(
            verify_ids,
            start_pos,
            false,
            mode,
            scratch,
            pf,
            ple_state,
            gdn_states,
            gpu_kv_states,
            attn_caches,
        )?;

        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.encode_hc_read_batch_gpu(&enc, self.final_hc, pf, m);
        self.gpu.encode_stq_spec1_prefill(
            &enc,
            &pf.x_in,
            &pf.sc,
            &self.trunk_stq.buf,
            self.lm_head.trellis,
            &self.trunk_stq.buf,
            self.lm_head.suh,
            &self.trunk_stq.buf,
            self.lm_head.svh,
            &pf.lm_logits,
            &pf.lm_logits,
            HIDDEN,
            VOCAB_SIZE,
            self.lm_head.n,
            m,
        );
        self.gpu.encode_argmax_batch_f32(
            &enc,
            &pf.lm_logits,
            &pf.lm_part_vals,
            &pf.lm_part_idxs,
            &pf.lm_out_idxs,
            VOCAB_SIZE,
            m,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        Ok(MetalGpuContext::read_u32_vec(&pf.lm_out_idxs, m))
    }

    /// Runs `[m, 2048]` arbitrary embeddings (either fine token embeddings for teacher extraction
    /// or coarse chunk latents `A^(1)` for derived PHOTON inference) through the 40-layer 3-pass
    /// looped trunk + `final_hc`, returning `[m, 2048]` post-`final_hc` contextual hidden states.
    #[allow(clippy::too_many_arguments)]
    fn run_embeddings_chunk_hidden_gpu(
        &self,
        emb_slice: &[f32],
        ple_tokens: Option<&[u32]>,
        start_pos: usize,
        mode: ExecutionMode,
        scratch: &GpuScratch,
        pf: &PrefillScratch,
        ple_state: &mut PleState,
        gdn_states: &HashMap<(usize, usize), GpuGdnState>,
        gpu_kv_states: &mut HashMap<(usize, usize), GpuKvState>,
        attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
    ) -> Result<Vec<f32>, String> {
        let m = emb_slice.len() / HIDDEN;
        debug_assert!(m > 0 && m <= MAX_PREFILL_CHUNK);

        let (core_start, core_end, num_passes) = match &self.loop_manifest {
            Some(lm) => (lm.core_start, lm.core_end, lm.num_passes),
            None => (NUM_LAYERS, NUM_LAYERS, 1),
        };

        // Fast M=1 decode path (uses K-split + parallel 8-expert MoE, ~91 ms per coarse step!)
        if m == 1 {
            let mut stream4_init = vec![0.0f32; HC_DIM];
            for s in 0..HC_COUNT {
                stream4_init[s * HIDDEN..(s + 1) * HIDDEN].copy_from_slice(emb_slice);
            }
            MetalGpuContext::write_f32(&scratch.stream4, &stream4_init);

            // Pre-sync any dirty compressed KV tails & ensure +1 slot capacity BEFORE opening
            // the single zero-flush CommandBuffer so 100% of decode tokens run with ZERO mid-token stalls!
            for (&key, cache) in attn_caches.iter_mut() {
                if let Some(gkv) = gpu_kv_states.get_mut(&key) {
                    let cur = cache.sync_to_gpu(&self.gpu, gkv)?;
                    gkv.ensure_capacity(&self.gpu, cur + 1, cur)?;
                }
            }
            let ple_tok = ple_tokens.map(|p| p[0]);

            let mut run_range_1 = |pass: usize,
                                   range: std::ops::Range<usize>,
                                   ple_state: &mut PleState,
                                   attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
                                   _prev_exit: Option<&[f32]>|
             -> Result<(), String> {
                let mut active: Option<(
                    candle_metal_kernels::metal::CommandBuffer,
                    ComputeCommandEncoder,
                )> = None;
                let flush = |active: &mut Option<(
                    candle_metal_kernels::metal::CommandBuffer,
                    ComputeCommandEncoder,
                )>| {
                    if let Some((cmd, enc)) = active.take() {
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();
                    }
                };

                for l in range {
                    if pass == 0 && l == 1 {
                        if let (Some(ref ple), Some(tok)) = (&self.ple_store, ple_tok) {
                            flush(&mut active);
                            let mut s4 = MetalGpuContext::read_f32(&scratch.stream4, HC_DIM);
                            self.run_ple_step_gpu(ple, tok, ple_state, scratch, &mut s4)?;
                            MetalGpuContext::write_f32(&scratch.stream4, &s4);
                        }
                    }
                    if pass > 0 {
                        if let (Some(_), Some(ref lm)) = (&self.loop_shard, &self.loop_manifest) {
                            if lm.mixer_layers.contains(&l) {
                                if active.is_none() {
                                    let cmd = self.gpu.new_command_buffer()?;
                                    let enc = cmd.compute_command_encoder_no_fence();
                                    active = Some((cmd, enc));
                                }
                                let (_, ref enc) = active.as_ref().unwrap();
                                self.encode_loop_mixer_gpu(
                                    enc,
                                    l,
                                    pass,
                                    &scratch.stream4,
                                    &scratch.loop_prev_exit,
                                    &scratch.hc_normed,
                                    &scratch.hc_down,
                                    &scratch.qkv,
                                    1,
                                )?;
                            }
                        }
                    }

                    let layer = &self.layers[l];
                    match layer.attn {
                        AttnOff::Gdn {
                            qkv,
                            z,
                            a,
                            b,
                            conv_w,
                            a_log,
                            dt_bias,
                            norm_w,
                            out_proj,
                        } => {
                            if active.is_none() {
                                let cmd = self.gpu.new_command_buffer()?;
                                let enc = cmd.compute_command_encoder_no_fence();
                                active = Some((cmd, enc));
                            }
                            let (_, ref enc) = active.as_ref().unwrap();
                            let gs = gdn_states.get(&(pass, l)).unwrap();
                            self.encode_hc_read_gpu(enc, layer.hc_attn, scratch);
                            self.encode_gdn_core_gpu(
                                enc, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, out_proj, gs,
                                scratch,
                            );
                            self.encode_moe_block_gpu(enc, l, layer, scratch);
                        }
                        AttnOff::Full {
                            q_proj,
                            k_proj,
                            v_proj,
                            q_norm,
                            k_norm,
                            o_proj,
                        } => {
                            if active.is_none() {
                                let cmd = self.gpu.new_command_buffer()?;
                                let enc = cmd.compute_command_encoder_no_fence();
                                active = Some((cmd, enc));
                            }
                            {
                                let (_, ref enc) = active.as_ref().unwrap();
                                let pbuf = Some((&scratch.partials, 0usize));
                                self.encode_hc_read_gpu(enc, layer.hc_attn, scratch);
                                self.gpu.encode_stq_spec1(
                                    enc,
                                    &scratch.x_in,
                                    0,
                                    &scratch.sc,
                                    &self.trunk_stq.buf,
                                    q_proj.trellis,
                                    &self.trunk_stq.buf,
                                    q_proj.suh,
                                    &self.trunk_stq.buf,
                                    q_proj.svh,
                                    &scratch.qkv,
                                    0,
                                    pbuf,
                                    HIDDEN,
                                    8192,
                                    q_proj.n,
                                    1,
                                );
                                self.gpu.encode_stq_spec1(
                                    enc,
                                    &scratch.x_in,
                                    0,
                                    &scratch.sc,
                                    &self.trunk_stq.buf,
                                    k_proj.trellis,
                                    &self.trunk_stq.buf,
                                    k_proj.suh,
                                    &self.trunk_stq.buf,
                                    k_proj.svh,
                                    &scratch.k_512,
                                    0,
                                    pbuf,
                                    HIDDEN,
                                    512,
                                    k_proj.n,
                                    1,
                                );
                                self.gpu.encode_stq_spec1(
                                    enc,
                                    &scratch.x_in,
                                    0,
                                    &scratch.sc,
                                    &self.trunk_stq.buf,
                                    v_proj.trellis,
                                    &self.trunk_stq.buf,
                                    v_proj.suh,
                                    &self.trunk_stq.buf,
                                    v_proj.svh,
                                    &scratch.v_512,
                                    0,
                                    pbuf,
                                    HIDDEN,
                                    512,
                                    v_proj.n,
                                    1,
                                );
                            }
                            flush(&mut active);

                            let cache = attn_caches.get_mut(&(pass, l)).unwrap();
                            let gkv = gpu_kv_states.get_mut(&(pass, l)).unwrap();
                            let kv_len = self.prepare_single_full_attn_kv_gpu(
                                q_norm, k_norm, start_pos, mode, cache, gkv, scratch,
                            )?;

                            let cmd = self.gpu.new_command_buffer()?;
                            let enc = cmd.compute_command_encoder_no_fence();
                            self.gpu.encode_full_attn_decode_gqa(
                                &enc,
                                &scratch.z,
                                &scratch.gdn_y,
                                &gkv.k_buf,
                                &gkv.v_buf,
                                &gkv.k_scale,
                                &gkv.v_scale,
                                &scratch.partials,
                                &scratch.v_512,
                                &scratch.k_512,
                                &scratch.x_in,
                                kv_len,
                                1.0 / (FULL_HEAD_DIM as f32).sqrt(),
                            );
                            let pbuf = Some((&scratch.partials, 0usize));
                            self.gpu.encode_stq_spec1(
                                &enc,
                                &scratch.x_in,
                                0,
                                &scratch.sc,
                                &self.trunk_stq.buf,
                                o_proj.trellis,
                                &self.trunk_stq.buf,
                                o_proj.suh,
                                &self.trunk_stq.buf,
                                o_proj.svh,
                                &scratch.out_2048,
                                0,
                                pbuf,
                                4096,
                                HIDDEN,
                                o_proj.n,
                                1,
                            );
                            self.gpu.encode_hc_write(
                                &enc,
                                &scratch.stream4,
                                &scratch.out_2048,
                                &scratch.hc_inj,
                            );
                            self.encode_moe_block_gpu(&enc, l, layer, scratch);
                            active = Some((cmd, enc));
                        }
                    }
                }
                flush(&mut active);
                Ok(())
            };

            run_range_1(
                0,
                0..core_start.min(NUM_LAYERS),
                ple_state,
                attn_caches,
                None,
            )?;
            if core_start < core_end {
                {
                    let cmd = self.gpu.new_command_buffer()?;
                    let enc = cmd.compute_command_encoder_no_fence();
                    self.gpu
                        .encode_copy_f32(&enc, &scratch.stream4, &scratch.loop_anchor, HC_DIM);
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                }
                for pass in 0..num_passes {
                    if pass > 0 && self.loop_shard.is_some() {
                        let cmd = self.gpu.new_command_buffer()?;
                        let enc = cmd.compute_command_encoder_no_fence();
                        self.encode_loop_entry_gpu(
                            &enc,
                            pass,
                            &scratch.loop_prev_exit,
                            &scratch.loop_anchor,
                            &scratch.hc_normed,
                            &scratch.exp_sc,
                            &scratch.hc_down,
                            &scratch.qkv,
                            &scratch.stream4,
                            1,
                        )?;
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();
                    }
                    run_range_1(pass, core_start..core_end, ple_state, attn_caches, None)?;
                    if pass + 1 < num_passes {
                        let cmd = self.gpu.new_command_buffer()?;
                        let enc = cmd.compute_command_encoder_no_fence();
                        self.gpu.encode_copy_f32(
                            &enc,
                            &scratch.stream4,
                            &scratch.loop_prev_exit,
                            HC_DIM,
                        );
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();
                    }
                }
            }
            run_range_1(0, core_end..NUM_LAYERS, ple_state, attn_caches, None)?;

            let cmd = self.gpu.new_command_buffer()?;
            let enc = cmd.compute_command_encoder_no_fence();
            self.encode_hc_read_gpu(&enc, self.final_hc, scratch);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            return Ok(MetalGpuContext::read_f32(&scratch.x_in, HIDDEN));
        }

        // Batched M > 1 GPU path (simdgroup_float8x8 + GPU FlashAttention!)
        let mut stream4_init = vec![0.0f32; m * HC_DIM];
        for t in 0..m {
            let emb = &emb_slice[t * HIDDEN..(t + 1) * HIDDEN];
            let base = t * HC_DIM;
            for s in 0..HC_COUNT {
                stream4_init[base + s * HIDDEN..base + (s + 1) * HIDDEN].copy_from_slice(emb);
            }
        }
        MetalGpuContext::write_f32(&pf.stream4, &stream4_init);

        let mut run_range_b = |pass: usize,
                               range: std::ops::Range<usize>,
                               ple_state: &mut PleState,
                               attn_caches: &mut HashMap<(usize, usize), FullAttnCache>,
                               _prev_exit: Option<&[f32]>|
         -> Result<(), String> {
            for l in range {
                if pass == 0 && l == 1 {
                    if let (Some(ref ple), Some(ptoks)) = (&self.ple_store, ple_tokens) {
                        let mut s4_all = MetalGpuContext::read_f32(&pf.stream4, m * HC_DIM);
                        self.run_ple_batch_gpu(ple, ptoks, ple_state, pf, &mut s4_all)?;
                        MetalGpuContext::write_f32(&pf.stream4, &s4_all);
                    }
                }
                if pass > 0 {
                    if let (Some(_), Some(ref lm)) = (&self.loop_shard, &self.loop_manifest) {
                        if lm.mixer_layers.contains(&l) {
                            let cmd = self.gpu.new_command_buffer()?;
                            let enc = cmd.compute_command_encoder_no_fence();
                            self.encode_loop_mixer_gpu(
                                &enc,
                                l,
                                pass,
                                &pf.stream4,
                                &pf.loop_prev_exit,
                                &pf.hc_normed,
                                &pf.hc_down,
                                &pf.qkv,
                                m,
                            )?;
                            enc.end_encoding();
                            cmd.commit();
                            cmd.wait_until_completed();
                        }
                    }
                }

                let layer = &self.layers[l];
                match layer.attn {
                    AttnOff::Gdn {
                        qkv,
                        z,
                        a,
                        b,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    } => {
                        let gs = gdn_states.get(&(pass, l)).unwrap();
                        let cmd = self.gpu.new_command_buffer()?;
                        let enc = cmd.compute_command_encoder_no_fence();
                        self.encode_hc_read_batch_gpu(&enc, layer.hc_attn, pf, m);
                        self.encode_gdn_core_batch_gpu(
                            &enc, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, out_proj, gs, pf, m,
                        );
                        self.gpu.encode_hc_write_batch(
                            &enc,
                            &pf.stream4,
                            &pf.out_2048,
                            &pf.hc_inj,
                            m,
                        );
                        self.encode_moe_shared_batch_gpu(&enc, layer, pf, m);
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();
                    }
                    AttnOff::Full {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                    } => {
                        let cmd = self.gpu.new_command_buffer()?;
                        let enc = cmd.compute_command_encoder_no_fence();
                        self.encode_hc_read_batch_gpu(&enc, layer.hc_attn, pf, m);
                        self.gpu.encode_stq_spec1_prefill(
                            &enc,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            q_proj.trellis,
                            &self.trunk_stq.buf,
                            q_proj.suh,
                            &self.trunk_stq.buf,
                            q_proj.svh,
                            &pf.y_raw,
                            &pf.qkv,
                            HIDDEN,
                            8192,
                            q_proj.n,
                            m,
                        );
                        self.gpu.encode_stq_spec1_prefill(
                            &enc,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            k_proj.trellis,
                            &self.trunk_stq.buf,
                            k_proj.suh,
                            &self.trunk_stq.buf,
                            k_proj.svh,
                            &pf.y_raw,
                            &pf.k_512,
                            HIDDEN,
                            512,
                            k_proj.n,
                            m,
                        );
                        self.gpu.encode_stq_spec1_prefill(
                            &enc,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            v_proj.trellis,
                            &self.trunk_stq.buf,
                            v_proj.suh,
                            &self.trunk_stq.buf,
                            v_proj.svh,
                            &pf.y_raw,
                            &pf.v_512,
                            HIDDEN,
                            512,
                            v_proj.n,
                            m,
                        );
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();

                        let cache = attn_caches.get_mut(&(pass, l)).unwrap();
                        let gkv = gpu_kv_states.get_mut(&(pass, l)).unwrap();
                        let base_kv = self.prepare_full_attn_kv_gpu(
                            q_norm, k_norm, start_pos, m, mode, cache, gkv, pf,
                        )?;

                        let cmd2 = self.gpu.new_command_buffer()?;
                        let enc2 = cmd2.compute_command_encoder_no_fence();
                        self.gpu.encode_full_attn_prefill_auto(
                            &enc2,
                            &pf.z,
                            &pf.gdn_y,
                            &gkv.k_buf,
                            &gkv.v_buf,
                            &gkv.k_scale,
                            &gkv.v_scale,
                            &pf.attn_part_out,
                            &pf.attn_part_m,
                            &pf.attn_part_l,
                            &pf.x_in,
                            base_kv,
                            m,
                            1.0 / (FULL_HEAD_DIM as f32).sqrt(),
                        );
                        self.gpu.encode_stq_spec1_prefill(
                            &enc2,
                            &pf.x_in,
                            &pf.sc,
                            &self.trunk_stq.buf,
                            o_proj.trellis,
                            &self.trunk_stq.buf,
                            o_proj.suh,
                            &self.trunk_stq.buf,
                            o_proj.svh,
                            &pf.y_raw,
                            &pf.out_2048,
                            4096,
                            HIDDEN,
                            o_proj.n,
                            m,
                        );
                        self.gpu.encode_hc_write_batch(
                            &enc2,
                            &pf.stream4,
                            &pf.out_2048,
                            &pf.hc_inj,
                            m,
                        );
                        self.encode_moe_shared_batch_gpu(&enc2, layer, pf, m);
                        enc2.end_encoding();
                        cmd2.commit();
                        cmd2.wait_until_completed();
                    }
                }
                let _ = self.run_moe_experts_batch_gpu(l, layer, pf, m)?;
            }
            Ok(())
        };

        run_range_b(
            0,
            0..core_start.min(NUM_LAYERS),
            ple_state,
            attn_caches,
            None,
        )?;
        if core_start < core_end {
            {
                let cmd = self.gpu.new_command_buffer()?;
                let enc = cmd.compute_command_encoder_no_fence();
                self.gpu
                    .encode_copy_f32(&enc, &pf.stream4, &pf.loop_anchor, m * HC_DIM);
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            }
            for pass in 0..num_passes {
                if pass > 0 && self.loop_shard.is_some() {
                    let cmd = self.gpu.new_command_buffer()?;
                    let enc = cmd.compute_command_encoder_no_fence();
                    self.encode_loop_entry_gpu(
                        &enc,
                        pass,
                        &pf.loop_prev_exit,
                        &pf.loop_anchor,
                        &pf.hc_normed,
                        &pf.exp_x,
                        &pf.hc_down,
                        &pf.qkv,
                        &pf.stream4,
                        m,
                    )?;
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                }
                run_range_b(pass, core_start..core_end, ple_state, attn_caches, None)?;
                if pass + 1 < num_passes {
                    let cmd = self.gpu.new_command_buffer()?;
                    let enc = cmd.compute_command_encoder_no_fence();
                    self.gpu
                        .encode_copy_f32(&enc, &pf.stream4, &pf.loop_prev_exit, m * HC_DIM);
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                }
            }
        }
        run_range_b(0, core_end..NUM_LAYERS, ple_state, attn_caches, None)?;

        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.encode_hc_read_batch_gpu(&enc, self.final_hc, pf, m);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        Ok(MetalGpuContext::read_f32(&pf.x_in, m * HIDDEN))
    }

    fn encode_hc_read_batch_gpu(
        &self,
        enc: &ComputeCommandEncoder,
        hc: HcOff,
        pf: &PrefillScratch,
        m: usize,
    ) {
        self.gpu.encode_hc_read_batch(
            enc,
            &pf.stream4,
            &self.trunk.buf,
            hc.norm,
            hc.down.weight,
            hc.down.scales,
            hc.down.biases,
            hc.up.weight,
            hc.up.scales,
            hc.up.biases,
            hc.inject,
            &pf.hc_normed,
            &pf.hc_down,
            &pf.hc_up,
            &pf.hc_inj_raw,
            &pf.x_in,
            &pf.hc_inj,
            m,
            RMS_EPS,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_core_batch_gpu(
        &self,
        enc: &ComputeCommandEncoder,
        qkv: StqOff,
        z: StqOff,
        a: Mlx8Off,
        b: Mlx8Off,
        conv_w: usize,
        a_log: usize,
        dt_bias: usize,
        norm_w: usize,
        out_proj: StqOff,
        gs: &GpuGdnState,
        pf: &PrefillScratch,
        m: usize,
    ) {
        // Launch a + b concurrently with qkv (disjoint output buffers pf.a / pf.b vs pf.sc / pf.qkv)!
        self.gpu.encode_mlx_8bit(
            enc,
            &pf.x_in,
            0,
            &self.trunk.buf,
            a.weight,
            &self.trunk.buf,
            a.scales,
            &self.trunk.buf,
            a.biases,
            &pf.a,
            0,
            HIDDEN,
            32,
            m,
            1.0,
        );
        self.gpu.encode_mlx_8bit(
            enc,
            &pf.x_in,
            0,
            &self.trunk.buf,
            b.weight,
            &self.trunk.buf,
            b.scales,
            &self.trunk.buf,
            b.biases,
            &pf.b,
            0,
            HIDDEN,
            32,
            m,
            1.0,
        );
        self.gpu.encode_stq_spec1_prefill(
            enc,
            &pf.x_in,
            &pf.sc,
            &self.trunk_stq.buf,
            qkv.trellis,
            &self.trunk_stq.buf,
            qkv.suh,
            &self.trunk_stq.buf,
            qkv.svh,
            &pf.y_raw,
            &pf.qkv,
            HIDDEN,
            GDN_CONV_DIM,
            qkv.n,
            m,
        );
        self.gpu.encode_stq_spec1_prefill(
            enc,
            &pf.x_in,
            &pf.sc,
            &self.trunk_stq.buf,
            z.trellis,
            &self.trunk_stq.buf,
            z.suh,
            &self.trunk_stq.buf,
            z.svh,
            &pf.y_raw,
            &pf.z,
            HIDDEN,
            4096,
            z.n,
            m,
        );
        if m >= 32 {
            self.gpu.encode_gdn_chunked(
                enc,
                &pf.qkv,
                &pf.y_raw,
                &pf.z,
                &pf.a,
                &pf.b,
                &self.trunk.buf,
                conv_w,
                a_log,
                dt_bias,
                norm_w,
                &gs.conv_buf,
                &gs.state_s,
                &pf.gdn_y,
                &pf.exp_gate,
                &pf.exp_up,
                &pf.exp_mid,
                &pf.exp_sc,
                &pf.exp_y_raw,
                m,
                RMS_EPS,
            );
        } else {
            self.gpu.encode_gdn_seq(
                enc,
                &pf.qkv,
                &pf.y_raw,
                &pf.z,
                &pf.a,
                &pf.b,
                &self.trunk.buf,
                conv_w,
                a_log,
                dt_bias,
                norm_w,
                &gs.conv_buf,
                &gs.state_s,
                &pf.gdn_y,
                m,
                RMS_EPS,
            );
        }
        self.gpu.encode_stq_spec1_prefill(
            enc,
            &pf.gdn_y,
            &pf.sc,
            &self.trunk_stq.buf,
            out_proj.trellis,
            &self.trunk_stq.buf,
            out_proj.suh,
            &self.trunk_stq.buf,
            out_proj.svh,
            &pf.y_raw,
            &pf.out_2048,
            4096,
            HIDDEN,
            out_proj.n,
            m,
        );
    }

    fn encode_moe_shared_batch_gpu(
        &self,
        enc: &ComputeCommandEncoder,
        layer: &LayerOff,
        pf: &PrefillScratch,
        m: usize,
    ) {
        self.encode_hc_read_batch_gpu(enc, layer.hc_mlp, pf, m);
        self.gpu.encode_bf16_tn(
            enc,
            &pf.x_in,
            0,
            &self.trunk.buf,
            layer.router_w,
            &pf.router_256,
            0,
            HIDDEN,
            NUM_EXPERTS,
            m,
            1.0,
        );
        self.gpu.encode_bf16_tn(
            enc,
            &pf.x_in,
            0,
            &self.trunk.buf,
            layer.sh_gate_w,
            &pf.sh_gate_1,
            0,
            HIDDEN,
            1,
            m,
            1.0,
        );
        self.gpu.encode_stq_spec1_shared_mlp_prefill(
            enc,
            &pf.x_in,
            &pf.sc,
            &pf.y_raw,
            &pf.sh_gate,
            &pf.sh_out,
            &self.trunk_stq.buf,
            layer.sh_gate.trellis,
            layer.sh_gate.suh,
            layer.sh_gate.svh,
            layer.sh_gate.n,
            layer.sh_up.trellis,
            layer.sh_up.suh,
            layer.sh_up.svh,
            layer.sh_up.n,
            layer.sh_down.trellis,
            layer.sh_down.suh,
            layer.sh_down.svh,
            layer.sh_down.n,
            HIDDEN,
            EXPERT_INTER,
            m,
        );
    }

    /// Prepares RMSNorm + partial RoPE Q/K/V and uploads flat KV cache for GPU FlashAttention.
    /// Writes `q_roped` into `pf.z` and `gate` into `pf.gdn_y`, then updates `cache` with the M tokens.
    #[allow(clippy::too_many_arguments)]
    /// Prepares batched prefill `q` (`pf.z`), `gate` (`pf.gdn_y`), and writes ONLY the `m` new
    /// `(k, v)` entries into persistent Metal GPU `gkv` (ZERO 432 MB Metal buffer reallocations!).
    /// Returns `base_kv` so `encode_full_attn_prefill` attends causally over `0..base_kv + t + 1`.
    fn prepare_full_attn_kv_gpu(
        &self,
        q_norm_off: usize,
        k_norm_off: usize,
        start_pos: usize,
        m: usize,
        mode: ExecutionMode,
        cache: &mut FullAttnCache,
        gkv: &mut GpuKvState,
        pf: &PrefillScratch,
    ) -> Result<usize, String> {
        let q_and_gate_all = MetalGpuContext::read_f32(&pf.qkv, m * 8192);
        let k_raw_all = MetalGpuContext::read_f32(&pf.k_512, m * 512);
        let v_raw_all = MetalGpuContext::read_f32(&pf.v_512, m * 512);
        let q_norm_w = self.trunk.read_bf16_vec(q_norm_off, FULL_HEAD_DIM);
        let k_norm_w = self.trunk.read_bf16_vec(k_norm_off, FULL_HEAD_DIM);

        // 1. Ensure existing compressed prefix `[0..base_kv)` is synced to persistent GPU `gkv`
        let base_kv = cache.sync_to_gpu(&self.gpu, gkv)?;
        gkv.ensure_capacity(&self.gpu, base_kv + m, base_kv)?;

        let mut q_all = vec![0.0f32; m * FULL_ATTN_HEADS * FULL_HEAD_DIM];
        let mut gate_all = vec![0.0f32; m * FULL_ATTN_HEADS * FULL_HEAD_DIM];
        let mut k_new = vec![0.0f32; m * 512];
        let mut any_compressed = false;

        for t in 0..m {
            let pos = start_pos + t;
            let q_and_gate = &q_and_gate_all[t * 8192..(t + 1) * 8192];
            let k_slice = &mut k_new[t * 512..(t + 1) * 512];
            k_slice.copy_from_slice(&k_raw_all[t * 512..(t + 1) * 512]);
            let v_slice = &v_raw_all[t * 512..(t + 1) * 512];

            let q_t = &mut q_all
                [t * FULL_ATTN_HEADS * FULL_HEAD_DIM..(t + 1) * FULL_ATTN_HEADS * FULL_HEAD_DIM];
            let g_t = &mut gate_all
                [t * FULL_ATTN_HEADS * FULL_HEAD_DIM..(t + 1) * FULL_ATTN_HEADS * FULL_HEAD_DIM];
            for h in 0..FULL_ATTN_HEADS {
                let q_slice =
                    &q_and_gate[h * 2 * FULL_HEAD_DIM..h * 2 * FULL_HEAD_DIM + FULL_HEAD_DIM];
                let g_slice =
                    &q_and_gate[h * 2 * FULL_HEAD_DIM + FULL_HEAD_DIM..(h + 1) * 2 * FULL_HEAD_DIM];
                let qn = rms_norm_1d(q_slice, &q_norm_w, RMS_EPS);
                q_t[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM].copy_from_slice(&qn);
                g_t[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM].copy_from_slice(g_slice);
                apply_partial_rope(&mut q_t[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM], pos);
            }
            for h in 0..FULL_KV_HEADS {
                let kn = rms_norm_1d(
                    &k_slice[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM],
                    &k_norm_w,
                    RMS_EPS,
                );
                k_slice[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM].copy_from_slice(&kn);
                apply_partial_rope(
                    &mut k_slice[h * FULL_HEAD_DIM..(h + 1) * FULL_HEAD_DIM],
                    pos,
                );
            }

            if cache.append(k_slice, v_slice, mode) {
                any_compressed = true;
            }
        }

        // 2. Write ONLY the `m` new KV vectors (128 KB TileKV INT8 for M=256!) at offset `base_kv`!
        MetalGpuContext::write_kv_i8_from_f32_at(&gkv.k_buf, &gkv.k_scale, base_kv, &k_new);
        MetalGpuContext::write_kv_i8_from_f32_at(&gkv.v_buf, &gkv.v_scale, base_kv, &v_raw_all);
        if !any_compressed {
            // `gkv` already holds exact `[0..base_kv + m)` matching `cache` -> zero re-sync needed!
            cache.gpu_dirty_from = cache.len();
        }
        MetalGpuContext::write_f32(&pf.z, &q_all);
        MetalGpuContext::write_f32(&pf.gdn_y, &gate_all);
        Ok(base_kv)
    }

    fn run_moe_experts_batch_gpu(
        &self,
        layer_idx: usize,
        layer: &LayerOff,
        pf: &PrefillScratch,
        m: usize,
    ) -> Result<f64, String> {
        let router_all = MetalGpuContext::read_f32(&pf.router_256, m * NUM_EXPERTS);

        // Use decode `active_top_k()` for small speculative verification batches (`m <= 9`)
        // so speculative decoding stays lossless even when `OPENPHOTON_PREFILL_TOP_K` is lower.
        let ak = if m <= 9 {
            self.active_top_k()
        } else {
            self.prefill_top_k()
        };
        static P_THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let p_thresh = *P_THRESH.get_or_init(|| {
            std::env::var("OPENPHOTON_MOE_P_THRESH")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.90)
        });
        let k_min = 4usize.min(ak);
        // Route all M tokens (top-ak softmax + Dynamic Probability-Mass MoE Gating, matching router_topk8_softmax)
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); NUM_EXPERTS];
        for t in 0..m {
            let logits = &router_all[t * NUM_EXPERTS..(t + 1) * NUM_EXPERTS];
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs = [0.0f32; NUM_EXPERTS];
            let mut sum_e = 0.0f32;
            for i in 0..NUM_EXPERTS {
                let e = (logits[i] - max_v).exp();
                probs[i] = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / sum_e;
            let mut top: [(usize, f32); TOP_K] = [(0, f32::NEG_INFINITY); TOP_K];
            for (i, &p) in probs.iter().enumerate() {
                let w = p * inv_sum;
                if w > top[ak - 1].1 {
                    top[ak - 1] = (i, w);
                    let mut j = ak - 1;
                    while j > 0 && top[j].1 > top[j - 1].1 {
                        top.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            let top_sum: f32 = top[..ak].iter().map(|&(_, w)| w).sum();
            let inv_top = 1.0 / top_sum.max(1e-12);
            let mut kept = ak;
            if p_thresh > 0.0 && ak > k_min {
                let mut cum = 0.0f32;
                for (k, &(_, w)) in top[..ak].iter().enumerate() {
                    cum += w * inv_top;
                    if k + 1 >= k_min && cum >= p_thresh {
                        kept = k + 1;
                        break;
                    }
                }
            }
            let kept_sum: f32 = top[..kept].iter().map(|&(_, w)| w).sum();
            let inv_kept = 1.0 / kept_sum.max(1e-12);
            for &(eid, w) in &top[..kept] {
                buckets[eid].push((t, w * inv_kept));
            }
        }

        // Build tiny GPU index tables only (ZERO CPU x_in read / exp_x 960 MB/chunk memcpy!)
        let total_slots = m * ak;
        let mut active: Vec<ActiveExpert> = Vec::with_capacity(NUM_EXPERTS);
        let mut slot_expert: Vec<u32> = Vec::with_capacity(total_slots);
        let mut slot_tok: Vec<u32> = Vec::with_capacity(total_slots);
        let mut tok_slots_host = vec![0u32; total_slots];
        let mut tok_weights_host = vec![0.0f32; total_slots];
        let mut tok_fill = vec![0usize; m];
        let mut max_cnt = 1usize;
        let mut slot = 0usize;
        for (eid, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let slot_start = slot;
            for &(t, w) in items {
                slot_expert.push(eid as u32);
                slot_tok.push(t as u32);
                let k_idx = tok_fill[t];
                tok_slots_host[t * ak + k_idx] = slot as u32;
                tok_weights_host[t * ak + k_idx] = w;
                tok_fill[t] = k_idx + 1;
                slot += 1;
            }
            max_cnt = max_cnt.max(items.len());
            active.push(ActiveExpert {
                eid: eid as u32,
                slot_start: slot_start as u32,
                cnt: items.len() as u32,
                _pad: 0,
            });
        }
        MetalGpuContext::write_slice(&pf.active_experts, &active);
        MetalGpuContext::write_slice(&pf.slot_expert, &slot_expert);
        MetalGpuContext::write_slice(&pf.slot_tok, &slot_tok);
        MetalGpuContext::write_slice(&pf.tok_slots, &tok_slots_host);
        MetalGpuContext::write_f32(&pf.tok_weights, &tok_weights_host);

        // Launch ALL active experts (GPU gather + M_tile=16 STQ GEMM) + scatter-add + HC write in ONE CommandBuffer!
        let exp_buf = &self.expert_shards[layer_idx].buf;
        let exp_tbl = &self.expert_tables[layer_idx];
        let _ = layer;
        let tg = Instant::now();
        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.gpu.encode_moe_batch_fused_mlp(
            &enc,
            &pf.x_in,
            exp_buf,
            exp_tbl,
            &pf.active_experts,
            &pf.slot_expert,
            &pf.slot_tok,
            &pf.exp_sc,
            &pf.exp_y_raw,
            &pf.exp_gate,
            HIDDEN,
            EXPERT_INTER,
            slot,
            active.len(),
            max_cnt,
        );
        self.gpu.encode_moe_batch_scatter_hc_write(
            &enc,
            &pf.stream4,
            &pf.sh_out,
            &pf.sh_gate_1,
            &pf.exp_sc,
            &pf.tok_slots,
            &pf.tok_weights,
            &pf.hc_inj,
            m,
            ak,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        let gpu_ms = tg.elapsed().as_secs_f64() * 1000.0;
        Ok(gpu_ms)
    }

    fn run_ple_step_gpu(
        &self,
        ple: &PleNgramStore,
        tok: u32,
        state: &mut PleState,
        scratch: &GpuScratch,
        stream4: &mut [f32],
    ) -> Result<(), String> {
        let emb = ple.gather_token(tok, self.eos_token_id, state)?;
        MetalGpuContext::write_f32(&scratch.x_in, &emb);

        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        self.gpu.encode_mlx_8bit(
            &enc,
            &scratch.x_in,
            0,
            &self.trunk.buf,
            ple.key_proj.weight,
            &self.trunk.buf,
            ple.key_proj.scales,
            &self.trunk.buf,
            ple.key_proj.biases,
            &scratch.hc_up,
            0,
            HIDDEN,
            HC_DIM,
            1,
            1.0,
        );
        self.gpu.encode_mlx_8bit(
            &enc,
            &scratch.x_in,
            0,
            &self.trunk.buf,
            ple.value_proj.weight,
            &self.trunk.buf,
            ple.value_proj.scales,
            &self.trunk.buf,
            ple.value_proj.biases,
            &scratch.out_2048,
            0,
            HIDDEN,
            HIDDEN,
            1,
            1.0,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let key_raw = MetalGpuContext::read_f32(&scratch.hc_up, HC_DIM);
        let value = MetalGpuContext::read_f32(&scratch.out_2048, HIDDEN);

        let key4 = hc_group_norm(&key_raw, &ple.norm_key_w);
        let query4 = hc_group_norm(stream4, &ple.norm_query_w);

        let inv_sqrt_h = 1.0 / (HIDDEN as f32).sqrt();
        let mut gv = vec![0.0f32; HC_DIM];
        for s in 0..HC_COUNT {
            let off = s * HIDDEN;
            let mut dot = 0.0f32;
            for j in 0..HIDDEN {
                dot += key4[off + j] * query4[off + j];
            }
            let gs = dot * inv_sqrt_h;
            let signed_sqrt = gs.abs().max(1e-6).sqrt() * gs.signum();
            let g_sig = 1.0 / (1.0 + (-signed_sqrt).exp());
            for j in 0..HIDDEN {
                gv[off + j] = g_sig * value[j];
            }
        }

        let gvn = hc_group_norm(&gv, &ple.norm_conv_w);
        let mut conv_act = vec![0.0f32; HC_DIM];
        for ch in 0..HC_DIM {
            let acc = state.conv_buf[0][ch] * ple.conv_w[ch * 4]
                + state.conv_buf[3][ch] * ple.conv_w[ch * 4 + 1]
                + state.conv_buf[6][ch] * ple.conv_w[ch * 4 + 2]
                + gvn[ch] * ple.conv_w[ch * 4 + 3];
            conv_act[ch] = acc / (1.0 + (-acc).exp());
        }
        state.conv_buf.rotate_left(1);
        state.conv_buf[8].copy_from_slice(&gvn);

        for i in 0..HC_DIM {
            stream4[i] += gv[i] + conv_act[i];
        }
        Ok(())
    }

    /// Batched Layer-1 PLE across `m` tokens in ONE Metal GPU CommandBuffer + Rayon-parallel
    /// `pread` & group-norm (eliminates `m` GPU syncs and `16 * m` `open()`/`close()` syscalls).
    fn run_ple_batch_gpu(
        &self,
        ple: &PleNgramStore,
        token_ids: &[u32],
        state: &mut PleState,
        pf: &PrefillScratch,
        s4_all: &mut [f32],
    ) -> Result<(), String> {
        let m = token_ids.len();
        let embs_all = ple.gather_batch(token_ids, self.eos_token_id, state)?;
        MetalGpuContext::write_f32(&pf.x_in, &embs_all);

        let cmd = self.gpu.new_command_buffer()?;
        let enc = cmd.compute_command_encoder_no_fence();
        // Reuse `pf.qkv` (`[M, GDN_CONV_DIM=8192]`) for `key_raw [M, HC_DIM=8192]` and
        // `pf.out_2048` (`[M, 2048]`) for `value [M, 2048]`.
        self.gpu.encode_mlx_8bit(
            &enc,
            &pf.x_in,
            0,
            &self.trunk.buf,
            ple.key_proj.weight,
            &self.trunk.buf,
            ple.key_proj.scales,
            &self.trunk.buf,
            ple.key_proj.biases,
            &pf.qkv,
            0,
            HIDDEN,
            HC_DIM,
            m,
            1.0,
        );
        self.gpu.encode_mlx_8bit(
            &enc,
            &pf.x_in,
            0,
            &self.trunk.buf,
            ple.value_proj.weight,
            &self.trunk.buf,
            ple.value_proj.scales,
            &self.trunk.buf,
            ple.value_proj.biases,
            &pf.out_2048,
            0,
            HIDDEN,
            HIDDEN,
            m,
            1.0,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let key_all = MetalGpuContext::read_f32(&pf.qkv, m * HC_DIM);
        let val_all = MetalGpuContext::read_f32(&pf.out_2048, m * HIDDEN);

        let inv_sqrt_h = 1.0 / (HIDDEN as f32).sqrt();
        let mut gv_all = vec![0.0f32; m * HC_DIM];
        let mut gvn_all = vec![0.0f32; m * HC_DIM];
        gv_all
            .par_chunks_mut(HC_DIM)
            .zip(gvn_all.par_chunks_mut(HC_DIM))
            .enumerate()
            .for_each(|(t, (gv, gvn))| {
                let key4 = hc_group_norm(&key_all[t * HC_DIM..(t + 1) * HC_DIM], &ple.norm_key_w);
                let query4 =
                    hc_group_norm(&s4_all[t * HC_DIM..(t + 1) * HC_DIM], &ple.norm_query_w);
                let value = &val_all[t * HIDDEN..(t + 1) * HIDDEN];
                for s in 0..HC_COUNT {
                    let off = s * HIDDEN;
                    let mut dot = 0.0f32;
                    for j in 0..HIDDEN {
                        dot += key4[off + j] * query4[off + j];
                    }
                    let gs = dot * inv_sqrt_h;
                    let signed_sqrt = gs.abs().max(1e-6).sqrt() * gs.signum();
                    let g_sig = 1.0 / (1.0 + (-signed_sqrt).exp());
                    for j in 0..HIDDEN {
                        gv[off + j] = g_sig * value[j];
                    }
                }
                let normed = hc_group_norm(gv, &ple.norm_conv_w);
                gvn.copy_from_slice(&normed);
            });

        // Sequential 4-tap dilated conv1d across t = 0..m
        for t in 0..m {
            let gv = &gv_all[t * HC_DIM..(t + 1) * HC_DIM];
            let gvn = &gvn_all[t * HC_DIM..(t + 1) * HC_DIM];
            let s4 = &mut s4_all[t * HC_DIM..(t + 1) * HC_DIM];
            let c0 = &state.conv_buf[0];
            let c3 = &state.conv_buf[3];
            let c6 = &state.conv_buf[6];
            for ch in 0..HC_DIM {
                let acc = c0[ch] * ple.conv_w[ch * 4]
                    + c3[ch] * ple.conv_w[ch * 4 + 1]
                    + c6[ch] * ple.conv_w[ch * 4 + 2]
                    + gvn[ch] * ple.conv_w[ch * 4 + 3];
                let conv_act = acc / (1.0 + (-acc).exp());
                s4[ch] += gv[ch] + conv_act;
            }
            state.conv_buf.rotate_left(1);
            state.conv_buf[8].copy_from_slice(gvn);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_loop_entry_gpu(
        &self,
        enc: &ComputeCommandEncoder,
        pass: usize,
        prev_s_buf: &Buffer,
        anchor_buf: &Buffer,
        ns_buf: &Buffer,
        cat_buf: &Buffer,
        mid_buf: &Buffer,
        delta_buf: &Buffer,
        out_buf: &Buffer,
        m: usize,
    ) -> Result<(), String> {
        let ls = self.loop_shard.as_ref().ok_or("missing loop_shard")?;
        self.gpu.encode_loop_entry(
            enc,
            prev_s_buf,
            anchor_buf,
            &ls.buf,
            ls.offset("workspace_entry.norm_s.weight")?,
            ls.offset("workspace_entry.norm_a.weight")?,
            ls.offset("workspace_entry.entry_a_t")?,
            ls.offset("workspace_entry.entry_b_t")?,
            ls.offset(&format!("pass.{pass}.workspace_entry.gs_tanh"))?,
            ls.offset(&format!("pass.{pass}.workspace_entry.gm"))?,
            ns_buf,
            cat_buf,
            mid_buf,
            delta_buf,
            out_buf,
            m,
            RMS_EPS,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_loop_mixer_gpu(
        &self,
        enc: &ComputeCommandEncoder,
        layer_idx: usize,
        pass: usize,
        stream4_buf: &Buffer,
        prev_exit_buf: &Buffer,
        normed_buf: &Buffer,
        mid_buf: &Buffer,
        delta_buf: &Buffer,
        m: usize,
    ) -> Result<(), String> {
        let ls = self.loop_shard.as_ref().ok_or("missing loop_shard")?;
        self.gpu.encode_loop_mixer(
            enc,
            stream4_buf,
            prev_exit_buf,
            &ls.buf,
            ls.offset(&format!("mixer.{layer_idx}.norm.weight"))?,
            ls.offset(&format!("mixer.{layer_idx}.mix_a_t"))?,
            ls.offset(&format!("mixer.{layer_idx}.mix_b_t"))?,
            ls.offset(&format!("pass.{pass}.mixer.{layer_idx}.one_plus_dkappa"))?,
            ls.offset(&format!("pass.{pass}.mixer.{layer_idx}.gamma"))?,
            normed_buf,
            mid_buf,
            delta_buf,
            m,
            RMS_EPS,
        );
        Ok(())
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

fn hc_group_norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; HC_DIM];
    for s in 0..HC_COUNT {
        let off = s * HIDDEN;
        let ns = rms_norm_1d(&x[off..off + HIDDEN], &w[off..off + HIDDEN], RMS_EPS);
        out[off..off + HIDDEN].copy_from_slice(&ns);
    }
    out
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

/// Zero-allocation direct dequantization of an 8-bit MLX embedding row into `dst`.
fn read_mlx_8bit_row_into(shard: &GpuShard, off: Mlx8Off, row: usize, dst: &mut [f32]) {
    let cols = dst.len();
    let groups_per_row = cols / 64;
    let bytes = shard.bytes();
    let w_start = off.weight + row * cols;
    let s_start = off.scales + row * groups_per_row * 2;
    let b_start = off.biases + row * groups_per_row * 2;
    for g in 0..groups_per_row {
        let sb = u16::from_le_bytes([bytes[s_start + g * 2], bytes[s_start + g * 2 + 1]]);
        let bb = u16::from_le_bytes([bytes[b_start + g * 2], bytes[b_start + g * 2 + 1]]);
        let scale = f32::from_bits((sb as u32) << 16);
        let bias = f32::from_bits((bb as u32) << 16);
        let base = g * 64;
        let w_slice = &bytes[w_start + base..w_start + base + 64];
        let d_slice = &mut dst[base..base + 64];
        for i in 0..64 {
            d_slice[i] = (w_slice[i] as f32).mul_add(scale, bias);
        }
    }
}

fn read_mlx_8bit_row_fast(shard: &GpuShard, off: Mlx8Off, row: usize, cols: usize) -> Vec<f32> {
    let words_per_row = cols / 4;
    let groups_per_row = cols / 64;
    let bytes = shard.bytes();
    let w_start = off.weight + row * words_per_row * 4;
    let s_start = off.scales + row * groups_per_row * 2;
    let b_start = off.biases + row * groups_per_row * 2;
    let w: Vec<u32> = bytes[w_start..w_start + words_per_row * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let s: Vec<u16> = bytes[s_start..s_start + groups_per_row * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let b: Vec<u16> = bytes[b_start..b_start + groups_per_row * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    mlx_affine_8bit_row(&w, &s, &b, 0, cols)
}

const PREFIX_CACHE_MAGIC: &[u8; 8] = b"OPHTPFX4";

/// Splits a system prompt into `(static_prefix, dynamic_tail)` by hoisting per-session dynamic
/// lines (current date/time, working directory, session ID) out of the static system prompt.
/// Preserves 100% of the information for the model while making the first `<|im_start|>system...<|im_end|>`
/// block byte-identical across new `prime-agent` sessions so `MmapSysPrefixCache` hits instantly!
fn split_static_and_dynamic_system(sys: &str) -> (String, String) {
    let mut static_lines = Vec::new();
    let mut dynamic_lines = Vec::new();
    for line in sys.lines() {
        let low = line.trim_start().to_ascii_lowercase();
        let is_dynamic = low.starts_with("current date")
            || low.starts_with("current time")
            || low.starts_with("current local time")
            || low.starts_with("today's date")
            || low.starts_with("date:")
            || low.starts_with("time:")
            || low.starts_with("current working directory")
            || low.starts_with("working directory:")
            || low.starts_with("cwd:")
            || low.starts_with("session id:")
            || low.starts_with("session_id:")
            || low.starts_with("conversation log:")
            || low.starts_with("conversation id:")
            || low.starts_with("session log:")
            || low.starts_with("transcript:");
        if is_dynamic {
            dynamic_lines.push(line);
        } else {
            static_lines.push(line);
        }
    }
    (static_lines.join("\n"), dynamic_lines.join("\n"))
}

fn resolve_prefix_cache_path() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("OPENPHOTON_PREFIX_CACHE") {
        let t = v.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("none") {
            return None;
        }
        return Some(PathBuf::from(t));
    }
    let home = std::env::var("HOME").ok()?;
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("openphoton")
            .join("sys_prefix_cache.bin"),
    )
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct MmapSliceMeta {
    /// Byte offset from start of the data section (guaranteed 4-byte aligned).
    off: u64,
    /// Number of `f32` elements.
    len: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct ModeMeta {
    tag: u8,
    chunk_size: usize,
    local_window: usize,
    global_interval: usize,
}

impl ModeMeta {
    fn from_exec_mode(m: ExecutionMode) -> Self {
        match m {
            ExecutionMode::Baseline => Self {
                tag: 0,
                chunk_size: 0,
                local_window: 0,
                global_interval: 0,
            },
            ExecutionMode::PhotonRecGen {
                chunk_size,
                local_window,
                global_interval,
            } => Self {
                tag: 1,
                chunk_size,
                local_window,
                global_interval,
            },
            ExecutionMode::PhotonHierGen {
                chunk_size,
                local_window,
                global_interval,
            } => Self {
                tag: 2,
                chunk_size,
                local_window,
                global_interval,
            },
        }
    }

    fn to_exec_mode(self) -> ExecutionMode {
        match self.tag {
            1 => ExecutionMode::PhotonRecGen {
                chunk_size: self.chunk_size,
                local_window: self.local_window,
                global_interval: self.global_interval,
            },
            2 => ExecutionMode::PhotonHierGen {
                chunk_size: self.chunk_size,
                local_window: self.local_window,
                global_interval: self.global_interval,
            },
            _ => ExecutionMode::Baseline,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MmapGdnMeta {
    pass: usize,
    layer: usize,
    conv: MmapSliceMeta,
    state_s: MmapSliceMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MmapAttnMeta {
    pass: usize,
    layer: usize,
    sink_k: MmapSliceMeta,
    sink_v: MmapSliceMeta,
    coarse_k: MmapSliceMeta,
    coarse_v: MmapSliceMeta,
    local_k: MmapSliceMeta,
    local_v: MmapSliceMeta,
    peak_elements: usize,
    cumulative_reads: usize,
    steps: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MmapPrefixEntryMeta {
    prompt_ids: Vec<u32>,
    mode: ModeMeta,
    ple_prev: [u32; 2],
    ple_seg_pos: usize,
    ple_conv_buf: Vec<MmapSliceMeta>,
    gdn: Vec<MmapGdnMeta>,
    attn: Vec<MmapAttnMeta>,
    first_logits: MmapSliceMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MmapPrefixIndex {
    sig: String,
    entries: Vec<MmapPrefixEntryMeta>,
}

/// Memory-mapped pinned system prefix cache (`OPHTPFX2`).
/// Keeps 0 MB of pinned KV/GDN tensors in heap RAM; OS page cache faults pages on demand
/// directly from SSD and restores GDN states straight into Metal `StorageModeShared` buffers!
struct MmapSysPrefixCache {
    mmap: Mmap,
    data_base: usize,
    index: MmapPrefixIndex,
}

impl MmapSysPrefixCache {
    #[allow(unsafe_code)]
    fn open(path: &Path, expected_sig: &str) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        // SAFETY: `sys_prefix_cache.bin` is only ever updated via atomic `.bin.tmp` -> rename,
        // so the inode backing this read-only mapping is immutable for its lifetime.
        let mmap = unsafe { Mmap::map(&f).map_err(|e| e.to_string())? };
        if mmap.len() < 16 || &mmap[..8] != PREFIX_CACHE_MAGIC {
            return Err("bad mmap prefix cache magic".to_string());
        }
        let hdr_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let hdr_end = 16usize
            .checked_add(hdr_len)
            .ok_or("prefix cache header overflow")?;
        if hdr_end > mmap.len() {
            return Err("truncated prefix cache header".to_string());
        }
        let data_base = hdr_end.div_ceil(64) * 64;
        if data_base > mmap.len() {
            return Err("truncated prefix cache data padding".to_string());
        }
        let index: MmapPrefixIndex = serde_json::from_slice(&mmap[16..hdr_end])
            .map_err(|e| format!("parse prefix cache index: {e}"))?;
        if index.sig != expected_sig {
            return Err(format!(
                "signature mismatch: file={} vs current={expected_sig}",
                index.sig
            ));
        }
        Ok(Self {
            mmap,
            data_base,
            index,
        })
    }

    #[inline]
    fn raw_bytes(&self, m: MmapSliceMeta) -> &[u8] {
        let start = self.data_base + m.off as usize;
        let end = start + m.len * 4;
        &self.mmap[start..end]
    }

    /// Returns the 4-byte-aligned byte length of a TileKV 32-dim-group INT8 slice (`34 B` per 32 floats).
    #[inline]
    fn tilekv_i8_aligned_bytes(len: usize) -> usize {
        let groups = len / 32;
        debug_assert_eq!(
            len,
            groups * 32,
            "TileKV INT8 slice len must be multiple of 32"
        );
        (groups * 34).div_ceil(4) * 4
    }

    #[inline]
    fn raw_f16_bytes(&self, m: MmapSliceMeta) -> &[u8] {
        let start = self.data_base + m.off as usize;
        let end = start + Self::tilekv_i8_aligned_bytes(m.len);
        &self.mmap[start..end]
    }

    #[inline]
    fn f16_to_f32_vec(&self, m: MmapSliceMeta) -> Vec<f32> {
        if m.len == 0 {
            return Vec::new();
        }
        let groups = m.len / 32;
        let start = self.data_base + m.off as usize;
        let b = &self.mmap[start..start + groups * 34];
        let mut out = Vec::with_capacity(m.len);
        for g in 0..groups {
            let gb = &b[g * 34..(g + 1) * 34];
            let sc = half::f16::from_le_bytes([gb[0], gb[1]]).to_f32();
            for &qb in &gb[2..34] {
                out.push((qb as i8 as f32) * sc);
            }
        }
        out
    }

    #[inline]
    #[allow(unsafe_code)]
    fn f32_slice(&self, m: MmapSliceMeta) -> &[f32] {
        if m.len == 0 {
            return &[];
        }
        let b = self.raw_bytes(m);
        debug_assert!(
            (b.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()),
            "mmap f32 slice must be 4-byte aligned"
        );
        // SAFETY: `data_base` is 64-byte aligned, `m.off` is 4-byte aligned, `b.len() == m.len * 4`,
        // and Apple Silicon is little-endian (matching the writer's LE f32 layout).
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, m.len) }
    }

    /// Restores entry `idx` directly from `mmap`: GDN states copy zero-intermediate-heap straight
    /// into Metal GPU buffers, returning `(PleState, FullAttnCaches, first_logits)`.
    fn restore_entry(
        &self,
        idx: usize,
        gdn_states: &HashMap<(usize, usize), GpuGdnState>,
    ) -> (PleState, HashMap<(usize, usize), FullAttnCache>, Vec<f32>) {
        let e = &self.index.entries[idx];
        let ple_state = PleState {
            prev: e.ple_prev,
            seg_pos: e.ple_seg_pos,
            conv_buf: e
                .ple_conv_buf
                .iter()
                .map(|&m| self.f32_slice(m).to_vec())
                .collect(),
        };
        for g in &e.gdn {
            if let Some(gs) = gdn_states.get(&(g.pass, g.layer)) {
                gs.restore(self.f32_slice(g.conv), self.f32_slice(g.state_s));
            }
        }
        let mut attn_caches = HashMap::with_capacity(e.attn.len());
        for a in &e.attn {
            attn_caches.insert(
                (a.pass, a.layer),
                FullAttnCache {
                    sink_k: self.f16_to_f32_vec(a.sink_k),
                    sink_v: self.f16_to_f32_vec(a.sink_v),
                    coarse_k: self.f16_to_f32_vec(a.coarse_k),
                    coarse_v: self.f16_to_f32_vec(a.coarse_v),
                    local_k: self.f16_to_f32_vec(a.local_k),
                    local_v: self.f16_to_f32_vec(a.local_v),
                    gpu_dirty_from: 0,
                    peak_elements: a.peak_elements,
                    cumulative_reads: a.cumulative_reads,
                    steps: a.steps,
                },
            );
        }
        let first_logits = self.f32_slice(e.first_logits).to_vec();
        (ple_state, attn_caches, first_logits)
    }

    /// Atomically writes `existing` (kept entries copied directly from mmap!) + `new_entry` into
    /// `path` (capped to `max_entries`) and returns the freshly memory-mapped cache + file size.
    fn upsert_and_open(
        path: &Path,
        sig: &str,
        existing: Option<&Self>,
        new_entry: &PrefixCacheEntry,
        max_entries: usize,
    ) -> Result<(Self, u64), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }

        // 1. Decide which existing mmap entries to keep (drop exact duplicates & enforce max_entries;
        //    keep shorter `sys_end` alongside longer `second_end` so sessions with different `messages[1]` still hit!)
        let mut keep_indices: Vec<usize> = Vec::new();
        if let Some(ex) = existing {
            for (i, e) in ex.index.entries.iter().enumerate() {
                if !(e.mode.to_exec_mode() == new_entry.mode
                    && e.prompt_ids == new_entry.prompt_ids)
                {
                    keep_indices.push(i);
                }
            }
            while keep_indices.len() + 1 > max_entries {
                keep_indices.remove(0);
            }
        }

        // 2. Plan 4-byte-aligned data offsets (FP32 for GDN state_s/PLE, TileKV INT8 for FullAttn KV = 3.76x smaller than FP32!)
        let mut cur_off = 0u64;
        let alloc_f32 = |cur_off: &mut u64, len: usize| -> MmapSliceMeta {
            let off = *cur_off;
            *cur_off += (len as u64) * 4;
            MmapSliceMeta { off, len }
        };
        let alloc_f16 = |cur_off: &mut u64, len: usize| -> MmapSliceMeta {
            let off = *cur_off;
            *cur_off += Self::tilekv_i8_aligned_bytes(len) as u64;
            MmapSliceMeta { off, len }
        };

        let mut out_metas: Vec<MmapPrefixEntryMeta> = Vec::with_capacity(keep_indices.len() + 1);
        if let Some(ex) = existing {
            for &ki in &keep_indices {
                let oe = &ex.index.entries[ki];
                out_metas.push(MmapPrefixEntryMeta {
                    prompt_ids: oe.prompt_ids.clone(),
                    mode: oe.mode,
                    ple_prev: oe.ple_prev,
                    ple_seg_pos: oe.ple_seg_pos,
                    ple_conv_buf: oe
                        .ple_conv_buf
                        .iter()
                        .map(|m| alloc_f32(&mut cur_off, m.len))
                        .collect(),
                    gdn: oe
                        .gdn
                        .iter()
                        .map(|g| MmapGdnMeta {
                            pass: g.pass,
                            layer: g.layer,
                            conv: alloc_f32(&mut cur_off, g.conv.len),
                            state_s: alloc_f32(&mut cur_off, g.state_s.len),
                        })
                        .collect(),
                    attn: oe
                        .attn
                        .iter()
                        .map(|a| MmapAttnMeta {
                            pass: a.pass,
                            layer: a.layer,
                            sink_k: alloc_f16(&mut cur_off, a.sink_k.len),
                            sink_v: alloc_f16(&mut cur_off, a.sink_v.len),
                            coarse_k: alloc_f16(&mut cur_off, a.coarse_k.len),
                            coarse_v: alloc_f16(&mut cur_off, a.coarse_v.len),
                            local_k: alloc_f16(&mut cur_off, a.local_k.len),
                            local_v: alloc_f16(&mut cur_off, a.local_v.len),
                            peak_elements: a.peak_elements,
                            cumulative_reads: a.cumulative_reads,
                            steps: a.steps,
                        })
                        .collect(),
                    first_logits: alloc_f32(&mut cur_off, oe.first_logits.len),
                });
            }
        }

        let mut gdn_keys: Vec<(usize, usize)> = new_entry.gdn_snapshots.keys().copied().collect();
        gdn_keys.sort_unstable();
        let mut attn_keys: Vec<(usize, usize)> = new_entry.attn_caches.keys().copied().collect();
        attn_keys.sort_unstable();

        out_metas.push(MmapPrefixEntryMeta {
            prompt_ids: new_entry.prompt_ids.clone(),
            mode: ModeMeta::from_exec_mode(new_entry.mode),
            ple_prev: new_entry.ple_state.prev,
            ple_seg_pos: new_entry.ple_state.seg_pos,
            ple_conv_buf: new_entry
                .ple_state
                .conv_buf
                .iter()
                .map(|r| alloc_f32(&mut cur_off, r.len()))
                .collect(),
            gdn: gdn_keys
                .iter()
                .map(|&(pass, layer)| {
                    let (conv, s) = &new_entry.gdn_snapshots[&(pass, layer)];
                    MmapGdnMeta {
                        pass,
                        layer,
                        conv: alloc_f32(&mut cur_off, conv.len()),
                        state_s: alloc_f32(&mut cur_off, s.len()),
                    }
                })
                .collect(),
            attn: attn_keys
                .iter()
                .map(|&(pass, layer)| {
                    let ac = &new_entry.attn_caches[&(pass, layer)];
                    MmapAttnMeta {
                        pass,
                        layer,
                        sink_k: alloc_f16(&mut cur_off, ac.sink_k.len()),
                        sink_v: alloc_f16(&mut cur_off, ac.sink_v.len()),
                        coarse_k: alloc_f16(&mut cur_off, ac.coarse_k.len()),
                        coarse_v: alloc_f16(&mut cur_off, ac.coarse_v.len()),
                        local_k: alloc_f16(&mut cur_off, ac.local_k.len()),
                        local_v: alloc_f16(&mut cur_off, ac.local_v.len()),
                        peak_elements: ac.peak_elements,
                        cumulative_reads: ac.cumulative_reads,
                        steps: ac.steps,
                    }
                })
                .collect(),
            first_logits: alloc_f32(&mut cur_off, new_entry.first_logits.len()),
        });

        let index = MmapPrefixIndex {
            sig: sig.to_string(),
            entries: out_metas,
        };
        let hdr_json = serde_json::to_vec(&index).map_err(|e| e.to_string())?;
        let hdr_end = 16 + hdr_json.len();
        let data_base = hdr_end.div_ceil(64) * 64;
        let pad_len = data_base - hdr_end;

        let write_f32s = |w: &mut BufWriter<File>, s: &[f32]| -> Result<(), String> {
            let mut buf = [0u8; 4096];
            let mut off = 0usize;
            for &x in s {
                buf[off..off + 4].copy_from_slice(&x.to_le_bytes());
                off += 4;
                if off == buf.len() {
                    w.write_all(&buf).map_err(|e| e.to_string())?;
                    off = 0;
                }
            }
            if off > 0 {
                w.write_all(&buf[..off]).map_err(|e| e.to_string())?;
            }
            Ok(())
        };
        let write_f16s = |w: &mut BufWriter<File>, s: &[f32]| -> Result<(), String> {
            let groups = s.len() / 32;
            debug_assert_eq!(s.len(), groups * 32);
            let mut gbuf = [0u8; 34];
            for g in 0..groups {
                let slice = &s[g * 32..(g + 1) * 32];
                let mut amax = 0.0f32;
                for &v in slice {
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let sc_h = half::f16::from_f32(amax.max(1e-6) / 127.0);
                let inv = 1.0 / sc_h.to_f32().max(1e-6);
                gbuf[0..2].copy_from_slice(&sc_h.to_le_bytes());
                for (j, &v) in slice.iter().enumerate() {
                    gbuf[2 + j] = ((v * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                }
                w.write_all(&gbuf).map_err(|e| e.to_string())?;
            }
            let raw_bytes = groups * 34;
            let aligned = Self::tilekv_i8_aligned_bytes(s.len());
            if aligned > raw_bytes {
                w.write_all(&vec![0u8; aligned - raw_bytes])
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        };

        let tmp = path.with_extension("bin.tmp");
        {
            let f = File::create(&tmp).map_err(|e| e.to_string())?;
            #[cfg(target_os = "macos")]
            {
                use std::os::unix::io::AsRawFd;
                #[allow(unsafe_code)]
                unsafe extern "C" {
                    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
                }
                const F_NOCACHE: i32 = 48;
                // SAFETY: `f` is a valid open file descriptor; `F_NOCACHE=1` prevents
                // writing the prefix cache from polluting macOS's unified memory page cache
                // and evicting the 18 GB mmap'd model weights during prefill.
                #[allow(unsafe_code)]
                unsafe {
                    let _ = fcntl(f.as_raw_fd(), F_NOCACHE, 1);
                }
            }
            let mut w = BufWriter::with_capacity(1 << 20, f);
            w.write_all(PREFIX_CACHE_MAGIC).map_err(|e| e.to_string())?;
            w.write_all(&(hdr_json.len() as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&hdr_json).map_err(|e| e.to_string())?;
            if pad_len > 0 {
                w.write_all(&vec![0u8; pad_len])
                    .map_err(|e| e.to_string())?;
            }

            if let Some(ex) = existing {
                for &ki in &keep_indices {
                    let oe = &ex.index.entries[ki];
                    for &m in &oe.ple_conv_buf {
                        w.write_all(ex.raw_bytes(m)).map_err(|e| e.to_string())?;
                    }
                    for g in &oe.gdn {
                        w.write_all(ex.raw_bytes(g.conv))
                            .map_err(|e| e.to_string())?;
                        w.write_all(ex.raw_bytes(g.state_s))
                            .map_err(|e| e.to_string())?;
                    }
                    for a in &oe.attn {
                        w.write_all(ex.raw_f16_bytes(a.sink_k))
                            .map_err(|e| e.to_string())?;
                        w.write_all(ex.raw_f16_bytes(a.sink_v))
                            .map_err(|e| e.to_string())?;
                        w.write_all(ex.raw_f16_bytes(a.coarse_k))
                            .map_err(|e| e.to_string())?;
                        w.write_all(ex.raw_f16_bytes(a.coarse_v))
                            .map_err(|e| e.to_string())?;
                        w.write_all(ex.raw_f16_bytes(a.local_k))
                            .map_err(|e| e.to_string())?;
                        w.write_all(ex.raw_f16_bytes(a.local_v))
                            .map_err(|e| e.to_string())?;
                    }
                    w.write_all(ex.raw_bytes(oe.first_logits))
                        .map_err(|e| e.to_string())?;
                }
            }

            for r in &new_entry.ple_state.conv_buf {
                write_f32s(&mut w, r)?;
            }
            for &k in &gdn_keys {
                let (conv, s) = &new_entry.gdn_snapshots[&k];
                write_f32s(&mut w, conv)?;
                write_f32s(&mut w, s)?;
            }
            for &k in &attn_keys {
                let ac = &new_entry.attn_caches[&k];
                write_f16s(&mut w, &ac.sink_k)?;
                write_f16s(&mut w, &ac.sink_v)?;
                write_f16s(&mut w, &ac.coarse_k)?;
                write_f16s(&mut w, &ac.coarse_v)?;
                write_f16s(&mut w, &ac.local_k)?;
                write_f16s(&mut w, &ac.local_v)?;
            }
            write_f32s(&mut w, &new_entry.first_logits)?;
            w.flush().map_err(|e| e.to_string())?;
        }
        let bytes = std::fs::metadata(&tmp).map_err(|e| e.to_string())?.len();
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        let mc = Self::open(path, sig)?;
        Ok((mc, bytes))
    }
}

/// Zero-cost Prompt-Lookup n-gram drafter (Saxena 2023): scans backward in `recent`
/// (prompt + generated prefix) for the most recent occurrence of the longest matching
/// suffix (`n = 5, 4, 3`) and proposes up to `max_k` following non-EOS tokens.
fn prompt_lookup_draft(recent: &[u32], max_k: usize, eos: u32, im_end: Option<u32>) -> Vec<u32> {
    let len = recent.len();
    if max_k < 2 || len < 6 {
        return Vec::new();
    }
    // Search up to the last 4096 tokens so lookup stays < 20 microseconds even on long prompts.
    let search_start = len.saturating_sub(4096);
    for n in [5usize, 4, 3] {
        if len <= n + 1 {
            continue;
        }
        let needle = &recent[len - n..len];
        let mut pos = len - n;
        while pos > search_start {
            pos -= 1;
            if &recent[pos..pos + n] == needle {
                let copy_start = pos + n;
                let copy_end = (copy_start + max_k).min(len - n);
                let mut draft = Vec::with_capacity(max_k);
                for &tok in &recent[copy_start..copy_end] {
                    if tok == eos || Some(tok) == im_end {
                        break;
                    }
                    draft.push(tok);
                }
                if draft.len() >= 2 {
                    return draft;
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod diag_tests {
    use super::*;

    #[test]
    fn disk_prefix_cache_roundtrip() {
        let tmp = std::env::temp_dir().join("openphoton_test_mmap_prefix_cache.bin");
        let _ = std::fs::remove_file(&tmp);
        let mut gdn = HashMap::new();
        gdn.insert((0usize, 1usize), (vec![1.5, -2.25], vec![0.5, 3.0, -4.0]));
        let mut attn = HashMap::new();
        let mut ac = FullAttnCache::new();
        ac.sink_k = vec![0.1; 512];
        ac.sink_v = vec![0.2; 512];
        ac.local_k = vec![0.3; 512];
        ac.local_v = vec![0.4; 512];
        ac.steps = 2;
        attn.insert((0usize, 3usize), ac);

        let entry1 = PrefixCacheEntry {
            prompt_ids: vec![10, 20, 30, 40],
            mode: ExecutionMode::PhotonRecGen {
                chunk_size: 4,
                local_window: 512,
                global_interval: 1,
            },
            ple_state: PleState {
                prev: [10, 20],
                seg_pos: 4,
                conv_buf: vec![vec![1.0, 2.0]],
            },
            gdn_snapshots: gdn.clone(),
            attn_caches: attn.clone(),
            first_logits: vec![0.25, -0.75],
        };
        let entry2 = PrefixCacheEntry {
            prompt_ids: vec![99, 100, 101],
            mode: ExecutionMode::PhotonRecGen {
                chunk_size: 4,
                local_window: 512,
                global_interval: 1,
            },
            ple_state: PleState {
                prev: [99, 100],
                seg_pos: 3,
                conv_buf: vec![vec![3.0, 4.0]],
            },
            gdn_snapshots: gdn,
            attn_caches: attn,
            first_logits: Vec::new(),
        };

        let (mc1, b1) =
            MmapSysPrefixCache::upsert_and_open(&tmp, "sig-v2", None, &entry1, 2).expect("save 1");
        assert!(b1 > 64);
        let (mc2, b2) = MmapSysPrefixCache::upsert_and_open(&tmp, "sig-v2", Some(&mc1), &entry2, 2)
            .expect("save 2");
        assert!(b2 > b1);
        assert_eq!(mc2.index.entries.len(), 2);
        assert_eq!(mc2.index.entries[0].prompt_ids, vec![10, 20, 30, 40]);
        assert_eq!(mc2.index.entries[1].prompt_ids, vec![99, 100, 101]);

        let (ple, ac_map, fl) = mc2.restore_entry(0, &HashMap::new());
        assert_eq!(ple.prev, [10, 20]);
        assert_eq!(ac_map[&(0, 3)].gpu_dirty_from, 0);
        assert_eq!(ac_map[&(0, 3)].steps, 2);
        assert_eq!(fl, vec![0.25, -0.75]);
        assert!(MmapSysPrefixCache::open(&tmp, "wrong-sig").is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn system_prompt_hoists_dynamic_lines_for_prefix_cache_hits() {
        let sys_a = "You are prime-agent.\nCurrent date and time: 2026-12-05 20:19\nCurrent working directory: /tmp/a\nConversation log: /Users/mio/.prime/agent/sessions/01a24b2a-1111.jsonl\nBe concise.";
        let sys_b = "You are prime-agent.\nCurrent date and time: 2026-12-05 20:35\nCurrent working directory: /tmp/b\nConversation log: /Users/mio/.prime/agent/sessions/01a24b2a-2222.jsonl\nBe concise.";
        let tools = r#"[{"type":"function","function":{"name":"python_repl"}}]"#;
        let fa = Qwen4PhotonEngine::format_chat_prompt_with_tools(
            &[
                ("system".to_string(), sys_a.to_string()),
                ("user".to_string(), "hi".to_string()),
            ],
            Some(tools),
            false,
        );
        let fb = Qwen4PhotonEngine::format_chat_prompt_with_tools(
            &[
                ("system".to_string(), sys_b.to_string()),
                ("user".to_string(), "hello".to_string()),
            ],
            Some(tools),
            false,
        );
        let pfx_a = &fa[..fa.find("<|im_end|>").unwrap()];
        let pfx_b = &fb[..fb.find("<|im_end|>").unwrap()];
        assert_eq!(pfx_a, pfx_b, "static system prefix must be byte-identical");
        assert!(fa.contains("2026-12-05 20:19") && fa.contains("/tmp/a"));
        assert!(fb.contains("2026-12-05 20:35") && fb.contains("/tmp/b"));
    }

    #[test]
    #[ignore]
    fn diag_qwen4_gpu_looped_benchmark() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        let loop_dir = PathBuf::from("/Users/mio/work/salami/qwen4-35b-loop/sushi/default_t3");
        let t_load = Instant::now();
        let eng = Qwen4PhotonEngine::load(&dir, Some(&loop_dir)).expect("load gpu looped qwen4");
        println!("GPU load time: {:.2}s", t_load.elapsed().as_secs_f64());

        let mode = ExecutionMode::PhotonRecGen {
            local_window: 16,
            chunk_size: 4,
            global_interval: 4,
        };
        let res1 = eng
            .generate("The capital of France is", 16, mode)
            .expect("generate 1");
        let tps1 =
            (res1.prompt_tokens + res1.completion_tokens) as f64 / (res1.latency_ms / 1000.0);
        println!(
            "GPU COLD ({:.1} ms, {:.2} tok/s, prompt={} gen={}): {:?}",
            res1.latency_ms, tps1, res1.prompt_tokens, res1.completion_tokens, res1.text
        );
        assert!(
            res1.text.contains("Paris"),
            "expected 'Paris', got {:?}",
            res1.text
        );

        // Test prefix cache hit on a longer prompt sharing the prefix!
        let res2 = eng
            .generate(
                "The capital of France is Paris. The capital of Germany is",
                8,
                mode,
            )
            .expect("generate 2");
        println!(
            "GPU WARM ({:.1} ms, prompt={} gen={}, cache={:?}): {:?}",
            res2.latency_ms,
            res2.prompt_tokens,
            res2.completion_tokens,
            eng.prefix_cache_stats(),
            res2.text
        );
        assert!(
            res2.text.contains("Berlin"),
            "expected 'Berlin', got {:?}",
            res2.text
        );
    }

    #[test]
    #[ignore]
    fn diag_qwen4_batched_prefill_parity() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        let loop_dir = PathBuf::from("/Users/mio/work/salami/qwen4-35b-loop/sushi/default_t3");
        let eng = Qwen4PhotonEngine::load(&dir, Some(&loop_dir)).expect("load gpu looped qwen4");
        let parity_mode = ExecutionMode::Baseline;
        let mode = ExecutionMode::PhotonRecGen {
            local_window: 16,
            chunk_size: 4,
            global_interval: 4,
        };

        let prompt = "In European geography, the capital city of Spain is Madrid, the capital city of Italy is Rome, and the capital city of France is";
        let enc = eng.tokenizer.encode(prompt, true).expect("encode");
        let ids = enc.get_ids();
        assert!(ids.len() >= 20, "prompt too short: {}", ids.len());

        // 1. Serial M=1 prefill reference
        let num_passes = eng.loop_manifest.as_ref().map_or(1, |m| m.num_passes);
        let mut rt = eng.runtime.lock().unwrap();
        let RuntimeState {
            ref scratch,
            ref prefill,
            ref gdn_states,
            ref mut gpu_kv_states,
            ..
        } = *rt;

        let mut attn_s = HashMap::new();
        for pass in 0..num_passes {
            for l in 0..NUM_LAYERS {
                if is_full_attn(l) {
                    attn_s.insert((pass, l), FullAttnCache::new());
                }
            }
        }
        let mut ple_s = PleState::new(eng.eos_token_id);
        for gs in gdn_states.values() {
            MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
            MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
        }
        let t_serial = Instant::now();
        let mut logits_serial = Vec::new();
        for (pos, &tok) in ids.iter().enumerate() {
            if let Some(l) = eng
                .step_token_gpu(
                    tok as usize,
                    pos,
                    pos + 1 == ids.len(),
                    parity_mode,
                    scratch,
                    &mut ple_s,
                    gdn_states,
                    gpu_kv_states,
                    &mut attn_s,
                )
                .expect("serial")
            {
                logits_serial = l;
            }
        }
        let serial_ms = t_serial.elapsed().as_secs_f64() * 1000.0;

        // 2. Batched prefill_chunk_gpu
        let mut attn_b = HashMap::new();
        for pass in 0..num_passes {
            for l in 0..NUM_LAYERS {
                if is_full_attn(l) {
                    attn_b.insert((pass, l), FullAttnCache::new());
                }
            }
        }
        let mut ple_b = PleState::new(eng.eos_token_id);
        for gs in gdn_states.values() {
            MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
            MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
        }
        let t_batch = Instant::now();
        let logits_batch = eng
            .prefill_chunk_gpu(
                ids,
                0,
                true,
                parity_mode,
                scratch,
                prefill,
                &mut ple_b,
                gdn_states,
                gpu_kv_states,
                &mut attn_b,
            )
            .expect("batch")
            .expect("batch logits");
        let batch_ms = t_batch.elapsed().as_secs_f64() * 1000.0;

        let argmax_s = logits_serial
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let argmax_b = logits_batch
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let max_diff = logits_serial
            .iter()
            .zip(logits_batch.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_diff = logits_serial
            .iter()
            .zip(logits_batch.iter())
            .map(|(a, b)| (a - b).abs() as f64)
            .sum::<f64>()
            / (logits_serial.len() as f64);
        let dot: f64 = logits_serial
            .iter()
            .zip(logits_batch.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let ns: f64 = logits_serial
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = logits_batch
            .iter()
            .map(|&b| (b as f64) * (b as f64))
            .sum::<f64>()
            .sqrt();
        let cos_sim = dot / (ns * nb).max(1e-12);
        println!(
            "PARITY M={}: serial={:.1}ms ({:.1} tok/s) batch={:.1}ms ({:.1} tok/s) speedup={:.2}x | argmax_s={} ({:?}) argmax_b={} ({:?}) max_diff={:.5} mean_diff={:.5} cos={:.6}",
            ids.len(),
            serial_ms,
            ids.len() as f64 / (serial_ms / 1000.0),
            batch_ms,
            ids.len() as f64 / (batch_ms / 1000.0),
            serial_ms / batch_ms,
            argmax_s,
            eng.tokenizer.decode(&[argmax_s as u32], true).unwrap(),
            argmax_b,
            eng.tokenizer.decode(&[argmax_b as u32], true).unwrap(),
            max_diff,
            mean_diff,
            cos_sim,
        );
        assert_eq!(argmax_s, argmax_b, "top-1 token mismatch");
        assert!(
            cos_sim > 0.995,
            "logits parity too low: max_diff={max_diff}, cos={cos_sim}"
        );

        // 3. Benchmark 256-token chunk prefill speed!
        let ids256: Vec<u32> = ids.iter().copied().cycle().take(256).collect();
        for gs in gdn_states.values() {
            MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
            MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
        }
        let mut attn_256 = HashMap::new();
        for pass in 0..num_passes {
            for l in 0..NUM_LAYERS {
                if is_full_attn(l) {
                    attn_256.insert((pass, l), FullAttnCache::new());
                }
            }
        }
        let mut ple_256 = PleState::new(eng.eos_token_id);
        let t256 = Instant::now();
        eng.prefill_chunk_gpu(
            &ids256,
            0,
            false,
            mode,
            scratch,
            prefill,
            &mut ple_256,
            gdn_states,
            gpu_kv_states,
            &mut attn_256,
        )
        .expect("256 prefill");
        let ms256 = t256.elapsed().as_secs_f64() * 1000.0;
        println!(
            "PREFILL M=256: {:.1}ms ({:.1} tok/s -> 12k tokens in {:.1}s)",
            ms256,
            256.0 / (ms256 / 1000.0),
            12000.0 / (256.0 / (ms256 / 1000.0)),
        );
        drop(rt);
    }

    #[test]
    #[ignore]
    fn diag_prefill_profile_40l() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        if !dir.exists() {
            return;
        }
        let eng = Qwen4PhotonEngine::load(&dir, None).expect("load 40L base Qwen4-35B");
        eng.set_active_top_k(6);
        let mode = ExecutionMode::default_recgen();

        let mut rt = eng.runtime.lock().unwrap();
        let RuntimeState {
            ref scratch,
            ref prefill,
            ref gdn_states,
            ref mut gpu_kv_states,
            ..
        } = *rt;

        // Warm up once at M=64 so Metal shader caches & page tables are resident
        for gs in gdn_states.values() {
            MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
            MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
        }
        let mut attn = HashMap::new();
        for l in 0..NUM_LAYERS {
            if is_full_attn(l) {
                attn.insert((0usize, l), FullAttnCache::new());
            }
        }
        let mut ple = PleState::new(eng.eos_token_id);
        let warm_ids: Vec<u32> = (100u32..164u32).collect();
        let _ = eng
            .prefill_chunk_gpu(
                &warm_ids,
                0,
                false,
                mode,
                scratch,
                prefill,
                &mut ple,
                gdn_states,
                gpu_kv_states,
                &mut attn,
            )
            .unwrap();

        // Now simulate a realistic 8,192-token prefill in 32 chunks of M=256 and print profile at key positions
        for gs in gdn_states.values() {
            MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
            MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
        }
        attn.clear();
        for l in 0..NUM_LAYERS {
            if is_full_attn(l) {
                attn.insert((0usize, l), FullAttnCache::new());
            }
        }
        ple = PleState::new(eng.eos_token_id);
        let chunk_ids: Vec<u32> = (200u32..712u32).collect();
        let t_total = Instant::now();
        for c in 0..9usize {
            let start_pos = c * 512;
            let tc = Instant::now();
            eng.prefill_chunk_gpu(
                &chunk_ids,
                start_pos,
                false,
                mode,
                scratch,
                prefill,
                &mut ple,
                gdn_states,
                gpu_kv_states,
                &mut attn,
            )
            .unwrap();
            let ms = tc.elapsed().as_secs_f64() * 1000.0;
            let kv_len = attn.get(&(0, 3)).map(|a| a.len()).unwrap_or(0);
            println!(
                "CHUNK c={c:2} pos={start_pos:5} kv_len={kv_len:4} | chunk_ms={ms:7.1}ms ({:5.1} tok/s)",
                512.0 / (ms / 1000.0)
            );
        }
        let tot_s = t_total.elapsed().as_secs_f64();
        println!(
            "TOTAL 4608 tokens in {tot_s:.2}s ({:.1} eff tok/s)",
            4608.0 / tot_s
        );
        drop(rt);
    }

    #[test]
    #[ignore]
    fn diag_decode_profile_40l() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        if !dir.exists() {
            return;
        }
        let eng = Qwen4PhotonEngine::load(&dir, None).expect("load 40L base Qwen4-35B");
        eng.set_active_top_k(6);
        let mode = ExecutionMode::default_recgen();

        let mut rt = eng.runtime.lock().unwrap();
        let RuntimeState {
            ref scratch,
            ref gdn_states,
            ref mut gpu_kv_states,
            ..
        } = *rt;

        for gs in gdn_states.values() {
            MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
            MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
        }
        let mut attn = HashMap::new();
        for l in 0..NUM_LAYERS {
            if is_full_attn(l) {
                attn.insert((0usize, l), FullAttnCache::new());
            }
        }
        let mut ple = PleState::new(eng.eos_token_id);

        // Warmup 8 tokens
        for pos in 0..8usize {
            let _ = eng
                .step_token_gpu(
                    100 + pos,
                    pos,
                    true,
                    mode,
                    scratch,
                    &mut ple,
                    gdn_states,
                    gpu_kv_states,
                    &mut attn,
                )
                .unwrap();
        }

        // Measure 32 consecutive M=1 decode steps (no logits vs with logits)
        let t_with = Instant::now();
        for i in 0..32usize {
            let _ = eng
                .step_token_gpu(
                    200 + i,
                    8 + i,
                    true,
                    mode,
                    scratch,
                    &mut ple,
                    gdn_states,
                    gpu_kv_states,
                    &mut attn,
                )
                .unwrap();
        }
        let ms_with = t_with.elapsed().as_secs_f64() * 1000.0 / 32.0;

        let t_nolm = Instant::now();
        for i in 0..32usize {
            let _ = eng
                .step_token_gpu(
                    300 + i,
                    40 + i,
                    false,
                    mode,
                    scratch,
                    &mut ple,
                    gdn_states,
                    gpu_kv_states,
                    &mut attn,
                )
                .unwrap();
        }
        let ms_nolm = t_nolm.elapsed().as_secs_f64() * 1000.0 / 32.0;

        println!(
            "DECODE M=1 (top_k=6, kv~40): total={ms_with:.2} ms/tok ({:.1} tok/s) | backbone={ms_nolm:.2} ms/tok | lm_head={:.2} ms/tok",
            1000.0 / ms_with,
            ms_with - ms_nolm,
        );

        // Detailed per-component GPU micro-profile (average over 8 tokens)
        let mut t_gdn_ms = 0.0f64;
        let mut t_full_ms = 0.0f64;
        let mut t_moe_ms = 0.0f64;
        for step in 0..8usize {
            for l in 0..NUM_LAYERS {
                let layer = &eng.layers[l];
                let cmd = eng.gpu.new_command_buffer().unwrap();
                let enc = cmd.compute_command_encoder_no_fence();
                let tp = Instant::now();
                match layer.attn {
                    AttnOff::Gdn {
                        qkv,
                        z,
                        a,
                        b,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    } => {
                        let gs = gdn_states.get(&(0, l)).unwrap();
                        eng.encode_hc_read_gpu(&enc, layer.hc_attn, scratch);
                        eng.encode_gdn_core_gpu(
                            &enc, qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, out_proj, gs,
                            scratch,
                        );
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();
                        t_gdn_ms += tp.elapsed().as_secs_f64() * 1000.0;
                    }
                    AttnOff::Full {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                    } => {
                        let pbuf = Some((&scratch.partials, 0usize));
                        eng.encode_hc_read_gpu(&enc, layer.hc_attn, scratch);
                        eng.gpu.encode_stq_spec1(
                            &enc,
                            &scratch.x_in,
                            0,
                            &scratch.sc,
                            &eng.trunk_stq.buf,
                            q_proj.trellis,
                            &eng.trunk_stq.buf,
                            q_proj.suh,
                            &eng.trunk_stq.buf,
                            q_proj.svh,
                            &scratch.qkv,
                            0,
                            pbuf,
                            HIDDEN,
                            8192,
                            q_proj.n,
                            1,
                        );
                        eng.gpu.encode_stq_spec1(
                            &enc,
                            &scratch.x_in,
                            0,
                            &scratch.sc,
                            &eng.trunk_stq.buf,
                            k_proj.trellis,
                            &eng.trunk_stq.buf,
                            k_proj.suh,
                            &eng.trunk_stq.buf,
                            k_proj.svh,
                            &scratch.k_512,
                            0,
                            pbuf,
                            HIDDEN,
                            512,
                            k_proj.n,
                            1,
                        );
                        eng.gpu.encode_stq_spec1(
                            &enc,
                            &scratch.x_in,
                            0,
                            &scratch.sc,
                            &eng.trunk_stq.buf,
                            v_proj.trellis,
                            &eng.trunk_stq.buf,
                            v_proj.suh,
                            &eng.trunk_stq.buf,
                            v_proj.svh,
                            &scratch.v_512,
                            0,
                            pbuf,
                            HIDDEN,
                            512,
                            v_proj.n,
                            1,
                        );
                        let gkv = gpu_kv_states.get(&(0, l)).unwrap();
                        eng.gpu.encode_full_attn_qkv_rope_append(
                            &enc,
                            &scratch.qkv,
                            &scratch.k_512,
                            &scratch.v_512,
                            &eng.trunk.buf,
                            q_norm,
                            k_norm,
                            &scratch.z,
                            &scratch.gdn_y,
                            &gkv.k_buf,
                            &gkv.v_buf,
                            &gkv.k_scale,
                            &gkv.v_scale,
                            80 + step,
                            40,
                            RMS_EPS,
                            ROPE_THETA,
                            false,
                        );
                        eng.gpu.encode_full_attn_decode_gqa(
                            &enc,
                            &scratch.z,
                            &scratch.gdn_y,
                            &gkv.k_buf,
                            &gkv.v_buf,
                            &gkv.k_scale,
                            &gkv.v_scale,
                            &scratch.partials,
                            &scratch.router_256,
                            &scratch.k_512,
                            &scratch.x_in,
                            41,
                            1.0 / (FULL_HEAD_DIM as f32).sqrt(),
                        );
                        eng.gpu.encode_stq_spec1(
                            &enc,
                            &scratch.x_in,
                            0,
                            &scratch.sc,
                            &eng.trunk_stq.buf,
                            o_proj.trellis,
                            &eng.trunk_stq.buf,
                            o_proj.suh,
                            &eng.trunk_stq.buf,
                            o_proj.svh,
                            &scratch.out_2048,
                            0,
                            pbuf,
                            4096,
                            HIDDEN,
                            o_proj.n,
                            1,
                        );
                        eng.gpu.encode_hc_write(
                            &enc,
                            &scratch.stream4,
                            &scratch.out_2048,
                            &scratch.hc_inj,
                        );
                        enc.end_encoding();
                        cmd.commit();
                        cmd.wait_until_completed();
                        t_full_ms += tp.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                let cmd2 = eng.gpu.new_command_buffer().unwrap();
                let enc2 = cmd2.compute_command_encoder_no_fence();
                let tm = Instant::now();
                eng.encode_moe_block_gpu(&enc2, l, layer, scratch);
                enc2.end_encoding();
                cmd2.commit();
                cmd2.wait_until_completed();
                t_moe_ms += tm.elapsed().as_secs_f64() * 1000.0;
            }
        }
        println!(
            "DECODE BREAKDOWN (avg/tok): 30x_GDN={:.2}ms | 10x_Full={:.2}ms | 40x_MoE(sh+6exp)={:.2}ms | lm_head={:.2}ms",
            t_gdn_ms / 8.0,
            t_full_ms / 8.0,
            t_moe_ms / 8.0,
            ms_with - ms_nolm,
        );
        drop(rt);
    }

    #[test]
    #[ignore]
    fn diag_spec_verify_and_gdn_profile() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        if !dir.exists() {
            return;
        }
        let eng = Qwen4PhotonEngine::load(&dir, None).expect("load 40L base Qwen4-35B");
        eng.set_active_top_k(6);
        let mode = ExecutionMode::default_recgen();

        let mut rt = eng.runtime.lock().unwrap();
        let RuntimeState {
            ref scratch,
            ref prefill,
            ref gdn_states,
            ref mut gpu_kv_states,
            ..
        } = *rt;

        for gs in gdn_states.values() {
            MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
            MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
        }
        let mut attn = HashMap::new();
        for l in 0..NUM_LAYERS {
            if is_full_attn(l) {
                attn.insert((0usize, l), FullAttnCache::new());
            }
        }
        let mut ple = PleState::new(eng.eos_token_id);

        // Warmup
        let warm: Vec<u32> = (100u32..164u32).collect();
        let _ = eng
            .prefill_chunk_gpu(
                &warm,
                0,
                true,
                mode,
                scratch,
                prefill,
                &mut ple,
                gdn_states,
                gpu_kv_states,
                &mut attn,
            )
            .unwrap();

        // 1. Measure M=1, M=2, M=4, M=6, M=8 verify step latency!
        for &m in &[1usize, 2, 4, 6, 8] {
            let ids: Vec<u32> = (200u32..200u32 + m as u32).collect();
            let t0 = Instant::now();
            let iters = 8usize;
            for it in 0..iters {
                if m == 1 {
                    let _ = eng
                        .step_token_gpu(
                            ids[0] as usize,
                            64 + it,
                            true,
                            mode,
                            scratch,
                            &mut ple,
                            gdn_states,
                            gpu_kv_states,
                            &mut attn,
                        )
                        .unwrap();
                } else {
                    let _ = eng
                        .prefill_chunk_gpu(
                            &ids,
                            64 + it * m,
                            true,
                            mode,
                            scratch,
                            prefill,
                            &mut ple,
                            gdn_states,
                            gpu_kv_states,
                            &mut attn,
                        )
                        .unwrap();
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!(
                "VERIFY M={m}: {ms:6.2} ms/step ({:5.1} ms/tok, peak {:5.1} tok/s if all accepted)",
                ms / m as f64,
                (m as f64) * 1000.0 / ms
            );
        }

        // 2. Sub-profile 30x GDN + 40x Shared Expert at M=512:
        //    How much is hc_read + stq projections vs gdn_seq vs moe_shared?
        let m = 512usize;
        let mut t_hc = 0.0f64;
        let mut t_gdn_proj = 0.0f64;
        let mut t_gdn_seq = 0.0f64;
        let mut t_sh = 0.0f64;
        for l in 0..NUM_LAYERS {
            let layer = &eng.layers[l];
            if let AttnOff::Gdn {
                qkv,
                z,
                a,
                b,
                conv_w,
                a_log,
                dt_bias,
                norm_w,
                out_proj,
            } = layer.attn
            {
                let gs = gdn_states.get(&(0, l)).unwrap();
                // hc_read
                let tp = Instant::now();
                let cmd = eng.gpu.new_command_buffer().unwrap();
                let enc = cmd.compute_command_encoder_no_fence();
                eng.encode_hc_read_batch_gpu(&enc, layer.hc_attn, prefill, m);
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                t_hc += tp.elapsed().as_secs_f64() * 1000.0;

                // qkv + z + a + b + out_proj (STQ + MLX8)
                let tp = Instant::now();
                let cmd = eng.gpu.new_command_buffer().unwrap();
                let enc = cmd.compute_command_encoder_no_fence();
                eng.gpu.encode_stq_spec1_prefill(
                    &enc,
                    &prefill.x_in,
                    &prefill.sc,
                    &eng.trunk_stq.buf,
                    qkv.trellis,
                    &eng.trunk_stq.buf,
                    qkv.suh,
                    &eng.trunk_stq.buf,
                    qkv.svh,
                    &prefill.y_raw,
                    &prefill.qkv,
                    HIDDEN,
                    GDN_CONV_DIM,
                    qkv.n,
                    m,
                );
                eng.gpu.encode_stq_spec1_prefill(
                    &enc,
                    &prefill.x_in,
                    &prefill.sc,
                    &eng.trunk_stq.buf,
                    z.trellis,
                    &eng.trunk_stq.buf,
                    z.suh,
                    &eng.trunk_stq.buf,
                    z.svh,
                    &prefill.y_raw,
                    &prefill.z,
                    HIDDEN,
                    4096,
                    z.n,
                    m,
                );
                eng.gpu.encode_mlx_8bit(
                    &enc,
                    &prefill.x_in,
                    0,
                    &eng.trunk.buf,
                    a.weight,
                    &eng.trunk.buf,
                    a.scales,
                    &eng.trunk.buf,
                    a.biases,
                    &prefill.a,
                    0,
                    HIDDEN,
                    32,
                    m,
                    1.0,
                );
                eng.gpu.encode_mlx_8bit(
                    &enc,
                    &prefill.x_in,
                    0,
                    &eng.trunk.buf,
                    b.weight,
                    &eng.trunk.buf,
                    b.scales,
                    &eng.trunk.buf,
                    b.biases,
                    &prefill.b,
                    0,
                    HIDDEN,
                    32,
                    m,
                    1.0,
                );
                eng.gpu.encode_stq_spec1_prefill(
                    &enc,
                    &prefill.gdn_y,
                    &prefill.sc,
                    &eng.trunk_stq.buf,
                    out_proj.trellis,
                    &eng.trunk_stq.buf,
                    out_proj.suh,
                    &eng.trunk_stq.buf,
                    out_proj.svh,
                    &prefill.y_raw,
                    &prefill.out_2048,
                    4096,
                    HIDDEN,
                    out_proj.n,
                    m,
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                t_gdn_proj += tp.elapsed().as_secs_f64() * 1000.0;

                // gdn_seq only
                let tp = Instant::now();
                let cmd = eng.gpu.new_command_buffer().unwrap();
                let enc = cmd.compute_command_encoder_no_fence();
                eng.gpu.encode_gdn_seq(
                    &enc,
                    &prefill.qkv,
                    &prefill.y_raw,
                    &prefill.z,
                    &prefill.a,
                    &prefill.b,
                    &eng.trunk.buf,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    &gs.conv_buf,
                    &gs.state_s,
                    &prefill.gdn_y,
                    m,
                    RMS_EPS,
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                t_gdn_seq += tp.elapsed().as_secs_f64() * 1000.0;

                // moe_shared
                let tp = Instant::now();
                let cmd = eng.gpu.new_command_buffer().unwrap();
                let enc = cmd.compute_command_encoder_no_fence();
                eng.encode_moe_shared_batch_gpu(&enc, layer, prefill, m);
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                t_sh += tp.elapsed().as_secs_f64() * 1000.0;
            }
        }
        println!(
            "GDN+SH SUB-PROFILE (M=512, 30L): hc_read={t_hc:.1}ms | gdn_stq_projs={t_gdn_proj:.1}ms | gdn_seq={t_gdn_seq:.1}ms | moe_shared={t_sh:.1}ms"
        );
        drop(rt);
    }

    #[test]
    #[ignore]
    fn diag_h1_unet_quality_and_speed() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        if !dir.exists() {
            return;
        }
        let eng = Qwen4PhotonEngine::load(&dir, None).expect("load base Qwen4-35B");
        let prompts = [
            "What is the capital of France? Reply in one short sentence.",
            "Fix the bug in pkg/calc.py so divide(a, b) returns None when b == 0:\n```python\ndef divide(a, b):\n    return a / b\n```",
            "Available tools: python_repl. To call a tool output <tool_call><function=python_repl><parameter=code>...</parameter></function></tool_call>. Use python_repl to compute 17 * 23.",
        ];
        let mode = ExecutionMode::PhotonRecGen {
            chunk_size: 4,
            local_window: 512,
            global_interval: 1,
        };

        for k in [8usize, 6, 4, 2] {
            eng.set_active_top_k(k);
            println!("\n=== 40L Qwen4-35B + PHOTON RecGen | active_top_k={k} ===");
            for (pi, p_txt) in prompts.iter().enumerate() {
                let chat = Qwen4PhotonEngine::format_chat_prompt(&[(
                    "user".to_string(),
                    (*p_txt).to_string(),
                )]);
                let t0 = Instant::now();
                let res = eng
                    .generate_stream(
                        &chat,
                        48,
                        mode,
                        &SamplingParams {
                            temperature: 0.0,
                            ..Default::default()
                        },
                        |_| true,
                    )
                    .expect("gen");
                let tot_ms = t0.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "  P{pi} | tot={tot_ms:.0}ms | gen={} tok ({:.1} tok/s) | out={:?}",
                    res.completion_tokens,
                    res.completion_tokens as f64 / (tot_ms / 1000.0).max(1e-6),
                    res.text
                );
            }
            // Benchmark M=256 prefill at this top_k!
            let mut rt = eng.runtime.lock().unwrap();
            let RuntimeState {
                ref scratch,
                ref prefill,
                ref gdn_states,
                ref mut gpu_kv_states,
                ..
            } = *rt;
            let ids256: Vec<u32> = (100u32..356u32).collect();
            for gs in gdn_states.values() {
                MetalGpuContext::zero_bytes(&gs.conv_buf, 4 * GDN_CONV_DIM * 4);
                MetalGpuContext::zero_bytes(&gs.state_s, 32 * 128 * 128 * 4);
            }
            let mut attn = HashMap::new();
            for l in 0..NUM_LAYERS {
                if is_full_attn(l) {
                    attn.insert((0usize, l), FullAttnCache::new());
                }
            }
            let mut ple = PleState::new(eng.eos_token_id);
            let t256 = Instant::now();
            eng.prefill_chunk_gpu(
                &ids256,
                0,
                false,
                mode,
                scratch,
                prefill,
                &mut ple,
                gdn_states,
                gpu_kv_states,
                &mut attn,
            )
            .expect("256 prefill");
            let ms256 = t256.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  PREFILL M=256 (k={k}): {ms256:.1}ms ({:.1} tok/s -> 12.8k in {:.1}s)",
                256.0 / (ms256 / 1000.0),
                12800.0 / (256.0 / (ms256 / 1000.0)),
            );
        }
    }

    #[test]
    fn prompt_lookup_draft_matches_longest_recent_suffix() {
        let eos = 248_044u32;
        let im_end = Some(248_045u32);
        // Suffix [30, 40, 50] appeared earlier followed by [60, 70, 80, 90]
        let ctx = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 30, 40, 50];
        assert_eq!(
            prompt_lookup_draft(&ctx, 4, eos, im_end),
            vec![60, 70, 80, 90]
        );
        // Prefers the MOST RECENT occurrence when a suffix appears twice
        let ctx2 = vec![
            1, 2, 3, 100, 101, 102, 9, 1, 2, 3, 200, 201, 202, 8, 1, 2, 3,
        ];
        assert_eq!(
            prompt_lookup_draft(&ctx2, 3, eos, im_end),
            vec![200, 201, 202]
        );
        // Stops cleanly before EOS / <|im_end|>
        let ctx3 = vec![1, 2, 3, 50, 51, eos, 52, 9, 1, 2, 3];
        assert_eq!(prompt_lookup_draft(&ctx3, 4, eos, im_end), vec![50, 51]);
        // No match returns empty
        let ctx4 = vec![1, 2, 3, 4, 5, 6, 7];
        assert!(prompt_lookup_draft(&ctx4, 4, eos, im_end).is_empty());
    }

    #[test]
    #[ignore]
    fn diag_spec_decode_parity_and_speed() {
        let dir = PathBuf::from("/Users/mio/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw");
        if !dir.exists() {
            return;
        }
        let eng = Qwen4PhotonEngine::load(&dir, None).expect("load Qwen4-35B");
        let mode = ExecutionMode::PhotonRecGen {
            chunk_size: 4,
            local_window: 512,
            global_interval: 1,
        };
        let prompt_txt = "Repeat the following Python function verbatim, changing only the bug so divide(a, b) returns None when b == 0:\n```python\ndef compute_ratios(items):\n    results = []\n    for name, numerator, denominator in items:\n        ratio = numerator / denominator\n        results.append((name, ratio))\n    return results\n```";
        let chat =
            Qwen4PhotonEngine::format_chat_prompt(&[("user".to_string(), prompt_txt.to_string())]);
        let sampling = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };

        // 1. Baseline (spec_k = 0)
        eng.set_spec_k(0);
        let t0 = Instant::now();
        let base = eng
            .generate_stream(&chat, 96, mode, &sampling, |_| true)
            .expect("baseline gen");
        let base_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 2. Lossless Prompt-Lookup Speculative Decoding (spec_k = 4)
        eng.set_spec_k(4);
        let t1 = Instant::now();
        let spec = eng
            .generate_stream(&chat, 96, mode, &sampling, |_| true)
            .expect("spec gen");
        let spec_ms = t1.elapsed().as_secs_f64() * 1000.0;

        println!(
            "SPEC-DECODE BENCH (96 tok) | base(k=0)={base_ms:.0}ms ({:.1} tok/s, {} tok) | spec(k=4)={spec_ms:.0}ms ({:.1} tok/s, {} tok) | speedup={:.2}x",
            base.completion_tokens as f64 / (base_ms / 1000.0).max(1e-6),
            base.completion_tokens,
            spec.completion_tokens as f64 / (spec_ms / 1000.0).max(1e-6),
            spec.completion_tokens,
            base_ms / spec_ms.max(1e-6),
        );
        println!("BASE OUT: {:?}", base.text);
        println!("SPEC OUT: {:?}", spec.text);
        assert_eq!(
            base.text, spec.text,
            "Speculative decoding must be 100% lossless (identical greedy output)!"
        );
    }
}
