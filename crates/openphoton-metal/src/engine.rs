//! Real Apple Silicon Metal-accelerated Llama & PHOTON-converted inference engine.
//!
//! Loads real HuggingFace `safetensors` Llama-family Instruct models (e.g. `SmolLM2-135M-Instruct`)
//! onto Metal GPU and executes:
//! - `ExecutionMode::Baseline`: full O(T) KV cache across all layers.
//! - `ExecutionMode::PhotonRecGen`: hierarchical PHOTON converted execution combining
//!   bounded-window local layers (O(1) KV) with chunk-compressed global layers (O(T / C) KV).
//! - `ExecutionMode::PhotonHierGen`: intermediate multi-resolution hierarchical cache mode.

use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, IndexOp, Module, Result, Tensor};
use candle_nn::{linear_no_bias, rms_norm, Linear, RmsNorm, VarBuilder};
use openphoton_core::KvStats;
use tokenizers::Tokenizer;

use crate::config::LlamaHfConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Standard flat Transformer with full O(T) KV cache across every layer.
    Baseline,
    /// PHOTON Hierarchical Converted mode (`RecGen`):
    /// - Most layers use strictly bounded local window `local_window` (O(1) KV).
    /// - Every `global_interval`-th layer compresses older KV history by chunk stride `chunk_size`
    ///   while keeping exact recent tokens inside `local_window`.
    PhotonRecGen {
        local_window: usize,
        chunk_size: usize,
        global_interval: usize,
    },
    /// Multi-resolution hierarchical mode (`HierGen`) with denser global checkpoints.
    PhotonHierGen {
        local_window: usize,
        chunk_size: usize,
        global_interval: usize,
    },
}

impl ExecutionMode {
    pub fn default_recgen() -> Self {
        Self::PhotonRecGen {
            local_window: 128,
            chunk_size: 4,
            global_interval: 5, // 6 global compressed layers + 24 bounded-local layers out of 30
        }
    }

    pub fn default_hiergen() -> Self {
        Self::PhotonHierGen {
            local_window: 256,
            chunk_size: 2,
            global_interval: 3, // 10 global compressed layers + 20 bounded-local layers out of 30
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub latency_ms: f64,
    pub kv_stats: KvStats,
}

struct LlamaLayer {
    input_layernorm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    post_attention_layernorm: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

/// Per-layer KV cache with exact telemetry and optional PHOTON bounded-local / chunk-compressed storage.
struct MetalLayerCache {
    /// First `SINK_TOKENS` (4) attention-sink KV states preserved for softmax stability.
    sink_k: Option<Tensor>,
    sink_v: Option<Tensor>,
    k: Option<Tensor>,
    v: Option<Tensor>,
    /// Compressed coarse chunks stored for history older than `local_window` (global layers only).
    coarse_k: Option<Tensor>,
    coarse_v: Option<Tensor>,
    peak_elements: usize,
    cumulative_reads: usize,
    steps: usize,
}

const SINK_TOKENS: usize = 4;

impl MetalLayerCache {
    fn new() -> Self {
        Self {
            sink_k: None,
            sink_v: None,
            k: None,
            v: None,
            coarse_k: None,
            coarse_v: None,
            peak_elements: 0,
            cumulative_reads: 0,
            steps: 0,
        }
    }

    fn current_elements(&self) -> usize {
        let mut total = 0usize;
        for t in [
            &self.sink_k,
            &self.sink_v,
            &self.k,
            &self.v,
            &self.coarse_k,
            &self.coarse_v,
        ]
        .into_iter()
        .flatten()
        {
            total += t.elem_count();
        }
        total
    }

    fn update_telemetry(
        &mut self,
        attn_k_len: usize,
        q_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) {
        let cur = self.current_elements();
        if cur > self.peak_elements {
            self.peak_elements = cur;
        }
        // Each query token reads K and V across all cached positions visible to it.
        self.cumulative_reads += 2 * q_len * attn_k_len * n_kv_heads * head_dim;
        self.steps += q_len;
    }
}

/// Precomputed RoPE cos/sin tables on Metal GPU.
struct RopeCache {
    cos: Tensor, // [max_pos, head_dim / 2]
    sin: Tensor, // [max_pos, head_dim / 2]
}

impl RopeCache {
    fn new(
        max_pos: usize,
        head_dim: usize,
        theta: f32,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let mut cos_v = Vec::with_capacity(max_pos * half);
        let mut sin_v = Vec::with_capacity(max_pos * half);
        for pos in 0..max_pos {
            for &f in &inv_freq {
                let angle = (pos as f32) * f;
                cos_v.push(angle.cos());
                sin_v.push(angle.sin());
            }
        }
        let cos = Tensor::from_vec(cos_v, (max_pos, half), device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin_v, (max_pos, half), device)?.to_dtype(dtype)?;
        Ok(Self { cos, sin })
    }

    /// Applies HuggingFace half-split RoPE to `x: [1, n_heads, seq_len, head_dim]`.
    fn apply(&self, x: &Tensor, pos_offset: usize) -> Result<Tensor> {
        let (_b, _h, seq_len, hd) = x.dims4()?;
        let half = hd / 2;
        let cos = self
            .cos
            .narrow(0, pos_offset, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let sin = self
            .sin
            .narrow(0, pos_offset, seq_len)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[&r1, &r2], 3)
    }
}

/// Real Metal-accelerated Llama + PHOTON-converted inference engine.
pub struct MetalPhotonEngine {
    pub cfg: LlamaHfConfig,
    pub device: Device,
    pub dtype: DType,
    pub tokenizer: Tokenizer,
    embed_weight: Tensor,
    layers: Vec<LlamaLayer>,
    norm: RmsNorm,
    lm_head_weight: Tensor,
    rope: RopeCache,
    im_end_id: Option<u32>,
}

impl MetalPhotonEngine {
    /// Loads a HuggingFace Llama-architecture directory (`config.json`, `tokenizer.json`,
    /// `model.safetensors`) onto Apple Silicon Metal GPU (falling back to CPU if unavailable).
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| candle_core::Error::Msg(format!("read config.json: {e}")))?;
        let cfg: LlamaHfConfig = serde_json::from_str(&cfg_str)
            .map_err(|e| candle_core::Error::Msg(format!("parse config.json: {e}")))?;

        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| candle_core::Error::Msg(format!("load tokenizer.json: {e}")))?;
        let im_end_id = tokenizer.token_to_id("<|im_end|>");

        let device = Device::new_metal(0).unwrap_or(Device::Cpu);
        let dtype = DType::F32;

        let safetensors_path = dir.join("model.safetensors");
        let tensors = candle_core::safetensors::load(&safetensors_path, &device)?;
        let vb = VarBuilder::from_tensors(tensors, dtype, &device);

        let embed_weight = vb.get(
            (cfg.vocab_size, cfg.hidden_size),
            "model.embed_tokens.weight",
        )?;
        let lm_head_weight = if cfg.tie_word_embeddings {
            embed_weight.clone()
        } else {
            vb.get((cfg.vocab_size, cfg.hidden_size), "lm_head.weight")?
        };
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("model.norm"))?;

        let hd = cfg.head_dim();
        let kv_dim = cfg.num_key_value_heads * hd;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = vb.pp(format!("model.layers.{i}"));
            let ap = lp.pp("self_attn");
            let mp = lp.pp("mlp");
            layers.push(LlamaLayer {
                input_layernorm: rms_norm(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    lp.pp("input_layernorm"),
                )?,
                q_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, ap.pp("q_proj"))?,
                k_proj: linear_no_bias(cfg.hidden_size, kv_dim, ap.pp("k_proj"))?,
                v_proj: linear_no_bias(cfg.hidden_size, kv_dim, ap.pp("v_proj"))?,
                o_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, ap.pp("o_proj"))?,
                post_attention_layernorm: rms_norm(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    lp.pp("post_attention_layernorm"),
                )?,
                gate_proj: linear_no_bias(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    mp.pp("gate_proj"),
                )?,
                up_proj: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, mp.pp("up_proj"))?,
                down_proj: linear_no_bias(
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    mp.pp("down_proj"),
                )?,
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: hd,
            });
        }

        let max_pos = cfg.max_position_embeddings.min(8192);
        let rope = RopeCache::new(max_pos, hd, cfg.rope_theta, dtype, &device)?;

        Ok(Self {
            cfg,
            device,
            dtype,
            tokenizer,
            embed_weight,
            layers,
            norm,
            lm_head_weight,
            rope,
            im_end_id,
        })
    }

    /// Formats OpenAI chat messages `(role, content)` into ChatML prompt.
    pub fn format_chat_prompt(messages: &[(String, String)]) -> String {
        let mut out = String::new();
        let has_system = messages.iter().any(|(r, _)| r == "system");
        if !has_system {
            out.push_str("<|im_start|>system\nYou are a helpful AI assistant powered by OpenPhoton.<|im_end|>\n");
        }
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

    /// Runs full prefill + autoregressive generation on Metal GPU in the requested `ExecutionMode`.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        mode: ExecutionMode,
        max_context: usize,
    ) -> Result<GenerationResult> {
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| candle_core::Error::Msg(format!("tokenize error: {e}")))?;
        let mut prompt_ids: Vec<u32> = enc.get_ids().to_vec();
        if prompt_ids.is_empty() {
            prompt_ids.push(1);
        }
        let max_ctx = max_context.min(self.cfg.max_position_embeddings - max_new_tokens - 1);
        if prompt_ids.len() > max_ctx {
            prompt_ids = prompt_ids[prompt_ids.len() - max_ctx..].to_vec();
        }
        let prompt_len = prompt_ids.len();

        let mut caches: Vec<MetalLayerCache> = (0..self.layers.len())
            .map(|_| MetalLayerCache::new())
            .collect();

        let t0 = Instant::now();

        // Prefill
        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut next_tok = self.forward_step(&prompt_ids, 0, &mut caches, mode, &generated)?;

        for pos in (prompt_len..).take(max_new_tokens) {
            if next_tok == self.cfg.eos_token_id || Some(next_tok) == self.im_end_id {
                break;
            }
            generated.push(next_tok);
            if generated.len() >= max_new_tokens {
                break;
            }
            next_tok = self.forward_step(&[next_tok], pos, &mut caches, mode, &generated)?;
        }

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| candle_core::Error::Msg(format!("decode error: {e}")))?;

        let mut kv_stats = KvStats::default();
        for c in &caches {
            kv_stats.current_elements_stored += c.current_elements();
            kv_stats.peak_elements_stored += c.peak_elements;
            kv_stats.cumulative_elements_read += c.cumulative_reads;
            kv_stats.total_steps = kv_stats.total_steps.max(c.steps);
        }

        Ok(GenerationResult {
            text,
            prompt_tokens: prompt_len,
            completion_tokens: generated.len(),
            latency_ms,
            kv_stats,
        })
    }

    fn forward_step(
        &self,
        token_ids: &[u32],
        pos_offset: usize,
        caches: &mut [MetalLayerCache],
        mode: ExecutionMode,
        recent_tokens: &[u32],
    ) -> Result<u32> {
        let seq_len = token_ids.len();
        let ids_t = Tensor::from_slice(token_ids, (seq_len,), &self.device)?;
        let mut x = self.embed_weight.index_select(&ids_t, 0)?.unsqueeze(0)?; // [1, T, D]

        for (layer_idx, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            x = self.forward_layer(layer, layer_idx, &x, pos_offset, cache, mode)?;
        }

        let x = self.norm.forward(&x)?;
        let last = x.i((0, seq_len - 1, ..))?.unsqueeze(0)?; // [1, D]
        let logits = last.matmul(&self.lm_head_weight.t()?)?.squeeze(0)?; // [V]
        if recent_tokens.is_empty() {
            logits.argmax(0)?.to_scalar::<u32>()
        } else {
            // Apply mild repetition penalty (1.15) over the last 64 generated tokens
            let mut vals: Vec<f32> = logits.to_vec1()?;
            let start = recent_tokens.len().saturating_sub(64);
            for &tok in &recent_tokens[start..] {
                let idx = tok as usize;
                if idx < vals.len() {
                    if vals[idx] > 0.0 {
                        vals[idx] /= 1.15;
                    } else {
                        vals[idx] *= 1.15;
                    }
                }
            }
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in vals.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            Ok(best_i)
        }
    }

    fn forward_layer(
        &self,
        layer: &LlamaLayer,
        layer_idx: usize,
        x: &Tensor,
        pos_offset: usize,
        cache: &mut MetalLayerCache,
        mode: ExecutionMode,
    ) -> Result<Tensor> {
        let (b, seq_len, _d) = x.dims3()?;
        let h = layer.input_layernorm.forward(x)?;

        let q = layer
            .q_proj
            .forward(&h)?
            .reshape((b, seq_len, layer.n_heads, layer.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = layer
            .k_proj
            .forward(&h)?
            .reshape((b, seq_len, layer.n_kv_heads, layer.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = layer
            .v_proj
            .forward(&h)?
            .reshape((b, seq_len, layer.n_kv_heads, layer.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.rope.apply(&q, pos_offset)?;
        let k = self.rope.apply(&k, pos_offset)?;

        // Append to exact local cache
        let (k_cat, v_cat) = match (&cache.k, &cache.v) {
            (Some(pk), Some(pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
            _ => (k, v),
        };

        // Apply PHOTON hierarchical KV compression / bounded local windowing based on mode & layer
        let (k_attn, v_attn) = match mode {
            ExecutionMode::Baseline => {
                cache.k = Some(k_cat.clone());
                cache.v = Some(v_cat.clone());
                (k_cat, v_cat)
            }
            ExecutionMode::PhotonRecGen {
                local_window,
                chunk_size,
                global_interval,
            }
            | ExecutionMode::PhotonHierGen {
                local_window,
                chunk_size,
                global_interval,
            } => {
                let is_global = (layer_idx + 1).is_multiple_of(global_interval);
                let total_local = k_cat.dim(2)?;

                if seq_len > 1 {
                    // Prefill: attend cleanly over exact prompt tokens, then compress cache for decode!
                    if total_local > local_window + SINK_TOKENS {
                        cache.sink_k = Some(k_cat.narrow(2, 0, SINK_TOKENS)?.contiguous()?);
                        cache.sink_v = Some(v_cat.narrow(2, 0, SINK_TOKENS)?.contiguous()?);
                        let middle_start = SINK_TOKENS;
                        let keep_start = total_local - local_window;
                        let middle_len = keep_start - middle_start;
                        let keep_k = k_cat.narrow(2, keep_start, local_window)?.contiguous()?;
                        let keep_v = v_cat.narrow(2, keep_start, local_window)?.contiguous()?;
                        if is_global && middle_len >= chunk_size {
                            let n_chunks = middle_len / chunk_size;
                            let used = n_chunks * chunk_size;
                            let ck =
                                compress_chunks(&k_cat.narrow(2, middle_start, used)?, chunk_size)?;
                            let cv =
                                compress_chunks(&v_cat.narrow(2, middle_start, used)?, chunk_size)?;
                            cache.coarse_k = Some(ck);
                            cache.coarse_v = Some(cv);
                        }
                        cache.k = Some(keep_k);
                        cache.v = Some(keep_v);
                    } else {
                        cache.k = Some(k_cat.clone());
                        cache.v = Some(v_cat.clone());
                    }
                    (k_cat, v_cat)
                } else {
                    // Incremental decode step: maintain strictly bounded local window + sinks + chunked coarse KV!
                    if total_local > local_window {
                        if is_global && total_local >= local_window + chunk_size {
                            let oldest_k = k_cat.narrow(2, 0, chunk_size)?;
                            let oldest_v = v_cat.narrow(2, 0, chunk_size)?;
                            let new_ck = compress_chunks(&oldest_k, chunk_size)?;
                            let new_cv = compress_chunks(&oldest_v, chunk_size)?;
                            cache.coarse_k = Some(match &cache.coarse_k {
                                Some(prev) => Tensor::cat(&[prev, &new_ck], 2)?,
                                None => new_ck,
                            });
                            cache.coarse_v = Some(match &cache.coarse_v {
                                Some(prev) => Tensor::cat(&[prev, &new_cv], 2)?,
                                None => new_cv,
                            });
                            cache.k = Some(
                                k_cat
                                    .narrow(2, chunk_size, total_local - chunk_size)?
                                    .contiguous()?,
                            );
                            cache.v = Some(
                                v_cat
                                    .narrow(2, chunk_size, total_local - chunk_size)?
                                    .contiguous()?,
                            );
                        } else if !is_global {
                            let drop_n = total_local - local_window;
                            cache.k = Some(k_cat.narrow(2, drop_n, local_window)?.contiguous()?);
                            cache.v = Some(v_cat.narrow(2, drop_n, local_window)?.contiguous()?);
                        } else {
                            cache.k = Some(k_cat);
                            cache.v = Some(v_cat);
                        }
                    } else {
                        cache.k = Some(k_cat);
                        cache.v = Some(v_cat);
                    }

                    let mut k_parts: Vec<&Tensor> = Vec::with_capacity(3);
                    let mut v_parts: Vec<&Tensor> = Vec::with_capacity(3);
                    if let (Some(sk), Some(sv)) = (&cache.sink_k, &cache.sink_v) {
                        k_parts.push(sk);
                        v_parts.push(sv);
                    }
                    if is_global {
                        if let (Some(ck), Some(cv)) = (&cache.coarse_k, &cache.coarse_v) {
                            k_parts.push(ck);
                            v_parts.push(cv);
                        }
                    }
                    k_parts.push(cache.k.as_ref().unwrap());
                    v_parts.push(cache.v.as_ref().unwrap());
                    if k_parts.len() == 1 {
                        (k_parts[0].clone(), v_parts[0].clone())
                    } else {
                        (Tensor::cat(&k_parts, 2)?, Tensor::cat(&v_parts, 2)?)
                    }
                }
            }
        };

        let attn_k_len = k_attn.dim(2)?;
        cache.update_telemetry(attn_k_len, seq_len, layer.n_kv_heads, layer.head_dim);

        // Repeat KV heads for GQA
        let repeat = layer.n_heads / layer.n_kv_heads;
        let k_rep = repeat_kv(&k_attn, repeat)?;
        let v_rep = repeat_kv(&v_attn, repeat)?;

        let scale = 1.0 / (layer.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k_rep.t()?)? * scale)?;

        if seq_len > 1 {
            // Causal mask for prefill
            let mask = causal_mask(seq_len, attn_k_len, &self.device, self.dtype)?;
            att = att.broadcast_add(&mask)?;
        }

        let probs = candle_nn::ops::softmax_last_dim(&att)?;
        let y = probs
            .matmul(&v_rep)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, seq_len, layer.n_heads * layer.head_dim))?;
        let x = (x + layer.o_proj.forward(&y)?)?;

        // SwiGLU MLP
        let h2 = layer.post_attention_layernorm.forward(&x)?;
        let gate = candle_nn::ops::silu(&layer.gate_proj.forward(&h2)?)?;
        let up = layer.up_proj.forward(&h2)?;
        let mlp = layer.down_proj.forward(&(gate * up)?)?;
        &x + &mlp
    }
}

/// PHOTON Context Chunker on KV states: compresses `[1, n_kv_heads, M * C, head_dim]`
/// into `[1, n_kv_heads, M, head_dim]` via mean-pooling over each chunk of size `C`.
fn compress_chunks(t: &Tensor, chunk_size: usize) -> Result<Tensor> {
    let (b, h, len, d) = t.dims4()?;
    let m = len / chunk_size;
    t.contiguous()?.reshape((b, h, m, chunk_size, d))?.mean(3)
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, seq_len, hd) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, seq_len, hd))?
        .reshape((b, n_kv * n_rep, seq_len, hd))?
        .contiguous()
}

fn causal_mask(q_len: usize, k_len: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    let past = k_len.saturating_sub(q_len);
    let mut data = vec![0.0f32; q_len * k_len];
    for i in 0..q_len {
        for j in (past + i + 1)..k_len {
            data[i * k_len + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device)?.to_dtype(dtype)
}
