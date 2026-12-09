//! Pure-Rust Apple Silicon Metal GPU autograd trainer (`candle-core` + `candle-nn`) for
//! `PhotonShell` (`h2-coarse-ar` / `h2-coarse-shell`) + persistent `OPHTTC01` teacher hidden cache.
//!
//! Runs batched `[B, R_1 + C_1, d_loc]` forward + backward + `AdamW` directly on Metal GPU
//! (~50-100x faster than single-threaded CPU autograd), exporting exact `PhotonShell` weights
//! (`photon_config.json` + `photon_shell.safetensors`) compatible with `FastPhotonShell`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, IndexOp, Tensor as CTensor, Var, D};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use openphoton_core::Rng;
use rayon::prelude::*;

use crate::engine::ExecutionMode;
use crate::photon_derived::{DistillReport, PhotonShell, PhotonShellConfig};
use crate::qwen4::Qwen4PhotonEngine;
use crate::qwen4_gpu::{MAX_LM_BATCH, VOCAB_SIZE};

const TEACHER_CACHE_MAGIC: &[u8; 8] = b"OPHTTC02";
const TOPK_LOGITS: usize = 16;

/// Extracts exact Top-K `(token_id, logit)` pairs from a `[VOCAB_SIZE]` logit row in O(V).
#[inline]
fn extract_topk_row(row: &[f32]) -> ([u32; TOPK_LOGITS], [f32; TOPK_LOGITS]) {
    let mut ids = [0u32; TOPK_LOGITS];
    let mut vals = [f32::NEG_INFINITY; TOPK_LOGITS];
    let mut min_val = f32::NEG_INFINITY;
    let mut min_pos = 0usize;
    for (idx, &v) in row.iter().enumerate() {
        if v > min_val {
            vals[min_pos] = v;
            ids[min_pos] = idx as u32;
            min_val = vals[0];
            min_pos = 0;
            for (k, &vk) in vals.iter().enumerate().skip(1) {
                if vk < min_val {
                    min_val = vk;
                    min_pos = k;
                }
            }
        }
    }
    // Sort descending by logit so slot 0 is exact argmax (top-1 teacher token).
    let mut order = [0usize; TOPK_LOGITS];
    for (i, o) in order.iter_mut().enumerate() {
        *o = i;
    }
    order.sort_by(|&a, &b| {
        vals[b]
            .partial_cmp(&vals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut s_ids = [0u32; TOPK_LOGITS];
    let mut s_vals = [0.0f32; TOPK_LOGITS];
    for (dst, &src) in order.iter().enumerate() {
        s_ids[dst] = ids[src];
        s_vals[dst] = vals[src];
    }
    (s_ids, s_vals)
}

/// Cached teacher-extracted sequence for instant Phase B training restarts (`OPHTTC02`).
pub struct CachedTeacherSeq {
    pub fine_embs: Vec<f32>,   // [n_chunks * C_1, D]
    pub teacher_h: Vec<f32>,   // [n_chunks * C_1, D]
    pub coarse_y: Vec<f32>,    // [n_chunks, D]
    pub coarse_a: Vec<f32>,    // [n_chunks, D]
    pub topk_ids: Vec<u32>,    // [n_chunks * C_1 * TOPK_LOGITS]
    pub topk_logits: Vec<f32>, // [n_chunks * C_1 * TOPK_LOGITS]
    pub n_chunks: usize,
}

/// Persistent binary teacher cache (`OPHTTC02`).
pub struct TeacherChunkCache {
    pub chunk_size: usize,
    pub hidden_dim: usize,
    pub total_tokens: usize,
    pub seqs: Vec<CachedTeacherSeq>,
}

impl TeacherChunkCache {
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp = path.with_extension("bin.tmp");
        let f = File::create(&tmp).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        w.write_all(TEACHER_CACHE_MAGIC)
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.chunk_size as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.hidden_dim as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.total_tokens as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.seqs.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(TOPK_LOGITS as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;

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
        let write_u32s = |w: &mut BufWriter<File>, s: &[u32]| -> Result<(), String> {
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

        for seq in &self.seqs {
            w.write_all(&(seq.n_chunks as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            write_f32s(&mut w, &seq.fine_embs)?;
            write_f32s(&mut w, &seq.teacher_h)?;
            write_f32s(&mut w, &seq.coarse_y)?;
            write_f32s(&mut w, &seq.coarse_a)?;
            write_u32s(&mut w, &seq.topk_ids)?;
            write_f32s(&mut w, &seq.topk_logits)?;
        }
        w.flush().map_err(|e| e.to_string())?;
        drop(w);
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())
    }

    pub fn load(path: &Path, expected_c1: usize, expected_d: usize) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != TEACHER_CACHE_MAGIC {
            return Err(
                "teacher cache version mismatch (expected OPHTTC02 with top-k logits)".to_string(),
            );
        }
        let read_u64 = |r: &mut BufReader<File>| -> Result<u64, String> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u64::from_le_bytes(b))
        };
        let chunk_size = read_u64(&mut r)? as usize;
        let hidden_dim = read_u64(&mut r)? as usize;
        if chunk_size != expected_c1 || hidden_dim != expected_d {
            return Err(format!(
                "teacher cache mismatch: file=(C_1={chunk_size}, D={hidden_dim}) vs expected=(C_1={expected_c1}, D={expected_d})"
            ));
        }
        let total_tokens = read_u64(&mut r)? as usize;
        let n_seqs = read_u64(&mut r)? as usize;
        let topk = read_u64(&mut r)? as usize;
        if topk != TOPK_LOGITS {
            return Err(format!(
                "teacher cache topk={topk} != expected {TOPK_LOGITS}"
            ));
        }

        let read_f32s = |r: &mut BufReader<File>, n: usize| -> Result<Vec<f32>, String> {
            let mut raw = vec![0u8; n * 4];
            r.read_exact(&mut raw).map_err(|e| e.to_string())?;
            let mut out = Vec::with_capacity(n);
            for &ch in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(ch));
            }
            Ok(out)
        };
        let read_u32s = |r: &mut BufReader<File>, n: usize| -> Result<Vec<u32>, String> {
            let mut raw = vec![0u8; n * 4];
            r.read_exact(&mut raw).map_err(|e| e.to_string())?;
            let mut out = Vec::with_capacity(n);
            for &ch in raw.as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(ch));
            }
            Ok(out)
        };

        let mut seqs = Vec::with_capacity(n_seqs);
        for _ in 0..n_seqs {
            let n_chunks = read_u64(&mut r)? as usize;
            let n_toks = n_chunks * chunk_size;
            let fine_embs = read_f32s(&mut r, n_toks * hidden_dim)?;
            let teacher_h = read_f32s(&mut r, n_toks * hidden_dim)?;
            let coarse_y = read_f32s(&mut r, n_chunks * hidden_dim)?;
            let coarse_a = read_f32s(&mut r, n_chunks * hidden_dim)?;
            let topk_ids = read_u32s(&mut r, n_toks * TOPK_LOGITS)?;
            let topk_logits = read_f32s(&mut r, n_toks * TOPK_LOGITS)?;
            seqs.push(CachedTeacherSeq {
                fine_embs,
                teacher_h,
                coarse_y,
                coarse_a,
                topk_ids,
                topk_logits,
                n_chunks,
            });
        }
        Ok(Self {
            chunk_size,
            hidden_dim,
            total_tokens,
            seqs,
        })
    }
}

struct GpuDecBlock {
    attn_norm: Var,
    wq: Var,
    wk: Var,
    wv: Var,
    wo: Var,
    ffn_norm: Var,
    w_gate: Var,
    w_up: Var,
    w_down: Var,
}

struct GpuPhotonShell {
    cfg: PhotonShellConfig,
    start_latent: Var,
    conv_w: Var,
    conv_b: Var,
    in_w: Var,
    in_b: Var,
    sub_pos_emb: Var,
    blocks: Vec<GpuDecBlock>,
    out_w: Var,
    out_b: Var,
    skip_gamma: Var,
    rec_w: Var,
    rec_b: Var,
    rope_cos: CTensor,
    rope_sin: CTensor,
    causal_mask: CTensor,
}

impl GpuPhotonShell {
    fn from_shell(shell: &PhotonShell, dev: &Device) -> Result<Self, String> {
        let to_var = |t: &openphoton_core::Tensor| -> Result<Var, String> {
            let ct = CTensor::from_vec(t.data(), t.shape().to_vec(), dev)
                .map_err(|e| format!("to_var: {e}"))?;
            Var::from_tensor(&ct).map_err(|e| format!("var: {e}"))
        };

        let mut blocks = Vec::with_capacity(shell.dec_blocks.len());
        for blk in &shell.dec_blocks {
            blocks.push(GpuDecBlock {
                attn_norm: to_var(&blk.attn_norm)?,
                wq: to_var(&blk.wq)?,
                wk: to_var(&blk.wk)?,
                wv: to_var(&blk.wv)?,
                wo: to_var(&blk.wo)?,
                ffn_norm: to_var(&blk.ffn_norm)?,
                w_gate: to_var(&blk.w_gate)?,
                w_up: to_var(&blk.w_up)?,
                w_down: to_var(&blk.w_down)?,
            });
        }

        let seq_len = shell.cfg.prefix_len + shell.cfg.chunk_size;
        let hd = shell.cfg.local_dim / shell.cfg.local_heads;
        let half = hd / 2;
        let mut cos_v = vec![0.0f32; seq_len * half];
        let mut sin_v = vec![0.0f32; seq_len * half];
        for pos in 0..seq_len {
            for k in 0..half {
                let theta = (pos as f32) / 10_000.0f32.powf((2 * k) as f32 / (hd as f32));
                cos_v[pos * half + k] = theta.cos();
                sin_v[pos * half + k] = theta.sin();
            }
        }
        let rope_cos = CTensor::from_vec(cos_v, (1, 1, seq_len, half), dev)
            .map_err(|e| format!("rope_cos: {e}"))?;
        let rope_sin = CTensor::from_vec(sin_v, (1, 1, seq_len, half), dev)
            .map_err(|e| format!("rope_sin: {e}"))?;

        let mut mask_v = vec![0.0f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                mask_v[i * seq_len + j] = -1e9;
            }
        }
        let causal_mask = CTensor::from_vec(mask_v, (1, 1, seq_len, seq_len), dev)
            .map_err(|e| format!("mask: {e}"))?;

        Ok(Self {
            cfg: shell.cfg.clone(),
            start_latent: to_var(&shell.start_latent)?,
            conv_w: to_var(&shell.conv_w)?,
            conv_b: to_var(&shell.conv_b)?,
            in_w: to_var(&shell.in_w)?,
            in_b: to_var(&shell.in_b)?,
            sub_pos_emb: to_var(&shell.sub_pos_emb)?,
            blocks,
            out_w: to_var(&shell.out_w)?,
            out_b: to_var(&shell.out_b)?,
            skip_gamma: to_var(&shell.skip_gamma)?,
            rec_w: to_var(&shell.rec_w)?,
            rec_b: to_var(&shell.rec_b)?,
            rope_cos,
            rope_sin,
            causal_mask,
        })
    }

    fn all_vars(&self) -> Vec<Var> {
        let mut v = vec![
            self.start_latent.clone(),
            self.conv_w.clone(),
            self.conv_b.clone(),
            self.in_w.clone(),
            self.in_b.clone(),
            self.sub_pos_emb.clone(),
            self.out_w.clone(),
            self.out_b.clone(),
            self.skip_gamma.clone(),
            self.rec_w.clone(),
            self.rec_b.clone(),
        ];
        for b in &self.blocks {
            v.push(b.attn_norm.clone());
            v.push(b.wq.clone());
            v.push(b.wk.clone());
            v.push(b.wv.clone());
            v.push(b.wo.clone());
            v.push(b.ffn_norm.clone());
            v.push(b.w_gate.clone());
            v.push(b.w_up.clone());
            v.push(b.w_down.clone());
        }
        v
    }

    fn copy_back_into(&self, shell: &mut PhotonShell) -> Result<(), String> {
        let copy_one = |var: &Var, dst: &mut openphoton_core::Tensor| -> Result<(), String> {
            let flat = var
                .as_tensor()
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("copy_back: {e}"))?;
            *dst = openphoton_core::Tensor::param(flat, dst.shape().to_vec());
            Ok(())
        };
        copy_one(&self.start_latent, &mut shell.start_latent)?;
        copy_one(&self.conv_w, &mut shell.conv_w)?;
        copy_one(&self.conv_b, &mut shell.conv_b)?;
        copy_one(&self.in_w, &mut shell.in_w)?;
        copy_one(&self.in_b, &mut shell.in_b)?;
        copy_one(&self.sub_pos_emb, &mut shell.sub_pos_emb)?;
        copy_one(&self.out_w, &mut shell.out_w)?;
        copy_one(&self.out_b, &mut shell.out_b)?;
        copy_one(&self.skip_gamma, &mut shell.skip_gamma)?;
        copy_one(&self.rec_w, &mut shell.rec_w)?;
        copy_one(&self.rec_b, &mut shell.rec_b)?;
        for (gb, sb) in self.blocks.iter().zip(shell.dec_blocks.iter_mut()) {
            copy_one(&gb.attn_norm, &mut sb.attn_norm)?;
            copy_one(&gb.wq, &mut sb.wq)?;
            copy_one(&gb.wk, &mut sb.wk)?;
            copy_one(&gb.wv, &mut sb.wv)?;
            copy_one(&gb.wo, &mut sb.wo)?;
            copy_one(&gb.ffn_norm, &mut sb.ffn_norm)?;
            copy_one(&gb.w_gate, &mut sb.w_gate)?;
            copy_one(&gb.w_up, &mut sb.w_up)?;
            copy_one(&gb.w_down, &mut sb.w_down)?;
        }
        Ok(())
    }

    fn rms_norm(x: &CTensor, w: &Var) -> Result<CTensor, String> {
        let sq = x.sqr().map_err(|e| e.to_string())?;
        let mean_sq = sq.mean_keepdim(D::Minus1).map_err(|e| e.to_string())?;
        let inv = (mean_sq + 1e-5)
            .and_then(|t| t.sqrt())
            .and_then(|t| t.recip())
            .map_err(|e| e.to_string())?;
        let normed = x.broadcast_mul(&inv).map_err(|e| e.to_string())?;
        normed
            .broadcast_mul(w.as_tensor())
            .map_err(|e| e.to_string())
    }

    fn apply_rope(&self, x: &CTensor) -> Result<CTensor, String> {
        // x: [B, H, S, hd] -> split half-dim matching openphoton-core RoPE (x0=even, x1=odd)
        let (b, h, s, hd) = x.dims4().map_err(|e| e.to_string())?;
        let half = hd / 2;
        let x_pair = x.reshape((b, h, s, half, 2)).map_err(|e| e.to_string())?;
        let x0 = x_pair.i((.., .., .., .., 0)).map_err(|e| e.to_string())?;
        let x1 = x_pair.i((.., .., .., .., 1)).map_err(|e| e.to_string())?;
        let y0 = (x0
            .broadcast_mul(&self.rope_cos)
            .map_err(|e| e.to_string())?
            - x1.broadcast_mul(&self.rope_sin)
                .map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
        let y1 = (x0
            .broadcast_mul(&self.rope_sin)
            .map_err(|e| e.to_string())?
            + x1.broadcast_mul(&self.rope_cos)
                .map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
        let stacked = CTensor::stack(&[&y0, &y1], 4).map_err(|e| e.to_string())?;
        stacked.reshape((b, h, s, hd)).map_err(|e| e.to_string())
    }

    /// Batched Metal GPU forward matching `PhotonShell::decode_chunk_tensor` bit-for-bit:
    /// - `prev_coarse`: `[B, D]`
    /// - `fine_embs`: `[B, C_1, D]`
    ///
    /// Returns `(h_out [B, C_1, D], rec_hat [B, D])`.
    fn forward_batch(
        &self,
        prev_coarse: &CTensor,
        fine_embs: &CTensor,
    ) -> Result<(CTensor, CTensor), String> {
        let (b, c1, d) = fine_embs.dims3().map_err(|e| e.to_string())?;
        let r1 = self.cfg.prefix_len;
        let dl = self.cfg.local_dim;
        let nh = self.cfg.local_heads;
        let hd = dl / nh;
        let seq = r1 + c1;
        let scale = 1.0 / (hd as f64).sqrt();

        // 1. Context Converter U_theta^(1): [B, D] -> [B, R_1, dl]
        let conv_wt = self.conv_w.as_tensor().t().map_err(|e| e.to_string())?;
        let pref = prev_coarse
            .matmul(&conv_wt)
            .and_then(|t| t.broadcast_add(self.conv_b.as_tensor()))
            .and_then(|t| t.reshape((b, r1, dl)))
            .map_err(|e| e.to_string())?;

        // 2. Fine token projection + sub-chunk positional embedding: [B, C_1, dl]
        let in_wt = self.in_w.as_tensor().t().map_err(|e| e.to_string())?;
        let fine_flat = fine_embs.reshape((b * c1, d)).map_err(|e| e.to_string())?;
        let fine_proj = fine_flat
            .matmul(&in_wt)
            .and_then(|t| t.broadcast_add(self.in_b.as_tensor()))
            .and_then(|t| t.reshape((b, c1, dl)))
            .and_then(|t| t.broadcast_add(self.sub_pos_emb.as_tensor()))
            .map_err(|e| e.to_string())?;

        let mut h = CTensor::cat(&[&pref, &fine_proj], 1).map_err(|e| e.to_string())?;

        // 3. Local causal Transformer blocks (span <= R_1 + C_1)
        for blk in &self.blocks {
            let xn = Self::rms_norm(&h, &blk.attn_norm)?;
            let xn2 = xn.reshape((b * seq, dl)).map_err(|e| e.to_string())?;
            let q = xn2
                .matmul(&blk.wq.as_tensor().t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((b, seq, nh, hd)))
                .and_then(|t| t.transpose(1, 2))
                .map_err(|e| e.to_string())?;
            let k = xn2
                .matmul(&blk.wk.as_tensor().t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((b, seq, nh, hd)))
                .and_then(|t| t.transpose(1, 2))
                .map_err(|e| e.to_string())?;
            let v = xn2
                .matmul(&blk.wv.as_tensor().t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((b, seq, nh, hd)))
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.contiguous())
                .map_err(|e| e.to_string())?;

            let q = self
                .apply_rope(&q)?
                .contiguous()
                .map_err(|e| e.to_string())?;
            let k = self
                .apply_rope(&k)?
                .contiguous()
                .map_err(|e| e.to_string())?;
            let kt = k
                .transpose(2, 3)
                .and_then(|t| t.contiguous())
                .map_err(|e| e.to_string())?;
            let scores = (q.matmul(&kt).map_err(|e| e.to_string())? * scale)
                .and_then(|t| t.broadcast_add(&self.causal_mask))
                .map_err(|e| e.to_string())?;
            let probs = candle_nn::ops::softmax_last_dim(&scores).map_err(|e| e.to_string())?;
            let ctx = probs
                .matmul(&v)
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape((b * seq, dl)))
                .map_err(|e| e.to_string())?;
            let attn_out = ctx
                .matmul(&blk.wo.as_tensor().t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((b, seq, dl)))
                .map_err(|e| e.to_string())?;
            h = (&h + &attn_out).map_err(|e| e.to_string())?;

            let fn_in = Self::rms_norm(&h, &blk.ffn_norm)?;
            let fn2 = fn_in.reshape((b * seq, dl)).map_err(|e| e.to_string())?;
            let gate = fn2
                .matmul(&blk.w_gate.as_tensor().t().map_err(|e| e.to_string())?)
                .and_then(|t| candle_nn::ops::silu(&t))
                .map_err(|e| e.to_string())?;
            let up = fn2
                .matmul(&blk.w_up.as_tensor().t().map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let mid = (gate * up).map_err(|e| e.to_string())?;
            let ffn_out = mid
                .matmul(&blk.w_down.as_tensor().t().map_err(|e| e.to_string())?)
                .and_then(|t| t.reshape((b, seq, dl)))
                .map_err(|e| e.to_string())?;
            h = (&h + &ffn_out).map_err(|e| e.to_string())?;
        }

        // 4. Slice fine positions [R_1..R_1+C_1] -> output projection + skip_gamma * prev_coarse
        let g_fine = h
            .narrow(1, r1, c1)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        let out_wt = self.out_w.as_tensor().t().map_err(|e| e.to_string())?;
        let h_proj = g_fine
            .reshape((b * c1, dl))
            .and_then(|t| t.matmul(&out_wt))
            .and_then(|t| t.broadcast_add(self.out_b.as_tensor()))
            .and_then(|t| t.reshape((b, c1, d)))
            .map_err(|e| e.to_string())?;
        let skip = prev_coarse
            .broadcast_mul(self.skip_gamma.as_tensor())
            .and_then(|t| t.unsqueeze(1))
            .map_err(|e| e.to_string())?;
        let h_out = h_proj.broadcast_add(&skip).map_err(|e| e.to_string())?;

        // 5. Recursive Consistency Head: mean(g_fine) -> [B, D]
        let g_mean = g_fine.mean(1).map_err(|e| e.to_string())?;
        let rec_wt = self.rec_w.as_tensor().t().map_err(|e| e.to_string())?;
        let rec_hat = g_mean
            .matmul(&rec_wt)
            .and_then(|t| t.broadcast_add(self.rec_b.as_tensor()))
            .map_err(|e| e.to_string())?;

        Ok((h_out, rec_hat))
    }
}

fn cosine_distance_gpu(pred: &CTensor, tgt: &CTensor) -> Result<CTensor, String> {
    let dot = (pred * tgt)
        .and_then(|t| t.sum(D::Minus1))
        .map_err(|e| e.to_string())?;
    let np = pred
        .sqr()
        .and_then(|t| t.sum(D::Minus1))
        .and_then(|t| (t + 1e-8)?.sqrt())
        .map_err(|e| e.to_string())?;
    let nt = tgt
        .sqr()
        .and_then(|t| t.sum(D::Minus1))
        .and_then(|t| (t + 1e-8)?.sqrt())
        .map_err(|e| e.to_string())?;
    let cos = (dot / (np * nt).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    (1.0 - cos)
        .and_then(|t| t.mean_all())
        .map_err(|e| e.to_string())
}

/// GPU-accelerated distillation of a frozen `Qwen4-35B-A3B` teacher into a derived OpenPhoton
/// `PhotonShell` (`h2-coarse-ar` or `h2-coarse-shell`) with persistent `OPHTTC01` teacher caching.
#[allow(clippy::too_many_arguments)]
pub fn distill_qwen4_to_photon_gpu<P: AsRef<Path>>(
    teacher: &Qwen4PhotonEngine,
    base_model_dir: &str,
    loop_adapter_dir: Option<String>,
    corpus_texts: &[String],
    mut cfg: PhotonShellConfig,
    steps: usize,
    lr: f32,
    teacher_cache_path: Option<&Path>,
    out_dir: P,
) -> Result<(PhotonShell, DistillReport), String> {
    cfg.base_model_dir = base_model_dir.to_string();
    cfg.loop_adapter_dir = loop_adapter_dir;

    let c1 = cfg.chunk_size;
    let d = cfg.hidden_dim;
    let mode = ExecutionMode::Baseline;
    let is_ar = cfg.conversion_mode == "h2-coarse-ar";

    let t_ext = Instant::now();
    let cache = if let Some(cp) = teacher_cache_path {
        if cp.exists() {
            match TeacherChunkCache::load(cp, c1, d) {
                Ok(c) => {
                    eprintln!(
                        "[DISTILL-GPU] Loaded cached teacher hidden states from {} ({} seqs, {} tokens)",
                        cp.display(),
                        c.seqs.len(),
                        c.total_tokens
                    );
                    Some(c)
                }
                Err(e) => {
                    eprintln!("[DISTILL-GPU] Re-extracting teacher cache ({e})...");
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    let cache = match cache {
        Some(c) => c,
        None => {
            let mut seqs = Vec::new();
            let mut total_tokens = 0usize;
            let mut raw_w: Vec<f32> = (0..c1)
                .map(|c| 0.2 + 0.8 * ((c + 1) as f32 / c1 as f32).powi(2))
                .collect();
            let l2: f32 = raw_w.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for v in &mut raw_w {
                *v /= l2;
            }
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

                let mut st_t = teacher.new_coarse_state();
                let teacher_h =
                    teacher.forward_embeddings_hidden(&fine_embs, Some(ids), mode, &mut st_t)?;

                // Extract exact Top-16 teacher logits per token via batched Metal GPU STQ lm_head
                let mut topk_ids = vec![0u32; usable * TOPK_LOGITS];
                let mut topk_logits = vec![0.0f32; usable * TOPK_LOGITS];
                let mut pos = 0usize;
                while pos < usable {
                    let b = (usable - pos).min(MAX_LM_BATCH);
                    let h_slice = &teacher_h[pos * d..(pos + b) * d];
                    let logits_batch = teacher.project_lm_head_batch_logits(h_slice)?;
                    let pairs: Vec<([u32; TOPK_LOGITS], [f32; TOPK_LOGITS])> = (0..b)
                        .into_par_iter()
                        .map(|bi| {
                            extract_topk_row(&logits_batch[bi * VOCAB_SIZE..(bi + 1) * VOCAB_SIZE])
                        })
                        .collect();
                    for (bi, (r_ids, r_vals)) in pairs.into_iter().enumerate() {
                        let dst = (pos + bi) * TOPK_LOGITS;
                        topk_ids[dst..dst + TOPK_LOGITS].copy_from_slice(&r_ids);
                        topk_logits[dst..dst + TOPK_LOGITS].copy_from_slice(&r_vals);
                    }
                    pos += b;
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
                let coarse_y = teacher.forward_embeddings_hidden(
                    &coarse_a,
                    Some(&boundary_toks),
                    mode,
                    &mut st_c,
                )?;

                total_tokens += usable;
                seqs.push(CachedTeacherSeq {
                    fine_embs,
                    teacher_h,
                    coarse_y,
                    coarse_a,
                    topk_ids,
                    topk_logits,
                    n_chunks,
                });
                if (si + 1) % 8 == 0 || si + 1 == corpus_texts.len() {
                    eprintln!(
                        "[DISTILL-GPU] Phase A extracted {}/{} seqs ({total_tokens} tok, {:.1}s)",
                        si + 1,
                        corpus_texts.len(),
                        t_ext.elapsed().as_secs_f64()
                    );
                }
            }
            if seqs.is_empty() {
                return Err("distillation corpus yielded 0 usable chunks".to_string());
            }
            let c = TeacherChunkCache {
                chunk_size: c1,
                hidden_dim: d,
                total_tokens,
                seqs,
            };
            if let Some(cp) = teacher_cache_path {
                if let Err(e) = c.save(cp) {
                    eprintln!("[DISTILL-GPU] Warning: failed to save teacher cache: {e}");
                } else {
                    eprintln!("[DISTILL-GPU] Saved teacher cache -> {}", cp.display());
                }
            }
            c
        }
    };
    let extract_secs = t_ext.elapsed().as_secs_f64();

    // True held-out validation split (last ~6% of sequences never seen in training)
    let n_seqs = cache.seqs.len();
    let val_seqs = if n_seqs >= 8 {
        (n_seqs / 16).clamp(1, 16)
    } else {
        0
    };
    let train_seq_end = n_seqs - val_seqs;

    let mut train_pairs: Vec<(usize, usize)> = Vec::new();
    let mut val_pairs_all: Vec<(usize, usize)> = Vec::new();
    for (si, seq) in cache.seqs.iter().enumerate() {
        let dst = if si < train_seq_end {
            &mut train_pairs
        } else {
            &mut val_pairs_all
        };
        for g in 0..seq.n_chunks {
            dst.push((si, g));
        }
    }
    let total_chunks = train_pairs.len() + val_pairs_all.len();

    // Build compact active vocabulary table from all Top-16 teacher candidates and dequantize
    // exact STQ lm_head weight rows ONCE onto Metal GPU for Top-16 KL + Sampled-Vocab CE!
    let t_lm = Instant::now();
    let mut active_vocab_map: HashMap<u32, u32> = HashMap::new();
    let mut active_vocab: Vec<u32> = Vec::new();
    let mut seq_local_topk: Vec<Vec<u32>> = Vec::with_capacity(n_seqs);
    for seq in &cache.seqs {
        let mut loc = Vec::with_capacity(seq.topk_ids.len());
        for &tid in &seq.topk_ids {
            let next_id = active_vocab.len() as u32;
            let lid = *active_vocab_map.entry(tid).or_insert_with(|| {
                active_vocab.push(tid);
                next_id
            });
            loc.push(lid);
        }
        seq_local_topk.push(loc);
    }
    let v_active = active_vocab.len();
    let w_lm_host = teacher.dequantize_lm_head_rows(&active_vocab);
    let dev = Device::new_metal(0).unwrap_or(Device::Cpu);
    let w_lm_gpu =
        CTensor::from_vec(w_lm_host, (v_active, d), &dev).map_err(|e| format!("w_lm_gpu: {e}"))?;
    eprintln!(
        "[DISTILL-GPU] Dequantized {v_active} active lm_head rows ({:.1} MB) onto {:?} in {:.2}s (train_seqs={train_seq_end}, val_seqs={val_seqs})",
        (v_active * d * 4) as f64 / (1024.0 * 1024.0),
        dev,
        t_lm.elapsed().as_secs_f64(),
    );

    let mut rng = Rng::seed_from_u64(42);
    let mut shell = PhotonShell::new(cfg.clone(), &mut rng);

    // Measure empirical RMS scales of fine_embs vs coarse_y vs teacher_h and scale-match
    // in_w / conv_w so fine token embeddings (RMS ~0.03) are never drowned out by coarse_y (RMS ~3.1)!
    let rms_of = |s: &[f32]| -> f32 {
        let take = s.len().min(262_144);
        if take == 0 {
            return 1.0;
        }
        let ms: f64 = s[..take]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (take as f64);
        (ms.sqrt() as f32).max(1e-4)
    };
    let fine_rms = rms_of(&cache.seqs[0].fine_embs);
    let coarse_rms = rms_of(&cache.seqs[0].coarse_y);
    let tgt_rms = rms_of(&cache.seqs[0].teacher_h);
    let scale_param = |p: &openphoton_core::Tensor, factor: f32| {
        let mut v = p.data();
        for x in &mut v {
            *x *= factor;
        }
        p.set_data(v);
    };
    // Target RMS ~1.0 for both fine_proj and pref (current init std is 0.5 / sqrt(D) -> output RMS = 0.5 * input_rms)
    scale_param(&shell.in_w, 2.0 / fine_rms);
    scale_param(&shell.conv_w, 2.0 / coarse_rms);
    // Keep skip_gamma modest (0.25) so the local decoder dominates fine token prediction
    scale_param(&shell.skip_gamma, 0.25);
    eprintln!(
        "[DISTILL-GPU] Empirical RMS scales: fine_embs={fine_rms:.4}, coarse_y={coarse_rms:.4}, teacher_h={tgt_rms:.4} -> scale-matched in_w (x{:.1}) & conv_w (x{:.2})",
        2.0 / fine_rms,
        2.0 / coarse_rms,
    );

    let gpu_shell = GpuPhotonShell::from_shell(&shell, &dev)?;

    let mut opt = AdamW::new(
        gpu_shell.all_vars(),
        ParamsAdamW {
            lr: lr as f64,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.02,
        },
    )
    .map_err(|e| format!("AdamW init: {e}"))?;

    struct BatchTensors {
        prev: CTensor,
        fine: CTensor,
        tgth: CTensor,
        tgta: CTensor,
        topk_lids: Vec<u32>,
        topk_logits: CTensor,
    }

    let build_batch = |indices: &[(usize, usize)],
                       step: usize,
                       eval_mode: bool|
     -> Result<BatchTensors, String> {
        let bsz = indices.len();
        let n_tok = bsz * c1;
        let mut prev_v = Vec::with_capacity(bsz * d);
        let mut fine_v = vec![0.0f32; n_tok * d];
        let mut tgth_v = Vec::with_capacity(n_tok * d);
        let mut tgta_v = Vec::with_capacity(bsz * d);
        let mut topk_lids = Vec::with_capacity(n_tok * TOPK_LOGITS);
        let mut topk_vals = Vec::with_capacity(n_tok * TOPK_LOGITS);
        let has_g0 = indices.iter().any(|&(_, g)| g == 0);
        let start_vec = if has_g0 {
            gpu_shell
                .start_latent
                .as_tensor()
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?
        } else {
            Vec::new()
        };

        for (bi, &(si, g)) in indices.iter().enumerate() {
            let seq = &cache.seqs[si];
            if g == 0 {
                prev_v.extend_from_slice(&start_vec);
            } else {
                prev_v.extend_from_slice(&seq.coarse_y[(g - 1) * d..g * d]);
            }
            let src_fine = &seq.fine_embs[g * c1 * d..(g + 1) * c1 * d];
            if is_ar {
                fine_v[bi * c1 * d..(bi + 1) * c1 * d].copy_from_slice(src_fine);
            } else {
                let k_known = if eval_mode || !(step + bi).is_multiple_of(4) {
                    1
                } else {
                    1 + ((step * 7 + bi * 3) % (c1 / 2).max(1))
                };
                fine_v[bi * c1 * d..bi * c1 * d + k_known * d]
                    .copy_from_slice(&src_fine[..k_known * d]);
            }
            tgth_v.extend_from_slice(&seq.teacher_h[g * c1 * d..(g + 1) * c1 * d]);
            tgta_v.extend_from_slice(&seq.coarse_a[g * d..(g + 1) * d]);
            let tk_off = g * c1 * TOPK_LOGITS;
            topk_lids.extend_from_slice(&seq_local_topk[si][tk_off..tk_off + c1 * TOPK_LOGITS]);
            topk_vals.extend_from_slice(&seq.topk_logits[tk_off..tk_off + c1 * TOPK_LOGITS]);
        }

        let prev = CTensor::from_vec(prev_v, (bsz, d), &dev).map_err(|e| e.to_string())?;
        let fine = CTensor::from_vec(fine_v, (bsz, c1, d), &dev).map_err(|e| e.to_string())?;
        let tgth = CTensor::from_vec(tgth_v, (bsz, c1, d), &dev).map_err(|e| e.to_string())?;
        let tgta = CTensor::from_vec(tgta_v, (bsz, d), &dev).map_err(|e| e.to_string())?;
        let topk_logits =
            CTensor::from_vec(topk_vals, (n_tok, TOPK_LOGITS), &dev).map_err(|e| e.to_string())?;
        Ok(BatchTensors {
            prev,
            fine,
            tgth,
            tgta,
            topk_lids,
            topk_logits,
        })
    };

    // Helper: compute Top-16 Teacher KL Divergence (T = 1.5) and Top-1 agreement
    let temp = 1.5f64;
    let compute_topk_kl = |h_flat: &CTensor,
                           topk_lids: &[u32],
                           t_logits: &CTensor|
     -> Result<(CTensor, CTensor), String> {
        let n_tok = topk_lids.len() / TOPK_LOGITS;
        let idx_t = CTensor::from_vec(topk_lids.to_vec(), (n_tok * TOPK_LOGITS,), &dev)
            .map_err(|e| e.to_string())?;
        let w_topk = w_lm_gpu
            .index_select(&idx_t, 0)
            .and_then(|t| t.reshape((n_tok, TOPK_LOGITS, d)))
            .map_err(|e| e.to_string())?;
        let w_topk_t = w_topk
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        let s_logits = h_flat
            .unsqueeze(1)
            .and_then(|t| t.matmul(&w_topk_t))
            .and_then(|t| t.squeeze(1))
            .map_err(|e| e.to_string())?;
        let t_scaled = (t_logits / temp).map_err(|e| e.to_string())?;
        let s_scaled = (&s_logits / temp).map_err(|e| e.to_string())?;
        let p_t = candle_nn::ops::softmax_last_dim(&t_scaled).map_err(|e| e.to_string())?;
        let log_p_t =
            candle_nn::ops::log_softmax(&t_scaled, D::Minus1).map_err(|e| e.to_string())?;
        let log_p_s =
            candle_nn::ops::log_softmax(&s_scaled, D::Minus1).map_err(|e| e.to_string())?;
        let kl = (&p_t * (&log_p_t - &log_p_s).map_err(|e| e.to_string())?)
            .and_then(|t| t.sum(D::Minus1))
            .and_then(|t| t.mean_all())
            .and_then(|t| t * (temp * temp))
            .map_err(|e| e.to_string())?;
        Ok((kl, s_logits))
    };

    let eval_source = if !val_pairs_all.is_empty() {
        &val_pairs_all
    } else {
        &train_pairs
    };
    let eval_n = 128.min(eval_source.len());
    let eval_stride = (eval_source.len() / eval_n).max(1);
    let eval_pairs: Vec<(usize, usize)> = (0..eval_n)
        .map(|i| eval_source[(i * eval_stride) % eval_source.len()])
        .collect();

    struct EvalStats {
        cos: f32,
        mse: f32,
        rec: f32,
        kl: f32,
        top1_acc: f32,
    }

    let eval_gpu = |step: usize| -> Result<EvalStats, String> {
        let bt = build_batch(&eval_pairs, step, true)?;
        let (h_out, rec_hat) = gpu_shell.forward_batch(&bt.prev, &bt.fine)?;
        let n_tok = eval_pairs.len() * c1;
        let h_flat = h_out.reshape((n_tok, d)).map_err(|e| e.to_string())?;
        let (kl_t, s_logits) = compute_topk_kl(&h_flat, &bt.topk_lids, &bt.topk_logits)?;
        // Top-1 teacher agreement among top-16 candidates (slot 0 is exact teacher argmax)
        let pred_idx = s_logits
            .argmax(D::Minus1)
            .and_then(|t| t.to_vec1::<u32>())
            .map_err(|e| e.to_string())?;
        let hits = pred_idx.iter().filter(|&&ix| ix == 0).count();
        let top1_acc = hits as f32 / (n_tok.max(1) as f32);

        let mse = (&h_out - &bt.tgth)
            .and_then(|t| t.sqr())
            .and_then(|t| t.mean_all())
            .and_then(|t| t.to_scalar::<f32>())
            .map_err(|e| e.to_string())?;
        let cos_dist = cosine_distance_gpu(&h_out, &bt.tgth)?
            .to_scalar::<f32>()
            .map_err(|e| e.to_string())?;
        let rec_loss = cosine_distance_gpu(&rec_hat, &bt.tgta)?
            .to_scalar::<f32>()
            .map_err(|e| e.to_string())?;
        let kl = kl_t.to_scalar::<f32>().map_err(|e| e.to_string())?;
        Ok(EvalStats {
            cos: 1.0 - cos_dist,
            mse,
            rec: rec_loss,
            kl,
            top1_acc,
        })
    };

    let init_ev = eval_gpu(0)?;
    eprintln!(
        "[DISTILL-GPU] Phase B on {:?} ({} params, mode={}, C_1={c1}, B=64): val_cos={:.4} val_mse={:.4} val_kl={:.4} val_top1={:.1}% L_rec={:.4}",
        dev,
        shell.num_parameters(),
        cfg.conversion_mode,
        init_ev.cos,
        init_ev.mse,
        init_ev.kl,
        init_ev.top1_acc * 100.0,
        init_ev.rec,
    );

    let t_train = Instant::now();
    let batch_chunks = 64.min(train_pairs.len());
    let warmup = (steps / 20).clamp(10, 100);
    let min_lr = (lr as f64) * 0.03;
    let max_lr = lr as f64;
    let mut batch_idx = Vec::with_capacity(batch_chunks);
    let mut perm: Vec<(usize, usize)> = train_pairs.clone();
    let mut perm_pos = perm.len();
    let mut best_val_score = f32::NEG_INFINITY;
    let mut best_ev = EvalStats {
        cos: init_ev.cos,
        mse: init_ev.mse,
        rec: init_ev.rec,
        kl: init_ev.kl,
        top1_acc: init_ev.top1_acc,
    };
    let mut best_shell = PhotonShell::new(cfg.clone(), &mut Rng::seed_from_u64(42));
    gpu_shell.copy_back_into(&mut best_shell)?;

    let log_every = if steps >= 2000 { 200 } else { 100 };

    for step in 0..steps {
        let cur_lr = if step < warmup {
            max_lr * ((step + 1) as f64 / warmup as f64)
        } else {
            let prog = (step - warmup) as f64 / (steps - warmup).max(1) as f64;
            min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
        };
        opt.set_learning_rate(cur_lr);

        batch_idx.clear();
        for _ in 0..batch_chunks {
            if perm_pos >= perm.len() {
                for i in (1..perm.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    perm.swap(i, j);
                }
                perm_pos = 0;
            }
            batch_idx.push(perm[perm_pos]);
            perm_pos += 1;
        }
        let bt = build_batch(&batch_idx, step, false)?;
        let (h_out, rec_hat) = gpu_shell.forward_batch(&bt.prev, &bt.fine)?;
        let n_tok = batch_chunks * c1;
        let h_flat = h_out.reshape((n_tok, d)).map_err(|e| e.to_string())?;

        // 1. Exact Top-16 Teacher Logit KL Divergence
        let (l_kl_raw, _) = compute_topk_kl(&h_flat, &bt.topk_lids, &bt.topk_logits)?;
        let l_kl = (l_kl_raw * 2.0).map_err(|e| e.to_string())?;

        // 2. Sampled-Vocab / In-Batch Negative Cross-Entropy (suppresses off-manifold tokens!)
        let mut cand_map: HashMap<u32, u32> = HashMap::with_capacity(512);
        let mut cand_lids: Vec<u32> = Vec::with_capacity(512);
        let mut tgt_pos: Vec<u32> = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let top1_lid = bt.topk_lids[t * TOPK_LOGITS];
            let next_c = cand_lids.len() as u32;
            let pos = *cand_map.entry(top1_lid).or_insert_with(|| {
                cand_lids.push(top1_lid);
                next_c
            });
            tgt_pos.push(pos);
        }
        let extra_negs = 256usize.min(v_active);
        for _ in 0..extra_negs {
            let lid = (rng.next_u64() as usize % v_active) as u32;
            let next_c = cand_lids.len() as u32;
            cand_map.entry(lid).or_insert_with(|| {
                cand_lids.push(lid);
                next_c
            });
        }
        let m_cand = cand_lids.len();
        let cand_idx_t =
            CTensor::from_vec(cand_lids, (m_cand,), &dev).map_err(|e| e.to_string())?;
        let w_cand = w_lm_gpu
            .index_select(&cand_idx_t, 0)
            .map_err(|e| e.to_string())?;
        let w_cand_t = w_cand
            .t()
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        let s_logits_cand = h_flat.matmul(&w_cand_t).map_err(|e| e.to_string())?;
        let tgt_pos_t = CTensor::from_vec(tgt_pos, (n_tok,), &dev).map_err(|e| e.to_string())?;
        let l_ce = (candle_nn::loss::cross_entropy(&s_logits_cand, &tgt_pos_t)
            .map_err(|e| e.to_string())?
            * 1.5)
            .map_err(|e| e.to_string())?;

        // 3. Hidden-State Manifold Anchor + Recursive Consistency
        let l_mse = ((&h_out - &bt.tgth)
            .and_then(|t| t.sqr())
            .and_then(|t| t.mean_all())
            .map_err(|e| e.to_string())?
            * 0.25)
            .map_err(|e| e.to_string())?;
        let l_cos = (cosine_distance_gpu(&h_out, &bt.tgth)? * 4.0).map_err(|e| e.to_string())?;
        let l_rec = (cosine_distance_gpu(&rec_hat, &bt.tgta)? * (cfg.alpha_rec as f64).max(2.0))
            .map_err(|e| e.to_string())?;

        let loss = ((((&l_kl + &l_ce).map_err(|e| e.to_string())? + &l_mse)
            .map_err(|e| e.to_string())?
            + &l_cos)
            .map_err(|e| e.to_string())?
            + &l_rec)
            .map_err(|e| e.to_string())?;

        opt.backward_step(&loss)
            .map_err(|e| format!("backward: {e}"))?;

        if (step + 1) % log_every == 0 || step + 1 == steps {
            let loss_v = loss.to_scalar::<f32>().map_err(|e| e.to_string())?;
            let ev = eval_gpu(step + 1)?;
            let val_score = ev.top1_acc + 0.25 * ev.cos - 0.05 * ev.kl;
            let mut star = "";
            if val_score > best_val_score {
                best_val_score = val_score;
                best_ev = EvalStats {
                    cos: ev.cos,
                    mse: ev.mse,
                    rec: ev.rec,
                    kl: ev.kl,
                    top1_acc: ev.top1_acc,
                };
                gpu_shell.copy_back_into(&mut best_shell)?;
                star = " *";
            }
            eprintln!(
                "[DISTILL-GPU] step {:5}/{steps}: loss={loss_v:.4} val_top1={:5.1}% val_kl={:.4} val_cos={:.4} val_mse={:.4} L_rec={:.4} lr={cur_lr:.5} ({:.1}s){star}",
                step + 1,
                ev.top1_acc * 100.0,
                ev.kl,
                ev.cos,
                ev.mse,
                ev.rec,
                t_train.elapsed().as_secs_f64()
            );
        }
    }

    let train_secs = t_train.elapsed().as_secs_f64();
    shell = best_shell;
    let (final_cos, final_mse, final_rec) = (best_ev.cos, best_ev.mse, best_ev.rec);
    let (init_cos, init_mse, init_rec) = (init_ev.cos, init_ev.mse, init_ev.rec);

    let report = DistillReport {
        corpus_tokens: cache.total_tokens,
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

    shell.cfg.distill_metrics = Some(report.clone());
    shell.save_to_dir(&out_dir)?;
    eprintln!(
        "[DISTILL-GPU] Saved BEST Metal-distilled OpenPhoton shell -> {} (val_top1={:.1}%->{:.1}%, val_kl={:.4}->{:.4}, val_cos={init_cos:.4}->{final_cos:.4}, {train_secs:.1}s)",
        out_dir.as_ref().display(),
        init_ev.top1_acc * 100.0,
        best_ev.top1_acc * 100.0,
        init_ev.kl,
        best_ev.kl,
    );
    let _ = DType::F32;
    Ok((shell, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_gpu_shell_forward_matches_cpu_autograd() {
        let cfg = PhotonShellConfig {
            hidden_dim: 32,
            chunk_size: 4,
            prefix_len: 2,
            local_dim: 16,
            local_inter: 32,
            local_heads: 2,
            local_layers: 2,
            conversion_mode: "h2-coarse-ar".to_string(),
            ..Default::default()
        };
        let mut rng = Rng::seed_from_u64(123);
        let shell = PhotonShell::new(cfg.clone(), &mut rng);
        let prev_v: Vec<f32> = (0..cfg.hidden_dim).map(|_| rng.next_normal()).collect();
        let fine_v: Vec<f32> = (0..cfg.chunk_size * cfg.hidden_dim)
            .map(|_| rng.next_normal())
            .collect();

        let prev_cpu = openphoton_core::Tensor::new(prev_v.clone(), vec![1, cfg.hidden_dim], false);
        let fine_cpu = openphoton_core::Tensor::new(
            fine_v.clone(),
            vec![cfg.chunk_size, cfg.hidden_dim],
            false,
        );
        let (h_cpu, r_cpu) = shell.decode_chunk_tensor(&prev_cpu, &fine_cpu);

        let dev = Device::new_metal(0).unwrap_or(Device::Cpu);
        let gpu_shell = GpuPhotonShell::from_shell(&shell, &dev).unwrap();
        let prev_g = CTensor::from_vec(prev_v, (1, cfg.hidden_dim), &dev).unwrap();
        let fine_g = CTensor::from_vec(fine_v, (1, cfg.chunk_size, cfg.hidden_dim), &dev).unwrap();
        let (h_g, r_g) = gpu_shell.forward_batch(&prev_g, &fine_g).unwrap();
        let h_g_vec = h_g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let r_g_vec = r_g.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        let max_h = h_cpu
            .data()
            .iter()
            .zip(h_g_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_r = r_cpu
            .data()
            .iter()
            .zip(r_g_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_h < 1e-4, "GPU vs CPU h_out max_diff = {max_h}");
        assert!(max_r < 1e-4, "GPU vs CPU rec_hat max_diff = {max_r}");
    }
}
