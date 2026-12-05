//! Transformer-to-PHOTON conversion strategies (Hypotheses H1-H4).

use openphoton_core::{MaskMode, Rng, Tensor};
use openphoton_model::{
    BaselineTransformer, ContextChunker, ContextConverter, DecoderLevel, EncoderLevel,
    PhotonConfig, PhotonModel, TransformerBlock,
};

/// Pluggable Transformer-to-PHOTON structural conversion strategies.
#[derive(Debug, Clone)]
pub enum ConversionStrategy {
    /// **H1 — U-Net Split & Graft (1-level or multi-level):**
    /// Partitions the source Transformer's `N` layers directly into PHOTON's coarse encoder(s)
    /// and local decoder(s), grafting manifold-preserving mean-pool chunkers and broadcast
    /// converters between partitions.
    H1UNetSplitGraft {
        chunk_size: usize,
        prefix_len: usize,
        /// Number of trailing pretrained layers allocated to the local decoder `G^(1)`.
        dec_layers: usize,
    },
    /// **H1-Multi — Multi-Level U-Net Split & Graft (`L >= 2`):**
    /// Distributes all `N` pretrained Transformer layers across `enc_layers[0..L]` and
    /// `dec_layers[0..L]` (sum must equal `N`) with manifold-preserving bridges at every level.
    H1MultiLevelSplitGraft {
        chunk_sizes: Vec<usize>,
        prefix_lens: Vec<usize>,
        enc_layers: Vec<usize>,
        dec_layers: Vec<usize>,
    },
    /// **H2 — Heavy Trunk + Thin Local Shell:**
    /// Keeps 100% of the source Transformer's `N` layers inside the coarse global trunk `F^(1)`
    /// and attaches a newly initialized compact local decoder `G^(1)` (`thin_dec_layers`).
    H2HeavyTrunkThinShell {
        chunk_size: usize,
        prefix_len: usize,
        thin_dec_layers: usize,
    },
}

/// Structurally converts a pretrained `BaselineTransformer` into a `PhotonModel`
/// according to H1 or H2, before running distillation.
pub fn structural_convert(
    teacher: &BaselineTransformer,
    strategy: &ConversionStrategy,
    rng: &mut Rng,
) -> PhotonModel {
    let tc = &teacher.cfg;
    let d = tc.hidden_dim;
    let n = teacher.layers.len();

    if let ConversionStrategy::H1MultiLevelSplitGraft {
        chunk_sizes,
        prefix_lens,
        enc_layers,
        dec_layers,
    } = strategy
    {
        let levels = chunk_sizes.len();
        assert!(levels >= 1);
        assert_eq!(prefix_lens.len(), levels);
        assert_eq!(enc_layers.len(), levels);
        assert_eq!(dec_layers.len(), levels);
        let total_assigned: usize =
            enc_layers.iter().sum::<usize>() + dec_layers.iter().sum::<usize>();
        assert_eq!(
            total_assigned, n,
            "H1MultiLevelSplitGraft requires sum(enc_layers) + sum(dec_layers) == teacher.layers.len() ({n}), got {total_assigned}"
        );

        let mut cursor = 0;
        let mut encoders = Vec::with_capacity(levels);
        for l_idx in 0..levels {
            let count = enc_layers[l_idx];
            let blocks = teacher.layers[cursor..cursor + count]
                .iter()
                .map(|b| b.clone_weights())
                .collect();
            cursor += count;
            encoders.push(EncoderLevel {
                chunker: ContextChunker::new_mean_pool(chunk_sizes[l_idx], d),
                blocks,
                rope_scale: 1.0,
            });
        }
        // Assign remaining layers top-down: dec[L-1] ... dec[0]
        let mut decoders: Vec<Option<DecoderLevel>> = vec![None; levels];
        for l_idx in (0..levels).rev() {
            let count = dec_layers[l_idx];
            let blocks = teacher.layers[cursor..cursor + count]
                .iter()
                .map(|b| b.clone_weights())
                .collect();
            cursor += count;
            decoders[l_idx] = Some(DecoderLevel {
                chunk_size: chunk_sizes[l_idx],
                converter: ContextConverter::new_broadcast(prefix_lens[l_idx], d),
                blocks,
            });
        }
        let cfg = PhotonConfig {
            vocab_size: tc.vocab_size,
            hidden_dim: d,
            intermediate_dim: tc.intermediate_dim,
            n_heads: tc.n_heads,
            n_kv_heads: tc.n_kv_heads,
            chunk_sizes: chunk_sizes.clone(),
            prefix_lens: prefix_lens.clone(),
            enc_layers: enc_layers.clone(),
            dec_layers: dec_layers.clone(),
            encoder_rope_scales: vec![1.0; levels],
            rope_base: tc.rope_base,
            rms_eps: tc.rms_eps,
        };
        return PhotonModel {
            cfg,
            enc_embed: Tensor::param(teacher.embed.data(), teacher.embed.shape()),
            encoders,
            decoders: decoders.into_iter().map(|x| x.unwrap()).collect(),
            dec_embed: Tensor::param(teacher.embed.data(), teacher.embed.shape()),
            final_norm: Tensor::param(teacher.final_norm.data(), teacher.final_norm.shape()),
            lm_head: Tensor::param(teacher.lm_head.data(), teacher.lm_head.shape()),
        };
    }

    let (chunk_size, prefix_len, enc_blocks, dec_blocks) = match *strategy {
        ConversionStrategy::H1UNetSplitGraft {
            chunk_size,
            prefix_len,
            dec_layers,
        } => {
            assert!(
                dec_layers >= 1 && dec_layers < n,
                "H1 requires 1 <= dec_layers ({dec_layers}) < n_layers ({n})"
            );
            let split = n - dec_layers;
            let enc: Vec<TransformerBlock> = teacher.layers[..split]
                .iter()
                .map(|b| b.clone_weights())
                .collect();
            let dec: Vec<TransformerBlock> = teacher.layers[split..]
                .iter()
                .map(|b| b.clone_weights())
                .collect();
            (chunk_size, prefix_len, enc, dec)
        }
        ConversionStrategy::H2HeavyTrunkThinShell {
            chunk_size,
            prefix_len,
            thin_dec_layers,
        } => {
            assert!(thin_dec_layers >= 1);
            let enc: Vec<TransformerBlock> =
                teacher.layers.iter().map(|b| b.clone_weights()).collect();
            let bcfg = tc.block_config();
            let dec: Vec<TransformerBlock> = (0..thin_dec_layers)
                .map(|_| TransformerBlock::new(bcfg.clone(), rng))
                .collect();
            (chunk_size, prefix_len, enc, dec)
        }
        ConversionStrategy::H1MultiLevelSplitGraft { .. } => unreachable!(),
    };

    let cfg = PhotonConfig {
        vocab_size: tc.vocab_size,
        hidden_dim: d,
        intermediate_dim: tc.intermediate_dim,
        n_heads: tc.n_heads,
        n_kv_heads: tc.n_kv_heads,
        chunk_sizes: vec![chunk_size],
        prefix_lens: vec![prefix_len],
        enc_layers: vec![enc_blocks.len()],
        dec_layers: vec![dec_blocks.len()],
        // Coarse encoder operates on chunk positions; standard 1.0 scale already compresses 1M -> 1M/C.
        encoder_rope_scales: vec![1.0],
        rope_base: tc.rope_base,
        rms_eps: tc.rms_eps,
    };

    let enc_level = EncoderLevel {
        chunker: ContextChunker::new_mean_pool(chunk_size, d),
        blocks: enc_blocks,
        rope_scale: 1.0,
    };
    let dec_level = DecoderLevel {
        chunk_size,
        converter: ContextConverter::new_broadcast(prefix_len, d),
        blocks: dec_blocks,
    };

    PhotonModel {
        cfg,
        enc_embed: Tensor::param(teacher.embed.data(), teacher.embed.shape()),
        encoders: vec![enc_level],
        decoders: vec![dec_level],
        dec_embed: Tensor::param(teacher.embed.data(), teacher.embed.shape()),
        final_norm: Tensor::param(teacher.final_norm.data(), teacher.final_norm.shape()),
        lm_head: Tensor::param(teacher.lm_head.data(), teacher.lm_head.shape()),
    }
}

/// **H3 — Selective Attention-Only Hierarchical Surgery (Hybrid Local/Global):**
/// Retains 100% of the pretrained Transformer's FFN & projection weights intact.
/// Local layers run strictly bounded causal attention (`window`), while designated global layers
/// compress chunks via mean-pool chunking, run causal attention at rate `1/C`, and add the
/// causally shifted coarse context back to each chunk's residual stream.
#[derive(Debug, Clone)]
pub struct HybridSurgeryModel {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub rms_eps: f32,
    pub chunk_size: usize,
    pub local_window: usize,
    pub global_layer_mask: Vec<bool>,
    pub embed: Tensor,
    pub layers: Vec<TransformerBlock>,
    pub chunkers: Vec<Option<ContextChunker>>,
    pub final_norm: Tensor,
    pub lm_head: Tensor,
}

impl HybridSurgeryModel {
    pub fn from_baseline(
        teacher: &BaselineTransformer,
        chunk_size: usize,
        local_window: usize,
        global_layer_indices: &[usize],
    ) -> Self {
        let n = teacher.layers.len();
        let d = teacher.cfg.hidden_dim;
        let mut mask = vec![false; n];
        for &idx in global_layer_indices {
            assert!(idx < n);
            mask[idx] = true;
        }
        let layers = teacher.layers.iter().map(|b| b.clone_weights()).collect();
        let chunkers = mask
            .iter()
            .map(|&is_g| {
                if is_g {
                    Some(ContextChunker::new_mean_pool(chunk_size, d))
                } else {
                    None
                }
            })
            .collect();
        Self {
            vocab_size: teacher.cfg.vocab_size,
            hidden_dim: d,
            rms_eps: teacher.cfg.rms_eps,
            chunk_size,
            local_window,
            global_layer_mask: mask,
            embed: Tensor::param(teacher.embed.data(), teacher.embed.shape()),
            layers,
            chunkers,
            final_norm: Tensor::param(teacher.final_norm.data(), teacher.final_norm.shape()),
            lm_head: Tensor::param(teacher.lm_head.data(), teacher.lm_head.shape()),
        }
    }

    /// Strictly causal forward pass: global layers condition chunk `g` only on chunks `< g`.
    pub fn forward(&self, token_ids: &[usize]) -> Tensor {
        let t = token_ids.len();
        assert!(t > 0 && t.is_multiple_of(self.chunk_size));
        let m = t / self.chunk_size;
        let mut x = Tensor::embedding_lookup(&self.embed, token_ids);

        for (idx, layer) in self.layers.iter().enumerate() {
            if self.global_layer_mask[idx] {
                let chunker = self.chunkers[idx].as_ref().unwrap();
                let coarse_in = chunker.forward(&x);
                let coarse_out = layer.forward(&coarse_in, MaskMode::Causal, 0, 1.0);
                // Shift by 1 chunk so chunk g receives ONLY coarse_out[g-1] (zeros for g=0)
                let mut broadcast_rows = Vec::with_capacity(t);
                let zero_row = Tensor::zeros(vec![1, self.hidden_dim], false);
                for g in 0..m {
                    let src = if g == 0 {
                        zero_row.clone()
                    } else {
                        coarse_out.slice_rows(g - 1, g)
                    };
                    for _ in 0..self.chunk_size {
                        broadcast_rows.push(src.clone());
                    }
                }
                let broadcast = Tensor::concat_rows(&broadcast_rows);
                x = x.add(&broadcast);
            } else {
                x = layer.forward(
                    &x,
                    MaskMode::BoundedCausal {
                        window: self.local_window,
                    },
                    0,
                    1.0,
                );
            }
        }

        let normed = x.rms_norm(&self.final_norm, self.rms_eps);
        normed.linear(&self.lm_head, None)
    }
}

/// **H4 — Dynamic / Semantic Boundary Chunking ("Meaningful Units"):**
/// Predicts boundary probabilities `b_i = sigmoid(w_b^T h_i)` to partition tokens into
/// variable-length semantic spans `I_g = [s_g, e_g)` (capped at `max_chunk_size`), then
/// aggregates each span via differentiable attentive pooling `sum_{i in I_g} alpha_i W_p h_i`.
#[derive(Debug, Clone)]
pub struct DynamicSemanticChunker {
    pub hidden_dim: usize,
    pub threshold: f32,
    pub max_chunk_size: usize,
    /// Boundary projection `[1, D]`.
    pub w_boundary: Tensor,
    /// Attentive pooling query `[1, D]`.
    pub w_query: Tensor,
    /// Value projection `[D, D]`.
    pub w_proj: Tensor,
}

impl DynamicSemanticChunker {
    pub fn new(hidden_dim: usize, threshold: f32, max_chunk_size: usize, rng: &mut Rng) -> Self {
        let std = (1.0 / hidden_dim as f32).sqrt() * 0.5;
        Self {
            hidden_dim,
            threshold,
            max_chunk_size: max_chunk_size.max(1),
            w_boundary: Tensor::randn(vec![1, hidden_dim], std, rng, true),
            w_query: Tensor::randn(vec![1, hidden_dim], std, rng, true),
            w_proj: Tensor::randn(vec![hidden_dim, hidden_dim], std, rng, true),
        }
    }

    /// Segments `x: [T, D]` into variable-length spans and returns `(pooled_chunks [M, D], spans)`.
    pub fn forward(&self, x: &Tensor) -> (Tensor, Vec<(usize, usize)>) {
        let s = x.shape();
        assert_eq!(s.len(), 2);
        let t = s[0];
        let b_probs = x.linear(&self.w_boundary, None).sigmoid().data();

        // Partition [0..T) into contiguous variable-length semantic spans
        let mut spans = Vec::new();
        let mut start = 0;
        for (i, &p) in b_probs.iter().enumerate() {
            let span_len = i + 1 - start;
            if p >= self.threshold || span_len >= self.max_chunk_size || i + 1 == t {
                spans.push((start, i + 1));
                start = i + 1;
            }
        }

        // Attentive pooling over each variable-length span
        let raw_scores = x.linear(&self.w_query, None); // [T, 1]
        let proj = x.linear(&self.w_proj, None); // [T, D]
        let score_data = raw_scores.data();
        let mut pooled_rows = Vec::with_capacity(spans.len());

        for &(st, en) in &spans {
            let max_s = score_data[st..en]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = score_data[st..en]
                .iter()
                .map(|&v| (v - max_s).exp())
                .collect();
            let inv_sum = 1.0 / exps.iter().sum::<f32>();

            let mut acc = proj.slice_rows(st, st + 1).scale(exps[0] * inv_sum);
            for (offset, &e) in exps.iter().enumerate().skip(1) {
                let row = proj.slice_rows(st + offset, st + offset + 1);
                acc = acc.add(&row.scale(e * inv_sum));
            }
            pooled_rows.push(acc);
        }

        (Tensor::concat_rows(&pooled_rows), spans)
    }
}
