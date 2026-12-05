//! PHOTON: Parallel Hierarchical Operation for Top-down Networks (`arXiv:2512.20687`).
//!
//! Implements the multi-level Bottom-Up Hierarchical Encoder, Top-Down Hierarchical Decoder
//! with strictly bounded local attention (`R_l + C_l`), `HierGen` (hierarchical generation
//! with bottom-up re-encoding), and `RecGen` (recursive generation keeping only top-level KV).

use openphoton_core::{KvCache, KvStats, MaskMode, Rng, Tensor};

use crate::baseline::sample_last_logit;
use crate::block::{BlockConfig, TransformerBlock};

#[derive(Debug, Clone)]
pub struct PhotonConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// Chunk sizes `[C_1, ..., C_L]` from finest (`l=1`) to coarsest (`l=L`).
    pub chunk_sizes: Vec<usize>,
    /// Converter prefix lengths `[R_1, ..., R_L]` from finest to coarsest.
    pub prefix_lens: Vec<usize>,
    /// Number of Transformer layers per encoder level `[1..=L]`.
    pub enc_layers: Vec<usize>,
    /// Number of Transformer layers per decoder level `[1..=L]`.
    pub dec_layers: Vec<usize>,
    /// Optional RoPE position scale per encoder level (defaults to 1.0).
    pub encoder_rope_scales: Vec<f32>,
    pub rope_base: f32,
    pub rms_eps: f32,
}

impl PhotonConfig {
    pub fn levels(&self) -> usize {
        let l = self.chunk_sizes.len();
        assert!(l >= 1, "PHOTON requires at least 1 hierarchy level");
        assert_eq!(self.prefix_lens.len(), l);
        assert_eq!(self.enc_layers.len(), l);
        assert_eq!(self.dec_layers.len(), l);
        assert_eq!(self.encoder_rope_scales.len(), l);
        l
    }

    /// Cumulative compression factor `C_{<= L} = prod_{k=1..L} C_k`.
    pub fn total_compression(&self) -> usize {
        self.chunk_sizes.iter().product()
    }

    pub fn block_config(&self) -> BlockConfig {
        BlockConfig {
            hidden_dim: self.hidden_dim,
            intermediate_dim: self.intermediate_dim,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            rope_base: self.rope_base,
            rms_eps: self.rms_eps,
        }
    }
}

/// Context Chunker `C_theta^(l)`: compresses `C_l` vectors `[C_l, D]` into `[1, D]`.
#[derive(Debug, Clone)]
pub struct ContextChunker {
    pub chunk_size: usize,
    pub hidden_dim: usize,
    /// Linear projection `[D, C_l * D]`.
    pub weight: Tensor,
    pub bias: Tensor,
}

impl ContextChunker {
    pub fn new(chunk_size: usize, hidden_dim: usize, rng: &mut Rng) -> Self {
        let in_dim = chunk_size * hidden_dim;
        let std = (1.0 / in_dim as f32).sqrt() * 0.5;
        Self {
            chunk_size,
            hidden_dim,
            weight: Tensor::randn(vec![hidden_dim, in_dim], std, rng, true),
            bias: Tensor::zeros(vec![hidden_dim], true),
        }
    }

    /// Manifold-preserving mean-pooling initialization: `A_g = (1/C_l) sum_{i in I_g} X_i`.
    pub fn new_mean_pool(chunk_size: usize, hidden_dim: usize) -> Self {
        let in_dim = chunk_size * hidden_dim;
        let mut w = vec![0.0f32; hidden_dim * in_dim];
        let inv = 1.0 / (chunk_size as f32);
        for d in 0..hidden_dim {
            for c in 0..chunk_size {
                w[d * in_dim + c * hidden_dim + d] = inv;
            }
        }
        Self {
            chunk_size,
            hidden_dim,
            weight: Tensor::param(w, vec![hidden_dim, in_dim]),
            bias: Tensor::zeros(vec![hidden_dim], true),
        }
    }

    /// Compresses `x: [M * C_l, D]` into `[M, D]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let s = x.shape();
        assert_eq!(s.len(), 2);
        assert_eq!(s[1], self.hidden_dim);
        assert_eq!(
            s[0] % self.chunk_size,
            0,
            "sequence len {} not divisible by chunk_size {}",
            s[0],
            self.chunk_size
        );
        let m = s[0] / self.chunk_size;
        let flat = x.reshape(vec![m, self.chunk_size * self.hidden_dim]);
        flat.linear(&self.weight, Some(&self.bias))
    }

    pub fn named_parameters(&self, prefix: &str) -> Vec<(String, Tensor)> {
        vec![
            (format!("{prefix}.weight"), self.weight.clone()),
            (format!("{prefix}.bias"), self.bias.clone()),
        ]
    }
}

/// Context Converter `U_theta^(l)`: expands coarse latent `[1, D]` into `[R_l, D]` prefix.
#[derive(Debug, Clone)]
pub struct ContextConverter {
    pub prefix_len: usize,
    pub hidden_dim: usize,
    /// Learned start latent `\hat{X}_0^(l)` of shape `[1, D]`.
    pub start_latent: Tensor,
    /// Linear expansion `[R_l * D, D]`.
    pub weight: Tensor,
    pub bias: Tensor,
}

impl ContextConverter {
    pub fn new(prefix_len: usize, hidden_dim: usize, rng: &mut Rng) -> Self {
        let std = (1.0 / hidden_dim as f32).sqrt() * 0.5;
        Self {
            prefix_len,
            hidden_dim,
            start_latent: Tensor::randn(vec![1, hidden_dim], std, rng, true),
            weight: Tensor::randn(vec![prefix_len * hidden_dim, hidden_dim], std, rng, true),
            bias: Tensor::zeros(vec![prefix_len * hidden_dim], true),
        }
    }

    /// Manifold-preserving broadcast initialization: repeats coarse latent `R_l` times.
    pub fn new_broadcast(prefix_len: usize, hidden_dim: usize) -> Self {
        let mut w = vec![0.0f32; prefix_len * hidden_dim * hidden_dim];
        for r in 0..prefix_len {
            for d in 0..hidden_dim {
                w[(r * hidden_dim + d) * hidden_dim + d] = 1.0;
            }
        }
        Self {
            prefix_len,
            hidden_dim,
            start_latent: Tensor::zeros(vec![1, hidden_dim], true),
            weight: Tensor::param(w, vec![prefix_len * hidden_dim, hidden_dim]),
            bias: Tensor::zeros(vec![prefix_len * hidden_dim], true),
        }
    }

    /// Expands a single coarse vector `[1, D]` into `[R_l, D]`.
    pub fn convert_one(&self, latent: &Tensor) -> Tensor {
        assert_eq!(latent.shape(), vec![1, self.hidden_dim]);
        let expanded = latent.linear(&self.weight, Some(&self.bias));
        expanded.reshape(vec![self.prefix_len, self.hidden_dim])
    }

    pub fn named_parameters(&self, prefix: &str) -> Vec<(String, Tensor)> {
        vec![
            (format!("{prefix}.start_latent"), self.start_latent.clone()),
            (format!("{prefix}.weight"), self.weight.clone()),
            (format!("{prefix}.bias"), self.bias.clone()),
        ]
    }
}

/// One level `l` of the Bottom-Up Hierarchical Encoder (`E_theta^(l) = F_theta^(l) o C_theta^(l)`).
#[derive(Debug, Clone)]
pub struct EncoderLevel {
    pub chunker: ContextChunker,
    pub blocks: Vec<TransformerBlock>,
    pub rope_scale: f32,
}

impl EncoderLevel {
    pub fn forward(&self, lower_stream: &Tensor) -> Tensor {
        let mut x = self.chunker.forward(lower_stream);
        for blk in &self.blocks {
            x = blk.forward(&x, MaskMode::Causal, 0, self.rope_scale);
        }
        x
    }

    /// Advances the encoder level by `new_chunks` vectors `a: [new_chunks, D]` using `kv`.
    pub fn step_cached(&self, a: &Tensor, kv: &mut KvCache) -> Tensor {
        let mut x = a.detach();
        for (blk, lkv) in self.blocks.iter().zip(kv.layers.iter_mut()) {
            x = blk.forward_cached(&x, lkv, self.rope_scale);
        }
        x
    }

    pub fn named_parameters(&self, prefix: &str) -> Vec<(String, Tensor)> {
        let mut out = self.chunker.named_parameters(&format!("{prefix}.chunker"));
        for (i, blk) in self.blocks.iter().enumerate() {
            out.extend(blk.named_parameters(&format!("{prefix}.blocks.{i}")));
        }
        out
    }
}

/// One level `l` of the Top-Down Hierarchical Decoder (`D_theta^(l) = G_theta^(l) o U_theta^(l)`).
#[derive(Debug, Clone)]
pub struct DecoderLevel {
    pub chunk_size: usize,
    pub converter: ContextConverter,
    pub blocks: Vec<TransformerBlock>,
}

impl DecoderLevel {
    /// Runs chunk-local causal decoding on `[U_{g-1}; local_inputs]` with strictly bounded
    /// attention span `<= R_l + C_l`.
    pub fn forward_chunk(&self, prefix_u: &Tensor, local_inputs: Option<&Tensor>) -> Tensor {
        let seq = match local_inputs {
            Some(inp) => Tensor::concat_rows(&[prefix_u.clone(), inp.clone()]),
            None => prefix_u.clone(),
        };
        let mut x = seq;
        let max_span = self.converter.prefix_len + self.chunk_size;
        for blk in &self.blocks {
            x = blk.forward(&x, MaskMode::BoundedCausal { window: max_span }, 0, 1.0);
        }
        x
    }

    /// Runs incremental cached local decoding inside a single chunk (local KV discarded at boundary).
    pub fn step_local_cached(&self, x_step: &Tensor, local_kv: &mut KvCache) -> Tensor {
        let mut x = x_step.detach();
        for (blk, lkv) in self.blocks.iter().zip(local_kv.layers.iter_mut()) {
            x = blk.forward_cached(&x, lkv, 1.0);
        }
        x
    }

    pub fn named_parameters(&self, prefix: &str) -> Vec<(String, Tensor)> {
        let mut out = self
            .converter
            .named_parameters(&format!("{prefix}.converter"));
        for (i, blk) in self.blocks.iter().enumerate() {
            out.extend(blk.named_parameters(&format!("{prefix}.blocks.{i}")));
        }
        out
    }
}

/// Full forward output including intermediate streams needed for `L_rec`.
#[derive(Debug, Clone)]
pub struct PhotonForwardOutput {
    /// Output token logits `[T, vocab_size]`.
    pub logits: Tensor,
    /// Bottom-up encoder streams: `encoder_streams[0] = X^(0)` up to `encoder_streams[L] = X^(L)`.
    pub encoder_streams: Vec<Tensor>,
    /// Top-down decoder reconstructions: `decoder_streams[l]` is `\hat{X}^{(l)}` for `l = 0..L`.
    pub decoder_streams: Vec<Tensor>,
}

/// Full multi-level PHOTON model.
#[derive(Debug, Clone)]
pub struct PhotonModel {
    pub cfg: PhotonConfig,
    /// Encoder token embedding `X^(0)` of shape `[vocab_size, hidden_dim]`.
    pub enc_embed: Tensor,
    /// Bottom-up encoder levels `0..L` corresponding to `l = 1..=L`.
    pub encoders: Vec<EncoderLevel>,
    /// Top-down decoder levels `0..L` corresponding to `l = 1..=L` (stored finest-first).
    pub decoders: Vec<DecoderLevel>,
    /// Decoder token embedding for level-1 local autoregressive decoding `[vocab_size, hidden_dim]`.
    pub dec_embed: Tensor,
    pub final_norm: Tensor,
    pub lm_head: Tensor,
}

impl PhotonModel {
    pub fn new(cfg: PhotonConfig, rng: &mut Rng) -> Self {
        let levels = cfg.levels();
        let d = cfg.hidden_dim;
        let std = (1.0 / d as f32).sqrt() * 0.5;
        let bcfg = cfg.block_config();

        let enc_embed = Tensor::randn(vec![cfg.vocab_size, d], std, rng, true);
        let dec_embed = Tensor::randn(vec![cfg.vocab_size, d], std, rng, true);
        let final_norm = Tensor::ones(vec![d], true);
        let lm_head = Tensor::randn(vec![cfg.vocab_size, d], std, rng, true);

        let mut encoders = Vec::with_capacity(levels);
        let mut decoders = Vec::with_capacity(levels);

        for idx in 0..levels {
            let c_l = cfg.chunk_sizes[idx];
            let r_l = cfg.prefix_lens[idx];
            let enc_blocks = (0..cfg.enc_layers[idx])
                .map(|_| TransformerBlock::new(bcfg.clone(), rng))
                .collect();
            encoders.push(EncoderLevel {
                chunker: ContextChunker::new(c_l, d, rng),
                blocks: enc_blocks,
                rope_scale: cfg.encoder_rope_scales[idx],
            });

            let dec_blocks = (0..cfg.dec_layers[idx])
                .map(|_| TransformerBlock::new(bcfg.clone(), rng))
                .collect();
            decoders.push(DecoderLevel {
                chunk_size: c_l,
                converter: ContextConverter::new(r_l, d, rng),
                blocks: dec_blocks,
            });
        }

        Self {
            cfg,
            enc_embed,
            encoders,
            decoders,
            dec_embed,
            final_norm,
            lm_head,
        }
    }

    /// Differentiable full U-Net forward pass (Eq. 8).
    /// `token_ids.len()` must be a positive multiple of `C_{<= L}`.
    pub fn forward(&self, token_ids: &[usize]) -> PhotonForwardOutput {
        let t = token_ids.len();
        let c_total = self.cfg.total_compression();
        assert!(
            t > 0 && t.is_multiple_of(c_total),
            "sequence length {t} must be a positive multiple of C_{{<=L}}={c_total}"
        );
        let levels = self.cfg.levels();

        // 1. Bottom-Up Hierarchical Encoder: X^(0) -> X^(1) -> ... -> X^(L)
        let x0 = Tensor::embedding_lookup(&self.enc_embed, token_ids);
        let mut encoder_streams = Vec::with_capacity(levels + 1);
        encoder_streams.push(x0);
        for l_idx in 0..levels {
            let next_x = self.encoders[l_idx].forward(&encoder_streams[l_idx]);
            encoder_streams.push(next_x);
        }

        // 2. Top-Down Hierarchical Decoder: X^(L) -> \hat{X}^{(L-1)} -> ... -> \hat{X}^{(0)}
        // decoder_streams[l_idx] stores \hat{X}^{(l_idx)} for l_idx in 0..L.
        let mut decoder_streams: Vec<Option<Tensor>> = vec![None; levels];
        let mut upper_hat = encoder_streams[levels].clone(); // \hat{X}^{(L)} = X^{(L)}

        for l_idx in (0..levels).rev() {
            let dec = &self.decoders[l_idx];
            let c_l = dec.chunk_size;
            let r_l = dec.converter.prefix_len;
            let m_l = upper_hat.shape()[0];
            let mut chunk_outputs = Vec::with_capacity(m_l);

            if l_idx == 0 {
                // Token-level local decoder: chunk g conditions on \hat{X}_{g-1}^{(1)}
                // and local token embeddings dec_embed(t_{I_g^{(1)}}).
                let dec_tok_emb = Tensor::embedding_lookup(&self.dec_embed, token_ids);
                for g in 0..m_l {
                    let prev_coarse = if g == 0 {
                        dec.converter.start_latent.clone()
                    } else {
                        upper_hat.slice_rows(g - 1, g)
                    };
                    let u_prev = dec.converter.convert_one(&prev_coarse);
                    let tok_chunk = dec_tok_emb.slice_rows(g * c_l, (g + 1) * c_l);
                    let h = dec.forward_chunk(&u_prev, Some(&tok_chunk));
                    // Output positions R_1 .. R_1 + C_1 predict next tokens causally
                    chunk_outputs.push(h.slice_rows(r_l, r_l + c_l));
                }
            } else {
                // Latent-level local decoder (l >= 2): chunk g conditions on \hat{X}_{g-1}^{(l)}
                // and strictly preceding teacher-forced lower-level states X_{I_g^{(l)}, <j}^{(l-1)}.
                let lower_enc = &encoder_streams[l_idx];
                for g in 0..m_l {
                    let prev_coarse = if g == 0 {
                        dec.converter.start_latent.clone()
                    } else {
                        upper_hat.slice_rows(g - 1, g)
                    };
                    let u_prev = dec.converter.convert_one(&prev_coarse);
                    let local_in = if c_l > 1 {
                        Some(lower_enc.slice_rows(g * c_l, g * c_l + c_l - 1))
                    } else {
                        None
                    };
                    let h = dec.forward_chunk(&u_prev, local_in.as_ref());
                    // Positions R_l - 1 .. R_l + C_l - 1 produce \hat{X}_{I_g^{(l)}}^{(l-1)}
                    chunk_outputs.push(h.slice_rows(r_l - 1, r_l - 1 + c_l));
                }
            }

            let reconstructed = Tensor::concat_rows(&chunk_outputs);
            decoder_streams[l_idx] = Some(reconstructed.clone());
            upper_hat = reconstructed;
        }

        let decoder_streams: Vec<Tensor> =
            decoder_streams.into_iter().map(|x| x.unwrap()).collect();
        let x0_hat = &decoder_streams[0];
        let normed = x0_hat.rms_norm(&self.final_norm, self.cfg.rms_eps);
        let logits = normed.linear(&self.lm_head, None);

        PhotonForwardOutput {
            logits,
            encoder_streams,
            decoder_streams,
        }
    }

    /// Computes PHOTON's auxiliary recursive consistency loss `L_rec` (Eq. 11):
    /// sum_{l=1..L} mean_cosine_distance(\hat{X}^{(l-1)}, X^{(l-1)}).
    pub fn recursive_loss(&self, out: &PhotonForwardOutput) -> Tensor {
        let levels = self.cfg.levels();
        let mut total =
            Tensor::cosine_distance_loss(&out.decoder_streams[0], &out.encoder_streams[0]);
        for l_idx in 1..levels {
            let term = Tensor::cosine_distance_loss(
                &out.decoder_streams[l_idx],
                &out.encoder_streams[l_idx],
            );
            total = total.add(&term);
        }
        total
    }

    /// Hierarchical Generation (`HierGen`, Section 2.3.2):
    /// Maintains global KV caches across all encoder levels `1..=L`, decodes tokens in bounded
    /// local windows (`R_l + C_l`), and re-encodes completed chunks bottom-up.
    /// `prompt.len()` must be a positive multiple of `C_{<= L}`.
    pub fn hiergen_generate(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        greedy: bool,
        rng: &mut Rng,
    ) -> (Vec<usize>, KvStats) {
        let c_total = self.cfg.total_compression();
        assert!(
            !prompt.is_empty() && prompt.len().is_multiple_of(c_total),
            "prompt len {} must be a positive multiple of C_{{<=L}}={c_total}",
            prompt.len()
        );
        let levels = self.cfg.levels();
        let hd = self.cfg.hidden_dim / self.cfg.n_heads;

        // Global encoder KV caches for every level 1..=L
        let mut enc_kvs: Vec<KvCache> = (0..levels)
            .map(|l| KvCache::new(self.cfg.enc_layers[l], self.cfg.n_kv_heads, hd))
            .collect();

        // 1. Hierarchical Prefill on prompt
        let x0_prompt = Tensor::embedding_lookup(&self.enc_embed.detach(), prompt);
        let mut cur_stream = x0_prompt;
        let mut last_enc_latents: Vec<Tensor> = Vec::with_capacity(levels);
        for l_idx in 0..levels {
            let a = self.encoders[l_idx].chunker.forward(&cur_stream).detach();
            let x_l = self.encoders[l_idx].step_cached(&a, &mut enc_kvs[l_idx]);
            let m = x_l.shape()[0];
            last_enc_latents.push(x_l.slice_rows(m - 1, m));
            cur_stream = x_l;
        }

        // We also need the last prompt token to seed the first generated token if needed;
        // in PHOTON, chunk g predicts tokens in chunk g: first token of new chunk is predicted
        // from the last position of the previous chunk. For simplicity and exact alignment with
        // standard LM continuation, we run the final prompt chunk through Dec(1) to get the
        // first next-token prediction.
        let mut tokens = prompt.to_vec();
        let mut local_stats = KvStats::default();

        // Compute logits for the last prompt chunk to get the first generated token.
        let last_prompt_logits = self.forward(prompt).logits;
        let mut next_tok = sample_last_logit(&last_prompt_logits, greedy, rng);

        // 2. Decode meta-contexts of size C_{<=L}, re-encoding bottom-up after each chunk
        let mut generated = 0;
        while generated < max_new_tokens {
            let meta_tokens = self.hiergen_decode_meta_context(
                &last_enc_latents[levels - 1],
                &mut next_tok,
                max_new_tokens - generated,
                greedy,
                rng,
                &mut enc_kvs,
                &mut local_stats,
            );
            generated += meta_tokens.len();
            tokens.extend_from_slice(&meta_tokens);

            // If we completed a full meta-context, refresh top-level latent via bottom-up encoder
            if meta_tokens.len() == c_total && generated < max_new_tokens {
                let x0_new = Tensor::embedding_lookup(&self.enc_embed.detach(), &meta_tokens);
                let mut stream = x0_new;
                for l_idx in 0..levels {
                    let a = self.encoders[l_idx].chunker.forward(&stream).detach();
                    let x_l = self.encoders[l_idx].step_cached(&a, &mut enc_kvs[l_idx]);
                    let m = x_l.shape()[0];
                    last_enc_latents[l_idx] = x_l.slice_rows(m - 1, m);
                    stream = x_l;
                }
            }
        }

        let mut total_stats = KvStats::default();
        for kv in &enc_kvs {
            total_stats.merge(kv.stats());
        }
        // Local decoder KV is bounded and discarded at chunk boundaries; track cumulative reads.
        total_stats.cumulative_elements_read += local_stats.cumulative_elements_read;
        (tokens, total_stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn hiergen_decode_meta_context(
        &self,
        top_latent: &Tensor,
        next_tok: &mut usize,
        remaining: usize,
        greedy: bool,
        rng: &mut Rng,
        enc_kvs: &mut [KvCache],
        local_stats: &mut KvStats,
    ) -> Vec<usize> {
        let levels = self.cfg.levels();
        let _ = enc_kvs; // Used by caller for bottom-up refresh between meta-contexts
        let (meta_toks, _) = self.decode_top_down_recursive(
            levels - 1,
            top_latent,
            next_tok,
            remaining,
            greedy,
            rng,
            local_stats,
        );
        meta_toks
    }

    /// Top-down recursive decoding from `level_idx` down to level 0 (tokens).
    /// Returns `(generated_tokens, level_reconstructions)` where `level_reconstructions`
    /// is `\hat{X}_{I_g^{(l)}}^{(l-1)}` (needed directly by `RecGen` at `level_idx = L-1`!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_top_down_recursive(
        &self,
        level_idx: usize,
        coarse_latent: &Tensor,
        next_tok: &mut usize,
        remaining: usize,
        greedy: bool,
        rng: &mut Rng,
        local_stats: &mut KvStats,
    ) -> (Vec<usize>, Tensor) {
        let dec = &self.decoders[level_idx];
        let c_l = dec.chunk_size;
        let hd = self.cfg.hidden_dim / self.cfg.n_heads;
        let mut local_kv = KvCache::new(dec.blocks.len(), self.cfg.n_kv_heads, hd);
        let u_prev = dec.converter.convert_one(&coarse_latent.detach()).detach();

        if level_idx == 0 {
            // Level 1 (token-level) chunk-local causal decoding: span strictly <= R_1 + C_1.
            let _ = dec.step_local_cached(&u_prev, &mut local_kv);
            let mut toks = Vec::with_capacity(c_l.min(remaining));
            let mut h_outs = Vec::with_capacity(c_l);
            let to_gen = c_l.min(remaining);

            for _ in 0..to_gen {
                let tok = *next_tok;
                toks.push(tok);
                let emb = Tensor::embedding_lookup(&self.dec_embed.detach(), &[tok]);
                let h = dec.step_local_cached(&emb, &mut local_kv);
                let normed = h.rms_norm(&self.final_norm.detach(), self.cfg.rms_eps);
                let logits = normed.linear(&self.lm_head.detach(), None);
                *next_tok = sample_last_logit(&logits, greedy, rng);
                h_outs.push(h);
            }
            // Local KV is discarded upon leaving this chunk!
            debug_assert!(local_kv.seq_len() <= dec.converter.prefix_len + c_l);
            local_stats.merge(local_kv.stats());
            let recon = if h_outs.is_empty() {
                Tensor::zeros(vec![1, self.cfg.hidden_dim], false)
            } else {
                Tensor::concat_rows(&h_outs)
            };
            (toks, recon)
        } else {
            // Higher level (l >= 2): generate C_l lower-level latents autoregressively
            // starting from U_{g-1}^{(l)}, and recursively decode each into tokens.
            let h_prefix = dec.step_local_cached(&u_prev, &mut local_kv);
            let r_l = dec.converter.prefix_len;
            let mut cur_hat = h_prefix.slice_rows(r_l - 1, r_l);

            let mut all_toks = Vec::new();
            let mut recon_rows = Vec::with_capacity(c_l);

            for j in 0..c_l {
                recon_rows.push(cur_hat.clone());
                if all_toks.len() < remaining {
                    let (sub_toks, _) = self.decode_top_down_recursive(
                        level_idx - 1,
                        &cur_hat,
                        next_tok,
                        remaining - all_toks.len(),
                        greedy,
                        rng,
                        local_stats,
                    );
                    all_toks.extend(sub_toks);
                }
                if j + 1 < c_l {
                    cur_hat = dec.step_local_cached(&cur_hat, &mut local_kv);
                }
            }
            debug_assert!(local_kv.seq_len() <= dec.converter.prefix_len + c_l);
            local_stats.merge(local_kv.stats());
            (all_toks, Tensor::concat_rows(&recon_rows))
        }
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = vec![("enc_embed".to_string(), self.enc_embed.clone())];
        for (i, enc) in self.encoders.iter().enumerate() {
            out.extend(enc.named_parameters(&format!("encoders.{i}")));
        }
        for (i, dec) in self.decoders.iter().enumerate() {
            out.extend(dec.named_parameters(&format!("decoders.{i}")));
        }
        out.push(("dec_embed".to_string(), self.dec_embed.clone()));
        out.push(("final_norm".to_string(), self.final_norm.clone()));
        out.push(("lm_head".to_string(), self.lm_head.clone()));
        out
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|t| t.numel()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_photon_cfg(chunk_sizes: Vec<usize>) -> PhotonConfig {
        let l = chunk_sizes.len();
        PhotonConfig {
            vocab_size: 32,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_heads: 4,
            n_kv_heads: 2,
            chunk_sizes,
            prefix_lens: vec![2; l],
            enc_layers: vec![1; l],
            dec_layers: vec![1; l],
            encoder_rope_scales: vec![1.0; l],
            rope_base: 10000.0,
            rms_eps: 1e-5,
        }
    }

    fn verify_strict_causality(model: &PhotonModel, seq: &[usize]) {
        let base_logits = model.forward(seq).logits.data();
        let v = model.cfg.vocab_size;

        for k in 1..seq.len() {
            let mut perturbed = seq.to_vec();
            perturbed[k] = (perturbed[k] + 7) % v;
            let pert_logits = model.forward(&perturbed).logits.data();
            for pos in 0..k {
                for j in 0..v {
                    let diff = (base_logits[pos * v + j] - pert_logits[pos * v + j]).abs();
                    assert!(
                        diff < 1e-5,
                        "CAUSALITY VIOLATION: perturbing token {k} changed logit at pos {pos} (diff={diff})"
                    );
                }
            }
        }
    }

    #[test]
    fn photon_strict_causality_l1() {
        let mut rng = Rng::seed_from_u64(11);
        let model = PhotonModel::new(tiny_photon_cfg(vec![4]), &mut rng);
        let seq = vec![1, 2, 3, 4, 5, 6, 7, 8];
        verify_strict_causality(&model, &seq);
    }

    #[test]
    fn photon_strict_causality_l2() {
        let mut rng = Rng::seed_from_u64(22);
        let model = PhotonModel::new(tiny_photon_cfg(vec![2, 2]), &mut rng);
        let seq = vec![1, 5, 2, 6, 3, 7, 4, 8];
        verify_strict_causality(&model, &seq);
    }

    #[test]
    fn photon_hiergen_runs_and_respects_bounds() {
        let mut rng = Rng::seed_from_u64(33);
        let model = PhotonModel::new(tiny_photon_cfg(vec![2, 2]), &mut rng);
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let (toks, stats) = model.hiergen_generate(&prompt, 8, true, &mut rng);
        assert_eq!(toks.len(), 16);
        assert!(stats.peak_elements_stored > 0);
        assert!(stats.cumulative_elements_read > 0);
    }
}
