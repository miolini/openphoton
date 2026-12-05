//! Recursive Generation (`RecGen`, Section 2.3.3 of `arXiv:2512.20687`) and exactness
//! verification against `HierGen`.

use openphoton_core::{KvCache, KvStats, Rng, Tensor};

use crate::baseline::sample_last_logit;
use crate::photon::PhotonModel;

/// Report comparing `RecGen` vs `HierGen` under exact bottleneck consistency (`\hat{X}^{(L-1)} = X^{(L-1)}`).
#[derive(Debug, Clone)]
pub struct RecGenVerificationReport {
    pub max_top_latent_diff: f32,
    pub tokens_exact_match: bool,
    pub hiergen_global_kv_elems: usize,
    pub recgen_global_kv_elems: usize,
    pub hiergen_kv_reads: usize,
    pub recgen_kv_reads: usize,
}

impl PhotonModel {
    /// Recursive Generation (`RecGen`, Eq. 12-13):
    /// 1. Runs one-time hierarchical prefill on `prompt`.
    /// 2. Discards encoder KV caches at levels `1..L-1`, retaining ONLY `KV^{(L)}`.
    /// 3. At each meta-context step, decodes `C_{<=L}` tokens top-down, re-chunks the
    ///    decoder bottleneck reconstruction `\hat{X}^{(L-1)}` directly via `C_theta^{(L)}`,
    ///    and updates ONLY `KV^{(L)}`.
    pub fn recgen_generate(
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
        let top = levels - 1;
        let hd = self.cfg.hidden_dim / self.cfg.n_heads;

        // 1. One-time bottom-up prefill; only top-level KV^{(L)} is retained!
        let mut cur_stream = Tensor::embedding_lookup(&self.enc_embed.detach(), prompt);
        for enc in self.encoders.iter().take(top) {
            cur_stream = enc.forward(&cur_stream).detach();
        }
        let mut top_kv = KvCache::new(self.cfg.enc_layers[top], self.cfg.n_kv_heads, hd);
        let a_top = self.encoders[top].chunker.forward(&cur_stream).detach();
        let x_top = self.encoders[top].step_cached(&a_top, &mut top_kv);
        let m_top = x_top.shape()[0];
        let mut top_latent = x_top.slice_rows(m_top - 1, m_top);

        // Seed first next-token from final prompt position
        let last_prompt_logits = self.forward(prompt).logits;
        let mut next_tok = sample_last_logit(&last_prompt_logits, greedy, rng);

        let mut tokens = prompt.to_vec();
        let mut local_stats = KvStats::default();
        let mut generated = 0;

        // 2. Meta-context recursive decode loop (no bottom-up re-encoding!)
        while generated < max_new_tokens {
            let (meta_toks, bottleneck_hat) = self.decode_top_down_recursive(
                top,
                &top_latent,
                &mut next_tok,
                max_new_tokens - generated,
                greedy,
                rng,
                &mut local_stats,
            );
            generated += meta_toks.len();
            tokens.extend_from_slice(&meta_toks);

            if meta_toks.len() == c_total && generated < max_new_tokens {
                // Eq. (13): \hat{A}_{g+1}^{(L)} = C_theta^{(L)}(\hat{X}_{I_{g+1}^{(L)}}^{(L-1)})
                let a_hat = self.encoders[top].chunker.forward(&bottleneck_hat).detach();
                top_latent = self.encoders[top].step_cached(&a_hat, &mut top_kv);
            }
        }

        let mut stats = top_kv.stats();
        stats.cumulative_elements_read += local_stats.cumulative_elements_read;
        (tokens, stats)
    }

    /// Verifies the paper's Recursive Consistency Equivalence theorem (Section 2.3.3 / Appendix A):
    /// When bottleneck recursive consistency holds (`\hat{X}^{(L-1)} = X^{(L-1)}`), `RecGen`'s
    /// top-level updates and generated tokens match `HierGen` with full bottom-up re-encoding
    /// within floating-point tolerance, while strictly reducing global KV cache storage.
    pub fn verify_recgen_equivalence(
        &self,
        prompt: &[usize],
        num_meta_steps: usize,
    ) -> RecGenVerificationReport {
        let c_total = self.cfg.total_compression();
        let levels = self.cfg.levels();
        let top = levels - 1;
        let hd = self.cfg.hidden_dim / self.cfg.n_heads;

        // Run HierGen-style bottom-up re-encoding vs RecGen with exact bottleneck substitution
        // (\hat{X}^{(L-1)} := X^{(L-1)}) over `num_meta_steps` meta-contexts.
        let mut hier_kvs: Vec<KvCache> = (0..levels)
            .map(|l| KvCache::new(self.cfg.enc_layers[l], self.cfg.n_kv_heads, hd))
            .collect();
        let mut rec_top_kv = KvCache::new(self.cfg.enc_layers[top], self.cfg.n_kv_heads, hd);

        // Prefill both identically
        let mut stream = Tensor::embedding_lookup(&self.enc_embed.detach(), prompt);
        for l_idx in 0..levels {
            let a = self.encoders[l_idx].chunker.forward(&stream).detach();
            let x_l = self.encoders[l_idx].step_cached(&a, &mut hier_kvs[l_idx]);
            if l_idx == top {
                let _ = self.encoders[top].step_cached(&a, &mut rec_top_kv);
            }
            stream = x_l;
        }
        let m_top = stream.shape()[0];
        let mut hier_top = stream.slice_rows(m_top - 1, m_top);
        let mut rec_top = hier_top.clone();

        let last_logits = self.forward(prompt).logits;
        let mut rng_h = Rng::seed_from_u64(999);
        let mut rng_r = Rng::seed_from_u64(999);
        let mut next_h = sample_last_logit(&last_logits, true, &mut rng_h);
        let mut next_r = sample_last_logit(&last_logits, true, &mut rng_r);

        let mut max_diff = 0.0f32;
        let mut all_match = true;
        let mut local_h = KvStats::default();
        let mut local_r = KvStats::default();

        for _ in 0..num_meta_steps {
            let (toks_h, _) = self.decode_top_down_recursive(
                top,
                &hier_top,
                &mut next_h,
                c_total,
                true,
                &mut rng_h,
                &mut local_h,
            );
            let (toks_r, _) = self.decode_top_down_recursive(
                top,
                &rec_top,
                &mut next_r,
                c_total,
                true,
                &mut rng_r,
                &mut local_r,
            );
            if toks_h != toks_r {
                all_match = false;
            }

            // HierGen bottom-up re-encode through all levels 0..=top
            let mut s_h = Tensor::embedding_lookup(&self.enc_embed.detach(), &toks_h);
            for l_idx in 0..top {
                let a = self.encoders[l_idx].chunker.forward(&s_h).detach();
                s_h = self.encoders[l_idx].step_cached(&a, &mut hier_kvs[l_idx]);
            }
            let x_bottleneck_true = s_h; // X^{(L-1)}
            let a_h = self.encoders[top]
                .chunker
                .forward(&x_bottleneck_true)
                .detach();
            hier_top = self.encoders[top].step_cached(&a_h, &mut hier_kvs[top]);

            // RecGen update under exact consistency \hat{X}^{(L-1)} = X^{(L-1)}
            let a_r = self.encoders[top]
                .chunker
                .forward(&x_bottleneck_true)
                .detach();
            rec_top = self.encoders[top].step_cached(&a_r, &mut rec_top_kv);

            for (vh, vr) in hier_top.data().iter().zip(rec_top.data().iter()) {
                let d = (vh - vr).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }

        let mut hier_global = 0;
        let mut hier_reads = local_h.cumulative_elements_read;
        for kv in &hier_kvs {
            let s = kv.stats();
            hier_global += s.peak_elements_stored;
            hier_reads += s.cumulative_elements_read;
        }
        let rec_s = rec_top_kv.stats();
        let rec_global = rec_s.peak_elements_stored;
        let rec_reads = rec_s.cumulative_elements_read + local_r.cumulative_elements_read;

        RecGenVerificationReport {
            max_top_latent_diff: max_diff,
            tokens_exact_match: all_match,
            hiergen_global_kv_elems: hier_global,
            recgen_global_kv_elems: rec_global,
            hiergen_kv_reads: hier_reads,
            recgen_kv_reads: rec_reads,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::{BaselineConfig, BaselineTransformer};
    use crate::photon::PhotonConfig;

    fn test_photon_l2() -> PhotonModel {
        let mut rng = Rng::seed_from_u64(42);
        let cfg = PhotonConfig {
            vocab_size: 32,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_heads: 4,
            n_kv_heads: 2,
            chunk_sizes: vec![2, 2],
            prefix_lens: vec![2, 2],
            enc_layers: vec![1, 1],
            dec_layers: vec![1, 1],
            encoder_rope_scales: vec![1.0, 1.0],
            rope_base: 10000.0,
            rms_eps: 1e-5,
        };
        PhotonModel::new(cfg, &mut rng)
    }

    #[test]
    fn recgen_exact_equivalence_under_bottleneck_consistency() {
        let model = test_photon_l2();
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let report = model.verify_recgen_equivalence(&prompt, 4);
        assert!(report.tokens_exact_match, "tokens must match exactly");
        assert!(
            report.max_top_latent_diff < 1e-5,
            "top latent diff {} >= 1e-5",
            report.max_top_latent_diff
        );
        // For L=2 (C_1=2, C_2=2), HierGen stores KV^(1) + KV^(2) = 3x KV^(2), RecGen stores only KV^(2)!
        assert!(
            report.recgen_global_kv_elems < report.hiergen_global_kv_elems,
            "RecGen global KV ({}) must be strictly smaller than HierGen ({})",
            report.recgen_global_kv_elems,
            report.hiergen_global_kv_elems
        );
    }

    #[test]
    fn recgen_drastically_reduces_kv_vs_baseline_transformer() {
        let mut rng = Rng::seed_from_u64(7);
        let photon = test_photon_l2();
        let base_cfg = BaselineConfig {
            vocab_size: 32,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_layers: 4, // same total layer count as PHOTON (1+1+1+1)
            n_heads: 4,
            n_kv_heads: 2,
            rope_base: 10000.0,
            rms_eps: 1e-5,
        };
        let baseline = BaselineTransformer::new(base_cfg, &mut rng);

        let prompt: Vec<usize> = (0..32).map(|i| i % 32).collect();
        let (base_toks, base_stats) = baseline.generate(&prompt, 32, true, &mut rng);
        let (rec_toks, rec_stats) = photon.recgen_generate(&prompt, 32, true, &mut rng);
        assert_eq!(base_toks.len(), 64);
        assert_eq!(rec_toks.len(), 64);

        // Baseline: 4 layers * 64 tokens; RecGen: 1 top layer * (64/4 = 16) chunks -> 16x smaller KV!
        assert!(
            rec_stats.peak_elements_stored * 10 <= base_stats.peak_elements_stored,
            "expected >=10x peak KV reduction: baseline={}, recgen={}",
            base_stats.peak_elements_stored,
            rec_stats.peak_elements_stored
        );
        assert!(
            rec_stats.cumulative_elements_read < base_stats.cumulative_elements_read,
            "expected lower KV reads: baseline={}, recgen={}",
            base_stats.cumulative_elements_read,
            rec_stats.cumulative_elements_read
        );
    }
}
