//! Reference flat LLaMA-style Transformer for A/B benchmarking and conversion source.

use openphoton_core::{KvCache, KvStats, MaskMode, Rng, Tensor};

use crate::block::{BlockConfig, TransformerBlock};

#[derive(Debug, Clone)]
pub struct BaselineConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
}

impl BaselineConfig {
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

#[derive(Debug, Clone)]
pub struct BaselineTransformer {
    pub cfg: BaselineConfig,
    pub embed: Tensor,
    pub layers: Vec<TransformerBlock>,
    pub final_norm: Tensor,
    pub lm_head: Tensor,
}

impl BaselineTransformer {
    pub fn new(cfg: BaselineConfig, rng: &mut Rng) -> Self {
        let std = (1.0 / cfg.hidden_dim as f32).sqrt() * 0.5;
        let embed = Tensor::randn(vec![cfg.vocab_size, cfg.hidden_dim], std, rng, true);
        let bcfg = cfg.block_config();
        let layers = (0..cfg.n_layers)
            .map(|_| TransformerBlock::new(bcfg.clone(), rng))
            .collect();
        let final_norm = Tensor::ones(vec![cfg.hidden_dim], true);
        let lm_head = Tensor::randn(vec![cfg.vocab_size, cfg.hidden_dim], std, rng, true);
        Self {
            cfg,
            embed,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Differentiable forward pass returning logits `[T, vocab_size]`.
    pub fn forward(&self, token_ids: &[usize]) -> Tensor {
        self.forward_with_hiddens(token_ids).0
    }

    /// Returns `(logits, layer_outputs)` where `layer_outputs[i]` is the residual stream after layer `i`.
    pub fn forward_with_hiddens(&self, token_ids: &[usize]) -> (Tensor, Vec<Tensor>) {
        let mut x = Tensor::embedding_lookup(&self.embed, token_ids);
        let mut hiddens = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            x = layer.forward(&x, MaskMode::Causal, 0, 1.0);
            hiddens.push(x.clone());
        }
        let normed = x.rms_norm(&self.final_norm, self.cfg.rms_eps);
        let logits = normed.linear(&self.lm_head, None);
        (logits, hiddens)
    }

    /// Cached forward pass over `token_ids`, updating `kv_cache` in place.
    pub fn forward_cached(&self, token_ids: &[usize], kv: &mut KvCache) -> Tensor {
        let mut x = Tensor::embedding_lookup(&self.embed.detach(), token_ids);
        for (layer, lkv) in self.layers.iter().zip(kv.layers.iter_mut()) {
            x = layer.forward_cached(&x, lkv, 1.0);
        }
        let normed = x.rms_norm(&self.final_norm.detach(), self.cfg.rms_eps);
        normed.linear(&self.lm_head.detach(), None)
    }

    /// Autoregressive generation with KV caching, returning `(full_tokens, kv_stats)`.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        greedy: bool,
        rng: &mut Rng,
    ) -> (Vec<usize>, KvStats) {
        assert!(!prompt.is_empty());
        let hd = self.cfg.hidden_dim / self.cfg.n_heads;
        let mut kv = KvCache::new(self.cfg.n_layers, self.cfg.n_kv_heads, hd);
        let mut tokens = prompt.to_vec();

        // Prefill
        let logits = self.forward_cached(prompt, &mut kv);
        let mut next = sample_last_logit(&logits, greedy, rng);

        for _ in 0..max_new_tokens {
            tokens.push(next);
            let step_logits = self.forward_cached(&[next], &mut kv);
            next = sample_last_logit(&step_logits, greedy, rng);
        }

        (tokens, kv.stats())
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = vec![("embed".to_string(), self.embed.clone())];
        for (i, layer) in self.layers.iter().enumerate() {
            out.extend(layer.named_parameters(&format!("layers.{i}")));
        }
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

pub fn sample_last_logit(logits: &Tensor, greedy: bool, rng: &mut Rng) -> usize {
    let s = logits.shape();
    let (t, v) = (s[0], s[1]);
    let data = logits.data();
    let row = &data[(t - 1) * v..t * v];
    if greedy {
        let mut best_i = 0;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &val) in row.iter().enumerate() {
            if val > best_v {
                best_v = val;
                best_i = i;
            }
        }
        best_i
    } else {
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&x| (x - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut r = rng.next_f32() * sum;
        for (i, &e) in exps.iter().enumerate() {
            r -= e;
            if r <= 0.0 {
                return i;
            }
        }
        v - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> BaselineConfig {
        BaselineConfig {
            vocab_size: 32,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            rope_base: 10000.0,
            rms_eps: 1e-5,
        }
    }

    #[test]
    fn baseline_strict_causality() {
        let mut rng = Rng::seed_from_u64(1);
        let model = BaselineTransformer::new(tiny_cfg(), &mut rng);
        let seq_a = vec![1, 5, 3, 7, 2, 9];
        let mut seq_b = seq_a.clone();
        seq_b[4] = 15; // perturb position 4

        let la = model.forward(&seq_a).data();
        let lb = model.forward(&seq_b).data();
        let v = model.cfg.vocab_size;
        for pos in 0..4 {
            for j in 0..v {
                assert!(
                    (la[pos * v + j] - lb[pos * v + j]).abs() < 1e-6,
                    "causality violated at pos {pos}"
                );
            }
        }
    }

    #[test]
    fn baseline_kv_cache_matches_full_forward() {
        let mut rng = Rng::seed_from_u64(2);
        let model = BaselineTransformer::new(tiny_cfg(), &mut rng);
        let seq = vec![3, 1, 4, 1, 5, 9, 2];
        let full = model.forward(&seq).data();

        let hd = model.cfg.hidden_dim / model.cfg.n_heads;
        let mut kv = KvCache::new(model.cfg.n_layers, model.cfg.n_kv_heads, hd);
        let prefill = model.forward_cached(&seq[..4], &mut kv).data();
        let mut cached_all = prefill;
        for &tok in &seq[4..] {
            cached_all.extend_from_slice(&model.forward_cached(&[tok], &mut kv).data());
        }

        assert_eq!(full.len(), cached_all.len());
        for (i, (&a, &b)) in full.iter().zip(cached_all.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "kv cache mismatch at {i}: full={a}, cached={b}"
            );
        }
    }
}
