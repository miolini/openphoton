//! Reusable LLaMA-style Transformer block (Pre-RMSNorm, RoPE, GQA, SwiGLU) shared by
//! both `BaselineTransformer` and `PhotonModel` encoders/decoders.

use openphoton_core::{apply_rope_slice, LayerKvCache, MaskMode, Rng, Tensor};

#[derive(Debug, Clone)]
pub struct BlockConfig {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
}

impl BlockConfig {
    pub fn head_dim(&self) -> usize {
        assert_eq!(self.hidden_dim % self.n_heads, 0);
        self.hidden_dim / self.n_heads
    }
}

/// Pre-RMSNorm Transformer block with RoPE GQA attention and SwiGLU MLP.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub cfg: BlockConfig,
    pub attn_norm: Tensor,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub ffn_norm: Tensor,
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
}

impl TransformerBlock {
    pub fn new(cfg: BlockConfig, rng: &mut Rng) -> Self {
        let d = cfg.hidden_dim;
        let inter = cfg.intermediate_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim();
        let std = (1.0 / d as f32).sqrt() * 0.5;
        let down_std = (1.0 / inter as f32).sqrt() * 0.5;

        Self {
            cfg,
            attn_norm: Tensor::ones(vec![d], true),
            wq: Tensor::randn(vec![d, d], std, rng, true),
            wk: Tensor::randn(vec![kv_dim, d], std, rng, true),
            wv: Tensor::randn(vec![kv_dim, d], std, rng, true),
            wo: Tensor::randn(vec![d, d], std, rng, true),
            ffn_norm: Tensor::ones(vec![d], true),
            w_gate: Tensor::randn(vec![inter, d], std, rng, true),
            w_up: Tensor::randn(vec![inter, d], std, rng, true),
            w_down: Tensor::randn(vec![d, inter], down_std, rng, true),
        }
    }

    /// Deep-copies all weights into freshly allocated trainable parameter tensors.
    pub fn clone_weights(&self) -> Self {
        let cp = |t: &Tensor| Tensor::param(t.data(), t.shape());
        Self {
            cfg: self.cfg.clone(),
            attn_norm: cp(&self.attn_norm),
            wq: cp(&self.wq),
            wk: cp(&self.wk),
            wv: cp(&self.wv),
            wo: cp(&self.wo),
            ffn_norm: cp(&self.ffn_norm),
            w_gate: cp(&self.w_gate),
            w_up: cp(&self.w_up),
            w_down: cp(&self.w_down),
        }
    }

    /// Differentiable forward pass over `x: [T, D]`.
    pub fn forward(
        &self,
        x: &Tensor,
        mask_mode: MaskMode,
        pos_offset: usize,
        rope_scale: f32,
    ) -> Tensor {
        let hd = self.cfg.head_dim();
        let h = x.rms_norm(&self.attn_norm, self.cfg.rms_eps);
        let q = h.linear(&self.wq, None).rope(
            self.cfg.n_heads,
            hd,
            pos_offset,
            self.cfg.rope_base,
            rope_scale,
        );
        let k = h.linear(&self.wk, None).rope(
            self.cfg.n_kv_heads,
            hd,
            pos_offset,
            self.cfg.rope_base,
            rope_scale,
        );
        let v = h.linear(&self.wv, None);
        let attn = Tensor::attention(
            &q,
            &k,
            &v,
            self.cfg.n_heads,
            self.cfg.n_kv_heads,
            hd,
            mask_mode,
        );
        let x = x.add(&attn.linear(&self.wo, None));

        let h2 = x.rms_norm(&self.ffn_norm, self.cfg.rms_eps);
        let gate = h2.linear(&self.w_gate, None).silu();
        let up = h2.linear(&self.w_up, None);
        let ffn = gate.mul(&up).linear(&self.w_down, None);
        x.add(&ffn)
    }

    /// Incremental KV-cached inference pass over `x: [new_len, D]`.
    pub fn forward_cached(&self, x: &Tensor, kv: &mut LayerKvCache, rope_scale: f32) -> Tensor {
        let s = x.shape();
        let new_len = s[0];
        let hd = self.cfg.head_dim();
        let pos_offset = kv.seq_len;

        let h = x
            .detach()
            .rms_norm(&self.attn_norm.detach(), self.cfg.rms_eps);
        let q_raw = h.linear(&self.wq.detach(), None).data();
        let k_raw = h.linear(&self.wk.detach(), None).data();
        let v_raw = h.linear(&self.wv.detach(), None).data();

        let q_rot = apply_rope_slice(
            &q_raw,
            new_len,
            self.cfg.n_heads,
            hd,
            pos_offset,
            self.cfg.rope_base,
            rope_scale,
        );
        let k_rot = apply_rope_slice(
            &k_raw,
            new_len,
            self.cfg.n_kv_heads,
            hd,
            pos_offset,
            self.cfg.rope_base,
            rope_scale,
        );

        let attn_data = kv.append_and_attend(&q_rot, &k_rot, &v_raw, new_len, self.cfg.n_heads);
        let attn = Tensor::new(attn_data, vec![new_len, self.cfg.hidden_dim], false);
        let x = x.detach().add(&attn.linear(&self.wo.detach(), None));

        let h2 = x.rms_norm(&self.ffn_norm.detach(), self.cfg.rms_eps);
        let gate = h2.linear(&self.w_gate.detach(), None).silu();
        let up = h2.linear(&self.w_up.detach(), None);
        let ffn = gate.mul(&up).linear(&self.w_down.detach(), None);
        x.add(&ffn)
    }

    pub fn named_parameters(&self, prefix: &str) -> Vec<(String, Tensor)> {
        vec![
            (format!("{prefix}.attn_norm"), self.attn_norm.clone()),
            (format!("{prefix}.wq"), self.wq.clone()),
            (format!("{prefix}.wk"), self.wk.clone()),
            (format!("{prefix}.wv"), self.wv.clone()),
            (format!("{prefix}.wo"), self.wo.clone()),
            (format!("{prefix}.ffn_norm"), self.ffn_norm.clone()),
            (format!("{prefix}.w_gate"), self.w_gate.clone()),
            (format!("{prefix}.w_up"), self.w_up.clone()),
            (format!("{prefix}.w_down"), self.w_down.clone()),
        ]
    }

    pub fn num_parameters(&self) -> usize {
        self.named_parameters("b")
            .iter()
            .map(|(_, t)| t.numel())
            .sum()
    }
}
