//! Training loops for `BaselineTransformer` (`L_token`) and `PhotonModel` (`L_token + alpha * L_rec`).

use openphoton_core::Rng;
use openphoton_model::{BaselineTransformer, PhotonModel};

use crate::optim::{AdamW, AdamWConfig};

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub seq_len: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    /// Weight `alpha` on PHOTON's recursive cosine distance loss `L_rec` (Eq. 9).
    pub alpha_rec: f32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 50,
            seq_len: 16,
            lr: 5e-3,
            min_lr: 5e-4,
            warmup_steps: 5,
            weight_decay: 0.01,
            grad_clip: 1.0,
            alpha_rec: 0.5,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StepMetrics {
    pub step: usize,
    pub total_loss: f32,
    pub token_loss: f32,
    pub rec_loss: f32,
    pub lr: f32,
}

/// Samples a `(input, target)` window of length `seq_len` from `corpus`.
pub fn sample_window(corpus: &[usize], seq_len: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    assert!(
        corpus.len() > seq_len,
        "corpus len {} must exceed seq_len {}",
        corpus.len(),
        seq_len
    );
    let max_start = corpus.len() - seq_len - 1;
    let start = if max_start == 0 {
        0
    } else {
        rng.next_usize(max_start + 1)
    };
    let inputs = corpus[start..start + seq_len].to_vec();
    let targets = corpus[start + 1..start + seq_len + 1].to_vec();
    (inputs, targets)
}

/// Trains a `BaselineTransformer` using standard next-token cross-entropy loss.
pub fn train_baseline(
    model: &BaselineTransformer,
    corpus: &[usize],
    cfg: &TrainConfig,
) -> Vec<StepMetrics> {
    let mut rng = Rng::seed_from_u64(cfg.seed);
    let mut opt = AdamW::new(
        model.parameters(),
        AdamWConfig {
            lr: cfg.lr,
            min_lr: cfg.min_lr,
            weight_decay: cfg.weight_decay,
            grad_clip: cfg.grad_clip,
            warmup_steps: cfg.warmup_steps,
            total_steps: cfg.steps,
            ..Default::default()
        },
    );

    let mut history = Vec::with_capacity(cfg.steps);
    for step in 0..cfg.steps {
        let (inputs, targets) = sample_window(corpus, cfg.seq_len, &mut rng);
        opt.zero_grad();
        let logits = model.forward(&inputs);
        let loss = logits.cross_entropy_loss(&targets);
        let loss_val = loss.item();
        loss.backward();
        let lr = opt.step();
        history.push(StepMetrics {
            step,
            total_loss: loss_val,
            token_loss: loss_val,
            rec_loss: 0.0,
            lr,
        });
    }
    history
}

/// Trains a `PhotonModel` from scratch minimizing `L_PHOTON = L_token + alpha * L_rec` (Eq. 9).
pub fn train_photon(model: &PhotonModel, corpus: &[usize], cfg: &TrainConfig) -> Vec<StepMetrics> {
    let c_total = model.cfg.total_compression();
    assert!(
        cfg.seq_len.is_multiple_of(c_total),
        "seq_len {} must be divisible by C_{{<=L}}={c_total}",
        cfg.seq_len
    );
    let mut rng = Rng::seed_from_u64(cfg.seed);
    let mut opt = AdamW::new(
        model.parameters(),
        AdamWConfig {
            lr: cfg.lr,
            min_lr: cfg.min_lr,
            weight_decay: cfg.weight_decay,
            grad_clip: cfg.grad_clip,
            warmup_steps: cfg.warmup_steps,
            total_steps: cfg.steps,
            ..Default::default()
        },
    );

    let mut history = Vec::with_capacity(cfg.steps);
    for step in 0..cfg.steps {
        let (inputs, targets) = sample_window(corpus, cfg.seq_len, &mut rng);
        opt.zero_grad();
        let out = model.forward(&inputs);
        let l_token = out.logits.cross_entropy_loss(&targets);
        let l_rec = model.recursive_loss(&out);
        let total = if cfg.alpha_rec > 0.0 {
            l_token.add(&l_rec.scale(cfg.alpha_rec))
        } else {
            l_token.clone()
        };
        let total_val = total.item();
        let tok_val = l_token.item();
        let rec_val = l_rec.item();

        total.backward();
        let lr = opt.step();
        history.push(StepMetrics {
            step,
            total_loss: total_val,
            token_loss: tok_val,
            rec_loss: rec_val,
            lr,
        });
    }
    history
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ByteTokenizer;
    use openphoton_core::{load_checkpoint, save_checkpoint};
    use openphoton_model::{BaselineConfig, PhotonConfig};

    #[test]
    fn train_photon_decreases_token_and_rec_loss() {
        let tok = ByteTokenizer::new();
        let text = "openphoton hierarchical top-down network in pure rust! ".repeat(4);
        let corpus = tok.encode(&text);

        let mut rng = Rng::seed_from_u64(10);
        let cfg = PhotonConfig {
            vocab_size: ByteTokenizer::VOCAB_SIZE,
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
        let model = PhotonModel::new(cfg, &mut rng);
        let tcfg = TrainConfig {
            steps: 25,
            seq_len: 16,
            lr: 2e-2,
            min_lr: 5e-3,
            warmup_steps: 2,
            alpha_rec: 1.0,
            seed: 42,
            ..Default::default()
        };
        let hist = train_photon(&model, &corpus, &tcfg);
        let first = hist.first().unwrap();
        let last = hist.last().unwrap();
        assert!(
            last.token_loss < first.token_loss,
            "expected token_loss to drop: {} -> {}",
            first.token_loss,
            last.token_loss
        );
        assert!(
            last.rec_loss < first.rec_loss,
            "expected rec_loss to drop: {} -> {}",
            first.rec_loss,
            last.rec_loss
        );

        // Verify OPHT checkpoint round-trip
        let tmp = std::env::temp_dir().join("openphoton_test_ckpt.opht");
        save_checkpoint(&tmp, &model.named_parameters()).unwrap();
        let loaded = load_checkpoint(&tmp).unwrap();
        assert_eq!(loaded.len(), model.named_parameters().len());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn train_baseline_decreases_loss() {
        let tok = ByteTokenizer::new();
        let text = "transformer baseline training test in pure rust. ".repeat(4);
        let corpus = tok.encode(&text);
        let mut rng = Rng::seed_from_u64(99);
        let cfg = BaselineConfig {
            vocab_size: ByteTokenizer::VOCAB_SIZE,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            rope_base: 10000.0,
            rms_eps: 1e-5,
        };
        let model = BaselineTransformer::new(cfg, &mut rng);
        let tcfg = TrainConfig {
            steps: 20,
            seq_len: 16,
            lr: 2e-2,
            min_lr: 5e-3,
            warmup_steps: 2,
            ..Default::default()
        };
        let hist = train_baseline(&model, &corpus, &tcfg);
        assert!(hist.last().unwrap().token_loss < hist.first().unwrap().token_loss);
    }
}
