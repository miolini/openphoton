//! Two-stage Transformer-to-PHOTON distillation pipeline:
//! - Stage 1: Freeze coarse trunk `F^(L)`, warm up grafted bridges (`C_theta`, `U_theta`) and local
//!   decoder `G^(1)` with KL distillation + mean-pooled teacher hidden alignment.
//! - Stage 2: Unfreeze all weights and run joint `(1 - gamma) * L_token + gamma * KL + alpha * L_rec`.

use openphoton_core::{Rng, Tensor};
use openphoton_model::{BaselineTransformer, PhotonModel};
use openphoton_train::{sample_window, AdamW, AdamWConfig};

use crate::strategies::{structural_convert, ConversionStrategy};

#[derive(Debug, Clone)]
pub struct DistillConfig {
    pub stage1_steps: usize,
    pub stage2_steps: usize,
    pub seq_len: usize,
    pub lr_stage1: f32,
    pub lr_stage2: f32,
    pub kl_temp: f32,
    /// Weight `gamma` on KL distillation vs `(1 - gamma)` on ground-truth `L_token` in Stage 2.
    pub kl_weight: f32,
    /// Weight `lambda_hid` on hidden-state alignment MSE in Stage 1.
    pub hidden_weight: f32,
    /// Weight `alpha` on PHOTON's recursive consistency loss `L_rec` in Stage 2.
    pub alpha_rec: f32,
    pub seed: u64,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            stage1_steps: 15,
            stage2_steps: 25,
            seq_len: 16,
            lr_stage1: 1e-2,
            lr_stage2: 5e-3,
            kl_temp: 2.0,
            kl_weight: 0.5,
            hidden_weight: 0.25,
            alpha_rec: 0.5,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConversionReport {
    pub strategy_name: String,
    pub source_params: usize,
    pub converted_params: usize,
    pub initial_kl: f32,
    pub final_kl: f32,
    pub initial_token_loss: f32,
    pub final_token_loss: f32,
    pub final_rec_loss: f32,
}

fn mean_pool_chunks(h: &Tensor, chunk_size: usize) -> Tensor {
    let s = h.shape();
    let (t, d) = (s[0], s[1]);
    let m = t / chunk_size;
    let hd = h.data();
    let mut pooled = vec![0.0f32; m * d];
    let inv = 1.0 / (chunk_size as f32);
    for g in 0..m {
        for c in 0..chunk_size {
            let row = &hd[(g * chunk_size + c) * d..(g * chunk_size + c + 1) * d];
            for j in 0..d {
                pooled[g * d + j] += row[j] * inv;
            }
        }
    }
    Tensor::new(pooled, vec![m, d], false)
}

/// Converts a pretrained `BaselineTransformer` into a `PhotonModel` (H1 or H2) and executes
/// two-stage KL + hidden alignment + recursive consistency distillation.
pub fn convert_and_distill(
    teacher: &BaselineTransformer,
    strategy: &ConversionStrategy,
    corpus: &[usize],
    cfg: &DistillConfig,
) -> (PhotonModel, ConversionReport) {
    let mut rng = Rng::seed_from_u64(cfg.seed);
    let student = structural_convert(teacher, strategy, &mut rng);
    let c_total = student.cfg.total_compression();
    assert!(
        cfg.seq_len.is_multiple_of(c_total),
        "seq_len {} must be a multiple of C_{{<=L}}={c_total}",
        cfg.seq_len
    );

    let strategy_name = match strategy {
        ConversionStrategy::H1UNetSplitGraft { .. } => "H1: U-Net Split & Graft".to_string(),
        ConversionStrategy::H1MultiLevelSplitGraft { .. } => {
            "H1-Multi: Multi-Level U-Net Split & Graft".to_string()
        }
        ConversionStrategy::H2HeavyTrunkThinShell { .. } => {
            "H2: Heavy Trunk + Thin Local Shell".to_string()
        }
    };

    // Measure initial KL and token loss on a fixed eval window
    let (eval_in, eval_tgt) = sample_window(corpus, cfg.seq_len, &mut Rng::seed_from_u64(cfg.seed));
    let (teacher_eval_logits, _) = teacher.forward_with_hiddens(&eval_in);
    let teacher_eval_logits = teacher_eval_logits.detach();
    let init_out = student.forward(&eval_in);
    let initial_kl =
        Tensor::kl_divergence_loss(&init_out.logits, &teacher_eval_logits, cfg.kl_temp).item();
    let initial_token_loss = init_out.logits.cross_entropy_loss(&eval_tgt).item();

    // --- Stage 1: Freeze coarse trunk encoder blocks, train bridges + local decoder ---
    for enc in &student.encoders {
        for blk in &enc.blocks {
            for (_, p) in blk.named_parameters("b") {
                p.set_requires_grad(false);
            }
        }
    }
    let mut opt1 = AdamW::new(
        student.parameters(),
        AdamWConfig {
            lr: cfg.lr_stage1,
            min_lr: cfg.lr_stage1 * 0.2,
            warmup_steps: 2,
            total_steps: cfg.stage1_steps.max(1),
            ..Default::default()
        },
    );
    let levels = student.cfg.levels();
    let total_enc_layers: usize = student.encoders.iter().map(|e| e.blocks.len()).sum();
    let split_layer_idx = total_enc_layers
        .saturating_sub(1)
        .min(teacher.layers.len() - 1);

    for _ in 0..cfg.stage1_steps {
        let (inputs, _) = sample_window(corpus, cfg.seq_len, &mut rng);
        let (t_logits, t_hiddens) = teacher.forward_with_hiddens(&inputs);
        let t_logits = t_logits.detach();
        let t_pooled = mean_pool_chunks(&t_hiddens[split_layer_idx].detach(), c_total);

        opt1.zero_grad();
        let out = student.forward(&inputs);
        let l_kl = Tensor::kl_divergence_loss(&out.logits, &t_logits, cfg.kl_temp);
        let l_hid = Tensor::mse_loss(&out.encoder_streams[levels], &t_pooled);
        let loss = l_kl.add(&l_hid.scale(cfg.hidden_weight));
        loss.backward();
        opt1.step();
    }

    // --- Stage 2: Unfreeze all weights, joint KL + L_token + alpha * L_rec ---
    for p in student.parameters() {
        p.set_requires_grad(true);
    }
    let mut opt2 = AdamW::new(
        student.parameters(),
        AdamWConfig {
            lr: cfg.lr_stage2,
            min_lr: cfg.lr_stage2 * 0.2,
            warmup_steps: 2,
            total_steps: cfg.stage2_steps.max(1),
            ..Default::default()
        },
    );

    for _ in 0..cfg.stage2_steps {
        let (inputs, targets) = sample_window(corpus, cfg.seq_len, &mut rng);
        let t_logits = teacher.forward(&inputs).detach();

        opt2.zero_grad();
        let out = student.forward(&inputs);
        let l_tok = out.logits.cross_entropy_loss(&targets);
        let l_kl = Tensor::kl_divergence_loss(&out.logits, &t_logits, cfg.kl_temp);
        let l_rec = student.recursive_loss(&out);

        let loss = l_tok
            .scale(1.0 - cfg.kl_weight)
            .add(&l_kl.scale(cfg.kl_weight))
            .add(&l_rec.scale(cfg.alpha_rec));
        loss.backward();
        opt2.step();
    }

    let final_out = student.forward(&eval_in);
    let final_kl =
        Tensor::kl_divergence_loss(&final_out.logits, &teacher_eval_logits, cfg.kl_temp).item();
    let final_token_loss = final_out.logits.cross_entropy_loss(&eval_tgt).item();
    let final_rec_loss = student.recursive_loss(&final_out).item();

    let report = ConversionReport {
        strategy_name,
        source_params: teacher.num_parameters(),
        converted_params: student.num_parameters(),
        initial_kl,
        final_kl,
        initial_token_loss,
        final_token_loss,
        final_rec_loss,
    };
    (student, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategies::{DynamicSemanticChunker, HybridSurgeryModel};
    use openphoton_model::BaselineConfig;
    use openphoton_train::{train_baseline, ByteTokenizer, TrainConfig};

    fn trained_teacher() -> (BaselineTransformer, Vec<usize>) {
        let tok = ByteTokenizer::new();
        let text =
            "fujitsu photon hierarchical top-down transformer conversion in rust! ".repeat(4);
        let corpus = tok.encode(&text);
        let mut rng = Rng::seed_from_u64(5);
        let cfg = BaselineConfig {
            vocab_size: ByteTokenizer::VOCAB_SIZE,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_layers: 3,
            n_heads: 4,
            n_kv_heads: 2,
            rope_base: 10000.0,
            rms_eps: 1e-5,
        };
        let teacher = BaselineTransformer::new(cfg, &mut rng);
        train_baseline(
            &teacher,
            &corpus,
            &TrainConfig {
                steps: 35,
                seq_len: 16,
                lr: 2e-2,
                min_lr: 5e-3,
                warmup_steps: 2,
                ..Default::default()
            },
        );
        (teacher, corpus)
    }

    #[test]
    fn h1_unet_split_graft_distills_and_runs_recgen() {
        let (teacher, corpus) = trained_teacher();
        let strategy = ConversionStrategy::H1UNetSplitGraft {
            chunk_size: 4,
            prefix_len: 2,
            dec_layers: 1,
        };
        let (photon, report) = convert_and_distill(
            &teacher,
            &strategy,
            &corpus,
            &DistillConfig {
                stage1_steps: 15,
                stage2_steps: 20,
                seq_len: 16,
                lr_stage1: 2e-2,
                lr_stage2: 1e-2,
                kl_weight: 0.8,
                alpha_rec: 0.2,
                ..Default::default()
            },
        );
        assert!(
            report.final_kl < report.initial_kl,
            "H1 expected KL drop: {} -> {}",
            report.initial_kl,
            report.final_kl
        );
        assert!(
            report.final_token_loss < report.initial_token_loss,
            "H1 expected token loss drop: {} -> {}",
            report.initial_token_loss,
            report.final_token_loss
        );
        let mut rng = Rng::seed_from_u64(1);
        let (toks, stats) = photon.recgen_generate(&corpus[..16], 8, true, &mut rng);
        assert_eq!(toks.len(), 24);
        assert!(stats.peak_elements_stored > 0);
    }

    #[test]
    fn h2_heavy_trunk_thin_shell_distills() {
        let (teacher, corpus) = trained_teacher();
        let strategy = ConversionStrategy::H2HeavyTrunkThinShell {
            chunk_size: 4,
            prefix_len: 2,
            thin_dec_layers: 1,
        };
        let (photon, report) = convert_and_distill(
            &teacher,
            &strategy,
            &corpus,
            &DistillConfig {
                stage1_steps: 15,
                stage2_steps: 20,
                seq_len: 16,
                lr_stage1: 2e-2,
                lr_stage2: 1e-2,
                kl_weight: 0.8,
                alpha_rec: 0.2,
                ..Default::default()
            },
        );
        assert_eq!(photon.encoders[0].blocks.len(), teacher.layers.len());
        assert!(report.final_kl < report.initial_kl);
    }

    #[test]
    fn h3_attention_surgery_preserves_strict_causality() {
        let (teacher, _) = trained_teacher();
        let hybrid = HybridSurgeryModel::from_baseline(&teacher, 4, 4, &[1]);
        let seq_a = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let mut seq_b = seq_a.clone();
        seq_b[5] = 99;
        let la = hybrid.forward(&seq_a).data();
        let lb = hybrid.forward(&seq_b).data();
        let v = hybrid.vocab_size;
        for pos in 0..5 {
            for j in 0..v {
                assert!((la[pos * v + j] - lb[pos * v + j]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn h4_dynamic_semantic_chunker_produces_valid_spans() {
        let mut rng = Rng::seed_from_u64(77);
        let chunker = DynamicSemanticChunker::new(16, 0.5, 4, &mut rng);
        let x = Tensor::randn(vec![12, 16], 0.5, &mut rng, true);
        let (pooled, spans) = chunker.forward(&x);
        assert_eq!(pooled.shape()[0], spans.len());
        assert_eq!(pooled.shape()[1], 16);
        assert_eq!(spans.first().unwrap().0, 0);
        assert_eq!(spans.last().unwrap().1, 12);
        // Verify backward flows through attentive pooling
        pooled.sum().backward();
        assert!(x.grad().iter().any(|&g| g.abs() > 0.0));
    }
}
