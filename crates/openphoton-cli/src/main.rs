//! OpenPhoton CLI: train, generate, convert, verify-recgen, bench, and end-to-end demo.

use std::env;
use std::fs;
use std::time::Instant;

use openphoton_convert::{convert_and_distill, ConversionStrategy, DistillConfig};
use openphoton_core::Rng;
use openphoton_model::{BaselineConfig, BaselineTransformer, PhotonConfig, PhotonModel};
use openphoton_train::{train_baseline, train_photon, ByteTokenizer, TrainConfig};

const DEFAULT_CORPUS: &str = "OpenPhoton is a pure-Rust reimplementation of PHOTON: Parallel Hierarchical Operation for Top-down Networks. Instead of horizontal token-by-token scanning over an ever-growing KV cache, PHOTON compresses context hierarchically bottom-up and decodes top-down in bounded local windows with recursive generation (RecGen). ";

fn print_usage() {
    println!(
        "OpenPhoton CLI v{}\n\n\
         USAGE:\n  \
           openphoton <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n  \
           demo                                                 Run full end-to-end MVP pipeline showcase\n  \
           train [--corpus F] [--steps N] [--out P]             Train a 2-level PHOTON model from scratch\n  \
           generate --checkpoint P --prompt S [--max-tokens N] [--mode recgen|hiergen]\n  \
                                                                Load a saved .opht checkpoint and generate text\n  \
           convert [--strategy h1|h1-multi|h2] [--corpus F] [--teacher-steps N] [--distill-steps N] [--out P]\n  \
                                                                Train baseline Transformer and convert to PHOTON\n  \
           verify-recgen                                        Verify RecGen == HierGen exactness & KV reduction\n  \
           bench [--prompt N] [--gen N]                         Benchmark Baseline vs HierGen vs RecGen\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> usize {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == flag {
            if let Ok(v) = args[i + 1].parse::<usize>() {
                return v;
            }
        }
    }
    default
}

fn parse_str_flag<'a>(args: &'a [String], flag: &str, default: &'a str) -> &'a str {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == flag {
            return &args[i + 1];
        }
    }
    default
}

fn load_corpus(path: &str) -> String {
    if path.is_empty() {
        DEFAULT_CORPUS.repeat(3)
    } else {
        fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read corpus file '{path}': {e}"))
    }
}

fn default_photon_l2_cfg() -> PhotonConfig {
    PhotonConfig {
        vocab_size: ByteTokenizer::VOCAB_SIZE,
        hidden_dim: 32,
        intermediate_dim: 64,
        n_heads: 4,
        n_kv_heads: 2,
        chunk_sizes: vec![2, 2], // C_1=2, C_2=2 -> C_{<=L}=4
        prefix_lens: vec![2, 2],
        enc_layers: vec![1, 1],
        dec_layers: vec![1, 1],
        encoder_rope_scales: vec![1.0, 1.0],
        rope_base: 10000.0,
        rms_eps: 1e-5,
    }
}

fn default_baseline_cfg(n_layers: usize) -> BaselineConfig {
    BaselineConfig {
        vocab_size: ByteTokenizer::VOCAB_SIZE,
        hidden_dim: 32,
        intermediate_dim: 64,
        n_layers,
        n_heads: 4,
        n_kv_heads: 2,
        rope_base: 10000.0,
        rms_eps: 1e-5,
    }
}

fn cmd_train(corpus_path: &str, steps: usize, out_path: Option<&str>) {
    let tok = ByteTokenizer::new();
    let corpus = tok.encode(&load_corpus(corpus_path));
    let mut rng = Rng::seed_from_u64(42);
    let model = PhotonModel::new(default_photon_l2_cfg(), &mut rng);

    println!(
        "[train] PHOTON L=2 (C=[2,2], C_total=4) | params={} | steps={steps}",
        model.num_parameters()
    );
    let t0 = Instant::now();
    let hist = train_photon(
        &model,
        &corpus,
        &TrainConfig {
            steps,
            seq_len: 16,
            lr: 1.5e-2,
            min_lr: 3e-3,
            warmup_steps: 3,
            alpha_rec: 0.5,
            seed: 42,
            ..Default::default()
        },
    );
    let elapsed = t0.elapsed().as_secs_f32();
    let first = hist.first().unwrap();
    let last = hist.last().unwrap();
    println!(
        "  step 0:  total={:.4} (L_token={:.4}, L_rec={:.4})",
        first.total_loss, first.token_loss, first.rec_loss
    );
    println!(
        "  step {}: total={:.4} (L_token={:.4}, L_rec={:.4}) | elapsed={:.2}s",
        last.step, last.total_loss, last.token_loss, last.rec_loss, elapsed
    );

    if let Some(path) = out_path {
        model
            .save_to_file(path)
            .expect("failed to save self-describing PHOTON checkpoint");
        println!("  saved checkpoint -> {path}");
    }

    let prompt = tok.pad_to_multiple(&tok.encode("OpenPhoton is a "), 4);
    let (gen_toks, stats) = model.recgen_generate(&prompt, 24, true, &mut rng);
    println!(
        "  RecGen sample: {:?} (peak global KV = {} bytes)",
        tok.decode(&gen_toks),
        stats.peak_bytes()
    );
}

fn cmd_generate(checkpoint: &str, prompt_str: &str, max_tokens: usize, mode: &str) {
    assert!(
        !checkpoint.is_empty(),
        "generate requires --checkpoint <PATH>"
    );
    let model = PhotonModel::load_from_file(checkpoint)
        .unwrap_or_else(|e| panic!("failed to load checkpoint '{checkpoint}': {e}"));
    let tok = ByteTokenizer::new();
    let c_total = model.cfg.total_compression();
    let prompt = tok.pad_to_multiple(&tok.encode(prompt_str), c_total);
    let mut rng = Rng::seed_from_u64(0);

    let t0 = Instant::now();
    let (gen_toks, stats) = match mode {
        "hiergen" => model.hiergen_generate(&prompt, max_tokens, true, &mut rng),
        _ => model.recgen_generate(&prompt, max_tokens, true, &mut rng),
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[generate] checkpoint={checkpoint} | mode={mode} | L={} C={:?} | elapsed={elapsed_ms:.2}ms",
        model.cfg.levels(),
        model.cfg.chunk_sizes
    );
    println!(
        "  peak global KV = {} bytes | cumulative KV reads = {} bytes",
        stats.peak_bytes(),
        stats.cumulative_bytes_read()
    );
    println!("  output: {:?}", tok.decode(&gen_toks));
}

fn cmd_convert(
    strategy_name: &str,
    corpus_path: &str,
    teacher_steps: usize,
    distill_steps: usize,
    out_path: Option<&str>,
) {
    let tok = ByteTokenizer::new();
    let corpus = tok.encode(&load_corpus(corpus_path));
    let mut rng = Rng::seed_from_u64(7);
    let teacher = BaselineTransformer::new(default_baseline_cfg(4), &mut rng);

    println!(
        "[convert] Training source BaselineTransformer (4 layers, params={}) for {teacher_steps} steps...",
        teacher.num_parameters()
    );
    let t_hist = train_baseline(
        &teacher,
        &corpus,
        &TrainConfig {
            steps: teacher_steps,
            seq_len: 16,
            lr: 1.5e-2,
            min_lr: 3e-3,
            warmup_steps: 3,
            seed: 7,
            ..Default::default()
        },
    );
    println!(
        "  teacher L_token: {:.4} -> {:.4}",
        t_hist.first().unwrap().token_loss,
        t_hist.last().unwrap().token_loss
    );

    let strategy = match strategy_name {
        "h2" | "H2" => ConversionStrategy::H2HeavyTrunkThinShell {
            chunk_size: 4,
            prefix_len: 2,
            thin_dec_layers: 1,
        },
        "h1-multi" | "H1-multi" => ConversionStrategy::H1MultiLevelSplitGraft {
            chunk_sizes: vec![2, 2],
            prefix_lens: vec![2, 2],
            enc_layers: vec![1, 1],
            dec_layers: vec![1, 1],
        },
        _ => ConversionStrategy::H1UNetSplitGraft {
            chunk_size: 4,
            prefix_len: 2,
            dec_layers: 1,
        },
    };

    let s1 = (distill_steps / 3).max(5);
    let s2 = distill_steps.saturating_sub(s1).max(5);
    let (photon, report) = convert_and_distill(
        &teacher,
        &strategy,
        &corpus,
        &DistillConfig {
            stage1_steps: s1,
            stage2_steps: s2,
            seq_len: 16,
            lr_stage1: 1.5e-2,
            lr_stage2: 8e-3,
            kl_weight: 0.75,
            alpha_rec: 0.25,
            ..Default::default()
        },
    );

    println!("  strategy:         {}", report.strategy_name);
    println!(
        "  params:           {} (source) -> {} (converted)",
        report.source_params, report.converted_params
    );
    println!(
        "  KL divergence:    {:.4} -> {:.4}",
        report.initial_kl, report.final_kl
    );
    println!(
        "  token loss:       {:.4} -> {:.4} | final L_rec={:.4}",
        report.initial_token_loss, report.final_token_loss, report.final_rec_loss
    );

    if let Some(path) = out_path {
        photon
            .save_to_file(path)
            .expect("failed to save converted PHOTON checkpoint");
        println!("  saved converted checkpoint -> {path}");
    }

    let prompt = tok.pad_to_multiple(&tok.encode("OpenPhoton is a "), 4);
    let (_, base_kv) = teacher.generate(&prompt, 32, true, &mut rng);
    let (_, rec_kv) = photon.recgen_generate(&prompt, 32, true, &mut rng);
    println!(
        "  KV peak bytes:    Baseline={} vs Converted RecGen={} ({:.2}x smaller)",
        base_kv.peak_bytes(),
        rec_kv.peak_bytes(),
        base_kv.peak_bytes() as f32 / rec_kv.peak_bytes().max(1) as f32
    );
}

fn cmd_verify_recgen() {
    let mut rng = Rng::seed_from_u64(123);
    let model = PhotonModel::new(default_photon_l2_cfg(), &mut rng);
    let prompt: Vec<usize> = (0..32).map(|i| (i * 7 + 3) % 256).collect();
    let r = model.verify_recgen_equivalence(&prompt, 8);
    println!("[verify-recgen] PHOTON L=2 (C=[2,2], prompt=32, meta_steps=8 -> +32 tokens)");
    println!("  tokens_exact_match:      {}", r.tokens_exact_match);
    println!("  max_top_latent_diff:     {:.3e}", r.max_top_latent_diff);
    println!(
        "  peak global KV (elems):  HierGen={} vs RecGen={} ({:.2}x smaller)",
        r.hiergen_global_kv_elems,
        r.recgen_global_kv_elems,
        r.hiergen_global_kv_elems as f32 / r.recgen_global_kv_elems.max(1) as f32
    );
    println!(
        "  total KV reads (elems):  HierGen={} vs RecGen={} ({:.2}x fewer)",
        r.hiergen_kv_reads,
        r.recgen_kv_reads,
        r.hiergen_kv_reads as f32 / r.recgen_kv_reads.max(1) as f32
    );
    assert!(r.tokens_exact_match && r.max_top_latent_diff < 1e-5);
}

fn cmd_bench(prompt_len: usize, gen_len: usize) {
    let mut rng = Rng::seed_from_u64(2026);
    let photon = PhotonModel::new(default_photon_l2_cfg(), &mut rng);
    let c_total = photon.cfg.total_compression();
    let prompt_len = prompt_len.div_ceil(c_total) * c_total;
    let baseline = BaselineTransformer::new(default_baseline_cfg(4), &mut rng);
    let prompt: Vec<usize> = (0..prompt_len).map(|i| (i * 13 + 5) % 256).collect();

    println!(
        "[bench] prompt={prompt_len} tokens, gen={gen_len} tokens | Baseline (4L) vs PHOTON L=2 (C=[2,2], 4L total)"
    );

    let t0 = Instant::now();
    let (_, base_stats) = baseline.generate(&prompt, gen_len, true, &mut rng);
    let base_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let (_, hier_stats) = photon.hiergen_generate(&prompt, gen_len, true, &mut rng);
    let hier_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let (_, rec_stats) = photon.recgen_generate(&prompt, gen_len, true, &mut rng);
    let rec_ms = t2.elapsed().as_secs_f64() * 1000.0;

    println!(
        "  {:18} | {:>10} | {:>14} | {:>16}",
        "Mode", "Time (ms)", "Peak KV (B)", "KV Reads (B)"
    );
    println!("  {:-<18}-+-{:-<10}-+-{:-<14}-+-{:-<16}", "", "", "", "");
    println!(
        "  {:18} | {:>10.2} | {:>14} | {:>16}",
        "Baseline",
        base_ms,
        base_stats.peak_bytes(),
        base_stats.cumulative_bytes_read()
    );
    println!(
        "  {:18} | {:>10.2} | {:>14} | {:>16}",
        "PHOTON HierGen",
        hier_ms,
        hier_stats.peak_bytes(),
        hier_stats.cumulative_bytes_read()
    );
    println!(
        "  {:18} | {:>10.2} | {:>14} | {:>16}",
        "PHOTON RecGen",
        rec_ms,
        rec_stats.peak_bytes(),
        rec_stats.cumulative_bytes_read()
    );

    let kv_mem_ratio = base_stats.peak_bytes() as f64 / rec_stats.peak_bytes().max(1) as f64;
    let kv_read_ratio =
        base_stats.cumulative_bytes_read() as f64 / rec_stats.cumulative_bytes_read().max(1) as f64;
    let speedup = base_ms / rec_ms.max(1e-6);
    println!(
        "  => RecGen vs Baseline: {:.2}x wall-clock speedup | {:.2}x smaller peak KV | {:.2}x fewer KV bytes read",
        speedup, kv_mem_ratio, kv_read_ratio
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "train" => {
            let corpus = parse_str_flag(&args[2..], "--corpus", "");
            let steps = parse_usize_flag(&args[2..], "--steps", 25);
            let out = parse_str_flag(&args[2..], "--out", "");
            cmd_train(corpus, steps, if out.is_empty() { None } else { Some(out) });
        }
        "generate" => {
            let ckpt = parse_str_flag(&args[2..], "--checkpoint", "");
            let prompt = parse_str_flag(&args[2..], "--prompt", "OpenPhoton is a ");
            let max_tokens = parse_usize_flag(&args[2..], "--max-tokens", 32);
            let mode = parse_str_flag(&args[2..], "--mode", "recgen");
            cmd_generate(ckpt, prompt, max_tokens, mode);
        }
        "convert" => {
            let strat = parse_str_flag(&args[2..], "--strategy", "h1");
            let corpus = parse_str_flag(&args[2..], "--corpus", "");
            let t_steps = parse_usize_flag(&args[2..], "--teacher-steps", 25);
            let d_steps = parse_usize_flag(&args[2..], "--distill-steps", 25);
            let out = parse_str_flag(&args[2..], "--out", "");
            cmd_convert(
                strat,
                corpus,
                t_steps,
                d_steps,
                if out.is_empty() { None } else { Some(out) },
            );
        }
        "verify-recgen" => cmd_verify_recgen(),
        "bench" => {
            let prompt = parse_usize_flag(&args[2..], "--prompt", 128);
            let gen = parse_usize_flag(&args[2..], "--gen", 64);
            cmd_bench(prompt, gen);
        }
        "demo" => {
            println!("=== OpenPhoton Pure-Rust End-to-End MVP Demo ===\n");
            cmd_train("", 20, None);
            println!();
            cmd_convert("h1-multi", "", 25, 25, None);
            println!();
            cmd_verify_recgen();
            println!();
            cmd_bench(128, 64);
        }
        _ => print_usage(),
    }
}
