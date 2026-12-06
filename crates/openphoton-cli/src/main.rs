//! OpenPhoton CLI: train, generate, convert, verify-recgen, bench, and end-to-end demo.

use std::env;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use openphoton_convert::{convert_and_distill, ConversionStrategy, DistillConfig};
use openphoton_core::Rng;
use openphoton_metal::{
    default_distill_corpus, distill_qwen4_to_photon_gpu, ExecutionMode, MetalPhotonEngine,
    PhotonShellConfig, Qwen4PhotonDerivedEngine, Qwen4PhotonEngine,
};
use openphoton_model::{BaselineConfig, BaselineTransformer, PhotonConfig, PhotonModel};
use openphoton_serve::{
    http_request, prime_agent_models_json, serve_blocking, start_server, InferenceBackend,
    ModelBlueprint, MODEL_BASELINE, MODEL_HIERGEN, MODEL_RECGEN,
};
use openphoton_train::{train_baseline, train_photon, ByteTokenizer, TrainConfig};

const DEFAULT_CORPUS: &str = "OpenPhoton is a pure-Rust reimplementation of PHOTON: Parallel Hierarchical Operation for Top-down Networks. Instead of horizontal token-by-token scanning over an ever-growing KV cache, PHOTON compresses context hierarchically bottom-up and decodes top-down in bounded local windows with recursive generation (RecGen). ";

fn print_usage() {
    println!(
        "OpenPhoton CLI v{}\n\n\
         USAGE:\n  \
           openphoton <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n  \
           demo                                                 Run full end-to-end pipeline showcase\n  \
           train [--corpus F] [--steps N] [--out P]             Train a 2-level PHOTON model from scratch\n  \
           generate --checkpoint P --prompt S [--max-tokens N] [--mode recgen|hiergen]\n  \
                                                                Load a saved .opht checkpoint and generate text\n  \
           convert [--strategy h1|h1-multi|h2] [--corpus F] [--teacher-steps N] [--distill-steps N] [--out P]\n  \
                                                                Train baseline Transformer and convert to PHOTON\n  \
           convert-qwen4 --qwen4-dir D [--loop-dir L] [--chunk-size 4] [--local-dim 256] [--steps 200] --out O\n  \
                                                                Distill a true H2 Derived OpenPhoton model from Looped Qwen4-35B\n  \
           verify-recgen                                        Verify RecGen == HierGen exactness & KV reduction\n  \
           bench [--prompt N] [--gen N]                         Benchmark Baseline vs HierGen vs RecGen\n  \
           serve [--host H] [--port P] [--checkpoint F] [--chunk-sizes 4,4] [--max-context N]\n  \
                                                                Start OpenAI-compatible inference server (prime-agent ready)\n  \
           prime-config [--host H] [--port P] [--out F]         Generate prime-agent models.json provider config\n  \
           agent-bench [--concurrency C] [--prompt N] [--gen N] [--chunk-sizes 4,4]\n  \
                                                                Concurrent multi-agent HTTP benchmark with TPM telemetry\n",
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

fn parse_chunk_sizes(spec: &str) -> Vec<usize> {
    let parsed: Vec<usize> = spec
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v >= 2)
        .collect();
    if parsed.is_empty() {
        vec![4, 4]
    } else {
        parsed
    }
}

fn build_server_blueprint(
    checkpoint: &str,
    chunk_sizes: Vec<usize>,
    max_context: usize,
) -> ModelBlueprint {
    let mut rng = Rng::seed_from_u64(2026);
    let photon = if !checkpoint.is_empty() {
        PhotonModel::load_from_file(checkpoint)
            .unwrap_or_else(|e| panic!("failed to load checkpoint '{checkpoint}': {e}"))
    } else {
        let l = chunk_sizes.len();
        let cfg = PhotonConfig {
            vocab_size: ByteTokenizer::VOCAB_SIZE,
            hidden_dim: 32,
            intermediate_dim: 64,
            n_heads: 4,
            n_kv_heads: 2,
            chunk_sizes,
            prefix_lens: vec![2; l],
            enc_layers: vec![1; l],
            dec_layers: vec![1; l],
            encoder_rope_scales: vec![1.0; l],
            rope_base: 10000.0,
            rms_eps: 1e-5,
        };
        PhotonModel::new(cfg, &mut rng)
    };
    let total_layers: usize =
        photon.cfg.enc_layers.iter().sum::<usize>() + photon.cfg.dec_layers.iter().sum::<usize>();
    let base_cfg = BaselineConfig {
        vocab_size: photon.cfg.vocab_size,
        hidden_dim: photon.cfg.hidden_dim,
        intermediate_dim: photon.cfg.intermediate_dim,
        n_layers: total_layers.max(1),
        n_heads: photon.cfg.n_heads,
        n_kv_heads: photon.cfg.n_kv_heads,
        rope_base: photon.cfg.rope_base,
        rms_eps: photon.cfg.rms_eps,
    };
    let baseline = BaselineTransformer::new(base_cfg, &mut rng);
    ModelBlueprint::from_models(&photon, &baseline, max_context)
}

/// Formats a single chat/trace message JSON object (`{role, content, tool_calls?}`) into Qwen4 chat markup.
fn format_trace_message(msg: &serde_json::Value) -> Option<(String, String)> {
    let role = msg.get("role").and_then(|x| x.as_str())?;
    let mut text = String::new();
    if let Some(s) = msg.get("content").and_then(|x| x.as_str()) {
        text.push_str(s);
    } else if let Some(arr) = msg.get("content").and_then(|x| x.as_array()) {
        for part in arr {
            let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
            match ptype {
                "thinking" => {
                    if let Some(th) = part.get("thinking").and_then(|x| x.as_str()) {
                        if !th.is_empty() {
                            text.push_str("<think>\n");
                            text.push_str(th);
                            text.push_str("\n</think>\n");
                        }
                    }
                }
                "toolCall" | "tool_call" => {
                    if let Some(name) = part.get("name").and_then(|x| x.as_str()) {
                        let args = part
                            .get("arguments")
                            .map(|a| a.to_string())
                            .unwrap_or_default();
                        text.push_str(&format!(
                            "<tool_call>\n{{\"name\":\"{name}\",\"arguments\":{args}}}\n</tool_call>\n"
                        ));
                    }
                }
                _ => {
                    if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                        text.push_str(t);
                    }
                }
            }
        }
    }
    if let Some(tcs) = msg.get("tool_calls").and_then(|x| x.as_array()) {
        for tc in tcs {
            let func = tc.get("function").unwrap_or(tc);
            if let Some(name) = func.get("name").and_then(|x| x.as_str()) {
                let args = func
                    .get("arguments")
                    .and_then(|a| a.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| {
                        func.get("arguments")
                            .map(|a| a.to_string())
                            .unwrap_or_default()
                    });
                text.push_str(&format!(
                    "\n<tool_call>\n{{\"name\":\"{name}\",\"arguments\":{args}}}\n</tool_call>"
                ));
            }
        }
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some((role.to_string(), trimmed.to_string()))
}

/// Packs a sequence of `(role, content)` turns into ~2,800-char (~700–900 token) training windows
/// so long multi-turn `prime-agent` traces contribute diverse tool calls & assistant replies.
fn emit_turn_windows(turns: &[(String, String)], out: &mut Vec<String>) {
    const MAX_WINDOW_CHARS: usize = 2800;
    let mut cur = String::new();
    let mut has_assistant = false;
    for (role, body) in turns {
        // Skip giant system prompts (> 4 KB) so training windows focus on active agent reasoning & tool use
        if role == "system" && body.len() > 4000 {
            continue;
        }
        let clipped = if body.len() > 1600 {
            let mut end = 1600;
            while !body.is_char_boundary(end) {
                end -= 1;
            }
            &body[..end]
        } else {
            body.as_str()
        };
        let piece = format!("<|im_start|>{role}\n{clipped}<|im_end|>\n");
        if !cur.is_empty() && cur.len() + piece.len() > MAX_WINDOW_CHARS {
            if has_assistant && cur.len() >= 128 {
                out.push(std::mem::take(&mut cur));
                has_assistant = false;
            } else {
                cur.clear();
                has_assistant = false;
            }
        }
        if role == "assistant" {
            has_assistant = true;
        }
        cur.push_str(&piece);
    }
    if has_assistant && cur.len() >= 128 {
        out.push(cur);
    }
}

/// Loads distillation training sequences from comma-separated files or directories supporting:
/// - `semioz/prime-agent-traces` (`messages` array)
/// - Native `prime-agent` session JSONL (`type == "message"`, e.g. `~/.prime/agent/sessions/*.jsonl`)
/// - `PrimeIntellect/runebench-traces` (`verifiers-v1` `nodes[].message`)
/// - Standard `{prompt, answer}` / `{text}` JSONL and plain-text paragraphs
fn load_prime_agent_corpus(corpus_path: &str, max_seqs: usize) -> Vec<String> {
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for part in corpus_path
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = Path::new(part);
        if p.is_dir() {
            if let Ok(rd) = fs::read_dir(p) {
                let mut dir_files: Vec<std::path::PathBuf> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|fp| fp.extension().is_some_and(|ext| ext == "jsonl"))
                    .collect();
                dir_files.sort();
                files.extend(dir_files);
            }
        } else {
            files.push(p.to_path_buf());
        }
    }

    let mut seqs: Vec<String> = Vec::new();
    for fp in &files {
        let Ok(raw) = fs::read_to_string(fp) else {
            continue;
        };
        if fp.extension().is_some_and(|ext| ext == "jsonl") {
            let mut session_turns: Vec<(String, String)> = Vec::new();
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                    continue;
                };
                // 1. Native prime-agent session event line: {"type":"message","message":{...}}
                if v.get("type").and_then(|x| x.as_str()) == Some("message") {
                    if let Some(m) = v.get("message").and_then(format_trace_message) {
                        session_turns.push(m);
                    }
                    continue;
                }
                // 2. Packed OpenAI-style trace: {"messages":[...]} (semioz/train.jsonl)
                if let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) {
                    let turns: Vec<(String, String)> =
                        msgs.iter().filter_map(format_trace_message).collect();
                    emit_turn_windows(&turns, &mut seqs);
                    continue;
                }
                // 3. PrimeIntellect/runebench-traces (verifiers-v1): {"nodes":[{"message":{...}}]}
                if let Some(nodes) = v.get("nodes").and_then(|x| x.as_array()) {
                    let turns: Vec<(String, String)> = nodes
                        .iter()
                        .filter_map(|n| n.get("message").and_then(format_trace_message))
                        .collect();
                    emit_turn_windows(&turns, &mut seqs);
                    continue;
                }
                // 4. Legacy {prompt, answer} or {text}
                let prompt = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
                let answer = v.get("answer").and_then(|x| x.as_str()).unwrap_or("");
                if !prompt.is_empty() && !answer.is_empty() {
                    seqs.push(format!(
                        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>\n"
                    ));
                } else if let Some(txt) = v.get("text").and_then(|x| x.as_str()) {
                    if !txt.is_empty() {
                        seqs.push(txt.to_string());
                    }
                }
            }
            if !session_turns.is_empty() {
                emit_turn_windows(&session_turns, &mut seqs);
            }
        } else {
            for s in raw.split("\n\n").map(str::trim).filter(|s| !s.is_empty()) {
                seqs.push(s.to_string());
            }
        }
    }
    println!(
        "[convert-qwen4] Loaded {} turn-windows from {} file(s) (max_seqs={max_seqs})",
        seqs.len(),
        files.len()
    );
    if max_seqs > 0 && seqs.len() > max_seqs {
        let stride = (seqs.len() / max_seqs).max(1);
        seqs = seqs.into_iter().step_by(stride).take(max_seqs).collect();
    }
    seqs
}

#[allow(clippy::too_many_arguments)]
fn cmd_convert_qwen4(
    qwen4_dir: &str,
    loop_dir: &str,
    mode_str: &str,
    chunk_size: usize,
    prefix_len: usize,
    local_dim: usize,
    local_layers: usize,
    steps: usize,
    max_seqs: usize,
    corpus_path: &str,
    teacher_cache: &str,
    out_dir: &str,
) {
    assert!(!qwen4_dir.is_empty(), "convert-qwen4 requires --qwen4-dir");
    assert!(!out_dir.is_empty(), "convert-qwen4 requires --out");
    let lp = if loop_dir.is_empty() {
        None
    } else {
        Some(Path::new(loop_dir))
    };
    println!(
        "[convert-qwen4] Loading frozen Looped Qwen4-35B-A3B teacher from '{qwen4_dir}' (loop={:?})...",
        lp
    );
    let teacher = Arc::new(
        Qwen4PhotonEngine::load(qwen4_dir, lp)
            .unwrap_or_else(|e| panic!("failed to load Qwen4 teacher: {e}")),
    );
    let corpus_texts = if corpus_path.is_empty() {
        default_distill_corpus()
    } else {
        load_prime_agent_corpus(corpus_path, max_seqs)
    };
    let cfg = PhotonShellConfig {
        architecture: "openphoton-h2-qwen4-35b-looped".to_string(),
        conversion_mode: mode_str.to_string(),
        chunk_size,
        prefix_len,
        local_dim,
        local_inter: local_dim * 2,
        local_heads: (local_dim / 64).max(2),
        local_layers,
        ..Default::default()
    };
    let tc_path = if teacher_cache.is_empty() {
        None
    } else {
        Some(Path::new(teacher_cache))
    };
    let (_shell, report) = distill_qwen4_to_photon_gpu(
        &teacher,
        qwen4_dir,
        lp.map(|p| p.display().to_string()),
        &corpus_texts,
        cfg,
        steps,
        1e-3,
        tc_path,
        out_dir,
    )
    .unwrap_or_else(|e| panic!("distillation failed: {e}"));

    println!("\n=== Derived OpenPhoton Conversion Report ===");
    println!("  Output dir:   {out_dir}");
    println!(
        "  Corpus:       {} tokens ({} coarse chunks, C_1={chunk_size})",
        report.corpus_tokens, report.coarse_chunks
    );
    println!(
        "  Hidden Cos:   {:.4} -> {:.4}",
        report.initial_hidden_cos, report.final_hidden_cos
    );
    println!(
        "  Hidden MSE:   {:.4} -> {:.4}",
        report.initial_hidden_mse, report.final_hidden_mse
    );
    println!(
        "  L_rec (cos):  {:.4} -> {:.4}",
        report.initial_rec_loss, report.final_rec_loss
    );
    println!(
        "  Timing:       extract={:.1}s, distill={:.1}s",
        report.extract_secs, report.train_secs
    );

    // Immediate live benchmark: Derived RecGen & HierGen vs Baseline Looped Qwen4-35B!
    let derived = Qwen4PhotonDerivedEngine::load(out_dir, Arc::clone(&teacher))
        .expect("reload derived model");
    let test_prompt = "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>";
    let res_rec = derived
        .generate(test_prompt, 12, ExecutionMode::default_recgen())
        .expect("derived recgen");
    let res_hier = derived
        .generate(test_prompt, 12, ExecutionMode::default_hiergen())
        .expect("derived hiergen");
    let res_base = teacher
        .generate(test_prompt, 12, ExecutionMode::Baseline)
        .expect("baseline");
    println!(
        "  Derived RecGen  ({:.1}ms, peak_kv={} B): {:?}",
        res_rec.latency_ms,
        res_rec.kv_stats.peak_bytes(),
        res_rec.text
    );
    println!(
        "  Derived HierGen ({:.1}ms, peak_kv={} B): {:?}",
        res_hier.latency_ms,
        res_hier.kv_stats.peak_bytes(),
        res_hier.text
    );
    println!(
        "  Baseline Qwen4  ({:.1}ms, peak_kv={} B): {:?}",
        res_base.latency_ms,
        res_base.kv_stats.peak_bytes(),
        res_base.text
    );

    // Long-context prefill + multi-token decode speedup comparison (256+ tokens -> 16 gen tokens)
    let long_sys = "You are an expert Rust systems engineer. ".repeat(32);
    let long_prompt = format!(
        "<|im_start|>system\n{long_sys}<|im_end|>\n<|im_start|>user\nExplain PHOTON hierarchical autoregressive modeling in two sentences.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
    let lr_rec = derived
        .generate(&long_prompt, 16, ExecutionMode::default_recgen())
        .expect("long recgen");
    let lr_base = teacher
        .generate(&long_prompt, 16, ExecutionMode::Baseline)
        .expect("long baseline");
    println!(
        "\n=== Long-Context Speedup (prompt={} tok, gen={} tok) ===",
        lr_base.prompt_tokens, lr_base.completion_tokens
    );
    println!(
        "  Derived RecGen: {:.1} ms | peak_kv={} B ({:.2}x smaller) | speedup={:.2}x | out={:?}",
        lr_rec.latency_ms,
        lr_rec.kv_stats.peak_bytes(),
        lr_base.kv_stats.peak_bytes() as f64 / lr_rec.kv_stats.peak_bytes().max(1) as f64,
        lr_base.latency_ms / lr_rec.latency_ms.max(0.1),
        lr_rec.text
    );
    println!(
        "  Baseline Qwen4: {:.1} ms | peak_kv={} B | out={:?}",
        lr_base.latency_ms,
        lr_base.kv_stats.peak_bytes(),
        lr_base.text
    );
}

#[allow(clippy::too_many_arguments)]
fn cmd_serve(
    host: &str,
    port: u16,
    qwen4_dir: &str,
    loop_dir: &str,
    photon_shell: &str,
    upstream: &str,
    upstream_model: &str,
    model_dir: &str,
    checkpoint: &str,
    chunk_sizes: Vec<usize>,
    max_context: usize,
) {
    let bind_addr = format!("{host}:{port}");
    if !qwen4_dir.is_empty() {
        let lp = if loop_dir.is_empty() {
            None
        } else {
            Some(Path::new(loop_dir))
        };
        println!(
            "Loading native pure-Rust Qwen4-35B-A3B STQ from '{qwen4_dir}' (loop={:?})...",
            lp
        );
        let engine = Qwen4PhotonEngine::load(qwen4_dir, lp)
            .unwrap_or_else(|e| panic!("failed to load native Qwen4-35B-A3B: {e}"));
        if !photon_shell.is_empty() {
            let derived = Qwen4PhotonDerivedEngine::load(photon_shell, Arc::new(engine))
                .unwrap_or_else(|e| {
                    panic!("failed to load derived PHOTON shell '{photon_shell}': {e}")
                });
            if derived.shell.cfg.conversion_mode == "h3-recgen" {
                let h3_c = if derived.shell.cfg.chunk_size <= 8 {
                    derived.shell.cfg.chunk_size.max(2)
                } else {
                    4
                };
                println!(
                    "Loaded DERIVED OpenPhoton model from '{photon_shell}' (mode=h3-recgen, C_1={h3_c}, W=512, S=64 — full 35B quality parity + ~{h3_c}x global KV compression!)"
                );
            } else {
                println!(
                    "Loaded DERIVED OpenPhoton model from '{photon_shell}' (mode={}, C_1={}, R_1={}, 35B Looped Coarse Trunk runs T/{} steps!)",
                    derived.shell.cfg.conversion_mode,
                    derived.shell.cfg.chunk_size,
                    derived.shell.cfg.prefix_len,
                    derived.shell.cfg.chunk_size,
                );
            }
            let backend = InferenceBackend::Qwen4PhotonDerived {
                engine: Arc::new(Mutex::new(derived)),
            };
            serve_blocking(&bind_addr, backend).expect("server failed");
            return;
        }
        println!(
            "Loaded native Qwen4-35B-A3B-Looped into OpenPhoton (0 external servers, pure Rust STQ+GDN+HC+PHOTON)!"
        );
        let backend = InferenceBackend::Qwen4Native {
            engine: Arc::new(Mutex::new(engine)),
        };
        serve_blocking(&bind_addr, backend).expect("server failed");
        return;
    }
    if !upstream.is_empty() {
        let up_model = if upstream_model.is_empty() {
            "Qwen4-35B-A3B-Sushi-STQ-3bpw"
        } else {
            upstream_model
        };
        println!("Coupling OpenPhoton PHOTON server to upstream '{upstream}' (model='{up_model}')");
        let backend = InferenceBackend::Upstream {
            addr: upstream.to_string(),
            model_id: up_model.to_string(),
        };
        serve_blocking(&bind_addr, backend).expect("server failed");
        return;
    }

    let default_hf = "models/SmolLM2-135M-Instruct";
    let resolved_dir = if !model_dir.is_empty() {
        Some(model_dir)
    } else if checkpoint.is_empty() && Path::new(default_hf).join("model.safetensors").exists() {
        Some(default_hf)
    } else {
        None
    };

    if let Some(dir) = resolved_dir {
        println!("Loading HuggingFace safetensors model from '{dir}' onto Metal GPU...");
        let engine =
            MetalPhotonEngine::load(dir).unwrap_or_else(|e| panic!("failed to load '{dir}': {e}"));
        println!(
            "Loaded real model on {:?} ({} layers, hidden={}, vocab={}) | PHOTON RecGen (24 bounded-local + 6 chunked-global) + Baseline",
            engine.device,
            engine.cfg.num_hidden_layers,
            engine.cfg.hidden_size,
            engine.cfg.vocab_size
        );
        let backend = InferenceBackend::Metal {
            engine: Arc::new(Mutex::new(engine)),
            max_context_tokens: max_context,
        };
        serve_blocking(&bind_addr, backend).expect("server failed");
    } else {
        let bp = build_server_blueprint(checkpoint, chunk_sizes, max_context);
        println!(
            "Loaded reference PHOTON L={} C={:?} (C_total={}) + Baseline ({}L) | max_context={max_context}",
            bp.photon_cfg.levels(),
            bp.photon_cfg.chunk_sizes,
            bp.photon_cfg.total_compression(),
            bp.baseline_cfg.n_layers
        );
        serve_blocking(&bind_addr, InferenceBackend::Reference(Box::new(bp)))
            .expect("server failed");
    }
}

fn cmd_prime_config(host: &str, port: u16, out_path: &str) {
    let cfg = prime_agent_models_json(host, port);
    if out_path.is_empty() {
        println!("{cfg}");
    } else {
        fs::write(out_path, &cfg).expect("failed to write prime-agent config");
        println!("Wrote prime-agent provider config -> {out_path}");
    }
}

fn cmd_agent_bench(concurrency: usize, prompt_len: usize, gen_len: usize, chunk_sizes: Vec<usize>) {
    let bp = build_server_blueprint("", chunk_sizes.clone(), prompt_len.max(1024));
    let c_total = bp.photon_cfg.total_compression();
    let handle = start_server("127.0.0.1:0", bp).expect("failed to start server");
    let addr = handle.addr;

    let mut prompt = String::with_capacity(prompt_len + 64);
    while prompt.len() < prompt_len {
        prompt.push_str(DEFAULT_CORPUS);
    }
    prompt.truncate(prompt_len);

    println!(
        "[agent-bench] concurrent_agents={concurrency} | prompt={prompt_len} tok | gen={gen_len} tok | C={chunk_sizes:?} (C_total={c_total})"
    );

    for model_id in [MODEL_BASELINE, MODEL_HIERGEN, MODEL_RECGEN] {
        let t0 = Instant::now();
        let mut joins = Vec::with_capacity(concurrency);
        for _ in 0..concurrency {
            let p = prompt.clone();
            let mid = model_id.to_string();
            joins.push(thread::spawn(move || {
                let body = format!(
                    "{{\"model\":\"{mid}\",\"max_tokens\":{gen_len},\"stream\":false,\"messages\":[{{\"role\":\"user\",\"content\":{}}}]}}",
                    openphoton_serve::json::escape_json_str(&p)
                );
                let resp = http_request(addr, "POST", "/v1/chat/completions", &body)
                    .expect("HTTP request failed");
                assert!(resp.contains("\"choices\""), "unexpected response: {resp}");
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let snap = handle.metrics.lock().unwrap();
        let m = snap.models.get(model_id).unwrap();
        println!(
            "  {:20} | wall={:7.2} ms | avg_lat={:6.2} ms | peak_kv={:7} B | kv_reads={:10} B | TPM={:8.2} tok/s/KB",
            model_id,
            wall_ms,
            m.avg_latency_ms(),
            m.max_peak_kv_bytes,
            m.cumulative_kv_read_bytes,
            m.tpm_tok_per_s_per_kb()
        );
    }

    let metrics_json = http_request(addr, "GET", "/v1/metrics", "").unwrap();
    println!("  live /v1/metrics: {metrics_json}");
    handle.stop();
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
        "convert-qwen4" => {
            let qwen4_dir = parse_str_flag(&args[2..], "--qwen4-dir", "");
            let loop_dir = parse_str_flag(&args[2..], "--loop-dir", "");
            let mode_str = parse_str_flag(&args[2..], "--mode", "h2-coarse-ar");
            let chunk_size = parse_usize_flag(&args[2..], "--chunk-size", 4);
            let prefix_len = parse_usize_flag(&args[2..], "--prefix-len", 4);
            let local_dim = parse_usize_flag(&args[2..], "--local-dim", 768);
            let local_layers = parse_usize_flag(&args[2..], "--local-layers", 4);
            let steps = parse_usize_flag(&args[2..], "--steps", 1000);
            let max_seqs = parse_usize_flag(&args[2..], "--max-seqs", 32);
            let corpus = parse_str_flag(&args[2..], "--corpus", "");
            let teacher_cache = parse_str_flag(&args[2..], "--teacher-cache", "");
            let out = parse_str_flag(&args[2..], "--out", "models/qwen4-35b-prime-photon-c4");
            cmd_convert_qwen4(
                qwen4_dir,
                loop_dir,
                mode_str,
                chunk_size,
                prefix_len,
                local_dim,
                local_layers,
                steps,
                max_seqs,
                corpus,
                teacher_cache,
                out,
            );
        }
        "verify-recgen" => cmd_verify_recgen(),
        "bench" => {
            let prompt = parse_usize_flag(&args[2..], "--prompt", 128);
            let gen = parse_usize_flag(&args[2..], "--gen", 64);
            cmd_bench(prompt, gen);
        }
        "serve" => {
            let host = parse_str_flag(&args[2..], "--host", "127.0.0.1");
            let port = parse_usize_flag(&args[2..], "--port", 8090) as u16;
            let qwen4_dir = parse_str_flag(&args[2..], "--qwen4-dir", "");
            let loop_dir = parse_str_flag(&args[2..], "--loop-dir", "");
            let photon_shell = parse_str_flag(&args[2..], "--photon-shell", "");
            let upstream = parse_str_flag(&args[2..], "--upstream", "");
            let upstream_model = parse_str_flag(&args[2..], "--upstream-model", "");
            let model_dir = parse_str_flag(&args[2..], "--model-dir", "");
            let ckpt = parse_str_flag(&args[2..], "--checkpoint", "");
            let cs = parse_chunk_sizes(parse_str_flag(&args[2..], "--chunk-sizes", "4,4"));
            let max_ctx = parse_usize_flag(&args[2..], "--max-context", 2048);
            cmd_serve(
                host,
                port,
                qwen4_dir,
                loop_dir,
                photon_shell,
                upstream,
                upstream_model,
                model_dir,
                ckpt,
                cs,
                max_ctx,
            );
        }
        "prime-config" => {
            let host = parse_str_flag(&args[2..], "--host", "localhost");
            let port = parse_usize_flag(&args[2..], "--port", 8090) as u16;
            let out = parse_str_flag(&args[2..], "--out", "");
            cmd_prime_config(host, port, out);
        }
        "agent-bench" => {
            let conc = parse_usize_flag(&args[2..], "--concurrency", 4);
            let prompt = parse_usize_flag(&args[2..], "--prompt", 512);
            let gen = parse_usize_flag(&args[2..], "--gen", 64);
            let cs = parse_chunk_sizes(parse_str_flag(&args[2..], "--chunk-sizes", "4,4"));
            cmd_agent_bench(conc, prompt, gen, cs);
        }
        "demo" => {
            println!("=== OpenPhoton Pure-Rust End-to-End Demo ===\n");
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
