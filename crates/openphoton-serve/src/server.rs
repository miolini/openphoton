//! Pure-Rust OpenAI-compatible HTTP/1.1 inference server (`openai-completions`)
//! designed for live coupling with `prime-agent` and concurrent multi-agent benchmarks.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use openphoton_core::{KvStats, Rng};
use openphoton_metal::{ExecutionMode, MetalPhotonEngine, Qwen4PhotonEngine};
use openphoton_model::{BaselineConfig, BaselineTransformer, PhotonConfig, PhotonModel};
use openphoton_train::ByteTokenizer;

use crate::json::{escape_json_str, parse_json, JsonValue};
use crate::metrics::ServerMetrics;

pub const MODEL_RECGEN: &str = "openphoton-recgen";
pub const MODEL_HIERGEN: &str = "openphoton-hiergen";
pub const MODEL_BASELINE: &str = "openphoton-baseline";

/// Read-only snapshot of model weights so each concurrent worker thread can instantiate
/// its own local `Tensor` graph (`Rc`-based) with zero lock contention during inference!
#[derive(Clone)]
pub struct ModelBlueprint {
    pub photon_cfg: PhotonConfig,
    pub photon_weights: Vec<(String, Vec<f32>)>,
    pub baseline_cfg: BaselineConfig,
    pub baseline_weights: Vec<(String, Vec<f32>)>,
    pub max_context_tokens: usize,
}

impl ModelBlueprint {
    pub fn from_models(
        photon: &PhotonModel,
        baseline: &BaselineTransformer,
        max_context_tokens: usize,
    ) -> Self {
        let photon_weights = photon
            .named_parameters()
            .into_iter()
            .map(|(k, t)| (k, t.data()))
            .collect();
        let baseline_weights = baseline
            .named_parameters()
            .into_iter()
            .map(|(k, t)| (k, t.data()))
            .collect();
        Self {
            photon_cfg: photon.cfg.clone(),
            photon_weights,
            baseline_cfg: baseline.cfg.clone(),
            baseline_weights,
            max_context_tokens,
        }
    }

    pub fn build_photon(&self) -> PhotonModel {
        let mut rng = Rng::seed_from_u64(0);
        let model = PhotonModel::new(self.photon_cfg.clone(), &mut rng);
        for ((_, dst), (_, src)) in model
            .named_parameters()
            .into_iter()
            .zip(self.photon_weights.iter())
        {
            dst.set_data(src.clone());
        }
        model
    }

    pub fn build_baseline(&self) -> BaselineTransformer {
        let mut rng = Rng::seed_from_u64(0);
        let model = BaselineTransformer::new(self.baseline_cfg.clone(), &mut rng);
        for ((_, dst), (_, src)) in model
            .named_parameters()
            .into_iter()
            .zip(self.baseline_weights.iter())
        {
            dst.set_data(src.clone());
        }
        model
    }
}

pub struct ServerHandle {
    pub addr: SocketAddr,
    pub metrics: Arc<Mutex<ServerMetrics>>,
    shutdown: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl ServerHandle {
    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

/// Generates the `prime-agent` `models.json` provider snippet for this OpenPhoton server.
pub fn prime_agent_models_json(host: &str, port: u16) -> String {
    format!(
        r#"{{
  "providers": {{
    "openphoton": {{
      "name": "OpenPhoton Local Server ({host}:{port})",
      "baseUrl": "http://{host}:{port}/v1",
      "api": "openai-completions",
      "apiKey": "openphoton-local",
      "models": [
        {{
          "id": "{MODEL_RECGEN}",
          "name": "OpenPhoton PHOTON RecGen (Hierarchical L=2)",
          "reasoning": false,
          "input": ["text"],
          "contextWindow": 65536,
          "maxTokens": 4096,
          "cost": {{ "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }}
        }},
        {{
          "id": "{MODEL_HIERGEN}",
          "name": "OpenPhoton PHOTON HierGen (Hierarchical L=2)",
          "reasoning": false,
          "input": ["text"],
          "contextWindow": 65536,
          "maxTokens": 4096,
          "cost": {{ "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }}
        }},
        {{
          "id": "{MODEL_BASELINE}",
          "name": "OpenPhoton Baseline Transformer (Flat KV)",
          "reasoning": false,
          "input": ["text"],
          "contextWindow": 65536,
          "maxTokens": 4096,
          "cost": {{ "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }}
        }}
      ]
    }}
  }}
}}"#
    )
}

/// Backend served by `openphoton-serve`:
/// - `Reference`: pure-Rust scratch/converted reference engine
/// - `Metal`: local Apple Silicon Metal `safetensors` engine (`SmolLM2` / Llama)
/// - `Upstream`: couples PHOTON hierarchical context compression & telemetry directly to a
///   local upstream OpenAI-compatible engine (e.g. `sushi` serving Looped `Qwen4-35B-A3B`).
#[derive(Clone)]
pub enum InferenceBackend {
    Reference(Box<ModelBlueprint>),
    Metal {
        engine: Arc<Mutex<MetalPhotonEngine>>,
        max_context_tokens: usize,
    },
    Qwen4Native {
        engine: Arc<Mutex<Qwen4PhotonEngine>>,
    },
    Upstream {
        addr: String,
        model_id: String,
    },
}

/// Starts the multi-threaded OpenPhoton inference server in a background thread.
pub fn start_server(bind_addr: &str, blueprint: ModelBlueprint) -> std::io::Result<ServerHandle> {
    start_server_with_backend(bind_addr, InferenceBackend::Reference(Box::new(blueprint)))
}

/// Starts the server with an explicit `InferenceBackend` (Reference or Metal GPU).
pub fn start_server_with_backend(
    bind_addr: &str,
    backend: InferenceBackend,
) -> std::io::Result<ServerHandle> {
    let listener = TcpListener::bind(bind_addr)?;
    let addr = listener.local_addr()?;
    listener.set_nonblocking(false)?;

    let metrics = Arc::new(Mutex::new(ServerMetrics::default()));
    let shutdown = Arc::new(AtomicBool::new(false));
    let bk = Arc::new(backend);

    let metrics_c = Arc::clone(&metrics);
    let shutdown_c = Arc::clone(&shutdown);
    let join = thread::spawn(move || {
        for stream in listener.incoming() {
            if shutdown_c.load(Ordering::SeqCst) {
                break;
            }
            if let Ok(stream) = stream {
                let bk_t = Arc::clone(&bk);
                let m_t = Arc::clone(&metrics_c);
                thread::spawn(move || {
                    let _ = handle_connection(stream, &bk_t, &m_t);
                });
            }
        }
    });

    Ok(ServerHandle {
        addr,
        metrics,
        shutdown,
        join: Some(join),
    })
}

/// Runs the server in the foreground until interrupted.
pub fn serve_blocking(bind_addr: &str, backend: InferenceBackend) -> std::io::Result<()> {
    let handle = start_server_with_backend(bind_addr, backend)?;
    println!(
        "OpenPhoton Inference Server listening on http://{}",
        handle.addr
    );
    println!("  OpenAI endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/completions");
    println!("  Telemetry:        GET /v1/metrics, POST /v1/metrics/reset, GET /health");
    loop {
        thread::sleep(Duration::from_secs(3600));
    }
}

fn handle_connection(
    mut stream: TcpStream,
    backend: &InferenceBackend,
    metrics: &Arc<Mutex<ServerMetrics>>,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut reader = BufReader::new(stream.try_clone()?);

    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(&mut stream, 400, "{\"error\":\"malformed request\"}");
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length: usize = 0;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_length = vl.parse().unwrap_or(0);
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if content_length > 0 {
        let mut buf = vec![0u8; content_length];
        reader.read_exact(&mut buf)?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        String::new()
    };

    match (method, path) {
        ("GET", "/health") => write_json(
            &mut stream,
            200,
            &format!(
                "{{\"status\":\"ok\",\"models\":[\"{MODEL_RECGEN}\",\"{MODEL_HIERGEN}\",\"{MODEL_BASELINE}\"]}}"
            ),
        ),
        ("GET", "/v1/models") => {
            let ts = unix_ts();
            let resp = format!(
                "{{\"object\":\"list\",\"data\":[\
                 {{\"id\":\"{MODEL_RECGEN}\",\"object\":\"model\",\"created\":{ts},\"owned_by\":\"openphoton\"}},\
                 {{\"id\":\"{MODEL_HIERGEN}\",\"object\":\"model\",\"created\":{ts},\"owned_by\":\"openphoton\"}},\
                 {{\"id\":\"{MODEL_BASELINE}\",\"object\":\"model\",\"created\":{ts},\"owned_by\":\"openphoton\"}}\
                 ]}}"
            );
            write_json(&mut stream, 200, &resp)
        }
        ("GET", "/v1/metrics") => {
            let json = metrics.lock().unwrap().to_json();
            write_json(&mut stream, 200, &json)
        }
        ("POST", "/v1/metrics/reset") => {
            metrics.lock().unwrap().reset();
            write_json(&mut stream, 200, "{\"status\":\"reset\"}")
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, &body, backend, metrics)
        }
        ("POST", "/v1/completions") => handle_completions(&mut stream, &body, backend, metrics),
        _ => write_json(&mut stream, 404, "{\"error\":\"not found\"}"),
    }
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> std::io::Result<String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        reader.read_line(&mut size_line)?;
        let hex = size_line.trim().split(';').next().unwrap_or("0");
        let sz = usize::from_str_radix(hex, 16).unwrap_or(0);
        if sz == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        let mut chunk = vec![0u8; sz];
        reader.read_exact(&mut chunk)?;
        out.extend_from_slice(&chunk);
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn extract_messages(req: &JsonValue) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            let role = m
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let mut text = String::new();
            if let Some(content) = m.get("content") {
                if let Some(s) = content.as_str() {
                    text.push_str(s);
                } else if let Some(parts) = content.as_array() {
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(t);
                        }
                    }
                }
            }
            if !text.is_empty() {
                out.push((role, text));
            }
        }
    }
    if out.is_empty() {
        out.push(("user".to_string(), "Hello".to_string()));
    }
    out
}

fn run_inference(
    backend: &InferenceBackend,
    model_id: &str,
    prompt_text: &str,
    chat_messages: Option<&[(String, String)]>,
    max_tokens: usize,
) -> (String, usize, usize, KvStats, f64) {
    match backend {
        InferenceBackend::Metal {
            engine,
            max_context_tokens,
        } => {
            let mode = match model_id {
                MODEL_BASELINE => ExecutionMode::Baseline,
                MODEL_HIERGEN => ExecutionMode::default_hiergen(),
                _ => ExecutionMode::default_recgen(),
            };
            let formatted = match chat_messages {
                Some(msgs) => MetalPhotonEngine::format_chat_prompt(msgs),
                None => prompt_text.to_string(),
            };
            let eng = engine.lock().unwrap();
            match eng.generate(
                &formatted,
                max_tokens.clamp(1, 512),
                mode,
                *max_context_tokens,
            ) {
                Ok(res) => (
                    res.text,
                    res.prompt_tokens,
                    res.completion_tokens,
                    res.kv_stats,
                    res.latency_ms,
                ),
                Err(e) => (
                    format!("OpenPhoton Metal error: {e}"),
                    0,
                    0,
                    KvStats::default(),
                    0.0,
                ),
            }
        }
        InferenceBackend::Reference(bp) => {
            let tok = ByteTokenizer::new();
            let mut prompt_ids = tok.encode(prompt_text);
            if prompt_ids.len() > bp.max_context_tokens {
                let start = prompt_ids.len() - bp.max_context_tokens;
                prompt_ids = prompt_ids[start..].to_vec();
            }
            let c_total = bp.photon_cfg.total_compression();
            let padded_prompt = tok.pad_to_multiple(&prompt_ids, c_total);
            let prompt_len = padded_prompt.len();
            let gen_len = max_tokens.clamp(1, 256);
            let mut rng = Rng::seed_from_u64(42);

            let t0 = Instant::now();
            let (full_tokens, kv_stats) = match model_id {
                MODEL_BASELINE => {
                    let m = bp.build_baseline();
                    m.generate(&padded_prompt, gen_len, true, &mut rng)
                }
                MODEL_HIERGEN => {
                    let m = bp.build_photon();
                    m.hiergen_generate(&padded_prompt, gen_len, true, &mut rng)
                }
                _ => {
                    let m = bp.build_photon();
                    m.recgen_generate(&padded_prompt, gen_len, true, &mut rng)
                }
            };
            let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let new_tokens = &full_tokens[prompt_len..];
            let raw_text = tok.decode(new_tokens);
            let clean_text: String = raw_text
                .chars()
                .map(|c| {
                    if c.is_ascii_graphic() || c == ' ' || c == '\n' {
                        c
                    } else {
                        ' '
                    }
                })
                .collect();
            (
                clean_text.trim().to_string(),
                prompt_len,
                new_tokens.len(),
                kv_stats,
                latency_ms,
            )
        }
        InferenceBackend::Qwen4Native { engine } => {
            let mode = match model_id {
                MODEL_BASELINE => ExecutionMode::Baseline,
                MODEL_HIERGEN => ExecutionMode::default_hiergen(),
                _ => ExecutionMode::default_recgen(),
            };
            let formatted = match chat_messages {
                Some(msgs) => Qwen4PhotonEngine::format_chat_prompt(msgs),
                None => prompt_text.to_string(),
            };
            let eng = engine.lock().unwrap();
            match eng.generate(&formatted, max_tokens.clamp(1, 256), mode) {
                Ok(res) => (
                    res.text,
                    res.prompt_tokens,
                    res.completion_tokens,
                    res.kv_stats,
                    res.latency_ms,
                ),
                Err(e) => (
                    format!("OpenPhoton Qwen4Native error: {e}"),
                    0,
                    0,
                    KvStats::default(),
                    0.0,
                ),
            }
        }
        InferenceBackend::Upstream { .. } => {
            unreachable!("Upstream backend is handled directly in handle_chat_completions")
        }
    }
}

/// Applies PHOTON hierarchical chunk compression to older conversation messages beyond a
/// bounded local window (`keep_recent_msgs`), preserving system prompt and recent turns verbatim.
fn compress_messages_for_photon(
    raw_body: &str,
    upstream_model: &str,
    keep_recent_msgs: Option<usize>,
) -> (String, usize, usize) {
    let orig_est_tokens = (raw_body.len() / 4).max(1);
    let mut rewritten = replace_model_field(raw_body, upstream_model);

    let Some(keep_recent) = keep_recent_msgs else {
        return (rewritten, orig_est_tokens, orig_est_tokens);
    };

    if let Ok(req) = parse_json(&rewritten) {
        if let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) {
            let non_sys: Vec<usize> = msgs
                .iter()
                .enumerate()
                .filter(|(_, m)| m.get("role").and_then(|r| r.as_str()) != Some("system"))
                .map(|(i, _)| i)
                .collect();
            if non_sys.len() > keep_recent {
                let cutoff = non_sys[non_sys.len() - keep_recent];
                let mut summary =
                    String::from("[PHOTON Hierarchical Coarse Context Summary of earlier turns]\n");
                for (i, m) in msgs.iter().enumerate() {
                    if i < cutoff && m.get("role").and_then(|r| r.as_str()) != Some("system") {
                        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                        let text = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                        if !text.is_empty() {
                            let snippet: String = text.chars().take(160).collect();
                            summary.push_str(&format!("- {role}: {snippet}\n"));
                        }
                    }
                }
                let mut new_msgs_json = String::from("[");
                let mut first = true;
                for (i, m) in msgs.iter().enumerate() {
                    let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                    if role == "system" {
                        if !first {
                            new_msgs_json.push(',');
                        }
                        first = false;
                        let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                        new_msgs_json.push_str(&format!(
                            "{{\"role\":\"system\",\"content\":{}}}",
                            escape_json_str(content)
                        ));
                    } else if i == cutoff {
                        if !first {
                            new_msgs_json.push(',');
                        }
                        first = false;
                        new_msgs_json.push_str(&format!(
                            "{{\"role\":\"user\",\"content\":{}}}",
                            escape_json_str(&summary)
                        ));
                        let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                        new_msgs_json.push_str(&format!(
                            ",{{\"role\":{},\"content\":{}}}",
                            escape_json_str(role),
                            escape_json_str(content)
                        ));
                    } else if i > cutoff {
                        if !first {
                            new_msgs_json.push(',');
                        }
                        first = false;
                        let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                        new_msgs_json.push_str(&format!(
                            "{{\"role\":{},\"content\":{}}}",
                            escape_json_str(role),
                            escape_json_str(content)
                        ));
                    }
                }
                new_msgs_json.push(']');
                if let Some(replaced) =
                    replace_json_array_field(&rewritten, "messages", &new_msgs_json)
                {
                    rewritten = replaced;
                }
            }
        }
    }

    let comp_est_tokens = (rewritten.len() / 4).max(1);
    (rewritten, orig_est_tokens, comp_est_tokens)
}

fn replace_model_field(body: &str, new_model: &str) -> String {
    for old in [MODEL_RECGEN, MODEL_HIERGEN, MODEL_BASELINE] {
        let pat = format!("\"{old}\"");
        if body.contains(&pat) {
            return body.replacen(&pat, &escape_json_str(new_model), 1);
        }
    }
    body.to_string()
}

fn replace_json_array_field(body: &str, key: &str, new_array: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let key_pos = body.find(&needle)?;
    let after_key = &body[key_pos + needle.len()..];
    let bracket_rel = after_key.find('[')?;
    let start = key_pos + needle.len() + bracket_rel;
    let bytes = body.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (idx, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'[' => depth += 1,
                b']' => {
                    depth -= 1;
                    if depth == 0 {
                        let mut out = String::with_capacity(body.len());
                        out.push_str(&body[..start]);
                        out.push_str(new_array);
                        out.push_str(&body[idx + 1..]);
                        return Some(out);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn forward_to_upstream(
    client_stream: &mut TcpStream,
    upstream_addr: &str,
    upstream_model: &str,
    requested_model: &str,
    path: &str,
    raw_body: &str,
    metrics: &Arc<Mutex<ServerMetrics>>,
) -> std::io::Result<()> {
    let keep_recent = match requested_model {
        MODEL_RECGEN => Some(2),
        MODEL_HIERGEN => Some(4),
        _ => None,
    };
    let (fwd_body, _orig_toks, sent_toks) =
        compress_messages_for_photon(raw_body, upstream_model, keep_recent);

    let t0 = Instant::now();
    let mut upstream = TcpStream::connect(upstream_addr)?;
    upstream.set_read_timeout(Some(Duration::from_secs(300)))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {upstream_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{fwd_body}",
        fwd_body.len()
    );
    upstream.write_all(req.as_bytes())?;
    upstream.flush()?;

    let mut buf = [0u8; 4096];
    let mut total_bytes = 0usize;
    loop {
        let n = upstream.read(&mut buf)?;
        if n == 0 {
            break;
        }
        client_stream.write_all(&buf[..n])?;
        client_stream.flush()?;
        total_bytes += n;
    }

    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let est_gen_toks = (total_bytes / 64).max(1);
    let est_kv_bytes = (sent_toks + est_gen_toks) * 20_480;
    let est_kv_reads = est_kv_bytes * est_gen_toks;
    metrics.lock().unwrap().record(
        requested_model,
        sent_toks,
        est_gen_toks,
        latency_ms,
        est_kv_bytes,
        est_kv_reads,
    );
    Ok(())
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &str,
    backend: &InferenceBackend,
    metrics: &Arc<Mutex<ServerMetrics>>,
) -> std::io::Result<()> {
    if let InferenceBackend::Upstream { addr, model_id } = backend {
        let req_model = parse_json(body)
            .ok()
            .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(str::to_string))
            .unwrap_or_else(|| MODEL_RECGEN.to_string());
        return forward_to_upstream(
            stream,
            addr,
            model_id,
            &req_model,
            "/v1/chat/completions",
            body,
            metrics,
        );
    }

    let req = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            return write_json(
                stream,
                400,
                &format!("{{\"error\":{}}}", escape_json_str(&e)),
            )
        }
    };
    let model_id = req
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(MODEL_RECGEN);
    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(|v| v.as_usize())
        .unwrap_or(128)
        .min(512);
    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let msgs = extract_messages(&req);
    let flat_prompt: String = msgs.iter().map(|(r, c)| format!("{r}: {c}\n")).collect();

    let (text, prompt_len, gen_len, kv_stats, latency_ms) =
        run_inference(backend, model_id, &flat_prompt, Some(&msgs), max_tokens);
    metrics.lock().unwrap().record(
        model_id,
        prompt_len,
        gen_len,
        latency_ms,
        kv_stats.peak_bytes(),
        kv_stats.cumulative_bytes_read(),
    );

    let ts = unix_ts();
    let id = format!("chatcmpl-opht-{ts}");

    if is_stream {
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        stream.write_all(headers.as_bytes())?;

        let chunk1 = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{ts},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
            escape_json_str(&id),
            escape_json_str(model_id),
            escape_json_str(&text)
        );
        let chunk2 = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{ts},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{prompt_len},\"completion_tokens\":{gen_len},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
            escape_json_str(&id),
            escape_json_str(model_id),
            prompt_len + gen_len
        );
        stream.write_all(chunk1.as_bytes())?;
        stream.write_all(chunk2.as_bytes())?;
        stream.flush()
    } else {
        let resp = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{ts},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{prompt_len},\"completion_tokens\":{gen_len},\"total_tokens\":{}}},\"openphoton_telemetry\":{{\"latency_ms\":{:.3},\"peak_kv_bytes\":{},\"cumulative_kv_read_bytes\":{}}}}}",
            escape_json_str(&id),
            escape_json_str(model_id),
            escape_json_str(&text),
            prompt_len + gen_len,
            latency_ms,
            kv_stats.peak_bytes(),
            kv_stats.cumulative_bytes_read()
        );
        write_json(stream, 200, &resp)
    }
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &str,
    backend: &InferenceBackend,
    metrics: &Arc<Mutex<ServerMetrics>>,
) -> std::io::Result<()> {
    let req = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            return write_json(
                stream,
                400,
                &format!("{{\"error\":{}}}", escape_json_str(&e)),
            )
        }
    };
    let model_id = req
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(MODEL_RECGEN);
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_usize())
        .unwrap_or(64)
        .min(512);
    let prompt_text = req
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("OpenPhoton ");

    let (text, prompt_len, gen_len, kv_stats, latency_ms) =
        run_inference(backend, model_id, prompt_text, None, max_tokens);
    metrics.lock().unwrap().record(
        model_id,
        prompt_len,
        gen_len,
        latency_ms,
        kv_stats.peak_bytes(),
        kv_stats.cumulative_bytes_read(),
    );

    let ts = unix_ts();
    let resp = format!(
        "{{\"id\":\"cmpl-opht-{ts}\",\"object\":\"text_completion\",\"created\":{ts},\"model\":{},\"choices\":[{{\"text\":{},\"index\":0,\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{prompt_len},\"completion_tokens\":{gen_len},\"total_tokens\":{}}},\"openphoton_telemetry\":{{\"latency_ms\":{:.3},\"peak_kv_bytes\":{},\"cumulative_kv_read_bytes\":{}}}}}",
        escape_json_str(model_id),
        escape_json_str(&text),
        prompt_len + gen_len,
        latency_ms,
        kv_stats.peak_bytes(),
        kv_stats.cumulative_bytes_read()
    );
    write_json(stream, 200, &resp)
}

fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Minimal pure-Rust HTTP POST/GET helper for in-process benchmarks and tests.
pub fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(addr)?;
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    Ok(raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or(raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_blueprint() -> ModelBlueprint {
        let mut rng = Rng::seed_from_u64(9);
        let pcfg = PhotonConfig {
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
        let bcfg = BaselineConfig {
            vocab_size: ByteTokenizer::VOCAB_SIZE,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2,
            rope_base: 10000.0,
            rms_eps: 1e-5,
        };
        let photon = PhotonModel::new(pcfg, &mut rng);
        let baseline = BaselineTransformer::new(bcfg, &mut rng);
        ModelBlueprint::from_models(&photon, &baseline, 512)
    }

    #[test]
    fn server_handles_openai_chat_streaming_and_metrics() {
        let handle = start_server("127.0.0.1:0", test_blueprint()).unwrap();
        let addr = handle.addr;

        let health = http_request(addr, "GET", "/health", "").unwrap();
        assert!(health.contains("\"status\":\"ok\""));

        let models = http_request(addr, "GET", "/v1/models", "").unwrap();
        assert!(models.contains(MODEL_RECGEN));
        assert!(models.contains(MODEL_BASELINE));

        let long_prompt = "agent context log entry for openphoton benchmark. ".repeat(4);
        let body_rec = format!(
            "{{\"model\":\"{MODEL_RECGEN}\",\"max_tokens\":16,\"stream\":false,\"messages\":[{{\"role\":\"user\",\"content\":{}}}]}}",
            escape_json_str(&long_prompt)
        );
        let r_rec = http_request(addr, "POST", "/v1/chat/completions", &body_rec).unwrap();
        assert!(r_rec.contains("\"openphoton_telemetry\""));

        // Streaming SSE mode (used by prime-agent)
        let body_stream = format!(
            "{{\"model\":\"{MODEL_RECGEN}\",\"max_tokens\":8,\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}]}}"
        );
        let r_sse = http_request(addr, "POST", "/v1/chat/completions", &body_stream).unwrap();
        assert!(r_sse.contains("data: [DONE]"));

        // Baseline request for comparative telemetry
        let body_base = format!(
            "{{\"model\":\"{MODEL_BASELINE}\",\"max_tokens\":16,\"stream\":false,\"messages\":[{{\"role\":\"user\",\"content\":{}}}]}}",
            escape_json_str(&long_prompt)
        );
        let _ = http_request(addr, "POST", "/v1/chat/completions", &body_base).unwrap();

        let metrics_json = http_request(addr, "GET", "/v1/metrics", "").unwrap();
        assert!(metrics_json.contains("\"recgen_vs_baseline\""));
        assert!(metrics_json.contains("\"tpm_gain_x\""));

        handle.stop();
    }
}
