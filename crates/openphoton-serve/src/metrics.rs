//! Live per-model resource & Throughput-Per-unit-Memory (TPM) telemetry aggregator.

use std::collections::BTreeMap;

use crate::json::escape_json_str;

#[derive(Debug, Clone, Default)]
pub struct ModelMetrics {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_latency_ms: f64,
    pub peak_kv_bytes_sum: u64,
    pub max_peak_kv_bytes: u64,
    pub cumulative_kv_read_bytes: u64,
}

impl ModelMetrics {
    pub fn record(
        &mut self,
        prompt_tokens: usize,
        completion_tokens: usize,
        latency_ms: f64,
        peak_kv_bytes: usize,
        kv_read_bytes: usize,
    ) {
        self.requests += 1;
        self.prompt_tokens += prompt_tokens as u64;
        self.completion_tokens += completion_tokens as u64;
        self.total_latency_ms += latency_ms;
        self.peak_kv_bytes_sum += peak_kv_bytes as u64;
        if (peak_kv_bytes as u64) > self.max_peak_kv_bytes {
            self.max_peak_kv_bytes = peak_kv_bytes as u64;
        }
        self.cumulative_kv_read_bytes += kv_read_bytes as u64;
    }

    pub fn avg_latency_ms(&self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.total_latency_ms / self.requests as f64
        }
    }

    pub fn avg_peak_kv_bytes(&self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.peak_kv_bytes_sum as f64 / self.requests as f64
        }
    }

    pub fn throughput_tok_per_sec(&self) -> f64 {
        if self.total_latency_ms <= 0.0 {
            0.0
        } else {
            (self.completion_tokens as f64) / (self.total_latency_ms / 1000.0)
        }
    }

    /// Throughput Per unit Memory (TPM = tok/s per KB of average peak KV cache),
    /// matching the primary efficiency metric in `arXiv:2512.20687`.
    pub fn tpm_tok_per_s_per_kb(&self) -> f64 {
        let kb = self.avg_peak_kv_bytes() / 1024.0;
        if kb <= 0.0 {
            0.0
        } else {
            self.throughput_tok_per_sec() / kb
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ServerMetrics {
    pub models: BTreeMap<String, ModelMetrics>,
}

impl ServerMetrics {
    pub fn record(
        &mut self,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
        latency_ms: f64,
        peak_kv_bytes: usize,
        kv_read_bytes: usize,
    ) {
        self.models.entry(model.to_string()).or_default().record(
            prompt_tokens,
            completion_tokens,
            latency_ms,
            peak_kv_bytes,
            kv_read_bytes,
        );
    }

    pub fn reset(&mut self) {
        self.models.clear();
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"models\":{");
        for (idx, (name, m)) in self.models.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{}:{{\"requests\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"avg_latency_ms\":{:.3},\"throughput_tok_per_sec\":{:.2},\"avg_peak_kv_bytes\":{:.1},\"max_peak_kv_bytes\":{},\"cumulative_kv_read_bytes\":{},\"tpm_tok_per_s_per_kb\":{:.2}}}",
                escape_json_str(name),
                m.requests,
                m.prompt_tokens,
                m.completion_tokens,
                m.avg_latency_ms(),
                m.throughput_tok_per_sec(),
                m.avg_peak_kv_bytes(),
                m.max_peak_kv_bytes,
                m.cumulative_kv_read_bytes,
                m.tpm_tok_per_s_per_kb()
            ));
        }
        out.push('}');

        // Comparative summary if both baseline and recgen have been queried
        if let (Some(base), Some(rec)) = (
            self.models.get("openphoton-baseline"),
            self.models.get("openphoton-recgen"),
        ) {
            let speedup = if rec.avg_latency_ms() > 0.0 {
                base.avg_latency_ms() / rec.avg_latency_ms()
            } else {
                0.0
            };
            let kv_mem_reduction = if rec.avg_peak_kv_bytes() > 0.0 {
                base.avg_peak_kv_bytes() / rec.avg_peak_kv_bytes()
            } else {
                0.0
            };
            let kv_read_reduction = if rec.cumulative_kv_read_bytes > 0 && rec.requests > 0 {
                (base.cumulative_kv_read_bytes as f64 / base.requests.max(1) as f64)
                    / (rec.cumulative_kv_read_bytes as f64 / rec.requests as f64)
            } else {
                0.0
            };
            let tpm_gain = if base.tpm_tok_per_s_per_kb() > 0.0 {
                rec.tpm_tok_per_s_per_kb() / base.tpm_tok_per_s_per_kb()
            } else {
                0.0
            };
            out.push_str(&format!(
                ",\"recgen_vs_baseline\":{{\"wall_clock_speedup\":{:.2},\"peak_kv_reduction_x\":{:.2},\"kv_read_reduction_x\":{:.2},\"tpm_gain_x\":{:.2}}}",
                speedup, kv_mem_reduction, kv_read_reduction, tpm_gain
            ));
        }

        out.push('}');
        out
    }
}
