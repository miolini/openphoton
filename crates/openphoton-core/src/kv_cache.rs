//! Incremental KV-cache with exact memory and read-traffic telemetry.

/// Telemetry counters for comparing Vanilla Transformer vs. PHOTON `HierGen` and `RecGen`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvStats {
    /// Current number of cached scalar f32 elements (K + V) across active layers.
    pub current_elements_stored: usize,
    /// Peak number of cached scalar f32 elements ever stored simultaneously.
    pub peak_elements_stored: usize,
    /// Cumulative number of cached scalar f32 elements read during attention.
    pub cumulative_elements_read: usize,
    /// Number of decode/prefill steps executed.
    pub total_steps: usize,
}

impl KvStats {
    pub fn current_bytes(&self) -> usize {
        self.current_elements_stored * std::mem::size_of::<f32>()
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak_elements_stored * std::mem::size_of::<f32>()
    }

    pub fn cumulative_bytes_read(&self) -> usize {
        self.cumulative_elements_read * std::mem::size_of::<f32>()
    }

    pub fn merge(&mut self, other: KvStats) {
        self.current_elements_stored += other.current_elements_stored;
        self.peak_elements_stored += other.peak_elements_stored;
        self.cumulative_elements_read += other.cumulative_elements_read;
        self.total_steps += other.total_steps;
    }
}

/// KV cache for a single Transformer layer storing `[seq_len, n_kv_heads * head_dim]`.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub seq_len: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub peak_elements: usize,
    pub cumulative_reads: usize,
    pub steps: usize,
}

impl LayerKvCache {
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            seq_len: 0,
            n_kv_heads,
            head_dim,
            peak_elements: 0,
            cumulative_reads: 0,
            steps: 0,
        }
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.seq_len = 0;
    }

    pub fn current_elements(&self) -> usize {
        self.keys.len() + self.values.len()
    }

    /// Appends `new_len` key/value rows (`[new_len, n_kv_heads * head_dim]`) and computes
    /// causal grouped-query attention for `q` (`[new_len, n_heads * head_dim]`).
    pub fn append_and_attend(
        &mut self,
        q: &[f32],
        k_new: &[f32],
        v_new: &[f32],
        new_len: usize,
        n_heads: usize,
    ) -> Vec<f32> {
        let kv_width = self.n_kv_heads * self.head_dim;
        let q_width = n_heads * self.head_dim;
        assert_eq!(k_new.len(), new_len * kv_width);
        assert_eq!(v_new.len(), new_len * kv_width);
        assert_eq!(q.len(), new_len * q_width);
        assert_eq!(n_heads % self.n_kv_heads, 0);

        let past_len = self.seq_len;
        self.keys.extend_from_slice(k_new);
        self.values.extend_from_slice(v_new);
        self.seq_len += new_len;

        let cur_elems = self.current_elements();
        if cur_elems > self.peak_elements {
            self.peak_elements = cur_elems;
        }
        self.steps += new_len;

        let group_size = n_heads / self.n_kv_heads;
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut out = vec![0.0f32; new_len * q_width];

        for qi in 0..new_len {
            let max_k = past_len + qi + 1;
            // Reading K and V for 0..max_k across all kv_heads
            self.cumulative_reads += 2 * max_k * kv_width;

            for h in 0..n_heads {
                let kvh = h / group_size;
                let q_off = qi * q_width + h * self.head_dim;
                let q_slice = &q[q_off..q_off + self.head_dim];

                let mut scores = Vec::with_capacity(max_k);
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..max_k {
                    let k_off = ki * kv_width + kvh * self.head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..self.head_dim {
                        dot += q_slice[d] * self.keys[k_off + d];
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }

                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp;

                let o_off = qi * q_width + h * self.head_dim;
                for (ki, &score) in scores.iter().enumerate().take(max_k) {
                    let w = score * inv_sum;
                    let v_off = ki * kv_width + kvh * self.head_dim;
                    for d in 0..self.head_dim {
                        out[o_off + d] += w * self.values[v_off + d];
                    }
                }
            }
        }
        out
    }

    pub fn stats(&self) -> KvStats {
        KvStats {
            current_elements_stored: self.current_elements(),
            peak_elements_stored: self.peak_elements,
            cumulative_elements_read: self.cumulative_reads,
            total_steps: self.steps,
        }
    }
}

/// Multi-layer KV cache for a stack of Transformer blocks.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<LayerKvCache>,
}

impl KvCache {
    pub fn new(n_layers: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            layers: (0..n_layers)
                .map(|_| LayerKvCache::new(n_kv_heads, head_dim))
                .collect(),
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.seq_len)
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    pub fn stats(&self) -> KvStats {
        let mut total = KvStats::default();
        for layer in &self.layers {
            let s = layer.stats();
            total.current_elements_stored += s.current_elements_stored;
            total.peak_elements_stored += s.peak_elements_stored;
            total.cumulative_elements_read += s.cumulative_elements_read;
            total.total_steps = total.total_steps.max(s.total_steps);
        }
        total
    }
}
