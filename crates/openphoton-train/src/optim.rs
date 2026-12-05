//! Pure-Rust AdamW optimizer with cosine LR warmup schedule and global gradient clipping.

use std::f32::consts::PI;

use openphoton_core::Tensor;

#[derive(Debug, Clone)]
pub struct AdamWConfig {
    pub lr: f32,
    pub min_lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-3,
            min_lr: 3e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            grad_clip: 1.0,
            warmup_steps: 5,
            total_steps: 100,
        }
    }
}

pub struct AdamW {
    cfg: AdamWConfig,
    params: Vec<Tensor>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step_count: usize,
}

impl AdamW {
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self {
        let m = params.iter().map(|p| vec![0.0f32; p.numel()]).collect();
        let v = params.iter().map(|p| vec![0.0f32; p.numel()]).collect();
        Self {
            cfg,
            params,
            m,
            v,
            step_count: 0,
        }
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    pub fn current_lr(&self) -> f32 {
        let step = self.step_count;
        if self.cfg.warmup_steps > 0 && step < self.cfg.warmup_steps {
            return self.cfg.lr * ((step + 1) as f32 / self.cfg.warmup_steps as f32);
        }
        let decay_steps = self
            .cfg
            .total_steps
            .saturating_sub(self.cfg.warmup_steps)
            .max(1);
        let progress = ((step.saturating_sub(self.cfg.warmup_steps)) as f32 / decay_steps as f32)
            .clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        self.cfg.min_lr + (self.cfg.lr - self.cfg.min_lr) * cosine
    }

    /// Performs one AdamW update step and returns the learning rate used.
    pub fn step(&mut self) -> f32 {
        let lr = self.current_lr();
        self.step_count += 1;
        let t = self.step_count as i32;

        // Global L2 gradient norm clipping
        let mut norm_sq = 0.0f32;
        for p in &self.params {
            if !p.requires_grad() {
                continue;
            }
            for &g in &p.grad() {
                norm_sq += g * g;
            }
        }
        let grad_norm = norm_sq.sqrt();
        let clip_scale = if self.cfg.grad_clip > 0.0 && grad_norm > self.cfg.grad_clip {
            self.cfg.grad_clip / (grad_norm + 1e-6)
        } else {
            1.0
        };

        let bc1 = 1.0 - self.cfg.beta1.powi(t);
        let bc2 = 1.0 - self.cfg.beta2.powi(t);

        for (idx, p) in self.params.iter().enumerate() {
            if !p.requires_grad() {
                continue;
            }
            let mut data = p.data();
            let grad = p.grad();
            let apply_wd = p.shape().len() >= 2;

            for i in 0..data.len() {
                let g = grad[i] * clip_scale;
                let m = self.cfg.beta1 * self.m[idx][i] + (1.0 - self.cfg.beta1) * g;
                let v = self.cfg.beta2 * self.v[idx][i] + (1.0 - self.cfg.beta2) * g * g;
                self.m[idx][i] = m;
                self.v[idx][i] = v;

                let m_hat = m / bc1;
                let v_hat = v / bc2;
                let mut w = data[i];
                if apply_wd && self.cfg.weight_decay > 0.0 {
                    w *= 1.0 - lr * self.cfg.weight_decay;
                }
                w -= lr * m_hat / (v_hat.sqrt() + self.cfg.eps);
                data[i] = w;
            }
            p.set_data(data);
        }
        lr
    }
}
