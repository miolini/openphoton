//! Pure-Rust reverse-mode autograd `Tensor` and differentiable Transformer/PHOTON operations.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use crate::rng::Rng;

type BackwardFn = Box<dyn Fn(&[f32])>;

struct TensorInner {
    shape: Vec<usize>,
    data: Vec<f32>,
    grad: Vec<f32>,
    requires_grad: bool,
    parents: Vec<Tensor>,
    backward: Option<BackwardFn>,
}

/// Reference-counted differentiable tensor with reverse-mode autograd.
#[derive(Clone)]
pub struct Tensor {
    inner: Rc<RefCell<TensorInner>>,
}

/// Attention masking modes for standard causal and PHOTON chunk-local decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMode {
    /// Standard lower-triangular causal mask: position `i` attends to `0..=i`.
    Causal,
    /// Sliding-window / bounded-span causal mask: position `i` attends to `max(0, i + 1 - window)..=i`.
    BoundedCausal { window: usize },
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.borrow();
        f.debug_struct("Tensor")
            .field("shape", &inner.shape)
            .field("requires_grad", &inner.requires_grad)
            .field("len", &inner.data.len())
            .finish()
    }
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>, requires_grad: bool) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            expected,
            "tensor data len {} does not match shape {:?}",
            data.len(),
            shape
        );
        Self {
            inner: Rc::new(RefCell::new(TensorInner {
                shape,
                grad: vec![0.0; expected],
                data,
                requires_grad,
                parents: Vec::new(),
                backward: None,
            })),
        }
    }

    pub fn param(data: Vec<f32>, shape: Vec<usize>) -> Self {
        Self::new(data, shape, true)
    }

    pub fn zeros(shape: Vec<usize>, requires_grad: bool) -> Self {
        let len: usize = shape.iter().product();
        Self::new(vec![0.0; len], shape, requires_grad)
    }

    pub fn ones(shape: Vec<usize>, requires_grad: bool) -> Self {
        let len: usize = shape.iter().product();
        Self::new(vec![1.0; len], shape, requires_grad)
    }

    pub fn randn(shape: Vec<usize>, std: f32, rng: &mut Rng, requires_grad: bool) -> Self {
        let len: usize = shape.iter().product();
        let data = (0..len).map(|_| rng.next_normal() * std).collect();
        Self::new(data, shape, requires_grad)
    }

    fn from_op(
        data: Vec<f32>,
        shape: Vec<usize>,
        parents: Vec<Tensor>,
        backward: Option<BackwardFn>,
    ) -> Self {
        let requires_grad = parents.iter().any(|p| p.requires_grad());
        let len = data.len();
        Self {
            inner: Rc::new(RefCell::new(TensorInner {
                shape,
                data,
                grad: vec![0.0; len],
                requires_grad,
                parents: if requires_grad { parents } else { Vec::new() },
                backward: if requires_grad { backward } else { None },
            })),
        }
    }

    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.inner) as usize
    }

    pub fn shape(&self) -> Vec<usize> {
        self.inner.borrow().shape.clone()
    }

    pub fn numel(&self) -> usize {
        self.inner.borrow().data.len()
    }

    pub fn requires_grad(&self) -> bool {
        self.inner.borrow().requires_grad
    }

    pub fn set_requires_grad(&self, req: bool) {
        self.inner.borrow_mut().requires_grad = req;
    }

    pub fn data(&self) -> Vec<f32> {
        self.inner.borrow().data.clone()
    }

    pub fn grad(&self) -> Vec<f32> {
        self.inner.borrow().grad.clone()
    }

    pub fn item(&self) -> f32 {
        let inner = self.inner.borrow();
        assert_eq!(inner.data.len(), 1, "item() requires scalar tensor");
        inner.data[0]
    }

    pub fn detach(&self) -> Self {
        let inner = self.inner.borrow();
        Self::new(inner.data.clone(), inner.shape.clone(), false)
    }

    pub fn set_data(&self, new_data: Vec<f32>) {
        let mut inner = self.inner.borrow_mut();
        assert_eq!(inner.data.len(), new_data.len());
        inner.data = new_data;
    }

    pub fn zero_grad(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.grad.fill(0.0);
    }

    fn accumulate_grad(&self, g: &[f32]) {
        let mut inner = self.inner.borrow_mut();
        if !inner.requires_grad {
            return;
        }
        assert_eq!(inner.grad.len(), g.len());
        for (dst, &src) in inner.grad.iter_mut().zip(g.iter()) {
            *dst += src;
        }
    }

    /// Runs reverse-mode automatic differentiation starting from this scalar tensor.
    pub fn backward(&self) {
        assert_eq!(self.numel(), 1, "backward() must be called on a scalar");
        let mut topo = Vec::new();
        let mut visited = HashSet::new();
        build_topo(self, &mut visited, &mut topo);

        {
            let mut inner = self.inner.borrow_mut();
            inner.grad[0] = 1.0;
        }

        for node in topo.into_iter().rev() {
            let grad_out = node.grad();
            let bwd = {
                let inner = node.inner.borrow();
                inner.backward.is_some()
            };
            if bwd {
                // Borrow immutably to invoke backward closure while parents are distinct nodes.
                let inner = node.inner.borrow();
                if let Some(ref f) = inner.backward {
                    f(&grad_out);
                }
            }
        }
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Self {
        let new_len: usize = new_shape.iter().product();
        assert_eq!(self.numel(), new_len, "reshape element count mismatch");
        let data = self.data();
        let p = self.clone();
        Self::from_op(
            data,
            new_shape,
            vec![self.clone()],
            Some(Box::new(move |g| p.accumulate_grad(g))),
        )
    }

    pub fn add(&self, other: &Self) -> Self {
        assert_eq!(self.shape(), other.shape(), "add shape mismatch");
        let a = self.data();
        let b = other.data();
        let out: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();
        let pa = self.clone();
        let pb = other.clone();
        Self::from_op(
            out,
            self.shape(),
            vec![self.clone(), other.clone()],
            Some(Box::new(move |g| {
                pa.accumulate_grad(g);
                pb.accumulate_grad(g);
            })),
        )
    }

    pub fn sub(&self, other: &Self) -> Self {
        assert_eq!(self.shape(), other.shape(), "sub shape mismatch");
        let a = self.data();
        let b = other.data();
        let out: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
        let pa = self.clone();
        let pb = other.clone();
        Self::from_op(
            out,
            self.shape(),
            vec![self.clone(), other.clone()],
            Some(Box::new(move |g| {
                pa.accumulate_grad(g);
                let neg: Vec<f32> = g.iter().map(|v| -v).collect();
                pb.accumulate_grad(&neg);
            })),
        )
    }

    pub fn mul(&self, other: &Self) -> Self {
        assert_eq!(self.shape(), other.shape(), "mul shape mismatch");
        let a = self.data();
        let b = other.data();
        let out: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x * y).collect();
        let pa = self.clone();
        let pb = other.clone();
        Self::from_op(
            out,
            self.shape(),
            vec![self.clone(), other.clone()],
            Some(Box::new(move |g| {
                let ga: Vec<f32> = g.iter().zip(b.iter()).map(|(gv, bv)| gv * bv).collect();
                let gb: Vec<f32> = g.iter().zip(a.iter()).map(|(gv, av)| gv * av).collect();
                pa.accumulate_grad(&ga);
                pb.accumulate_grad(&gb);
            })),
        )
    }

    pub fn scale(&self, factor: f32) -> Self {
        let a = self.data();
        let out: Vec<f32> = a.iter().map(|&x| x * factor).collect();
        let pa = self.clone();
        Self::from_op(
            out,
            self.shape(),
            vec![self.clone()],
            Some(Box::new(move |g| {
                let ga: Vec<f32> = g.iter().map(|&gv| gv * factor).collect();
                pa.accumulate_grad(&ga);
            })),
        )
    }

    /// Broadcast-adds 1D bias `[D]` to 2D tensor `[T, D]`.
    pub fn add_bias(&self, bias: &Self) -> Self {
        let shape = self.shape();
        assert_eq!(shape.len(), 2, "add_bias expects 2D tensor");
        let (rows, cols) = (shape[0], shape[1]);
        assert_eq!(bias.shape(), vec![cols], "bias shape mismatch");
        let a = self.data();
        let b = bias.data();
        let mut out = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = a[r * cols + c] + b[c];
            }
        }
        let pa = self.clone();
        let pb = bias.clone();
        Self::from_op(
            out,
            shape,
            vec![self.clone(), bias.clone()],
            Some(Box::new(move |g| {
                pa.accumulate_grad(g);
                let mut gb = vec![0.0; cols];
                for r in 0..rows {
                    for c in 0..cols {
                        gb[c] += g[r * cols + c];
                    }
                }
                pb.accumulate_grad(&gb);
            })),
        )
    }

    pub fn silu(&self) -> Self {
        let a = self.data();
        let sig: Vec<f32> = a.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        let out: Vec<f32> = a.iter().zip(sig.iter()).map(|(&x, &s)| x * s).collect();
        let pa = self.clone();
        Self::from_op(
            out,
            self.shape(),
            vec![self.clone()],
            Some(Box::new(move |g| {
                let ga: Vec<f32> = g
                    .iter()
                    .enumerate()
                    .map(|(i, &gv)| {
                        let s = sig[i];
                        let x = a[i];
                        gv * (s + x * s * (1.0 - s))
                    })
                    .collect();
                pa.accumulate_grad(&ga);
            })),
        )
    }

    pub fn sigmoid(&self) -> Self {
        let a = self.data();
        let out: Vec<f32> = a.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        let out_c = out.clone();
        let pa = self.clone();
        Self::from_op(
            out,
            self.shape(),
            vec![self.clone()],
            Some(Box::new(move |g| {
                let ga: Vec<f32> = g
                    .iter()
                    .zip(out_c.iter())
                    .map(|(&gv, &s)| gv * s * (1.0 - s))
                    .collect();
                pa.accumulate_grad(&ga);
            })),
        )
    }

    /// 2D matrix multiplication: `[M, K] @ [K, N] -> [M, N]`.
    pub fn matmul(&self, other: &Self) -> Self {
        let sa = self.shape();
        let sb = other.shape();
        assert_eq!(sa.len(), 2);
        assert_eq!(sb.len(), 2);
        assert_eq!(
            sa[1], sb[0],
            "matmul inner dim mismatch: {:?} @ {:?}",
            sa, sb
        );
        let (m, k, n) = (sa[0], sa[1], sb[1]);
        let a = self.data();
        let b = other.data();
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let o_row = &mut out[i * n..(i + 1) * n];
            for kk in 0..k {
                let av = a_row[kk];
                let b_row = &b[kk * n..(kk + 1) * n];
                for j in 0..n {
                    o_row[j] += av * b_row[j];
                }
            }
        }
        let pa = self.clone();
        let pb = other.clone();
        Self::from_op(
            out,
            vec![m, n],
            vec![self.clone(), other.clone()],
            Some(Box::new(move |g| {
                // dA = g @ B^T
                if pa.requires_grad() {
                    let mut ga = vec![0.0f32; m * k];
                    for i in 0..m {
                        let g_row = &g[i * n..(i + 1) * n];
                        let ga_row = &mut ga[i * k..(i + 1) * k];
                        for kk in 0..k {
                            let b_row = &b[kk * n..(kk + 1) * n];
                            let mut acc = 0.0f32;
                            for j in 0..n {
                                acc += g_row[j] * b_row[j];
                            }
                            ga_row[kk] = acc;
                        }
                    }
                    pa.accumulate_grad(&ga);
                }
                // dB = A^T @ g
                if pb.requires_grad() {
                    let mut gb = vec![0.0f32; k * n];
                    for i in 0..m {
                        let a_row = &a[i * k..(i + 1) * k];
                        let g_row = &g[i * n..(i + 1) * n];
                        for kk in 0..k {
                            let av = a_row[kk];
                            let gb_row = &mut gb[kk * n..(kk + 1) * n];
                            for j in 0..n {
                                gb_row[j] += av * g_row[j];
                            }
                        }
                    }
                    pb.accumulate_grad(&gb);
                }
            })),
        )
    }

    /// Linear projection: `x [T, In] @ w^T [In, Out] -> [T, Out]` where `w` has shape `[Out, In]`.
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Self {
        let sx = self.shape();
        let sw = weight.shape();
        assert_eq!(sx.len(), 2);
        assert_eq!(sw.len(), 2);
        assert_eq!(sx[1], sw[1], "linear dim mismatch: x={:?}, w={:?}", sx, sw);
        let (t, in_d, out_d) = (sx[0], sx[1], sw[0]);
        let x = self.data();
        let w = weight.data();
        let mut out = vec![0.0f32; t * out_d];
        for i in 0..t {
            let x_row = &x[i * in_d..(i + 1) * in_d];
            for o in 0..out_d {
                let w_row = &w[o * in_d..(o + 1) * in_d];
                let mut acc = 0.0f32;
                for k in 0..in_d {
                    acc += x_row[k] * w_row[k];
                }
                out[i * out_d + o] = acc;
            }
        }
        let px = self.clone();
        let pw = weight.clone();
        let y = Self::from_op(
            out,
            vec![t, out_d],
            vec![self.clone(), weight.clone()],
            Some(Box::new(move |g| {
                if px.requires_grad() {
                    let mut gx = vec![0.0f32; t * in_d];
                    for i in 0..t {
                        let g_row = &g[i * out_d..(i + 1) * out_d];
                        let gx_row = &mut gx[i * in_d..(i + 1) * in_d];
                        for o in 0..out_d {
                            let go = g_row[o];
                            let w_row = &w[o * in_d..(o + 1) * in_d];
                            for k in 0..in_d {
                                gx_row[k] += go * w_row[k];
                            }
                        }
                    }
                    px.accumulate_grad(&gx);
                }
                if pw.requires_grad() {
                    let mut gw = vec![0.0f32; out_d * in_d];
                    for i in 0..t {
                        let x_row = &x[i * in_d..(i + 1) * in_d];
                        let g_row = &g[i * out_d..(i + 1) * out_d];
                        for o in 0..out_d {
                            let go = g_row[o];
                            let gw_row = &mut gw[o * in_d..(o + 1) * in_d];
                            for k in 0..in_d {
                                gw_row[k] += go * x_row[k];
                            }
                        }
                    }
                    pw.accumulate_grad(&gw);
                }
            })),
        );
        match bias {
            Some(b) => y.add_bias(b),
            None => y,
        }
    }

    /// Slices rows `start..end` of a 2D tensor `[T, D] -> [end-start, D]`.
    pub fn slice_rows(&self, start: usize, end: usize) -> Self {
        let s = self.shape();
        assert_eq!(s.len(), 2);
        let (rows, cols) = (s[0], s[1]);
        assert!(start <= end && end <= rows);
        let d = self.data();
        let out = d[start * cols..end * cols].to_vec();
        let pa = self.clone();
        Self::from_op(
            out,
            vec![end - start, cols],
            vec![self.clone()],
            Some(Box::new(move |g| {
                let mut ga = vec![0.0f32; rows * cols];
                ga[start * cols..end * cols].copy_from_slice(g);
                pa.accumulate_grad(&ga);
            })),
        )
    }

    /// Concatenates 2D tensors `[T_k, D]` along rows (dim 0).
    pub fn concat_rows(tensors: &[Self]) -> Self {
        assert!(!tensors.is_empty());
        let cols = tensors[0].shape()[1];
        let mut total_rows = 0;
        let mut sizes = Vec::with_capacity(tensors.len());
        let mut out = Vec::new();
        for t in tensors {
            let s = t.shape();
            assert_eq!(s.len(), 2);
            assert_eq!(s[1], cols);
            total_rows += s[0];
            sizes.push(s[0] * cols);
            out.extend_from_slice(&t.data());
        }
        let parents: Vec<Tensor> = tensors.to_vec();
        let parents_c = parents.clone();
        Self::from_op(
            out,
            vec![total_rows, cols],
            parents,
            Some(Box::new(move |g| {
                let mut off = 0;
                for (p, &sz) in parents_c.iter().zip(sizes.iter()) {
                    p.accumulate_grad(&g[off..off + sz]);
                    off += sz;
                }
            })),
        )
    }

    /// Embedding lookup: `table [V, D]` indexed by `ids: &[usize]` -> `[T, D]`.
    pub fn embedding_lookup(table: &Self, ids: &[usize]) -> Self {
        let s = table.shape();
        assert_eq!(s.len(), 2);
        let (vocab, dim) = (s[0], s[1]);
        let td = table.data();
        let t = ids.len();
        let mut out = vec![0.0f32; t * dim];
        for (i, &id) in ids.iter().enumerate() {
            assert!(id < vocab, "token id {id} out of range {vocab}");
            out[i * dim..(i + 1) * dim].copy_from_slice(&td[id * dim..(id + 1) * dim]);
        }
        let ids_vec = ids.to_vec();
        let pt = table.clone();
        Self::from_op(
            out,
            vec![t, dim],
            vec![table.clone()],
            Some(Box::new(move |g| {
                let mut gt = vec![0.0f32; vocab * dim];
                for (i, &id) in ids_vec.iter().enumerate() {
                    let g_row = &g[i * dim..(i + 1) * dim];
                    let dst = &mut gt[id * dim..(id + 1) * dim];
                    for d in 0..dim {
                        dst[d] += g_row[d];
                    }
                }
                pt.accumulate_grad(&gt);
            })),
        )
    }

    /// RMSNorm over last dimension of `[T, D]` with learnable scale `weight [D]`.
    pub fn rms_norm(&self, weight: &Self, eps: f32) -> Self {
        let s = self.shape();
        assert_eq!(s.len(), 2);
        let (t, d) = (s[0], s[1]);
        assert_eq!(weight.shape(), vec![d]);
        let x = self.data();
        let w = weight.data();
        let mut out = vec![0.0f32; t * d];
        let mut inv_rms = vec![0.0f32; t];
        for i in 0..t {
            let row = &x[i * d..(i + 1) * d];
            let ms: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
            let ir = 1.0 / (ms + eps).sqrt();
            inv_rms[i] = ir;
            for j in 0..d {
                out[i * d + j] = row[j] * ir * w[j];
            }
        }
        let px = self.clone();
        let pw = weight.clone();
        Self::from_op(
            out,
            s,
            vec![self.clone(), weight.clone()],
            Some(Box::new(move |g| {
                let mut gx = vec![0.0f32; t * d];
                let mut gw = vec![0.0f32; d];
                for i in 0..t {
                    let ir = inv_rms[i];
                    let row = &x[i * d..(i + 1) * d];
                    let g_row = &g[i * d..(i + 1) * d];
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        gw[j] += g_row[j] * row[j] * ir;
                        dot += g_row[j] * w[j] * row[j];
                    }
                    let coeff = (ir * ir * ir) * dot / (d as f32);
                    for j in 0..d {
                        gx[i * d + j] = g_row[j] * w[j] * ir - row[j] * coeff;
                    }
                }
                px.accumulate_grad(&gx);
                pw.accumulate_grad(&gw);
            })),
        )
    }

    /// Rotary Positional Embeddings (RoPE) on `[T, n_heads * head_dim]`.
    /// `pos_scale` supports chunk-rate RoPE scaling (e.g. `1.0` standard, or `C` / `1/C`).
    pub fn rope(
        &self,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        base: f32,
        pos_scale: f32,
    ) -> Self {
        let s = self.shape();
        assert_eq!(s.len(), 2);
        assert_eq!(s[1], n_heads * head_dim);
        assert_eq!(head_dim % 2, 0, "RoPE requires even head_dim");
        let (t, width) = (s[0], s[1]);
        let half = head_dim / 2;
        let x = self.data();
        let mut out = vec![0.0f32; t * width];

        let mut cos_tab = vec![0.0f32; t * half];
        let mut sin_tab = vec![0.0f32; t * half];
        for i in 0..t {
            let pos = ((pos_offset + i) as f32) * pos_scale;
            for k in 0..half {
                let freq = 1.0 / base.powf((2 * k) as f32 / head_dim as f32);
                let angle = pos * freq;
                cos_tab[i * half + k] = angle.cos();
                sin_tab[i * half + k] = angle.sin();
            }
        }

        for i in 0..t {
            for h in 0..n_heads {
                let off = i * width + h * head_dim;
                for k in 0..half {
                    let c = cos_tab[i * half + k];
                    let sn = sin_tab[i * half + k];
                    let x0 = x[off + 2 * k];
                    let x1 = x[off + 2 * k + 1];
                    out[off + 2 * k] = x0 * c - x1 * sn;
                    out[off + 2 * k + 1] = x0 * sn + x1 * c;
                }
            }
        }

        let px = self.clone();
        Self::from_op(
            out,
            s,
            vec![self.clone()],
            Some(Box::new(move |g| {
                // Inverse rotation: transpose of 2x2 rotation matrix
                let mut gx = vec![0.0f32; t * width];
                for i in 0..t {
                    for h in 0..n_heads {
                        let off = i * width + h * head_dim;
                        for k in 0..half {
                            let c = cos_tab[i * half + k];
                            let sn = sin_tab[i * half + k];
                            let g0 = g[off + 2 * k];
                            let g1 = g[off + 2 * k + 1];
                            gx[off + 2 * k] = g0 * c + g1 * sn;
                            gx[off + 2 * k + 1] = -g0 * sn + g1 * c;
                        }
                    }
                }
                px.accumulate_grad(&gx);
            })),
        )
    }

    /// Differentiable multi-head / grouped-query scaled dot-product attention.
    /// `q: [T, n_heads * head_dim]`, `k, v: [T, n_kv_heads * head_dim]`.
    pub fn attention(
        q: &Self,
        k: &Self,
        v: &Self,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        mask_mode: MaskMode,
    ) -> Self {
        let sq = q.shape();
        let sk = k.shape();
        let sv = v.shape();
        assert_eq!(sq.len(), 2);
        assert_eq!(sk.len(), 2);
        assert_eq!(sv.len(), 2);
        let t = sq[0];
        assert_eq!(sk[0], t);
        assert_eq!(sv[0], t);
        let q_w = n_heads * head_dim;
        let kv_w = n_kv_heads * head_dim;
        assert_eq!(sq[1], q_w);
        assert_eq!(sk[1], kv_w);
        assert_eq!(sv[1], kv_w);
        assert_eq!(n_heads % n_kv_heads, 0);

        let qd = q.data();
        let kd = k.data();
        let vd = v.data();
        let group_size = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut probs = vec![0.0f32; n_heads * t * t];
        let mut out = vec![0.0f32; t * q_w];

        for h in 0..n_heads {
            let kvh = h / group_size;
            for i in 0..t {
                let start_j = match mask_mode {
                    MaskMode::Causal => 0,
                    MaskMode::BoundedCausal { window } => (i + 1).saturating_sub(window),
                };
                let q_off = i * q_w + h * head_dim;
                let mut max_s = f32::NEG_INFINITY;
                let p_row_off = (h * t + i) * t;
                for j in start_j..=i {
                    let k_off = j * kv_w + kvh * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qd[q_off + d] * kd[k_off + d];
                    }
                    let s = dot * scale;
                    probs[p_row_off + j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for j in start_j..=i {
                    let e = (probs[p_row_off + j] - max_s).exp();
                    probs[p_row_off + j] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                let o_off = i * q_w + h * head_dim;
                for j in start_j..=i {
                    let p = probs[p_row_off + j] * inv_sum;
                    probs[p_row_off + j] = p;
                    let v_off = j * kv_w + kvh * head_dim;
                    for d in 0..head_dim {
                        out[o_off + d] += p * vd[v_off + d];
                    }
                }
            }
        }

        let pq = q.clone();
        let pk = k.clone();
        let pv = v.clone();
        Self::from_op(
            out,
            vec![t, q_w],
            vec![q.clone(), k.clone(), v.clone()],
            Some(Box::new(move |g| {
                let mut gq = vec![0.0f32; t * q_w];
                let mut gk = vec![0.0f32; t * kv_w];
                let mut gv = vec![0.0f32; t * kv_w];

                for h in 0..n_heads {
                    let kvh = h / group_size;
                    for i in 0..t {
                        let start_j = match mask_mode {
                            MaskMode::Causal => 0,
                            MaskMode::BoundedCausal { window } => (i + 1).saturating_sub(window),
                        };
                        let g_off = i * q_w + h * head_dim;
                        let p_row_off = (h * t + i) * t;

                        // dP_ij = sum_d g_id * v_jd, and dot_p_dp = sum_j P_ij * dP_ij
                        let mut dp_row = vec![0.0f32; i + 1 - start_j];
                        let mut dot_p_dp = 0.0f32;
                        for j in start_j..=i {
                            let p = probs[p_row_off + j];
                            let v_off = j * kv_w + kvh * head_dim;
                            let mut dp = 0.0f32;
                            for d in 0..head_dim {
                                dp += g[g_off + d] * vd[v_off + d];
                                gv[v_off + d] += p * g[g_off + d];
                            }
                            dp_row[j - start_j] = dp;
                            dot_p_dp += p * dp;
                        }

                        // dS_ij = P_ij * (dP_ij - dot_p_dp) * scale
                        let q_off = i * q_w + h * head_dim;
                        for j in start_j..=i {
                            let p = probs[p_row_off + j];
                            let ds = p * (dp_row[j - start_j] - dot_p_dp) * scale;
                            let k_off = j * kv_w + kvh * head_dim;
                            for d in 0..head_dim {
                                gq[q_off + d] += ds * kd[k_off + d];
                                gk[k_off + d] += ds * qd[q_off + d];
                            }
                        }
                    }
                }
                pq.accumulate_grad(&gq);
                pk.accumulate_grad(&gk);
                pv.accumulate_grad(&gv);
            })),
        )
    }

    /// Cross-entropy loss over logits `[T, V]` and target token IDs `&[usize]` -> scalar `[1]`.
    pub fn cross_entropy_loss(&self, targets: &[usize]) -> Self {
        let s = self.shape();
        assert_eq!(s.len(), 2);
        let (t, v) = (s[0], s[1]);
        assert_eq!(targets.len(), t);
        let logits = self.data();
        let mut probs = vec![0.0f32; t * v];
        let mut loss = 0.0f32;

        for i in 0..t {
            let row = &logits[i * v..(i + 1) * v];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for j in 0..v {
                let e = (row[j] - max_l).exp();
                probs[i * v + j] = e;
                sum_e += e;
            }
            let inv = 1.0 / sum_e;
            for j in 0..v {
                probs[i * v + j] *= inv;
            }
            let tgt = targets[i];
            assert!(tgt < v);
            let p_tgt = probs[i * v + tgt].max(1e-12);
            loss -= p_tgt.ln();
        }
        loss /= t as f32;

        let targets_vec = targets.to_vec();
        let pl = self.clone();
        Self::from_op(
            vec![loss],
            vec![1],
            vec![self.clone()],
            Some(Box::new(move |g| {
                let scale = g[0] / (t as f32);
                let mut gl = vec![0.0f32; t * v];
                for i in 0..t {
                    let tgt = targets_vec[i];
                    for j in 0..v {
                        let target_one = if j == tgt { 1.0 } else { 0.0 };
                        gl[i * v + j] = (probs[i * v + j] - target_one) * scale;
                    }
                }
                pl.accumulate_grad(&gl);
            })),
        )
    }

    /// KL divergence distillation loss `KL(softmax(teacher/tau) || softmax(student/tau)) * tau^2`.
    pub fn kl_divergence_loss(student_logits: &Self, teacher_logits: &Self, temp: f32) -> Self {
        let s = student_logits.shape();
        assert_eq!(s, teacher_logits.shape());
        assert_eq!(s.len(), 2);
        let (t, v) = (s[0], s[1]);
        let sl = student_logits.data();
        let tl = teacher_logits.data();

        let mut p_t = vec![0.0f32; t * v];
        let mut p_s = vec![0.0f32; t * v];
        let mut kl = 0.0f32;

        for i in 0..t {
            let s_row = &sl[i * v..(i + 1) * v];
            let t_row = &tl[i * v..(i + 1) * v];
            let sm = s_row
                .iter()
                .map(|&x| x / temp)
                .fold(f32::NEG_INFINITY, f32::max);
            let tm = t_row
                .iter()
                .map(|&x| x / temp)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut se = 0.0f32;
            let mut te = 0.0f32;
            for j in 0..v {
                let es = (s_row[j] / temp - sm).exp();
                let et = (t_row[j] / temp - tm).exp();
                p_s[i * v + j] = es;
                p_t[i * v + j] = et;
                se += es;
                te += et;
            }
            for j in 0..v {
                let ps = (p_s[i * v + j] / se).max(1e-12);
                let pt = (p_t[i * v + j] / te).max(1e-12);
                p_s[i * v + j] = ps;
                p_t[i * v + j] = pt;
                kl += pt * (pt.ln() - ps.ln());
            }
        }
        let loss = (kl / (t as f32)) * temp * temp;

        let ps_parent = student_logits.clone();
        Self::from_op(
            vec![loss],
            vec![1],
            vec![student_logits.clone()],
            Some(Box::new(move |g| {
                // d(KL * T^2)/d(student_logit) = (p_s - p_t) * T / t_len
                let factor = g[0] * temp / (t as f32);
                let mut gs = vec![0.0f32; t * v];
                for k in 0..t * v {
                    gs[k] = (p_s[k] - p_t[k]) * factor;
                }
                ps_parent.accumulate_grad(&gs);
            })),
        )
    }

    /// Mean row-wise cosine distance `mean_i (1 - cos(a_i, b_i))` — PHOTON's `L_rec` (Eq. 11).
    pub fn cosine_distance_loss(a: &Self, b: &Self) -> Self {
        let s = a.shape();
        assert_eq!(s, b.shape());
        assert_eq!(s.len(), 2);
        let (t, d) = (s[0], s[1]);
        let ad = a.data();
        let bd = b.data();
        let eps = 1e-8f32;

        let mut norm_a = vec![0.0f32; t];
        let mut norm_b = vec![0.0f32; t];
        let mut dots = vec![0.0f32; t];
        let mut loss = 0.0f32;

        for i in 0..t {
            let mut na2 = 0.0f32;
            let mut nb2 = 0.0f32;
            let mut dot = 0.0f32;
            for j in 0..d {
                let av = ad[i * d + j];
                let bv = bd[i * d + j];
                na2 += av * av;
                nb2 += bv * bv;
                dot += av * bv;
            }
            let na = (na2 + eps).sqrt();
            let nb = (nb2 + eps).sqrt();
            norm_a[i] = na;
            norm_b[i] = nb;
            dots[i] = dot;
            let cos = dot / (na * nb);
            loss += 1.0 - cos;
        }
        loss /= t as f32;

        let pa = a.clone();
        let pb = b.clone();
        Self::from_op(
            vec![loss],
            vec![1],
            vec![a.clone(), b.clone()],
            Some(Box::new(move |g| {
                let scale = -g[0] / (t as f32);
                let mut ga = vec![0.0f32; t * d];
                let mut gb = vec![0.0f32; t * d];
                for i in 0..t {
                    let na = norm_a[i];
                    let nb = norm_b[i];
                    let dot = dots[i];
                    let inv_nanb = 1.0 / (na * nb);
                    let cos_over_na2 = dot / (na * na * na * nb);
                    let cos_over_nb2 = dot / (na * nb * nb * nb);
                    for j in 0..d {
                        let av = ad[i * d + j];
                        let bv = bd[i * d + j];
                        ga[i * d + j] = scale * (bv * inv_nanb - av * cos_over_na2);
                        gb[i * d + j] = scale * (av * inv_nanb - bv * cos_over_nb2);
                    }
                }
                pa.accumulate_grad(&ga);
                pb.accumulate_grad(&gb);
            })),
        )
    }

    /// Mean squared error `mean((a - b)^2)` -> scalar `[1]`.
    pub fn mse_loss(a: &Self, b: &Self) -> Self {
        assert_eq!(a.shape(), b.shape());
        let ad = a.data();
        let bd = b.data();
        let n = ad.len() as f32;
        let loss: f32 = ad
            .iter()
            .zip(bd.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f32>()
            / n;
        let pa = a.clone();
        let pb = b.clone();
        Self::from_op(
            vec![loss],
            vec![1],
            vec![a.clone(), b.clone()],
            Some(Box::new(move |g| {
                let factor = 2.0 * g[0] / n;
                let ga: Vec<f32> = ad
                    .iter()
                    .zip(bd.iter())
                    .map(|(&x, &y)| factor * (x - y))
                    .collect();
                let gb: Vec<f32> = ga.iter().map(|&v| -v).collect();
                pa.accumulate_grad(&ga);
                pb.accumulate_grad(&gb);
            })),
        )
    }

    /// Sum of all elements -> scalar `[1]`.
    pub fn sum(&self) -> Self {
        let s: f32 = self.data().iter().sum();
        let len = self.numel();
        let pa = self.clone();
        Self::from_op(
            vec![s],
            vec![1],
            vec![self.clone()],
            Some(Box::new(move |g| {
                pa.accumulate_grad(&vec![g[0]; len]);
            })),
        )
    }
}

fn build_topo(node: &Tensor, visited: &mut HashSet<usize>, topo: &mut Vec<Tensor>) {
    let id = node.id();
    if visited.contains(&id) {
        return;
    }
    visited.insert(id);
    let parents = node.inner.borrow().parents.clone();
    for p in &parents {
        build_topo(p, visited, topo);
    }
    topo.push(node.clone());
}

/// Applies RoPE directly on a raw f32 slice `[T, n_heads * head_dim]` (for fast cached inference).
pub fn apply_rope_slice(
    x: &[f32],
    t: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    base: f32,
    pos_scale: f32,
) -> Vec<f32> {
    let width = n_heads * head_dim;
    let half = head_dim / 2;
    let mut out = vec![0.0f32; t * width];
    for i in 0..t {
        let pos = ((pos_offset + i) as f32) * pos_scale;
        for h in 0..n_heads {
            let off = i * width + h * head_dim;
            for k in 0..half {
                let freq = 1.0 / base.powf((2 * k) as f32 / head_dim as f32);
                let angle = pos * freq;
                let (sn, c) = angle.sin_cos();
                let x0 = x[off + 2 * k];
                let x1 = x[off + 2 * k + 1];
                out[off + 2 * k] = x0 * c - x1 * sn;
                out[off + 2 * k + 1] = x0 * sn + x1 * c;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numerical_grad<F: Fn() -> Tensor>(param: &Tensor, f: F, eps: f32) -> Vec<f32> {
        let base = param.data();
        let mut grad = vec![0.0f32; base.len()];
        for i in 0..base.len() {
            let mut plus = base.clone();
            plus[i] += eps;
            param.set_data(plus);
            let lp = f().item();

            let mut minus = base.clone();
            minus[i] -= eps;
            param.set_data(minus);
            let lm = f().item();

            grad[i] = (lp - lm) / (2.0 * eps);
        }
        param.set_data(base);
        grad
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let diff = (x - y).abs();
            assert!(
                diff <= tol,
                "mismatch at idx {i}: analytical={x}, numerical={y}, diff={diff} > {tol}"
            );
        }
    }

    #[test]
    fn grad_check_linear_rmsnorm_silu() {
        let mut rng = Rng::seed_from_u64(42);
        let x = Tensor::randn(vec![3, 4], 0.5, &mut rng, true);
        let w = Tensor::randn(vec![5, 4], 0.5, &mut rng, true);
        let b = Tensor::randn(vec![5], 0.1, &mut rng, true);
        let nw = Tensor::randn(vec![4], 0.5, &mut rng, true);

        let forward = || x.rms_norm(&nw, 1e-5).linear(&w, Some(&b)).silu().sum();
        let loss = forward();
        loss.backward();

        let gx = x.grad();
        let gw = w.grad();
        let gb = b.grad();
        let gnw = nw.grad();

        assert_close(&gx, &numerical_grad(&x, forward, 1e-3), 2e-2);
        assert_close(&gw, &numerical_grad(&w, forward, 1e-3), 2e-2);
        assert_close(&gb, &numerical_grad(&b, forward, 1e-3), 2e-2);
        assert_close(&gnw, &numerical_grad(&nw, forward, 1e-3), 2e-2);
    }

    #[test]
    fn grad_check_rope_and_attention() {
        let mut rng = Rng::seed_from_u64(123);
        let q = Tensor::randn(vec![4, 8], 0.4, &mut rng, true);
        let k = Tensor::randn(vec![4, 4], 0.4, &mut rng, true);
        let v = Tensor::randn(vec![4, 4], 0.4, &mut rng, true);

        let forward = || {
            let qr = q.rope(2, 4, 0, 10000.0, 1.0);
            let kr = k.rope(1, 4, 0, 10000.0, 1.0);
            Tensor::attention(&qr, &kr, &v, 2, 1, 4, MaskMode::Causal).sum()
        };
        let loss = forward();
        loss.backward();
        let (gq, gk, gv) = (q.grad(), k.grad(), v.grad());

        assert_close(&gq, &numerical_grad(&q, forward, 1e-3), 2e-2);
        assert_close(&gk, &numerical_grad(&k, forward, 1e-3), 2e-2);
        assert_close(&gv, &numerical_grad(&v, forward, 1e-3), 2e-2);
    }

    #[test]
    fn grad_check_losses() {
        let mut rng = Rng::seed_from_u64(777);
        let logits = Tensor::randn(vec![3, 6], 0.5, &mut rng, true);
        let teacher = Tensor::randn(vec![3, 6], 0.5, &mut rng, false);
        let targets = vec![1, 4, 2];

        let ce_fwd = || logits.cross_entropy_loss(&targets);
        ce_fwd().backward();
        let gce = logits.grad();
        assert_close(&gce, &numerical_grad(&logits, ce_fwd, 1e-3), 1e-2);

        logits.zero_grad();
        let kl_fwd = || Tensor::kl_divergence_loss(&logits, &teacher, 2.0);
        kl_fwd().backward();
        let gkl = logits.grad();
        assert_close(&gkl, &numerical_grad(&logits, kl_fwd, 1e-3), 1e-2);

        let a = Tensor::randn(vec![3, 5], 0.6, &mut rng, true);
        let b = Tensor::randn(vec![3, 5], 0.6, &mut rng, true);
        let cos_fwd = || Tensor::cosine_distance_loss(&a, &b);
        cos_fwd().backward();
        let (ga, gb) = (a.grad(), b.grad());
        assert_close(&ga, &numerical_grad(&a, cos_fwd, 1e-3), 1e-2);
        assert_close(&gb, &numerical_grad(&b, cos_fwd, 1e-3), 1e-2);
    }
}
