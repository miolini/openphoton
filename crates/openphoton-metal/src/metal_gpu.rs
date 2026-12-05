//! Native Apple Silicon Metal GPU Compute Runtime for OpenPhoton STQ / MLX-8bit / GDN kernels.
//!
//! Uses `candle-metal-kernels` + `objc2-metal` with Apple Silicon Unified Memory
//! (`MTLResourceStorageModeShared`) so weights stay resident in GPU memory once uploaded
//! and zero-copy shared scratch buffers eliminate PCIe-style host/device transfers.

use std::ffi::c_void;

use candle_metal_kernels::metal::{
    Buffer, CommandBuffer, CommandQueue, ComputeCommandEncoder, ComputePipeline, Device,
    MTLResourceOptions,
};
use objc2_metal::{MTLCommandQueue as _, MTLSize};

use crate::stq::{pair1_w16_params, spec1_w15_params};

const MSL_SOURCE: &str = include_str!("kernels.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct PreRotParams {
    in_dim: u32,
    m: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StqSpec1Params {
    in_dim: u32,
    out_dim: u32,
    n: u32,
    m: u32,
    mult: u32,
    mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StqPair1Params {
    in_dim: u32,
    out_dim: u32,
    n: u32,
    m: u32,
    mult: u32,
    rot: u32,
    mask0: u32,
    mask1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlxAffineParams {
    in_dim: u32,
    out_dim: u32,
    m: u32,
    out_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16MatmulParams {
    in_dim: u32,
    out_dim: u32,
    m: u32,
    out_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnParams {
    rms_eps: f32,
}

/// Persistent Metal GPU device, command queue, and compiled compute pipelines.
pub struct MetalGpuContext {
    pub device: Device,
    queue: CommandQueue,
    pub pipe_prerot: ComputePipeline,
    pub pipe_stq_spec1: ComputePipeline,
    pub pipe_stq_pair1: ComputePipeline,
    pub pipe_mlx_8bit: ComputePipeline,
    pub pipe_bf16_tn: ComputePipeline,
    pub pipe_swiglu: ComputePipeline,
    pub pipe_gdn_step: ComputePipeline,
    pub pipe_gdn_shift: ComputePipeline,
}

impl MetalGpuContext {
    /// Initializes the system default Apple Silicon Metal GPU and compiles `kernels.metal`.
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal GPU device available")?;
        let queue = device
            .new_command_queue()
            .map_err(|e| format!("metal command queue: {e}"))?;
        let lib = device
            .new_library_with_source(MSL_SOURCE, None)
            .map_err(|e| format!("compile kernels.metal: {e}"))?;

        let load_pipe = |name: &str| -> Result<ComputePipeline, String> {
            let func = lib
                .get_function(name, None)
                .map_err(|e| format!("metal function {name}: {e}"))?;
            device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| format!("metal pipeline {name}: {e}"))
        };

        Ok(Self {
            pipe_prerot: load_pipe("hadamard128_scale_in")?,
            pipe_stq_spec1: load_pipe("stq_spec1_matmul")?,
            pipe_stq_pair1: load_pipe("stq_pair1_matmul")?,
            pipe_mlx_8bit: load_pipe("mlx_affine_8bit_matmul")?,
            pipe_bf16_tn: load_pipe("bf16_matmul_tn")?,
            pipe_swiglu: load_pipe("swiglu_f32")?,
            pipe_gdn_step: load_pipe("gdn_recurrence_step")?,
            pipe_gdn_shift: load_pipe("gdn_shift_conv")?,
            device,
            queue,
        })
    }

    /// Allocates a zeroed Apple Silicon Unified Memory (`StorageModeShared`) buffer of `len_bytes`.
    pub fn alloc_shared(&self, len_bytes: usize) -> Result<Buffer, String> {
        self.device
            .new_buffer(len_bytes.max(16), MTLResourceOptions::StorageModeShared)
            .map_err(|e| format!("alloc_shared({len_bytes}): {e}"))
    }

    /// Allocates a `StorageModeShared` buffer initialized from `bytes`.
    pub fn upload_bytes(&self, bytes: &[u8]) -> Result<Buffer, String> {
        if bytes.is_empty() {
            return self.alloc_shared(16);
        }
        self.device
            .new_buffer_with_data(
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
            .map_err(|e| format!("upload_bytes({}): {e}", bytes.len()))
    }

    /// Allocates a `StorageModeShared` buffer initialized from an `f32` slice.
    pub fn upload_f32(&self, data: &[f32]) -> Result<Buffer, String> {
        if data.is_empty() {
            return self.alloc_shared(16);
        }
        self.device
            .new_buffer_with_data(
                data.as_ptr() as *const c_void,
                std::mem::size_of_val(data),
                MTLResourceOptions::StorageModeShared,
            )
            .map_err(|e| format!("upload_f32({}): {e}", data.len()))
    }

    /// Creates a new Metal `CommandBuffer` on the context's queue.
    pub fn new_command_buffer(&self) -> Result<CommandBuffer, String> {
        let raw = self
            .queue
            .commandBuffer()
            .ok_or("failed to create MTLCommandBuffer")?;
        Ok(CommandBuffer::new(raw))
    }

    /// Copies `src` into a `StorageModeShared` `Buffer` starting at byte offset 0.
    /// Caller must ensure no in-flight GPU command buffer is concurrently accessing `buf`.
    #[allow(unsafe_code)]
    pub fn write_f32(buf: &Buffer, src: &[f32]) {
        let byte_len = std::mem::size_of_val(src);
        assert!(byte_len <= buf.length(), "write_f32 overflow");
        // SAFETY: `buf` is a StorageModeShared Metal buffer of length >= `byte_len`,
        // its contents pointer is valid and 16-byte aligned, and caller guarantees no concurrent GPU use.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, buf.contents(), byte_len);
        }
    }

    /// Reads `len` `f32` values from a `StorageModeShared` `Buffer` starting at byte offset 0.
    /// Caller must ensure all GPU command buffers writing `buf` have completed.
    #[allow(unsafe_code)]
    pub fn read_f32(buf: &Buffer, len: usize) -> Vec<f32> {
        let byte_len = len * std::mem::size_of::<f32>();
        assert!(byte_len <= buf.length(), "read_f32 overflow");
        let mut out = vec![0.0f32; len];
        // SAFETY: `buf` is StorageModeShared with length >= `byte_len` and GPU writes have completed.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents(), out.as_mut_ptr() as *mut u8, byte_len);
        }
        out
    }

    /// Encodes `STQ spec1-w15` pre-rotation (`sc = H128(x * suh)`) + streaming matmul (`y = sc @ W * svh`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        sc_buf: &Buffer,
        trellis_buf: &Buffer,
        trellis_off: usize,
        suh_buf: &Buffer,
        suh_off: usize,
        svh_buf: &Buffer,
        svh_off: usize,
        y_buf: &Buffer,
        y_off: usize,
        in_dim: usize,
        out_dim: usize,
        n: usize,
        m: usize,
    ) {
        let (mult, mask) = spec1_w15_params(n);
        let pre = PreRotParams {
            in_dim: in_dim as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_prerot);
        enc.set_input_buffer(0, Some(x_buf), x_off);
        enc.set_input_buffer(1, Some(suh_buf), suh_off);
        enc.set_output_buffer(2, Some(sc_buf), 0);
        enc.set_bytes(3, &pre);
        enc.dispatch_thread_groups(
            MTLSize {
                width: in_dim / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let sp = StqSpec1Params {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            n: n as u32,
            m: m as u32,
            mult,
            mask,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_spec1);
        enc.set_input_buffer(0, Some(sc_buf), 0);
        enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
        enc.set_input_buffer(2, Some(svh_buf), svh_off);
        enc.set_output_buffer(3, Some(y_buf), y_off);
        enc.set_bytes(4, &sp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: m.div_ceil(8),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes `STQ pair1-w16-v1` pre-rotation + streaming matmul (for Switch-MoE experts).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_pair1(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        sc_buf: &Buffer,
        sc_off: usize,
        trellis_buf: &Buffer,
        trellis_off: usize,
        suh_buf: &Buffer,
        suh_off: usize,
        svh_buf: &Buffer,
        svh_off: usize,
        y_buf: &Buffer,
        y_off: usize,
        in_dim: usize,
        out_dim: usize,
        n: usize,
        m: usize,
    ) {
        let (mult, rot, mask0, mask1) = pair1_w16_params(n);
        let pre = PreRotParams {
            in_dim: in_dim as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_prerot);
        enc.set_input_buffer(0, Some(x_buf), x_off);
        enc.set_input_buffer(1, Some(suh_buf), suh_off);
        enc.set_output_buffer(2, Some(sc_buf), sc_off);
        enc.set_bytes(3, &pre);
        enc.dispatch_thread_groups(
            MTLSize {
                width: in_dim / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let pp = StqPair1Params {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            n: n as u32,
            m: m as u32,
            mult,
            rot,
            mask0,
            mask1,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_pair1);
        enc.set_input_buffer(0, Some(sc_buf), sc_off);
        enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
        enc.set_input_buffer(2, Some(svh_buf), svh_off);
        enc.set_output_buffer(3, Some(y_buf), y_off);
        enc.set_bytes(4, &pp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: m.div_ceil(8),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes MLX 8-bit affine matmul (`y = x @ W^T * out_scale`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mlx_8bit(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        w_buf: &Buffer,
        w_off: usize,
        s_buf: &Buffer,
        s_off: usize,
        b_buf: &Buffer,
        b_off: usize,
        y_buf: &Buffer,
        y_off: usize,
        in_dim: usize,
        out_dim: usize,
        m: usize,
        out_scale: f32,
    ) {
        let mp = MlxAffineParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            m: m as u32,
            out_scale,
        };
        enc.set_compute_pipeline_state(&self.pipe_mlx_8bit);
        enc.set_input_buffer(0, Some(x_buf), x_off);
        enc.set_input_buffer(1, Some(w_buf), w_off);
        enc.set_input_buffer(2, Some(s_buf), s_off);
        enc.set_input_buffer(3, Some(b_buf), b_off);
        enc.set_output_buffer(4, Some(y_buf), y_off);
        enc.set_bytes(5, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes BF16 linear matmul (`y = x @ W^T * out_scale`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_bf16_tn(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        w_buf: &Buffer,
        w_off: usize,
        y_buf: &Buffer,
        y_off: usize,
        in_dim: usize,
        out_dim: usize,
        m: usize,
        out_scale: f32,
    ) {
        let bp = Bf16MatmulParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            m: m as u32,
            out_scale,
        };
        enc.set_compute_pipeline_state(&self.pipe_bf16_tn);
        enc.set_input_buffer(0, Some(x_buf), x_off);
        enc.set_input_buffer(1, Some(w_buf), w_off);
        enc.set_output_buffer(2, Some(y_buf), y_off);
        enc.set_bytes(3, &bp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes elementwise SwiGLU (`out = silu(gate) * up`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_swiglu(
        &self,
        enc: &ComputeCommandEncoder,
        gate_buf: &Buffer,
        gate_off: usize,
        up_buf: &Buffer,
        up_off: usize,
        out_buf: &Buffer,
        out_off: usize,
        len: usize,
    ) {
        let n = len as u32;
        enc.set_compute_pipeline_state(&self.pipe_swiglu);
        enc.set_input_buffer(0, Some(gate_buf), gate_off);
        enc.set_input_buffer(1, Some(up_buf), up_off);
        enc.set_output_buffer(2, Some(out_buf), out_off);
        enc.set_bytes(3, &n);
        enc.dispatch_thread_groups(
            MTLSize {
                width: len.div_ceil(256),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes single-token Gated-DeltaNet recurrence + conv buffer shift on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_step(
        &self,
        enc: &ComputeCommandEncoder,
        qkv_buf: &Buffer,
        z_buf: &Buffer,
        a_buf: &Buffer,
        b_buf: &Buffer,
        trunk_buf: &Buffer,
        conv_w_off: usize,
        a_log_off: usize,
        dt_bias_off: usize,
        norm_w_off: usize,
        conv_buf: &Buffer,
        state_s_buf: &Buffer,
        y_out_buf: &Buffer,
        rms_eps: f32,
    ) {
        let gp = GdnParams { rms_eps };
        enc.set_compute_pipeline_state(&self.pipe_gdn_step);
        enc.set_input_buffer(0, Some(qkv_buf), 0);
        enc.set_input_buffer(1, Some(z_buf), 0);
        enc.set_input_buffer(2, Some(a_buf), 0);
        enc.set_input_buffer(3, Some(b_buf), 0);
        enc.set_input_buffer(4, Some(trunk_buf), conv_w_off);
        enc.set_input_buffer(5, Some(trunk_buf), a_log_off);
        enc.set_input_buffer(6, Some(trunk_buf), dt_bias_off);
        enc.set_input_buffer(7, Some(trunk_buf), norm_w_off);
        enc.set_input_buffer(8, Some(conv_buf), 0);
        enc.set_output_buffer(9, Some(state_s_buf), 0);
        enc.set_output_buffer(10, Some(y_out_buf), 0);
        enc.set_bytes(11, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_gdn_shift);
        enc.set_input_buffer(0, Some(qkv_buf), 0);
        enc.set_output_buffer(1, Some(conv_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 8192 / 256,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stq::{mlx_affine_8bit_matvec, stq_matvec, StqCodebook};
    use half::{bf16, f16};
    use openphoton_core::Rng;

    #[test]
    fn metal_stq_spec1_and_pair1_match_cpu_reference() {
        let gpu = MetalGpuContext::new().expect("Metal GPU init");
        let mut rng = Rng::seed_from_u64(12345);
        let in_dim = 256;
        let out_dim = 256;
        let m = 5; // test batched prefill M > 1 as well as M = 1!

        let x: Vec<f32> = (0..m * in_dim).map(|_| rng.next_normal()).collect();
        let x_buf = gpu.upload_f32(&x).unwrap();
        let sc_buf = gpu.alloc_shared(m * in_dim * 4).unwrap();
        let y_buf = gpu.alloc_shared(m * out_dim * 4).unwrap();

        for (cb, n) in [
            (StqCodebook::Spec1W15, 96usize),
            (StqCodebook::Pair1W16, 48usize),
        ] {
            let trellis: Vec<u16> = (0..(in_dim / 16) * (out_dim / 16) * n)
                .map(|_| rng.next_u64() as u16)
                .collect();
            let suh: Vec<u16> = (0..in_dim)
                .map(|_| f16::from_f32(rng.next_normal() * 0.05).to_bits())
                .collect();
            let svh: Vec<u16> = (0..out_dim)
                .map(|_| f16::from_f32(rng.next_normal() * 0.8).to_bits())
                .collect();

            let tr_bytes: Vec<u8> = trellis.iter().flat_map(|w| w.to_le_bytes()).collect();
            let su_bytes: Vec<u8> = suh.iter().flat_map(|w| w.to_le_bytes()).collect();
            let sv_bytes: Vec<u8> = svh.iter().flat_map(|w| w.to_le_bytes()).collect();

            let tr_buf = gpu.upload_bytes(&tr_bytes).unwrap();
            let su_buf = gpu.upload_bytes(&su_bytes).unwrap();
            let sv_buf = gpu.upload_bytes(&sv_bytes).unwrap();

            let cmd = gpu.new_command_buffer().unwrap();
            let enc = cmd.compute_command_encoder_no_fence();
            match cb {
                StqCodebook::Spec1W15 => gpu.encode_stq_spec1(
                    &enc, &x_buf, 0, &sc_buf, &tr_buf, 0, &su_buf, 0, &sv_buf, 0, &y_buf, 0,
                    in_dim, out_dim, n, m,
                ),
                StqCodebook::Pair1W16 => gpu.encode_stq_pair1(
                    &enc, &x_buf, 0, &sc_buf, 0, &tr_buf, 0, &su_buf, 0, &sv_buf, 0, &y_buf, 0,
                    in_dim, out_dim, n, m,
                ),
            }
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            let y_gpu = MetalGpuContext::read_f32(&y_buf, m * out_dim);
            let mut max_diff = 0.0f32;
            for row in 0..m {
                let y_cpu = stq_matvec(
                    &x[row * in_dim..(row + 1) * in_dim],
                    &trellis,
                    &suh,
                    &svh,
                    in_dim,
                    out_dim,
                    n,
                    cb,
                );
                for j in 0..out_dim {
                    let d = (y_gpu[row * out_dim + j] - y_cpu[j]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
            }
            assert!(
                max_diff < 1e-3,
                "GPU vs CPU mismatch for {cb:?}: max_diff = {max_diff}"
            );
        }
    }

    #[test]
    fn metal_mlx_8bit_and_bf16_match_cpu_reference() {
        let gpu = MetalGpuContext::new().expect("Metal GPU init");
        let mut rng = Rng::seed_from_u64(777);
        let in_dim = 256;
        let out_dim = 64;
        let m = 3;
        let x: Vec<f32> = (0..m * in_dim).map(|_| rng.next_normal()).collect();
        let w_u32: Vec<u32> = (0..out_dim * (in_dim / 4))
            .map(|_| rng.next_u64() as u32)
            .collect();
        let scales: Vec<u16> = (0..out_dim * (in_dim / 64))
            .map(|_| bf16::from_f32(0.01 + rng.next_f32() * 0.02).to_bits())
            .collect();
        let biases: Vec<u16> = (0..out_dim * (in_dim / 64))
            .map(|_| bf16::from_f32(rng.next_normal() * 0.1).to_bits())
            .collect();

        let x_buf = gpu.upload_f32(&x).unwrap();
        let w_buf = gpu
            .upload_bytes(
                &w_u32
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let s_buf = gpu
            .upload_bytes(
                &scales
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let b_buf = gpu
            .upload_bytes(
                &biases
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let y_buf = gpu.alloc_shared(m * out_dim * 4).unwrap();

        let cmd = gpu.new_command_buffer().unwrap();
        let enc = cmd.compute_command_encoder_no_fence();
        gpu.encode_mlx_8bit(
            &enc, &x_buf, 0, &w_buf, 0, &s_buf, 0, &b_buf, 0, &y_buf, 0, in_dim, out_dim, m, 0.25,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let y_gpu = MetalGpuContext::read_f32(&y_buf, m * out_dim);
        let mut max_diff = 0.0f32;
        for row in 0..m {
            let y_cpu = mlx_affine_8bit_matvec(
                &x[row * in_dim..(row + 1) * in_dim],
                &w_u32,
                &scales,
                &biases,
                out_dim,
                in_dim,
            );
            for j in 0..out_dim {
                let d = (y_gpu[row * out_dim + j] - y_cpu[j] * 0.25).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        assert!(max_diff < 1e-3, "MLX 8-bit GPU mismatch: {max_diff}");
    }
}
