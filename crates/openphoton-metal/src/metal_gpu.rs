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
struct StqSpec1TripleParams {
    in_dim: u32,
    out0: u32,
    out1: u32,
    out2: u32,
    n0: u32,
    n1: u32,
    n2: u32,
    mult0: u32,
    mask0: u32,
    mult1: u32,
    mask1: u32,
    mult2: u32,
    mask2: u32,
    ksplit: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StqSpec1DualParams {
    in_dim: u32,
    out0: u32,
    out1: u32,
    n0: u32,
    n1: u32,
    mult0: u32,
    mask0: u32,
    mult1: u32,
    mask1: u32,
    ksplit: u32,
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
    ksplit: u32,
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
    ksplit: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KSplitFinishMultiParams {
    out0: u32,
    out1: u32,
    out2: u32,
    ks0: u32,
    ks1: u32,
    ks2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KSplitFinishParams {
    out_dim: u32,
    ksplit: u32,
    m: u32,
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

/// GPU-resident per-expert STQ offset & codebook table entry (matches `struct ExpertMeta` in `kernels.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExpertMeta {
    pub gate_tr_off: u64,
    pub gate_suh_off: u64,
    pub gate_svh_off: u64,
    pub gate_n: u32,
    pub gate_mult: u32,
    pub gate_rot: u32,
    pub gate_mask0: u32,
    pub gate_mask1: u32,

    pub up_tr_off: u64,
    pub up_suh_off: u64,
    pub up_svh_off: u64,
    pub up_n: u32,
    pub up_mult: u32,
    pub up_rot: u32,
    pub up_mask0: u32,
    pub up_mask1: u32,

    pub down_tr_off: u64,
    pub down_suh_off: u64,
    pub down_svh_off: u64,
    pub down_n: u32,
    pub down_mult: u32,
    pub down_rot: u32,
    pub down_mask0: u32,
    pub down_mask1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdnSeqParams {
    rms_eps: f32,
    m: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostHadParams {
    out_dim: u32,
    m: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeProjParams {
    in_dim: u32,
    out_dim: u32,
    proj_kind: u32,
    ksplit: u32,
}

/// Active expert descriptor for batched Switch-MoE prefill (matches `struct ActiveExpert` in `kernels.metal`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ActiveExpert {
    pub eid: u32,
    pub slot_start: u32,
    pub cnt: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeBatchParams {
    in_dim: u32,
    out_dim: u32,
    total_slots: u32,
    proj_kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FullAttnParams {
    base_kv: u32,
    m: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FullAttnSplitKParams {
    base_kv: u32,
    m: u32,
    num_splits: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FullAttnDecodeParams {
    kv_len: u32,
    num_splits: u32,
    scale: f32,
}

/// Persistent Metal GPU device, command queue, and compiled compute pipelines.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoopParams {
    m: u32,
    k: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FullAttnPrepParams {
    pos: u32,
    kv_idx: u32,
    eps: f32,
    rope_theta: f32,
    skip_gate: u32,
}

pub struct MetalGpuContext {
    pub device: Device,
    queue: CommandQueue,
    pub pipe_prerot: ComputePipeline,
    pub pipe_prerot_dual: ComputePipeline,
    pub pipe_prerot_triple: ComputePipeline,
    pub pipe_stq_spec1: ComputePipeline,
    pub pipe_stq_spec1_ks: ComputePipeline,
    pub pipe_stq_spec1_lmhead: ComputePipeline,
    pub pipe_stq_spec1_dual: ComputePipeline,
    pub pipe_stq_spec1_triple: ComputePipeline,
    pub pipe_stq_pair1: ComputePipeline,
    pub pipe_stq_finish: ComputePipeline,
    pub pipe_stq_finish_dual: ComputePipeline,
    pub pipe_stq_finish_triple: ComputePipeline,
    pub pipe_stq_finish_hc_write: ComputePipeline,
    pub pipe_stq_sh_gu_finish: ComputePipeline,
    pub pipe_mlx_8bit: ComputePipeline,
    pub pipe_mlx_8bit_2row: ComputePipeline,
    pub pipe_mlx_8bit_gdn_ab: ComputePipeline,
    pub pipe_hc_down_inj: ComputePipeline,
    pub pipe_bf16_tn: ComputePipeline,
    pub pipe_bf16_tn_2row: ComputePipeline,
    pub pipe_bf16_router_shgate: ComputePipeline,
    pub pipe_swiglu: ComputePipeline,
    pub pipe_silu: ComputePipeline,
    pub pipe_gdn_step: ComputePipeline,
    pub pipe_gdn_step_fast: ComputePipeline,
    pub pipe_gdn_post_prerot: ComputePipeline,
    pub pipe_gdn_shift: ComputePipeline,
    pub pipe_hc_norm: ComputePipeline,
    pub pipe_hc_up_mix: ComputePipeline,
    pub pipe_hc_mix: ComputePipeline,
    pub pipe_hc_write: ComputePipeline,
    pub pipe_router_topk8: ComputePipeline,
    pub pipe_moe8_prerot: ComputePipeline,
    pub pipe_moe8_matmul: ComputePipeline,
    pub pipe_moe8_down_ks: ComputePipeline,
    pub pipe_moe8_finish: ComputePipeline,
    pub pipe_moe8_finish_up_swiglu_prerot: ComputePipeline,
    pub pipe_moe8_gu_prerot: ComputePipeline,
    pub pipe_moe8_gu_matmul: ComputePipeline,
    pub pipe_moe8_gu_finish: ComputePipeline,
    pub pipe_moe8_accum: ComputePipeline,
    pub pipe_moe8_finish_down_accum: ComputePipeline,
    pub pipe_stq_spec1_p16: ComputePipeline,
    pub pipe_stq_pair1_p16: ComputePipeline,
    pub pipe_stq_post_had: ComputePipeline,
    pub pipe_stq_up_swiglu_down: ComputePipeline,
    pub pipe_hc_norm_batch: ComputePipeline,
    pub pipe_hc_mix_batch: ComputePipeline,
    pub pipe_hc_write_batch: ComputePipeline,
    pub pipe_gdn_pre_conv: ComputePipeline,
    pub pipe_gdn_seq: ComputePipeline,
    pub pipe_gdn_chunk_prep: ComputePipeline,
    pub pipe_gdn_chunk_rec: ComputePipeline,
    pub pipe_gdn_post_norm: ComputePipeline,
    pub pipe_gdn_shift_batch: ComputePipeline,
    pub pipe_moe_batch_prerot: ComputePipeline,
    pub pipe_moe_batch_p16: ComputePipeline,
    pub pipe_moe_batch_post: ComputePipeline,
    pub pipe_moe_batch_up_swiglu_down: ComputePipeline,
    pub pipe_mlx_8bit_p32: ComputePipeline,
    pub pipe_full_attn_prefill: ComputePipeline,
    pub pipe_full_attn_prefill_splitk: ComputePipeline,
    pub pipe_full_attn_prefill_splitk_red: ComputePipeline,
    pub pipe_full_attn_dec_split: ComputePipeline,
    pub pipe_full_attn_dec_red: ComputePipeline,
    pub pipe_full_attn_dec_red_prerot: ComputePipeline,
    pub pipe_moe_batch_scatter: ComputePipeline,
    pub pipe_argmax_s1: ComputePipeline,
    pub pipe_argmax_s2: ComputePipeline,
    pub pipe_copy_f32: ComputePipeline,
    pub pipe_loop_entry_norm: ComputePipeline,
    pub pipe_loop_mixer_norm: ComputePipeline,
    pub pipe_bf16_nn_r128: ComputePipeline,
    pub pipe_bf16_nn_out8192: ComputePipeline,
    pub pipe_loop_entry_blend: ComputePipeline,
    pub pipe_loop_mixer_blend: ComputePipeline,
    pub pipe_full_attn_prep: ComputePipeline,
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
            pipe_prerot_dual: load_pipe("hadamard128_scale_in_dual")?,
            pipe_prerot_triple: load_pipe("hadamard128_scale_in_triple")?,
            pipe_stq_spec1: load_pipe("stq_spec1_matmul")?,
            pipe_stq_spec1_ks: load_pipe("stq_spec1_matmul_ks")?,
            pipe_stq_spec1_lmhead: load_pipe("stq_spec1_lmhead_m1")?,
            pipe_stq_spec1_dual: load_pipe("stq_spec1_matmul_dual")?,
            pipe_stq_spec1_triple: load_pipe("stq_spec1_matmul_triple")?,
            pipe_stq_pair1: load_pipe("stq_pair1_matmul")?,
            pipe_stq_finish: load_pipe("stq_finish_ksplit")?,
            pipe_stq_finish_dual: load_pipe("stq_finish_ksplit_dual")?,
            pipe_stq_finish_triple: load_pipe("stq_finish_ksplit_triple")?,
            pipe_stq_finish_hc_write: load_pipe("stq_finish_hc_write")?,
            pipe_stq_sh_gu_finish: load_pipe("stq_sh_gu_finish_swiglu_prerot")?,
            pipe_mlx_8bit: load_pipe("mlx_affine_8bit_matmul")?,
            pipe_mlx_8bit_2row: load_pipe("mlx_affine_8bit_m1_2row")?,
            pipe_mlx_8bit_gdn_ab: load_pipe("mlx_8bit_gdn_ab_m1")?,
            pipe_hc_down_inj: load_pipe("hc_down_and_inj_m1")?,
            pipe_bf16_tn: load_pipe("bf16_matmul_tn")?,
            pipe_bf16_tn_2row: load_pipe("bf16_matmul_tn_m1_2row")?,
            pipe_bf16_router_shgate: load_pipe("bf16_router_and_shgate_m1")?,
            pipe_swiglu: load_pipe("swiglu_f32")?,
            pipe_silu: load_pipe("silu_inplace_f32")?,
            pipe_gdn_step: load_pipe("gdn_recurrence_step")?,
            pipe_gdn_step_fast: load_pipe("gdn_recurrence_step_fast")?,
            pipe_gdn_post_prerot: load_pipe("gdn_post_norm_gate_prerot")?,
            pipe_gdn_shift: load_pipe("gdn_shift_conv")?,
            pipe_hc_norm: load_pipe("hc_group_norm_f32")?,
            pipe_hc_up_mix: load_pipe("hc_up_mix_f32")?,
            pipe_hc_mix: load_pipe("hc_mix_and_inj_f32")?,
            pipe_hc_write: load_pipe("hc_write_f32")?,
            pipe_router_topk8: load_pipe("router_topk8_softmax")?,
            pipe_moe8_prerot: load_pipe("moe8_prerot")?,
            pipe_moe8_matmul: load_pipe("moe8_pair1_matmul")?,
            pipe_moe8_down_ks: load_pipe("moe8_down_matmul_ks")?,
            pipe_moe8_finish: load_pipe("moe8_finish_ksplit")?,
            pipe_moe8_finish_up_swiglu_prerot: load_pipe("moe8_finish_up_swiglu_prerot")?,
            pipe_moe8_gu_prerot: load_pipe("moe8_gate_up_prerot")?,
            pipe_moe8_gu_matmul: load_pipe("moe8_gate_up_matmul")?,
            pipe_moe8_gu_finish: load_pipe("moe8_finish_gate_up_swiglu_prerot")?,
            pipe_moe8_accum: load_pipe("moe8_accum_and_hc_write")?,
            pipe_moe8_finish_down_accum: load_pipe("moe8_finish_down_accum_hc_write")?,
            pipe_stq_spec1_p16: load_pipe("stq_spec1_prefill16")?,
            pipe_stq_pair1_p16: load_pipe("stq_pair1_prefill16")?,
            pipe_stq_post_had: load_pipe("stq_post_hadamard128")?,
            pipe_stq_up_swiglu_down: load_pipe("stq_up_post_swiglu_down_prerot")?,
            pipe_hc_norm_batch: load_pipe("hc_group_norm_batch")?,
            pipe_hc_mix_batch: load_pipe("hc_mix_and_inj_batch")?,
            pipe_hc_write_batch: load_pipe("hc_write_batch")?,
            pipe_gdn_pre_conv: load_pipe("gdn_pre_conv_norm_batch")?,
            pipe_gdn_seq: load_pipe("gdn_recurrence_seq")?,
            pipe_gdn_chunk_prep: load_pipe("gdn_chunk_prepare")?,
            pipe_gdn_chunk_rec: load_pipe("gdn_chunk_recurrence")?,
            pipe_gdn_post_norm: load_pipe("gdn_post_norm_gate_batch")?,
            pipe_gdn_shift_batch: load_pipe("gdn_shift_conv_batch")?,
            pipe_moe_batch_prerot: load_pipe("moe_batch_prerot")?,
            pipe_moe_batch_p16: load_pipe("moe_batch_pair1_p16")?,
            pipe_moe_batch_post: load_pipe("moe_batch_post_had")?,
            pipe_moe_batch_up_swiglu_down: load_pipe("moe_batch_up_post_swiglu_down_prerot")?,
            pipe_mlx_8bit_p32: load_pipe("mlx_affine_8bit_prefill32")?,
            pipe_full_attn_prefill: load_pipe("full_attn_prefill_gpu")?,
            pipe_full_attn_prefill_splitk: load_pipe("full_attn_prefill_splitk")?,
            pipe_full_attn_prefill_splitk_red: load_pipe("full_attn_prefill_splitk_reduce")?,
            pipe_full_attn_dec_split: load_pipe("full_attn_decode_gqa_splitk")?,
            pipe_full_attn_dec_red: load_pipe("full_attn_decode_gqa_reduce")?,
            pipe_full_attn_dec_red_prerot: load_pipe("full_attn_decode_gqa_reduce_prerot")?,
            pipe_moe_batch_scatter: load_pipe("moe_batch_scatter_hc_write")?,
            pipe_argmax_s1: load_pipe("argmax_stage1")?,
            pipe_argmax_s2: load_pipe("argmax_stage2")?,
            pipe_copy_f32: load_pipe("copy_f32_buf")?,
            pipe_loop_entry_norm: load_pipe("loop_entry_norm_cat")?,
            pipe_loop_mixer_norm: load_pipe("loop_mixer_norm")?,
            pipe_bf16_nn_r128: load_pipe("bf16_nn_rank128")?,
            pipe_bf16_nn_out8192: load_pipe("bf16_nn_out8192")?,
            pipe_loop_entry_blend: load_pipe("loop_entry_blend")?,
            pipe_loop_mixer_blend: load_pipe("loop_mixer_blend")?,
            pipe_full_attn_prep: load_pipe("full_attn_qkv_rope_append")?,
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

    /// Allocates a `StorageModeShared` buffer initialized from any `Copy` slice (e.g., `&[ExpertMeta]`).
    pub fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<Buffer, String> {
        let len = std::mem::size_of_val(data);
        if len == 0 {
            return self.alloc_shared(16);
        }
        self.device
            .new_buffer_with_data(
                data.as_ptr() as *const c_void,
                len,
                MTLResourceOptions::StorageModeShared,
            )
            .map_err(|e| format!("upload_slice({len}): {e}"))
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
    pub fn write_slice<T: Copy>(buf: &Buffer, src: &[T]) {
        let byte_len = std::mem::size_of_val(src);
        assert!(byte_len <= buf.length(), "write_slice overflow");
        if byte_len == 0 {
            return;
        }
        // SAFETY: `buf` is a StorageModeShared Metal buffer of length >= `byte_len`,
        // its contents pointer is valid and 16-byte aligned, and caller guarantees no concurrent GPU use.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, buf.contents(), byte_len);
        }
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

    /// Copies `src` into a `StorageModeShared` `Buffer` starting at `f32_offset` floats.
    /// Caller must ensure no in-flight GPU command buffer is concurrently accessing `buf`.
    #[allow(unsafe_code)]
    pub fn write_f32_at(buf: &Buffer, f32_offset: usize, src: &[f32]) {
        if src.is_empty() {
            return;
        }
        let byte_off = f32_offset * std::mem::size_of::<f32>();
        let byte_len = std::mem::size_of_val(src);
        assert!(byte_off + byte_len <= buf.length(), "write_f32_at overflow");
        // SAFETY: `buf` is a StorageModeShared Metal buffer of length >= `byte_off + byte_len`,
        // its contents pointer is valid, and caller guarantees no concurrent GPU use.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr() as *const u8,
                buf.contents().add(byte_off),
                byte_len,
            );
        }
    }

    /// Loads a file directly into a `StorageModeShared` Metal buffer with zero duplicate host copy.
    #[allow(unsafe_code)]
    pub fn load_file_shared(&self, path: &std::path::Path) -> Result<(Buffer, usize), String> {
        use std::io::Read;
        let mut f =
            std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        let buf = self.alloc_shared(len)?;
        // SAFETY: `buf` is freshly allocated StorageModeShared with length >= `len`,
        // not yet referenced by any GPU command buffer, so exclusive mutable slice access is sound.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.contents(), len) };
        f.read_exact(dst)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        Ok((buf, len))
    }

    /// Returns a read-only byte slice view of a `StorageModeShared` Metal buffer.
    /// Caller must ensure no GPU command buffer is concurrently writing to `buf`.
    #[allow(unsafe_code)]
    pub fn buffer_bytes(buf: &Buffer, len: usize) -> &[u8] {
        assert!(len <= buf.length(), "buffer_bytes overflow");
        // SAFETY: `buf` is StorageModeShared with length >= `len` and no concurrent GPU writes.
        unsafe { std::slice::from_raw_parts(buf.contents(), len) }
    }

    /// Zeroes the first `len_bytes` of a `StorageModeShared` buffer.
    #[allow(unsafe_code)]
    pub fn zero_bytes(buf: &Buffer, len_bytes: usize) {
        assert!(len_bytes <= buf.length(), "zero_bytes overflow");
        // SAFETY: `buf` is StorageModeShared with length >= `len_bytes` and no concurrent GPU use.
        unsafe {
            std::ptr::write_bytes(buf.contents(), 0, len_bytes);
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

    /// Zero-copy `&[f32]` view into a `StorageModeShared` `Buffer` (eliminates 1 MB `logits` copy/alloc!).
    /// Caller must ensure all GPU command buffers writing `buf` have completed before reading.
    #[allow(unsafe_code)]
    pub fn buffer_f32_slice(buf: &Buffer, len: usize) -> &[f32] {
        let byte_len = len * std::mem::size_of::<f32>();
        assert!(byte_len <= buf.length(), "buffer_f32_slice overflow");
        // SAFETY: Metal `StorageModeShared` allocations are page-aligned (>= 4-byte aligned for `f32`),
        // length >= `byte_len`, and all prior GPU writes have completed via `wait_until_completed()`.
        unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, len) }
    }

    /// Scoped zero-copy `&mut [f32]` access into a `StorageModeShared` `Buffer` (eliminates per-token embed allocs!).
    /// Caller must ensure no GPU command buffer is concurrently accessing `buf`.
    #[allow(unsafe_code)]
    pub fn with_buffer_f32_slice_mut<R>(
        buf: &Buffer,
        len: usize,
        f: impl FnOnce(&mut [f32]) -> R,
    ) -> R {
        let byte_len = len * std::mem::size_of::<f32>();
        assert!(
            byte_len <= buf.length(),
            "with_buffer_f32_slice_mut overflow"
        );
        // SAFETY: Metal `StorageModeShared` allocations are page-aligned (>= 4-byte aligned for `f32`),
        // length >= `byte_len`, and caller holds exclusive CPU access while GPU is idle on `buf`.
        let slice = unsafe { std::slice::from_raw_parts_mut(buf.contents() as *mut f32, len) };
        f(slice)
    }

    /// Reads the first `u32` scalar from a `StorageModeShared` `Buffer` (zero heap allocation!).
    /// Caller must ensure all GPU command buffers writing `buf` have completed.
    #[allow(unsafe_code)]
    pub fn read_u32_first(buf: &Buffer) -> u32 {
        assert!(buf.length() >= 4, "read_u32_first overflow");
        let mut out = 0u32;
        // SAFETY: `buf` is StorageModeShared with length >= 4 and GPU writes have completed.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents(), (&mut out as *mut u32) as *mut u8, 4);
        }
        out
    }

    /// Converts `src` (`f32`) to IEEE-754 `f16` and writes at `f16_offset` elements into `buf`.
    #[allow(unsafe_code)]
    pub fn write_f16_from_f32_at(buf: &Buffer, f16_offset: usize, src: &[f32]) {
        let byte_off = f16_offset * std::mem::size_of::<u16>();
        let byte_len = src.len() * std::mem::size_of::<u16>();
        assert!(byte_off + byte_len <= buf.length(), "write_f16_at overflow");
        // SAFETY: `buf` is StorageModeShared with length >= `byte_off + byte_len` and no concurrent GPU writes.
        unsafe {
            let dst = (buf.contents().add(byte_off)) as *mut u16;
            for (i, &v) in src.iter().enumerate() {
                dst.add(i).write(half::f16::from_f32(v).to_bits());
            }
        }
    }

    /// Writes raw `i8` bytes starting at `i8_offset` into a shared Metal buffer (zero conversion!).
    #[allow(unsafe_code)]
    pub fn write_i8_at(buf: &Buffer, i8_offset: usize, src: &[i8]) {
        let byte_len = src.len();
        assert!(i8_offset + byte_len <= buf.length(), "write_i8_at overflow");
        // SAFETY: `buf` is StorageModeShared with length >= `i8_offset + byte_len` and no concurrent GPU writes.
        unsafe {
            let dst = buf.contents().add(i8_offset) as *mut i8;
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, byte_len);
        }
    }

    /// Reads raw `i8` bytes starting at `i8_offset` from a shared Metal buffer into `dst`.
    #[allow(unsafe_code)]
    pub fn read_i8_into(buf: &Buffer, i8_offset: usize, dst: &mut [i8]) {
        let byte_len = dst.len();
        assert!(
            i8_offset + byte_len <= buf.length(),
            "read_i8_into overflow"
        );
        // SAFETY: `buf` is StorageModeShared with length >= `i8_offset + byte_len` and no concurrent GPU writes.
        unsafe {
            let src = buf.contents().add(i8_offset) as *const i8;
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), byte_len);
        }
    }

    /// Writes `f32` values starting at `f32_offset` into a shared Metal buffer.
    #[allow(unsafe_code)]
    pub fn write_f32_at_elem(buf: &Buffer, f32_offset: usize, src: &[f32]) {
        let byte_off = f32_offset * std::mem::size_of::<f32>();
        let byte_len = std::mem::size_of_val(src);
        assert!(
            byte_off + byte_len <= buf.length(),
            "write_f32_at_elem overflow"
        );
        // SAFETY: `buf` is StorageModeShared with length >= `byte_off + byte_len` and no concurrent GPU writes.
        unsafe {
            let dst = buf.contents().add(byte_off) as *mut f32;
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
    }

    /// Reads `f32` values starting at `f32_offset` from a shared Metal buffer into `dst`.
    #[allow(unsafe_code)]
    pub fn read_f32_into_at(buf: &Buffer, f32_offset: usize, dst: &mut [f32]) {
        let byte_off = f32_offset * std::mem::size_of::<f32>();
        let byte_len = std::mem::size_of_val(dst);
        assert!(
            byte_off + byte_len <= buf.length(),
            "read_f32_into_at overflow"
        );
        // SAFETY: `buf` is StorageModeShared with length >= `byte_off + byte_len` and no concurrent GPU writes.
        unsafe {
            let src = buf.contents().add(byte_off) as *const f32;
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
    }

    /// Quantizes `[n_toks, 2, 256]` f32 KV rows into TileKV Engine-Native INT8 (`i8` + 1 `f16` scale
    /// per 32-dim group = 16 `f16` scales/token) and writes directly into `(kv_buf, scale_buf)`.
    #[allow(unsafe_code)]
    pub fn write_kv_i8_from_f32_at(
        kv_buf: &Buffer,
        scale_buf: &Buffer,
        tok_offset: usize,
        src: &[f32],
    ) {
        let n_toks = src.len() / 512;
        debug_assert_eq!(src.len(), n_toks * 512);
        let kv_byte_off = tok_offset * 512;
        let sc_byte_off = tok_offset * 16 * 2;
        assert!(kv_byte_off + n_toks * 512 <= kv_buf.length());
        assert!(sc_byte_off + n_toks * 32 <= scale_buf.length());
        // SAFETY: `kv_buf` and `scale_buf` are StorageModeShared with sufficient bounds and no concurrent GPU writes.
        unsafe {
            let kv_dst = kv_buf.contents().add(kv_byte_off) as *mut i8;
            let sc_dst = scale_buf.contents().add(sc_byte_off) as *mut u16;
            for t in 0..n_toks {
                for g in 0..16 {
                    let s_off = t * 512 + g * 32;
                    let slice = &src[s_off..s_off + 32];
                    let mut amax = 0.0f32;
                    for &v in slice {
                        let a = v.abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let sc_f16 = half::f16::from_f32(amax.max(1e-6) / 127.0);
                    let sc = sc_f16.to_f32().max(1e-6);
                    let inv = 1.0 / sc;
                    sc_dst.add(t * 16 + g).write(sc_f16.to_bits());
                    let row_dst = kv_dst.add(s_off);
                    for (j, &v) in slice.iter().enumerate() {
                        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        row_dst.add(j).write(q);
                    }
                }
            }
        }
    }

    /// Reads `n_toks` (`n_toks * 512` elements) from TileKV Engine-Native INT8 GPU buffers
    /// at token index `tok_idx` and dequantizes into `dst`.
    #[allow(unsafe_code)]
    pub fn read_kv_f32_from_i8_into(
        kv_buf: &Buffer,
        scale_buf: &Buffer,
        tok_idx: usize,
        dst: &mut [f32],
    ) {
        let n_toks = dst.len() / 512;
        debug_assert_eq!(dst.len(), n_toks * 512);
        let kv_byte_off = tok_idx * 512;
        let sc_byte_off = tok_idx * 16 * 2;
        assert!(kv_byte_off + n_toks * 512 <= kv_buf.length());
        assert!(sc_byte_off + n_toks * 32 <= scale_buf.length());
        // SAFETY: `kv_buf` and `scale_buf` are StorageModeShared with sufficient bounds and no concurrent GPU writes.
        unsafe {
            let kv_src = kv_buf.contents().add(kv_byte_off) as *const i8;
            let sc_src = scale_buf.contents().add(sc_byte_off) as *const u16;
            for t in 0..n_toks {
                for g in 0..16 {
                    let sc = half::f16::from_bits(sc_src.add(t * 16 + g).read()).to_f32();
                    let off = t * 512 + g * 32;
                    let row_src = kv_src.add(off);
                    for j in 0..32 {
                        dst[off + j] = (row_src.add(j).read() as f32) * sc;
                    }
                }
            }
        }
    }

    /// Reads `len` IEEE-754 `f16` elements starting at `f16_offset` from `buf` and converts to `Vec<f32>`.
    #[allow(unsafe_code)]
    pub fn read_f32_from_f16_at(buf: &Buffer, f16_offset: usize, len: usize) -> Vec<f32> {
        let byte_off = f16_offset * std::mem::size_of::<u16>();
        let byte_len = len * std::mem::size_of::<u16>();
        assert!(byte_off + byte_len <= buf.length(), "read_f16_at overflow");
        let mut out = Vec::with_capacity(len);
        // SAFETY: `buf` is StorageModeShared with length >= `byte_off + byte_len` and GPU writes have completed.
        unsafe {
            let src = (buf.contents().add(byte_off)) as *const u16;
            for i in 0..len {
                out.push(half::f16::from_bits(src.add(i).read()).to_f32());
            }
        }
        out
    }

    /// Zero-allocation FP16->FP32 read from a `StorageModeShared` `Buffer` directly into `dst`.
    #[allow(unsafe_code)]
    pub fn read_f32_from_f16_into(buf: &Buffer, f16_offset: usize, dst: &mut [f32]) {
        let len = dst.len();
        let byte_off = f16_offset * std::mem::size_of::<u16>();
        let byte_len = len * std::mem::size_of::<u16>();
        assert!(
            byte_off + byte_len <= buf.length(),
            "read_f16_into overflow"
        );
        // SAFETY: `buf` is StorageModeShared with length >= `byte_off + byte_len` and GPU writes have completed.
        unsafe {
            let src = std::slice::from_raw_parts(buf.contents().add(byte_off) as *const u16, len);
            for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                *d = half::f16::from_bits(bits).to_f32();
            }
        }
    }

    /// Copies `byte_len` raw bytes from `src` to `dst` (`StorageModeShared`, offset 0).
    #[allow(unsafe_code)]
    pub fn copy_bytes(dst: &Buffer, src: &Buffer, byte_len: usize) {
        assert!(byte_len <= dst.length() && byte_len <= src.length());
        // SAFETY: Both buffers are StorageModeShared with length >= `byte_len` and no concurrent GPU access.
        unsafe {
            std::ptr::copy_nonoverlapping(src.contents(), dst.contents(), byte_len);
        }
    }

    /// Reads `len` `f32` values from a `StorageModeShared` `Buffer` starting at `f32_offset` floats.
    #[allow(unsafe_code)]
    pub fn read_f32_at(buf: &Buffer, f32_offset: usize, len: usize) -> Vec<f32> {
        let byte_off = f32_offset * std::mem::size_of::<f32>();
        let byte_len = len * std::mem::size_of::<f32>();
        assert!(byte_off + byte_len <= buf.length(), "read_f32_at overflow");
        let mut out = vec![0.0f32; len];
        // SAFETY: `buf` is StorageModeShared with length >= `byte_off + byte_len` and no concurrent GPU writes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.contents().add(byte_off),
                out.as_mut_ptr() as *mut u8,
                byte_len,
            );
        }
        out
    }

    /// Reads `len` `u32` values from a `StorageModeShared` `Buffer` starting at byte offset 0.
    #[allow(unsafe_code)]
    pub fn read_u32_vec(buf: &Buffer, len: usize) -> Vec<u32> {
        let byte_len = len * std::mem::size_of::<u32>();
        assert!(byte_len <= buf.length(), "read_u32_vec overflow");
        let mut out = vec![0u32; len];
        // SAFETY: `buf` is StorageModeShared with length >= `byte_len` and GPU writes have completed.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents(), out.as_mut_ptr() as *mut u8, byte_len);
        }
        out
    }

    /// Chooses an optimal K-split factor for Apple Silicon GPU core saturation.
    #[inline]
    fn choose_ksplit(in_dim: usize, out_dim: usize, m: usize, has_partials: bool) -> usize {
        if !has_partials || m > 2 || out_dim >= 32_768 {
            return 1;
        }
        let it = in_dim / 16;
        let want = if out_dim <= 2048 {
            16
        } else if out_dim <= 8192 {
            // out_dim=4096/8192 has 32/64 output blocks (192 TGs in dual qkv+z at ksplit=2 -> 10.1 TGs/core):
            // cuts qkv/z/q partial-sum DRAM traffic in HALF again (-15.4 MB/tok)!
            2
        } else {
            1
        };
        want.min(it.max(1))
    }

    /// Wave-split helpers for concurrent multi-projection STQ `spec1-w15` execution (`MTLDispatchType::Concurrent`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_prerot_only(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        suh_buf: &Buffer,
        suh_off: usize,
        sc_buf: &Buffer,
        in_dim: usize,
        m: usize,
    ) {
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
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_prerot_dual(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        suh_buf: &Buffer,
        suh0_off: usize,
        suh1_off: usize,
        sc0_buf: &Buffer,
        sc1_buf: &Buffer,
        in_dim: usize,
    ) {
        enc.set_compute_pipeline_state(&self.pipe_prerot_dual);
        enc.set_input_buffer(0, Some(x_buf), x_off);
        enc.set_input_buffer(1, Some(suh_buf), suh0_off);
        enc.set_input_buffer(2, Some(suh_buf), suh1_off);
        enc.set_output_buffer(3, Some(sc0_buf), 0);
        enc.set_output_buffer(4, Some(sc1_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: in_dim / 128,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_prerot_triple(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        suh_buf: &Buffer,
        suh0_off: usize,
        suh1_off: usize,
        suh2_off: usize,
        sc0_buf: &Buffer,
        sc1_buf: &Buffer,
        sc2_buf: &Buffer,
        in_dim: usize,
    ) {
        enc.set_compute_pipeline_state(&self.pipe_prerot_triple);
        enc.set_input_buffer(0, Some(x_buf), x_off);
        enc.set_input_buffer(1, Some(suh_buf), suh0_off);
        enc.set_input_buffer(2, Some(suh_buf), suh1_off);
        enc.set_input_buffer(3, Some(suh_buf), suh2_off);
        enc.set_output_buffer(4, Some(sc0_buf), 0);
        enc.set_output_buffer(5, Some(sc1_buf), 0);
        enc.set_output_buffer(6, Some(sc2_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: in_dim / 128,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_matmul_triple(
        &self,
        enc: &ComputeCommandEncoder,
        sc0_buf: &Buffer,
        trellis_buf: &Buffer,
        tr0_off: usize,
        p0_buf: &Buffer,
        out0: usize,
        n0: usize,
        sc1_buf: &Buffer,
        tr1_off: usize,
        p1_buf: &Buffer,
        out1: usize,
        n1: usize,
        sc2_buf: &Buffer,
        tr2_off: usize,
        p2_buf: &Buffer,
        out2: usize,
        n2: usize,
        in_dim: usize,
    ) -> usize {
        let (mult0, mask0) = spec1_w15_params(n0);
        let (mult1, mask1) = spec1_w15_params(n1);
        let (mult2, mask2) = spec1_w15_params(n2);
        let ksplit = Self::choose_ksplit(in_dim, out0.max(out1).max(out2), 1, true).max(2);
        let tp = StqSpec1TripleParams {
            in_dim: in_dim as u32,
            out0: out0 as u32,
            out1: out1 as u32,
            out2: out2 as u32,
            n0: n0 as u32,
            n1: n1 as u32,
            n2: n2 as u32,
            mult0,
            mask0,
            mult1,
            mask1,
            mult2,
            mask2,
            ksplit: ksplit as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_spec1_triple);
        enc.set_input_buffer(0, Some(sc0_buf), 0);
        enc.set_input_buffer(1, Some(trellis_buf), tr0_off);
        enc.set_output_buffer(2, Some(p0_buf), 0);
        enc.set_input_buffer(3, Some(sc1_buf), 0);
        enc.set_input_buffer(4, Some(trellis_buf), tr1_off);
        enc.set_output_buffer(5, Some(p1_buf), 0);
        enc.set_input_buffer(6, Some(sc2_buf), 0);
        enc.set_input_buffer(7, Some(trellis_buf), tr2_off);
        enc.set_output_buffer(8, Some(p2_buf), 0);
        enc.set_bytes(9, &tp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: (out0 + out1 + out2) / 128,
                height: ksplit,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        ksplit
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_matmul_dual(
        &self,
        enc: &ComputeCommandEncoder,
        sc0_buf: &Buffer,
        trellis_buf: &Buffer,
        tr0_off: usize,
        p0_buf: &Buffer,
        out0: usize,
        n0: usize,
        sc1_buf: &Buffer,
        tr1_off: usize,
        p1_buf: &Buffer,
        out1: usize,
        n1: usize,
        in_dim: usize,
        ksplit_override: Option<usize>,
    ) -> usize {
        let (mult0, mask0) = spec1_w15_params(n0);
        let (mult1, mask1) = spec1_w15_params(n1);
        let ksplit = ksplit_override
            .unwrap_or_else(|| Self::choose_ksplit(in_dim, out0.max(out1), 1, true))
            .max(2);
        let dp = StqSpec1DualParams {
            in_dim: in_dim as u32,
            out0: out0 as u32,
            out1: out1 as u32,
            n0: n0 as u32,
            n1: n1 as u32,
            mult0,
            mask0,
            mult1,
            mask1,
            ksplit: ksplit as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_spec1_dual);
        enc.set_input_buffer(0, Some(sc0_buf), 0);
        enc.set_input_buffer(1, Some(trellis_buf), tr0_off);
        enc.set_output_buffer(2, Some(p0_buf), 0);
        enc.set_input_buffer(3, Some(sc1_buf), 0);
        enc.set_input_buffer(4, Some(trellis_buf), tr1_off);
        enc.set_output_buffer(5, Some(p1_buf), 0);
        enc.set_bytes(6, &dp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: (out0 + out1) / 128,
                height: ksplit,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        ksplit
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_matmul_only(
        &self,
        enc: &ComputeCommandEncoder,
        sc_buf: &Buffer,
        trellis_buf: &Buffer,
        trellis_off: usize,
        svh_buf: &Buffer,
        svh_off: usize,
        y_buf: &Buffer,
        y_off: usize,
        partials_buf: Option<(&Buffer, usize)>,
        in_dim: usize,
        out_dim: usize,
        n: usize,
        m: usize,
    ) -> usize {
        let (mult, mask) = spec1_w15_params(n);
        let ksplit = Self::choose_ksplit(in_dim, out_dim, m, partials_buf.is_some());
        let sp = StqSpec1Params {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            n: n as u32,
            m: m as u32,
            mult,
            mask,
            ksplit: ksplit as u32,
        };
        if ksplit == 1 {
            enc.set_compute_pipeline_state(&self.pipe_stq_spec1);
            enc.set_input_buffer(0, Some(sc_buf), 0);
            enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
            enc.set_input_buffer(2, Some(svh_buf), svh_off);
            enc.set_output_buffer(3, Some(y_buf), y_off);
            enc.set_bytes(4, &sp);
        } else {
            let (pbuf, poff) = partials_buf.unwrap();
            enc.set_compute_pipeline_state(&self.pipe_stq_spec1_ks);
            enc.set_input_buffer(0, Some(sc_buf), 0);
            enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
            enc.set_output_buffer(2, Some(pbuf), poff);
            enc.set_bytes(3, &sp);
        }
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: ksplit,
                depth: m,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        ksplit
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_finish_dual(
        &self,
        enc: &ComputeCommandEncoder,
        p0_buf: &Buffer,
        svh_buf: &Buffer,
        svh0_off: usize,
        y0_buf: &Buffer,
        out0: usize,
        ks0: usize,
        p1_buf: &Buffer,
        svh1_off: usize,
        y1_buf: &Buffer,
        out1: usize,
        ks1: usize,
    ) {
        if ks0 <= 1 && ks1 <= 1 {
            return;
        }
        let mp = KSplitFinishMultiParams {
            out0: out0 as u32,
            out1: out1 as u32,
            out2: 0,
            ks0: ks0 as u32,
            ks1: ks1 as u32,
            ks2: 0,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_finish_dual);
        enc.set_input_buffer(0, Some(p0_buf), 0);
        enc.set_input_buffer(1, Some(svh_buf), svh0_off);
        enc.set_output_buffer(2, Some(y0_buf), 0);
        enc.set_input_buffer(3, Some(p1_buf), 0);
        enc.set_input_buffer(4, Some(svh_buf), svh1_off);
        enc.set_output_buffer(5, Some(y1_buf), 0);
        enc.set_bytes(6, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: (out0 + out1) / 128,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_finish_triple(
        &self,
        enc: &ComputeCommandEncoder,
        p0_buf: &Buffer,
        svh_buf: &Buffer,
        svh0_off: usize,
        y0_buf: &Buffer,
        out0: usize,
        ks0: usize,
        p1_buf: &Buffer,
        svh1_off: usize,
        y1_buf: &Buffer,
        out1: usize,
        ks1: usize,
        p2_buf: &Buffer,
        svh2_off: usize,
        y2_buf: &Buffer,
        out2: usize,
        ks2: usize,
    ) {
        if ks0 <= 1 && ks1 <= 1 && ks2 <= 1 {
            return;
        }
        let mp = KSplitFinishMultiParams {
            out0: out0 as u32,
            out1: out1 as u32,
            out2: out2 as u32,
            ks0: ks0 as u32,
            ks1: ks1 as u32,
            ks2: ks2 as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_finish_triple);
        enc.set_input_buffer(0, Some(p0_buf), 0);
        enc.set_input_buffer(1, Some(svh_buf), svh0_off);
        enc.set_output_buffer(2, Some(y0_buf), 0);
        enc.set_input_buffer(3, Some(p1_buf), 0);
        enc.set_input_buffer(4, Some(svh_buf), svh1_off);
        enc.set_output_buffer(5, Some(y1_buf), 0);
        enc.set_input_buffer(6, Some(p2_buf), 0);
        enc.set_input_buffer(7, Some(svh_buf), svh2_off);
        enc.set_output_buffer(8, Some(y2_buf), 0);
        enc.set_bytes(9, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: (out0 + out1 + out2) / 128,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_finish_only(
        &self,
        enc: &ComputeCommandEncoder,
        partials_buf: &Buffer,
        partials_off: usize,
        svh_buf: &Buffer,
        svh_off: usize,
        y_buf: &Buffer,
        y_off: usize,
        out_dim: usize,
        ksplit: usize,
        m: usize,
    ) {
        if ksplit <= 1 {
            return;
        }
        let fp = KSplitFinishParams {
            out_dim: out_dim as u32,
            ksplit: ksplit as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_finish);
        enc.set_input_buffer(0, Some(partials_buf), partials_off);
        enc.set_input_buffer(1, Some(svh_buf), svh_off);
        enc.set_output_buffer(2, Some(y_buf), y_off);
        enc.set_bytes(3, &fp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes `STQ spec1-w15` pre-rotation (`sc = H128(x * suh)`) + zero-barrier K-split streaming matmul.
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
        partials_buf: Option<(&Buffer, usize)>,
        in_dim: usize,
        out_dim: usize,
        n: usize,
        m: usize,
    ) {
        let (mult, mask) = spec1_w15_params(n);
        let ksplit = Self::choose_ksplit(in_dim, out_dim, m, partials_buf.is_some());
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
            ksplit: ksplit as u32,
        };
        if ksplit == 1 {
            enc.set_compute_pipeline_state(&self.pipe_stq_spec1);
            enc.set_input_buffer(0, Some(sc_buf), 0);
            enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
            enc.set_input_buffer(2, Some(svh_buf), svh_off);
            enc.set_output_buffer(3, Some(y_buf), y_off);
            enc.set_bytes(4, &sp);
        } else {
            let (pbuf, poff) = partials_buf.unwrap();
            enc.set_compute_pipeline_state(&self.pipe_stq_spec1_ks);
            enc.set_input_buffer(0, Some(sc_buf), 0);
            enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
            enc.set_output_buffer(2, Some(pbuf), poff);
            enc.set_bytes(3, &sp);
        }
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: ksplit,
                depth: m,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        if ksplit > 1 {
            let (pbuf, poff) = partials_buf.unwrap();
            let fp = KSplitFinishParams {
                out_dim: out_dim as u32,
                ksplit: ksplit as u32,
                m: m as u32,
            };
            enc.set_compute_pipeline_state(&self.pipe_stq_finish);
            enc.set_input_buffer(0, Some(pbuf), poff);
            enc.set_input_buffer(1, Some(svh_buf), svh_off);
            enc.set_output_buffer(2, Some(y_buf), y_off);
            enc.set_bytes(3, &fp);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: out_dim / 128,
                    height: m,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    /// Encodes `STQ pair1-w16-v1` pre-rotation + zero-barrier K-split streaming matmul (for Switch-MoE experts).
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
        partials_buf: Option<(&Buffer, usize)>,
        in_dim: usize,
        out_dim: usize,
        n: usize,
        m: usize,
    ) {
        let (mult, rot, mask0, mask1) = pair1_w16_params(n);
        let ksplit = Self::choose_ksplit(in_dim, out_dim, m, partials_buf.is_some());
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
            ksplit: ksplit as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_pair1);
        enc.set_input_buffer(0, Some(sc_buf), sc_off);
        enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
        enc.set_input_buffer(2, Some(svh_buf), svh_off);
        if ksplit == 1 {
            enc.set_output_buffer(3, Some(y_buf), y_off);
        } else {
            let (pbuf, poff) = partials_buf.unwrap();
            enc.set_output_buffer(3, Some(pbuf), poff);
        }
        enc.set_bytes(4, &pp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: ksplit,
                depth: m,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        if ksplit > 1 {
            let (pbuf, poff) = partials_buf.unwrap();
            let fp = KSplitFinishParams {
                out_dim: out_dim as u32,
                ksplit: ksplit as u32,
                m: m as u32,
            };
            enc.set_compute_pipeline_state(&self.pipe_stq_finish);
            enc.set_input_buffer(0, Some(pbuf), poff);
            enc.set_input_buffer(1, Some(svh_buf), svh_off);
            enc.set_output_buffer(2, Some(y_buf), y_off);
            enc.set_bytes(3, &fp);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: out_dim / 128,
                    height: m,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    /// Encodes MLX 8-bit affine matmul (`y = x @ W^T * out_scale`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mlx_8bit_gdn_ab(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        w_buf: &Buffer,
        wa_off: usize,
        sa_off: usize,
        ba_off: usize,
        wb_off: usize,
        sb_off: usize,
        bb_off: usize,
        ya_buf: &Buffer,
        yb_buf: &Buffer,
        in_dim: usize,
    ) {
        let d = in_dim as u32;
        enc.set_compute_pipeline_state(&self.pipe_mlx_8bit_gdn_ab);
        enc.set_input_buffer(0, Some(x_buf), 0);
        enc.set_input_buffer(1, Some(w_buf), wa_off);
        enc.set_input_buffer(2, Some(w_buf), sa_off);
        enc.set_input_buffer(3, Some(w_buf), ba_off);
        enc.set_input_buffer(4, Some(w_buf), wb_off);
        enc.set_input_buffer(5, Some(w_buf), sb_off);
        enc.set_input_buffer(6, Some(w_buf), bb_off);
        enc.set_output_buffer(7, Some(ya_buf), 0);
        enc.set_output_buffer(8, Some(yb_buf), 0);
        enc.set_bytes(9, &d);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 16,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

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
        if m > 1 && out_dim.is_multiple_of(32) && in_dim.is_multiple_of(64) {
            enc.set_compute_pipeline_state(&self.pipe_mlx_8bit_p32);
            enc.set_input_buffer(0, Some(x_buf), x_off);
            enc.set_input_buffer(1, Some(w_buf), w_off);
            enc.set_input_buffer(2, Some(s_buf), s_off);
            enc.set_input_buffer(3, Some(b_buf), b_off);
            enc.set_output_buffer(4, Some(y_buf), y_off);
            enc.set_bytes(5, &mp);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: out_dim / 32,
                    height: m.div_ceil(32),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        if m == 1 && out_dim >= 64 && in_dim.is_multiple_of(512) && out_dim.is_multiple_of(4) {
            enc.set_compute_pipeline_state(&self.pipe_mlx_8bit_2row);
            enc.set_input_buffer(0, Some(x_buf), x_off);
            enc.set_input_buffer(1, Some(w_buf), w_off);
            enc.set_input_buffer(2, Some(s_buf), s_off);
            enc.set_input_buffer(3, Some(b_buf), b_off);
            enc.set_output_buffer(4, Some(y_buf), y_off);
            enc.set_bytes(5, &mp);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: out_dim / 4,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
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
                height: m.div_ceil(8),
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
    pub fn encode_bf16_router_and_shgate(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        w_buf: &Buffer,
        router_w_off: usize,
        sh_gate_w_off: usize,
        router_out_buf: &Buffer,
        sh_gate_out_buf: &Buffer,
        in_dim: usize,
    ) {
        let d = in_dim as u32;
        enc.set_compute_pipeline_state(&self.pipe_bf16_router_shgate);
        enc.set_input_buffer(0, Some(x_buf), 0);
        enc.set_input_buffer(1, Some(w_buf), router_w_off);
        enc.set_input_buffer(2, Some(w_buf), sh_gate_w_off);
        enc.set_output_buffer(3, Some(router_out_buf), 0);
        enc.set_output_buffer(4, Some(sh_gate_out_buf), 0);
        enc.set_bytes(5, &d);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 65,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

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
        if m == 1 && out_dim >= 64 && out_dim.is_multiple_of(4) && out_scale >= 0.0 {
            enc.set_compute_pipeline_state(&self.pipe_bf16_tn_2row);
            enc.set_input_buffer(0, Some(x_buf), x_off);
            enc.set_input_buffer(1, Some(w_buf), w_off);
            enc.set_output_buffer(2, Some(y_buf), y_off);
            enc.set_bytes(3, &bp);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: out_dim / 4,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        enc.set_compute_pipeline_state(&self.pipe_bf16_tn);
        enc.set_input_buffer(0, Some(x_buf), x_off);
        enc.set_input_buffer(1, Some(w_buf), w_off);
        enc.set_output_buffer(2, Some(y_buf), y_off);
        enc.set_bytes(3, &bp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim,
                height: m.div_ceil(8),
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes in-place SiLU (`x[i] = x[i] / (1 + exp(-x[i]))`).
    pub fn encode_silu_inplace(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        x_off: usize,
        len: usize,
    ) {
        let n = len as u32;
        enc.set_compute_pipeline_state(&self.pipe_silu);
        enc.set_output_buffer(0, Some(x_buf), x_off);
        enc.set_bytes(1, &n);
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

    /// High-occupancy single-read FP32 GDN decode step (`128` TGs, ZERO barriers, -60 MB/tok DRAM reads)
    /// + fused `gdn_post_norm_gate_prerot` (runs concurrently with `gdn_shift_conv`) writing directly to `sc_out`!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_step_fused_prerot(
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
        y_raw_buf: &Buffer,
        out_suh_buf: &Buffer,
        out_suh_off: usize,
        sc_out_buf: &Buffer,
        rms_eps: f32,
    ) {
        let gp = GdnParams { rms_eps };
        // Stage 1: Single-read 128-TG lock-free recurrence -> y_raw_buf
        enc.set_compute_pipeline_state(&self.pipe_gdn_step_fast);
        enc.set_input_buffer(0, Some(qkv_buf), 0);
        enc.set_input_buffer(1, Some(a_buf), 0);
        enc.set_input_buffer(2, Some(b_buf), 0);
        enc.set_input_buffer(3, Some(trunk_buf), conv_w_off);
        enc.set_input_buffer(4, Some(trunk_buf), a_log_off);
        enc.set_input_buffer(5, Some(trunk_buf), dt_bias_off);
        enc.set_input_buffer(6, Some(conv_buf), 0);
        enc.set_output_buffer(7, Some(state_s_buf), 0);
        enc.set_output_buffer(8, Some(y_raw_buf), 0);
        enc.set_bytes(9, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );

        // Stage 2: Fused RMSNorm + sigmoid(z) + out_proj suh*Hadamard128 + float4 conv_buf shift (-30 dispatches/tok)!
        enc.set_compute_pipeline_state(&self.pipe_gdn_post_prerot);
        enc.set_input_buffer(0, Some(y_raw_buf), 0);
        enc.set_input_buffer(1, Some(z_buf), 0);
        enc.set_input_buffer(2, Some(trunk_buf), norm_w_off);
        enc.set_input_buffer(3, Some(out_suh_buf), out_suh_off);
        enc.set_output_buffer(4, Some(sc_out_buf), 0);
        enc.set_bytes(5, &gp);
        enc.set_input_buffer(6, Some(qkv_buf), 0);
        enc.set_output_buffer(7, Some(conv_buf), 0);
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
    }

    /// Fused STQ ksplit finish + `hc_write` directly into `stream4` (GDN `out_proj` & Full `o_proj`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_finish_hc_write(
        &self,
        enc: &ComputeCommandEncoder,
        partials_buf: &Buffer,
        svh_buf: &Buffer,
        svh_off: usize,
        stream4_buf: &Buffer,
        inj_buf: &Buffer,
        ksplit: usize,
    ) {
        let fp = KSplitFinishParams {
            out_dim: 2048,
            ksplit: ksplit as u32,
            m: 1,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_finish_hc_write);
        enc.set_input_buffer(0, Some(partials_buf), 0);
        enc.set_input_buffer(1, Some(svh_buf), svh_off);
        enc.set_output_buffer(2, Some(stream4_buf), 0);
        enc.set_input_buffer(3, Some(inj_buf), 0);
        enc.set_bytes(4, &fp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 128,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes the full Hyper-Connection read (`hc_group_norm` -> `down` -> `silu` -> `up` -> `mix` + `inject`) on GPU!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_hc_read(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        trunk_buf: &Buffer,
        norm_w_off: usize,
        down_w_off: usize,
        down_s_off: usize,
        down_b_off: usize,
        up_w_off: usize,
        up_s_off: usize,
        up_b_off: usize,
        inject_w_off: Option<usize>,
        hc_normed_buf: &Buffer,
        hc_down_buf: &Buffer,
        hc_up_buf: &Buffer,
        hc_inj_raw_buf: &Buffer,
        mixed_out_buf: &Buffer,
        inj_out_buf: &Buffer,
        rms_eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.pipe_hc_norm);
        enc.set_input_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(trunk_buf), norm_w_off);
        enc.set_output_buffer(2, Some(hc_normed_buf), 0);
        enc.set_bytes(3, &rms_eps);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        // Wave 2: Fused hc_down + SiLU (TGs 0..63) || hc_inj + 2*sigmoid (TG 64) in 1 dispatch (-80 dispatches/tok)!
        let _ = (hc_up_buf, hc_inj_raw_buf);
        if let Some(inj_off) = inject_w_off {
            enc.set_compute_pipeline_state(&self.pipe_hc_down_inj);
            enc.set_input_buffer(0, Some(hc_normed_buf), 0);
            enc.set_input_buffer(1, Some(trunk_buf), down_w_off);
            enc.set_input_buffer(2, Some(trunk_buf), down_s_off);
            enc.set_input_buffer(3, Some(trunk_buf), down_b_off);
            enc.set_input_buffer(4, Some(trunk_buf), inj_off);
            enc.set_output_buffer(5, Some(hc_down_buf), 0);
            enc.set_output_buffer(6, Some(inj_out_buf), 0);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: 68,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        } else {
            self.encode_mlx_8bit(
                enc,
                hc_normed_buf,
                0,
                trunk_buf,
                down_w_off,
                trunk_buf,
                down_s_off,
                trunk_buf,
                down_b_off,
                hc_down_buf,
                0,
                8192,
                256,
                1,
                -0.25,
            );
        }

        // Wave 3: Fused 4-col hc_up [256->8192] + sigmoid(up)*normed stream collapse (512 TGs, 0 hc_up DRAM!)
        enc.set_compute_pipeline_state(&self.pipe_hc_up_mix);
        enc.set_input_buffer(0, Some(hc_down_buf), 0);
        enc.set_input_buffer(1, Some(trunk_buf), up_w_off);
        enc.set_input_buffer(2, Some(trunk_buf), up_s_off);
        enc.set_input_buffer(3, Some(trunk_buf), up_b_off);
        enc.set_input_buffer(4, Some(hc_normed_buf), 0);
        enc.set_output_buffer(5, Some(mixed_out_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 4,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes `stream4 += block_out * inj` directly on GPU.
    pub fn encode_hc_write(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        block_out_buf: &Buffer,
        inj_buf: &Buffer,
    ) {
        enc.set_compute_pipeline_state(&self.pipe_hc_write);
        enc.set_output_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(block_out_buf), 0);
        enc.set_input_buffer(2, Some(inj_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 256,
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

    /// Encodes GPU softmax + top-k (`1..=8`) selection over router logits `[256]` with
    /// Dynamic Probability-Mass MoE Gating (`OPENPHOTON_MOE_P_THRESH`, default `0.90`, `k_min = 4`).
    pub fn encode_router_topk8(
        &self,
        enc: &ComputeCommandEncoder,
        logits_buf: &Buffer,
        top_ids_buf: &Buffer,
        top_weights_buf: &Buffer,
        active_k: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RouterTopkParams {
            active_k: u32,
            k_min: u32,
            p_thresh: f32,
        }
        static P_THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let p_thresh = *P_THRESH.get_or_init(|| {
            std::env::var("OPENPHOTON_MOE_P_THRESH")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.90)
        });
        let ak = active_k.clamp(1, 8) as u32;
        let rp = RouterTopkParams {
            active_k: ak,
            k_min: 4.min(ak),
            p_thresh,
        };
        enc.set_compute_pipeline_state(&self.pipe_router_topk8);
        enc.set_input_buffer(0, Some(logits_buf), 0);
        enc.set_output_buffer(1, Some(top_ids_buf), 0);
        enc.set_output_buffer(2, Some(top_weights_buf), 0);
        enc.set_bytes(3, &rp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 1,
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

    /// Encodes ALL 8 active Switch-MoE experts in parallel (`proj_kind`: 0=gate, 1=up, 2=down) with ZERO CPU sync!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe8_proj(
        &self,
        enc: &ComputeCommandEncoder,
        x_in_buf: &Buffer,
        exp_raw_buf: &Buffer,
        table_buf: &Buffer,
        top_ids_buf: &Buffer,
        exp_sc_buf: &Buffer,
        exp_partials_buf: &Buffer,
        y_out_buf: &Buffer,
        in_dim: usize,
        out_dim: usize,
        proj_kind: u32,
        ksplit: usize,
        active_k: usize,
    ) {
        let ak = active_k.clamp(1, 8);
        let mp = MoeProjParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            proj_kind,
            ksplit: ksplit as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_moe8_prerot);
        enc.set_input_buffer(0, Some(x_in_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_sc_buf), 0);
        enc.set_bytes(5, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: in_dim / 128,
                height: ak,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_moe8_matmul);
        enc.set_input_buffer(0, Some(exp_sc_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        if ksplit == 1 {
            enc.set_output_buffer(4, Some(y_out_buf), 0);
        } else {
            enc.set_output_buffer(4, Some(exp_partials_buf), 0);
        }
        enc.set_bytes(5, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: ksplit,
                depth: ak,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        if ksplit > 1 {
            enc.set_compute_pipeline_state(&self.pipe_moe8_finish);
            enc.set_input_buffer(0, Some(exp_partials_buf), 0);
            enc.set_input_buffer(1, Some(exp_raw_buf), 0);
            enc.set_input_buffer(2, Some(table_buf), 0);
            enc.set_input_buffer(3, Some(top_ids_buf), 0);
            enc.set_output_buffer(4, Some(y_out_buf), 0);
            enc.set_bytes(5, &mp);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: out_dim / 128,
                    height: ak,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    /// Fully interleaved concurrent `sh_expert` + `moe8_experts` waves (Waves 3..7):
    /// runs `sh_gate/up_finish + moe8_gu_prerot`, `sh_swiglu + moe8_gu_matmul`,
    /// `sh_down_prerot + moe8_gu_finish`, `sh_down_matmul + moe8_down_matmul`,
    /// and `sh_down_finish + moe8_down_finish` in parallel on Apple Silicon's concurrent queue!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe8_interleaved_with_shared(
        &self,
        enc: &ComputeCommandEncoder,
        x_in_buf: &Buffer,
        trunk_stq_buf: &Buffer,
        sh_gate_svh: usize,
        sh_up_svh: usize,
        sh_down_trellis: usize,
        sh_down_suh: usize,
        sh_down_svh: usize,
        sh_down_n: usize,
        ks_shg: usize,
        ks_shu: usize,
        sc_buf: &Buffer,
        partials_buf: &Buffer,
        partials2_buf: &Buffer,
        sh_gate_buf: &Buffer,
        sh_up_buf: &Buffer,
        sh_mid_buf: &Buffer,
        sh_out_buf: &Buffer,
        exp_raw_buf: &Buffer,
        table_buf: &Buffer,
        top_ids_buf: &Buffer,
        exp_sc_buf: &Buffer,
        exp_partials_buf: &Buffer,
        exp_out_buf: &Buffer,
        hidden: usize,
        inter: usize,
        ksplit_gu: usize,
        ksplit_down: usize,
        active_k: usize,
    ) -> usize {
        let ak = active_k.clamp(1, 8);
        let mp_gu = MoeProjParams {
            in_dim: hidden as u32,
            out_dim: inter as u32,
            proj_kind: ak as u32,
            ksplit: ksplit_gu as u32,
        };
        let mp_down = MoeProjParams {
            in_dim: inter as u32,
            out_dim: hidden as u32,
            proj_kind: 2,
            ksplit: ksplit_down as u32,
        };

        // Wave 3: FUSED sh_gate_finish + sh_up_finish + SwiGLU + sh_down_prerot || moe8_gu_prerot!
        let _ = (
            sh_gate_buf,
            sh_up_buf,
            sh_mid_buf,
            sh_out_buf,
            exp_out_buf,
            ks_shu,
        );
        let fp_sh = KSplitFinishParams {
            out_dim: inter as u32,
            ksplit: ks_shg as u32,
            m: 1,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_sh_gu_finish);
        enc.set_input_buffer(0, Some(partials_buf), 0);
        enc.set_input_buffer(1, Some(partials2_buf), 0);
        enc.set_input_buffer(2, Some(trunk_stq_buf), sh_gate_svh);
        enc.set_input_buffer(3, Some(trunk_stq_buf), sh_up_svh);
        enc.set_input_buffer(4, Some(trunk_stq_buf), sh_down_suh);
        enc.set_output_buffer(5, Some(sc_buf), 0);
        enc.set_bytes(6, &fp_sh);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.set_compute_pipeline_state(&self.pipe_moe8_gu_prerot);
        enc.set_input_buffer(0, Some(x_in_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_sc_buf), 0);
        enc.set_bytes(5, &mp_gu);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: ak,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // Wave 4: sh_down_matmul (ks=4, -7.7 MB/tok partials while moe8_gu's 768 TGs saturate GPU!) || moe8_gu_matmul!
        let _ = sh_down_svh;
        let ks_shd: usize = 4;
        let (mult_shd, mask_shd) = spec1_w15_params(sh_down_n);
        let sp_shd = StqSpec1Params {
            in_dim: inter as u32,
            out_dim: hidden as u32,
            n: sh_down_n as u32,
            m: 1,
            mult: mult_shd,
            mask: mask_shd,
            ksplit: ks_shd as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_spec1_ks);
        enc.set_input_buffer(0, Some(sc_buf), 0);
        enc.set_input_buffer(1, Some(trunk_stq_buf), sh_down_trellis);
        enc.set_output_buffer(2, Some(partials_buf), 0);
        enc.set_bytes(3, &sp_shd);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: ks_shd,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        enc.set_compute_pipeline_state(&self.pipe_moe8_gu_matmul);
        enc.set_input_buffer(0, Some(exp_sc_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_partials_buf), 0);
        enc.set_bytes(5, &mp_gu);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: ksplit_gu,
                depth: ak * 2,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // Wave 5: moe8_gu_finish (writes exp_sc_buf)! sh_down_finish is fused directly into Wave 7!
        enc.set_compute_pipeline_state(&self.pipe_moe8_gu_finish);
        enc.set_input_buffer(0, Some(exp_partials_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_sc_buf), 0);
        enc.set_bytes(5, &mp_gu);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: ak,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // Wave 6: 0-byte-SRAM moe8_down_matmul_ks -> exp_partials_buf (finished directly by fused Wave 7!)
        enc.set_compute_pipeline_state(&self.pipe_moe8_down_ks);
        enc.set_input_buffer(0, Some(exp_sc_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_partials_buf), 0);
        enc.set_bytes(5, &mp_down);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: ksplit_down,
                depth: ak,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        ks_shd
    }

    /// Fully fused `M=1` Switch-MoE block: `gate+up` in parallel (`2 * ak` slices = 768 TGs!) ->
    /// fused `finish(gate)+finish(up)+SwiGLU+prerot(down)` -> `down_proj` (5 total dispatches, down from 10!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe8_fused_block(
        &self,
        enc: &ComputeCommandEncoder,
        x_in_buf: &Buffer,
        exp_raw_buf: &Buffer,
        table_buf: &Buffer,
        top_ids_buf: &Buffer,
        exp_sc_buf: &Buffer,
        exp_partials_buf: &Buffer,
        exp_out_buf: &Buffer,
        hidden: usize,
        inter: usize,
        ksplit_gu: usize,
        ksplit_down: usize,
        active_k: usize,
    ) {
        let ak = active_k.clamp(1, 8);
        let mp_gu = MoeProjParams {
            in_dim: hidden as u32,
            out_dim: inter as u32,
            proj_kind: ak as u32,
            ksplit: ksplit_gu as u32,
        };
        // 1. Fused gate+up prerot (16 x ak x 2)
        enc.set_compute_pipeline_state(&self.pipe_moe8_gu_prerot);
        enc.set_input_buffer(0, Some(x_in_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_sc_buf), 0);
        enc.set_bytes(5, &mp_gu);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: ak,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        // 2. Fused gate+up matmul (4 x ksplit_gu x 2*ak -> 768 TGs!)
        enc.set_compute_pipeline_state(&self.pipe_moe8_gu_matmul);
        enc.set_input_buffer(0, Some(exp_sc_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_partials_buf), 0);
        enc.set_bytes(5, &mp_gu);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: ksplit_gu,
                depth: ak * 2,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        // 3. Fused finish(gate)+finish(up)+SwiGLU+prerot(down) -> exp_sc_buf!
        enc.set_compute_pipeline_state(&self.pipe_moe8_gu_finish);
        enc.set_input_buffer(0, Some(exp_partials_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_sc_buf), 0);
        enc.set_bytes(5, &mp_gu);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: ak,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        // 4. down matmul (16 x ksplit_down x ak)
        let mp_down = MoeProjParams {
            in_dim: inter as u32,
            out_dim: hidden as u32,
            proj_kind: 2,
            ksplit: ksplit_down as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_moe8_matmul);
        enc.set_input_buffer(0, Some(exp_sc_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        if ksplit_down == 1 {
            enc.set_output_buffer(4, Some(exp_out_buf), 0);
        } else {
            enc.set_output_buffer(4, Some(exp_partials_buf), 0);
        }
        enc.set_bytes(5, &mp_down);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: ksplit_down,
                depth: ak,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        let _ = exp_out_buf;
    }

    /// Fused MoE down-proj ksplit finish + weighted expert sum + shared expert + HC write in ONE kernel!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe8_finish_down_accum_hc_write(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        exp_partials_buf: &Buffer,
        exp_raw_buf: &Buffer,
        table_buf: &Buffer,
        top_ids_buf: &Buffer,
        top_weights_buf: &Buffer,
        sh_partials_buf: &Buffer,
        trunk_stq_buf: &Buffer,
        sh_down_svh_off: usize,
        sh_gate_1_buf: &Buffer,
        inj_buf: &Buffer,
        ks_shd: usize,
        ksplit_down: usize,
        active_k: usize,
    ) {
        let ak = active_k.clamp(1, 8) as u32;
        let mp = MoeProjParams {
            in_dim: ks_shd as u32,
            out_dim: 2048,
            proj_kind: ak,
            ksplit: ksplit_down as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_moe8_finish_down_accum);
        enc.set_output_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(exp_partials_buf), 0);
        enc.set_input_buffer(2, Some(exp_raw_buf), 0);
        enc.set_input_buffer(3, Some(table_buf), 0);
        enc.set_input_buffer(4, Some(top_ids_buf), 0);
        enc.set_input_buffer(5, Some(top_weights_buf), 0);
        enc.set_input_buffer(6, Some(sh_partials_buf), 0);
        enc.set_input_buffer(7, Some(trunk_stq_buf), sh_down_svh_off);
        enc.set_input_buffer(8, Some(sh_gate_1_buf), 0);
        enc.set_input_buffer(9, Some(inj_buf), 0);
        enc.set_bytes(10, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 128,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Fused `up_proj` + `SwiGLU(gate, up)` + `down_proj` for `M=1` Switch-MoE decode:
    /// eliminates `moe8_finish(up)`, `swiglu_f32`, and `moe8_prerot(down)` dispatches & DRAM round-trips.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe8_up_swiglu_down(
        &self,
        enc: &ComputeCommandEncoder,
        x_in_buf: &Buffer,
        exp_gate_buf: &Buffer,
        exp_raw_buf: &Buffer,
        table_buf: &Buffer,
        top_ids_buf: &Buffer,
        exp_sc_buf: &Buffer,
        exp_partials_buf: &Buffer,
        exp_out_buf: &Buffer,
        hidden: usize,
        inter: usize,
        ksplit_up: usize,
        ksplit_down: usize,
        active_k: usize,
    ) {
        let ak = active_k.clamp(1, 8);
        let mp_up = MoeProjParams {
            in_dim: hidden as u32,
            out_dim: inter as u32,
            proj_kind: 1,
            ksplit: ksplit_up as u32,
        };
        // 1. up prerot
        enc.set_compute_pipeline_state(&self.pipe_moe8_prerot);
        enc.set_input_buffer(0, Some(x_in_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_sc_buf), 0);
        enc.set_bytes(5, &mp_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: ak,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        // 2. up matmul
        enc.set_compute_pipeline_state(&self.pipe_moe8_matmul);
        enc.set_input_buffer(0, Some(exp_sc_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        enc.set_output_buffer(4, Some(exp_partials_buf), 0);
        enc.set_bytes(5, &mp_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: ksplit_up,
                depth: ak,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        // 3. Fused finish(up) + SwiGLU(gate, up) + prerot(down) -> exp_sc_buf!
        enc.set_compute_pipeline_state(&self.pipe_moe8_finish_up_swiglu_prerot);
        enc.set_input_buffer(0, Some(exp_partials_buf), 0);
        enc.set_input_buffer(1, Some(exp_gate_buf), 0);
        enc.set_input_buffer(2, Some(exp_raw_buf), 0);
        enc.set_input_buffer(3, Some(table_buf), 0);
        enc.set_input_buffer(4, Some(top_ids_buf), 0);
        enc.set_output_buffer(5, Some(exp_sc_buf), 0);
        enc.set_bytes(6, &mp_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: ak,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        // 4. down matmul (reads exp_sc_buf directly; when ksplit_down==1 fuses H128+svh into exp_out_buf!)
        let mp_down = MoeProjParams {
            in_dim: inter as u32,
            out_dim: hidden as u32,
            proj_kind: 2,
            ksplit: ksplit_down as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_moe8_matmul);
        enc.set_input_buffer(0, Some(exp_sc_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(table_buf), 0);
        enc.set_input_buffer(3, Some(top_ids_buf), 0);
        if ksplit_down == 1 {
            enc.set_output_buffer(4, Some(exp_out_buf), 0);
        } else {
            enc.set_output_buffer(4, Some(exp_partials_buf), 0);
        }
        enc.set_bytes(5, &mp_down);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: ksplit_down,
                depth: ak,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        if ksplit_down > 1 {
            // 5. down finish
            enc.set_compute_pipeline_state(&self.pipe_moe8_finish);
            enc.set_input_buffer(0, Some(exp_partials_buf), 0);
            enc.set_input_buffer(1, Some(exp_raw_buf), 0);
            enc.set_input_buffer(2, Some(table_buf), 0);
            enc.set_input_buffer(3, Some(top_ids_buf), 0);
            enc.set_output_buffer(4, Some(exp_out_buf), 0);
            enc.set_bytes(5, &mp_down);
            enc.dispatch_thread_groups(
                MTLSize {
                    width: hidden / 128,
                    height: ak,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    /// Encodes weighted accumulation of shared + 8 routed experts + `hc_write` directly into `stream4_buf`!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe8_accum_hc_write(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        sh_out_buf: &Buffer,
        sh_gate_1_buf: &Buffer,
        exp_out_buf: &Buffer,
        top_weights_buf: &Buffer,
        inj_buf: &Buffer,
        active_k: usize,
    ) {
        let ak = active_k.clamp(1, 8) as u32;
        enc.set_compute_pipeline_state(&self.pipe_moe8_accum);
        enc.set_output_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(sh_out_buf), 0);
        enc.set_input_buffer(2, Some(sh_gate_1_buf), 0);
        enc.set_input_buffer(3, Some(exp_out_buf), 0);
        enc.set_input_buffer(4, Some(top_weights_buf), 0);
        enc.set_input_buffer(5, Some(inj_buf), 0);
        enc.set_bytes(6, &ak);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 256,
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

    /// Encodes 16-token tile-sharing batched prefill STQ `spec1-w15` matmul (`[M, in_dim] -> [M, out_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_prefill(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        sc_buf: &Buffer,
        trellis_buf: &Buffer,
        trellis_off: usize,
        suh_buf: &Buffer,
        suh_off: usize,
        svh_buf: &Buffer,
        svh_off: usize,
        y_raw_buf: &Buffer,
        y_buf: &Buffer,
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
        enc.set_input_buffer(0, Some(x_buf), 0);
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
            ksplit: 1,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_spec1_p16);
        enc.set_input_buffer(0, Some(sc_buf), 0);
        enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
        enc.set_output_buffer(2, Some(y_raw_buf), 0);
        enc.set_bytes(3, &sp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 32,
                height: m.div_ceil(32),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let ph = PostHadParams {
            out_dim: out_dim as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_post_had);
        enc.set_input_buffer(0, Some(y_raw_buf), 0);
        enc.set_input_buffer(1, Some(svh_buf), svh_off);
        enc.set_output_buffer(2, Some(y_buf), 0);
        enc.set_bytes(3, &ph);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes 16-token tile-sharing batched prefill STQ `pair1-w16-v1` matmul (`[M, in_dim] -> [M, out_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_pair1_prefill(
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
        y_raw_buf: &Buffer,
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

        let pp = StqPair1Params {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            n: n as u32,
            m: m as u32,
            mult,
            rot,
            mask0,
            mask1,
            ksplit: 1,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_pair1_p16);
        enc.set_input_buffer(0, Some(sc_buf), 0);
        enc.set_input_buffer(1, Some(trellis_buf), trellis_off);
        enc.set_output_buffer(2, Some(y_raw_buf), 0);
        enc.set_bytes(3, &pp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 32,
                height: m.div_ceil(32),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let ph = PostHadParams {
            out_dim: out_dim as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_post_had);
        enc.set_input_buffer(0, Some(y_raw_buf), 0);
        enc.set_input_buffer(1, Some(svh_buf), svh_off);
        enc.set_output_buffer(2, Some(y_buf), y_off);
        enc.set_bytes(3, &ph);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes batched Hyper-Connection read over `M` tokens directly on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_hc_read_batch(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        trunk_buf: &Buffer,
        norm_w_off: usize,
        down_w_off: usize,
        down_s_off: usize,
        down_b_off: usize,
        up_w_off: usize,
        up_s_off: usize,
        up_b_off: usize,
        inject_w_off: Option<usize>,
        hc_normed_buf: &Buffer,
        hc_down_buf: &Buffer,
        hc_up_buf: &Buffer,
        hc_inj_raw_buf: &Buffer,
        mixed_out_buf: &Buffer,
        inj_out_buf: &Buffer,
        m: usize,
        rms_eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.pipe_hc_norm_batch);
        enc.set_input_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(trunk_buf), norm_w_off);
        enc.set_output_buffer(2, Some(hc_normed_buf), 0);
        enc.set_bytes(3, &rms_eps);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        self.encode_mlx_8bit(
            enc,
            hc_normed_buf,
            0,
            trunk_buf,
            down_w_off,
            trunk_buf,
            down_s_off,
            trunk_buf,
            down_b_off,
            hc_down_buf,
            0,
            8192,
            256,
            m,
            0.25,
        );
        self.encode_silu_inplace(enc, hc_down_buf, 0, m * 256);
        self.encode_mlx_8bit(
            enc,
            hc_down_buf,
            0,
            trunk_buf,
            up_w_off,
            trunk_buf,
            up_s_off,
            trunk_buf,
            up_b_off,
            hc_up_buf,
            0,
            256,
            8192,
            m,
            1.0,
        );
        let with_inj: u32 = if let Some(inj_off) = inject_w_off {
            self.encode_bf16_tn(
                enc,
                hc_normed_buf,
                0,
                trunk_buf,
                inj_off,
                hc_inj_raw_buf,
                0,
                8192,
                4,
                m,
                0.25,
            );
            1
        } else {
            0
        };

        enc.set_compute_pipeline_state(&self.pipe_hc_mix_batch);
        enc.set_input_buffer(0, Some(hc_normed_buf), 0);
        enc.set_input_buffer(1, Some(hc_up_buf), 0);
        enc.set_input_buffer(2, Some(hc_inj_raw_buf), 0);
        enc.set_output_buffer(3, Some(mixed_out_buf), 0);
        enc.set_output_buffer(4, Some(inj_out_buf), 0);
        enc.set_bytes(5, &with_inj);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 256,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes batched `stream4[m] += block_out[m] * inj[m]` over `M` tokens on GPU.
    pub fn encode_hc_write_batch(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        block_out_buf: &Buffer,
        inj_buf: &Buffer,
        m: usize,
    ) {
        enc.set_compute_pipeline_state(&self.pipe_hc_write_batch);
        enc.set_output_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(block_out_buf), 0);
        enc.set_input_buffer(2, Some(inj_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 256,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes multi-token sequential Gated-DeltaNet recurrence over `M` tokens in ONE GPU dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_seq(
        &self,
        enc: &ComputeCommandEncoder,
        qkv_all_buf: &Buffer,
        qkv_norm_buf: &Buffer,
        z_all_buf: &Buffer,
        a_all_buf: &Buffer,
        b_all_buf: &Buffer,
        trunk_buf: &Buffer,
        conv_w_off: usize,
        a_log_off: usize,
        dt_bias_off: usize,
        norm_w_off: usize,
        conv_buf: &Buffer,
        state_s_buf: &Buffer,
        y_all_buf: &Buffer,
        m: usize,
        rms_eps: f32,
    ) {
        let gp = GdnSeqParams {
            rms_eps,
            m: m as u32,
        };
        // Stage 1: Parallel conv1d + SiLU + L2 norm across all M tokens -> qkv_norm_buf [M, 8192]
        enc.set_compute_pipeline_state(&self.pipe_gdn_pre_conv);
        enc.set_input_buffer(0, Some(qkv_all_buf), 0);
        enc.set_input_buffer(1, Some(trunk_buf), conv_w_off);
        enc.set_input_buffer(2, Some(conv_buf), 0);
        enc.set_output_buffer(3, Some(qkv_norm_buf), 0);
        enc.set_bytes(4, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // Stage 2: 16 KB on-chip SRAM-resident recurrence (Grid 32x4=128 TGs, TG=32 -> ZERO barriers!)
        enc.set_compute_pipeline_state(&self.pipe_gdn_seq);
        enc.set_input_buffer(0, Some(qkv_norm_buf), 0);
        enc.set_input_buffer(1, Some(a_all_buf), 0);
        enc.set_input_buffer(2, Some(b_all_buf), 0);
        enc.set_input_buffer(3, Some(trunk_buf), a_log_off);
        enc.set_input_buffer(4, Some(trunk_buf), dt_bias_off);
        enc.set_output_buffer(5, Some(state_s_buf), 0);
        enc.set_output_buffer(6, Some(y_all_buf), 0);
        enc.set_bytes(7, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );

        // Stage 3: Parallel RMSNorm + norm_w + sigmoid(z) across all M tokens in-place on y_all_buf!
        enc.set_compute_pipeline_state(&self.pipe_gdn_post_norm);
        enc.set_output_buffer(0, Some(y_all_buf), 0);
        enc.set_input_buffer(1, Some(z_all_buf), 0);
        enc.set_input_buffer(2, Some(trunk_buf), norm_w_off);
        enc.set_bytes(3, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let m_u32 = m as u32;
        enc.set_compute_pipeline_state(&self.pipe_gdn_shift_batch);
        enc.set_input_buffer(0, Some(qkv_all_buf), 0);
        enc.set_output_buffer(1, Some(conv_buf), 0);
        enc.set_bytes(2, &m_u32);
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

    /// Encodes chunkwise parallel Gated-DeltaNet prefill (`B=32`, exact FP32 WY/UT-transform +
    /// hardware `simdgroup_float8x8` MMA) over `M` tokens. Uses caller-supplied scratch buffers
    /// (`w_buf`, `u_buf`, `k_scaled_buf`, `m_causal_buf`, `g_cum_buf`) aliased onto idle MoE scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gdn_chunked(
        &self,
        enc: &ComputeCommandEncoder,
        qkv_all_buf: &Buffer,
        qkv_norm_buf: &Buffer,
        z_all_buf: &Buffer,
        a_all_buf: &Buffer,
        b_all_buf: &Buffer,
        trunk_buf: &Buffer,
        conv_w_off: usize,
        a_log_off: usize,
        dt_bias_off: usize,
        norm_w_off: usize,
        conv_buf: &Buffer,
        state_s_buf: &Buffer,
        y_all_buf: &Buffer,
        w_buf: &Buffer,
        u_buf: &Buffer,
        k_scaled_buf: &Buffer,
        m_causal_buf: &Buffer,
        g_cum_buf: &Buffer,
        m: usize,
        rms_eps: f32,
    ) {
        let gp = GdnSeqParams {
            rms_eps,
            m: m as u32,
        };
        let num_chunks = m.div_ceil(32);

        // Stage 1: Parallel conv1d + SiLU + L2 norm across all M tokens -> qkv_norm_buf [M, 8192]
        enc.set_compute_pipeline_state(&self.pipe_gdn_pre_conv);
        enc.set_input_buffer(0, Some(qkv_all_buf), 0);
        enc.set_input_buffer(1, Some(trunk_buf), conv_w_off);
        enc.set_input_buffer(2, Some(conv_buf), 0);
        enc.set_output_buffer(3, Some(qkv_norm_buf), 0);
        enc.set_bytes(4, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // Stage 2a: Embarrassingly parallel chunk WY/UT prep (32 * num_chunks = 512 TGs at M=512!)
        enc.set_compute_pipeline_state(&self.pipe_gdn_chunk_prep);
        enc.set_input_buffer(0, Some(qkv_norm_buf), 0);
        enc.set_input_buffer(1, Some(a_all_buf), 0);
        enc.set_input_buffer(2, Some(b_all_buf), 0);
        enc.set_input_buffer(3, Some(trunk_buf), a_log_off);
        enc.set_input_buffer(4, Some(trunk_buf), dt_bias_off);
        enc.set_output_buffer(5, Some(w_buf), 0);
        enc.set_output_buffer(6, Some(u_buf), 0);
        enc.set_output_buffer(7, Some(k_scaled_buf), 0);
        enc.set_output_buffer(8, Some(m_causal_buf), 0);
        enc.set_output_buffer(9, Some(g_cum_buf), 0);
        enc.set_bytes(10, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: num_chunks,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // Stage 2b: Chunkwise simdgroup_float8x8 recurrence (16 steps instead of 512!)
        enc.set_compute_pipeline_state(&self.pipe_gdn_chunk_rec);
        enc.set_input_buffer(0, Some(qkv_norm_buf), 0);
        enc.set_input_buffer(1, Some(w_buf), 0);
        enc.set_input_buffer(2, Some(u_buf), 0);
        enc.set_input_buffer(3, Some(k_scaled_buf), 0);
        enc.set_input_buffer(4, Some(m_causal_buf), 0);
        enc.set_input_buffer(5, Some(g_cum_buf), 0);
        enc.set_output_buffer(6, Some(state_s_buf), 0);
        enc.set_output_buffer(7, Some(y_all_buf), 0);
        enc.set_bytes(8, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // Stage 3: Parallel RMSNorm + norm_w + sigmoid(z) across all M tokens in-place on y_all_buf!
        enc.set_compute_pipeline_state(&self.pipe_gdn_post_norm);
        enc.set_output_buffer(0, Some(y_all_buf), 0);
        enc.set_input_buffer(1, Some(z_all_buf), 0);
        enc.set_input_buffer(2, Some(trunk_buf), norm_w_off);
        enc.set_bytes(3, &gp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 32,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let m_u32 = m as u32;
        enc.set_compute_pipeline_state(&self.pipe_gdn_shift_batch);
        enc.set_input_buffer(0, Some(qkv_all_buf), 0);
        enc.set_output_buffer(1, Some(conv_buf), 0);
        enc.set_bytes(2, &m_u32);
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

    /// Encodes a single Switch-MoE projection (`proj_kind`: 0=gate, 1=up, 2=down) across ALL
    /// `num_active` experts simultaneously in ONE 3D grid with ZERO barriers between experts!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_batch_proj(
        &self,
        enc: &ComputeCommandEncoder,
        x_all_buf: &Buffer,
        exp_raw_buf: &Buffer,
        exp_table_buf: &Buffer,
        active_buf: &Buffer,
        slot_expert_buf: &Buffer,
        slot_tok_buf: &Buffer,
        sc_all_buf: &Buffer,
        y_raw_all_buf: &Buffer,
        y_out_all_buf: &Buffer,
        in_dim: usize,
        out_dim: usize,
        total_slots: usize,
        num_active: usize,
        max_cnt: usize,
        proj_kind: u32,
    ) {
        let mp = MoeBatchParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            total_slots: total_slots as u32,
            proj_kind,
        };
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_prerot);
        enc.set_input_buffer(0, Some(x_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(slot_expert_buf), 0);
        enc.set_output_buffer(4, Some(sc_all_buf), 0);
        enc.set_bytes(5, &mp);
        enc.set_input_buffer(6, Some(slot_tok_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: in_dim / 128,
                height: total_slots,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_moe_batch_p16);
        enc.set_input_buffer(0, Some(sc_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(active_buf), 0);
        enc.set_output_buffer(4, Some(y_raw_all_buf), 0);
        enc.set_bytes(5, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 64,
                height: max_cnt.div_ceil(16),
                depth: num_active,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_moe_batch_post);
        enc.set_input_buffer(0, Some(y_raw_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(slot_expert_buf), 0);
        enc.set_output_buffer(4, Some(y_out_all_buf), 0);
        enc.set_bytes(5, &mp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: out_dim / 128,
                height: total_slots,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes the full Switch-MoE prefill MLP (`gate` + `up` + fused `up_post_swiglu_down_prerot` + `down`)
    /// across all active experts in 8 dispatches (down from 10), eliminating `exp_up` & `exp_mid` DRAM traffic
    /// and overlapping `post_had(gate)` with `prerot(up)` via concurrent dispatch!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_batch_fused_mlp(
        &self,
        enc: &ComputeCommandEncoder,
        x_all_buf: &Buffer,
        exp_raw_buf: &Buffer,
        exp_table_buf: &Buffer,
        active_buf: &Buffer,
        slot_expert_buf: &Buffer,
        slot_tok_buf: &Buffer,
        sc_all_buf: &Buffer,
        y_raw_all_buf: &Buffer,
        gate_out_buf: &Buffer,
        hidden: usize,
        inter: usize,
        total_slots: usize,
        num_active: usize,
        max_cnt: usize,
    ) {
        let mp_gate = MoeBatchParams {
            in_dim: hidden as u32,
            out_dim: inter as u32,
            total_slots: total_slots as u32,
            proj_kind: 0,
        };
        let mp_up = MoeBatchParams {
            in_dim: hidden as u32,
            out_dim: inter as u32,
            total_slots: total_slots as u32,
            proj_kind: 1,
        };
        let mp_down = MoeBatchParams {
            in_dim: inter as u32,
            out_dim: hidden as u32,
            total_slots: total_slots as u32,
            proj_kind: 2,
        };

        // 1. gate prerot -> sc_all_buf
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_prerot);
        enc.set_input_buffer(0, Some(x_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(slot_expert_buf), 0);
        enc.set_output_buffer(4, Some(sc_all_buf), 0);
        enc.set_bytes(5, &mp_gate);
        enc.set_input_buffer(6, Some(slot_tok_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: total_slots,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 2. gate p16 -> y_raw_all_buf
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_p16);
        enc.set_input_buffer(0, Some(sc_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(active_buf), 0);
        enc.set_output_buffer(4, Some(y_raw_all_buf), 0);
        enc.set_bytes(5, &mp_gate);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 64,
                height: max_cnt.div_ceil(16),
                depth: num_active,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 3a. gate post_had (y_raw -> gate_out) CONCURRENT WITH 3b. up prerot (x_all -> sc_all)!
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_post);
        enc.set_input_buffer(0, Some(y_raw_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(slot_expert_buf), 0);
        enc.set_output_buffer(4, Some(gate_out_buf), 0);
        enc.set_bytes(5, &mp_gate);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: total_slots,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_moe_batch_prerot);
        enc.set_input_buffer(0, Some(x_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(slot_expert_buf), 0);
        enc.set_output_buffer(4, Some(sc_all_buf), 0);
        enc.set_bytes(5, &mp_up);
        enc.set_input_buffer(6, Some(slot_tok_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: total_slots,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 4. up p16 -> y_raw_all_buf
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_p16);
        enc.set_input_buffer(0, Some(sc_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(active_buf), 0);
        enc.set_output_buffer(4, Some(y_raw_all_buf), 0);
        enc.set_bytes(5, &mp_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 64,
                height: max_cnt.div_ceil(16),
                depth: num_active,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 5. FUSED up post_had + SwiGLU(gate_out, up) + down prerot -> sc_all_buf!
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_up_swiglu_down);
        enc.set_input_buffer(0, Some(y_raw_all_buf), 0);
        enc.set_input_buffer(1, Some(gate_out_buf), 0);
        enc.set_input_buffer(2, Some(exp_raw_buf), 0);
        enc.set_input_buffer(3, Some(exp_table_buf), 0);
        enc.set_input_buffer(4, Some(slot_expert_buf), 0);
        enc.set_output_buffer(5, Some(sc_all_buf), 0);
        enc.set_bytes(6, &mp_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: total_slots,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 6. down p16 -> y_raw_all_buf
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_p16);
        enc.set_input_buffer(0, Some(sc_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(active_buf), 0);
        enc.set_output_buffer(4, Some(y_raw_all_buf), 0);
        enc.set_bytes(5, &mp_down);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 64,
                height: max_cnt.div_ceil(16),
                depth: num_active,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 7. down post_had -> sc_all_buf (ready for moe_batch_scatter_hc_write!)
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_post);
        enc.set_input_buffer(0, Some(y_raw_all_buf), 0);
        enc.set_input_buffer(1, Some(exp_raw_buf), 0);
        enc.set_input_buffer(2, Some(exp_table_buf), 0);
        enc.set_input_buffer(3, Some(slot_expert_buf), 0);
        enc.set_output_buffer(4, Some(sc_all_buf), 0);
        enc.set_bytes(5, &mp_down);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: total_slots,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes GPU FlashAttention (online softmax + causal mask + sigmoid gate) for Full-Attention
    /// prefill with TileKV §3.3 Engine-Native INT8 KV + factored per-head scales.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_attn_prefill(
        &self,
        enc: &ComputeCommandEncoder,
        q_all_buf: &Buffer,
        gate_all_buf: &Buffer,
        k_all_buf: &Buffer,
        v_all_buf: &Buffer,
        k_scale_buf: &Buffer,
        v_scale_buf: &Buffer,
        out_all_buf: &Buffer,
        base_kv: usize,
        m: usize,
        scale: f32,
    ) {
        let fp = FullAttnParams {
            base_kv: base_kv as u32,
            m: m as u32,
            scale,
        };
        enc.set_compute_pipeline_state(&self.pipe_full_attn_prefill);
        enc.set_input_buffer(0, Some(q_all_buf), 0);
        enc.set_input_buffer(1, Some(gate_all_buf), 0);
        enc.set_input_buffer(2, Some(k_all_buf), 0);
        enc.set_input_buffer(3, Some(v_all_buf), 0);
        enc.set_input_buffer(4, Some(k_scale_buf), 0);
        enc.set_input_buffer(5, Some(v_scale_buf), 0);
        enc.set_output_buffer(6, Some(out_all_buf), 0);
        enc.set_bytes(7, &fp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2,
                height: m.div_ceil(8),
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// TileKV §3.2 Prefix-Split Shared-Read Hit Attention:
    /// Automatically splits long cached prefixes (`base_kv >= 512`) across all M2 Pro GPU cores
    /// whenever `M` is small (`2 * ceil(M / 8) < 24` TGs, e.g. `M = 1..64` interactive hit turns!),
    /// keeping `num_splits * M <= 128` (`<= 2 MB` scratch) and falling back to single-pass `B_q = 8`
    /// when `M` already saturates the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_attn_prefill_auto(
        &self,
        enc: &ComputeCommandEncoder,
        q_all_buf: &Buffer,
        gate_all_buf: &Buffer,
        k_all_buf: &Buffer,
        v_all_buf: &Buffer,
        k_scale_buf: &Buffer,
        v_scale_buf: &Buffer,
        part_out_buf: &Buffer,
        part_m_buf: &Buffer,
        part_l_buf: &Buffer,
        out_all_buf: &Buffer,
        base_kv: usize,
        m: usize,
        scale: f32,
    ) {
        let base_tgs = 2 * m.div_ceil(8);
        let max_splits_mem = 128 / m.max(1);
        let target_splits = 38usize.div_ceil(base_tgs.max(1));
        let num_splits = target_splits.min(max_splits_mem).min(16);
        if base_kv >= 512 && num_splits >= 2 {
            self.encode_full_attn_prefill_splitk(
                enc,
                q_all_buf,
                gate_all_buf,
                k_all_buf,
                v_all_buf,
                k_scale_buf,
                v_scale_buf,
                part_out_buf,
                part_m_buf,
                part_l_buf,
                out_all_buf,
                base_kv,
                m,
                num_splits,
                scale,
            );
        } else {
            self.encode_full_attn_prefill(
                enc,
                q_all_buf,
                gate_all_buf,
                k_all_buf,
                v_all_buf,
                k_scale_buf,
                v_scale_buf,
                out_all_buf,
                base_kv,
                m,
                scale,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_attn_prefill_splitk(
        &self,
        enc: &ComputeCommandEncoder,
        q_all_buf: &Buffer,
        gate_all_buf: &Buffer,
        k_all_buf: &Buffer,
        v_all_buf: &Buffer,
        k_scale_buf: &Buffer,
        v_scale_buf: &Buffer,
        part_out_buf: &Buffer,
        part_m_buf: &Buffer,
        part_l_buf: &Buffer,
        out_all_buf: &Buffer,
        base_kv: usize,
        m: usize,
        num_splits: usize,
        scale: f32,
    ) {
        let sp = FullAttnSplitKParams {
            base_kv: base_kv as u32,
            m: m as u32,
            num_splits: num_splits as u32,
            scale,
        };
        enc.set_compute_pipeline_state(&self.pipe_full_attn_prefill_splitk);
        enc.set_input_buffer(0, Some(q_all_buf), 0);
        enc.set_input_buffer(1, Some(k_all_buf), 0);
        enc.set_input_buffer(2, Some(v_all_buf), 0);
        enc.set_input_buffer(3, Some(k_scale_buf), 0);
        enc.set_input_buffer(4, Some(v_scale_buf), 0);
        enc.set_output_buffer(5, Some(part_out_buf), 0);
        enc.set_output_buffer(6, Some(part_m_buf), 0);
        enc.set_output_buffer(7, Some(part_l_buf), 0);
        enc.set_bytes(8, &sp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2,
                height: m.div_ceil(8),
                depth: num_splits,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_full_attn_prefill_splitk_red);
        enc.set_input_buffer(0, Some(part_out_buf), 0);
        enc.set_input_buffer(1, Some(part_m_buf), 0);
        enc.set_input_buffer(2, Some(part_l_buf), 0);
        enc.set_input_buffer(3, Some(gate_all_buf), 0);
        enc.set_output_buffer(4, Some(out_all_buf), 0);
        enc.set_bytes(5, &sp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 16,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// GQA-Shared Split-K FlashDecoding for single-token `M = 1` full attention with TileKV §3.3
    /// Engine-Native INT8 KV: 8 Q heads share 1 `char4` KV load x `num_splits`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_attn_decode_gqa(
        &self,
        enc: &ComputeCommandEncoder,
        q_buf: &Buffer,
        gate_buf: &Buffer,
        k_buf: &Buffer,
        v_buf: &Buffer,
        k_scale_buf: &Buffer,
        v_scale_buf: &Buffer,
        part_out_buf: &Buffer,
        part_m_buf: &Buffer,
        part_l_buf: &Buffer,
        out_buf: &Buffer,
        kv_len: usize,
        scale: f32,
    ) {
        let num_splits: usize = if kv_len >= 1024 {
            32
        } else if kv_len >= 256 {
            16
        } else if kv_len >= 64 {
            8
        } else {
            1
        };
        let dp = FullAttnDecodeParams {
            kv_len: kv_len as u32,
            num_splits: num_splits as u32,
            scale,
        };
        enc.set_compute_pipeline_state(&self.pipe_full_attn_dec_split);
        enc.set_input_buffer(0, Some(q_buf), 0);
        enc.set_input_buffer(1, Some(k_buf), 0);
        enc.set_input_buffer(2, Some(v_buf), 0);
        enc.set_input_buffer(3, Some(k_scale_buf), 0);
        enc.set_input_buffer(4, Some(v_scale_buf), 0);
        enc.set_output_buffer(5, Some(part_out_buf), 0);
        enc.set_output_buffer(6, Some(part_m_buf), 0);
        enc.set_output_buffer(7, Some(part_l_buf), 0);
        enc.set_bytes(8, &dp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2,
                height: num_splits,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_full_attn_dec_red);
        enc.set_input_buffer(0, Some(part_out_buf), 0);
        enc.set_input_buffer(1, Some(part_m_buf), 0);
        enc.set_input_buffer(2, Some(part_l_buf), 0);
        enc.set_input_buffer(3, Some(gate_buf), 0);
        enc.set_output_buffer(4, Some(out_buf), 0);
        enc.set_bytes(5, &dp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 16,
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

    /// Lock-free `char4` TileKV INT8 32-thread Split-K FlashDecoding + fused `o_proj` prerot!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_attn_decode_gqa_fused_prerot(
        &self,
        enc: &ComputeCommandEncoder,
        q_buf: &Buffer,
        gate_buf: &Buffer,
        k_buf: &Buffer,
        v_buf: &Buffer,
        k_scale_buf: &Buffer,
        v_scale_buf: &Buffer,
        part_out_buf: &Buffer,
        part_m_buf: &Buffer,
        part_l_buf: &Buffer,
        o_suh_buf: &Buffer,
        o_suh_off: usize,
        sc_out_buf: &Buffer,
        kv_len: usize,
        scale: f32,
    ) {
        let num_splits: usize = if kv_len >= 1024 {
            32
        } else if kv_len >= 256 {
            16
        } else if kv_len >= 64 {
            8
        } else {
            1
        };
        let dp = FullAttnDecodeParams {
            kv_len: kv_len as u32,
            num_splits: num_splits as u32,
            scale,
        };
        enc.set_compute_pipeline_state(&self.pipe_full_attn_dec_split);
        enc.set_input_buffer(0, Some(q_buf), 0);
        enc.set_input_buffer(1, Some(k_buf), 0);
        enc.set_input_buffer(2, Some(v_buf), 0);
        enc.set_input_buffer(3, Some(k_scale_buf), 0);
        enc.set_input_buffer(4, Some(v_scale_buf), 0);
        enc.set_output_buffer(5, Some(part_out_buf), 0);
        enc.set_output_buffer(6, Some(part_m_buf), 0);
        enc.set_output_buffer(7, Some(part_l_buf), 0);
        enc.set_bytes(8, &dp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2,
                height: num_splits,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_full_attn_dec_red_prerot);
        enc.set_input_buffer(0, Some(part_out_buf), 0);
        enc.set_input_buffer(1, Some(part_m_buf), 0);
        enc.set_input_buffer(2, Some(part_l_buf), 0);
        enc.set_input_buffer(3, Some(gate_buf), 0);
        enc.set_input_buffer(4, Some(o_suh_buf), o_suh_off);
        enc.set_output_buffer(5, Some(sc_out_buf), 0);
        enc.set_bytes(6, &dp);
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
    }

    /// Fused shared-expert prefill MLP (`sh_gate` + `sh_up` + fused `up_post_swiglu_down_prerot` + `sh_down`)
    /// eliminating `sh_up`/`sh_mid` DRAM round-trips and 80 dispatches per prefill chunk!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_stq_spec1_shared_mlp_prefill(
        &self,
        enc: &ComputeCommandEncoder,
        x_buf: &Buffer,
        sc_buf: &Buffer,
        y_raw_buf: &Buffer,
        gate_out_buf: &Buffer,
        out_buf: &Buffer,
        trunk_stq_buf: &Buffer,
        gate_trellis: usize,
        gate_suh: usize,
        gate_svh: usize,
        gate_n: usize,
        up_trellis: usize,
        up_suh: usize,
        up_svh: usize,
        up_n: usize,
        down_trellis: usize,
        down_suh: usize,
        down_svh: usize,
        down_n: usize,
        hidden: usize,
        inter: usize,
        m: usize,
    ) {
        // 1. sh_gate: prerot -> p16 -> post_had -> gate_out_buf
        self.encode_stq_spec1_prefill(
            enc,
            x_buf,
            sc_buf,
            trunk_stq_buf,
            gate_trellis,
            trunk_stq_buf,
            gate_suh,
            trunk_stq_buf,
            gate_svh,
            y_raw_buf,
            gate_out_buf,
            hidden,
            inter,
            gate_n,
            m,
        );

        // 2. sh_up: prerot -> p16 -> y_raw_buf (skip post_had!)
        let pre_up = PreRotParams {
            in_dim: hidden as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_prerot);
        enc.set_input_buffer(0, Some(x_buf), 0);
        enc.set_input_buffer(1, Some(trunk_stq_buf), up_suh);
        enc.set_output_buffer(2, Some(sc_buf), 0);
        enc.set_bytes(3, &pre_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let (mult_up, mask_up) = spec1_w15_params(up_n);
        let sp_up = StqSpec1Params {
            in_dim: hidden as u32,
            out_dim: inter as u32,
            n: up_n as u32,
            m: m as u32,
            mult: mult_up,
            mask: mask_up,
            ksplit: 1,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_spec1_p16);
        enc.set_input_buffer(0, Some(sc_buf), 0);
        enc.set_input_buffer(1, Some(trunk_stq_buf), up_trellis);
        enc.set_output_buffer(2, Some(y_raw_buf), 0);
        enc.set_bytes(3, &sp_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 32,
                height: m.div_ceil(32),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 3. FUSED up post_had + SwiGLU(gate_out, up) + down prerot -> sc_buf!
        let ph_up = PostHadParams {
            out_dim: inter as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_up_swiglu_down);
        enc.set_input_buffer(0, Some(y_raw_buf), 0);
        enc.set_input_buffer(1, Some(gate_out_buf), 0);
        enc.set_input_buffer(2, Some(trunk_stq_buf), up_svh);
        enc.set_input_buffer(3, Some(trunk_stq_buf), down_suh);
        enc.set_output_buffer(4, Some(sc_buf), 0);
        enc.set_bytes(5, &ph_up);
        enc.dispatch_thread_groups(
            MTLSize {
                width: inter / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        // 4. sh_down: p16 -> post_had -> out_buf!
        let (mult_dn, mask_dn) = spec1_w15_params(down_n);
        let sp_dn = StqSpec1Params {
            in_dim: inter as u32,
            out_dim: hidden as u32,
            n: down_n as u32,
            m: m as u32,
            mult: mult_dn,
            mask: mask_dn,
            ksplit: 1,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_spec1_p16);
        enc.set_input_buffer(0, Some(sc_buf), 0);
        enc.set_input_buffer(1, Some(trunk_stq_buf), down_trellis);
        enc.set_output_buffer(2, Some(y_raw_buf), 0);
        enc.set_bytes(3, &sp_dn);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 32,
                height: m.div_ceil(32),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );

        let ph_dn = PostHadParams {
            out_dim: hidden as u32,
            m: m as u32,
        };
        enc.set_compute_pipeline_state(&self.pipe_stq_post_had);
        enc.set_input_buffer(0, Some(y_raw_buf), 0);
        enc.set_input_buffer(1, Some(trunk_stq_buf), down_svh);
        enc.set_output_buffer(2, Some(out_buf), 0);
        enc.set_bytes(3, &ph_dn);
        enc.dispatch_thread_groups(
            MTLSize {
                width: hidden / 128,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes GPU batched Switch-MoE scatter-add + shared expert + HC write directly into `stream4`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_batch_scatter_hc_write(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        sh_out_buf: &Buffer,
        sh_gate_1_buf: &Buffer,
        exp_out_buf: &Buffer,
        tok_slots_buf: &Buffer,
        tok_weights_buf: &Buffer,
        inj_buf: &Buffer,
        m: usize,
        active_k: usize,
    ) {
        let ak = active_k.clamp(1, 8) as u32;
        enc.set_compute_pipeline_state(&self.pipe_moe_batch_scatter);
        enc.set_output_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(sh_out_buf), 0);
        enc.set_input_buffer(2, Some(sh_gate_1_buf), 0);
        enc.set_input_buffer(3, Some(exp_out_buf), 0);
        enc.set_input_buffer(4, Some(tok_slots_buf), 0);
        enc.set_input_buffer(5, Some(tok_weights_buf), 0);
        enc.set_input_buffer(6, Some(inj_buf), 0);
        enc.set_bytes(7, &ak);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 2048 / 256,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes a GPU-side copy of `n` `f32` elements from `src` to `dst` inside the active encoder.
    pub fn encode_copy_f32(
        &self,
        enc: &ComputeCommandEncoder,
        src: &Buffer,
        dst: &Buffer,
        n: usize,
    ) {
        let nu = n as u32;
        enc.set_compute_pipeline_state(&self.pipe_copy_f32);
        enc.set_input_buffer(0, Some(src), 0);
        enc.set_output_buffer(1, Some(dst), 0);
        enc.set_bytes(2, &nu);
        enc.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(256),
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

    /// Encodes GPU `loop_entry` (norm_cat -> bf16_nn_rank128 -> fused apply) directly into `out_buf`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_loop_entry(
        &self,
        enc: &ComputeCommandEncoder,
        prev_s_buf: &Buffer,
        anchor_buf: &Buffer,
        ls_buf: &Buffer,
        norm_s_off: usize,
        norm_a_off: usize,
        a_t_off: usize,
        b_t_off: usize,
        gs_off: usize,
        gm_off: usize,
        ns_buf: &Buffer,
        cat_buf: &Buffer,
        mid_buf: &Buffer,
        delta_buf: &Buffer,
        out_buf: &Buffer,
        m: usize,
        eps: f32,
    ) {
        let lp = LoopParams {
            m: m as u32,
            k: 16384,
            eps,
        };
        enc.set_compute_pipeline_state(&self.pipe_loop_entry_norm);
        enc.set_input_buffer(0, Some(prev_s_buf), 0);
        enc.set_input_buffer(1, Some(anchor_buf), 0);
        enc.set_input_buffer(2, Some(ls_buf), norm_s_off);
        enc.set_input_buffer(3, Some(ls_buf), norm_a_off);
        enc.set_output_buffer(4, Some(ns_buf), 0);
        enc.set_output_buffer(5, Some(cat_buf), 0);
        enc.set_bytes(6, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_bf16_nn_r128);
        enc.set_input_buffer(0, Some(cat_buf), 0);
        enc.set_input_buffer(1, Some(ls_buf), a_t_off);
        enc.set_output_buffer(2, Some(mid_buf), 0);
        enc.set_bytes(3, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: m.div_ceil(16),
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_bf16_nn_out8192);
        enc.set_input_buffer(0, Some(mid_buf), 0);
        enc.set_input_buffer(1, Some(ls_buf), b_t_off);
        enc.set_output_buffer(2, Some(delta_buf), 0);
        enc.set_bytes(3, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 8192 / 32,
                height: m.div_ceil(16),
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_loop_entry_blend);
        enc.set_input_buffer(0, Some(anchor_buf), 0);
        enc.set_input_buffer(1, Some(ns_buf), 0);
        enc.set_input_buffer(2, Some(delta_buf), 0);
        enc.set_input_buffer(3, Some(ls_buf), gs_off);
        enc.set_input_buffer(4, Some(ls_buf), gm_off);
        enc.set_output_buffer(5, Some(out_buf), 0);
        enc.set_bytes(6, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes GPU `loop_mixer` (norm -> bf16_nn_rank128 -> bf16_nn_out8192 -> in-place blend).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_loop_mixer(
        &self,
        enc: &ComputeCommandEncoder,
        stream4_buf: &Buffer,
        prev_exit_buf: &Buffer,
        ls_buf: &Buffer,
        norm_off: usize,
        a_t_off: usize,
        b_t_off: usize,
        kappa_off: usize,
        gamma_off: usize,
        normed_buf: &Buffer,
        mid_buf: &Buffer,
        delta_buf: &Buffer,
        m: usize,
        eps: f32,
    ) {
        let lp = LoopParams {
            m: m as u32,
            k: 8192,
            eps,
        };
        enc.set_compute_pipeline_state(&self.pipe_loop_mixer_norm);
        enc.set_input_buffer(0, Some(prev_exit_buf), 0);
        enc.set_input_buffer(1, Some(ls_buf), norm_off);
        enc.set_output_buffer(2, Some(normed_buf), 0);
        enc.set_bytes(3, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_bf16_nn_r128);
        enc.set_input_buffer(0, Some(normed_buf), 0);
        enc.set_input_buffer(1, Some(ls_buf), a_t_off);
        enc.set_output_buffer(2, Some(mid_buf), 0);
        enc.set_bytes(3, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: m.div_ceil(16),
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_bf16_nn_out8192);
        enc.set_input_buffer(0, Some(mid_buf), 0);
        enc.set_input_buffer(1, Some(ls_buf), b_t_off);
        enc.set_output_buffer(2, Some(delta_buf), 0);
        enc.set_bytes(3, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 8192 / 32,
                height: m.div_ceil(16),
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_loop_mixer_blend);
        enc.set_output_buffer(0, Some(stream4_buf), 0);
        enc.set_input_buffer(1, Some(delta_buf), 0);
        enc.set_input_buffer(2, Some(ls_buf), kappa_off);
        enc.set_input_buffer(3, Some(ls_buf), gamma_off);
        enc.set_bytes(4, &lp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encodes zero-flush single-token Full-Attention Q/K RMSNorm + partial RoPE + direct KV append!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_attn_qkv_rope_batch(
        &self,
        enc: &ComputeCommandEncoder,
        qkv_buf: &Buffer,
        k_in_buf: &Buffer,
        v_in_buf: &Buffer,
        trunk_buf: &Buffer,
        q_norm_off: usize,
        k_norm_off: usize,
        q_out_buf: &Buffer,
        gate_out_buf: &Buffer,
        k_cache_buf: &Buffer,
        v_cache_buf: &Buffer,
        k_scale_buf: &Buffer,
        v_scale_buf: &Buffer,
        start_pos: usize,
        base_kv: usize,
        m: usize,
        eps: f32,
        rope_theta: f32,
    ) {
        let pp = FullAttnPrepParams {
            pos: start_pos as u32,
            kv_idx: base_kv as u32,
            eps,
            rope_theta: -rope_theta.log2() / 64.0,
            skip_gate: 0,
        };
        enc.set_compute_pipeline_state(&self.pipe_full_attn_prep);
        enc.set_input_buffer(0, Some(qkv_buf), 0);
        enc.set_input_buffer(1, Some(k_in_buf), 0);
        enc.set_input_buffer(2, Some(v_in_buf), 0);
        enc.set_input_buffer(3, Some(trunk_buf), q_norm_off);
        enc.set_input_buffer(4, Some(trunk_buf), k_norm_off);
        enc.set_output_buffer(5, Some(q_out_buf), 0);
        enc.set_output_buffer(6, Some(gate_out_buf), 0);
        enc.set_output_buffer(7, Some(k_cache_buf), 0);
        enc.set_output_buffer(8, Some(v_cache_buf), 0);
        enc.set_output_buffer(9, Some(k_scale_buf), 0);
        enc.set_output_buffer(10, Some(v_scale_buf), 0);
        enc.set_bytes(11, &pp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 18,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_full_attn_qkv_rope_append(
        &self,
        enc: &ComputeCommandEncoder,
        qkv_buf: &Buffer,
        k_in_buf: &Buffer,
        v_in_buf: &Buffer,
        trunk_buf: &Buffer,
        q_norm_off: usize,
        k_norm_off: usize,
        q_out_buf: &Buffer,
        gate_out_buf: &Buffer,
        k_cache_buf: &Buffer,
        v_cache_buf: &Buffer,
        k_scale_buf: &Buffer,
        v_scale_buf: &Buffer,
        pos: usize,
        kv_idx: usize,
        eps: f32,
        rope_theta: f32,
        skip_gate: bool,
    ) {
        let pp = FullAttnPrepParams {
            pos: pos as u32,
            kv_idx: kv_idx as u32,
            eps,
            rope_theta: -rope_theta.log2() / 64.0,
            skip_gate: u32::from(skip_gate),
        };
        enc.set_compute_pipeline_state(&self.pipe_full_attn_prep);
        enc.set_input_buffer(0, Some(qkv_buf), 0);
        enc.set_input_buffer(1, Some(k_in_buf), 0);
        enc.set_input_buffer(2, Some(v_in_buf), 0);
        enc.set_input_buffer(3, Some(trunk_buf), q_norm_off);
        enc.set_input_buffer(4, Some(trunk_buf), k_norm_off);
        enc.set_output_buffer(5, Some(q_out_buf), 0);
        enc.set_output_buffer(6, Some(gate_out_buf), 0);
        enc.set_output_buffer(7, Some(k_cache_buf), 0);
        enc.set_output_buffer(8, Some(v_cache_buf), 0);
        enc.set_output_buffer(9, Some(k_scale_buf), 0);
        enc.set_output_buffer(10, Some(v_scale_buf), 0);
        enc.set_bytes(11, &pp);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 18,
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

    /// 2-stage GPU argmax over `logits[0..m, 0..n]` -> writes `m` winning `u32` indices to `out_idx_buf[0..m]`.
    /// `part_vals_buf` and `part_idxs_buf` must be at least `m * 256 * 4` bytes each.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_argmax_batch_f32(
        &self,
        enc: &ComputeCommandEncoder,
        logits_buf: &Buffer,
        part_vals_buf: &Buffer,
        part_idxs_buf: &Buffer,
        out_idx_buf: &Buffer,
        n: usize,
        m: usize,
    ) {
        let n_u32 = n as u32;
        enc.set_compute_pipeline_state(&self.pipe_argmax_s1);
        enc.set_input_buffer(0, Some(logits_buf), 0);
        enc.set_output_buffer(1, Some(part_vals_buf), 0);
        enc.set_output_buffer(2, Some(part_idxs_buf), 0);
        enc.set_bytes(3, &n_u32);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 256,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        enc.set_compute_pipeline_state(&self.pipe_argmax_s2);
        enc.set_input_buffer(0, Some(part_vals_buf), 0);
        enc.set_input_buffer(1, Some(part_idxs_buf), 0);
        enc.set_output_buffer(2, Some(out_idx_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 1,
                height: m,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// 2-stage GPU argmax over a single `logits[0..n]` row.
    pub fn encode_argmax_f32(
        &self,
        enc: &ComputeCommandEncoder,
        logits_buf: &Buffer,
        part_vals_buf: &Buffer,
        part_idxs_buf: &Buffer,
        out_idx_buf: &Buffer,
        n: usize,
    ) {
        self.encode_argmax_batch_f32(
            enc,
            logits_buf,
            part_vals_buf,
            part_idxs_buf,
            out_idx_buf,
            n,
            1,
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

            let partials_buf = gpu.alloc_shared(16 * out_dim * 4).unwrap();
            let cmd = gpu.new_command_buffer().unwrap();
            let enc = cmd.compute_command_encoder_no_fence();
            match cb {
                StqCodebook::Spec1W15 => gpu.encode_stq_spec1(
                    &enc,
                    &x_buf,
                    0,
                    &sc_buf,
                    &tr_buf,
                    0,
                    &su_buf,
                    0,
                    &sv_buf,
                    0,
                    &y_buf,
                    0,
                    Some((&partials_buf, 0)),
                    in_dim,
                    out_dim,
                    n,
                    m,
                ),
                StqCodebook::Pair1W16 => gpu.encode_stq_pair1(
                    &enc,
                    &x_buf,
                    0,
                    &sc_buf,
                    0,
                    &tr_buf,
                    0,
                    &su_buf,
                    0,
                    &sv_buf,
                    0,
                    &y_buf,
                    0,
                    Some((&partials_buf, 0)),
                    in_dim,
                    out_dim,
                    n,
                    m,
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
    fn metal_stq_prefill16_matches_cpu_reference() {
        let gpu = MetalGpuContext::new().expect("Metal GPU init");
        let mut rng = Rng::seed_from_u64(999);
        let in_dim = 256;
        let out_dim = 256;
        let m = 20;

        let x: Vec<f32> = (0..m * in_dim).map(|_| rng.next_normal()).collect();
        let x_buf = gpu.upload_f32(&x).unwrap();
        let sc_buf = gpu.alloc_shared(m * in_dim * 4).unwrap();
        let y_raw_buf = gpu.alloc_shared(m * out_dim * 4).unwrap();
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

            let tr_buf = gpu
                .upload_bytes(
                    &trellis
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let su_buf = gpu
                .upload_bytes(&suh.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();
            let sv_buf = gpu
                .upload_bytes(&svh.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();

            let cmd = gpu.new_command_buffer().unwrap();
            let enc = cmd.compute_command_encoder_no_fence();
            match cb {
                StqCodebook::Spec1W15 => gpu.encode_stq_spec1_prefill(
                    &enc, &x_buf, &sc_buf, &tr_buf, 0, &su_buf, 0, &sv_buf, 0, &y_raw_buf, &y_buf,
                    in_dim, out_dim, n, m,
                ),
                StqCodebook::Pair1W16 => gpu.encode_stq_pair1_prefill(
                    &enc, &x_buf, 0, &sc_buf, &tr_buf, 0, &su_buf, 0, &sv_buf, 0, &y_raw_buf,
                    &y_buf, 0, in_dim, out_dim, n, m,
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
                    max_diff = max_diff.max((y_gpu[row * out_dim + j] - y_cpu[j]).abs());
                }
            }
            assert!(
                max_diff < 1e-3,
                "prefill16 GPU vs CPU mismatch for {cb:?}: max_diff = {max_diff}"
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

    #[test]
    #[ignore]
    fn bench_prefill_kernels_m128() {
        let gpu = MetalGpuContext::new().expect("Metal GPU");
        let m = 128usize;
        let x = gpu.alloc_shared(m * 8192 * 4).unwrap();
        let sc = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let y_raw = gpu.alloc_shared(m * 8192 * 4).unwrap();
        let y = gpu.alloc_shared(m * 8192 * 4).unwrap();
        let tr = gpu
            .alloc_shared((2048 / 16) * (8192 / 16) * 96 * 2)
            .unwrap();
        let suh = gpu.alloc_shared(8192 * 2).unwrap();
        let svh = gpu.alloc_shared(8192 * 2).unwrap();

        // Warmup
        let run_stq = |in_d: usize, out_d: usize| -> f64 {
            let t0 = std::time::Instant::now();
            let cmd = gpu.new_command_buffer().unwrap();
            let enc = cmd.compute_command_encoder_no_fence();
            gpu.encode_stq_spec1_prefill(
                &enc, &x, &sc, &tr, 0, &suh, 0, &svh, 0, &y_raw, &y, in_d, out_d, 96, m,
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let _ = run_stq(2048, 8192);
        let t_qkv = run_stq(2048, 8192);
        let t_z = run_stq(2048, 4096);
        let t_out = run_stq(4096, 2048);

        // Benchmark mlx_8bit (hc_down 8192->256 and hc_up 256->8192)
        let w8 = gpu.alloc_shared(8192 * 256).unwrap();
        let s8 = gpu.alloc_shared(8192 * 256 / 32).unwrap();
        let b8 = gpu.alloc_shared(8192 * 256 / 32).unwrap();
        let run_mlx = |in_d: usize, out_d: usize| -> f64 {
            let t0 = std::time::Instant::now();
            let cmd = gpu.new_command_buffer().unwrap();
            let enc = cmd.compute_command_encoder_no_fence();
            gpu.encode_mlx_8bit(
                &enc, &x, 0, &w8, 0, &s8, 0, &b8, 0, &y, 0, in_d, out_d, m, 1.0,
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let _ = run_mlx(8192, 256);
        let t_hcd = run_mlx(8192, 256);
        let t_hcu = run_mlx(256, 8192);

        // Benchmark gdn_seq (M=128)
        let qkv = gpu.alloc_shared(m * 8192 * 4).unwrap();
        let qkv_norm = gpu.alloc_shared(m * 8192 * 4).unwrap();
        let z = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let a = gpu.alloc_shared(m * 32 * 4).unwrap();
        let b = gpu.alloc_shared(m * 32 * 4).unwrap();
        let cw = gpu.alloc_shared(8192 * 4 * 2).unwrap();
        let conv = gpu.alloc_shared(4 * 8192 * 4).unwrap();
        let state = gpu.alloc_shared(32 * 128 * 128 * 4).unwrap();
        let run_gdn = || -> f64 {
            let t0 = std::time::Instant::now();
            let cmd = gpu.new_command_buffer().unwrap();
            let enc = cmd.compute_command_encoder_no_fence();
            gpu.encode_gdn_seq(
                &enc, &qkv, &qkv_norm, &z, &a, &b, &cw, 0, 0, 0, 0, &conv, &state, &y, m, 1e-6,
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let _ = run_gdn();
        let t_gdn = run_gdn();

        println!(
            "M=128 MICROBENCH (x72 layers): stq_qkv={t_qkv:.2}ms ({:.0}ms) stq_z={t_z:.2}ms ({:.0}ms) stq_out={t_out:.2}ms ({:.0}ms) | hc_down={t_hcd:.2}ms ({:.0}ms) hc_up={t_hcu:.2}ms ({:.0}ms) | gdn_seq={t_gdn:.2}ms ({:.0}ms)",
            t_qkv * 54.0,
            t_z * 54.0,
            t_out * 54.0,
            t_hcd * 144.0,
            t_hcu * 144.0,
            t_gdn * 54.0,
        );
    }

    #[test]
    fn test_gdn_chunked_matches_seq() {
        let gpu = MetalGpuContext::new().expect("Metal GPU init");
        // Test non-multiple-of-32 length M=67 (3 chunks: 32, 32, 3) with non-zero initial state_s!
        let m = 67usize;
        let num_chunks = m.div_ceil(32);

        let qkv = gpu.alloc_shared(m * 8192 * 4).unwrap();
        let qkv_norm = gpu.alloc_shared(m * 8192 * 4).unwrap();
        let z = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let a = gpu.alloc_shared(m * 32 * 4).unwrap();
        let b = gpu.alloc_shared(m * 32 * 4).unwrap();

        // Pack conv_w [8192*4] + a_log [32] + dt_bias [32] + norm_w [128] in BF16 inside one trunk buf
        let conv_w_off = 0usize;
        let a_log_off = 8192 * 4 * 2;
        let dt_bias_off = a_log_off + 32 * 2;
        let norm_w_off = dt_bias_off + 32 * 2;
        let trunk = gpu.alloc_shared(norm_w_off + 128 * 2).unwrap();

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / (1u32 << 24) as f32;
            u * 2.0 - 1.0
        };

        let qkv_host: Vec<f32> = (0..m * 8192).map(|_| next_f() * 0.5).collect();
        let z_host: Vec<f32> = (0..m * 4096).map(|_| next_f() * 0.5).collect();
        let a_host: Vec<f32> = (0..m * 32).map(|_| next_f() * 1.5 - 1.0).collect();
        let b_host: Vec<f32> = (0..m * 32).map(|_| next_f() * 1.5).collect();
        let init_conv: Vec<f32> = (0..4 * 8192).map(|_| next_f() * 0.3).collect();
        let init_state: Vec<f32> = (0..32 * 128 * 128).map(|_| next_f() * 0.2).collect();

        let to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let trunk_bf16: Vec<u16> = (0..(norm_w_off / 2 + 128))
            .map(|i| {
                if i * 2 >= norm_w_off {
                    to_bf16(0.8 + 0.4 * next_f())
                } else if i * 2 >= a_log_off && i * 2 < dt_bias_off {
                    to_bf16(-1.5 + next_f())
                } else {
                    to_bf16(next_f() * 0.4)
                }
            })
            .collect();

        MetalGpuContext::write_f32(&qkv, &qkv_host);
        MetalGpuContext::write_f32(&z, &z_host);
        MetalGpuContext::write_f32(&a, &a_host);
        MetalGpuContext::write_f32(&b, &b_host);
        MetalGpuContext::write_slice(&trunk, &trunk_bf16);

        let conv_seq = gpu.alloc_shared(4 * 8192 * 4).unwrap();
        let state_seq = gpu.alloc_shared(32 * 128 * 128 * 4).unwrap();
        let y_seq = gpu.alloc_shared(m * 4096 * 4).unwrap();
        MetalGpuContext::write_f32(&conv_seq, &init_conv);
        MetalGpuContext::write_f32(&state_seq, &init_state);

        let conv_chk = gpu.alloc_shared(4 * 8192 * 4).unwrap();
        let state_chk = gpu.alloc_shared(32 * 128 * 128 * 4).unwrap();
        let y_chk = gpu.alloc_shared(m * 4096 * 4).unwrap();
        MetalGpuContext::write_f32(&conv_chk, &init_conv);
        MetalGpuContext::write_f32(&state_chk, &init_state);

        let w_buf = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let u_buf = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let ks_buf = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let mc_buf = gpu.alloc_shared(num_chunks * 32 * 1024 * 4).unwrap();
        let gc_buf = gpu.alloc_shared(num_chunks * 32 * 32 * 4).unwrap();

        let cmd = gpu.new_command_buffer().unwrap();
        let enc = cmd.compute_command_encoder_no_fence();
        gpu.encode_gdn_seq(
            &enc,
            &qkv,
            &qkv_norm,
            &z,
            &a,
            &b,
            &trunk,
            conv_w_off,
            a_log_off,
            dt_bias_off,
            norm_w_off,
            &conv_seq,
            &state_seq,
            &y_seq,
            m,
            1e-6,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        let cmd2 = gpu.new_command_buffer().unwrap();
        let enc2 = cmd2.compute_command_encoder_no_fence();
        gpu.encode_gdn_chunked(
            &enc2,
            &qkv,
            &qkv_norm,
            &z,
            &a,
            &b,
            &trunk,
            conv_w_off,
            a_log_off,
            dt_bias_off,
            norm_w_off,
            &conv_chk,
            &state_chk,
            &y_chk,
            &w_buf,
            &u_buf,
            &ks_buf,
            &mc_buf,
            &gc_buf,
            m,
            1e-6,
        );
        enc2.end_encoding();
        cmd2.commit();
        cmd2.wait_until_completed();

        let ys = MetalGpuContext::read_f32(&y_seq, m * 4096);
        let yc = MetalGpuContext::read_f32(&y_chk, m * 4096);
        let max_y_diff = ys
            .iter()
            .zip(yc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let ss = MetalGpuContext::read_f32(&state_seq, 32 * 128 * 128);
        let sc = MetalGpuContext::read_f32(&state_chk, 32 * 128 * 128);
        let max_s_diff = ss
            .iter()
            .zip(sc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_y_diff < 1e-4,
            "chunked GDN y mismatch vs seq: max_diff={max_y_diff}"
        );
        assert!(
            max_s_diff < 1e-4,
            "chunked GDN state_s mismatch vs seq: max_diff={max_s_diff}"
        );
    }

    #[test]
    fn metal_tilekv_int8_attn_matches_cpu_ref() {
        let gpu = MetalGpuContext::new().expect("Metal GPU required");
        let mut seed: u64 = 0x51a7_cafe_1234_5678;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32);
            u * 2.0 - 1.0
        };

        let base_kv = 40usize;
        let m = 27usize;
        let total_kv = base_kv + m;
        let scale = 1.0f32 / (256.0f32).sqrt();

        let q_host: Vec<f32> = (0..m * 4096).map(|_| next_f() * 0.5).collect();
        let g_host: Vec<f32> = (0..m * 4096).map(|_| next_f()).collect();
        let k_f32: Vec<f32> = (0..total_kv * 512).map(|_| next_f() * 1.5).collect();
        let v_f32: Vec<f32> = (0..total_kv * 512).map(|_| next_f() * 1.5).collect();

        let q_buf = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let g_buf = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let k_buf = gpu.alloc_shared(total_kv * 512).unwrap();
        let v_buf = gpu.alloc_shared(total_kv * 512).unwrap();
        let ks_buf = gpu.alloc_shared(total_kv * 32).unwrap();
        let vs_buf = gpu.alloc_shared(total_kv * 32).unwrap();
        let out_pf = gpu.alloc_shared(m * 4096 * 4).unwrap();
        MetalGpuContext::write_f32(&q_buf, &q_host);
        MetalGpuContext::write_f32(&g_buf, &g_host);
        MetalGpuContext::write_kv_i8_from_f32_at(&k_buf, &ks_buf, 0, &k_f32);
        MetalGpuContext::write_kv_i8_from_f32_at(&v_buf, &vs_buf, 0, &v_f32);

        // Run batched prefill kernel
        let cmd = gpu.new_command_buffer().unwrap();
        let enc = cmd.compute_command_encoder_no_fence();
        gpu.encode_full_attn_prefill(
            &enc, &q_buf, &g_buf, &k_buf, &v_buf, &ks_buf, &vs_buf, &out_pf, base_kv, m, scale,
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        let pf_out = MetalGpuContext::read_f32(&out_pf, m * 4096);

        // Run single-token decode kernel for last token (tok = m - 1, kv_len = total_kv)
        let q1 = gpu.alloc_shared(4096 * 4).unwrap();
        let g1 = gpu.alloc_shared(4096 * 4).unwrap();
        let part_out = gpu.alloc_shared(32 * 4096 * 4).unwrap();
        let part_m = gpu.alloc_shared(32 * 16 * 4).unwrap();
        let part_l = gpu.alloc_shared(32 * 16 * 4).unwrap();
        let out_dec = gpu.alloc_shared(4096 * 4).unwrap();
        MetalGpuContext::write_f32(&q1, &q_host[(m - 1) * 4096..]);
        MetalGpuContext::write_f32(&g1, &g_host[(m - 1) * 4096..]);
        let cmd2 = gpu.new_command_buffer().unwrap();
        let enc2 = cmd2.compute_command_encoder_no_fence();
        gpu.encode_full_attn_decode_gqa(
            &enc2, &q1, &g1, &k_buf, &v_buf, &ks_buf, &vs_buf, &part_out, &part_m, &part_l,
            &out_dec, total_kv, scale,
        );
        enc2.end_encoding();
        cmd2.commit();
        cmd2.wait_until_completed();
        let dec_out = MetalGpuContext::read_f32(&out_dec, 4096);

        let max_pf_vs_dec = pf_out[(m - 1) * 4096..]
            .iter()
            .zip(dec_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_pf_vs_dec < 1e-4,
            "TileKV INT8 prefill vs decode mismatch: max_diff={max_pf_vs_dec}"
        );

        // Also verify num_splits = 1 (base_kv = 0, m = 27) + full_attn_qkv_rope_append parity
        let q_buf2 = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let g_buf2 = gpu.alloc_shared(m * 4096 * 4).unwrap();
        let out_pf2 = gpu.alloc_shared(m * 4096 * 4).unwrap();
        MetalGpuContext::write_f32(&q_buf2, &q_host);
        MetalGpuContext::write_f32(&g_buf2, &g_host);
        let cmd3 = gpu.new_command_buffer().unwrap();
        let enc3 = cmd3.compute_command_encoder_no_fence();
        gpu.encode_full_attn_prefill(
            &enc3, &q_buf2, &g_buf2, &k_buf, &v_buf, &ks_buf, &vs_buf, &out_pf2, 0, m, scale,
        );
        enc3.end_encoding();
        cmd3.commit();
        cmd3.wait_until_completed();
        let pf2_out = MetalGpuContext::read_f32(&out_pf2, m * 4096);

        let cmd4 = gpu.new_command_buffer().unwrap();
        let enc4 = cmd4.compute_command_encoder_no_fence();
        gpu.encode_full_attn_decode_gqa(
            &enc4, &q1, &g1, &k_buf, &v_buf, &ks_buf, &vs_buf, &part_out, &part_m, &part_l,
            &out_dec, m, scale,
        );
        enc4.end_encoding();
        cmd4.commit();
        cmd4.wait_until_completed();
        let dec2_out = MetalGpuContext::read_f32(&out_dec, 4096);
        let max_sp1 = pf2_out[(m - 1) * 4096..]
            .iter()
            .zip(dec2_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_sp1 < 1e-4,
            "TileKV INT8 prefill vs decode (num_splits=1) mismatch: max_diff={max_sp1}"
        );

        // Also verify TileKV §3.2 Prefix-Split Hit Attention (base_kv = 2048, m = 16, num_splits = 8)
        let h_base = 2048usize;
        let h_m = 16usize;
        let h_tot = h_base + h_m;
        let h_q: Vec<f32> = (0..h_m * 4096).map(|_| next_f() * 0.5).collect();
        let h_g: Vec<f32> = (0..h_m * 4096).map(|_| next_f()).collect();
        let h_k: Vec<f32> = (0..h_tot * 512).map(|_| next_f() * 1.5).collect();
        let h_v: Vec<f32> = (0..h_tot * 512).map(|_| next_f() * 1.5).collect();
        let hq_buf = gpu.alloc_shared(h_m * 4096 * 4).unwrap();
        let hg_buf = gpu.alloc_shared(h_m * 4096 * 4).unwrap();
        let hk_buf = gpu.alloc_shared(h_tot * 512).unwrap();
        let hv_buf = gpu.alloc_shared(h_tot * 512).unwrap();
        let hks_buf = gpu.alloc_shared(h_tot * 32).unwrap();
        let hvs_buf = gpu.alloc_shared(h_tot * 32).unwrap();
        let h_po = gpu.alloc_shared(128 * 4096 * 4).unwrap();
        let h_pm = gpu.alloc_shared(128 * 16 * 4).unwrap();
        let h_pl = gpu.alloc_shared(128 * 16 * 4).unwrap();
        let h_out_ref = gpu.alloc_shared(h_m * 4096 * 4).unwrap();
        let h_out_sp = gpu.alloc_shared(h_m * 4096 * 4).unwrap();
        MetalGpuContext::write_f32(&hq_buf, &h_q);
        MetalGpuContext::write_f32(&hg_buf, &h_g);
        MetalGpuContext::write_kv_i8_from_f32_at(&hk_buf, &hks_buf, 0, &h_k);
        MetalGpuContext::write_kv_i8_from_f32_at(&hv_buf, &hvs_buf, 0, &h_v);

        let c_ref = gpu.new_command_buffer().unwrap();
        let e_ref = c_ref.compute_command_encoder_no_fence();
        gpu.encode_full_attn_prefill(
            &e_ref, &hq_buf, &hg_buf, &hk_buf, &hv_buf, &hks_buf, &hvs_buf, &h_out_ref, h_base,
            h_m, scale,
        );
        e_ref.end_encoding();
        c_ref.commit();
        c_ref.wait_until_completed();

        let c_sp = gpu.new_command_buffer().unwrap();
        let e_sp = c_sp.compute_command_encoder_no_fence();
        gpu.encode_full_attn_prefill_auto(
            &e_sp, &hq_buf, &hg_buf, &hk_buf, &hv_buf, &hks_buf, &hvs_buf, &h_po, &h_pm, &h_pl,
            &h_out_sp, h_base, h_m, scale,
        );
        e_sp.end_encoding();
        c_sp.commit();
        c_sp.wait_until_completed();

        let ref_v = MetalGpuContext::read_f32(&h_out_ref, h_m * 4096);
        let sp_v = MetalGpuContext::read_f32(&h_out_sp, h_m * 4096);
        let max_hit_diff = ref_v
            .iter()
            .zip(sp_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_hit_diff < 1e-4,
            "TileKV Split-K Hit Attention mismatch vs single-pass: max_diff={max_hit_diff}"
        );
    }

    #[test]
    #[ignore]
    fn bench_tilekv_hit_attention() {
        let gpu = MetalGpuContext::new().expect("Metal GPU required");
        let base_kv = 12_288usize;
        let max_m = 64usize;
        let tot = base_kv + max_m;
        let scale = 1.0f32 / (256.0f32).sqrt();
        let q_buf = gpu.alloc_shared(max_m * 4096 * 4).unwrap();
        let g_buf = gpu.alloc_shared(max_m * 4096 * 4).unwrap();
        let k_buf = gpu.alloc_shared(tot * 512).unwrap();
        let v_buf = gpu.alloc_shared(tot * 512).unwrap();
        let ks_buf = gpu.alloc_shared(tot * 32).unwrap();
        let vs_buf = gpu.alloc_shared(tot * 32).unwrap();
        let po = gpu.alloc_shared(128 * 4096 * 4).unwrap();
        let pm = gpu.alloc_shared(128 * 16 * 4).unwrap();
        let pl = gpu.alloc_shared(128 * 16 * 4).unwrap();
        let out_buf = gpu.alloc_shared(max_m * 4096 * 4).unwrap();

        for &m in &[8usize, 16, 32, 64] {
            // Warmup
            for _ in 0..3 {
                let c = gpu.new_command_buffer().unwrap();
                let e = c.compute_command_encoder_no_fence();
                gpu.encode_full_attn_prefill(
                    &e, &q_buf, &g_buf, &k_buf, &v_buf, &ks_buf, &vs_buf, &out_buf, base_kv, m,
                    scale,
                );
                e.end_encoding();
                c.commit();
                c.wait_until_completed();
            }
            let iters = 20usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let c = gpu.new_command_buffer().unwrap();
                let e = c.compute_command_encoder_no_fence();
                gpu.encode_full_attn_prefill(
                    &e, &q_buf, &g_buf, &k_buf, &v_buf, &ks_buf, &vs_buf, &out_buf, base_kv, m,
                    scale,
                );
                e.end_encoding();
                c.commit();
                c.wait_until_completed();
            }
            let ms_single = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            for _ in 0..3 {
                let c = gpu.new_command_buffer().unwrap();
                let e = c.compute_command_encoder_no_fence();
                gpu.encode_full_attn_prefill_auto(
                    &e, &q_buf, &g_buf, &k_buf, &v_buf, &ks_buf, &vs_buf, &po, &pm, &pl, &out_buf,
                    base_kv, m, scale,
                );
                e.end_encoding();
                c.commit();
                c.wait_until_completed();
            }
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let c = gpu.new_command_buffer().unwrap();
                let e = c.compute_command_encoder_no_fence();
                gpu.encode_full_attn_prefill_auto(
                    &e, &q_buf, &g_buf, &k_buf, &v_buf, &ks_buf, &vs_buf, &po, &pm, &pl, &out_buf,
                    base_kv, m, scale,
                );
                e.end_encoding();
                c.commit();
                c.wait_until_completed();
            }
            let ms_split = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            println!(
                "TILEKV HIT (base_kv={base_kv}, M={m:2}): single_pass={ms_single:.3}ms | splitk_auto={ms_split:.3}ms | speedup={:.2}x (10L saved={:.1}ms)",
                ms_single / ms_split,
                (ms_single - ms_split) * 10.0,
            );
        }
    }
}
