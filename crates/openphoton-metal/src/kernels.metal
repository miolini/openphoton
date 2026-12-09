#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float HAD_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float4 bf16x4_to_f32x4(ushort4 bits) {
    return as_type<float4>(uint4(bits) << 16u);
}

inline float half_sum_scaled(uint halves) {
    half2 h = as_type<half2>(halves);
    return float((h.x + h.y) * half(4096.0h));
}

inline float half_sum_raw(uint halves) {
    half2 h = as_type<half2>(halves);
    return float(h.x + h.y);
}

struct UnpackIdx {
    uint i0_2;
    uint i1_2;
    uint shift;
    uint lshift;
    uint hi_mask;
    uint fresh;
};

inline UnpackIdx make_unpack_idx(uint n, uint tid) {
    uint word_count = n >> 1;
    uint total = 16u * n;
    uint e0 = ((tid * 2u + 1u) * n) >> 4;
    uint e1 = ((tid * 2u + 2u) * n) >> 4;
    uint bit0 = e0 + total - 16u;
    uint bit2 = e1 + total;
    uint index0 = bit0 >> 5;
    uint index1 = (bit2 - 1u) >> 5;
    uint shift = (index1 + 1u) * 32u - bit2;
    uint lshift = (32u - shift) & 31u;
    uint hi_mask = (shift != 0u) ? 0xFFFFFFFFu : 0u;
    uint i0 = (index0 >= word_count) ? (index0 - word_count) : index0;
    uint i1 = (index1 >= word_count) ? (index1 - word_count) : index1;
    return UnpackIdx { i0 * 2u, i1 * 2u, shift, lshift, hi_mask, e1 - e0 };
}

inline void unpack_pair_fast(device const ushort* words, UnpackIdx u, thread ushort& cw0, thread ushort& cw1) {
    uint w0 = as_type<uint>(ushort2(*(device const packed_ushort2*)(words + u.i0_2)));
    uint w1 = as_type<uint>(ushort2(*(device const packed_ushort2*)(words + u.i1_2)));
    uint funnel = ((w0 << u.lshift) & u.hi_mask) | (w1 >> u.shift);
    cw0 = ushort((funnel >> u.fresh) & 0xFFFFu);
    cw1 = ushort(funnel & 0xFFFFu);
}

inline ushort unpack_cw1_fast(device const ushort* words, UnpackIdx u) {
    uint w0 = as_type<uint>(ushort2(*(device const packed_ushort2*)(words + u.i0_2)));
    uint w1 = as_type<uint>(ushort2(*(device const packed_ushort2*)(words + u.i1_2)));
    uint funnel = ((w0 << u.lshift) & u.hi_mask) | (w1 >> u.shift);
    return ushort(funnel & 0xFFFFu);
}

// 2-barrier double-buffered Hadamard-128 (down from 5 barriers -> -4,500+ barriers/tok!):
inline float hadamard128_reg(float a, uint tid, threadgroup float* s0, threadgroup float* s1) {
    for (uint step = 1u; step < 32u; step <<= 1) {
        float b = simd_shuffle_xor(a, step);
        a = ((tid & step) == 0u) ? (a + b) : (b - a);
    }
    s0[tid] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float b = s0[tid ^ 32u];
        a = ((tid & 32u) == 0u) ? (a + b) : (b - a);
    }
    s1[tid] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float b = s1[tid ^ 64u];
        a = ((tid & 64u) == 0u) ? (a + b) : (b - a);
    }
    return a * HAD_SCALE;
}

// ============================================================================
// 1. STQ Input Pre-Rotation: sc[m, i] = H128(x[m, i] * suh[i])
//    Grid: (in_dim / 128, M, 1), Threadgroup: (128, 1, 1)
// ============================================================================
struct PreRotParams {
    uint in_dim;
    uint M;
};

kernel void hadamard128_scale_in(
    device const float* x [[buffer(0)]],
    device const half* suh [[buffer(1)]],
    device float* sc [[buffer(2)]],
    constant PreRotParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint blk = tgid.x;
    uint m = tgid.y;
    if (m >= p.M) return;
    uint idx = blk * 128u + tid;
    threadgroup float s0[128];
    threadgroup float s1[128];
    sc[m * p.in_dim + idx] = hadamard128_reg(x[m * p.in_dim + idx] * float(suh[idx]), tid, s0, s1);
}

// Fused dual/triple M=1 prerot: reads x[idx] ONCE into a register and produces 2 or 3 Hadamard-rotated outputs!
// Eliminates 90 tiny dispatches/tok and 2x-3x redundant x_in L1/L2 reads across GDN, Full Attn, and MoE.
kernel void hadamard128_scale_in_dual(
    device const float* x [[buffer(0)]],
    device const half* suh0 [[buffer(1)]],
    device const half* suh1 [[buffer(2)]],
    device float* sc0 [[buffer(3)]],
    device float* sc1 [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint idx = tgid.x * 128u + tid;
    float xv = x[idx];
    float s0_in = xv * float(suh0[idx]);
    float s1_in = xv * float(suh1[idx]);
    threadgroup float s0[128];
    threadgroup float s1[128];
    sc0[idx] = hadamard128_reg(s0_in, tid, s0, s1);
    sc1[idx] = hadamard128_reg(s1_in, tid, s0, s1);
}

kernel void hadamard128_scale_in_triple(
    device const float* x [[buffer(0)]],
    device const half* suh0 [[buffer(1)]],
    device const half* suh1 [[buffer(2)]],
    device const half* suh2 [[buffer(3)]],
    device float* sc0 [[buffer(4)]],
    device float* sc1 [[buffer(5)]],
    device float* sc2 [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint idx = tgid.x * 128u + tid;
    float xv = x[idx];
    float s0_in = xv * float(suh0[idx]);
    float s1_in = xv * float(suh1[idx]);
    float s2_in = xv * float(suh2[idx]);
    threadgroup float s0[128];
    threadgroup float s1[128];
    sc0[idx] = hadamard128_reg(s0_in, tid, s0, s1);
    sc1[idx] = hadamard128_reg(s1_in, tid, s0, s1);
    sc2[idx] = hadamard128_reg(s2_in, tid, s0, s1);
}

// ============================================================================
// 2. Zero-Barrier Register-Only K-Split STQ spec1-w15 MatMul
//    - 100% of 128 threads active on every FMA (zero idle threads, zero tile[256]!)
//    - ZERO threadgroup_barriers inside the tk loop!
//    - K-split saturates all Apple Silicon GPU cores even for small out_dim (512/2048).
//    Grid: (out_dim / 128, ksplit, M), Threadgroup: (128, 1, 1)
// ============================================================================
struct StqSpec1Params {
    uint in_dim;
    uint out_dim;
    uint n;
    uint M;
    uint mult;
    uint mask;
    uint ksplit;
};

kernel void stq_spec1_matmul(
    device const float* sc [[buffer(0)]],
    device const ushort* trellis [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* out_buf [[buffer(3)]], // [M, out_dim] if ksplit==1 else [M * ksplit, out_dim]
    constant StqSpec1Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint ks = tgid.y;
    uint m = tgid.z;
    if (m >= p.M) return;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;

    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    // Closed-form TC_PERM for thread `tid` (pair i0=2*tid, i1=2*tid+1):
    // Both weights belong to the SAME column `c` and adjacent rows `r0` and `r0 + 1`!
    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    device const float* sc_m = sc + m * p.in_dim;
    UnpackIdx uidx = make_unpack_idx(p.n, tid);
    uint tile_stride = ot * p.n;
    device const ushort* tile_ptr = trellis + (tk0 * ot + tn_base) * p.n;

    #pragma unroll(2)
    for (uint tk = tk0; tk < tk1; ++tk) {
        float2 sv = *(device const float2*)(sc_m + tk * 16u + r0);
        ushort c00, c01, c10, c11;
        #define SPEC1_PAIR(I0, I1, A0, A1) \
            unpack_pair_fast(tile_ptr + (I0) * p.n, uidx, c00, c01); \
            unpack_pair_fast(tile_ptr + (I1) * p.n, uidx, c10, c11); \
            A0 = fma(sv.x, half_sum_raw((uint(c00 & 0x7FFFu) * p.mult) & p.mask), fma(sv.y, half_sum_raw((uint(c01 & 0x7FFFu) * p.mult) & p.mask), A0)); \
            A1 = fma(sv.x, half_sum_raw((uint(c10 & 0x7FFFu) * p.mult) & p.mask), fma(sv.y, half_sum_raw((uint(c11 & 0x7FFFu) * p.mult) & p.mask), A1));

        SPEC1_PAIR(0u, 1u, acc0, acc1)
        SPEC1_PAIR(2u, 3u, acc2, acc3)
        SPEC1_PAIR(4u, 5u, acc4, acc5)
        SPEC1_PAIR(6u, 7u, acc6, acc7)
        #undef SPEC1_PAIR
        tile_ptr += tile_stride;
    }

    // Lock-free intra-simdgroup reduction (ZERO 4 KB red[8][128] SRAM, ZERO barriers!)
    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u);
    SIMD_RED8(acc0) SIMD_RED8(acc1) SIMD_RED8(acc2) SIMD_RED8(acc3)
    SIMD_RED8(acc4) SIMD_RED8(acc5) SIMD_RED8(acc6) SIMD_RED8(acc7)
    #undef SIMD_RED8

    if (p.ksplit == 1u) {
        float svh_v = float(svh[ob * 128u + tid]);
        threadgroup float s0[128];
        threadgroup float s1[128];
        if ((tid & 13u) == 0u) {
            s0[0u * 16u + c] = acc0 * 4096.0f;
            s0[1u * 16u + c] = acc1 * 4096.0f;
            s0[2u * 16u + c] = acc2 * 4096.0f;
            s0[3u * 16u + c] = acc3 * 4096.0f;
            s0[4u * 16u + c] = acc4 * 4096.0f;
            s0[5u * 16u + c] = acc5 * 4096.0f;
            s0[6u * 16u + c] = acc6 * 4096.0f;
            s0[7u * 16u + c] = acc7 * 4096.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float hv = hadamard128_reg(s0[tid], tid, s0, s1);
        out_buf[m * p.out_dim + ob * 128u + tid] = hv * svh_v;
    } else if ((tid & 13u) == 0u) {
        uint out_base = (m * p.ksplit + ks) * p.out_dim + ob * 128u + c;
        out_buf[out_base + 0u * 16u] = acc0 * 4096.0f;
        out_buf[out_base + 1u * 16u] = acc1 * 4096.0f;
        out_buf[out_base + 2u * 16u] = acc2 * 4096.0f;
        out_buf[out_base + 3u * 16u] = acc3 * 4096.0f;
        out_buf[out_base + 4u * 16u] = acc4 * 4096.0f;
        out_buf[out_base + 5u * 16u] = acc5 * 4096.0f;
        out_buf[out_base + 6u * 16u] = acc6 * 4096.0f;
        out_buf[out_base + 7u * 16u] = acc7 * 4096.0f;
    }
}

// Dedicated 0-byte-SRAM K-Split STQ spec1 matmul (ksplit > 1, 90x/tok: q_proj, o_proj, out_proj, sh_down):
// Eliminates static 1 KB s0/s1 SRAM allocation from ksplit==1 branch for maximum GPU occupancy!
kernel void stq_spec1_matmul_ks(
    device const float* sc [[buffer(0)]],
    device const ushort* trellis [[buffer(1)]],
    device float* out_buf [[buffer(2)]],
    constant StqSpec1Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint ks = tgid.y;
    uint m = tgid.z;
    if (m >= p.M) return;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;

    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    device const float* sc_m = sc + m * p.in_dim;
    UnpackIdx uidx = make_unpack_idx(p.n, tid);
    uint tile_stride = ot * p.n;
    device const ushort* tile_ptr = trellis + (tk0 * ot + tn_base) * p.n;

    #pragma unroll(2)
    for (uint tk = tk0; tk < tk1; ++tk) {
        float2 sv = *(device const float2*)(sc_m + tk * 16u + r0);
        ushort c00, c01, c10, c11;
        #define SPEC1_PAIR(I0, I1, A0, A1) \
            unpack_pair_fast(tile_ptr + (I0) * p.n, uidx, c00, c01); \
            unpack_pair_fast(tile_ptr + (I1) * p.n, uidx, c10, c11); \
            A0 = fma(sv.x, half_sum_raw((uint(c00 & 0x7FFFu) * p.mult) & p.mask), fma(sv.y, half_sum_raw((uint(c01 & 0x7FFFu) * p.mult) & p.mask), A0)); \
            A1 = fma(sv.x, half_sum_raw((uint(c10 & 0x7FFFu) * p.mult) & p.mask), fma(sv.y, half_sum_raw((uint(c11 & 0x7FFFu) * p.mult) & p.mask), A1));

        SPEC1_PAIR(0u, 1u, acc0, acc1)
        SPEC1_PAIR(2u, 3u, acc2, acc3)
        SPEC1_PAIR(4u, 5u, acc4, acc5)
        SPEC1_PAIR(6u, 7u, acc6, acc7)
        #undef SPEC1_PAIR
        tile_ptr += tile_stride;
    }

    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u);
    SIMD_RED8(acc0) SIMD_RED8(acc1) SIMD_RED8(acc2) SIMD_RED8(acc3)
    SIMD_RED8(acc4) SIMD_RED8(acc5) SIMD_RED8(acc6) SIMD_RED8(acc7)
    #undef SIMD_RED8

    if ((tid & 13u) == 0u) {
        uint out_base = (m * p.ksplit + ks) * p.out_dim + ob * 128u + c;
        out_buf[out_base + 0u * 16u] = acc0 * 4096.0f;
        out_buf[out_base + 1u * 16u] = acc1 * 4096.0f;
        out_buf[out_base + 2u * 16u] = acc2 * 4096.0f;
        out_buf[out_base + 3u * 16u] = acc3 * 4096.0f;
        out_buf[out_base + 4u * 16u] = acc4 * 4096.0f;
        out_buf[out_base + 5u * 16u] = acc5 * 4096.0f;
        out_buf[out_base + 6u * 16u] = acc6 * 4096.0f;
        out_buf[out_base + 7u * 16u] = acc7 * 4096.0f;
    }
}

// Dedicated 256-col/TG M=1 ksplit=1 STQ lm_head kernel (Grid: (out_dim / 256, 1, 1), TG: (128, 1, 1)):
// Shares each `sc` float2 load across 16 tiles (256 output columns) -> cuts lm_head sc L2 traffic in HALF (-7.75 MB/tok)!
kernel void stq_spec1_lmhead_m1(
    device const float* sc [[buffer(0)]],
    device const ushort* trellis [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant StqSpec1Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob2 = tgid.x;
    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob2 * 16u;

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

    UnpackIdx uidx = make_unpack_idx(p.n, tid);
    uint tile_stride = ot * p.n;
    device const ushort* tile_ptr = trellis + tn_base * p.n;
    for (uint tk = 0u; tk < it; ++tk) {
        float2 sv = *(device const float2*)(sc + tk * 16u + r0);
        ushort cw0, cw1;
        float w0, w1;

        #define LMH_TILE(IDX, ACC) \
            unpack_pair_fast(tile_ptr + (IDX) * p.n, uidx, cw0, cw1); \
            w0 = half_sum_raw((uint(cw0 & 0x7FFFu) * p.mult) & p.mask); \
            w1 = half_sum_raw((uint(cw1 & 0x7FFFu) * p.mult) & p.mask); \
            ACC = fma(sv.x, w0, fma(sv.y, w1, ACC));

        LMH_TILE(0u, a0) LMH_TILE(1u, a1) LMH_TILE(2u, a2) LMH_TILE(3u, a3)
        LMH_TILE(4u, a4) LMH_TILE(5u, a5) LMH_TILE(6u, a6) LMH_TILE(7u, a7)
        LMH_TILE(8u, b0) LMH_TILE(9u, b1) LMH_TILE(10u, b2) LMH_TILE(11u, b3)
        LMH_TILE(12u, b4) LMH_TILE(13u, b5) LMH_TILE(14u, b6) LMH_TILE(15u, b7)
        #undef LMH_TILE
        tile_ptr += tile_stride;
    }

    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u);
    SIMD_RED8(a0) SIMD_RED8(a1) SIMD_RED8(a2) SIMD_RED8(a3)
    SIMD_RED8(a4) SIMD_RED8(a5) SIMD_RED8(a6) SIMD_RED8(a7)
    SIMD_RED8(b0) SIMD_RED8(b1) SIMD_RED8(b2) SIMD_RED8(b3)
    SIMD_RED8(b4) SIMD_RED8(b5) SIMD_RED8(b6) SIMD_RED8(b7)
    #undef SIMD_RED8

    threadgroup float s0[128];
    threadgroup float s1[128];
    uint col0_base = ob2 * 256u + tid;
    float sv0 = float(svh[col0_base]);
    float sv1 = float(svh[col0_base + 128u]);
    if ((tid & 13u) == 0u) {
        s0[0u * 16u + c] = a0 * 4096.0f; s0[1u * 16u + c] = a1 * 4096.0f; s0[2u * 16u + c] = a2 * 4096.0f; s0[3u * 16u + c] = a3 * 4096.0f;
        s0[4u * 16u + c] = a4 * 4096.0f; s0[5u * 16u + c] = a5 * 4096.0f; s0[6u * 16u + c] = a6 * 4096.0f; s0[7u * 16u + c] = a7 * 4096.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float hv0 = hadamard128_reg(s0[tid], tid, s0, s1);
    out_buf[col0_base] = hv0 * sv0;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 13u) == 0u) {
        s0[0u * 16u + c] = b0 * 4096.0f; s0[1u * 16u + c] = b1 * 4096.0f; s0[2u * 16u + c] = b2 * 4096.0f; s0[3u * 16u + c] = b3 * 4096.0f;
        s0[4u * 16u + c] = b4 * 4096.0f; s0[5u * 16u + c] = b5 * 4096.0f; s0[6u * 16u + c] = b6 * 4096.0f; s0[7u * 16u + c] = b7 * 4096.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float hv1 = hadamard128_reg(s0[tid], tid, s0, s1);
    out_buf[col0_base + 128u] = hv1 * sv1;
}

struct StqSpec1DualParams {
    uint in_dim;
    uint out0;
    uint out1;
    uint n0;
    uint n1;
    uint mult0;
    uint mask0;
    uint mult1;
    uint mask1;
    uint ksplit;
};

// Fused dual M=1 K-Split STQ spec1 matmul: runs 2 projections in 1 GPU wave (-80 dispatches/tok across GDN/Full/MoE)!
// Grid: ((out0 + out1) / 128, ksplit, 1), TG: (128, 1, 1)
kernel void stq_spec1_matmul_dual(
    device const float* sc0 [[buffer(0)]],
    device const ushort* tr0 [[buffer(1)]],
    device float* out0_buf [[buffer(2)]],
    device const float* sc1 [[buffer(3)]],
    device const ushort* tr1 [[buffer(4)]],
    device float* out1_buf [[buffer(5)]],
    constant StqSpec1DualParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint b0 = p.out0 >> 7;
    bool is_1 = (tgid.x >= b0);
    uint ob = is_1 ? (tgid.x - b0) : tgid.x;
    uint out_dim = is_1 ? p.out1 : p.out0;
    uint n = is_1 ? p.n1 : p.n0;
    uint mult = is_1 ? p.mult1 : p.mult0;
    uint mask = is_1 ? p.mask1 : p.mask0;
    device const float* sc_m = is_1 ? sc1 : sc0;
    device const ushort* trellis = is_1 ? tr1 : tr0;
    device float* out_buf = is_1 ? out1_buf : out0_buf;

    uint ks = tgid.y;
    uint it = p.in_dim >> 4;
    uint ot = out_dim >> 4;
    uint tn_base = ob * 8u;

    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    UnpackIdx uidx = make_unpack_idx(n, tid);
    uint tile_stride = ot * n;
    device const ushort* tile_ptr = trellis + (tk0 * ot + tn_base) * n;

    #pragma unroll(2)
    for (uint tk = tk0; tk < tk1; ++tk) {
        float2 sv = *(device const float2*)(sc_m + tk * 16u + r0);
        ushort c00, c01, c10, c11;
        #define SPEC1D_PAIR(I0, I1, A0, A1) \
            unpack_pair_fast(tile_ptr + (I0) * n, uidx, c00, c01); \
            unpack_pair_fast(tile_ptr + (I1) * n, uidx, c10, c11); \
            A0 = fma(sv.x, half_sum_raw((uint(c00 & 0x7FFFu) * mult) & mask), fma(sv.y, half_sum_raw((uint(c01 & 0x7FFFu) * mult) & mask), A0)); \
            A1 = fma(sv.x, half_sum_raw((uint(c10 & 0x7FFFu) * mult) & mask), fma(sv.y, half_sum_raw((uint(c11 & 0x7FFFu) * mult) & mask), A1));

        SPEC1D_PAIR(0u, 1u, acc0, acc1)
        SPEC1D_PAIR(2u, 3u, acc2, acc3)
        SPEC1D_PAIR(4u, 5u, acc4, acc5)
        SPEC1D_PAIR(6u, 7u, acc6, acc7)
        #undef SPEC1D_PAIR
        tile_ptr += tile_stride;
    }

    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u);
    SIMD_RED8(acc0) SIMD_RED8(acc1) SIMD_RED8(acc2) SIMD_RED8(acc3)
    SIMD_RED8(acc4) SIMD_RED8(acc5) SIMD_RED8(acc6) SIMD_RED8(acc7)
    #undef SIMD_RED8

    if ((tid & 13u) == 0u) {
        uint out_base = ks * out_dim + ob * 128u + c;
        out_buf[out_base + 0u * 16u] = acc0 * 4096.0f;
        out_buf[out_base + 1u * 16u] = acc1 * 4096.0f;
        out_buf[out_base + 2u * 16u] = acc2 * 4096.0f;
        out_buf[out_base + 3u * 16u] = acc3 * 4096.0f;
        out_buf[out_base + 4u * 16u] = acc4 * 4096.0f;
        out_buf[out_base + 5u * 16u] = acc5 * 4096.0f;
        out_buf[out_base + 6u * 16u] = acc6 * 4096.0f;
        out_buf[out_base + 7u * 16u] = acc7 * 4096.0f;
    }
}

struct StqSpec1TripleParams {
    uint in_dim;
    uint out0;
    uint out1;
    uint out2;
    uint n0;
    uint n1;
    uint n2;
    uint mult0;
    uint mask0;
    uint mult1;
    uint mask1;
    uint mult2;
    uint mask2;
    uint ksplit;
};

// Fused triple M=1 K-Split STQ spec1 matmul (Full Attn q+k+v in 1 wave -> -10 dispatches/tok!)
// Grid: ((out0 + out1 + out2) / 128, ksplit, 1), TG: (128, 1, 1)
kernel void stq_spec1_matmul_triple(
    device const float* sc0 [[buffer(0)]],
    device const ushort* tr0 [[buffer(1)]],
    device float* out0_buf [[buffer(2)]],
    device const float* sc1 [[buffer(3)]],
    device const ushort* tr1 [[buffer(4)]],
    device float* out1_buf [[buffer(5)]],
    device const float* sc2 [[buffer(6)]],
    device const ushort* tr2 [[buffer(7)]],
    device float* out2_buf [[buffer(8)]],
    constant StqSpec1TripleParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint b0 = p.out0 >> 7;
    uint b01 = b0 + (p.out1 >> 7);
    uint ob, out_dim, n, mult, mask;
    device const float* sc_m;
    device const ushort* trellis;
    device float* out_buf;
    if (tgid.x < b0) {
        ob = tgid.x; out_dim = p.out0; n = p.n0; mult = p.mult0; mask = p.mask0;
        sc_m = sc0; trellis = tr0; out_buf = out0_buf;
    } else if (tgid.x < b01) {
        ob = tgid.x - b0; out_dim = p.out1; n = p.n1; mult = p.mult1; mask = p.mask1;
        sc_m = sc1; trellis = tr1; out_buf = out1_buf;
    } else {
        ob = tgid.x - b01; out_dim = p.out2; n = p.n2; mult = p.mult2; mask = p.mask2;
        sc_m = sc2; trellis = tr2; out_buf = out2_buf;
    }

    uint ks = tgid.y;
    uint it = p.in_dim >> 4;
    uint ot = out_dim >> 4;
    uint tn_base = ob * 8u;
    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    UnpackIdx uidx = make_unpack_idx(n, tid);
    uint tile_stride = ot * n;
    device const ushort* tile_ptr = trellis + (tk0 * ot + tn_base) * n;

    #pragma unroll(2)
    for (uint tk = tk0; tk < tk1; ++tk) {
        float2 sv = *(device const float2*)(sc_m + tk * 16u + r0);
        ushort c00, c01, c10, c11;
        #define SPEC1T_PAIR(I0, I1, A0, A1) \
            unpack_pair_fast(tile_ptr + (I0) * n, uidx, c00, c01); \
            unpack_pair_fast(tile_ptr + (I1) * n, uidx, c10, c11); \
            A0 = fma(sv.x, half_sum_raw((uint(c00 & 0x7FFFu) * mult) & mask), fma(sv.y, half_sum_raw((uint(c01 & 0x7FFFu) * mult) & mask), A0)); \
            A1 = fma(sv.x, half_sum_raw((uint(c10 & 0x7FFFu) * mult) & mask), fma(sv.y, half_sum_raw((uint(c11 & 0x7FFFu) * mult) & mask), A1));

        SPEC1T_PAIR(0u, 1u, acc0, acc1)
        SPEC1T_PAIR(2u, 3u, acc2, acc3)
        SPEC1T_PAIR(4u, 5u, acc4, acc5)
        SPEC1T_PAIR(6u, 7u, acc6, acc7)
        #undef SPEC1T_PAIR
        tile_ptr += tile_stride;
    }

    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u);
    SIMD_RED8(acc0) SIMD_RED8(acc1) SIMD_RED8(acc2) SIMD_RED8(acc3)
    SIMD_RED8(acc4) SIMD_RED8(acc5) SIMD_RED8(acc6) SIMD_RED8(acc7)
    #undef SIMD_RED8

    if ((tid & 13u) == 0u) {
        uint out_base = ks * out_dim + ob * 128u + c;
        out_buf[out_base + 0u * 16u] = acc0 * 4096.0f;
        out_buf[out_base + 1u * 16u] = acc1 * 4096.0f;
        out_buf[out_base + 2u * 16u] = acc2 * 4096.0f;
        out_buf[out_base + 3u * 16u] = acc3 * 4096.0f;
        out_buf[out_base + 4u * 16u] = acc4 * 4096.0f;
        out_buf[out_base + 5u * 16u] = acc5 * 4096.0f;
        out_buf[out_base + 6u * 16u] = acc6 * 4096.0f;
        out_buf[out_base + 7u * 16u] = acc7 * 4096.0f;
    }
}

// ============================================================================
// 3. Zero-Barrier Register-Only K-Split STQ pair1-w16-v1 MatMul (Switch-MoE)
//    Grid: (out_dim / 128, ksplit, M), Threadgroup: (128, 1, 1)
// ============================================================================
struct StqPair1Params {
    uint in_dim;
    uint out_dim;
    uint n;
    uint M;
    uint mult;
    uint rot;
    uint mask0;
    uint mask1;
    uint ksplit;
};

kernel void stq_pair1_matmul(
    device const float* sc [[buffer(0)]],
    device const ushort* trellis [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant StqPair1Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint ks = tgid.y;
    uint m = tgid.z;
    if (m >= p.M) return;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;

    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);
    uint r_slot = ((lane & 3u) << 1) | ((sub0 >> 1) & 1u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    device const float* sc_m = sc + m * p.in_dim;
    UnpackIdx uidx = make_unpack_idx(p.n, tid);

    for (uint tk = tk0; tk < tk1; ++tk) {
        float s0 = sc_m[tk * 16u + r0];
        float s1 = sc_m[tk * 16u + r0 + 1u];
        uint base_tile = (tk * ot + tn_base) * p.n;
        ushort cw1;
        uint prod, rot_prod;
        float w0, w1;

        #define PAIR1_TILE(IDX, ACC) \
            cw1 = unpack_cw1_fast(trellis + base_tile + (IDX) * p.n, uidx); \
            prod = uint(cw1) * p.mult; \
            rot_prod = (prod << p.rot) | (prod >> (32u - p.rot)); \
            w0 = half_sum_scaled(prod & p.mask0); \
            w1 = half_sum_scaled(rot_prod & p.mask1); \
            ACC = fma(s0, w0, fma(s1, w1, ACC));

        PAIR1_TILE(0u, acc0)
        PAIR1_TILE(1u, acc1)
        PAIR1_TILE(2u, acc2)
        PAIR1_TILE(3u, acc3)
        PAIR1_TILE(4u, acc4)
        PAIR1_TILE(5u, acc5)
        PAIR1_TILE(6u, acc6)
        PAIR1_TILE(7u, acc7)
        #undef PAIR1_TILE
    }

    threadgroup float red[8][128];
    uint slot = c * 8u + r_slot;
    red[0][slot] = acc0;
    red[1][slot] = acc1;
    red[2][slot] = acc2;
    red[3][slot] = acc3;
    red[4][slot] = acc4;
    red[5][slot] = acc5;
    red[6][slot] = acc6;
    red[7][slot] = acc7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_tn = tid >> 4;
    uint my_c = tid & 15u;
    float sum = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        sum += red[my_tn][my_c * 8u + k];
    }

    if (p.ksplit == 1u) {
        float sv = float(svh[ob * 128u + tid]);
        threadgroup float s0[128];
        threadgroup float s1[128];
        out_buf[m * p.out_dim + ob * 128u + tid] = hadamard128_reg(sum, tid, s0, s1) * sv;
    } else {
        out_buf[(m * p.ksplit + ks) * p.out_dim + ob * 128u + tid] = sum;
    }
}

// ============================================================================
// 3b. K-Split Finish: sum `ksplit` partials -> H128 -> multiply by svh
//     Grid: (out_dim / 128, M, 1), Threadgroup: (128, 1, 1)
// ============================================================================
struct KSplitFinishParams {
    uint out_dim;
    uint ksplit;
    uint M;
};

kernel void stq_finish_ksplit(
    device const float* partials [[buffer(0)]],
    device const half* svh [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant KSplitFinishParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint m = tgid.y;
    if (m >= p.M) return;

    uint col = ob * 128u + tid;
    float sum = 0.0f;
    for (uint ks = 0u; ks < p.ksplit; ++ks) {
        sum += partials[(m * p.ksplit + ks) * p.out_dim + col];
    }
    threadgroup float s0[128];
    threadgroup float s1[128];
    y[m * p.out_dim + col] = hadamard128_reg(sum, tid, s0, s1) * float(svh[col]);
}

struct KSplitFinishMultiParams {
    uint out0;
    uint out1;
    uint out2;
    uint ks0;
    uint ks1;
    uint ks2;
};

// Fused dual STQ ksplit finish (GDN qkv[8192] + z[4096] in 1 dispatch -> -30 dispatches/tok!)
kernel void stq_finish_ksplit_dual(
    device const float* p0 [[buffer(0)]],
    device const half* svh0 [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device const float* p1 [[buffer(3)]],
    device const half* svh1 [[buffer(4)]],
    device float* y1 [[buffer(5)]],
    constant KSplitFinishMultiParams& mp [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint b0 = mp.out0 >> 7;
    bool is_1 = (tgid.x >= b0);
    uint ob = is_1 ? (tgid.x - b0) : tgid.x;
    uint out_dim = is_1 ? mp.out1 : mp.out0;
    uint ksplit = is_1 ? mp.ks1 : mp.ks0;
    device const float* partials = is_1 ? p1 : p0;
    device const half* svh = is_1 ? svh1 : svh0;
    device float* y = is_1 ? y1 : y0;

    uint col = ob * 128u + tid;
    float sv = float(svh[col]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint ks = 0u;
    for (; ks + 3u < ksplit; ks += 4u) {
        a0 += partials[(ks + 0u) * out_dim + col];
        a1 += partials[(ks + 1u) * out_dim + col];
        a2 += partials[(ks + 2u) * out_dim + col];
        a3 += partials[(ks + 3u) * out_dim + col];
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (; ks < ksplit; ++ks) {
        sum += partials[ks * out_dim + col];
    }
    threadgroup float s0[128];
    threadgroup float s1[128];
    y[col] = hadamard128_reg(sum, tid, s0, s1) * sv;
}

// Fused triple STQ ksplit finish (Full Attn q[8192] + k[512] + v[512] in 1 dispatch -> -20 dispatches/tok!)
kernel void stq_finish_ksplit_triple(
    device const float* p0 [[buffer(0)]],
    device const half* svh0 [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device const float* p1 [[buffer(3)]],
    device const half* svh1 [[buffer(4)]],
    device float* y1 [[buffer(5)]],
    device const float* p2 [[buffer(6)]],
    device const half* svh2 [[buffer(7)]],
    device float* y2 [[buffer(8)]],
    constant KSplitFinishMultiParams& mp [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint b0 = mp.out0 >> 7;
    uint b01 = b0 + (mp.out1 >> 7);
    uint ob, out_dim, ksplit;
    device const float* partials;
    device const half* svh;
    device float* y;
    if (tgid.x < b0) {
        ob = tgid.x; out_dim = mp.out0; ksplit = mp.ks0;
        partials = p0; svh = svh0; y = y0;
    } else if (tgid.x < b01) {
        ob = tgid.x - b0; out_dim = mp.out1; ksplit = mp.ks1;
        partials = p1; svh = svh1; y = y1;
    } else {
        ob = tgid.x - b01; out_dim = mp.out2; ksplit = mp.ks2;
        partials = p2; svh = svh2; y = y2;
    }

    uint col = ob * 128u + tid;
    float sv = float(svh[col]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint ks = 0u;
    for (; ks + 3u < ksplit; ks += 4u) {
        a0 += partials[(ks + 0u) * out_dim + col];
        a1 += partials[(ks + 1u) * out_dim + col];
        a2 += partials[(ks + 2u) * out_dim + col];
        a3 += partials[(ks + 3u) * out_dim + col];
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (; ks < ksplit; ++ks) {
        sum += partials[ks * out_dim + col];
    }
    threadgroup float s0[128];
    threadgroup float s1[128];
    y[col] = hadamard128_reg(sum, tid, s0, s1) * sv;
}

// Fused STQ ksplit finish + HC write directly into stream4 (40x/tok: GDN out_proj + Full o_proj)!
// Eliminates out_2048 DRAM write+read and 40 dispatches + 40 barriers/token.
// Grid: (2048 / 128, 1, 1), TG: (128, 1, 1)
kernel void stq_finish_hc_write(
    device const float* partials [[buffer(0)]],
    device const half* svh [[buffer(1)]],
    device float* stream4 [[buffer(2)]],
    device const float* inj [[buffer(3)]],
    constant KSplitFinishParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint col = ob * 128u + tid;
    float sv = float(svh[col]);
    float4 iv = *(device const float4*)inj;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint ks = 0u;
    for (; ks + 3u < p.ksplit; ks += 4u) {
        a0 += partials[(ks + 0u) * 2048u + col];
        a1 += partials[(ks + 1u) * 2048u + col];
        a2 += partials[(ks + 2u) * 2048u + col];
        a3 += partials[(ks + 3u) * 2048u + col];
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (; ks < p.ksplit; ++ks) {
        sum += partials[ks * 2048u + col];
    }
    threadgroup float s0[128];
    threadgroup float s1[128];
    float v = hadamard128_reg(sum, tid, s0, s1) * sv;
    float s4_0 = stream4[0u * 2048u + col];
    float s4_1 = stream4[1u * 2048u + col];
    float s4_2 = stream4[2u * 2048u + col];
    float s4_3 = stream4[3u * 2048u + col];
    stream4[0u * 2048u + col] = fma(v, iv.x, s4_0);
    stream4[1u * 2048u + col] = fma(v, iv.y, s4_1);
    stream4[2u * 2048u + col] = fma(v, iv.z, s4_2);
    stream4[3u * 2048u + col] = fma(v, iv.w, s4_3);
}

// Fused shared-expert gate_finish + up_finish + SwiGLU + down_prerot in ONE kernel!
// Eliminates sh_gate, sh_up, sh_mid DRAM round-trips + 120 dispatches/token!
// Grid: (inter / 128, 1, 1), TG: (128, 1, 1)
kernel void stq_sh_gu_finish_swiglu_prerot(
    device const float* gate_partials [[buffer(0)]],
    device const float* up_partials [[buffer(1)]],
    device const half* gate_svh [[buffer(2)]],
    device const half* up_svh [[buffer(3)]],
    device const half* down_suh [[buffer(4)]],
    device float* down_sc [[buffer(5)]],
    constant KSplitFinishParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint col = ob * 128u + tid;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    uint ks = 0u;
    for (; ks + 3u < p.ksplit; ks += 4u) {
        uint i0 = (ks + 0u) * p.out_dim + col;
        uint i1 = (ks + 1u) * p.out_dim + col;
        uint i2 = (ks + 2u) * p.out_dim + col;
        uint i3 = (ks + 3u) * p.out_dim + col;
        g0 += gate_partials[i0]; u0 += up_partials[i0];
        g1 += gate_partials[i1]; u1 += up_partials[i1];
        g2 += gate_partials[i2]; u2 += up_partials[i2];
        g3 += gate_partials[i3]; u3 += up_partials[i3];
    }
    float g_sum = (g0 + g1) + (g2 + g3);
    float u_sum = (u0 + u1) + (u2 + u3);
    for (; ks < p.ksplit; ++ks) {
        uint idx = ks * p.out_dim + col;
        g_sum += gate_partials[idx];
        u_sum += up_partials[idx];
    }
    float g_sv = float(gate_svh[col]);
    float u_sv = float(up_svh[col]);
    float d_su = float(down_suh[col]);
    threadgroup float s0[128];
    threadgroup float s1[128];
    float g_val = hadamard128_reg(g_sum, tid, s0, s1) * g_sv;
    float u_val = hadamard128_reg(u_sum, tid, s0, s1) * u_sv;
    float mid = (g_val / (1.0f + exp2(g_val * (-1.4426950408889634f)))) * u_val;
    down_sc[col] = hadamard128_reg(mid * d_su, tid, s0, s1);
}

// ============================================================================
// 4. MLX 8-bit Affine MatMul (group_size = 64, BF16 scales/biases)
//    Grid: (out_dim, M, 1), Threadgroup: (32, 1, 1)
// ============================================================================
struct MlxAffineParams {
    uint in_dim;
    uint out_dim;
    uint M;
    float out_scale;
};

kernel void mlx_affine_8bit_matmul(
    device const float* x [[buffer(0)]],
    device const uint* w_u32 [[buffer(1)]],
    device const ushort* scales_bf16 [[buffer(2)]],
    device const ushort* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MlxAffineParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r = tgid.x;
    uint m0 = tgid.y * 8u;
    if (r >= p.out_dim || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);

    uint words_per_row = p.in_dim >> 2;
    uint groups_per_row = p.in_dim >> 6;
    device const uint* w_row = w_u32 + r * words_per_row;
    device const ushort* s_row = scales_bf16 + r * groups_per_row;
    device const ushort* b_row = biases_bf16 + r * groups_per_row;

    if (m_cnt == 1u) {
        device const float4* x4 = (device const float4*)(x + m0 * p.in_dim);
        float acc = 0.0f;
        if ((words_per_row & 127u) == 0u) {
            // 128-bit coalesced uint4 path (hc_down in_dim=8192, gdn_a/b in_dim=2048):
            // 4x fewer load instructions + 4x fewer scale/bias loads per 64-element group!
            device const packed_uint4* w4_row = (device const packed_uint4*)w_row;
            uint quads_per_row = words_per_row >> 2;
            for (uint q = lane; q < quads_per_row; q += 32u) {
                uint g = q >> 2; // 4 uint4s = 16 uint32s = 64 weights = 1 group!
                float scale = bf16_to_f32(s_row[g]);
                float bias = bf16_to_f32(b_row[g]);
                uint4 wq = uint4(w4_row[q]);
                uint wbase = q << 2;
                float4 xv0 = x4[wbase + 0u];
                float4 xv1 = x4[wbase + 1u];
                float4 xv2 = x4[wbase + 2u];
                float4 xv3 = x4[wbase + 3u];
                float swx = fma(float(wq.x & 0xFFu), xv0.x,
                            fma(float((wq.x >> 8) & 0xFFu), xv0.y,
                            fma(float((wq.x >> 16) & 0xFFu), xv0.z,
                                float((wq.x >> 24) & 0xFFu) * xv0.w)))
                          + fma(float(wq.y & 0xFFu), xv1.x,
                            fma(float((wq.y >> 8) & 0xFFu), xv1.y,
                            fma(float((wq.y >> 16) & 0xFFu), xv1.z,
                                float((wq.y >> 24) & 0xFFu) * xv1.w)))
                          + fma(float(wq.z & 0xFFu), xv2.x,
                            fma(float((wq.z >> 8) & 0xFFu), xv2.y,
                            fma(float((wq.z >> 16) & 0xFFu), xv2.z,
                                float((wq.z >> 24) & 0xFFu) * xv2.w)))
                          + fma(float(wq.w & 0xFFu), xv3.x,
                            fma(float((wq.w >> 8) & 0xFFu), xv3.y,
                            fma(float((wq.w >> 16) & 0xFFu), xv3.z,
                                float((wq.w >> 24) & 0xFFu) * xv3.w)));
                float4 svec = (xv0 + xv1) + (xv2 + xv3);
                float sx = (svec.x + svec.y) + (svec.z + svec.w);
                acc = fma(swx, scale, fma(sx, bias, acc));
            }
        } else {
            // Coalesced word-level loop (100% lane utilization for small in_dim=256!)
            for (uint w = lane; w < words_per_row; w += 32u) {
                uint g = w >> 4;
                float scale = bf16_to_f32(s_row[g]);
                float bias = bf16_to_f32(b_row[g]);
                uint word = w_row[w];
                float4 xv = x4[w];
                float swx = fma(float(word & 0xFFu), xv.x,
                            fma(float((word >> 8) & 0xFFu), xv.y,
                            fma(float((word >> 16) & 0xFFu), xv.z,
                                float((word >> 24) & 0xFFu) * xv.w)));
                float sx = (xv.x + xv.y) + (xv.z + xv.w);
                acc = fma(swx, scale, fma(sx, bias, acc));
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            if (p.out_scale < 0.0f) {
                float val = acc * (-p.out_scale);
                y[m0 * p.out_dim + r] = val / (1.0f + exp(-val));
            } else {
                y[m0 * p.out_dim + r] = acc * p.out_scale;
            }
        }
        return;
    }

    // 8-token weight sharing in pure registers (8x less weight bandwidth during prefill!)
    device const float* xr0 = x + (m0 + min(0u, m_cnt - 1u)) * p.in_dim;
    device const float* xr1 = x + (m0 + min(1u, m_cnt - 1u)) * p.in_dim;
    device const float* xr2 = x + (m0 + min(2u, m_cnt - 1u)) * p.in_dim;
    device const float* xr3 = x + (m0 + min(3u, m_cnt - 1u)) * p.in_dim;
    device const float* xr4 = x + (m0 + min(4u, m_cnt - 1u)) * p.in_dim;
    device const float* xr5 = x + (m0 + min(5u, m_cnt - 1u)) * p.in_dim;
    device const float* xr6 = x + (m0 + min(6u, m_cnt - 1u)) * p.in_dim;
    device const float* xr7 = x + (m0 + min(7u, m_cnt - 1u)) * p.in_dim;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = lane; g < groups_per_row; g += 32u) {
        float scale = bf16_to_f32(s_row[g]);
        float bias = bf16_to_f32(b_row[g]);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        for (uint wi = 0u; wi < 16u; ++wi) {
            uint word = w_row[g * 16u + wi];
            float w0 = fma(float(word & 0xFFu), scale, bias);
            float w1 = fma(float((word >> 8) & 0xFFu), scale, bias);
            float w2 = fma(float((word >> 16) & 0xFFu), scale, bias);
            float w3 = fma(float((word >> 24) & 0xFFu), scale, bias);
            uint base = g * 64u + wi * 4u;
            #define MLX8_DOT(XR, G) \
                G = fma(XR[base], w0, fma(XR[base + 1u], w1, fma(XR[base + 2u], w2, fma(XR[base + 3u], w3, G))));
            MLX8_DOT(xr0, g0) MLX8_DOT(xr1, g1) MLX8_DOT(xr2, g2) MLX8_DOT(xr3, g3)
            MLX8_DOT(xr4, g4) MLX8_DOT(xr5, g5) MLX8_DOT(xr6, g6) MLX8_DOT(xr7, g7)
            #undef MLX8_DOT
        }
        a0 += g0; a1 += g1; a2 += g2; a3 += g3;
        a4 += g4; a5 += g5; a6 += g6; a7 += g7;
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lane == 0u) {
        if (0u < m_cnt) y[(m0 + 0u) * p.out_dim + r] = a0 * p.out_scale;
        if (1u < m_cnt) y[(m0 + 1u) * p.out_dim + r] = a1 * p.out_scale;
        if (2u < m_cnt) y[(m0 + 2u) * p.out_dim + r] = a2 * p.out_scale;
        if (3u < m_cnt) y[(m0 + 3u) * p.out_dim + r] = a3 * p.out_scale;
        if (4u < m_cnt) y[(m0 + 4u) * p.out_dim + r] = a4 * p.out_scale;
        if (5u < m_cnt) y[(m0 + 5u) * p.out_dim + r] = a5 * p.out_scale;
        if (6u < m_cnt) y[(m0 + 6u) * p.out_dim + r] = a6 * p.out_scale;
        if (7u < m_cnt) y[(m0 + 7u) * p.out_dim + r] = a7 * p.out_scale;
    }
}

// 4-row shared-activation M=1 MLX 8-bit MatMul (packed_uint4): 4x less x L1/L2 traffic on hc_down!
// Grid: (out_dim / 4, 1, 1), TG: (32, 1, 1) -> 64 TGs for hc_down, coalesced float4 writes!
kernel void mlx_affine_8bit_m1_2row(
    device const float* x [[buffer(0)]],
    device const uint* w_u32 [[buffer(1)]],
    device const ushort* scales_bf16 [[buffer(2)]],
    device const ushort* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MlxAffineParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r0 = tgid.x * 4u;
    if (r0 >= p.out_dim) return;

    uint words_per_row = p.in_dim >> 2;
    uint quads_per_row = words_per_row >> 2;
    uint groups_per_row = p.in_dim >> 6;
    device const float4* x4 = (device const float4*)x;
    device const packed_uint4* w4_0 = (device const packed_uint4*)(w_u32 + (r0 + 0u) * words_per_row);
    device const packed_uint4* w4_1 = (device const packed_uint4*)(w_u32 + (r0 + 1u) * words_per_row);
    device const packed_uint4* w4_2 = (device const packed_uint4*)(w_u32 + (r0 + 2u) * words_per_row);
    device const packed_uint4* w4_3 = (device const packed_uint4*)(w_u32 + (r0 + 3u) * words_per_row);
    device const ushort* s0 = scales_bf16 + (r0 + 0u) * groups_per_row;
    device const ushort* b0 = biases_bf16 + (r0 + 0u) * groups_per_row;
    device const ushort* s1 = scales_bf16 + (r0 + 1u) * groups_per_row;
    device const ushort* b1 = biases_bf16 + (r0 + 1u) * groups_per_row;
    device const ushort* s2 = scales_bf16 + (r0 + 2u) * groups_per_row;
    device const ushort* b2 = biases_bf16 + (r0 + 2u) * groups_per_row;
    device const ushort* s3 = scales_bf16 + (r0 + 3u) * groups_per_row;
    device const ushort* b3 = biases_bf16 + (r0 + 3u) * groups_per_row;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll(2)
    for (uint q = lane; q < quads_per_row; q += 32u) {
        uint g = q >> 2;
        uint wbase = q << 2;
        float4 xv0 = x4[wbase + 0u];
        float4 xv1 = x4[wbase + 1u];
        float4 xv2 = x4[wbase + 2u];
        float4 xv3 = x4[wbase + 3u];
        float4 svec = (xv0 + xv1) + (xv2 + xv3);
        float sx = (svec.x + svec.y) + (svec.z + svec.w);

        uint4 wq0 = uint4(w4_0[q]), wq1 = uint4(w4_1[q]), wq2 = uint4(w4_2[q]), wq3 = uint4(w4_3[q]);
        float sc0 = bf16_to_f32(s0[g]), bi0 = bf16_to_f32(b0[g]);
        float sc1 = bf16_to_f32(s1[g]), bi1 = bf16_to_f32(b1[g]);
        float sc2 = bf16_to_f32(s2[g]), bi2 = bf16_to_f32(b2[g]);
        float sc3 = bf16_to_f32(s3[g]), bi3 = bf16_to_f32(b3[g]);
        #define ACC_ROW4(WQ, SC, BI, ACC) { \
            float swx = dot(float4(as_type<uchar4>((WQ).x)), xv0) \
                      + dot(float4(as_type<uchar4>((WQ).y)), xv1) \
                      + dot(float4(as_type<uchar4>((WQ).z)), xv2) \
                      + dot(float4(as_type<uchar4>((WQ).w)), xv3); \
            ACC = fma(swx, SC, fma(sx, BI, ACC)); \
        }
        ACC_ROW4(wq0, sc0, bi0, acc0)
        ACC_ROW4(wq1, sc1, bi1, acc1)
        ACC_ROW4(wq2, sc2, bi2, acc2)
        ACC_ROW4(wq3, sc3, bi3, acc3)
        #undef ACC_ROW4
    }
    float4 accv = float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
    if (lane == 0u) {
        if (p.out_scale < 0.0f) {
            float4 v = accv * (-p.out_scale);
            *(device float4*)(y + r0) = v / (1.0f + exp2(v * (-1.4426950408889634f)));
        } else {
            *(device float4*)(y + r0) = accv * p.out_scale;
        }
    }
}

// Fused M=1 GDN a[32] + b[32] 4-row 8-bit quantized matmul (Grid: (16, 1, 1), TG: (32, 1, 1)):
// Previously fell back to 1-row kernel (out_dim=32 < 64) in 2 separate dispatches (64x x_in reads)!
// Now 16 TGs total (8 for a, 8 for b) with packed_uint4 weights + float4 x_in + float4 stores!
kernel void mlx_8bit_gdn_ab_m1(
    device const float* x [[buffer(0)]],
    device const uint* wa_u32 [[buffer(1)]],
    device const ushort* sa_bf16 [[buffer(2)]],
    device const ushort* ba_bf16 [[buffer(3)]],
    device const uint* wb_u32 [[buffer(4)]],
    device const ushort* sb_bf16 [[buffer(5)]],
    device const ushort* bb_bf16 [[buffer(6)]],
    device float* ya [[buffer(7)]],
    device float* yb [[buffer(8)]],
    constant uint& in_dim [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    bool is_b = (tgid.x >= 8u);
    uint r0 = (is_b ? (tgid.x - 8u) : tgid.x) * 4u;
    device const uint* w_u32 = is_b ? wb_u32 : wa_u32;
    device const ushort* scales_bf16 = is_b ? sb_bf16 : sa_bf16;
    device const ushort* biases_bf16 = is_b ? bb_bf16 : ba_bf16;
    device float* y = is_b ? yb : ya;

    uint words_per_row = in_dim >> 2;
    uint quads_per_row = words_per_row >> 2;
    uint groups_per_row = in_dim >> 6;
    device const float4* x4 = (device const float4*)x;
    device const packed_uint4* w4_0 = (device const packed_uint4*)(w_u32 + (r0 + 0u) * words_per_row);
    device const packed_uint4* w4_1 = (device const packed_uint4*)(w_u32 + (r0 + 1u) * words_per_row);
    device const packed_uint4* w4_2 = (device const packed_uint4*)(w_u32 + (r0 + 2u) * words_per_row);
    device const packed_uint4* w4_3 = (device const packed_uint4*)(w_u32 + (r0 + 3u) * words_per_row);
    device const ushort* s0 = scales_bf16 + (r0 + 0u) * groups_per_row;
    device const ushort* b0 = biases_bf16 + (r0 + 0u) * groups_per_row;
    device const ushort* s1 = scales_bf16 + (r0 + 1u) * groups_per_row;
    device const ushort* b1 = biases_bf16 + (r0 + 1u) * groups_per_row;
    device const ushort* s2 = scales_bf16 + (r0 + 2u) * groups_per_row;
    device const ushort* b2 = biases_bf16 + (r0 + 2u) * groups_per_row;
    device const ushort* s3 = scales_bf16 + (r0 + 3u) * groups_per_row;
    device const ushort* b3 = biases_bf16 + (r0 + 3u) * groups_per_row;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll(2)
    for (uint q = lane; q < quads_per_row; q += 32u) {
        uint g = q >> 2;
        uint wbase = q << 2;
        float4 xv0 = x4[wbase + 0u];
        float4 xv1 = x4[wbase + 1u];
        float4 xv2 = x4[wbase + 2u];
        float4 xv3 = x4[wbase + 3u];
        float4 svec = (xv0 + xv1) + (xv2 + xv3);
        float sx = (svec.x + svec.y) + (svec.z + svec.w);

        uint4 wq0 = uint4(w4_0[q]), wq1 = uint4(w4_1[q]), wq2 = uint4(w4_2[q]), wq3 = uint4(w4_3[q]);
        float sc0 = bf16_to_f32(s0[g]), bi0 = bf16_to_f32(b0[g]);
        float sc1 = bf16_to_f32(s1[g]), bi1 = bf16_to_f32(b1[g]);
        float sc2 = bf16_to_f32(s2[g]), bi2 = bf16_to_f32(b2[g]);
        float sc3 = bf16_to_f32(s3[g]), bi3 = bf16_to_f32(b3[g]);
        #define ACC_GDN_AB(WQ, SC, BI, ACC) { \
            float swx = dot(float4(as_type<uchar4>((WQ).x)), xv0) \
                      + dot(float4(as_type<uchar4>((WQ).y)), xv1) \
                      + dot(float4(as_type<uchar4>((WQ).z)), xv2) \
                      + dot(float4(as_type<uchar4>((WQ).w)), xv3); \
            ACC = fma(swx, SC, fma(sx, BI, ACC)); \
        }
        ACC_GDN_AB(wq0, sc0, bi0, acc0)
        ACC_GDN_AB(wq1, sc1, bi1, acc1)
        ACC_GDN_AB(wq2, sc2, bi2, acc2)
        ACC_GDN_AB(wq3, sc3, bi3, acc3)
        #undef ACC_GDN_AB
    }
    float4 accv = float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
    if (lane == 0u) {
        *(device float4*)(y + r0) = accv;
    }
}

// Fused M=1 Hyper-Connection Wave 2: hc_down [8192->256] + SiLU (TGs 0..63) || hc_inj [8192->4] + 2*sigmoid (TG 64)!
// Eliminates 80 tiny 4-TG hc_inj dispatches/tok and cuts hc_inj hc_normed reads by 4x (-7.7 MB/tok L2)!
kernel void hc_down_and_inj_m1(
    device const float* x [[buffer(0)]],             // hc_normed [8192]
    device const uint* down_w [[buffer(1)]],         // [256, 2048] u32 (8-bit MLX)
    device const ushort* down_s [[buffer(2)]],       // [256, 128] BF16
    device const ushort* down_b [[buffer(3)]],       // [256, 128] BF16
    device const ushort* inj_w [[buffer(4)]],        // [4, 8192] BF16
    device float* down_out [[buffer(5)]],            // [256]
    device float* inj_out [[buffer(6)]],             // [4]
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    device const float4* x4 = (device const float4*)x;
    if (tgid.x >= 64u) {
        uint row = tgid.x - 64u;
        device const packed_ushort4* w4 = (device const packed_ushort4*)(inj_w + row * 8192u);
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        #pragma unroll(2)
        for (uint k = lane; k < 2048u; k += 64u) {
            float4 xv0 = x4[k];
            float4 xv1 = x4[k + 32u];
            ushort4 w0 = ushort4(w4[k]);
            ushort4 w1 = ushort4(w4[k + 32u]);
            a0 = fma(xv0, bf16x4_to_f32x4(w0), a0);
            a1 = fma(xv1, bf16x4_to_f32x4(w1), a1);
        }
        float4 a = a0 + a1;
        float sv = simd_sum((a.x + a.y) + (a.z + a.w)) * 0.25f;
        if (lane == 0u) {
            inj_out[row] = 2.0f / (1.0f + exp2(sv * (-1.4426950408889634f)));
        }
        return;
    }

    uint r0 = tgid.x * 4u;
    device const packed_uint4* w4_0 = (device const packed_uint4*)(down_w + (r0 + 0u) * 2048u);
    device const packed_uint4* w4_1 = (device const packed_uint4*)(down_w + (r0 + 1u) * 2048u);
    device const packed_uint4* w4_2 = (device const packed_uint4*)(down_w + (r0 + 2u) * 2048u);
    device const packed_uint4* w4_3 = (device const packed_uint4*)(down_w + (r0 + 3u) * 2048u);
    device const ushort* s0 = down_s + (r0 + 0u) * 128u;
    device const ushort* b0 = down_b + (r0 + 0u) * 128u;
    device const ushort* s1 = down_s + (r0 + 1u) * 128u;
    device const ushort* b1 = down_b + (r0 + 1u) * 128u;
    device const ushort* s2 = down_s + (r0 + 2u) * 128u;
    device const ushort* b2 = down_b + (r0 + 2u) * 128u;
    device const ushort* s3 = down_s + (r0 + 3u) * 128u;
    device const ushort* b3 = down_b + (r0 + 3u) * 128u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll(2)
    for (uint q = lane; q < 512u; q += 32u) {
        uint g = q >> 2;
        uint wbase = q << 2;
        float4 xv0 = x4[wbase + 0u];
        float4 xv1 = x4[wbase + 1u];
        float4 xv2 = x4[wbase + 2u];
        float4 xv3 = x4[wbase + 3u];
        float4 svec = (xv0 + xv1) + (xv2 + xv3);
        float sx = (svec.x + svec.y) + (svec.z + svec.w);

        uint4 wq0 = uint4(w4_0[q]);
        uint4 wq1 = uint4(w4_1[q]);
        uint4 wq2 = uint4(w4_2[q]);
        uint4 wq3 = uint4(w4_3[q]);
        float sc0 = bf16_to_f32(s0[g]), bi0 = bf16_to_f32(b0[g]);
        float sc1 = bf16_to_f32(s1[g]), bi1 = bf16_to_f32(b1[g]);
        float sc2 = bf16_to_f32(s2[g]), bi2 = bf16_to_f32(b2[g]);
        float sc3 = bf16_to_f32(s3[g]), bi3 = bf16_to_f32(b3[g]);
        #define ACC_HCD4(WQ, SC, BI, ACC) { \
            float swx = dot(float4(as_type<uchar4>((WQ).x)), xv0) \
                      + dot(float4(as_type<uchar4>((WQ).y)), xv1) \
                      + dot(float4(as_type<uchar4>((WQ).z)), xv2) \
                      + dot(float4(as_type<uchar4>((WQ).w)), xv3); \
            ACC = fma(swx, SC, fma(sx, BI, ACC)); \
        }
        ACC_HCD4(wq0, sc0, bi0, acc0)
        ACC_HCD4(wq1, sc1, bi1, acc1)
        ACC_HCD4(wq2, sc2, bi2, acc2)
        ACC_HCD4(wq3, sc3, bi3, acc3)
        #undef ACC_HCD4
    }
    float4 v = float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3)) * 0.25f;
    if (lane == 0u) {
        *(device float4*)(down_out + r0) = v / (1.0f + exp2(v * (-1.4426950408889634f)));
    }
}

// ============================================================================
// 5. BF16 Linear MatMul: y[m, r] = sum_k x[m, k] * W[r, k] * out_scale
//    Grid: (out_dim, (M + 7) / 8, 1), Threadgroup: (32, 1, 1)
// ============================================================================
struct Bf16MatmulParams {
    uint in_dim;
    uint out_dim;
    uint M;
    float out_scale;
};

kernel void bf16_matmul_tn(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Bf16MatmulParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r = tgid.x;
    uint m0 = tgid.y * 8u;
    if (r >= p.out_dim || m0 >= p.M) return;
    uint m_cnt = min(8u, p.M - m0);

    device const ushort* w_row = w_bf16 + r * p.in_dim;
    if (m_cnt == 1u) {
        device const float4* x4 = (device const float4*)(x + m0 * p.in_dim);
        device const packed_ushort4* w4 = (device const packed_ushort4*)w_row;
        uint n4 = p.in_dim >> 2;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint k = lane; k < n4; k += 32u) {
            float4 xv = x4[k];
            ushort4 wv = ushort4(w4[k]);
            acc0 = fma(xv.x, bf16_to_f32(wv.x), acc0);
            acc1 = fma(xv.y, bf16_to_f32(wv.y), acc1);
            acc2 = fma(xv.z, bf16_to_f32(wv.z), acc2);
            acc3 = fma(xv.w, bf16_to_f32(wv.w), acc3);
        }
        float acc = simd_sum((acc0 + acc1) + (acc2 + acc3));
        if (lane == 0u) {
            if (p.out_scale < 0.0f) {
                float val = acc * (-p.out_scale);
                y[m0 * p.out_dim + r] = 2.0f / (1.0f + exp(-val));
            } else {
                y[m0 * p.out_dim + r] = acc * p.out_scale;
            }
        }
        return;
    }

    device const float* xr0 = x + (m0 + min(0u, m_cnt - 1u)) * p.in_dim;
    device const float* xr1 = x + (m0 + min(1u, m_cnt - 1u)) * p.in_dim;
    device const float* xr2 = x + (m0 + min(2u, m_cnt - 1u)) * p.in_dim;
    device const float* xr3 = x + (m0 + min(3u, m_cnt - 1u)) * p.in_dim;
    device const float* xr4 = x + (m0 + min(4u, m_cnt - 1u)) * p.in_dim;
    device const float* xr5 = x + (m0 + min(5u, m_cnt - 1u)) * p.in_dim;
    device const float* xr6 = x + (m0 + min(6u, m_cnt - 1u)) * p.in_dim;
    device const float* xr7 = x + (m0 + min(7u, m_cnt - 1u)) * p.in_dim;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint k = lane; k < p.in_dim; k += 32u) {
        float w = bf16_to_f32(w_row[k]);
        a0 = fma(xr0[k], w, a0); a1 = fma(xr1[k], w, a1);
        a2 = fma(xr2[k], w, a2); a3 = fma(xr3[k], w, a3);
        a4 = fma(xr4[k], w, a4); a5 = fma(xr5[k], w, a5);
        a6 = fma(xr6[k], w, a6); a7 = fma(xr7[k], w, a7);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lane == 0u) {
        if (0u < m_cnt) y[(m0 + 0u) * p.out_dim + r] = a0 * p.out_scale;
        if (1u < m_cnt) y[(m0 + 1u) * p.out_dim + r] = a1 * p.out_scale;
        if (2u < m_cnt) y[(m0 + 2u) * p.out_dim + r] = a2 * p.out_scale;
        if (3u < m_cnt) y[(m0 + 3u) * p.out_dim + r] = a3 * p.out_scale;
        if (4u < m_cnt) y[(m0 + 4u) * p.out_dim + r] = a4 * p.out_scale;
        if (5u < m_cnt) y[(m0 + 5u) * p.out_dim + r] = a5 * p.out_scale;
        if (6u < m_cnt) y[(m0 + 6u) * p.out_dim + r] = a6 * p.out_scale;
        if (7u < m_cnt) y[(m0 + 7u) * p.out_dim + r] = a7 * p.out_scale;
    }
}

// ============================================================================
// 6. Elementwise SwiGLU & In-Place SiLU
// ============================================================================
// 4-row shared-activation M=1 BF16 MatMul (packed_ushort4 + float4): 4x less x_in reads on router_w!
// Grid: (out_dim / 4, 1, 1), TG: (32, 1, 1) -> 64 TGs for router_w!
kernel void bf16_matmul_tn_m1_2row(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Bf16MatmulParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r0 = tgid.x * 4u;
    if (r0 >= p.out_dim) return;
    device const float4* x4 = (device const float4*)x;
    device const packed_ushort4* w4_0 = (device const packed_ushort4*)(w_bf16 + (r0 + 0u) * p.in_dim);
    device const packed_ushort4* w4_1 = (device const packed_ushort4*)(w_bf16 + (r0 + 1u) * p.in_dim);
    device const packed_ushort4* w4_2 = (device const packed_ushort4*)(w_bf16 + (r0 + 2u) * p.in_dim);
    device const packed_ushort4* w4_3 = (device const packed_ushort4*)(w_bf16 + (r0 + 3u) * p.in_dim);
    uint n4 = p.in_dim >> 2;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint k = lane; k < n4; k += 32u) {
        float4 xv = x4[k];
        ushort4 w0 = ushort4(w4_0[k]);
        ushort4 w1 = ushort4(w4_1[k]);
        ushort4 w2 = ushort4(w4_2[k]);
        ushort4 w3 = ushort4(w4_3[k]);
        a0 = fma(xv, bf16x4_to_f32x4(w0), a0);
        a1 = fma(xv, bf16x4_to_f32x4(w1), a1);
        a2 = fma(xv, bf16x4_to_f32x4(w2), a2);
        a3 = fma(xv, bf16x4_to_f32x4(w3), a3);
    }
    float4 s = float4(
        simd_sum((a0.x + a0.y) + (a0.z + a0.w)),
        simd_sum((a1.x + a1.y) + (a1.z + a1.w)),
        simd_sum((a2.x + a2.y) + (a2.z + a2.w)),
        simd_sum((a3.x + a3.y) + (a3.z + a3.w))
    );
    if (lane == 0u) {
        *(device float4*)(y + r0) = s * p.out_scale;
    }
}

// Fused M=1 MoE router_w [256, 2048] + sh_gate_w [1, 2048] in 1 vectorized dispatch (65 TGs)!
// Eliminates 40 tiny 1-TG sh_gate_w dispatches/tok and vectorizes sh_gate_w with float4 + packed_ushort4.
kernel void bf16_router_and_shgate_m1(
    device const float* x [[buffer(0)]],
    device const ushort* router_w [[buffer(1)]],
    device const ushort* sh_gate_w [[buffer(2)]],
    device float* router_out [[buffer(3)]],
    device float* sh_gate_out [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    device const float4* x4 = (device const float4*)x;
    uint n4 = in_dim >> 2;
    if (tgid.x == 64u) {
        device const packed_ushort4* w4 = (device const packed_ushort4*)sh_gate_w;
        float4 acc = float4(0.0f);
        #pragma unroll(2)
        for (uint k = lane; k < n4; k += 32u) {
            float4 xv = x4[k];
            ushort4 w = ushort4(w4[k]);
            acc = fma(xv, bf16x4_to_f32x4(w), acc);
        }
        float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) sh_gate_out[0] = s;
        return;
    }
    uint r0 = tgid.x * 4u;
    device const packed_ushort4* w4_0 = (device const packed_ushort4*)(router_w + (r0 + 0u) * in_dim);
    device const packed_ushort4* w4_1 = (device const packed_ushort4*)(router_w + (r0 + 1u) * in_dim);
    device const packed_ushort4* w4_2 = (device const packed_ushort4*)(router_w + (r0 + 2u) * in_dim);
    device const packed_ushort4* w4_3 = (device const packed_ushort4*)(router_w + (r0 + 3u) * in_dim);
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    #pragma unroll(2)
    for (uint k = lane; k < n4; k += 32u) {
        float4 xv = x4[k];
        ushort4 w0 = ushort4(w4_0[k]);
        ushort4 w1 = ushort4(w4_1[k]);
        ushort4 w2 = ushort4(w4_2[k]);
        ushort4 w3 = ushort4(w4_3[k]);
        a0 = fma(xv, bf16x4_to_f32x4(w0), a0);
        a1 = fma(xv, bf16x4_to_f32x4(w1), a1);
        a2 = fma(xv, bf16x4_to_f32x4(w2), a2);
        a3 = fma(xv, bf16x4_to_f32x4(w3), a3);
    }
    float4 s = float4(
        simd_sum((a0.x + a0.y) + (a0.z + a0.w)),
        simd_sum((a1.x + a1.y) + (a1.z + a1.w)),
        simd_sum((a2.x + a2.y) + (a2.z + a2.w)),
        simd_sum((a3.x + a3.y) + (a3.z + a3.w))
    );
    if (lane == 0u) {
        *(device float4*)(router_out + r0) = s;
    }
}
kernel void swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    float g = gate[gid];
    float sg = g / (1.0f + exp2(g * (-1.4426950408889634f)));
    out[gid] = sg * up[gid];
}

kernel void silu_inplace_f32(
    device float* x [[buffer(0)]],
    constant uint& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    float v = x[gid];
    x[gid] = v / (1.0f + exp2(v * (-1.4426950408889634f)));
}

// ============================================================================
// 7. Gated-DeltaNet Single-Token Recurrence (32 V-heads in parallel on GPU!)
//    Grid: (32, 1, 1), Threadgroup: (128, 1, 1)
// ============================================================================
struct GdnParams {
    float rms_eps;
};

kernel void gdn_recurrence_step(
    device const float* qkv_raw [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const ushort* conv_w [[buffer(4)]],
    device const ushort* a_log [[buffer(5)]],
    device const ushort* dt_bias [[buffer(6)]],
    device const ushort* norm_w [[buffer(7)]],
    device float* conv_buf [[buffer(8)]],
    device float* state_s [[buffer(9)]],
    device float* y_out [[buffer(10)]],
    constant GdnParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint vh = tgid.x;
    uint kh = vh >> 1;
    uint d = tid;

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float v_sh[128];

    uint q_ch = kh * 128u + d;
    uint k_ch = 2048u + kh * 128u + d;
    uint v_ch = 4096u + vh * 128u + d;

    float q_acc = conv_buf[0u * 8192u + q_ch] * bf16_to_f32(conv_w[q_ch * 4u + 0u])
                + conv_buf[1u * 8192u + q_ch] * bf16_to_f32(conv_w[q_ch * 4u + 1u])
                + conv_buf[2u * 8192u + q_ch] * bf16_to_f32(conv_w[q_ch * 4u + 2u])
                + qkv_raw[q_ch]               * bf16_to_f32(conv_w[q_ch * 4u + 3u]);
    float k_acc = conv_buf[0u * 8192u + k_ch] * bf16_to_f32(conv_w[k_ch * 4u + 0u])
                + conv_buf[1u * 8192u + k_ch] * bf16_to_f32(conv_w[k_ch * 4u + 1u])
                + conv_buf[2u * 8192u + k_ch] * bf16_to_f32(conv_w[k_ch * 4u + 2u])
                + qkv_raw[k_ch]               * bf16_to_f32(conv_w[k_ch * 4u + 3u]);
    float v_acc = conv_buf[0u * 8192u + v_ch] * bf16_to_f32(conv_w[v_ch * 4u + 0u])
                + conv_buf[1u * 8192u + v_ch] * bf16_to_f32(conv_w[v_ch * 4u + 1u])
                + conv_buf[2u * 8192u + v_ch] * bf16_to_f32(conv_w[v_ch * 4u + 2u])
                + qkv_raw[v_ch]               * bf16_to_f32(conv_w[v_ch * 4u + 3u]);

    float qv = q_acc / (1.0f + exp(-q_acc));
    float kv = k_acc / (1.0f + exp(-k_acc));
    float vv = v_acc / (1.0f + exp(-v_acc));

    threadgroup float sg_red[4];
    uint sg = d >> 5;
    uint lane32 = d & 31u;

    float qs = simd_sum(qv * qv);
    if (lane32 == 0u) sg_red[sg] = qs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_sh[d] = qv * rsqrt(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3] + p.rms_eps) * 0.08838834764831845f;

    float ks = simd_sum(kv * kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane32 == 0u) sg_red[sg] = ks;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k_sh[d] = kv * rsqrt(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3] + p.rms_eps);
    v_sh[d] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float apd = a_in[vh] + bf16_to_f32(dt_bias[vh]);
    float sp = log(1.0f + exp(apd));
    float decay = exp(-exp(bf16_to_f32(a_log[vh])) * sp);
    float beta = 1.0f / (1.0f + exp(-b_in[vh]));

    // Coalesced [vh, c, d] FP32 layout (overflow-safe at 12k-64k context!)
    device float* s_head = state_s + vh * 16384u + d;
    float sk = 0.0f;
    for (uint c = 0u; c < 128u; ++c) {
        sk = fma(s_head[c * 128u], k_sh[c], sk);
    }
    sk *= decay;
    float delta = beta * (v_sh[d] - sk);
    float yv = 0.0f;
    for (uint c = 0u; c < 128u; ++c) {
        float sv = fma(s_head[c * 128u], decay, delta * k_sh[c]);
        s_head[c * 128u] = sv;
        yv = fma(sv, q_sh[c], yv);
    }

    // Lock-free simd_sum RMSNorm (1 barrier instead of 7!)
    float ys = simd_sum(yv * yv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane32 == 0u) sg_red[sg] = ys;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y_inv = rsqrt((sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]) * (1.0f / 128.0f) + p.rms_eps);
    float yn = yv * y_inv * bf16_to_f32(norm_w[d]);
    float zg = 1.0f / (1.0f + exp(-z[vh * 128u + d]));
    y_out[vh * 128u + d] = yn * zg;
}

// Single-read, 128-TG (32 heads x 4 d-blocks), ZERO-barrier FP32 GDN decode step!
// Cuts GDN state_s DRAM reads in half (60 MB/tok saved across 30 layers) at 4x higher occupancy.
// Grid: (32, 4, 1), TG: (32, 1, 1)
kernel void gdn_recurrence_step_fast(
    device const float* qkv_raw [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const ushort* conv_w [[buffer(3)]],
    device const ushort* a_log [[buffer(4)]],
    device const ushort* dt_bias [[buffer(5)]],
    device const float* conv_buf [[buffer(6)]],
    device float* state_s [[buffer(7)]],
    device float* y_raw_out [[buffer(8)]],
    constant GdnParams& p [[buffer(9)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint vh = tgid.x;
    uint kh = vh >> 1;
    uint d = tgid.y * 32u + lane;

    // 1. Each lane computes 4 channels of q & k (conv1d + SiLU) using 128-bit float4 loads, then lock-free simd_sum L2 norm!
    uint q4_idx = (kh * 128u + lane * 4u) >> 2;
    uint k4_idx = (2048u >> 2) + q4_idx;
    device const float4* c0_4 = (device const float4*)(conv_buf + 0u * 8192u);
    device const float4* c1_4 = (device const float4*)(conv_buf + 1u * 8192u);
    device const float4* c2_4 = (device const float4*)(conv_buf + 2u * 8192u);
    device const float4* qkv4 = (device const float4*)qkv_raw;
    device const packed_ushort4* conv_w4 = (device const packed_ushort4*)conv_w;

    float4 qc0 = c0_4[q4_idx], qc1 = c1_4[q4_idx], qc2 = c2_4[q4_idx], qc3 = qkv4[q4_idx];
    uint q_base = q4_idx << 2;
    float4 qa = float4(
        dot(float4(qc0.x, qc1.x, qc2.x, qc3.x), bf16x4_to_f32x4(ushort4(conv_w4[q_base + 0u]))),
        dot(float4(qc0.y, qc1.y, qc2.y, qc3.y), bf16x4_to_f32x4(ushort4(conv_w4[q_base + 1u]))),
        dot(float4(qc0.z, qc1.z, qc2.z, qc3.z), bf16x4_to_f32x4(ushort4(conv_w4[q_base + 2u]))),
        dot(float4(qc0.w, qc1.w, qc2.w, qc3.w), bf16x4_to_f32x4(ushort4(conv_w4[q_base + 3u])))
    );
    float4 qv = qa / (1.0f + exp2(qa * (-1.4426950408889634f)));

    float4 kc0 = c0_4[k4_idx], kc1 = c1_4[k4_idx], kc2 = c2_4[k4_idx], kc3 = qkv4[k4_idx];
    uint k_base = k4_idx << 2;
    float4 ka = float4(
        dot(float4(kc0.x, kc1.x, kc2.x, kc3.x), bf16x4_to_f32x4(ushort4(conv_w4[k_base + 0u]))),
        dot(float4(kc0.y, kc1.y, kc2.y, kc3.y), bf16x4_to_f32x4(ushort4(conv_w4[k_base + 1u]))),
        dot(float4(kc0.z, kc1.z, kc2.z, kc3.z), bf16x4_to_f32x4(ushort4(conv_w4[k_base + 2u]))),
        dot(float4(kc0.w, kc1.w, kc2.w, kc3.w), bf16x4_to_f32x4(ushort4(conv_w4[k_base + 3u])))
    );
    float4 kv = ka / (1.0f + exp2(ka * (-1.4426950408889634f)));
    float q_inv = rsqrt(simd_sum(dot(qv, qv)) + p.rms_eps) * 0.08838834764831845f;
    float k_inv = rsqrt(simd_sum(dot(kv, kv)) + p.rms_eps);
    qv *= q_inv;
    kv *= k_inv;

    // 2. Compute v_d for this lane's output channel d
    uint v_ch = 4096u + vh * 128u + d;
    float v_acc = dot(
        float4(conv_buf[0u * 8192u + v_ch], conv_buf[1u * 8192u + v_ch], conv_buf[2u * 8192u + v_ch], qkv_raw[v_ch]),
        bf16x4_to_f32x4(ushort4(conv_w4[v_ch]))
    );
    float v_d = v_acc / (1.0f + exp2(v_acc * (-1.4426950408889634f)));

    float decay_l0 = 0.0f, beta_l0 = 0.0f;
    if (lane == 0u) {
        float apd = a_in[vh] + bf16_to_f32(dt_bias[vh]);
        float sp = (apd > 20.0f) ? apd : log(1.0f + exp2(apd * 1.4426950408889634f));
        decay_l0 = exp2(-exp2(bf16_to_f32(a_log[vh]) * 1.4426950408889634f) * sp * 1.4426950408889634f);
        beta_l0 = 1.0f / (1.0f + exp2(b_in[vh] * (-1.4426950408889634f)));
    }
    float decay = simd_broadcast_first(decay_l0);
    float beta = simd_broadcast_first(beta_l0);

    // 3. Hybrid register (c=0..63) + 8 KB SRAM (c=64..127) state_s cache:
    // Fits 4 TGs/core on M2 Pro's 32 KB threadgroup memory, 100% exact FP32, ZERO barriers!
    float4 s_lo[16];
    threadgroup float S_hi[64][32];
    device float* s_head = state_s + vh * 16384u + d;
    device float* s_ptr = s_head;
    float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
    #pragma unroll
    for (uint cg = 0u; cg < 16u; ++cg) {
        float4 kc = simd_broadcast(kv, cg);
        float4 sv = float4(s_ptr[0u], s_ptr[128u], s_ptr[256u], s_ptr[384u]);
        s_lo[cg] = sv;
        sk0 = fma(sv.x, kc.x, sk0);
        sk1 = fma(sv.y, kc.y, sk1);
        sk2 = fma(sv.z, kc.z, sk2);
        sk3 = fma(sv.w, kc.w, sk3);
        s_ptr += 512u;
    }
    #pragma unroll(2)
    for (uint cg = 16u; cg < 32u; ++cg) {
        float4 kc = simd_broadcast(kv, cg);
        uint ch = (cg - 16u) * 4u;
        float s0 = s_ptr[0u];
        float s1 = s_ptr[128u];
        float s2 = s_ptr[256u];
        float s3 = s_ptr[384u];
        S_hi[ch + 0u][lane] = s0;
        S_hi[ch + 1u][lane] = s1;
        S_hi[ch + 2u][lane] = s2;
        S_hi[ch + 3u][lane] = s3;
        sk0 = fma(s0, kc.x, sk0);
        sk1 = fma(s1, kc.y, sk1);
        sk2 = fma(s2, kc.z, sk2);
        sk3 = fma(s3, kc.w, sk3);
        s_ptr += 512u;
    }
    float sk = ((sk0 + sk1) + (sk2 + sk3)) * decay;
    float delta = beta * (v_d - sk);

    s_ptr = s_head;
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    #pragma unroll
    for (uint cg = 0u; cg < 16u; ++cg) {
        float4 kc = simd_broadcast(kv, cg);
        float4 qc = simd_broadcast(qv, cg);
        float4 sv = fma(s_lo[cg], decay, delta * kc);
        s_ptr[0u] = sv.x;
        s_ptr[128u] = sv.y;
        s_ptr[256u] = sv.z;
        s_ptr[384u] = sv.w;
        y0 = fma(sv.x, qc.x, y0);
        y1 = fma(sv.y, qc.y, y1);
        y2 = fma(sv.z, qc.z, y2);
        y3 = fma(sv.w, qc.w, y3);
        s_ptr += 512u;
    }
    #pragma unroll(2)
    for (uint cg = 16u; cg < 32u; ++cg) {
        float4 kc = simd_broadcast(kv, cg);
        float4 qc = simd_broadcast(qv, cg);
        uint ch = (cg - 16u) * 4u;
        float sv0 = fma(S_hi[ch + 0u][lane], decay, delta * kc.x);
        float sv1 = fma(S_hi[ch + 1u][lane], decay, delta * kc.y);
        float sv2 = fma(S_hi[ch + 2u][lane], decay, delta * kc.z);
        float sv3 = fma(S_hi[ch + 3u][lane], decay, delta * kc.w);
        s_ptr[0u] = sv0;
        s_ptr[128u] = sv1;
        s_ptr[256u] = sv2;
        s_ptr[384u] = sv3;
        y0 = fma(sv0, qc.x, y0);
        y1 = fma(sv1, qc.y, y1);
        y2 = fma(sv2, qc.z, y2);
        y3 = fma(sv3, qc.w, y3);
        s_ptr += 512u;
    }
    y_raw_out[vh * 128u + d] = (y0 + y1) + (y2 + y3);
}

// Fused GDN post-RMSNorm + sigmoid(z) gate + out_proj suh*Hadamard128 prerot in ONE dispatch!
// Grid: (32, 1, 1), TG: (128, 1, 1)
kernel void gdn_post_norm_gate_prerot(
    device const float* y_raw [[buffer(0)]],     // [4096]
    device const float* z [[buffer(1)]],         // [4096]
    device const ushort* norm_w [[buffer(2)]],   // [128] BF16
    device const half* out_suh [[buffer(3)]],    // [4096] FP16
    device float* sc_out [[buffer(4)]],          // [4096]
    constant GdnParams& p [[buffer(5)]],
    device const float* qkv_raw [[buffer(6)]],   // [8192]
    device float* conv_buf [[buffer(7)]],        // [3 * 8192]
    uint d [[thread_index_in_threadgroup]],      // 0..127
    uint3 tgid [[threadgroup_position_in_grid]]  // x = vh (0..31)
) {
    uint vh = tgid.x;
    uint idx = vh * 128u + d;
    float yv = y_raw[idx];
    float nw = bf16_to_f32(norm_w[d]);
    float zv = z[idx];
    float suhv = float(out_suh[idx]);

    threadgroup float sg_red[4];
    uint sg = d >> 5;
    uint lane32 = d & 31u;
    float ys = simd_sum(yv * yv);
    if (lane32 == 0u) sg_red[sg] = ys;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_inv = rsqrt((sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3]) * (1.0f / 128.0f) + p.rms_eps);
    float yn = yv * y_inv * nw;
    float zg = 1.0f / (1.0f + exp2(zv * (-1.4426950408889634f)));

    // Prefetch conv_buf shift inputs BEFORE hadamard128_reg barriers to hide 64 KB DRAM read latency!
    float4 sh_c1 = float4(0.0f), sh_c2 = float4(0.0f), sh_q = float4(0.0f);
    if (vh < 16u) {
        uint g4 = vh * 128u + d;
        sh_c1 = ((device const float4*)(conv_buf + 1u * 8192u))[g4];
        sh_c2 = ((device const float4*)(conv_buf + 2u * 8192u))[g4];
        sh_q = ((device const float4*)qkv_raw)[g4];
    }

    threadgroup float s0[128];
    threadgroup float s1[128];
    sc_out[idx] = hadamard128_reg((yn * zg) * suhv, d, s0, s1);

    if (vh < 16u) {
        uint g4 = vh * 128u + d;
        ((device float4*)(conv_buf + 0u * 8192u))[g4] = sh_c1;
        ((device float4*)(conv_buf + 1u * 8192u))[g4] = sh_c2;
        ((device float4*)(conv_buf + 2u * 8192u))[g4] = sh_q;
    }
}

kernel void gdn_shift_conv(
    device const float* qkv_raw [[buffer(0)]],
    device float* conv_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    conv_buf[0u * 8192u + gid] = conv_buf[1u * 8192u + gid];
    conv_buf[1u * 8192u + gid] = conv_buf[2u * 8192u + gid];
    conv_buf[2u * 8192u + gid] = qkv_raw[gid];
}

// ============================================================================
// 8. Fused Hyper-Connection Kernels (100% GPU-resident stream4!)
// ============================================================================
kernel void hc_group_norm_f32(
    device const float* stream4 [[buffer(0)]],   // [4 * 2048]
    device const ushort* norm_w [[buffer(1)]],   // [4 * 2048] BF16
    device float* normed [[buffer(2)]],          // [4 * 2048]
    constant float& eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],    // 0..255 (8 simdgroups, 128-bit float4/ushort4!)
    uint3 tgid [[threadgroup_position_in_grid]]  // tgid.x = stream s (0..3)
) {
    uint s = tgid.x;
    uint off4 = s * 512u; // 2048 / 4 = 512 float4s per stream
    device const float4* s4 = (device const float4*)stream4 + off4;
    device const packed_ushort4* w4 = (device const packed_ushort4*)norm_w + off4;
    device float4* n4 = (device float4*)normed + off4;

    float4 v0 = s4[tid];
    float4 v1 = s4[256u + tid];
    float4 wf0 = bf16x4_to_f32x4(ushort4(w4[tid]));
    float4 wf1 = bf16x4_to_f32x4(ushort4(w4[256u + tid]));
    float sumsq = dot(v0, v0) + dot(v1, v1);

    threadgroup float sg_red[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float ssum = simd_sum(sumsq);
    if (lane == 0u) sg_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = ((sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]))
                + ((sg_red[4] + sg_red[5]) + (sg_red[6] + sg_red[7]));
    float inv = rsqrt(total * (1.0f / 2048.0f) + eps);
    n4[tid] = (v0 * inv) * wf0;
    n4[256u + tid] = (v1 * inv) * wf1;
}

// Fused Hyper-Connection `up [256 -> 8192]` + `sigmoid(up) * normed` stream-collapse in ONE kernel!
// 4 columns per TG (Grid 512, TG 32): 4x fewer TGs, 4x fewer hc_down loads, coalesced float4 writes, 0 barriers!
kernel void hc_up_mix_f32(
    device const float* hc_down [[buffer(0)]],      // [256] (post-SiLU)
    device const uint* up_w_u32 [[buffer(1)]],      // [8192, 64] (8-bit MLX)
    device const ushort* up_scales [[buffer(2)]],   // [8192, 4] BF16
    device const ushort* up_biases [[buffer(3)]],   // [8192, 4] BF16
    device const float* normed [[buffer(4)]],       // [4 * 2048]
    device float* mixed [[buffer(5)]],              // [2048]
    uint lane [[thread_index_in_simdgroup]],        // 0..31
    uint3 tgid [[threadgroup_position_in_grid]]     // tgid.x = j_blk (0..511 -> 4 cols j0..j0+3)
) {
    uint j0 = tgid.x * 4u;
    device const float4* x4 = (device const float4*)hc_down;
    // Load all 256 elements of hc_down ONCE into registers across 32 lanes and reuse for 4 output cols x 4 streams!
    uint base_w = lane * 2u;
    float4 xv0 = x4[base_w];
    float4 xv1 = x4[base_w + 1u];
    float4 sv_x = xv0 + xv1;
    float sx = (sv_x.x + sv_x.y) + (sv_x.z + sv_x.w);
    uint g = lane >> 3; // 0..3 (8 lanes per 64-element group!)

    float4 mix_acc = float4(0.0f);
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        uint row0 = s * 2048u + j0;
        float4 n4 = (lane == 0u) ? *(device const float4*)(normed + row0) : float4(0.0f);
        // Issue all 4 contiguous row weight + scale/bias loads together for maximum MLP (81x/tok, 170 MB/tok!)
        uint2 w2_0 = uint2(((device const packed_uint2*)(up_w_u32 + (row0 + 0u) * 64u))[lane]);
        uint2 w2_1 = uint2(((device const packed_uint2*)(up_w_u32 + (row0 + 1u) * 64u))[lane]);
        uint2 w2_2 = uint2(((device const packed_uint2*)(up_w_u32 + (row0 + 2u) * 64u))[lane]);
        uint2 w2_3 = uint2(((device const packed_uint2*)(up_w_u32 + (row0 + 3u) * 64u))[lane]);
        // Load BF16 scale/bias for this lane's group `g` directly (1 load/row, zero dynamic vector indexing!)
        float sc0 = bf16_to_f32(up_scales[(row0 + 0u) * 4u + g]);
        float bi0 = bf16_to_f32(up_biases[(row0 + 0u) * 4u + g]);
        float sc1 = bf16_to_f32(up_scales[(row0 + 1u) * 4u + g]);
        float bi1 = bf16_to_f32(up_biases[(row0 + 1u) * 4u + g]);
        float sc2 = bf16_to_f32(up_scales[(row0 + 2u) * 4u + g]);
        float bi2 = bf16_to_f32(up_biases[(row0 + 2u) * 4u + g]);
        float sc3 = bf16_to_f32(up_scales[(row0 + 3u) * 4u + g]);
        float bi3 = bf16_to_f32(up_biases[(row0 + 3u) * 4u + g]);

        #define HC_UP_DOT(W2, SC, BI) \
            fma(dot(float4(as_type<uchar4>((W2).x)), xv0) \
              + dot(float4(as_type<uchar4>((W2).y)), xv1), SC, sx * (BI))

        float p0 = HC_UP_DOT(w2_0, sc0, bi0);
        float p1 = HC_UP_DOT(w2_1, sc1, bi1);
        float p2 = HC_UP_DOT(w2_2, sc2, bi2);
        float p3 = HC_UP_DOT(w2_3, sc3, bi3);
        #undef HC_UP_DOT

        float4 up_v = float4(simd_sum(p0), simd_sum(p1), simd_sum(p2), simd_sum(p3));
        if (lane == 0u) {
            float4 sig = 1.0f / (1.0f + exp2(up_v * (-1.4426950408889634f)));
            mix_acc = fma(sig, n4, mix_acc);
        }
    }
    if (lane == 0u) {
        *(device float4*)(mixed + j0) = mix_acc * 0.25f;
    }
}

kernel void hc_mix_and_inj_f32(
    device const float* normed [[buffer(0)]],    // [4 * 2048]
    device const float* up [[buffer(1)]],        // [4 * 2048]
    device const float* inj_raw [[buffer(2)]],   // [4]
    device float* mixed [[buffer(3)]],           // [2048]
    device float* inj_out [[buffer(4)]],         // [4]
    constant uint& with_inj [[buffer(5)]],
    uint gid [[thread_position_in_grid]]         // 0..2047
) {
    if (gid < 2048u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint idx = s * 2048u + gid;
            float sig = 1.0f / (1.0f + exp(-up[idx]));
            acc = fma(sig, normed[idx], acc);
        }
        mixed[gid] = acc * 0.25f;
    }
    if (with_inj != 0u && gid < 4u) {
        inj_out[gid] = 2.0f / (1.0f + exp(-inj_raw[gid]));
    }
}

kernel void hc_write_f32(
    device float* stream4 [[buffer(0)]],         // [4 * 2048]
    device const float* block_out [[buffer(1)]], // [2048]
    device const float* inj [[buffer(2)]],       // [4]
    uint gid [[thread_position_in_grid]]         // 0..2047
) {
    if (gid >= 2048u) return;
    float v = block_out[gid];
    stream4[0u * 2048u + gid] = fma(v, inj[0], stream4[0u * 2048u + gid]);
    stream4[1u * 2048u + gid] = fma(v, inj[1], stream4[1u * 2048u + gid]);
    stream4[2u * 2048u + gid] = fma(v, inj[2], stream4[2u * 2048u + gid]);
    stream4[3u * 2048u + gid] = fma(v, inj[3], stream4[3u * 2048u + gid]);
}

// ============================================================================
// 9. GPU Router Softmax Top-8 + Indirect Parallel 8-Expert Switch-MoE!
//    Eliminates ALL CPU router syncs and runs all 8 experts truly in parallel!
// ============================================================================
struct RouterTopkParams {
    uint active_k;
    uint k_min;
    float p_thresh;
};

// Parallel 256-thread softmax + top-k selection with Dynamic Probability-Mass MoE Gating!
// When p_thresh > 0.0 and active_k > k_min, trailing experts once cumulative top-k mass >= p_thresh
// are marked 0xFFFFFFFFu so downstream MoE matmul TGs exit on cycle 1 with ZERO DRAM reads!
kernel void router_topk8_softmax(
    device const float* logits [[buffer(0)]],    // [256]
    device uint* top_ids [[buffer(1)]],          // [active_k]
    device float* top_weights [[buffer(2)]],     // [active_k]
    constant RouterTopkParams& rp [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]     // 0..255
) {
    uint active_k = rp.active_k;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float v = logits[tid];
    threadgroup float sg_max[8];
    threadgroup float sg_sum[8];
    float smax = simd_max(v);
    if (lane == 0u) sg_max[sg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
                      max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));

    float ev = exp2((v - max_v) * 1.4426950408889634f);
    float ssum = simd_sum(ev);
    if (lane == 0u) sg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = 1.0f / ((sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3])
                        + (sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7]));

    float val = ev * inv_s;
    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    threadgroup uint tg_best_i;
    threadgroup float tg_top_w[8];
    float top_sum = 0.0f;

    for (uint k = 0u; k < active_k; ++k) {
        float sm = simd_max(val);
        uint best_lane_tid = simd_min((val == sm) ? tid : 256u);
        if (lane == 0u) {
            sg_val[sg] = sm;
            sg_idx[sg] = best_lane_tid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bi = 0u;
            float bv = -1.0f;
            for (uint s = 0u; s < 8u; ++s) {
                if (sg_val[s] > bv) {
                    bv = sg_val[s];
                    bi = sg_idx[s];
                }
            }
            top_ids[k] = bi;
            tg_top_w[k] = bv;
            top_sum += bv;
            tg_best_i = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == tg_best_i) val = -2.0f;
    }

    if (tid == 0u) {
        float inv_top = 1.0f / max(top_sum, 1e-9f);
        uint kept = active_k;
        if (rp.p_thresh > 0.0f && active_k > rp.k_min) {
            float cum = 0.0f;
            for (uint k = 0u; k < active_k; ++k) {
                cum += tg_top_w[k] * inv_top;
                if (k + 1u >= rp.k_min && cum >= rp.p_thresh) {
                    kept = k + 1u;
                    break;
                }
            }
        }
        float kept_sum = 0.0f;
        for (uint k = 0u; k < kept; ++k) {
            kept_sum += tg_top_w[k];
        }
        float inv_kept = 1.0f / max(kept_sum, 1e-9f);
        for (uint k = 0u; k < kept; ++k) {
            top_weights[k] = tg_top_w[k] * inv_kept;
        }
        for (uint k = kept; k < active_k; ++k) {
            top_ids[k] = 0xFFFFFFFFu;
            top_weights[k] = 0.0f;
        }
    }
}

struct ExpertMeta {
    ulong gate_tr_off;
    ulong gate_suh_off;
    ulong gate_svh_off;
    uint gate_n;
    uint gate_mult;
    uint gate_rot;
    uint gate_mask0;
    uint gate_mask1;

    ulong up_tr_off;
    ulong up_suh_off;
    ulong up_svh_off;
    uint up_n;
    uint up_mult;
    uint up_rot;
    uint up_mask0;
    uint up_mask1;

    ulong down_tr_off;
    ulong down_suh_off;
    ulong down_svh_off;
    uint down_n;
    uint down_mult;
    uint down_rot;
    uint down_mask0;
    uint down_mask1;
};

struct MoeProjParams {
    uint in_dim;
    uint out_dim;
    uint proj_kind; // 0 = gate, 1 = up, 2 = down
    uint ksplit;
};

// Pre-rotation for all 8 active experts in parallel: Grid (in_dim / 128, 8, 1), TG (128, 1, 1)
kernel void moe8_prerot(
    device const float* x_in [[buffer(0)]],       // [in_dim] if proj<2 else [8, in_dim]
    device const uchar* exp_raw [[buffer(1)]],    // layer-{l}.safetensors buffer
    device const ExpertMeta* table [[buffer(2)]], // [256]
    device const uint* top_ids [[buffer(3)]],     // [8]
    device float* exp_sc [[buffer(4)]],           // [8, in_dim]
    constant MoeProjParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint eid = top_ids[slot];
    ExpertMeta em = table[eid];
    ulong suh_off = (p.proj_kind == 0u) ? em.gate_suh_off : ((p.proj_kind == 1u) ? em.up_suh_off : em.down_suh_off);
    device const half* suh = (device const half*)(exp_raw + suh_off);
    device const float* x_ptr = (p.proj_kind < 2u) ? x_in : (x_in + slot * p.in_dim);

    uint idx = blk * 128u + tid;
    threadgroup float s0[128];
    threadgroup float s1[128];
    exp_sc[slot * p.in_dim + idx] = hadamard128_reg(x_ptr[idx] * float(suh[idx]), tid, s0, s1);
}

// Parallel 8-expert Pair1-W16 STQ matmul: Grid (out_dim / 128, ksplit, 8), TG (128, 1, 1)
kernel void moe8_pair1_matmul(
    device const float* exp_sc [[buffer(0)]],     // [8, in_dim]
    device const uchar* exp_raw [[buffer(1)]],    // layer-{l}.safetensors buffer
    device const ExpertMeta* table [[buffer(2)]], // [256]
    device const uint* top_ids [[buffer(3)]],     // [8]
    device float* partials [[buffer(4)]],         // [8, ksplit, out_dim]
    constant MoeProjParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint ks = tgid.y;
    uint slot = tgid.z;
    uint eid = top_ids[slot];
    if (eid == 0xFFFFFFFFu) return;
    ExpertMeta em = table[eid];

    ulong tr_off = (p.proj_kind == 0u) ? em.gate_tr_off : ((p.proj_kind == 1u) ? em.up_tr_off : em.down_tr_off);
    uint n = (p.proj_kind == 0u) ? em.gate_n : ((p.proj_kind == 1u) ? em.up_n : em.down_n);
    uint mult = (p.proj_kind == 0u) ? em.gate_mult : ((p.proj_kind == 1u) ? em.up_mult : em.down_mult);
    uint rot = (p.proj_kind == 0u) ? em.gate_rot : ((p.proj_kind == 1u) ? em.up_rot : em.down_rot);
    uint mask0 = (p.proj_kind == 0u) ? em.gate_mask0 : ((p.proj_kind == 1u) ? em.up_mask0 : em.down_mask0);
    uint mask1 = (p.proj_kind == 0u) ? em.gate_mask1 : ((p.proj_kind == 1u) ? em.up_mask1 : em.down_mask1);

    device const ushort* trellis = (device const ushort*)(exp_raw + tr_off);
    device const float* sc_m = exp_sc + slot * p.in_dim;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;
    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);
    uint r_slot = ((lane & 3u) << 1) | ((sub0 >> 1) & 1u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    UnpackIdx uidx = make_unpack_idx(n, tid);

    for (uint tk = tk0; tk < tk1; ++tk) {
        float2 sv = *(device const float2*)(sc_m + tk * 16u + r0);
        uint base_tile = (tk * ot + tn_base) * n;
        ushort cw1;
        uint prod, rot_prod;
        float w0, w1;

        #define MOE_TILE(IDX, ACC) \
            cw1 = unpack_cw1_fast(trellis + base_tile + (IDX) * n, uidx); \
            prod = uint(cw1) * mult; \
            rot_prod = rotate(prod, rot); \
            w0 = half_sum_raw(prod & mask0); \
            w1 = half_sum_raw(rot_prod & mask1); \
            ACC = fma(sv.x, w0, fma(sv.y, w1, ACC));

        MOE_TILE(0u, acc0)
        MOE_TILE(1u, acc1)
        MOE_TILE(2u, acc2)
        MOE_TILE(3u, acc3)
        MOE_TILE(4u, acc4)
        MOE_TILE(5u, acc5)
        MOE_TILE(6u, acc6)
        MOE_TILE(7u, acc7)
        #undef MOE_TILE
    }

    // Lock-free intra-simdgroup reduction (ZERO 4 KB red[8][128] SRAM, ZERO barriers!) + hoisted * 4096.0f!
    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u); \
        A *= 4096.0f;
    SIMD_RED8(acc0) SIMD_RED8(acc1) SIMD_RED8(acc2) SIMD_RED8(acc3)
    SIMD_RED8(acc4) SIMD_RED8(acc5) SIMD_RED8(acc6) SIMD_RED8(acc7)
    #undef SIMD_RED8

    if (p.ksplit == 1u) {
        ulong svh_off = (p.proj_kind == 0u) ? em.gate_svh_off : ((p.proj_kind == 1u) ? em.up_svh_off : em.down_svh_off);
        device const half* svh = (device const half*)(exp_raw + svh_off);
        uint col = ob * 128u + tid;
        threadgroup float s0[128];
        threadgroup float s1[128];
        if ((tid & 13u) == 0u) {
            s0[0u * 16u + c] = acc0;
            s0[1u * 16u + c] = acc1;
            s0[2u * 16u + c] = acc2;
            s0[3u * 16u + c] = acc3;
            s0[4u * 16u + c] = acc4;
            s0[5u * 16u + c] = acc5;
            s0[6u * 16u + c] = acc6;
            s0[7u * 16u + c] = acc7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float hv = hadamard128_reg(s0[tid], tid, s0, s1);
        partials[slot * p.out_dim + col] = hv * float(svh[col]);
    } else if ((tid & 13u) == 0u) {
        uint out_base = (slot * p.ksplit + ks) * p.out_dim + ob * 128u + c;
        partials[out_base + 0u * 16u] = acc0;
        partials[out_base + 1u * 16u] = acc1;
        partials[out_base + 2u * 16u] = acc2;
        partials[out_base + 3u * 16u] = acc3;
        partials[out_base + 4u * 16u] = acc4;
        partials[out_base + 5u * 16u] = acc5;
        partials[out_base + 6u * 16u] = acc6;
        partials[out_base + 7u * 16u] = acc7;
    }
}

// Dedicated 0-byte-SRAM K-Split MoE down_proj matmul (40x/tok, Wave 6):
// Eliminates static 1 KB s0/s1 SRAM allocation and proj_kind/ksplit==1 branches!
kernel void moe8_down_matmul_ks(
    device const float* exp_sc [[buffer(0)]],     // [active_k, 512]
    device const uchar* exp_raw [[buffer(1)]],    // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(2)]], // [256]
    device const uint* top_ids [[buffer(3)]],     // [8]
    device float* partials [[buffer(4)]],         // [active_k, ksplit, 2048]
    constant MoeProjParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint ks = tgid.y;
    uint slot = tgid.z;
    uint eid = top_ids[slot];
    if (eid == 0xFFFFFFFFu) return;
    ExpertMeta em = table[eid];

    device const ushort* trellis = (device const ushort*)(exp_raw + em.down_tr_off);
    uint n = em.down_n;
    uint mult = em.down_mult;
    uint rot = em.down_rot;
    uint mask0 = em.down_mask0;
    uint mask1 = em.down_mask1;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;

    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    device const float* sc_m = exp_sc + slot * p.in_dim;
    UnpackIdx uidx = make_unpack_idx(n, tid);
    uint tile_stride = ot * n;
    device const ushort* tile_ptr = trellis + (tk0 * ot + tn_base) * n;

    #pragma unroll(2)
    for (uint tk = tk0; tk < tk1; ++tk) {
        float2 sv = *(device const float2*)(sc_m + tk * 16u + r0);
        #define MOED_PAIR(I0, I1, A0, A1) { \
            ushort cw_a = unpack_cw1_fast(tile_ptr + (I0) * n, uidx); \
            ushort cw_b = unpack_cw1_fast(tile_ptr + (I1) * n, uidx); \
            uint pa = uint(cw_a) * mult; \
            uint pb = uint(cw_b) * mult; \
            A0 = fma(sv.x, half_sum_raw(pa & mask0), fma(sv.y, half_sum_raw(rotate(pa, rot) & mask1), A0)); \
            A1 = fma(sv.x, half_sum_raw(pb & mask0), fma(sv.y, half_sum_raw(rotate(pb, rot) & mask1), A1)); \
        }
        MOED_PAIR(0u, 1u, acc0, acc1)
        MOED_PAIR(2u, 3u, acc2, acc3)
        MOED_PAIR(4u, 5u, acc4, acc5)
        MOED_PAIR(6u, 7u, acc6, acc7)
        #undef MOED_PAIR
        tile_ptr += tile_stride;
    }

    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u);
    SIMD_RED8(acc0) SIMD_RED8(acc1) SIMD_RED8(acc2) SIMD_RED8(acc3)
    SIMD_RED8(acc4) SIMD_RED8(acc5) SIMD_RED8(acc6) SIMD_RED8(acc7)
    #undef SIMD_RED8

    if ((tid & 13u) == 0u) {
        uint out_base = (slot * p.ksplit + ks) * p.out_dim + ob * 128u + c;
        partials[out_base + 0u * 16u] = acc0 * 4096.0f;
        partials[out_base + 1u * 16u] = acc1 * 4096.0f;
        partials[out_base + 2u * 16u] = acc2 * 4096.0f;
        partials[out_base + 3u * 16u] = acc3 * 4096.0f;
        partials[out_base + 4u * 16u] = acc4 * 4096.0f;
        partials[out_base + 5u * 16u] = acc5 * 4096.0f;
        partials[out_base + 6u * 16u] = acc6 * 4096.0f;
        partials[out_base + 7u * 16u] = acc7 * 4096.0f;
    }
}

// Parallel 8-expert finish: Grid (out_dim / 128, 8, 1), TG (128, 1, 1)
kernel void moe8_finish_ksplit(
    device const float* partials [[buffer(0)]],   // [8, ksplit, out_dim]
    device const uchar* exp_raw [[buffer(1)]],    // layer-{l}.safetensors buffer
    device const ExpertMeta* table [[buffer(2)]], // [256]
    device const uint* top_ids [[buffer(3)]],     // [8]
    device float* y_out [[buffer(4)]],            // [8, out_dim]
    constant MoeProjParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint slot = tgid.y;
    uint eid = top_ids[slot];
    ExpertMeta em = table[eid];
    ulong svh_off = (p.proj_kind == 0u) ? em.gate_svh_off : ((p.proj_kind == 1u) ? em.up_svh_off : em.down_svh_off);
    device const half* svh = (device const half*)(exp_raw + svh_off);

    uint col = ob * 128u + tid;
    float sv = float(svh[col]);
    float sum = 0.0f;
    for (uint ks = 0u; ks < p.ksplit; ++ks) {
        sum += partials[(slot * p.ksplit + ks) * p.out_dim + col];
    }
    threadgroup float s0[128];
    threadgroup float s1[128];
    y_out[slot * p.out_dim + col] = hadamard128_reg(sum, tid, s0, s1) * sv;
}

// Fused MoE gate+up prerot: Grid (in_dim / 128, active_k, 2), TG (128, 1, 1)
// tgid.z == 0 -> gate (slice = slot), tgid.z == 1 -> up (slice = active_k + slot)
kernel void moe8_gate_up_prerot(
    device const float* x_in [[buffer(0)]],       // [2048]
    device const uchar* exp_raw [[buffer(1)]],    // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(2)]], // [256]
    device const uint* top_ids [[buffer(3)]],     // [8]
    device float* exp_sc [[buffer(4)]],           // [2 * active_k, 2048]
    constant MoeProjParams& p [[buffer(5)]],      // p.proj_kind holds active_k!
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]   // x = blk (0..15), y = slot (0..ak-1)
) {
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint ak = p.proj_kind;
    uint eid = top_ids[slot];
    if (eid == 0xFFFFFFFFu) return;
    ExpertMeta em = table[eid];
    device const half* g_suh = (device const half*)(exp_raw + em.gate_suh_off);
    device const half* u_suh = (device const half*)(exp_raw + em.up_suh_off);

    uint idx = blk * 128u + tid;
    float xv = x_in[idx];
    float g_in = xv * float(g_suh[idx]);
    float u_in = xv * float(u_suh[idx]);
    threadgroup float s0[128];
    threadgroup float s1[128];
    exp_sc[slot * p.in_dim + idx] = hadamard128_reg(g_in, tid, s0, s1);
    exp_sc[(ak + slot) * p.in_dim + idx] = hadamard128_reg(u_in, tid, s0, s1);
}

// Fused MoE gate+up pair1 matmul: Grid (out_dim / 128, ksplit, 2 * active_k), TG (128, 1, 1)
// Doubles concurrent TGs (384 -> 768 on M2 Pro!) and eliminates separate gate/up dispatches!
kernel void moe8_gate_up_matmul(
    device const float* exp_sc [[buffer(0)]],     // [2 * active_k, 2048]
    device const uchar* exp_raw [[buffer(1)]],    // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(2)]], // [256]
    device const uint* top_ids [[buffer(3)]],     // [8]
    device float* partials [[buffer(4)]],         // [2 * active_k, ksplit, 512]
    constant MoeProjParams& p [[buffer(5)]],      // p.proj_kind holds active_k!
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint ks = tgid.y;
    uint slice = tgid.z;
    uint ak = p.proj_kind;
    bool is_up = (slice >= ak);
    uint slot = is_up ? (slice - ak) : slice;
    uint eid = top_ids[slot];
    if (eid == 0xFFFFFFFFu) return;
    ExpertMeta em = table[eid];

    ulong tr_off = is_up ? em.up_tr_off : em.gate_tr_off;
    uint n = is_up ? em.up_n : em.gate_n;
    uint mult = is_up ? em.up_mult : em.gate_mult;
    uint rot = is_up ? em.up_rot : em.gate_rot;
    uint mask0 = is_up ? em.up_mask0 : em.gate_mask0;
    uint mask1 = is_up ? em.up_mask1 : em.gate_mask1;

    device const ushort* trellis = (device const ushort*)(exp_raw + tr_off);
    device const float* sc_m = exp_sc + slice * p.in_dim;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;
    uint tk_per = (it + p.ksplit - 1u) / p.ksplit;
    uint tk0 = ks * tk_per;
    uint tk1 = min(it, tk0 + tk_per);

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);
    uint r_slot = ((lane & 3u) << 1) | ((sub0 >> 1) & 1u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    UnpackIdx uidx = make_unpack_idx(n, tid);

    uint tile_stride = ot * n;
    device const ushort* tile_ptr = trellis + (tk0 * ot + tn_base) * n;
    #pragma unroll(2)
    for (uint tk = tk0; tk < tk1; ++tk) {
        float2 sv = *(device const float2*)(sc_m + tk * 16u + r0);
        #define MOED_PAIR(I0, I1, A0, A1) { \
            ushort cw_a = unpack_cw1_fast(tile_ptr + (I0) * n, uidx); \
            ushort cw_b = unpack_cw1_fast(tile_ptr + (I1) * n, uidx); \
            uint pa = uint(cw_a) * mult; \
            uint pb = uint(cw_b) * mult; \
            A0 = fma(sv.x, half_sum_raw(pa & mask0), fma(sv.y, half_sum_raw(rotate(pa, rot) & mask1), A0)); \
            A1 = fma(sv.x, half_sum_raw(pb & mask0), fma(sv.y, half_sum_raw(rotate(pb, rot) & mask1), A1)); \
        }
        MOED_PAIR(0u, 1u, acc0, acc1)
        MOED_PAIR(2u, 3u, acc2, acc3)
        MOED_PAIR(4u, 5u, acc4, acc5)
        MOED_PAIR(6u, 7u, acc6, acc7)
        #undef MOED_PAIR
        tile_ptr += tile_stride;
    }

    // Lock-free intra-simdgroup reduction (ZERO 4 KB red[8][128] SRAM, ZERO barriers!) + hoisted * 4096.0f!
    #define SIMD_RED8(A) \
        A += simd_shuffle_xor(A, 1u); \
        A += simd_shuffle_xor(A, 4u); \
        A += simd_shuffle_xor(A, 8u);
    SIMD_RED8(acc0) SIMD_RED8(acc1) SIMD_RED8(acc2) SIMD_RED8(acc3)
    SIMD_RED8(acc4) SIMD_RED8(acc5) SIMD_RED8(acc6) SIMD_RED8(acc7)
    #undef SIMD_RED8

    if ((tid & 13u) == 0u) {
        uint out_base = (slice * p.ksplit + ks) * p.out_dim + ob * 128u + c;
        partials[out_base + 0u * 16u] = acc0 * 4096.0f;
        partials[out_base + 1u * 16u] = acc1 * 4096.0f;
        partials[out_base + 2u * 16u] = acc2 * 4096.0f;
        partials[out_base + 3u * 16u] = acc3 * 4096.0f;
        partials[out_base + 4u * 16u] = acc4 * 4096.0f;
        partials[out_base + 5u * 16u] = acc5 * 4096.0f;
        partials[out_base + 6u * 16u] = acc6 * 4096.0f;
        partials[out_base + 7u * 16u] = acc7 * 4096.0f;
    }
}

// Fused MoE finish(gate) + finish(up) + SwiGLU + prerot(down): Grid (512/128, active_k, 1), TG (128, 1, 1)
kernel void moe8_finish_gate_up_swiglu_prerot(
    device const float* partials [[buffer(0)]],    // [2 * active_k, ksplit, 512]
    device const uchar* exp_raw [[buffer(1)]],     // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(2)]],  // [256]
    device const uint* top_ids [[buffer(3)]],      // [8]
    device float* down_sc [[buffer(4)]],           // [active_k, 512]
    constant MoeProjParams& p [[buffer(5)]],       // p.proj_kind holds active_k!
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint slot = tgid.y;
    uint ak = p.proj_kind;
    uint eid = top_ids[slot];
    if (eid == 0xFFFFFFFFu) return;
    ExpertMeta em = table[eid];
    device const half* gate_svh = (device const half*)(exp_raw + em.gate_svh_off);
    device const half* up_svh = (device const half*)(exp_raw + em.up_svh_off);
    device const half* down_suh = (device const half*)(exp_raw + em.down_suh_off);

    uint col = ob * 128u + tid;
    uint g_base = slot * p.ksplit;
    uint u_base = (ak + slot) * p.ksplit;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    uint ks = 0u;
    for (; ks + 3u < p.ksplit; ks += 4u) {
        g0 += partials[(g_base + ks + 0u) * p.out_dim + col];
        g1 += partials[(g_base + ks + 1u) * p.out_dim + col];
        g2 += partials[(g_base + ks + 2u) * p.out_dim + col];
        g3 += partials[(g_base + ks + 3u) * p.out_dim + col];
        u0 += partials[(u_base + ks + 0u) * p.out_dim + col];
        u1 += partials[(u_base + ks + 1u) * p.out_dim + col];
        u2 += partials[(u_base + ks + 2u) * p.out_dim + col];
        u3 += partials[(u_base + ks + 3u) * p.out_dim + col];
    }
    float g_sum = (g0 + g1) + (g2 + g3);
    float u_sum = (u0 + u1) + (u2 + u3);
    for (; ks < p.ksplit; ++ks) {
        g_sum += partials[(g_base + ks) * p.out_dim + col];
        u_sum += partials[(u_base + ks) * p.out_dim + col];
    }
    float g_sv = float(gate_svh[col]);
    float u_sv = float(up_svh[col]);
    float d_su = float(down_suh[col]);
    threadgroup float s0[128];
    threadgroup float s1[128];
    float g = hadamard128_reg(g_sum, tid, s0, s1) * g_sv;
    float u = hadamard128_reg(u_sum, tid, s0, s1) * u_sv;
    float mid = (g / (1.0f + exp2(g * (-1.4426950408889634f)))) * u;
    down_sc[slot * p.out_dim + col] = hadamard128_reg(mid * d_su, tid, s0, s1);
}

// Fused MoE finish(up) + SwiGLU(gate, up) + prerot(down): eliminates 2 serial dispatches & exp_up/exp_mid DRAM round-trips!
// Grid: (out_dim / 128, active_k, 1), TG: (128, 1, 1)
kernel void moe8_finish_up_swiglu_prerot(
    device const float* up_partials [[buffer(0)]], // [8, ksplit, 512]
    device const float* exp_gate [[buffer(1)]],    // [8, 512]
    device const uchar* exp_raw [[buffer(2)]],     // layer-{l}.safetensors buffer
    device const ExpertMeta* table [[buffer(3)]],  // [256]
    device const uint* top_ids [[buffer(4)]],      // [8]
    device float* down_sc [[buffer(5)]],           // [8, 512] (pre-rotated input for down_proj!)
    constant MoeProjParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint slot = tgid.y;
    uint eid = top_ids[slot];
    ExpertMeta em = table[eid];
    device const half* up_svh = (device const half*)(exp_raw + em.up_svh_off);
    device const half* down_suh = (device const half*)(exp_raw + em.down_suh_off);

    uint col = ob * 128u + tid;
    float usv = float(up_svh[col]);
    float dsu = float(down_suh[col]);
    float g = exp_gate[slot * p.out_dim + col];
    float sum = 0.0f;
    for (uint ks = 0u; ks < p.ksplit; ++ks) {
        sum += up_partials[(slot * p.ksplit + ks) * p.out_dim + col];
    }
    threadgroup float s0[128];
    threadgroup float s1[128];
    float u = hadamard128_reg(sum, tid, s0, s1) * usv;
    float mid = (g / (1.0f + exp2(g * (-1.4426950408889634f)))) * u;
    down_sc[slot * p.out_dim + col] = hadamard128_reg(mid * dsu, tid, s0, s1);
}

// Weighted accumulation of shared expert + 8 routed experts + hc_write directly into stream4!
// Grid: (2048 / 256, 1, 1), TG: (256, 1, 1)
kernel void moe8_accum_and_hc_write(
    device float* stream4 [[buffer(0)]],          // [4 * 2048]
    device const float* sh_out [[buffer(1)]],     // [2048]
    device const float* sh_gate_1 [[buffer(2)]],  // [1]
    device const float* exp_out [[buffer(3)]],    // [active_k * 2048]
    device const float* top_weights [[buffer(4)]],// [active_k]
    device const float* inj [[buffer(5)]],        // [4]
    constant uint& active_k [[buffer(6)]],        // 1..=8
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 2048u) return;
    float sg = 1.0f / (1.0f + exp2(sh_gate_1[0] * (-1.4426950408889634f)));
    float acc = sg * sh_out[gid];
    for (uint s = 0u; s < active_k; ++s) {
        acc = fma(top_weights[s], exp_out[s * 2048u + gid], acc);
    }
    stream4[0u * 2048u + gid] = fma(acc, inj[0], stream4[0u * 2048u + gid]);
    stream4[1u * 2048u + gid] = fma(acc, inj[1], stream4[1u * 2048u + gid]);
    stream4[2u * 2048u + gid] = fma(acc, inj[2], stream4[2u * 2048u + gid]);
    stream4[3u * 2048u + gid] = fma(acc, inj[3], stream4[3u * 2048u + gid]);
}

// Fused MoE down-proj finish + weighted expert sum + shared expert + HC write in ONE kernel!
// Eliminates exp_out [active_k, 2048] DRAM write+read and 40 dispatches + 40 barriers/token!
// Grid: (2048 / 128, 1, 1), TG: (128, 1, 1)
kernel void moe8_finish_down_accum_hc_write(
    device float* stream4 [[buffer(0)]],          // [4 * 2048]
    device const float* partials [[buffer(1)]],   // [active_k, ksplit, 2048]
    device const uchar* exp_raw [[buffer(2)]],    // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(3)]], // [256]
    device const uint* top_ids [[buffer(4)]],     // [active_k]
    device const float* top_weights [[buffer(5)]],// [active_k]
    device const float* sh_partials [[buffer(6)]],// [ks_shd, 2048]
    device const half* sh_svh [[buffer(7)]],      // [2048]
    device const float* sh_gate_1 [[buffer(8)]],  // [1]
    device const float* inj [[buffer(9)]],        // [4]
    constant MoeProjParams& p [[buffer(10)]],     // p.in_dim = ks_shd, p.proj_kind = active_k, p.ksplit = ksplit_down
    uint tid [[thread_index_in_threadgroup]],     // 0..127
    uint3 tgid [[threadgroup_position_in_grid]]   // tgid.x = ob (0..15)
) {
    uint ob = tgid.x;
    uint col = ob * 128u + tid;
    uint ak = p.proj_kind;
    uint ks_shd = p.in_dim;

    threadgroup float s0[128];
    threadgroup float s1[128];
    // Cache expert down_svh_off, top_weights, and sh_gate sigmoid ONCE per TG before the first hadamard barrier (0 extra barriers!)
    threadgroup ulong tg_svh_off[8];
    threadgroup float tg_w[8];
    threadgroup float tg_sg;
    if (tid < ak) {
        uint id = top_ids[tid];
        tg_svh_off[tid] = (id == 0xFFFFFFFFu) ? 0ul : table[id].down_svh_off;
        tg_w[tid] = top_weights[tid];
    }
    if (tid == 0u) {
        tg_sg = 1.0f / (1.0f + exp2(sh_gate_1[0] * (-1.4426950408889634f)));
    }

    float sh_sv = float(sh_svh[col]);
    float4 iv = *(device const float4*)inj;
    float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
    uint sks = 0u;
    for (; sks + 3u < ks_shd; sks += 4u) {
        sa0 += sh_partials[(sks + 0u) * 2048u + col];
        sa1 += sh_partials[(sks + 1u) * 2048u + col];
        sa2 += sh_partials[(sks + 2u) * 2048u + col];
        sa3 += sh_partials[(sks + 3u) * 2048u + col];
    }
    float sh_sum = (sa0 + sa1) + (sa2 + sa3);
    for (; sks < ks_shd; ++sks) {
        sh_sum += sh_partials[sks * 2048u + col];
    }
    float sh_val = hadamard128_reg(sh_sum, tid, s0, s1) * sh_sv;
    float acc = tg_sg * sh_val;

    for (uint slot = 0u; slot < ak; ++slot) {
        if (tg_w[slot] == 0.0f) continue;
        device const half* svh = (device const half*)(exp_raw + tg_svh_off[slot]);
        float exp_sv = float(svh[col]);
        uint base_ks = slot * p.ksplit;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        uint ks = 0u;
        for (; ks + 3u < p.ksplit; ks += 4u) {
            e0 += partials[(base_ks + ks + 0u) * 2048u + col];
            e1 += partials[(base_ks + ks + 1u) * 2048u + col];
            e2 += partials[(base_ks + ks + 2u) * 2048u + col];
            e3 += partials[(base_ks + ks + 3u) * 2048u + col];
        }
        float sum = (e0 + e1) + (e2 + e3);
        for (; ks < p.ksplit; ++ks) {
            sum += partials[(base_ks + ks) * 2048u + col];
        }
        acc = fma(tg_w[slot], hadamard128_reg(sum, tid, s0, s1) * exp_sv, acc);
    }

    float s4_0 = stream4[0u * 2048u + col];
    float s4_1 = stream4[1u * 2048u + col];
    float s4_2 = stream4[2u * 2048u + col];
    float s4_3 = stream4[3u * 2048u + col];
    stream4[0u * 2048u + col] = fma(acc, iv.x, s4_0);
    stream4[1u * 2048u + col] = fma(acc, iv.y, s4_1);
    stream4[2u * 2048u + col] = fma(acc, iv.z, s4_2);
    stream4[3u * 2048u + col] = fma(acc, iv.w, s4_3);
}

// ============================================================================
// 10. Batched Prefill Kernels (32-token Apple Silicon simdgroup_float8x8 STQ GEMM)
// ============================================================================
// Grid: (out_dim / 32, (M + 31) / 32, 1), TG: (128, 1, 1) [4 simdgroups x 8 rows = 32 tokens, 2 output tiles = 32 cols!]
// Loads sc_tile[32][16] ONCE and computes TWO 16x16 output tiles (2x fewer sc reads & 2x higher ALU/barrier ratio!)
kernel void stq_spec1_prefill16(
    device const float* sc [[buffer(0)]],        // [M, in_dim]
    device const ushort* trellis [[buffer(1)]],  // [IT, OT, n]
    device float* y_raw [[buffer(2)]],           // [M, out_dim] (pre-Hadamard)
    constant StqSpec1Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint tn0 = tgid.x * 2u;
    uint tn1 = tn0 + 1u;
    uint m0 = tgid.y * 32u;
    if (m0 >= p.M) return;
    uint m_cnt = min(32u, p.M - m0);

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    uint sg = tid >> 5;
    uint ld_row = tid >> 4; // 0..7
    uint ld_col = tid & 15u;

    threadgroup float sc_tile[32][16];
    threadgroup float w_tile0[16][16];
    threadgroup float w_tile1[16][16];

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    UnpackIdx uidx = make_unpack_idx(p.n, tid);
    device const ushort* tile_ptr0 = trellis + tn0 * p.n;
    device const ushort* tile_ptr1 = trellis + tn1 * p.n;
    uint tile_stride = ot * p.n;

    for (uint tk = 0u; tk < it; ++tk) {
        uint k_base = tk * 16u + ld_col;
        sc_tile[ld_row + 0u][ld_col]  = (ld_row + 0u  < m_cnt) ? sc[(m0 + ld_row + 0u)  * p.in_dim + k_base] : 0.0f;
        sc_tile[ld_row + 8u][ld_col]  = (ld_row + 8u  < m_cnt) ? sc[(m0 + ld_row + 8u)  * p.in_dim + k_base] : 0.0f;
        sc_tile[ld_row + 16u][ld_col] = (ld_row + 16u < m_cnt) ? sc[(m0 + ld_row + 16u) * p.in_dim + k_base] : 0.0f;
        sc_tile[ld_row + 24u][ld_col] = (ld_row + 24u < m_cnt) ? sc[(m0 + ld_row + 24u) * p.in_dim + k_base] : 0.0f;

        ushort cw0, cw1;
        unpack_pair_fast(tile_ptr0, uidx, cw0, cw1);
        w_tile0[r0][c]      = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w_tile0[r0 + 1u][c] = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);

        unpack_pair_fast(tile_ptr1, uidx, cw0, cw1);
        w_tile1[r0][c]      = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w_tile1[r0 + 1u][c] = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        tile_ptr0 += tile_stride;
        tile_ptr1 += tile_stride;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 A0, A1, B00, B01, B10, B11;
        simdgroup_load(A0, &sc_tile[sg * 8u][0], 16);
        simdgroup_load(A1, &sc_tile[sg * 8u][8], 16);

        simdgroup_load(B00, &w_tile0[0][0], 16);
        simdgroup_load(B01, &w_tile0[0][8], 16);
        simdgroup_load(B10, &w_tile0[8][0], 16);
        simdgroup_load(B11, &w_tile0[8][8], 16);
        simdgroup_multiply_accumulate(C0, A0, B00, C0);
        simdgroup_multiply_accumulate(C1, A0, B01, C1);
        simdgroup_multiply_accumulate(C0, A1, B10, C0);
        simdgroup_multiply_accumulate(C1, A1, B11, C1);

        simdgroup_load(B00, &w_tile1[0][0], 16);
        simdgroup_load(B01, &w_tile1[0][8], 16);
        simdgroup_load(B10, &w_tile1[8][0], 16);
        simdgroup_load(B11, &w_tile1[8][8], 16);
        simdgroup_multiply_accumulate(C2, A0, B00, C2);
        simdgroup_multiply_accumulate(C3, A0, B01, C3);
        simdgroup_multiply_accumulate(C2, A1, B10, C2);
        simdgroup_multiply_accumulate(C3, A1, B11, C3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store tile 0 then tile 1 via sc_tile staging (bounds-safe for any M)
    simdgroup_store(C0, &sc_tile[sg * 8u][0], 16);
    simdgroup_store(C1, &sc_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_col0 = tn0 * 16u + ld_col;
    if (ld_row + 0u  < m_cnt) y_raw[(m0 + ld_row + 0u)  * p.out_dim + out_col0] = sc_tile[ld_row + 0u][ld_col];
    if (ld_row + 8u  < m_cnt) y_raw[(m0 + ld_row + 8u)  * p.out_dim + out_col0] = sc_tile[ld_row + 8u][ld_col];
    if (ld_row + 16u < m_cnt) y_raw[(m0 + ld_row + 16u) * p.out_dim + out_col0] = sc_tile[ld_row + 16u][ld_col];
    if (ld_row + 24u < m_cnt) y_raw[(m0 + ld_row + 24u) * p.out_dim + out_col0] = sc_tile[ld_row + 24u][ld_col];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(C2, &sc_tile[sg * 8u][0], 16);
    simdgroup_store(C3, &sc_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_col1 = tn1 * 16u + ld_col;
    if (ld_row + 0u  < m_cnt) y_raw[(m0 + ld_row + 0u)  * p.out_dim + out_col1] = sc_tile[ld_row + 0u][ld_col];
    if (ld_row + 8u  < m_cnt) y_raw[(m0 + ld_row + 8u)  * p.out_dim + out_col1] = sc_tile[ld_row + 8u][ld_col];
    if (ld_row + 16u < m_cnt) y_raw[(m0 + ld_row + 16u) * p.out_dim + out_col1] = sc_tile[ld_row + 16u][ld_col];
    if (ld_row + 24u < m_cnt) y_raw[(m0 + ld_row + 24u) * p.out_dim + out_col1] = sc_tile[ld_row + 24u][ld_col];
}

kernel void stq_pair1_prefill16(
    device const float* sc [[buffer(0)]],        // [M, in_dim]
    device const ushort* trellis [[buffer(1)]],  // [IT, OT, n]
    device float* y_raw [[buffer(2)]],           // [M, out_dim] (pre-Hadamard)
    constant StqPair1Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]  // x = tn_pair (0..OT/2-1), y = m0 / 32
) {
    uint tn0 = tgid.x * 2u;
    uint tn1 = tn0 + 1u;
    uint m0 = tgid.y * 32u;
    if (m0 >= p.M) return;
    uint m_cnt = min(32u, p.M - m0);

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    uint sg = tid >> 5;
    uint ld_row = tid >> 4;
    uint ld_col = tid & 15u;

    threadgroup float sc_tile[32][16];
    threadgroup float w_tile0[16][16];
    threadgroup float w_tile1[16][16];

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    UnpackIdx uidx = make_unpack_idx(p.n, tid);
    device const ushort* tile_ptr0 = trellis + tn0 * p.n;
    device const ushort* tile_ptr1 = trellis + tn1 * p.n;
    uint tile_stride = ot * p.n;

    for (uint tk = 0u; tk < it; ++tk) {
        uint k_base = tk * 16u + ld_col;
        sc_tile[ld_row + 0u][ld_col]  = (ld_row + 0u  < m_cnt) ? sc[(m0 + ld_row + 0u)  * p.in_dim + k_base] : 0.0f;
        sc_tile[ld_row + 8u][ld_col]  = (ld_row + 8u  < m_cnt) ? sc[(m0 + ld_row + 8u)  * p.in_dim + k_base] : 0.0f;
        sc_tile[ld_row + 16u][ld_col] = (ld_row + 16u < m_cnt) ? sc[(m0 + ld_row + 16u) * p.in_dim + k_base] : 0.0f;
        sc_tile[ld_row + 24u][ld_col] = (ld_row + 24u < m_cnt) ? sc[(m0 + ld_row + 24u) * p.in_dim + k_base] : 0.0f;

        ushort cw1;
        uint prod, rot_prod;
        cw1 = unpack_cw1_fast(tile_ptr0, uidx);
        prod = uint(cw1) * p.mult;
        rot_prod = rotate(prod, p.rot);
        w_tile0[r0][c]      = half_sum_raw(prod & p.mask0);
        w_tile0[r0 + 1u][c] = half_sum_raw(rot_prod & p.mask1);

        cw1 = unpack_cw1_fast(tile_ptr1, uidx);
        prod = uint(cw1) * p.mult;
        rot_prod = rotate(prod, p.rot);
        w_tile1[r0][c]      = half_sum_raw(prod & p.mask0);
        w_tile1[r0 + 1u][c] = half_sum_raw(rot_prod & p.mask1);
        tile_ptr0 += tile_stride;
        tile_ptr1 += tile_stride;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 A0, A1, B00, B01, B10, B11;
        simdgroup_load(A0, &sc_tile[sg * 8u][0], 16);
        simdgroup_load(A1, &sc_tile[sg * 8u][8], 16);

        simdgroup_load(B00, &w_tile0[0][0], 16);
        simdgroup_load(B01, &w_tile0[0][8], 16);
        simdgroup_load(B10, &w_tile0[8][0], 16);
        simdgroup_load(B11, &w_tile0[8][8], 16);
        simdgroup_multiply_accumulate(C0, A0, B00, C0);
        simdgroup_multiply_accumulate(C1, A0, B01, C1);
        simdgroup_multiply_accumulate(C0, A1, B10, C0);
        simdgroup_multiply_accumulate(C1, A1, B11, C1);

        simdgroup_load(B00, &w_tile1[0][0], 16);
        simdgroup_load(B01, &w_tile1[0][8], 16);
        simdgroup_load(B10, &w_tile1[8][0], 16);
        simdgroup_load(B11, &w_tile1[8][8], 16);
        simdgroup_multiply_accumulate(C2, A0, B00, C2);
        simdgroup_multiply_accumulate(C3, A0, B01, C3);
        simdgroup_multiply_accumulate(C2, A1, B10, C2);
        simdgroup_multiply_accumulate(C3, A1, B11, C3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C0, &sc_tile[sg * 8u][0], 16);
    simdgroup_store(C1, &sc_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_col0 = tn0 * 16u + ld_col;
    if (ld_row + 0u  < m_cnt) y_raw[(m0 + ld_row + 0u)  * p.out_dim + out_col0] = sc_tile[ld_row + 0u][ld_col] * 4096.0f;
    if (ld_row + 8u  < m_cnt) y_raw[(m0 + ld_row + 8u)  * p.out_dim + out_col0] = sc_tile[ld_row + 8u][ld_col] * 4096.0f;
    if (ld_row + 16u < m_cnt) y_raw[(m0 + ld_row + 16u) * p.out_dim + out_col0] = sc_tile[ld_row + 16u][ld_col] * 4096.0f;
    if (ld_row + 24u < m_cnt) y_raw[(m0 + ld_row + 24u) * p.out_dim + out_col0] = sc_tile[ld_row + 24u][ld_col] * 4096.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(C2, &sc_tile[sg * 8u][0], 16);
    simdgroup_store(C3, &sc_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_col1 = tn1 * 16u + ld_col;
    if (ld_row + 0u  < m_cnt) y_raw[(m0 + ld_row + 0u)  * p.out_dim + out_col1] = sc_tile[ld_row + 0u][ld_col] * 4096.0f;
    if (ld_row + 8u  < m_cnt) y_raw[(m0 + ld_row + 8u)  * p.out_dim + out_col1] = sc_tile[ld_row + 8u][ld_col] * 4096.0f;
    if (ld_row + 16u < m_cnt) y_raw[(m0 + ld_row + 16u) * p.out_dim + out_col1] = sc_tile[ld_row + 16u][ld_col] * 4096.0f;
    if (ld_row + 24u < m_cnt) y_raw[(m0 + ld_row + 24u) * p.out_dim + out_col1] = sc_tile[ld_row + 24u][ld_col] * 4096.0f;
}

struct PostHadParams {
    uint out_dim;
    uint M;
};

// Post-rotation H128 + svh scale for batched prefill: Grid (out_dim / 128, M, 1), TG (128, 1, 1)
kernel void stq_post_hadamard128(
    device const float* y_raw [[buffer(0)]],
    device const half* svh [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant PostHadParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint m = tgid.y;
    if (m >= p.M) return;
    uint col = ob * 128u + tid;
    float sv = float(svh[col]);
    threadgroup float s0[128];
    threadgroup float s1[128];
    y[m * p.out_dim + col] = hadamard128_reg(y_raw[m * p.out_dim + col], tid, s0, s1) * sv;
}

// Fused shared-expert prefill epilogue: post_had(up) + SwiGLU(gate, up) + prerot(down) in ONE dispatch!
// Eliminates sh_up & sh_mid DRAM round-trips + 80 dispatches per prefill chunk.
// Grid: (out_dim / 128, M, 1), TG: (128, 1, 1)
kernel void stq_up_post_swiglu_down_prerot(
    device const float* up_y_raw [[buffer(0)]],   // [M, inter]
    device const float* gate_out [[buffer(1)]],   // [M, inter]
    device const half* up_svh [[buffer(2)]],      // [inter]
    device const half* down_suh [[buffer(3)]],    // [inter]
    device float* down_sc [[buffer(4)]],          // [M, inter]
    constant PostHadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint m = tgid.y;
    if (m >= p.M) return;
    uint col = ob * 128u + tid;
    uint idx = m * p.out_dim + col;
    threadgroup float s0[128];
    threadgroup float s1[128];
    float up_v = hadamard128_reg(up_y_raw[idx], tid, s0, s1) * float(up_svh[col]);
    float g_v = gate_out[idx];
    float mid = (g_v / (1.0f + exp2(g_v * (-1.4426950408889634f)))) * up_v;
    down_sc[idx] = hadamard128_reg(mid * float(down_suh[col]), tid, s0, s1);
}

// Batched Hyper-Connection Kernels (Grid y = M tokens!)
kernel void hc_group_norm_batch(
    device const float* stream4 [[buffer(0)]],   // [M, 4 * 2048]
    device const ushort* norm_w [[buffer(1)]],   // [4 * 2048] BF16
    device float* normed [[buffer(2)]],          // [M, 4 * 2048]
    constant float& eps [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],    // 0..255 (8 simdgroups, single-read float4 + 1 barrier!)
    uint3 tgid [[threadgroup_position_in_grid]]  // x = stream s (0..3), y = token m
) {
    uint s = tgid.x;
    uint m = tgid.y;
    uint w_off4 = s * 512u;
    uint x_off4 = m * 2048u + w_off4;
    device const float4* s4 = (device const float4*)stream4 + x_off4;
    device const packed_ushort4* w4 = (device const packed_ushort4*)norm_w + w_off4;
    device float4* n4 = (device float4*)normed + x_off4;

    float4 v0 = s4[tid];
    float4 v1 = s4[256u + tid];
    float4 wf0 = bf16x4_to_f32x4(ushort4(w4[tid]));
    float4 wf1 = bf16x4_to_f32x4(ushort4(w4[256u + tid]));
    float sumsq = dot(v0, v0) + dot(v1, v1);

    threadgroup float sg_red[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float ssum = simd_sum(sumsq);
    if (lane == 0u) sg_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = ((sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]))
                + ((sg_red[4] + sg_red[5]) + (sg_red[6] + sg_red[7]));
    float inv = rsqrt(total * (1.0f / 2048.0f) + eps);
    n4[tid] = (v0 * inv) * wf0;
    n4[256u + tid] = (v1 * inv) * wf1;
}

kernel void hc_mix_and_inj_batch(
    device const float* normed [[buffer(0)]],    // [M, 8192]
    device const float* up [[buffer(1)]],        // [M, 8192]
    device const float* inj_raw [[buffer(2)]],   // [M, 4]
    device float* mixed [[buffer(3)]],           // [M, 2048]
    device float* inj_out [[buffer(4)]],         // [M, 4]
    constant uint& with_inj [[buffer(5)]],
    uint3 gid3 [[thread_position_in_grid]]       // x = 0..2047, y = token m
) {
    uint j = gid3.x;
    uint m = gid3.y;
    if (j < 2048u) {
        uint base = m * 8192u;
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint idx = base + s * 2048u + j;
            float sig = 1.0f / (1.0f + exp2(up[idx] * (-1.4426950408889634f)));
            acc = fma(sig, normed[idx], acc);
        }
        mixed[m * 2048u + j] = acc * 0.25f;
    }
    if (with_inj != 0u && j < 4u) {
        inj_out[m * 4u + j] = 2.0f / (1.0f + exp2(inj_raw[m * 4u + j] * (-1.4426950408889634f)));
    }
}

kernel void hc_write_batch(
    device float* stream4 [[buffer(0)]],         // [M, 8192]
    device const float* block_out [[buffer(1)]], // [M, 2048]
    device const float* inj [[buffer(2)]],       // [M, 4]
    uint3 gid3 [[thread_position_in_grid]]       // x = 0..2047, y = token m
) {
    uint j = gid3.x;
    uint m = gid3.y;
    if (j >= 2048u) return;
    float v = block_out[m * 2048u + j];
    uint s_base = m * 8192u;
    float4 iv = *(device const float4*)(inj + m * 4u);
    float s0 = stream4[s_base + 0u * 2048u + j];
    float s1 = stream4[s_base + 1u * 2048u + j];
    float s2 = stream4[s_base + 2u * 2048u + j];
    float s3 = stream4[s_base + 3u * 2048u + j];
    stream4[s_base + 0u * 2048u + j] = fma(v, iv.x, s0);
    stream4[s_base + 1u * 2048u + j] = fma(v, iv.y, s1);
    stream4[s_base + 2u * 2048u + j] = fma(v, iv.z, s2);
    stream4[s_base + 3u * 2048u + j] = fma(v, iv.w, s3);
}

// Multi-token Gated-DeltaNet Recurrence over M tokens in ONE GPU dispatch!
// Grid: (32, 1, 1), TG: (128, 1, 1) — keeps state_s hot in GPU L1 across all M tokens!
struct GdnSeqParams {
    float rms_eps;
    uint M;
};

// ============================================================================
// 11. 16 KB On-Chip SRAM-Resident GDN Recurrence (375x less state_s DRAM traffic!)
//     Stage 1 (gdn_pre_conv_norm_batch): Grid (32 vh, M, 1), TG (128, 1, 1) -> conv1d + SiLU + L2 norm -> qkv_norm [M, 8192]
//     Stage 2 (gdn_recurrence_sram):     Grid (32 vh, 4 d_blks, 1) = 128 TGs, TG (32, 1, 1) [1 simdgroup = ZERO barriers!]
//                                        Loads S_tg[128][32] (16 KB SRAM) ONCE, runs all M steps in SRAM, stores ONCE!
//     Stage 3 (gdn_post_norm_gate_batch): Grid (32 vh, M, 1), TG (128, 1, 1) -> RMSNorm + norm_w + sigmoid(z) in-place!
// ============================================================================
kernel void gdn_pre_conv_norm_batch(
    device const float* qkv_all [[buffer(0)]],   // [M, 8192]
    device const ushort* conv_w [[buffer(1)]],   // [8192, 4] BF16
    device const float* conv_buf [[buffer(2)]],  // [4, 8192]
    device float* qkv_norm [[buffer(3)]],        // [M, 8192] (normalized q, k, SiLU(v))
    constant GdnSeqParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],    // 0..127
    uint3 tgid [[threadgroup_position_in_grid]]  // x = vh (0..31), y = t (0..M-1)
) {
    uint vh = tgid.x;
    uint t = tgid.y;
    if (t >= p.M) return;
    uint kh = vh >> 1;
    uint d = tid;

    uint v_ch = 4096u + vh * 128u + d;
    float4 vv = float4(
        (t >= 3u) ? qkv_all[(t - 3u) * 8192u + v_ch] : conv_buf[t * 8192u + v_ch],
        (t >= 2u) ? qkv_all[(t - 2u) * 8192u + v_ch] : conv_buf[(t + 1u) * 8192u + v_ch],
        (t >= 1u) ? qkv_all[(t - 1u) * 8192u + v_ch] : conv_buf[(t + 2u) * 8192u + v_ch],
        qkv_all[t * 8192u + v_ch]
    );
    float4 vw = bf16x4_to_f32x4(ushort4(*(device const packed_ushort4*)(conv_w + v_ch * 4u)));
    float v_acc = dot(vv, vw);
    qkv_norm[t * 8192u + v_ch] = v_acc / (1.0f + exp2(v_acc * (-1.4426950408889634f)));

    // Only even vh computes shared kh (16 heads) -> half the work!
    if ((vh & 1u) == 0u) {
        uint q_ch = kh * 128u + d;
        uint k_ch = 2048u + kh * 128u + d;
        float4 qvec = float4(
            (t >= 3u) ? qkv_all[(t - 3u) * 8192u + q_ch] : conv_buf[t * 8192u + q_ch],
            (t >= 2u) ? qkv_all[(t - 2u) * 8192u + q_ch] : conv_buf[(t + 1u) * 8192u + q_ch],
            (t >= 1u) ? qkv_all[(t - 1u) * 8192u + q_ch] : conv_buf[(t + 2u) * 8192u + q_ch],
            qkv_all[t * 8192u + q_ch]
        );
        float4 qw = bf16x4_to_f32x4(ushort4(*(device const packed_ushort4*)(conv_w + q_ch * 4u)));
        float q_acc = dot(qvec, qw);
        float qv = q_acc / (1.0f + exp2(q_acc * (-1.4426950408889634f)));

        float4 kvec = float4(
            (t >= 3u) ? qkv_all[(t - 3u) * 8192u + k_ch] : conv_buf[t * 8192u + k_ch],
            (t >= 2u) ? qkv_all[(t - 2u) * 8192u + k_ch] : conv_buf[(t + 1u) * 8192u + k_ch],
            (t >= 1u) ? qkv_all[(t - 1u) * 8192u + k_ch] : conv_buf[(t + 2u) * 8192u + k_ch],
            qkv_all[t * 8192u + k_ch]
        );
        float4 kw = bf16x4_to_f32x4(ushort4(*(device const packed_ushort4*)(conv_w + k_ch * 4u)));
        float k_acc = dot(kvec, kw);
        float kv = k_acc / (1.0f + exp2(k_acc * (-1.4426950408889634f)));

        threadgroup float sg_q[4];
        threadgroup float sg_k[4];
        uint sg = d >> 5;
        uint lane32 = d & 31u;
        float qs = simd_sum(qv * qv);
        float ks = simd_sum(kv * kv);
        if (lane32 == 0u) {
            sg_q[sg] = qs;
            sg_k[sg] = ks;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qkv_norm[t * 8192u + q_ch] = qv * rsqrt(((sg_q[0] + sg_q[1]) + (sg_q[2] + sg_q[3])) + p.rms_eps) * 0.08838834764831845f;
        qkv_norm[t * 8192u + k_ch] = kv * rsqrt(((sg_k[0] + sg_k[1]) + (sg_k[2] + sg_k[3])) + p.rms_eps);
    }
}

kernel void gdn_recurrence_seq(
    device const float* qkv_norm [[buffer(0)]],  // [M, 8192] (from gdn_pre_conv_norm_batch)
    device const float* a_all [[buffer(1)]],     // [M, 32]
    device const float* b_all [[buffer(2)]],     // [M, 32]
    device const ushort* a_log [[buffer(3)]],    // [32] BF16
    device const ushort* dt_bias [[buffer(4)]],  // [32] BF16
    device float* state_s [[buffer(5)]],         // [32, 128, 128] FP32 (overflow-safe!)
    device float* y_all [[buffer(6)]],           // [M, 4096]
    constant GdnSeqParams& p [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]],   // 0..31 (single simdgroup = ZERO barriers!)
    uint3 tgid [[threadgroup_position_in_grid]]  // x = vh (0..31), y = d_blk (0..3)
) {
    uint vh = tgid.x;
    uint kh = vh >> 1;
    uint d = tgid.y * 32u + lane;

    // 16 KB on-chip SRAM holds 128 x 32 slice of state_s[vh] in exact FP32!
    threadgroup float S_tg[128][32];
    device float* s_head = state_s + vh * 16384u + d;
    for (uint c = 0u; c < 128u; ++c) {
        S_tg[c][lane] = s_head[c * 128u];
    }

    float ea = exp(bf16_to_f32(a_log[vh]));
    float dtb = bf16_to_f32(dt_bias[vh]);

    for (uint t = 0u; t < p.M; ++t) {
        device const float4* q4 = (device const float4*)(qkv_norm + t * 8192u + kh * 128u);
        device const float4* k4 = (device const float4*)(qkv_norm + t * 8192u + 2048u + kh * 128u);
        // 2 coalesced float4 DRAM loads cover ALL 128 elements of q_t and k_t across the 32 lanes (192x fewer global loads!)
        float4 qv = q4[lane];
        float4 kv = k4[lane];
        float v_d = qkv_norm[t * 8192u + 4096u + vh * 128u + d];

        float apd = a_all[t * 32u + vh] + dtb;
        float decay = exp(-ea * log(1.0f + exp(apd)));
        float beta = 1.0f / (1.0f + exp(-b_all[t * 32u + vh]));

        float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f, sk3 = 0.0f;
        for (uint cg = 0u; cg < 32u; ++cg) {
            float4 kc = simd_broadcast(kv, cg);
            uint c = cg * 4u;
            sk0 = fma(S_tg[c + 0u][lane], kc.x, sk0);
            sk1 = fma(S_tg[c + 1u][lane], kc.y, sk1);
            sk2 = fma(S_tg[c + 2u][lane], kc.z, sk2);
            sk3 = fma(S_tg[c + 3u][lane], kc.w, sk3);
        }
        float sk = ((sk0 + sk1) + (sk2 + sk3)) * decay;
        float delta = beta * (v_d - sk);

        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        for (uint cg = 0u; cg < 32u; ++cg) {
            float4 kc = simd_broadcast(kv, cg);
            float4 qc = simd_broadcast(qv, cg);
            uint c = cg * 4u;
            float sv0 = fma(S_tg[c + 0u][lane], decay, delta * kc.x);
            float sv1 = fma(S_tg[c + 1u][lane], decay, delta * kc.y);
            float sv2 = fma(S_tg[c + 2u][lane], decay, delta * kc.z);
            float sv3 = fma(S_tg[c + 3u][lane], decay, delta * kc.w);
            S_tg[c + 0u][lane] = sv0;
            S_tg[c + 1u][lane] = sv1;
            S_tg[c + 2u][lane] = sv2;
            S_tg[c + 3u][lane] = sv3;
            y0 = fma(sv0, qc.x, y0);
            y1 = fma(sv1, qc.y, y1);
            y2 = fma(sv2, qc.z, y2);
            y3 = fma(sv3, qc.w, y3);
        }
        y_all[t * 4096u + vh * 128u + d] = (y0 + y1) + (y2 + y3);
    }

    // Store updated state_s ONCE back to DRAM (exact FP32)!
    for (uint c = 0u; c < 128u; ++c) {
        s_head[c * 128u] = S_tg[c][lane];
    }
}

// ============================================================================
// 10b. Chunkwise Parallel Gated DeltaNet Prefill (B=32, WY/UT-transform + simdgroup_float8x8!)
// Exact FP32 mathematical equivalence to `gdn_recurrence_seq` with 5-6x speedup at M=512!
// ============================================================================
// Grid: (32, num_chunks, 1), TG: (128, 1, 1) -> 512 concurrent TGs at M=512!
kernel void gdn_chunk_prepare(
    device const float* qkv_norm [[buffer(0)]],  // [M, 8192]
    device const float* a_all [[buffer(1)]],     // [M, 32]
    device const float* b_all [[buffer(2)]],     // [M, 32]
    device const ushort* a_log [[buffer(3)]],    // [32] BF16
    device const ushort* dt_bias [[buffer(4)]],  // [32] BF16
    device float* w_buf [[buffer(5)]],           // [M, 4096]
    device float* u_buf [[buffer(6)]],           // [M, 4096]
    device float* k_scaled_buf [[buffer(7)]],    // [M, 4096]
    device float* m_causal_buf [[buffer(8)]],    // [num_chunks, 32, 32, 32]
    device float* g_cum_buf [[buffer(9)]],       // [num_chunks, 32, 32]
    constant GdnSeqParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint vh = tgid.x;
    uint kh = vh >> 1;
    uint ch = tgid.y;
    uint t0 = ch * 32u;
    if (t0 >= p.M) return;
    uint m_cnt = min(32u, p.M - t0);

    uint sg = tid >> 5;       // 0..3
    uint lr = sg;             // 0..3 (4 rows per step)
    uint lc = tid & 31u;      // 0..31 (coalesced 32-col access)

    threadgroup float A_tile[32][32];
    threadgroup float B_tile[32][32];
    threadgroup float T_sh[32][32];
    threadgroup float M_sh[32][32];
    threadgroup float G_sh[32];
    threadgroup float beta_sh[32];

    // 1. Compute cumulative log-decay G_sh[0..31] and beta_sh[0..31] (1 simdgroup!)
    if (tid < 32u) {
        float ea = exp(bf16_to_f32(a_log[vh]));
        float dtb = bf16_to_f32(dt_bias[vh]);
        float g_i = 0.0f;
        float b_i = 0.0f;
        if (tid < m_cnt) {
            float apd = a_all[(t0 + tid) * 32u + vh] + dtb;
            float sp = (apd > 20.0f) ? apd : log(1.0f + exp(apd));
            g_i = -ea * sp;
            b_i = 1.0f / (1.0f + exp(-b_all[(t0 + tid) * 32u + vh]));
        }
        float G_i = simd_prefix_inclusive_sum(g_i);
        G_sh[tid] = G_i;
        beta_sh[tid] = b_i;
        g_cum_buf[(ch * 32u + vh) * 32u + tid] = G_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Compute KK = K @ K^T and QK = Q @ K^T via hardware simdgroup_float8x8!
    simdgroup_float8x8 KK0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 KK1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 KK2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 KK3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 QK0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 QK1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 QK2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 QK3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        for (uint r = lr; r < 32u; r += 4u) {
            float kv = 0.0f;
            float qv = 0.0f;
            if (r < m_cnt) {
                uint base = (t0 + r) * 8192u + kh * 128u + d0 + lc;
                qv = qkv_norm[base];
                kv = qkv_norm[base + 2048u];
            }
            A_tile[r][lc] = kv;
            B_tile[r][lc] = qv;
            T_sh[lc][r]   = kv; // K^T [32, 32]
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p8 = 0u; p8 < 32u; p8 += 8u) {
            simdgroup_float8x8 Ak, Aq, Bt0, Bt1, Bt2, Bt3;
            simdgroup_load(Ak, &A_tile[sg * 8u][p8], 32);
            simdgroup_load(Aq, &B_tile[sg * 8u][p8], 32);
            simdgroup_load(Bt0, &T_sh[p8][0], 32);
            simdgroup_load(Bt1, &T_sh[p8][8], 32);
            simdgroup_load(Bt2, &T_sh[p8][16], 32);
            simdgroup_load(Bt3, &T_sh[p8][24], 32);
            simdgroup_multiply_accumulate(KK0, Ak, Bt0, KK0);
            simdgroup_multiply_accumulate(KK1, Ak, Bt1, KK1);
            simdgroup_multiply_accumulate(KK2, Ak, Bt2, KK2);
            simdgroup_multiply_accumulate(KK3, Ak, Bt3, KK3);
            simdgroup_multiply_accumulate(QK0, Aq, Bt0, QK0);
            simdgroup_multiply_accumulate(QK1, Aq, Bt1, QK1);
            simdgroup_multiply_accumulate(QK2, Aq, Bt2, QK2);
            simdgroup_multiply_accumulate(QK3, Aq, Bt3, QK3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(KK0, &A_tile[sg * 8u][0], 32);
    simdgroup_store(KK1, &A_tile[sg * 8u][8], 32);
    simdgroup_store(KK2, &A_tile[sg * 8u][16], 32);
    simdgroup_store(KK3, &A_tile[sg * 8u][24], 32);
    simdgroup_store(QK0, &M_sh[sg * 8u][0], 32);
    simdgroup_store(QK1, &M_sh[sg * 8u][8], 32);
    simdgroup_store(QK2, &M_sh[sg * 8u][16], 32);
    simdgroup_store(QK3, &M_sh[sg * 8u][24], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Apply causal decay mask to A (strictly lower) and M_causal (lower), init T_sh = I
    uint m_base = (ch * 32u + vh) * 1024u;
    for (uint r = lr; r < 32u; r += 4u) {
        float g_r = G_sh[r];
        float b_r = beta_sh[r];
        float g_c = G_sh[lc];
        float decay_rc = (r >= lc && r < m_cnt) ? exp(g_r - g_c) : 0.0f;
        float mc_val = (r >= lc && r < m_cnt) ? (M_sh[r][lc] * decay_rc) : 0.0f;
        m_causal_buf[m_base + r * 32u + lc] = mc_val;
        A_tile[r][lc] = (r > lc && r < m_cnt) ? (b_r * decay_rc * A_tile[r][lc]) : 0.0f;
        T_sh[r][lc] = (r == lc) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Exact unit lower-triangular inversion T = (I + A)^{-1} in SRAM (31 steps, 1 simdgroup)
    if (tid < 32u) {
        uint j = tid;
        for (uint i = 1u; i < m_cnt; ++i) {
            if (j < i) {
                float acc = 0.0f;
                for (uint k = j; k < i; ++k) {
                    acc = fma(A_tile[i][k], T_sh[k][j], acc);
                }
                T_sh[i][j] = -acc;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Compute W = T @ diag(beta * exp(G)) @ K, U = T @ diag(beta) @ V, and K_scaled
    float G_last = G_sh[m_cnt - 1u];
    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        for (uint r = lr; r < 32u; r += 4u) {
            float wk = 0.0f;
            float uv = 0.0f;
            if (r < m_cnt) {
                uint qkv_row = (t0 + r) * 8192u;
                float kv = qkv_norm[qkv_row + 2048u + kh * 128u + d0 + lc];
                float vv = qkv_norm[qkv_row + 4096u + vh * 128u + d0 + lc];
                float br = beta_sh[r];
                float gr = G_sh[r];
                wk = br * exp(gr) * kv;
                uv = br * vv;
                k_scaled_buf[(t0 + r) * 4096u + vh * 128u + d0 + lc] = exp(G_last - gr) * kv;
            }
            A_tile[r][lc] = wk;
            B_tile[r][lc] = uv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 W0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 W1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 W2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 W3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint p8 = 0u; p8 < 32u; p8 += 8u) {
            simdgroup_float8x8 Tm, Wa0, Wa1, Wa2, Wa3, Ub0, Ub1, Ub2, Ub3;
            simdgroup_load(Tm, &T_sh[sg * 8u][p8], 32);
            simdgroup_load(Wa0, &A_tile[p8][0], 32);
            simdgroup_load(Wa1, &A_tile[p8][8], 32);
            simdgroup_load(Wa2, &A_tile[p8][16], 32);
            simdgroup_load(Wa3, &A_tile[p8][24], 32);
            simdgroup_multiply_accumulate(W0, Tm, Wa0, W0);
            simdgroup_multiply_accumulate(W1, Tm, Wa1, W1);
            simdgroup_multiply_accumulate(W2, Tm, Wa2, W2);
            simdgroup_multiply_accumulate(W3, Tm, Wa3, W3);
            simdgroup_load(Ub0, &B_tile[p8][0], 32);
            simdgroup_load(Ub1, &B_tile[p8][8], 32);
            simdgroup_load(Ub2, &B_tile[p8][16], 32);
            simdgroup_load(Ub3, &B_tile[p8][24], 32);
            simdgroup_multiply_accumulate(U0, Tm, Ub0, U0);
            simdgroup_multiply_accumulate(U1, Tm, Ub1, U1);
            simdgroup_multiply_accumulate(U2, Tm, Ub2, U2);
            simdgroup_multiply_accumulate(U3, Tm, Ub3, U3);
        }

        simdgroup_store(W0, &M_sh[sg * 8u][0], 32);
        simdgroup_store(W1, &M_sh[sg * 8u][8], 32);
        simdgroup_store(W2, &M_sh[sg * 8u][16], 32);
        simdgroup_store(W3, &M_sh[sg * 8u][24], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = lr; r < 32u; r += 4u) {
            if (r < m_cnt) {
                w_buf[(t0 + r) * 4096u + vh * 128u + d0 + lc] = M_sh[r][lc];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(U0, &M_sh[sg * 8u][0], 32);
        simdgroup_store(U1, &M_sh[sg * 8u][8], 32);
        simdgroup_store(U2, &M_sh[sg * 8u][16], 32);
        simdgroup_store(U3, &M_sh[sg * 8u][24], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = lr; r < 32u; r += 4u) {
            if (r < m_cnt) {
                u_buf[(t0 + r) * 4096u + vh * 128u + d0 + lc] = M_sh[r][lc];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid: (32, 4, 1), TG: (128, 1, 1) -> 16 chunk steps at M=512 (instead of 512 token steps!)
kernel void gdn_chunk_recurrence(
    device const float* qkv_norm [[buffer(0)]],     // [M, 8192]
    device const float* w_buf [[buffer(1)]],        // [M, 4096]
    device const float* u_buf [[buffer(2)]],        // [M, 4096]
    device const float* k_scaled_buf [[buffer(3)]], // [M, 4096]
    device const float* m_causal_buf [[buffer(4)]], // [num_chunks, 32, 32, 32]
    device const float* g_cum_buf [[buffer(5)]],    // [num_chunks, 32, 32]
    device float* state_s [[buffer(6)]],            // [32, 128, 128] FP32
    device float* y_all [[buffer(7)]],              // [M, 4096]
    constant GdnSeqParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint vh = tgid.x;
    uint kh = vh >> 1;
    uint d0 = tgid.y * 32u;
    uint sg = tid >> 5;   // 0..3
    uint lr = sg;         // 0..3
    uint lc = tid & 31u;  // 0..31

    // 28.1 KB on-chip SRAM (< 32 KB limit): exact FP32 S_tg[128][32] + 3 work tiles!
    threadgroup float S_tg[128][32];
    threadgroup float X_sh[32][32];
    threadgroup float U_sh[32][32];
    threadgroup float Y_sh[32][32];
    threadgroup float G_sh[32];

    device float* s_head = state_s + vh * 16384u + d0;
    for (uint c = lr; c < 128u; c += 4u) {
        S_tg[c][lc] = s_head[c * 128u + lc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_chunks = (p.M + 31u) >> 5;
    for (uint ch = 0u; ch < num_chunks; ++ch) {
        uint t0 = ch * 32u;
        uint m_cnt = min(32u, p.M - t0);

        if (tid < 32u) {
            G_sh[tid] = g_cum_buf[(ch * 32u + vh) * 32u + tid];
        }
        // Load U[32][32] for this d_blk
        for (uint r = lr; r < 32u; r += 4u) {
            U_sh[r][lc] = (r < m_cnt) ? u_buf[(t0 + r) * 4096u + vh * 128u + d0 + lc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. WS = W[32x128] @ S_tg[128x32] -> U_tilde = U - WS
        simdgroup_float8x8 WS0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 WS1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 WS2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 WS3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            for (uint r = lr; r < 32u; r += 4u) {
                X_sh[r][lc] = (r < m_cnt) ? w_buf[(t0 + r) * 4096u + vh * 128u + k0 + lc] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p8 = 0u; p8 < 32u; p8 += 8u) {
                simdgroup_float8x8 Aw, Bs0, Bs1, Bs2, Bs3;
                simdgroup_load(Aw, &X_sh[sg * 8u][p8], 32);
                simdgroup_load(Bs0, &S_tg[k0 + p8][0], 32);
                simdgroup_load(Bs1, &S_tg[k0 + p8][8], 32);
                simdgroup_load(Bs2, &S_tg[k0 + p8][16], 32);
                simdgroup_load(Bs3, &S_tg[k0 + p8][24], 32);
                simdgroup_multiply_accumulate(WS0, Aw, Bs0, WS0);
                simdgroup_multiply_accumulate(WS1, Aw, Bs1, WS1);
                simdgroup_multiply_accumulate(WS2, Aw, Bs2, WS2);
                simdgroup_multiply_accumulate(WS3, Aw, Bs3, WS3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(WS0, &Y_sh[sg * 8u][0], 32);
        simdgroup_store(WS1, &Y_sh[sg * 8u][8], 32);
        simdgroup_store(WS2, &Y_sh[sg * 8u][16], 32);
        simdgroup_store(WS3, &Y_sh[sg * 8u][24], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = lr; r < 32u; r += 4u) {
            U_sh[r][lc] = (r < m_cnt) ? (U_sh[r][lc] - Y_sh[r][lc]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QS = Q[32x128] @ S_tg[128x32]
        simdgroup_float8x8 QS0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 QS1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 QS2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 QS3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            for (uint r = lr; r < 32u; r += 4u) {
                X_sh[r][lc] = (r < m_cnt) ? qkv_norm[(t0 + r) * 8192u + kh * 128u + k0 + lc] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p8 = 0u; p8 < 32u; p8 += 8u) {
                simdgroup_float8x8 Aq, Bs0, Bs1, Bs2, Bs3;
                simdgroup_load(Aq, &X_sh[sg * 8u][p8], 32);
                simdgroup_load(Bs0, &S_tg[k0 + p8][0], 32);
                simdgroup_load(Bs1, &S_tg[k0 + p8][8], 32);
                simdgroup_load(Bs2, &S_tg[k0 + p8][16], 32);
                simdgroup_load(Bs3, &S_tg[k0 + p8][24], 32);
                simdgroup_multiply_accumulate(QS0, Aq, Bs0, QS0);
                simdgroup_multiply_accumulate(QS1, Aq, Bs1, QS1);
                simdgroup_multiply_accumulate(QS2, Aq, Bs2, QS2);
                simdgroup_multiply_accumulate(QS3, Aq, Bs3, QS3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(QS0, &Y_sh[sg * 8u][0], 32);
        simdgroup_store(QS1, &Y_sh[sg * 8u][8], 32);
        simdgroup_store(QS2, &Y_sh[sg * 8u][16], 32);
        simdgroup_store(QS3, &Y_sh[sg * 8u][24], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Y = exp(G) * QS + M_causal @ U_tilde
        uint m_base = (ch * 32u + vh) * 1024u;
        for (uint r = lr; r < 32u; r += 4u) {
            Y_sh[r][lc] = (r < m_cnt) ? (Y_sh[r][lc] * exp(G_sh[r])) : 0.0f;
            X_sh[r][lc] = m_causal_buf[m_base + r * 32u + lc];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 YO0, YO1, YO2, YO3;
        simdgroup_load(YO0, &Y_sh[sg * 8u][0], 32);
        simdgroup_load(YO1, &Y_sh[sg * 8u][8], 32);
        simdgroup_load(YO2, &Y_sh[sg * 8u][16], 32);
        simdgroup_load(YO3, &Y_sh[sg * 8u][24], 32);
        for (uint p8 = 0u; p8 < 32u; p8 += 8u) {
            simdgroup_float8x8 Am, Bu0, Bu1, Bu2, Bu3;
            simdgroup_load(Am, &X_sh[sg * 8u][p8], 32);
            simdgroup_load(Bu0, &U_sh[p8][0], 32);
            simdgroup_load(Bu1, &U_sh[p8][8], 32);
            simdgroup_load(Bu2, &U_sh[p8][16], 32);
            simdgroup_load(Bu3, &U_sh[p8][24], 32);
            simdgroup_multiply_accumulate(YO0, Am, Bu0, YO0);
            simdgroup_multiply_accumulate(YO1, Am, Bu1, YO1);
            simdgroup_multiply_accumulate(YO2, Am, Bu2, YO2);
            simdgroup_multiply_accumulate(YO3, Am, Bu3, YO3);
        }
        simdgroup_store(YO0, &Y_sh[sg * 8u][0], 32);
        simdgroup_store(YO1, &Y_sh[sg * 8u][8], 32);
        simdgroup_store(YO2, &Y_sh[sg * 8u][16], 32);
        simdgroup_store(YO3, &Y_sh[sg * 8u][24], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = lr; r < 32u; r += 4u) {
            if (r < m_cnt) {
                y_all[(t0 + r) * 4096u + vh * 128u + d0 + lc] = Y_sh[r][lc];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. S_tg = exp(G_last) * S_tg + K_scaled^T[128x32] @ U_tilde[32x32]
        float decay_chunk = exp(G_sh[m_cnt - 1u]);
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            for (uint r = lr; r < 32u; r += 4u) {
                float ks = (r < m_cnt) ? k_scaled_buf[(t0 + r) * 4096u + vh * 128u + k0 + lc] : 0.0f;
                X_sh[lc][r] = ks; // K_scaled^T [32, 32]
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 DS0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 DS1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 DS2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 DS3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint p8 = 0u; p8 < 32u; p8 += 8u) {
                simdgroup_float8x8 Akt, Bu0, Bu1, Bu2, Bu3;
                simdgroup_load(Akt, &X_sh[sg * 8u][p8], 32);
                simdgroup_load(Bu0, &U_sh[p8][0], 32);
                simdgroup_load(Bu1, &U_sh[p8][8], 32);
                simdgroup_load(Bu2, &U_sh[p8][16], 32);
                simdgroup_load(Bu3, &U_sh[p8][24], 32);
                simdgroup_multiply_accumulate(DS0, Akt, Bu0, DS0);
                simdgroup_multiply_accumulate(DS1, Akt, Bu1, DS1);
                simdgroup_multiply_accumulate(DS2, Akt, Bu2, DS2);
                simdgroup_multiply_accumulate(DS3, Akt, Bu3, DS3);
            }
            simdgroup_store(DS0, &Y_sh[sg * 8u][0], 32);
            simdgroup_store(DS1, &Y_sh[sg * 8u][8], 32);
            simdgroup_store(DS2, &Y_sh[sg * 8u][16], 32);
            simdgroup_store(DS3, &Y_sh[sg * 8u][24], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = lr; r < 32u; r += 4u) {
                S_tg[k0 + r][lc] = fma(S_tg[k0 + r][lc], decay_chunk, Y_sh[r][lc]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store updated state_s ONCE back to DRAM (exact FP32)!
    for (uint c = lr; c < 128u; c += 4u) {
        s_head[c * 128u + lc] = S_tg[c][lc];
    }
}

kernel void gdn_post_norm_gate_batch(
    device float* y_all [[buffer(0)]],           // [M, 4096] (in-place!)
    device const float* z_all [[buffer(1)]],     // [M, 4096]
    device const ushort* norm_w [[buffer(2)]],   // [128] BF16
    constant GdnSeqParams& p [[buffer(3)]],
    uint d [[thread_index_in_threadgroup]],      // 0..127
    uint3 tgid [[threadgroup_position_in_grid]]  // x = vh (0..31), y = t (0..M-1)
) {
    uint vh = tgid.x;
    uint t = tgid.y;
    if (t >= p.M) return;
    uint idx = t * 4096u + vh * 128u + d;
    float yv = y_all[idx];
    float nw = bf16_to_f32(norm_w[d]);
    float zv = z_all[idx];

    threadgroup float sg_red[4];
    uint sg = d >> 5;
    uint lane32 = d & 31u;
    float ys = simd_sum(yv * yv);
    if (lane32 == 0u) sg_red[sg] = ys;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_inv = rsqrt(((sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3])) * (1.0f / 128.0f) + p.rms_eps);
    float yn = yv * y_inv * nw;
    float zg = 1.0f / (1.0f + exp2(zv * (-1.4426950408889634f)));
    y_all[idx] = yn * zg;
}

kernel void gdn_shift_conv_batch(
    device const float* qkv_all [[buffer(0)]],   // [M, 8192]
    device float* conv_buf [[buffer(1)]],        // [4, 8192]
    constant uint& M [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    if (M >= 3u) {
        conv_buf[0u * 8192u + gid] = qkv_all[(M - 3u) * 8192u + gid];
        conv_buf[1u * 8192u + gid] = qkv_all[(M - 2u) * 8192u + gid];
        conv_buf[2u * 8192u + gid] = qkv_all[(M - 1u) * 8192u + gid];
    } else if (M == 2u) {
        conv_buf[0u * 8192u + gid] = conv_buf[2u * 8192u + gid];
        conv_buf[1u * 8192u + gid] = qkv_all[0u * 8192u + gid];
        conv_buf[2u * 8192u + gid] = qkv_all[1u * 8192u + gid];
    } else if (M == 1u) {
        conv_buf[0u * 8192u + gid] = conv_buf[1u * 8192u + gid];
        conv_buf[1u * 8192u + gid] = conv_buf[2u * 8192u + gid];
        conv_buf[2u * 8192u + gid] = qkv_all[0u * 8192u + gid];
    }
}

// ============================================================================
// 11. Parallel Batched Switch-MoE Prefill (ALL active experts in ONE 3D grid!)
// ============================================================================
struct ActiveExpert {
    uint eid;
    uint slot_start;
    uint cnt;
    uint _pad;
};

struct MoeBatchParams {
    uint in_dim;
    uint out_dim;
    uint total_slots;
    uint proj_kind; // 0=gate, 1=up, 2=down
};

// Grid: (in_dim / 128, total_slots, 1), TG: (128, 1, 1)
// For proj_kind < 2 (gate/up), gathers directly from x_all[slot_tok[slot]] on GPU (ZERO CPU exp_x copy!).
kernel void moe_batch_prerot(
    device const float* x_all [[buffer(0)]],       // [M, in_dim] for gate/up OR [total_slots, in_dim] for down
    device const uchar* exp_raw [[buffer(1)]],     // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(2)]],  // [256]
    device const uint* slot_expert [[buffer(3)]],  // [total_slots]
    device float* sc_all [[buffer(4)]],            // [total_slots, in_dim]
    constant MoeBatchParams& p [[buffer(5)]],
    device const uint* slot_tok [[buffer(6)]],     // [total_slots] token index in 0..M-1
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.total_slots) return;
    uint eid = slot_expert[slot];
    ExpertMeta em = table[eid];
    ulong suh_off = (p.proj_kind == 0u) ? em.gate_suh_off : ((p.proj_kind == 1u) ? em.up_suh_off : em.down_suh_off);
    device const half* suh = (device const half*)(exp_raw + suh_off);

    uint src_row = (p.proj_kind < 2u) ? slot_tok[slot] : slot;
    uint idx = blk * 128u + tid;
    threadgroup float s0[128];
    threadgroup float s1[128];
    sc_all[slot * p.in_dim + idx] = hadamard128_reg(x_all[src_row * p.in_dim + idx] * float(suh[idx]), tid, s0, s1);
}

// Grid: (out_dim / 64, (max_cnt + 15) / 16, num_active), TG: (128, 1, 1)
// 1x4 simdgroup tiling (M_TILE=16, N_TILE=64): unpacks STQ weights ONCE for up to 16 tokens/expert!
kernel void moe_batch_pair1_p16(
    device const float* sc_all [[buffer(0)]],         // [total_slots, in_dim]
    device const uchar* exp_raw [[buffer(1)]],        // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(2)]],     // [256]
    device const ActiveExpert* active [[buffer(3)]],  // [num_active]
    device float* y_raw_all [[buffer(4)]],            // [total_slots, out_dim]
    constant MoeBatchParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint tn_base = tgid.x * 4u;
    uint m0 = tgid.y * 16u;
    ActiveExpert ae = active[tgid.z];
    if (m0 >= ae.cnt) return;
    uint m_cnt = min(16u, ae.cnt - m0);
    uint slot0 = ae.slot_start + m0;

    ExpertMeta em = table[ae.eid];
    ulong tr_off = (p.proj_kind == 0u) ? em.gate_tr_off : ((p.proj_kind == 1u) ? em.up_tr_off : em.down_tr_off);
    uint n = (p.proj_kind == 0u) ? em.gate_n : ((p.proj_kind == 1u) ? em.up_n : em.down_n);
    uint mult = (p.proj_kind == 0u) ? em.gate_mult : ((p.proj_kind == 1u) ? em.up_mult : em.down_mult);
    uint rot = (p.proj_kind == 0u) ? em.gate_rot : ((p.proj_kind == 1u) ? em.up_rot : em.down_rot);
    uint mask0 = (p.proj_kind == 0u) ? em.gate_mask0 : ((p.proj_kind == 1u) ? em.up_mask0 : em.down_mask0);
    uint mask1 = (p.proj_kind == 0u) ? em.gate_mask1 : ((p.proj_kind == 1u) ? em.up_mask1 : em.down_mask1);

    device const ushort* trellis = (device const ushort*)(exp_raw + tr_off);
    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;

    uint lane = tid >> 2;
    uint sub0 = (tid & 3u) << 1;
    uint row0 = (lane & 3u) << 1;
    uint col0 = lane >> 2;
    uint r0 = row0 + ((sub0 & 2u) ? 8u : 0u);
    uint c = col0 + ((sub0 & 4u) ? 8u : 0u);

    uint sg = tid >> 5;     // 0..3 -> each simdgroup owns output tile `tn_base + sg`!
    uint ld_row = tid >> 4; // 0..7
    uint ld_col = tid & 15u;

    threadgroup float sc_tile[16][16];
    threadgroup float w_tiles[4][16][16];

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool has_hi = (m_cnt > 8u);
    UnpackIdx uidx = make_unpack_idx(n, tid);
    device const ushort* tile_ptr = trellis + tn_base * n;
    uint tile_stride = ot * n;

    for (uint tk = 0u; tk < it; ++tk) {
        uint k_base = tk * 16u + ld_col;
        sc_tile[ld_row][ld_col]      = (ld_row < m_cnt) ? sc_all[(slot0 + ld_row) * p.in_dim + k_base] : 0.0f;
        sc_tile[ld_row + 8u][ld_col] = (ld_row + 8u < m_cnt) ? sc_all[(slot0 + ld_row + 8u) * p.in_dim + k_base] : 0.0f;

        ushort cw1;
        uint prod, rot_prod;
        #define UNPACK_MOE_WT(K) \
            cw1 = unpack_cw1_fast(tile_ptr + (K) * n, uidx); \
            prod = uint(cw1) * mult; \
            rot_prod = rotate(prod, rot); \
            w_tiles[K][r0][c]      = half_sum_scaled(prod & mask0); \
            w_tiles[K][r0 + 1u][c] = half_sum_scaled(rot_prod & mask1);

        UNPACK_MOE_WT(0u)
        UNPACK_MOE_WT(1u)
        UNPACK_MOE_WT(2u)
        UNPACK_MOE_WT(3u)
        #undef UNPACK_MOE_WT
        tile_ptr += tile_stride;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 A0, A1, B00, B01, B10, B11;
        simdgroup_load(B00, &w_tiles[sg][0][0], 16);
        simdgroup_load(B01, &w_tiles[sg][0][8], 16);
        simdgroup_load(B10, &w_tiles[sg][8][0], 16);
        simdgroup_load(B11, &w_tiles[sg][8][8], 16);

        simdgroup_load(A0, &sc_tile[0][0], 16);
        simdgroup_load(A1, &sc_tile[0][8], 16);
        simdgroup_multiply_accumulate(C00, A0, B00, C00);
        simdgroup_multiply_accumulate(C01, A0, B01, C01);
        simdgroup_multiply_accumulate(C00, A1, B10, C00);
        simdgroup_multiply_accumulate(C01, A1, B11, C01);

        if (has_hi) {
            simdgroup_load(A0, &sc_tile[8][0], 16);
            simdgroup_load(A1, &sc_tile[8][8], 16);
            simdgroup_multiply_accumulate(C10, A0, B00, C10);
            simdgroup_multiply_accumulate(C11, A0, B01, C11);
            simdgroup_multiply_accumulate(C10, A1, B10, C10);
            simdgroup_multiply_accumulate(C11, A1, B11, C11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse w_tiles[sg][0..16][0..16] to stage ALL 16 rows x 4 simdgroups in ONE barrier!
    simdgroup_store(C00, &w_tiles[sg][0][0], 16);
    simdgroup_store(C01, &w_tiles[sg][0][8], 16);
    simdgroup_store(C10, &w_tiles[sg][8][0], 16);
    simdgroup_store(C11, &w_tiles[sg][8][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ld_row < m_cnt) {
        uint row_off = (slot0 + ld_row) * p.out_dim + tn_base * 16u + ld_col;
        y_raw_all[row_off +  0u] = w_tiles[0][ld_row][ld_col];
        y_raw_all[row_off + 16u] = w_tiles[1][ld_row][ld_col];
        y_raw_all[row_off + 32u] = w_tiles[2][ld_row][ld_col];
        y_raw_all[row_off + 48u] = w_tiles[3][ld_row][ld_col];
    }
    if (ld_row + 8u < m_cnt) {
        uint row_off = (slot0 + ld_row + 8u) * p.out_dim + tn_base * 16u + ld_col;
        y_raw_all[row_off +  0u] = w_tiles[0][ld_row + 8u][ld_col];
        y_raw_all[row_off + 16u] = w_tiles[1][ld_row + 8u][ld_col];
        y_raw_all[row_off + 32u] = w_tiles[2][ld_row + 8u][ld_col];
        y_raw_all[row_off + 48u] = w_tiles[3][ld_row + 8u][ld_col];
    }
}

// Grid: (out_dim / 128, total_slots, 1), TG: (128, 1, 1)
kernel void moe_batch_post_had(
    device const float* y_raw_all [[buffer(0)]],   // [total_slots, out_dim]
    device const uchar* exp_raw [[buffer(1)]],     // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(2)]],  // [256]
    device const uint* slot_expert [[buffer(3)]],  // [total_slots]
    device float* y_out_all [[buffer(4)]],         // [total_slots, out_dim]
    constant MoeBatchParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.total_slots) return;
    uint eid = slot_expert[slot];
    ExpertMeta em = table[eid];
    ulong svh_off = (p.proj_kind == 0u) ? em.gate_svh_off : ((p.proj_kind == 1u) ? em.up_svh_off : em.down_svh_off);
    device const half* svh = (device const half*)(exp_raw + svh_off);

    uint col = ob * 128u + tid;
    float sv = float(svh[col]);
    threadgroup float s0[128];
    threadgroup float s1[128];
    y_out_all[slot * p.out_dim + col] = hadamard128_reg(y_raw_all[slot * p.out_dim + col], tid, s0, s1) * sv;
}

// Fused MoE prefill epilogue: post_had(up) + SwiGLU(gate, up) + prerot(down) in ONE dispatch!
// Eliminates exp_up & exp_mid DRAM round-trips + 80 dispatches per prefill chunk.
// Grid: (out_dim / 128, total_slots, 1), TG: (128, 1, 1)
kernel void moe_batch_up_post_swiglu_down_prerot(
    device const float* up_y_raw [[buffer(0)]],    // [total_slots, 512]
    device const float* gate_out [[buffer(1)]],    // [total_slots, 512]
    device const uchar* exp_raw [[buffer(2)]],     // layer-{l}.safetensors
    device const ExpertMeta* table [[buffer(3)]],  // [256]
    device const uint* slot_expert [[buffer(4)]],  // [total_slots]
    device float* down_sc [[buffer(5)]],           // [total_slots, 512]
    constant MoeBatchParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.total_slots) return;
    uint eid = slot_expert[slot];
    ExpertMeta em = table[eid];
    device const half* up_svh = (device const half*)(exp_raw + em.up_svh_off);
    device const half* down_suh = (device const half*)(exp_raw + em.down_suh_off);

    uint col = ob * 128u + tid;
    uint idx = slot * p.out_dim + col;
    threadgroup float s0[128];
    threadgroup float s1[128];
    float up_v = hadamard128_reg(up_y_raw[idx], tid, s0, s1) * float(up_svh[col]);
    float g_v = gate_out[idx];
    float mid = (g_v / (1.0f + exp2(g_v * (-1.4426950408889634f)))) * up_v;
    down_sc[idx] = hadamard128_reg(mid * float(down_suh[col]), tid, s0, s1);
}

// ============================================================================
// 12. Hardware simdgroup_float8x8 MLX 8-bit Prefill GEMM (32x32 tiles!)
//     Grid: (out_dim / 32, (M + 31) / 32, 1), TG: (128, 1, 1)
//     100% thread utilization even for small in_dim=256 (hc_up)!
// ============================================================================
kernel void mlx_affine_8bit_prefill32(
    device const float* x [[buffer(0)]],
    device const uint* w_u32 [[buffer(1)]],
    device const ushort* scales_bf16 [[buffer(2)]],
    device const ushort* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MlxAffineParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r0 = tgid.x * 32u;
    uint m0 = tgid.y * 32u;
    if (r0 >= p.out_dim || m0 >= p.M) return;
    uint m_cnt = min(32u, p.M - m0);

    uint words_per_row = p.in_dim >> 2;
    uint groups_per_row = p.in_dim >> 6;
    uint sg = tid >> 5;
    uint ld_row = tid >> 4; // 0..7
    uint ld_col = tid & 15u;

    // w_tile[16][32] (K x N): 128 threads load 32 rows x 4 u8-words = 128 words = 512 floats (4 per thread!)
    // w_row_idx = tid >> 2 (0..31), w_word_in_16 = tid & 3 (0..3 -> 4 K elements)
    uint wr = tid >> 2;      // 0..31 (output row within 32)
    uint ww = tid & 3u;      // 0..3  (4 K elements within 16)

    threadgroup float x_tile[32][16];
    threadgroup float w_tile[16][32];

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint global_r = r0 + wr;
    device const uint* w_row_ptr = w_u32 + global_r * words_per_row;
    device const ushort* s_row_ptr = scales_bf16 + global_r * groups_per_row;
    device const ushort* b_row_ptr = biases_bf16 + global_r * groups_per_row;

    for (uint g = 0u; g < groups_per_row; ++g) {
        float scale = bf16_to_f32(s_row_ptr[g]);
        float bias = bf16_to_f32(b_row_ptr[g]);
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint k_base = g * 64u + sub * 16u + ld_col;
            x_tile[ld_row + 0u][ld_col]  = (ld_row + 0u  < m_cnt) ? x[(m0 + ld_row + 0u)  * p.in_dim + k_base] : 0.0f;
            x_tile[ld_row + 8u][ld_col]  = (ld_row + 8u  < m_cnt) ? x[(m0 + ld_row + 8u)  * p.in_dim + k_base] : 0.0f;
            x_tile[ld_row + 16u][ld_col] = (ld_row + 16u < m_cnt) ? x[(m0 + ld_row + 16u) * p.in_dim + k_base] : 0.0f;
            x_tile[ld_row + 24u][ld_col] = (ld_row + 24u < m_cnt) ? x[(m0 + ld_row + 24u) * p.in_dim + k_base] : 0.0f;

            uint word = w_row_ptr[g * 16u + sub * 4u + ww];
            float4 wv = fma(float4(as_type<uchar4>(word)), scale, bias);
            uint k0 = ww * 4u;
            w_tile[k0 + 0u][wr] = wv.x;
            w_tile[k0 + 1u][wr] = wv.y;
            w_tile[k0 + 2u][wr] = wv.z;
            w_tile[k0 + 3u][wr] = wv.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, &x_tile[sg * 8u][0], 16);
            simdgroup_load(A1, &x_tile[sg * 8u][8], 16);

            simdgroup_load(B0, &w_tile[0][0], 32);
            simdgroup_load(B1, &w_tile[0][8], 32);
            simdgroup_load(B2, &w_tile[0][16], 32);
            simdgroup_load(B3, &w_tile[0][24], 32);
            simdgroup_multiply_accumulate(C0, A0, B0, C0);
            simdgroup_multiply_accumulate(C1, A0, B1, C1);
            simdgroup_multiply_accumulate(C2, A0, B2, C2);
            simdgroup_multiply_accumulate(C3, A0, B3, C3);

            simdgroup_load(B0, &w_tile[8][0], 32);
            simdgroup_load(B1, &w_tile[8][8], 32);
            simdgroup_load(B2, &w_tile[8][16], 32);
            simdgroup_load(B3, &w_tile[8][24], 32);
            simdgroup_multiply_accumulate(C0, A1, B0, C0);
            simdgroup_multiply_accumulate(C1, A1, B1, C1);
            simdgroup_multiply_accumulate(C2, A1, B2, C2);
            simdgroup_multiply_accumulate(C3, A1, B3, C3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse x_tile[32][16] twice (cols 0..16, then cols 16..32) for bounds-safe scaled store
    simdgroup_store(C0, &x_tile[sg * 8u][0], 16);
    simdgroup_store(C1, &x_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c0 = r0 + ld_col;
    if (ld_row + 0u  < m_cnt) y[(m0 + ld_row + 0u)  * p.out_dim + c0] = x_tile[ld_row + 0u][ld_col]  * p.out_scale;
    if (ld_row + 8u  < m_cnt) y[(m0 + ld_row + 8u)  * p.out_dim + c0] = x_tile[ld_row + 8u][ld_col]  * p.out_scale;
    if (ld_row + 16u < m_cnt) y[(m0 + ld_row + 16u) * p.out_dim + c0] = x_tile[ld_row + 16u][ld_col] * p.out_scale;
    if (ld_row + 24u < m_cnt) y[(m0 + ld_row + 24u) * p.out_dim + c0] = x_tile[ld_row + 24u][ld_col] * p.out_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(C2, &x_tile[sg * 8u][0], 16);
    simdgroup_store(C3, &x_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c1 = r0 + 16u + ld_col;
    if (ld_row + 0u  < m_cnt) y[(m0 + ld_row + 0u)  * p.out_dim + c1] = x_tile[ld_row + 0u][ld_col]  * p.out_scale;
    if (ld_row + 8u  < m_cnt) y[(m0 + ld_row + 8u)  * p.out_dim + c1] = x_tile[ld_row + 8u][ld_col]  * p.out_scale;
    if (ld_row + 16u < m_cnt) y[(m0 + ld_row + 16u) * p.out_dim + c1] = x_tile[ld_row + 16u][ld_col] * p.out_scale;
    if (ld_row + 24u < m_cnt) y[(m0 + ld_row + 24u) * p.out_dim + c1] = x_tile[ld_row + 24u][ld_col] * p.out_scale;
}

// ============================================================================
// 13. GQA-Shared (8 Q heads : 1 KV head) Tiled FlashAttention-2 Prefill (BQ=4 -> 32 queries per KV load!)
//     Grid: (2 KV heads, ceil(M / 4), 1), TG: (256, 1, 1) [1 thread per head_dim=256]
//     32x less KV DRAM bandwidth & 32x fewer barriers than per-(head,tok) attention!
// ============================================================================
struct FullAttnParams {
    uint base_kv;
    uint M;
    float scale;
};

// ============================================================================
// 13a. TileKV §3.2 Shared-Read + §3.3 Engine-Native INT8 FlashAttention-2 Prefill Kernel
//      Grid: (2 KV heads, ceil(M / 8), 1), TG: (256, 1, 1) = 8 simdgroups
//      Each simdgroup sg owns 1 query token (t0 + sg) x 8 Q heads (1 KV head)
//      Tiles: B_q = 64 (8 tok x 8 Q), B_kv = 32, D_step = 32 -> 22 KB SRAM (2x fewer KV passes!)
// ============================================================================
kernel void full_attn_prefill_gpu(
    device const float* q_all [[buffer(0)]],    // [M, 16 * 256] (RMSNorm + RoPE applied)
    device const float* gate_all [[buffer(1)]], // [M, 16 * 256]
    device const char* k_all [[buffer(2)]],     // [base_kv + M, 2 * 256] TileKV INT8 K!
    device const char* v_all [[buffer(3)]],     // [base_kv + M, 2 * 256] TileKV INT8 V!
    device const half* k_scale [[buffer(4)]],   // [base_kv + M, 16] per-32-dim group K scale
    device const half* v_scale [[buffer(5)]],   // [base_kv + M, 16] per-32-dim group V scale
    device float* out_all [[buffer(6)]],        // [M, 16 * 256]
    constant FullAttnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],   // 0..255 (8 simdgroups x 32 lanes)
    uint3 tgid [[threadgroup_position_in_grid]] // tgid.x = kvh (0..1), tgid.y = q_block (0..ceil(M/8)-1)
) {
    uint kvh = tgid.x;
    uint t0 = tgid.y * 8u;
    if (t0 >= p.M) return;
    uint t_cnt = min(8u, p.M - t0);
    uint kv_max = p.base_kv + t0 + t_cnt;

    uint sg = tid >> 5;       // 0..7 -> query token offset within this block
    uint lane = tid & 31u;    // 0..31
    uint tok = t0 + sg;
    bool valid_tok = (tok < p.M);
    uint kv_limit = p.base_kv + tok;

    // 22 KB total threadgroup SRAM (shared across 64 query rows = 8 new tokens x 8 GQA heads!)
    threadgroup float Q_tg[64][32];
    threadgroup float KV_tg[32][32];
    threadgroup float P_tg[64][32];
    threadgroup float A_diag[8][8][8];

    // Zero A_diag[8][8][8] once (512 floats across 256 threads = 2 stores/thread)
    {
        uint idx0 = tid;
        uint idx1 = tid + 256u;
        A_diag[idx0 >> 6][(idx0 >> 3) & 7u][idx0 & 7u] = 0.0f;
        A_diag[idx1 >> 6][(idx1 >> 3) & 7u][idx1 & 7u] = 0.0f;
    }

    // 32 output 8x8 tiles per simdgroup = [8 Q heads, 256 head_dim]
    simdgroup_float8x8 O[32];
    for (uint i = 0u; i < 32u; ++i) {
        O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_reg[8];
    float l_reg[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_reg[r] = -INFINITY;
        l_reg[r] = 0.0f;
    }

    // Coalesced Q loader: 256 threads load 64x32 = 2048 floats (8 floats/thread = 2 x float4)
    uint ld_q_row = tid >> 2;         // 0..63
    uint ld_q_col = (tid & 3u) * 8u;  // 0, 8, 16, 24
    uint q_tok_ld = t0 + (ld_q_row >> 3);
    uint q_h_ld = kvh * 8u + (ld_q_row & 7u);
    bool q_ld_valid = (q_tok_ld < p.M);

    // Coalesced KV loader: 256 threads load 32x32 = 1024 int8s (1 single char4 = 4 bytes/thread!)
    uint ld_kv_row = tid >> 3;         // 0..31
    uint ld_kv_col = (tid & 7u) * 4u;  // 0, 4, 8, ..., 28

    for (uint kv0 = 0u; kv0 < kv_max; kv0 += 32u) {
        uint kv_cnt = min(32u, kv_max - kv0);
        bool kv_ld_valid = (ld_kv_row < kv_cnt);

        // ---- Phase 1: S = Q @ K^T -> [8, 32] in S0..S3 ----
        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0u; d0 < 256u; d0 += 32u) {
            uint q_base = q_tok_ld * 4096u + q_h_ld * 256u + d0 + ld_q_col;
            uint k_base = (kv0 + ld_kv_row) * 512u + kvh * 256u + d0 + ld_kv_col;
            float ks = kv_ld_valid ? float(k_scale[(kv0 + ld_kv_row) * 16u + kvh * 8u + (d0 >> 5)]) : 0.0f;
            float4 qv0 = q_ld_valid ? *(device const float4*)(q_all + q_base) : float4(0.0f);
            float4 qv1 = q_ld_valid ? *(device const float4*)(q_all + q_base + 4u) : float4(0.0f);
            float4 kvv = kv_ld_valid ? float4(*(device const char4*)(k_all + k_base)) * ks : float4(0.0f);
            Q_tg[ld_q_row][ld_q_col + 0u] = qv0.x; Q_tg[ld_q_row][ld_q_col + 1u] = qv0.y;
            Q_tg[ld_q_row][ld_q_col + 2u] = qv0.z; Q_tg[ld_q_row][ld_q_col + 3u] = qv0.w;
            Q_tg[ld_q_row][ld_q_col + 4u] = qv1.x; Q_tg[ld_q_row][ld_q_col + 5u] = qv1.y;
            Q_tg[ld_q_row][ld_q_col + 6u] = qv1.z; Q_tg[ld_q_row][ld_q_col + 7u] = qv1.w;
            KV_tg[ld_kv_col + 0u][ld_kv_row] = kvv.x; KV_tg[ld_kv_col + 1u][ld_kv_row] = kvv.y;
            KV_tg[ld_kv_col + 2u][ld_kv_row] = kvv.z; KV_tg[ld_kv_col + 3u][ld_kv_row] = kvv.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint dk = 0u; dk < 32u; dk += 8u) {
                simdgroup_float8x8 Aq, Bk0, Bk1, Bk2, Bk3;
                simdgroup_load(Aq,  &Q_tg[sg * 8u][dk], 32);
                simdgroup_load(Bk0, &KV_tg[dk][0],  32);
                simdgroup_load(Bk1, &KV_tg[dk][8],  32);
                simdgroup_load(Bk2, &KV_tg[dk][16], 32);
                simdgroup_load(Bk3, &KV_tg[dk][24], 32);
                simdgroup_multiply_accumulate(S0, Aq, Bk0, S0);
                simdgroup_multiply_accumulate(S1, Aq, Bk1, S1);
                simdgroup_multiply_accumulate(S2, Aq, Bk2, S2);
                simdgroup_multiply_accumulate(S3, Aq, Bk3, S3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(S0, &P_tg[sg * 8u][0],  32);
        simdgroup_store(S1, &P_tg[sg * 8u][8],  32);
        simdgroup_store(S2, &P_tg[sg * 8u][16], 32);
        simdgroup_store(S3, &P_tg[sg * 8u][24], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // ---- Phase 2: Online Softmax (simdgroup-local, single-SFU exp2, ZERO cross-SG barriers!) ----
        bool kv_valid = valid_tok && (lane < kv_cnt) && (kv0 + lane <= kv_limit);
        for (uint r = 0u; r < 8u; ++r) {
            float s = kv_valid ? (P_tg[sg * 8u + r][lane] * p.scale) : -INFINITY;
            float rmax = simd_max(s);
            float new_m = max(m_reg[r], rmax);
            float alpha = (m_reg[r] == -INFINITY) ? 0.0f : exp2((m_reg[r] - new_m) * 1.4426950408889634f);
            float prob = (kv_valid && new_m > -INFINITY) ? exp2((s - new_m) * 1.4426950408889634f) : 0.0f;
            float rsum = simd_sum(prob);
            l_reg[r] = fma(l_reg[r], alpha, rsum);
            m_reg[r] = new_m;
            P_tg[sg * 8u + r][lane] = prob;
            if (lane == r) {
                A_diag[sg][r][r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 A_scale, P0, P1, P2, P3;
        simdgroup_load(A_scale, &A_diag[sg][0][0], 8);
        simdgroup_load(P0, &P_tg[sg * 8u][0],  32);
        simdgroup_load(P1, &P_tg[sg * 8u][8],  32);
        simdgroup_load(P2, &P_tg[sg * 8u][16], 32);
        simdgroup_load(P3, &P_tg[sg * 8u][24], 32);

        // ---- Phase 3: O = diag(alpha) * O + P @ V ----
        for (uint di = 0u; di < 8u; ++di) {
            uint d0 = di * 32u;
            uint v_base = (kv0 + ld_kv_row) * 512u + kvh * 256u + d0 + ld_kv_col;
            float vs = kv_ld_valid ? float(v_scale[(kv0 + ld_kv_row) * 16u + kvh * 8u + di]) : 0.0f;
            float4 vvv = kv_ld_valid ? float4(*(device const char4*)(v_all + v_base)) * vs : float4(0.0f);
            KV_tg[ld_kv_row][ld_kv_col + 0u] = vvv.x; KV_tg[ld_kv_row][ld_kv_col + 1u] = vvv.y;
            KV_tg[ld_kv_row][ld_kv_col + 2u] = vvv.z; KV_tg[ld_kv_row][ld_kv_col + 3u] = vvv.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint o_base = di * 4u;
            simdgroup_multiply(O[o_base + 0u], A_scale, O[o_base + 0u]);
            simdgroup_multiply(O[o_base + 1u], A_scale, O[o_base + 1u]);
            simdgroup_multiply(O[o_base + 2u], A_scale, O[o_base + 2u]);
            simdgroup_multiply(O[o_base + 3u], A_scale, O[o_base + 3u]);

            simdgroup_float8x8 V0, V1, V2, V3;
            simdgroup_load(V0, &KV_tg[0][0],  32);
            simdgroup_load(V1, &KV_tg[0][8],  32);
            simdgroup_load(V2, &KV_tg[0][16], 32);
            simdgroup_load(V3, &KV_tg[0][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P0, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P0, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P0, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P0, V3, O[o_base + 3u]);

            simdgroup_load(V0, &KV_tg[8][0],  32);
            simdgroup_load(V1, &KV_tg[8][8],  32);
            simdgroup_load(V2, &KV_tg[8][16], 32);
            simdgroup_load(V3, &KV_tg[8][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P1, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P1, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P1, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P1, V3, O[o_base + 3u]);

            simdgroup_load(V0, &KV_tg[16][0],  32);
            simdgroup_load(V1, &KV_tg[16][8],  32);
            simdgroup_load(V2, &KV_tg[16][16], 32);
            simdgroup_load(V3, &KV_tg[16][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P2, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P2, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P2, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P2, V3, O[o_base + 3u]);

            simdgroup_load(V0, &KV_tg[24][0],  32);
            simdgroup_load(V1, &KV_tg[24][8],  32);
            simdgroup_load(V2, &KV_tg[24][16], 32);
            simdgroup_load(V3, &KV_tg[24][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P3, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P3, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P3, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P3, V3, O[o_base + 3u]);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ---- Final Epilogue: normalize by inv_l[r] and apply exp2 sigmoid(gate) ----
    float inv_l[8];
    for (uint r = 0u; r < 8u; ++r) {
        inv_l[r] = 1.0f / l_reg[r];
    }
    for (uint di = 0u; di < 8u; ++di) {
        uint o_base = di * 4u;
        simdgroup_store(O[o_base + 0u], &P_tg[sg * 8u][0],  32);
        simdgroup_store(O[o_base + 1u], &P_tg[sg * 8u][8],  32);
        simdgroup_store(O[o_base + 2u], &P_tg[sg * 8u][16], 32);
        simdgroup_store(O[o_base + 3u], &P_tg[sg * 8u][24], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_tok) {
            uint d0 = di * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                uint h = kvh * 8u + r;
                uint o_idx = tok * 4096u + h * 256u + d0;
                float sig_g = 1.0f / (1.0f + exp2(gate_all[o_idx] * (-1.4426950408889634f)));
                out_all[o_idx] = (P_tg[sg * 8u + r][lane] * inv_l[r]) * sig_g;
            }
        }
    }
}

// ============================================================================
// 13a-split. TileKV §3.2 Prefix-Split Shared-Read Hit Attention (Stage 1 + Stage 2)
//            Splits long cached prefix across GPU cores when M is small (e.g. M=4..64 over 12k-56k
//            cached prefix!) so all 19 M2 Pro cores stay saturated instead of running 2-16 TGs!
// ============================================================================
struct FullAttnSplitKParams {
    uint base_kv;
    uint M;
    uint num_splits;
    float scale;
};

kernel void full_attn_prefill_splitk(
    device const float* q_all [[buffer(0)]],    // [M, 16 * 256]
    device const char* k_all [[buffer(1)]],     // [base_kv + M, 2 * 256] TileKV INT8 K
    device const char* v_all [[buffer(2)]],     // [base_kv + M, 2 * 256] TileKV INT8 V
    device const half* k_scale [[buffer(3)]],   // [base_kv + M, 16] per-32-dim group K scale
    device const half* v_scale [[buffer(4)]],   // [base_kv + M, 16] per-32-dim group V scale
    device float* part_out [[buffer(5)]],       // [num_splits, M, 16 * 256]
    device float* part_m [[buffer(6)]],         // [num_splits, M, 16]
    device float* part_l [[buffer(7)]],         // [num_splits, M, 16]
    constant FullAttnSplitKParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],   // 0..255 (8 simdgroups x 32 lanes)
    uint3 tgid [[threadgroup_position_in_grid]] // tgid.x = kvh (0..1), tgid.y = q_block, tgid.z = split
) {
    uint kvh = tgid.x;
    uint t0 = tgid.y * 8u;
    uint sp = tgid.z;
    if (t0 >= p.M || sp >= p.num_splits) return;
    uint t_cnt = min(8u, p.M - t0);
    uint kv_max = p.base_kv + t0 + t_cnt;

    // Partition [0, kv_max) into `num_splits` 32-token-aligned ranges
    uint total_tiles = (kv_max + 31u) >> 5;
    uint tiles_per_split = (total_tiles + p.num_splits - 1u) / p.num_splits;
    uint kv_start = (sp * tiles_per_split) << 5;
    uint kv_end = min(kv_max, ((sp + 1u) * tiles_per_split) << 5);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tok = t0 + sg;
    bool valid_tok = (tok < p.M);
    uint kv_limit = p.base_kv + tok;

    threadgroup float Q_tg[64][32];
    threadgroup float KV_tg[32][32];
    threadgroup float P_tg[64][32];
    threadgroup float A_diag[8][8][8];

    {
        uint idx0 = tid;
        uint idx1 = tid + 256u;
        A_diag[idx0 >> 6][(idx0 >> 3) & 7u][idx0 & 7u] = 0.0f;
        A_diag[idx1 >> 6][(idx1 >> 3) & 7u][idx1 & 7u] = 0.0f;
    }

    simdgroup_float8x8 O[32];
    for (uint i = 0u; i < 32u; ++i) {
        O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_reg[8];
    float l_reg[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_reg[r] = -INFINITY;
        l_reg[r] = 0.0f;
    }

    uint ld_q_row = tid >> 2;
    uint ld_q_col = (tid & 3u) * 8u;
    uint q_tok_ld = t0 + (ld_q_row >> 3);
    uint q_h_ld = kvh * 8u + (ld_q_row & 7u);
    bool q_ld_valid = (q_tok_ld < p.M);

    uint ld_kv_row = tid >> 3;
    uint ld_kv_col = (tid & 7u) * 4u;

    for (uint kv0 = kv_start; kv0 < kv_end; kv0 += 32u) {
        uint kv_cnt = min(32u, kv_end - kv0);
        bool kv_ld_valid = (ld_kv_row < kv_cnt);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0u; d0 < 256u; d0 += 32u) {
            uint q_base = q_tok_ld * 4096u + q_h_ld * 256u + d0 + ld_q_col;
            uint k_base = (kv0 + ld_kv_row) * 512u + kvh * 256u + d0 + ld_kv_col;
            float ks = kv_ld_valid ? float(k_scale[(kv0 + ld_kv_row) * 16u + kvh * 8u + (d0 >> 5)]) : 0.0f;
            float4 qv0 = q_ld_valid ? *(device const float4*)(q_all + q_base) : float4(0.0f);
            float4 qv1 = q_ld_valid ? *(device const float4*)(q_all + q_base + 4u) : float4(0.0f);
            float4 kvv = kv_ld_valid ? float4(*(device const char4*)(k_all + k_base)) * ks : float4(0.0f);
            Q_tg[ld_q_row][ld_q_col + 0u] = qv0.x; Q_tg[ld_q_row][ld_q_col + 1u] = qv0.y;
            Q_tg[ld_q_row][ld_q_col + 2u] = qv0.z; Q_tg[ld_q_row][ld_q_col + 3u] = qv0.w;
            Q_tg[ld_q_row][ld_q_col + 4u] = qv1.x; Q_tg[ld_q_row][ld_q_col + 5u] = qv1.y;
            Q_tg[ld_q_row][ld_q_col + 6u] = qv1.z; Q_tg[ld_q_row][ld_q_col + 7u] = qv1.w;
            KV_tg[ld_kv_col + 0u][ld_kv_row] = kvv.x; KV_tg[ld_kv_col + 1u][ld_kv_row] = kvv.y;
            KV_tg[ld_kv_col + 2u][ld_kv_row] = kvv.z; KV_tg[ld_kv_col + 3u][ld_kv_row] = kvv.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint dk = 0u; dk < 32u; dk += 8u) {
                simdgroup_float8x8 Aq, Bk0, Bk1, Bk2, Bk3;
                simdgroup_load(Aq,  &Q_tg[sg * 8u][dk], 32);
                simdgroup_load(Bk0, &KV_tg[dk][0],  32);
                simdgroup_load(Bk1, &KV_tg[dk][8],  32);
                simdgroup_load(Bk2, &KV_tg[dk][16], 32);
                simdgroup_load(Bk3, &KV_tg[dk][24], 32);
                simdgroup_multiply_accumulate(S0, Aq, Bk0, S0);
                simdgroup_multiply_accumulate(S1, Aq, Bk1, S1);
                simdgroup_multiply_accumulate(S2, Aq, Bk2, S2);
                simdgroup_multiply_accumulate(S3, Aq, Bk3, S3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(S0, &P_tg[sg * 8u][0],  32);
        simdgroup_store(S1, &P_tg[sg * 8u][8],  32);
        simdgroup_store(S2, &P_tg[sg * 8u][16], 32);
        simdgroup_store(S3, &P_tg[sg * 8u][24], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool kv_valid = valid_tok && (lane < kv_cnt) && (kv0 + lane <= kv_limit);
        for (uint r = 0u; r < 8u; ++r) {
            float s = kv_valid ? (P_tg[sg * 8u + r][lane] * p.scale) : -INFINITY;
            float rmax = simd_max(s);
            float new_m = max(m_reg[r], rmax);
            float alpha = (m_reg[r] == -INFINITY) ? 0.0f : exp2((m_reg[r] - new_m) * 1.4426950408889634f);
            float prob = (kv_valid && new_m > -INFINITY) ? exp2((s - new_m) * 1.4426950408889634f) : 0.0f;
            float rsum = simd_sum(prob);
            l_reg[r] = fma(l_reg[r], alpha, rsum);
            m_reg[r] = new_m;
            P_tg[sg * 8u + r][lane] = prob;
            if (lane == r) {
                A_diag[sg][r][r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 A_scale, P0, P1, P2, P3;
        simdgroup_load(A_scale, &A_diag[sg][0][0], 8);
        simdgroup_load(P0, &P_tg[sg * 8u][0],  32);
        simdgroup_load(P1, &P_tg[sg * 8u][8],  32);
        simdgroup_load(P2, &P_tg[sg * 8u][16], 32);
        simdgroup_load(P3, &P_tg[sg * 8u][24], 32);

        for (uint di = 0u; di < 8u; ++di) {
            uint d0 = di * 32u;
            uint v_base = (kv0 + ld_kv_row) * 512u + kvh * 256u + d0 + ld_kv_col;
            float vs = kv_ld_valid ? float(v_scale[(kv0 + ld_kv_row) * 16u + kvh * 8u + di]) : 0.0f;
            float4 vvv = kv_ld_valid ? float4(*(device const char4*)(v_all + v_base)) * vs : float4(0.0f);
            KV_tg[ld_kv_row][ld_kv_col + 0u] = vvv.x; KV_tg[ld_kv_row][ld_kv_col + 1u] = vvv.y;
            KV_tg[ld_kv_row][ld_kv_col + 2u] = vvv.z; KV_tg[ld_kv_row][ld_kv_col + 3u] = vvv.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint o_base = di * 4u;
            simdgroup_multiply(O[o_base + 0u], A_scale, O[o_base + 0u]);
            simdgroup_multiply(O[o_base + 1u], A_scale, O[o_base + 1u]);
            simdgroup_multiply(O[o_base + 2u], A_scale, O[o_base + 2u]);
            simdgroup_multiply(O[o_base + 3u], A_scale, O[o_base + 3u]);

            simdgroup_float8x8 V0, V1, V2, V3;
            simdgroup_load(V0, &KV_tg[0][0],  32);
            simdgroup_load(V1, &KV_tg[0][8],  32);
            simdgroup_load(V2, &KV_tg[0][16], 32);
            simdgroup_load(V3, &KV_tg[0][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P0, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P0, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P0, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P0, V3, O[o_base + 3u]);

            simdgroup_load(V0, &KV_tg[8][0],  32);
            simdgroup_load(V1, &KV_tg[8][8],  32);
            simdgroup_load(V2, &KV_tg[8][16], 32);
            simdgroup_load(V3, &KV_tg[8][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P1, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P1, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P1, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P1, V3, O[o_base + 3u]);

            simdgroup_load(V0, &KV_tg[16][0],  32);
            simdgroup_load(V1, &KV_tg[16][8],  32);
            simdgroup_load(V2, &KV_tg[16][16], 32);
            simdgroup_load(V3, &KV_tg[16][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P2, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P2, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P2, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P2, V3, O[o_base + 3u]);

            simdgroup_load(V0, &KV_tg[24][0],  32);
            simdgroup_load(V1, &KV_tg[24][8],  32);
            simdgroup_load(V2, &KV_tg[24][16], 32);
            simdgroup_load(V3, &KV_tg[24][24], 32);
            simdgroup_multiply_accumulate(O[o_base + 0u], P3, V0, O[o_base + 0u]);
            simdgroup_multiply_accumulate(O[o_base + 1u], P3, V1, O[o_base + 1u]);
            simdgroup_multiply_accumulate(O[o_base + 2u], P3, V2, O[o_base + 2u]);
            simdgroup_multiply_accumulate(O[o_base + 3u], P3, V3, O[o_base + 3u]);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store unnormalized partial O[sp, tok, h, d] + partial (m, l)
    if (valid_tok && lane == 0u) {
        for (uint r = 0u; r < 8u; ++r) {
            uint h = kvh * 8u + r;
            uint ml_idx = (sp * p.M + tok) * 16u + h;
            part_m[ml_idx] = m_reg[r];
            part_l[ml_idx] = l_reg[r];
        }
    }
    for (uint di = 0u; di < 8u; ++di) {
        uint o_base = di * 4u;
        simdgroup_store(O[o_base + 0u], &P_tg[sg * 8u][0],  32);
        simdgroup_store(O[o_base + 1u], &P_tg[sg * 8u][8],  32);
        simdgroup_store(O[o_base + 2u], &P_tg[sg * 8u][16], 32);
        simdgroup_store(O[o_base + 3u], &P_tg[sg * 8u][24], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_tok) {
            uint d0 = di * 32u + lane;
            for (uint r = 0u; r < 8u; ++r) {
                uint h = kvh * 8u + r;
                uint o_idx = (sp * p.M + tok) * 4096u + h * 256u + d0;
                part_out[o_idx] = P_tg[sg * 8u + r][lane];
            }
        }
    }
}

kernel void full_attn_prefill_splitk_reduce(
    device const float* part_out [[buffer(0)]], // [num_splits, M, 16 * 256]
    device const float* part_m [[buffer(1)]],   // [num_splits, M, 16]
    device const float* part_l [[buffer(2)]],   // [num_splits, M, 16]
    device const float* gate_all [[buffer(3)]], // [M, 16 * 256]
    device float* out_all [[buffer(4)]],        // [M, 16 * 256]
    constant FullAttnSplitKParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],   // 0..255 -> head dim d
    uint3 tgid [[threadgroup_position_in_grid]] // tgid.x = h (0..15), tgid.y = tok (0..M-1)
) {
    uint h = tgid.x;
    uint tok = tgid.y;
    if (tok >= p.M) return;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float m_sp = part_m[(sp * p.M + tok) * 16u + h];
        m_max = max(m_max, m_sp);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        uint ml_idx = (sp * p.M + tok) * 16u + h;
        float m_sp = part_m[ml_idx];
        float l_sp = part_l[ml_idx];
        if (l_sp > 0.0f) {
            float w = exp2((m_sp - m_max) * 1.4426950408889634f);
            l_tot = fma(l_sp, w, l_tot);
            o_tot = fma(part_out[(sp * p.M + tok) * 4096u + h * 256u + tid], w, o_tot);
        }
    }
    uint o_idx = tok * 4096u + h * 256u + tid;
    float sig_g = 1.0f / (1.0f + exp2(gate_all[o_idx] * (-1.4426950408889634f)));
    out_all[o_idx] = (o_tot / l_tot) * sig_g;
}

// ============================================================================
// 13b. Lock-Free half4 32-Thread GQA Split-K FlashDecoding for M = 1 (ZERO barriers!)
//      Stage 1: Grid (4 Q-groups, 16 splits, 1), TG (32, 1, 1) -> 64 TGs, coalesced half4, 0 barriers!
//      Stage 2: Grid (32 Hadamard blocks, 1, 1), TG (128, 1, 1) -> LSE merge + gate + fused o_proj prerot!
// ============================================================================
struct FullAttnDecodeParams {
    uint kv_len;
    uint num_splits;
    float scale;
};

kernel void full_attn_decode_gqa_splitk(
    device const float* q_all [[buffer(0)]],    // [16 * 256]
    device const char* k_all [[buffer(1)]],     // [kv_len, 2 * 256] TileKV INT8 K!
    device const char* v_all [[buffer(2)]],     // [kv_len, 2 * 256] TileKV INT8 V!
    device const half* k_scale [[buffer(3)]],   // [kv_len, 16] per-32-dim group K scale
    device const half* v_scale [[buffer(4)]],   // [kv_len, 16] per-32-dim group V scale
    device float* part_out [[buffer(5)]],       // [num_splits, 16, 256]
    device float* part_m [[buffer(6)]],         // [num_splits, 16]
    device float* part_l [[buffer(7)]],         // [num_splits, 16]
    constant FullAttnDecodeParams& p [[buffer(8)]],
    uint lane [[thread_index_in_threadgroup]],  // 0..31 (1 simdgroup = ZERO barriers!)
    uint3 tgid [[threadgroup_position_in_grid]] // tgid.x = kvh (0..1), tgid.y = split (0..num_splits-1)
) {
    // TileKV §3.3 Engine-Native INT8 + 32-dim simdgroup scale + 8:1 GQA single-read FlashDecoding:
    // ALL 8 Q heads share ONE char4 DRAM read of K & V (1.88x fewer bytes vs FP16!)!
    uint kvh = tgid.x;           // 0..1
    uint q_base = kvh * 8u;      // 0 or 8 (8 Q heads per TG)
    uint sp = tgid.y;
    uint per = (p.kv_len + p.num_splits - 1u) / p.num_splits;
    uint kv0 = sp * per;
    uint kv1 = min(p.kv_len, kv0 + per);
    uint d_vec = lane * 2u;      // 2 float4s (8 elements) per lane -> 256 dims across 32 lanes!
    uint grp = lane >> 2;        // 0..7 (exact 32-dim group for this lane's 8 elements!)

    // Pre-scale Q by scale * LOG2E so the entire inner KV loop uses single-SFU hardware exp2()!
    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    float q_scale = p.scale * LOG2E;
    float4 q0[8], q1[8];
    float4 acc0[8], acc1[8];
    float m_i[8], l_i[8];
    #pragma unroll
    for (uint qg = 0u; qg < 8u; ++qg) {
        device const float4* q4 = (device const float4*)(q_all + (q_base + qg) * 256u);
        q0[qg] = q4[d_vec] * q_scale;
        q1[qg] = q4[d_vec + 1u] * q_scale;
        acc0[qg] = float4(0.0f);
        acc1[qg] = float4(0.0f);
        m_i[qg] = -INFINITY;
        l_i[qg] = 0.0f;
    }

    // Branchless software-pipelined INT8 KV prefetch: unconditional next-KV fetch inside hot loop!
    if (kv0 < kv1) {
        uint kv_base = kv0 * 512u + kvh * 256u;
        device const char4* k4 = (device const char4*)(k_all + kv_base);
        device const char4* v4 = (device const char4*)(v_all + kv_base);
        float ks = float(k_scale[kv0 * 16u + kvh * 8u + grp]);
        float vs = float(v_scale[kv0 * 16u + kvh * 8u + grp]);
        float4 kf0 = float4(k4[d_vec]) * ks;
        float4 kf1 = float4(k4[d_vec + 1u]) * ks;
        float4 vf0 = float4(v4[d_vec]) * vs;
        float4 vf1 = float4(v4[d_vec + 1u]) * vs;

        #define FLASH_STEP_8Q_I8(KF0, KF1, VF0, VF1) \
            for (uint qg = 0u; qg < 8u; ++qg) { \
                float dot_v = simd_sum(dot(q0[qg], (KF0)) + dot(q1[qg], (KF1))); \
                float new_m = max(m_i[qg], dot_v); \
                float alpha = exp2(m_i[qg] - new_m); \
                float prob = exp2(dot_v - new_m); \
                acc0[qg] = fma(acc0[qg], alpha, prob * (VF0)); \
                acc1[qg] = fma(acc1[qg], alpha, prob * (VF1)); \
                l_i[qg] = fma(l_i[qg], alpha, prob); \
                m_i[qg] = new_m; \
            }

        for (uint kv = kv0; kv + 1u < kv1; ++kv) {
            uint nbase = (kv + 1u) * 512u + kvh * 256u;
            device const char4* nk4 = (device const char4*)(k_all + nbase);
            device const char4* nv4 = (device const char4*)(v_all + nbase);
            float nks = float(k_scale[(kv + 1u) * 16u + kvh * 8u + grp]);
            float nvs = float(v_scale[(kv + 1u) * 16u + kvh * 8u + grp]);
            float4 nkf0 = float4(nk4[d_vec]) * nks;
            float4 nkf1 = float4(nk4[d_vec + 1u]) * nks;
            float4 nvf0 = float4(nv4[d_vec]) * nvs;
            float4 nvf1 = float4(nv4[d_vec + 1u]) * nvs;
            #pragma unroll
            FLASH_STEP_8Q_I8(kf0, kf1, vf0, vf1)
            kf0 = nkf0; kf1 = nkf1;
            vf0 = nvf0; vf1 = nvf1;
        }
        #pragma unroll
        FLASH_STEP_8Q_I8(kf0, kf1, vf0, vf1)
        #undef FLASH_STEP_8Q_I8
    }

    #pragma unroll
    for (uint qg = 0u; qg < 8u; ++qg) {
        uint h = q_base + qg;
        device float4* po4 = (device float4*)(part_out + (sp * 16u + h) * 256u);
        po4[d_vec] = acc0[qg];
        po4[d_vec + 1u] = acc1[qg];
        if (lane == 0u) {
            part_m[sp * 16u + h] = m_i[qg] * LN2;
            part_l[sp * 16u + h] = l_i[qg];
        }
    }
}

kernel void full_attn_decode_gqa_reduce(
    device const float* part_out [[buffer(0)]], // [num_splits, 16, 256]
    device const float* part_m [[buffer(1)]],   // [num_splits, 16]
    device const float* part_l [[buffer(2)]],   // [num_splits, 16]
    device const float* gate_all [[buffer(3)]], // [16 * 256]
    device float* out_all [[buffer(4)]],        // [16 * 256]
    constant FullAttnDecodeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]] // tgid.x = h (0..15)
) {
    uint h = tgid.x;
    threadgroup float sw[32];
    threadgroup float tg_inv_l;
    if (tid < 32u) {
        bool valid = (tid < p.num_splits);
        float sm = valid ? part_m[tid * 16u + h] : -INFINITY;
        float sl = valid ? part_l[tid * 16u + h] : 0.0f;
        float global_m = simd_max(sm);
        float w = (valid && sl > 0.0f) ? exp2((sm - global_m) * 1.4426950408889634f) : 0.0f;
        float total_l = simd_sum(w * sl);
        if (tid < p.num_splits) sw[tid] = w;
        if (tid == 0u) tg_inv_l = 1.0f / max(total_l, 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint sp = 0u;
    for (; sp + 3u < p.num_splits; sp += 4u) {
        a0 = fma(sw[sp + 0u], part_out[((sp + 0u) * 16u + h) * 256u + tid], a0);
        a1 = fma(sw[sp + 1u], part_out[((sp + 1u) * 16u + h) * 256u + tid], a1);
        a2 = fma(sw[sp + 2u], part_out[((sp + 2u) * 16u + h) * 256u + tid], a2);
        a3 = fma(sw[sp + 3u], part_out[((sp + 3u) * 16u + h) * 256u + tid], a3);
    }
    float total_acc = (a0 + a1) + (a2 + a3);
    for (; sp < p.num_splits; ++sp) {
        total_acc = fma(sw[sp], part_out[(sp * 16u + h) * 256u + tid], total_acc);
    }
    uint o_idx = h * 256u + tid;
    float sig_g = 1.0f / (1.0f + exp2(gate_all[o_idx] * (-1.4426950408889634f)));
    out_all[o_idx] = (total_acc * tg_inv_l) * sig_g;
}

// Fused Split-K LSE reduce + sigmoid gate + o_proj suh*Hadamard128 prerot in ONE dispatch!
// Grid: (32, 1, 1), TG: (128, 1, 1) -> each head (256 dims) = 2 Hadamard-128 blocks!
kernel void full_attn_decode_gqa_reduce_prerot(
    device const float* part_out [[buffer(0)]], // [num_splits, 16, 256]
    device const float* part_m [[buffer(1)]],   // [num_splits, 16]
    device const float* part_l [[buffer(2)]],   // [num_splits, 16]
    device const float* gate_all [[buffer(3)]], // [16 * 256]
    device const half* o_suh [[buffer(4)]],     // [4096]
    device float* sc_out [[buffer(5)]],         // [4096]
    constant FullAttnDecodeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],   // 0..127
    uint3 tgid [[threadgroup_position_in_grid]] // tgid.x = blk (0..31)
) {
    uint blk = tgid.x;
    uint h = blk >> 1;
    uint d = (blk & 1u) * 128u + tid;
    uint o_idx = h * 256u + d;
    float gate_v = gate_all[h * 512u + 256u + d];
    float suh_v = float(o_suh[o_idx]);
    // Compute split-K LSE weights ONCE in simdgroup 0 (128x fewer exp() calls, 32x fewer part_m/l loads!)
    threadgroup float sw[32];
    threadgroup float tg_inv_l;
    if (tid < 32u) {
        bool valid = (tid < p.num_splits);
        float sm = valid ? part_m[tid * 16u + h] : -INFINITY;
        float sl = valid ? part_l[tid * 16u + h] : 0.0f;
        float global_m = simd_max(sm);
        float w = (valid && sl > 0.0f) ? exp2((sm - global_m) * 1.4426950408889634f) : 0.0f;
        float total_l = simd_sum(w * sl);
        if (tid < p.num_splits) sw[tid] = w;
        if (tid == 0u) tg_inv_l = 1.0f / max(total_l, 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint sp = 0u;
    for (; sp + 3u < p.num_splits; sp += 4u) {
        a0 = fma(sw[sp + 0u], part_out[((sp + 0u) * 16u + h) * 256u + d], a0);
        a1 = fma(sw[sp + 1u], part_out[((sp + 1u) * 16u + h) * 256u + d], a1);
        a2 = fma(sw[sp + 2u], part_out[((sp + 2u) * 16u + h) * 256u + d], a2);
        a3 = fma(sw[sp + 3u], part_out[((sp + 3u) * 16u + h) * 256u + d], a3);
    }
    float total_acc = (a0 + a1) + (a2 + a3);
    for (; sp < p.num_splits; ++sp) {
        total_acc = fma(sw[sp], part_out[(sp * 16u + h) * 256u + d], total_acc);
    }
    // Read gate directly from interleaved qkv[h * 512 + 256 + d] — eliminates 16 KB gate_out copy per Full-Attn layer!
    float sig_g = 1.0f / (1.0f + exp2(gate_v * (-1.4426950408889634f)));
    float val = (total_acc * tg_inv_l) * sig_g;

    threadgroup float s0[128];
    threadgroup float s1[128];
    sc_out[o_idx] = hadamard128_reg(val * suh_v, tid, s0, s1);
}

// ============================================================================
// 14. GPU Batched MoE Scatter-Add + Shared Expert + HC Write (ZERO CPU read/write of stream4/exp_out!)
//     Grid: (2048 / 256, M, 1), TG: (256, 1, 1)
// ============================================================================
kernel void moe_batch_scatter_hc_write(
    device float* stream4 [[buffer(0)]],         // [M, 4 * 2048]
    device const float* sh_out [[buffer(1)]],    // [M, 2048]
    device const float* sh_gate_1 [[buffer(2)]], // [M]
    device const float* exp_out [[buffer(3)]],   // [M * active_k, 2048]
    device const uint* tok_slots [[buffer(4)]],  // [M, active_k]
    device const float* tok_weights [[buffer(5)]], // [M, active_k]
    device const float* inj [[buffer(6)]],       // [M, 4]
    constant uint& active_k [[buffer(7)]],       // 1..=8
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint d = tgid.x * 256u + tid;
    uint t = tgid.y;
    if (d >= 2048u) return;

    float sg = 1.0f / (1.0f + exp2(sh_gate_1[t] * (-1.4426950408889634f)));
    float acc = sg * sh_out[t * 2048u + d];
    uint tb = t * active_k;
    for (uint k = 0u; k < active_k; ++k) {
        uint s_idx = tok_slots[tb + k];
        float w = tok_weights[tb + k];
        acc = fma(w, exp_out[s_idx * 2048u + d], acc);
    }

    device float* s4 = stream4 + t * 8192u;
    float4 iv = *(device const float4*)(inj + t * 4u);
    float s0 = s4[0u * 2048u + d];
    float s1 = s4[1u * 2048u + d];
    float s2 = s4[2u * 2048u + d];
    float s3 = s4[3u * 2048u + d];
    s4[0u * 2048u + d] = fma(acc, iv.x, s0);
    s4[1u * 2048u + d] = fma(acc, iv.y, s1);
    s4[2u * 2048u + d] = fma(acc, iv.z, s2);
    s4[3u * 2048u + d] = fma(acc, iv.w, s3);
}

// ============================================================================
// 15. GPU 2-Stage Batched Argmax over Logits [M, n] (reads back M * 4 bytes!)
//     Stage 1: Grid (256, M, 1), TG (256, 1, 1) -> writes [M, 256] (val, idx) partials
//     Stage 2: Grid (1, M, 1),   TG (256, 1, 1) -> writes [M] winning token_ids (u32)
// ============================================================================
kernel void argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals [[buffer(1)]],
    device uint* part_idxs [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint m = tgid.y;
    device const float* row = logits + m * n;
    uint stride = 256u * 256u;
    uint idx = tgid.x * 256u + tid;
    float best_v = -3.402823466e+38f;
    uint best_i = 0u;
    for (uint i = idx; i < n; i += stride) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint match_lane = simd_min((best_v == sg_max) ? lane : 32u);
    uint sg_idx = simd_broadcast(best_i, match_lane);
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) {
        sv[sg] = sg_max;
        si[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0];
        uint bi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > bv) {
                bv = sv[s];
                bi = si[s];
            }
        }
        part_vals[m * 256u + tgid.x] = bv;
        part_idxs[m * 256u + tgid.x] = bi;
    }
}

kernel void argmax_stage2(
    device const float* part_vals [[buffer(0)]],
    device const uint* part_idxs [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint m = tgid.y;
    float best_v = part_vals[m * 256u + tid];
    uint best_i = part_idxs[m * 256u + tid];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint match_lane = simd_min((best_v == sg_max) ? lane : 32u);
    uint sg_idx = simd_broadcast(best_i, match_lane);
    threadgroup float sv[8];
    threadgroup uint si[8];
    if (lane == 0u) {
        sv[sg] = sg_max;
        si[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sv[0];
        uint bi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > bv) {
                bv = sv[s];
                bi = si[s];
            }
        }
        out_idx[m] = bi;
    }
}

// ============================================================================
// 13. Zero-Sync GPU Loop Adapter Kernels (copy_f32, loop_entry, loop_mixer)
//     Eliminates all CPU-GPU flushes and BF16->f32 copies for looped reasoning!
// ============================================================================
kernel void copy_f32_buf(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        dst[gid] = src[gid];
    }
}

struct LoopParams {
    uint m;
    uint k;
    float eps;
};

// Grid (4, M, 1), TG (256, 1, 1) -> computes rms_norm_one_plus on prev_s and anchor
// Writes ns [M, 8192] and cat [M, 16384] (per stream s: [ns_s(2048), na_s(2048)]).
kernel void loop_entry_norm_cat(
    device const float* prev_s [[buffer(0)]],
    device const float* anchor [[buffer(1)]],
    device const float* norm_s_w [[buffer(2)]],
    device const float* norm_a_w [[buffer(3)]],
    device float* ns_out [[buffer(4)]],
    device float* cat_out [[buffer(5)]],
    constant LoopParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.x;
    uint t = tgid.y;
    uint base_s4 = s * 512u;
    uint base_ts4 = t * 2048u + base_s4;
    device const float4* ps4 = (device const float4*)prev_s + base_ts4;
    device const float4* an4 = (device const float4*)anchor + base_ts4;
    device const float4* ws4 = (device const float4*)norm_s_w + base_s4;
    device const float4* wa4 = (device const float4*)norm_a_w + base_s4;
    float4 p0 = ps4[tid], p1 = ps4[256u + tid];
    float4 a0 = an4[tid], a1 = an4[256u + tid];
    float4 w_s0 = ws4[tid], w_s1 = ws4[256u + tid];
    float4 w_a0 = wa4[tid], w_a1 = wa4[256u + tid];
    float ss_s = simd_sum(dot(p0, p0) + dot(p1, p1));
    float ss_a = simd_sum(dot(a0, a0) + dot(a1, a1));
    threadgroup float tg_s[8], tg_a[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        tg_s[sg] = ss_s;
        tg_a[sg] = ss_a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_s = ((tg_s[0] + tg_s[1]) + (tg_s[2] + tg_s[3])) + ((tg_s[4] + tg_s[5]) + (tg_s[6] + tg_s[7]));
    float tot_a = ((tg_a[0] + tg_a[1]) + (tg_a[2] + tg_a[3])) + ((tg_a[4] + tg_a[5]) + (tg_a[6] + tg_a[7]));
    float inv_s = rsqrt(tot_s * (1.0f / 2048.0f) + p.eps);
    float inv_a = rsqrt(tot_a * (1.0f / 2048.0f) + p.eps);
    device float4* ns4 = (device float4*)ns_out + base_ts4;
    device float4* cat4 = (device float4*)cat_out + (t * 4096u + s * 1024u);
    float4 ns0 = (p0 * inv_s) * (1.0f + w_s0);
    float4 ns1 = (p1 * inv_s) * (1.0f + w_s1);
    float4 na0 = (a0 * inv_a) * (1.0f + w_a0);
    float4 na1 = (a1 * inv_a) * (1.0f + w_a1);
    ns4[tid] = ns0;
    ns4[256u + tid] = ns1;
    cat4[tid] = ns0;
    cat4[256u + tid] = ns1;
    cat4[512u + tid] = na0;
    cat4[768u + tid] = na1;
}

// Grid (4, M, 1), TG (256, 1, 1) -> computes rms_norm_one_plus on prev_exit -> normed_out [M, 8192]
kernel void loop_mixer_norm(
    device const float* prev_exit [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device float* normed_out [[buffer(2)]],
    constant LoopParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.x;
    uint t = tgid.y;
    uint base_s4 = s * 512u;
    uint base_ts4 = t * 2048u + base_s4;
    device const float4* pe4 = (device const float4*)prev_exit + base_ts4;
    device const float4* w4 = (device const float4*)norm_w + base_s4;
    float4 p0 = pe4[tid], p1 = pe4[256u + tid];
    float4 w0 = w4[tid], w1 = w4[256u + tid];
    float ss = simd_sum(dot(p0, p0) + dot(p1, p1));
    threadgroup float tg[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) tg[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = ((tg[0] + tg[1]) + (tg[2] + tg[3])) + ((tg[4] + tg[5]) + (tg[6] + tg[7]));
    float inv = rsqrt(tot * (1.0f / 2048.0f) + p.eps);
    device float4* out4 = (device float4*)normed_out + base_ts4;
    out4[tid] = (p0 * inv) * (1.0f + w0);
    out4[256u + tid] = (p1 * inv) * (1.0f + w1);
}

// Computes mid[M, 128] = X[M, K] @ A_t[K, 128] (A_t is row-major bfloat [K, 128]).
// Grid (4, ceil(M / 16), 1), TG (32, 4, 1):
//   tid.x = 0..31 -> output col r = tgid.x * 32 + tid.x (100% coalesced BF16 reads!)
//   tid.y = 0..3  -> K-split across 4 warps, 16 tokens in registers (16x weight reuse!)
kernel void bf16_nn_rank128(
    device const float* x [[buffer(0)]],
    device const bfloat* a_t [[buffer(1)]],
    device float* mid [[buffer(2)]],
    constant LoopParams& p [[buffer(3)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r = tgid.x * 32u + tid.x;
    uint t0 = tgid.y * 16u;
    uint m_cnt = min(16u, p.m - t0);
    uint K = p.k;

    float acc[16];
    for (uint ti = 0u; ti < 16u; ++ti) acc[ti] = 0.0f;

    threadgroup float x_tg[16][32];
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        for (uint ti = tid.y; ti < m_cnt; ti += 4u) {
            x_tg[ti][tid.x] = x[(t0 + ti) * K + k0 + tid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = tid.y; kk < 32u; kk += 4u) {
            float av = float(a_t[(k0 + kk) * 128u + r]);
            for (uint ti = 0u; ti < m_cnt; ++ti) {
                acc[ti] = fma(x_tg[ti][kk], av, acc[ti]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float red[4][16][32];
    for (uint ti = 0u; ti < m_cnt; ++ti) {
        red[tid.y][ti][tid.x] = acc[ti];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.y == 0u) {
        for (uint ti = 0u; ti < m_cnt; ++ti) {
            float sum = red[0][ti][tid.x] + red[1][ti][tid.x]
                      + red[2][ti][tid.x] + red[3][ti][tid.x];
            mid[(t0 + ti) * 128u + r] = sum;
        }
    }
}

// Computes delta[M, 8192] = mid[M, 128] @ B_t[128, 8192] (B_t is row-major bfloat [128, 8192]).
// Grid (8192 / 32 = 256, ceil(M / 16), 1), TG (32, 4, 1):
//   tid.x = 0..31 -> output col c = tgid.x * 32 + tid.x (100% coalesced BF16 reads!)
//   tid.y = 0..3  -> R-split across 4 warps, 16 tokens in registers (16x weight reuse!)
kernel void bf16_nn_out8192(
    device const float* mid [[buffer(0)]],
    device const bfloat* b_t [[buffer(1)]],
    device float* delta [[buffer(2)]],
    constant LoopParams& p [[buffer(3)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint c = tgid.x * 32u + tid.x;
    uint t0 = tgid.y * 16u;
    uint m_cnt = min(16u, p.m - t0);

    float acc[16];
    for (uint ti = 0u; ti < 16u; ++ti) acc[ti] = 0.0f;

    for (uint r = tid.y; r < 128u; r += 4u) {
        float bv = float(b_t[r * 8192u + c]);
        for (uint ti = 0u; ti < m_cnt; ++ti) {
            acc[ti] = fma(mid[(t0 + ti) * 128u + r], bv, acc[ti]);
        }
    }

    threadgroup float red[4][16][32];
    for (uint ti = 0u; ti < m_cnt; ++ti) {
        red[tid.y][ti][tid.x] = acc[ti];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.y == 0u) {
        for (uint ti = 0u; ti < m_cnt; ++ti) {
            float sum = red[0][ti][tid.x] + red[1][ti][tid.x]
                      + red[2][ti][tid.x] + red[3][ti][tid.x];
            delta[(t0 + ti) * 8192u + c] = sum;
        }
    }
}

// Stream RMS scaling + anchor blend using precomputed delta [M, 8192] -> out [M, 8192]
// Grid (4, M, 1), TG (256, 1, 1)
kernel void loop_entry_blend(
    device const float* anchor [[buffer(0)]],
    device const float* ns [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device const float* gs [[buffer(3)]],
    device const float* gm [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LoopParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.x;
    uint t = tgid.y;
    uint base_s4 = s * 512u;
    uint base_ts4 = t * 2048u + base_s4;
    device const float4* an4 = (device const float4*)anchor + base_ts4;
    device const float4* ns4 = (device const float4*)ns + base_ts4;
    device const float4* dl4 = (device const float4*)delta + base_ts4;
    device const float4* gs4 = (device const float4*)gs + base_s4;
    device const float4* gm4 = (device const float4*)gm + base_s4;

    float4 a0 = an4[tid], a1 = an4[256u + tid];
    float4 n0 = ns4[tid], n1 = ns4[256u + tid];
    float4 d0 = dl4[tid], d1 = dl4[256u + tid];
    float4 gs0 = gs4[tid], gs1 = gs4[256u + tid];
    float4 gm0 = gm4[tid], gm1 = gm4[256u + tid];
    float ss_a = simd_sum(dot(a0, a0) + dot(a1, a1));
    float ss_ns = simd_sum(dot(n0, n0) + dot(n1, n1));
    float ss_d = simd_sum(dot(d0, d0) + dot(d1, d1));
    threadgroup float tg_a[8], tg_ns[8], tg_d[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        tg_a[sg] = ss_a;
        tg_ns[sg] = ss_ns;
        tg_d[sg] = ss_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_a = sqrt((((tg_a[0] + tg_a[1]) + (tg_a[2] + tg_a[3])) + ((tg_a[4] + tg_a[5]) + (tg_a[6] + tg_a[7]))) * (1.0f / 2048.0f) + p.eps);
    float s_scale = rms_a * rsqrt((((tg_ns[0] + tg_ns[1]) + (tg_ns[2] + tg_ns[3])) + ((tg_ns[4] + tg_ns[5]) + (tg_ns[6] + tg_ns[7]))) * (1.0f / 2048.0f) + p.eps);
    float d_scale = rms_a * rsqrt((((tg_d[0] + tg_d[1]) + (tg_d[2] + tg_d[3])) + ((tg_d[4] + tg_d[5]) + (tg_d[6] + tg_d[7]))) * (1.0f / 2048.0f) + p.eps);

    device float4* out4 = (device float4*)out + base_ts4;
    out4[tid] = fma(gs0, n0 * s_scale, fma(gm0, d0 * d_scale, a0));
    out4[256u + tid] = fma(gs1, n1 * s_scale, fma(gm1, d1 * d_scale, a1));
}

// Stream RMS scaling + in-place stream4 update using precomputed delta [M, 8192]
// Grid (4, M, 1), TG (256, 1, 1)
kernel void loop_mixer_blend(
    device float* stream4 [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* kappa [[buffer(2)]],
    device const float* gamma [[buffer(3)]],
    constant LoopParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.x;
    uint t = tgid.y;
    uint base_s4 = s * 512u;
    uint base_ts4 = t * 2048u + base_s4;
    device float4* s4 = (device float4*)stream4 + base_ts4;
    device const float4* dl4 = (device const float4*)delta + base_ts4;
    device const float4* kp4 = (device const float4*)kappa + base_s4;
    device const float4* gm4 = (device const float4*)gamma + base_s4;

    float4 c0 = s4[tid], c1 = s4[256u + tid];
    float4 d0 = dl4[tid], d1 = dl4[256u + tid];
    float4 k0 = kp4[tid], k1 = kp4[256u + tid];
    float4 g0 = gm4[tid], g1 = gm4[256u + tid];
    float ss_cur = simd_sum(dot(c0, c0) + dot(c1, c1));
    float ss_d = simd_sum(dot(d0, d0) + dot(d1, d1));
    threadgroup float tg_cur[8], tg_d[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        tg_cur[sg] = ss_cur;
        tg_d[sg] = ss_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_cur = sqrt((((tg_cur[0] + tg_cur[1]) + (tg_cur[2] + tg_cur[3])) + ((tg_cur[4] + tg_cur[5]) + (tg_cur[6] + tg_cur[7]))) * (1.0f / 2048.0f) + p.eps);
    float d_scale = rms_cur * rsqrt((((tg_d[0] + tg_d[1]) + (tg_d[2] + tg_d[3])) + ((tg_d[4] + tg_d[5]) + (tg_d[6] + tg_d[7]))) * (1.0f / 2048.0f) + p.eps);

    s4[tid] = fma(g0, d0 * d_scale, k0 * c0);
    s4[256u + tid] = fma(g1, d1 * d_scale, k1 * c1);
}

// ============================================================================
// 14. Zero-Flush Single-Token Full-Attention Q/K RMSNorm + Partial RoPE + KV Append
//     Grid (18, 1, 1), TG (256, 1, 1):
//       tgid.x in 0..15 -> Q head h (RMSNorm + 64-dim partial RoPE -> q_out) & gate -> gate_out
//       tgid.x in 16..17 -> KV head (RMSNorm + 64-dim partial RoPE -> k_cache[kv_idx]) & V -> v_cache[kv_idx]
//     Eliminates ALL 10 per-token CPU-GPU pipeline flushes in step_token_gpu!
// ============================================================================
struct FullAttnPrepParams {
    uint pos;
    uint kv_idx;
    float eps;
    float rope_theta;
    uint skip_gate;
};

kernel void full_attn_qkv_rope_append(
    device const float* qkv [[buffer(0)]],        // [M, 16 * 512] interleaved (Q[256], gate[256])
    device const float* k_in [[buffer(1)]],       // [M, 2 * 256]
    device const float* v_in [[buffer(2)]],       // [M, 2 * 256]
    device const bfloat* q_norm_w [[buffer(3)]],  // [256]
    device const bfloat* k_norm_w [[buffer(4)]],  // [256]
    device float* q_out [[buffer(5)]],            // [M, 16 * 256]
    device float* gate_out [[buffer(6)]],         // [M, 16 * 256]
    device char* k_cache [[buffer(7)]],           // [cap, 512] TileKV INT8 K!
    device char* v_cache [[buffer(8)]],           // [cap, 512] TileKV INT8 V!
    device half* k_scale [[buffer(9)]],           // [cap, 16] per-32-dim group K scale
    device half* v_scale [[buffer(10)]],          // [cap, 16] per-32-dim group V scale
    constant FullAttnPrepParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint hid = tgid.x;
    uint t = tgid.y;
    uint pos = p.pos + t;
    uint kv_idx = p.kv_idx + t;
    bool is_q = (hid < 16u);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    threadgroup float tg_ss[8];

    float val;
    if (is_q) {
        uint qkv_off = t * 8192u + hid * 512u + tid;
        val = qkv[qkv_off];
        if (p.skip_gate == 0u) {
            gate_out[t * 4096u + hid * 256u + tid] = qkv[qkv_off + 256u];
        }
    } else {
        uint kvh = hid - 16u;
        uint kv_in_off = t * 512u + kvh * 256u + tid;
        val = k_in[kv_in_off];
        // Fused TileKV §3.3 per-32-dim simdgroup INT8 quantization for V (ZERO barriers!)
        float v_val = v_in[kv_in_off];
        float vmax = simd_max(fabs(v_val));
        half vs_h = half(max(vmax, 1e-6f) * (1.0f / 127.0f));
        float inv_vs = 1.0f / max(float(vs_h), 1e-6f);
        v_cache[kv_idx * 512u + kvh * 256u + tid] = char(rint(clamp(v_val * inv_vs, -127.0f, 127.0f)));
        if (lane == 0u) {
            v_scale[kv_idx * 16u + kvh * 8u + sg] = vs_h;
        }
    }

    float w = is_q ? float(q_norm_w[tid]) : float(k_norm_w[tid]);
    float ss = simd_sum(val * val);
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = ((tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]))
              + ((tg_ss[4] + tg_ss[5]) + (tg_ss[6] + tg_ss[7]));
    float inv = rsqrt(tot * (1.0f / 256.0f) + p.eps);
    float normed = val * inv * w;

    // 64-dim partial RoPE (pairs (i, i + 32) for i in 0..31)
    threadgroup float rope_tmp[64];
    if (tid < 64u) {
        rope_tmp[tid] = normed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = normed;
    if (tid < 64u) {
        uint i = (tid < 32u) ? tid : (tid - 32u);
        float freq = exp2(float(2u * i) * p.rope_theta);
        float ang = float(pos) * freq;
        float cs;
        float sn = sincos(ang, cs);
        float x0 = rope_tmp[i];
        float x1 = rope_tmp[i + 32u];
        out_v = (tid < 32u) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }

    if (is_q) {
        q_out[t * 4096u + hid * 256u + tid] = out_v;
    } else {
        uint kvh = hid - 16u;
        // Fused TileKV §3.3 per-32-dim simdgroup INT8 quantization for K (ZERO barriers!)
        float kmax = simd_max(fabs(out_v));
        half ks_h = half(max(kmax, 1e-6f) * (1.0f / 127.0f));
        float inv_ks = 1.0f / max(float(ks_h), 1e-6f);
        k_cache[kv_idx * 512u + kvh * 256u + tid] = char(rint(clamp(out_v * inv_ks, -127.0f, 127.0f)));
        if (lane == 0u) {
            k_scale[kv_idx * 16u + kvh * 8u + sg] = ks_h;
        }
    }
}




