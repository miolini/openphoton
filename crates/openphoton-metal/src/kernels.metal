#include <metal_stdlib>
using namespace metal;

constant float HAD_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float half_sum_scaled(uint halves) {
    half lo = as_type<half>(ushort(halves & 0xFFFFu));
    half hi = as_type<half>(ushort(halves >> 16));
    half s = lo + hi;
    return float(s * half(4096.0h));
}

inline uint word_u32(device const ushort* words, uint index) {
    return uint(words[index * 2u]) | (uint(words[index * 2u + 1u]) << 16);
}

inline void unpack_pair(device const ushort* words, uint n, uint tid, thread ushort& cw0, thread ushort& cw1) {
    uint word_count = n >> 1;
    uint total = 16u * n;
    uint e0 = ((tid * 2u + 1u) * n) >> 4;
    uint e1 = ((tid * 2u + 2u) * n) >> 4;
    uint bit0 = e0 + total - 16u;
    uint bit2 = e1 + total;
    uint index0 = bit0 >> 5;
    uint index1 = (bit2 - 1u) >> 5;
    uint shift = (index1 + 1u) * 32u - bit2;
    ulong merged = (ulong(word_u32(words, index0 % word_count)) << 32)
                 | ulong(word_u32(words, index1 % word_count));
    uint funnel = uint(merged >> shift);
    uint fresh = e1 - e0;
    cw0 = ushort((funnel >> fresh) & 0xFFFFu);
    cw1 = ushort(funnel & 0xFFFFu);
}

inline void hadamard128_tg(threadgroup float* v, uint tid) {
    for (uint step = 1u; step < 128u; step <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint partner = tid ^ step;
        float a = v[tid];
        float b = v[partner];
        float res = (tid < partner) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v[tid] = res;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v[tid] *= HAD_SCALE;
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup float s[128];
    s[tid] = x[m * p.in_dim + idx] * float(suh[idx]);
    hadamard128_tg(s, tid);
    sc[m * p.in_dim + idx] = s[tid];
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
    uint r_slot = ((lane & 3u) << 1) | ((sub0 >> 1) & 1u); // unique 0..7 per column c

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    device const float* sc_m = sc + m * p.in_dim;

    for (uint tk = tk0; tk < tk1; ++tk) {
        float s0 = sc_m[tk * 16u + r0];
        float s1 = sc_m[tk * 16u + r0 + 1u];
        uint base_tile = (tk * ot + tn_base) * p.n;
        ushort cw0, cw1;
        float w0, w1;

        unpack_pair(trellis + base_tile + 0u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc0 = fma(s0, w0, fma(s1, w1, acc0));

        unpack_pair(trellis + base_tile + 1u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc1 = fma(s0, w0, fma(s1, w1, acc1));

        unpack_pair(trellis + base_tile + 2u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc2 = fma(s0, w0, fma(s1, w1, acc2));

        unpack_pair(trellis + base_tile + 3u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc3 = fma(s0, w0, fma(s1, w1, acc3));

        unpack_pair(trellis + base_tile + 4u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc4 = fma(s0, w0, fma(s1, w1, acc4));

        unpack_pair(trellis + base_tile + 5u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc5 = fma(s0, w0, fma(s1, w1, acc5));

        unpack_pair(trellis + base_tile + 6u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc6 = fma(s0, w0, fma(s1, w1, acc6));

        unpack_pair(trellis + base_tile + 7u * p.n, p.n, tid, cw0, cw1);
        w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
        w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
        acc7 = fma(s0, w0, fma(s1, w1, acc7));
    }

    // Single reduction barrier for all 8 tiles (4 KB threadgroup memory)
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
        threadgroup float y_blk[128];
        y_blk[tid] = sum;
        hadamard128_tg(y_blk, tid);
        out_buf[m * p.out_dim + ob * 128u + tid] = y_blk[tid] * float(svh[ob * 128u + tid]);
    } else {
        out_buf[(m * p.ksplit + ks) * p.out_dim + ob * 128u + tid] = sum;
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

    for (uint tk = tk0; tk < tk1; ++tk) {
        float s0 = sc_m[tk * 16u + r0];
        float s1 = sc_m[tk * 16u + r0 + 1u];
        uint base_tile = (tk * ot + tn_base) * p.n;
        ushort cw0, cw1;
        uint prod, rot_prod;
        float w0, w1;

        #define PAIR1_TILE(IDX, ACC) \
            unpack_pair(trellis + base_tile + (IDX) * p.n, p.n, tid, cw0, cw1); \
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
        threadgroup float y_blk[128];
        y_blk[tid] = sum;
        hadamard128_tg(y_blk, tid);
        out_buf[m * p.out_dim + ob * 128u + tid] = y_blk[tid] * float(svh[ob * 128u + tid]);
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
    threadgroup float y_blk[128];
    y_blk[tid] = sum;
    hadamard128_tg(y_blk, tid);
    y[m * p.out_dim + col] = y_blk[tid] * float(svh[col]);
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
    uint m = tgid.y;
    if (r >= p.out_dim || m >= p.M) return;

    uint words_per_row = p.in_dim >> 2;
    uint groups_per_row = p.in_dim >> 6;
    device const uint* w_row = w_u32 + r * words_per_row;
    device const ushort* s_row = scales_bf16 + r * groups_per_row;
    device const ushort* b_row = biases_bf16 + r * groups_per_row;
    device const float* x_row = x + m * p.in_dim;

    float acc = 0.0f;
    for (uint g = lane; g < groups_per_row; g += 32u) {
        float scale = bf16_to_f32(s_row[g]);
        float bias = bf16_to_f32(b_row[g]);
        float sum_wx = 0.0f;
        float sum_x = 0.0f;
        for (uint wi = 0u; wi < 16u; ++wi) {
            uint word = w_row[g * 16u + wi];
            uint base = g * 64u + wi * 4u;
            float x0 = x_row[base];
            float x1 = x_row[base + 1u];
            float x2 = x_row[base + 2u];
            float x3 = x_row[base + 3u];
            sum_wx = fma(float(word & 0xFFu), x0, sum_wx);
            sum_wx = fma(float((word >> 8) & 0xFFu), x1, sum_wx);
            sum_wx = fma(float((word >> 16) & 0xFFu), x2, sum_wx);
            sum_wx = fma(float((word >> 24) & 0xFFu), x3, sum_wx);
            sum_x += x0 + x1 + x2 + x3;
        }
        acc += sum_wx * scale + sum_x * bias;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[m * p.out_dim + r] = acc * p.out_scale;
    }
}

// ============================================================================
// 5. BF16 Linear MatMul: y[m, r] = sum_k x[m, k] * W[r, k] * out_scale
//    Grid: (out_dim, M, 1), Threadgroup: (32, 1, 1)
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
    uint m = tgid.y;
    if (r >= p.out_dim || m >= p.M) return;

    device const ushort* w_row = w_bf16 + r * p.in_dim;
    device const float* x_row = x + m * p.in_dim;
    float acc = 0.0f;
    for (uint k = lane; k < p.in_dim; k += 32u) {
        acc = fma(x_row[k], bf16_to_f32(w_row[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[m * p.out_dim + r] = acc * p.out_scale;
    }
}

// ============================================================================
// 6. Elementwise SwiGLU & In-Place SiLU
// ============================================================================
kernel void swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    float g = gate[gid];
    float sg = g / (1.0f + exp(-g));
    out[gid] = sg * up[gid];
}

kernel void silu_inplace_f32(
    device float* x [[buffer(0)]],
    constant uint& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    float v = x[gid];
    x[gid] = v / (1.0f + exp(-v));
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
    threadgroup float y_sh[128];
    threadgroup float reduce_buf[128];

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

    reduce_buf[d] = qv * qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (d < s) reduce_buf[d] += reduce_buf[d + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float q_inv = rsqrt(reduce_buf[0] + p.rms_eps) * 0.08838834764831845f;
    q_sh[d] = qv * q_inv;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    reduce_buf[d] = kv * kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (d < s) reduce_buf[d] += reduce_buf[d + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float k_inv = rsqrt(reduce_buf[0] + p.rms_eps);
    k_sh[d] = kv * k_inv;
    v_sh[d] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float apd = a_in[vh] + bf16_to_f32(dt_bias[vh]);
    float sp = log(1.0f + exp(apd));
    float decay = exp(-exp(bf16_to_f32(a_log[vh])) * sp);
    float beta = 1.0f / (1.0f + exp(-b_in[vh]));

    device float* s_row = state_s + (vh * 128u + d) * 128u;
    float sk = 0.0f;
    for (uint c = 0u; c < 128u; ++c) {
        float sv = s_row[c] * decay;
        s_row[c] = sv;
        sk = fma(sv, k_sh[c], sk);
    }
    float delta = beta * (v_sh[d] - sk);
    float yv = 0.0f;
    for (uint c = 0u; c < 128u; ++c) {
        float sv = fma(delta, k_sh[c], s_row[c]);
        s_row[c] = sv;
        yv = fma(sv, q_sh[c], yv);
    }

    y_sh[d] = yv;
    reduce_buf[d] = yv * yv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (d < s) reduce_buf[d] += reduce_buf[d + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float y_inv = rsqrt(reduce_buf[0] / 128.0f + p.rms_eps);
    float yn = y_sh[d] * y_inv * bf16_to_f32(norm_w[d]);
    float zg = 1.0f / (1.0f + exp(-z[vh * 128u + d]));
    y_out[vh * 128u + d] = yn * zg;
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
    uint tid [[thread_index_in_threadgroup]],    // 0..255
    uint3 tgid [[threadgroup_position_in_grid]]  // tgid.x = stream s (0..3)
) {
    uint s = tgid.x;
    uint off = s * 2048u;
    float sumsq = 0.0f;
    for (uint j = tid; j < 2048u; j += 256u) {
        float v = stream4[off + j];
        sumsq = fma(v, v, sumsq);
    }
    threadgroup float red[256];
    red[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 128u; k > 0u; k >>= 1) {
        if (tid < k) red[tid] += red[tid + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(red[0] / 2048.0f + eps);
    for (uint j = tid; j < 2048u; j += 256u) {
        normed[off + j] = stream4[off + j] * inv * bf16_to_f32(norm_w[off + j]);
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
kernel void router_topk8_softmax(
    device const float* logits [[buffer(0)]],    // [256]
    device uint* top_ids [[buffer(1)]],          // [8]
    device float* top_weights [[buffer(2)]],     // [8]
    uint tid [[thread_index_in_threadgroup]]     // 0..255
) {
    threadgroup float vals[256];
    vals[tid] = logits[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_v = vals[0];
        for (uint i = 1u; i < 256u; ++i) max_v = max(max_v, vals[i]);
        float sum_e = 0.0f;
        for (uint i = 0u; i < 256u; ++i) {
            vals[i] = exp(vals[i] - max_v);
            sum_e += vals[i];
        }
        float inv_s = 1.0f / sum_e;
        for (uint i = 0u; i < 256u; ++i) vals[i] *= inv_s;

        float top_sum = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint best_i = 0u;
            float best_v = -1.0f;
            for (uint i = 0u; i < 256u; ++i) {
                if (vals[i] > best_v) {
                    best_v = vals[i];
                    best_i = i;
                }
            }
            top_ids[k] = best_i;
            top_weights[k] = best_v;
            top_sum += best_v;
            vals[best_i] = -2.0f;
        }
        float inv_top = 1.0f / max(top_sum, 1e-9f);
        for (uint k = 0u; k < 8u; ++k) top_weights[k] *= inv_top;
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
    threadgroup float s[128];
    s[tid] = x_ptr[idx] * float(suh[idx]);
    hadamard128_tg(s, tid);
    exp_sc[slot * p.in_dim + idx] = s[tid];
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

    for (uint tk = tk0; tk < tk1; ++tk) {
        float s0 = sc_m[tk * 16u + r0];
        float s1 = sc_m[tk * 16u + r0 + 1u];
        uint base_tile = (tk * ot + tn_base) * n;
        ushort cw0, cw1;
        uint prod, rot_prod;
        float w0, w1;

        #define MOE_TILE(IDX, ACC) \
            unpack_pair(trellis + base_tile + (IDX) * n, n, tid, cw0, cw1); \
            prod = uint(cw1) * mult; \
            rot_prod = (prod << rot) | (prod >> (32u - rot)); \
            w0 = half_sum_scaled(prod & mask0); \
            w1 = half_sum_scaled(rot_prod & mask1); \
            ACC = fma(s0, w0, fma(s1, w1, ACC));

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

    threadgroup float red[8][128];
    uint slot_idx = c * 8u + r_slot;
    red[0][slot_idx] = acc0;
    red[1][slot_idx] = acc1;
    red[2][slot_idx] = acc2;
    red[3][slot_idx] = acc3;
    red[4][slot_idx] = acc4;
    red[5][slot_idx] = acc5;
    red[6][slot_idx] = acc6;
    red[7][slot_idx] = acc7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_tn = tid >> 4;
    uint my_c = tid & 15u;
    float sum = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum += red[my_tn][my_c * 8u + k];

    partials[(slot * p.ksplit + ks) * p.out_dim + ob * 128u + tid] = sum;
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
    float sum = 0.0f;
    for (uint ks = 0u; ks < p.ksplit; ++ks) {
        sum += partials[(slot * p.ksplit + ks) * p.out_dim + col];
    }
    threadgroup float y_blk[128];
    y_blk[tid] = sum;
    hadamard128_tg(y_blk, tid);
    y_out[slot * p.out_dim + col] = y_blk[tid] * float(svh[col]);
}

// Weighted accumulation of shared expert + 8 routed experts + hc_write directly into stream4!
// Grid: (2048 / 256, 1, 1), TG: (256, 1, 1)
kernel void moe8_accum_and_hc_write(
    device float* stream4 [[buffer(0)]],          // [4 * 2048]
    device const float* sh_out [[buffer(1)]],     // [2048]
    device const float* sh_gate_1 [[buffer(2)]],  // [1]
    device const float* exp_out [[buffer(3)]],    // [8 * 2048]
    device const float* top_weights [[buffer(4)]],// [8]
    device const float* inj [[buffer(5)]],        // [4]
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 2048u) return;
    float sg = 1.0f / (1.0f + exp(-sh_gate_1[0]));
    float acc = sg * sh_out[gid];
    for (uint s = 0u; s < 8u; ++s) {
        acc = fma(top_weights[s], exp_out[s * 2048u + gid], acc);
    }
    stream4[0u * 2048u + gid] = fma(acc, inj[0], stream4[0u * 2048u + gid]);
    stream4[1u * 2048u + gid] = fma(acc, inj[1], stream4[1u * 2048u + gid]);
    stream4[2u * 2048u + gid] = fma(acc, inj[2], stream4[2u * 2048u + gid]);
    stream4[3u * 2048u + gid] = fma(acc, inj[3], stream4[3u * 2048u + gid]);
}

