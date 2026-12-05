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

inline uint tc_perm(uint i) {
    uint lane = i >> 3;
    uint sub = i & 7u;
    uint row0 = (lane & 3u) * 2u;
    uint col0 = lane >> 2;
    uint r = row0 + (sub & 1u) + ((sub & 2u) ? 8u : 0u);
    uint c = col0 + ((sub & 4u) ? 8u : 0u);
    return r * 16u + c;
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
// 2. STQ spec1-w15 Streaming MatMul (supports M=1 decode & batched M>1 prefill)
//    Grid: (out_dim / 128, (M + 7) / 8, 1), Threadgroup: (128, 1, 1)
// ============================================================================
struct StqSpec1Params {
    uint in_dim;
    uint out_dim;
    uint n;
    uint M;
    uint mult;
    uint mask;
};

kernel void stq_spec1_matmul(
    device const float* sc [[buffer(0)]],
    device const ushort* trellis [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant StqSpec1Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint m0 = tgid.y * 8u;
    uint m_cnt = min(8u, p.M - m0);
    if (m0 >= p.M) return;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;

    threadgroup float tile[256];
    threadgroup float sc_cache[8][16];

    // Each thread tid in 0..128 owns output column `tid` inside this 128-wide block:
    // tn_rel = tid >> 4 (0..7), c = tid & 15 (0..15)
    uint my_tn_rel = tid >> 4;
    uint my_c = tid & 15u;
    float acc[8];
    for (uint bm = 0u; bm < 8u; ++bm) acc[bm] = 0.0f;

    for (uint tk = 0u; tk < it; ++tk) {
        // Cooperatively load sc for up to 8 rows x 16 cols (128 floats = 1 per thread!)
        uint lm = tid >> 4;
        uint lr = tid & 15u;
        if (lm < m_cnt) {
            sc_cache[lm][lr] = sc[(m0 + lm) * p.in_dim + tk * 16u + lr];
        } else {
            sc_cache[lm][lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Process the 8 output tiles in this 128-wide block.
        // All 128 threads cooperatively unpack & decode 1 tile, then the 16 threads owning that tile accumulate.
        for (uint tn_rel = 0u; tn_rel < 8u; ++tn_rel) {
            uint tn = tn_base + tn_rel;
            device const ushort* words = trellis + ((tk * ot + tn) * p.n);
            ushort cw0, cw1;
            unpack_pair(words, p.n, tid, cw0, cw1);
            float w0 = half_sum_scaled((uint(cw0 & 0x7FFFu) * p.mult) & p.mask);
            float w1 = half_sum_scaled((uint(cw1 & 0x7FFFu) * p.mult) & p.mask);
            tile[tc_perm(tid * 2u)] = w0;
            tile[tc_perm(tid * 2u + 1u)] = w1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (my_tn_rel == tn_rel) {
                for (uint r = 0u; r < 16u; ++r) {
                    float tv = tile[r * 16u + my_c];
                    for (uint bm = 0u; bm < m_cnt; ++bm) {
                        acc[bm] = fma(sc_cache[bm][r], tv, acc[bm]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Output post-rotation H128 + svh scale for each row in the batch
    float sv = float(svh[ob * 128u + tid]);
    threadgroup float y_blk[128];
    for (uint bm = 0u; bm < m_cnt; ++bm) {
        y_blk[tid] = acc[bm];
        hadamard128_tg(y_blk, tid);
        y[(m0 + bm) * p.out_dim + ob * 128u + tid] = y_blk[tid] * sv;
    }
}

// ============================================================================
// 3. STQ pair1-w16-v1 Streaming MatMul (for Switch-MoE Experts)
//    Grid: (out_dim / 128, (M + 7) / 8, 1), Threadgroup: (128, 1, 1)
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
};

kernel void stq_pair1_matmul(
    device const float* sc [[buffer(0)]],
    device const ushort* trellis [[buffer(1)]],
    device const half* svh [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant StqPair1Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint ob = tgid.x;
    uint m0 = tgid.y * 8u;
    uint m_cnt = min(8u, p.M - m0);
    if (m0 >= p.M) return;

    uint it = p.in_dim >> 4;
    uint ot = p.out_dim >> 4;
    uint tn_base = ob * 8u;

    threadgroup float tile[256];
    threadgroup float sc_cache[8][16];

    uint my_tn_rel = tid >> 4;
    uint my_c = tid & 15u;
    float acc[8];
    for (uint bm = 0u; bm < 8u; ++bm) acc[bm] = 0.0f;

    for (uint tk = 0u; tk < it; ++tk) {
        uint lm = tid >> 4;
        uint lr = tid & 15u;
        if (lm < m_cnt) {
            sc_cache[lm][lr] = sc[(m0 + lm) * p.in_dim + tk * 16u + lr];
        } else {
            sc_cache[lm][lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tn_rel = 0u; tn_rel < 8u; ++tn_rel) {
            uint tn = tn_base + tn_rel;
            device const ushort* words = trellis + ((tk * ot + tn) * p.n);
            ushort cw0, cw1;
            unpack_pair(words, p.n, tid, cw0, cw1);
            uint prod = uint(cw1) * p.mult;
            uint rot_prod = (prod << p.rot) | (prod >> (32u - p.rot));
            float w0 = half_sum_scaled(prod & p.mask0);
            float w1 = half_sum_scaled(rot_prod & p.mask1);
            tile[tc_perm(tid * 2u)] = w0;
            tile[tc_perm(tid * 2u + 1u)] = w1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (my_tn_rel == tn_rel) {
                for (uint r = 0u; r < 16u; ++r) {
                    float tv = tile[r * 16u + my_c];
                    for (uint bm = 0u; bm < m_cnt; ++bm) {
                        acc[bm] = fma(sc_cache[bm][r], tv, acc[bm]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float sv = float(svh[ob * 128u + tid]);
    threadgroup float y_blk[128];
    for (uint bm = 0u; bm < m_cnt; ++bm) {
        y_blk[tid] = acc[bm];
        hadamard128_tg(y_blk, tid);
        y[(m0 + bm) * p.out_dim + ob * 128u + tid] = y_blk[tid] * sv;
    }
}

// ============================================================================
// 4. MLX 8-bit Affine MatMul (group_size = 64, BF16 scales/biases)
//    y[m, r] = sum_k x[m, k] * W[r, k]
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
// 6. Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i]
//    Grid: ((N + 255) / 256, 1, 1), Threadgroup: (256, 1, 1)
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

// ============================================================================
// 7. Gated-DeltaNet Single-Token Recurrence (32 V-heads in parallel on GPU!)
//    Grid: (32, 1, 1), Threadgroup: (128, 1, 1)
// ============================================================================
struct GdnParams {
    float rms_eps;
};

kernel void gdn_recurrence_step(
    device const float* qkv_raw [[buffer(0)]],   // [8192]
    device const float* z [[buffer(1)]],         // [4096]
    device const float* a_in [[buffer(2)]],      // [32]
    device const float* b_in [[buffer(3)]],      // [32]
    device const ushort* conv_w [[buffer(4)]],   // [8192, 4] BF16
    device const ushort* a_log [[buffer(5)]],    // [32] BF16
    device const ushort* dt_bias [[buffer(6)]],  // [32] BF16
    device const ushort* norm_w [[buffer(7)]],   // [128] BF16
    device float* conv_buf [[buffer(8)]],        // [4, 8192] ring (0..3)
    device float* state_s [[buffer(9)]],         // [32, 128, 128]
    device float* y_out [[buffer(10)]],          // [4096]
    constant GdnParams& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],    // 0..127 (dv row / dim d)
    uint3 tgid [[threadgroup_position_in_grid]]  // tgid.x = vh (0..31)
) {
    uint vh = tgid.x;
    uint kh = vh >> 1; // 32 V-heads, 16 K-heads
    uint d = tid;

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float v_sh[128];
    threadgroup float y_sh[128];
    threadgroup float reduce_buf[128];

    // 1. Conv1d + SiLU for Q(kh), K(kh), V(vh)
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

    // L2 norm of Q and K
    reduce_buf[d] = qv * qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (d < s) reduce_buf[d] += reduce_buf[d + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float q_inv = rsqrt(reduce_buf[0] + p.rms_eps) * 0.08838834764831845f; // * 1/sqrt(128)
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

    // Decay & beta for this V-head
    float apd = a_in[vh] + bf16_to_f32(dt_bias[vh]);
    float sp = log(1.0f + exp(apd));
    float decay = exp(-exp(bf16_to_f32(a_log[vh])) * sp);
    float beta = 1.0f / (1.0f + exp(-b_in[vh]));

    // State update for row d of S[vh, 128, 128]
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

    // Per-head RMSNorm + sigmoid(z) gate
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
