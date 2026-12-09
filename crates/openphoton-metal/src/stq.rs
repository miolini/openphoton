//! Pure-Rust STQ (Sushi Trellis Quant) & MLX-Affine 8-bit dequantizer and streaming matvec.
//!
//! Bit-exact Rust reimplementation of the MIT-licensed `spec1-w15` and `pair1-w16-v1`
//! trellis codecs, 128-point Walsh-Hadamard transform (`H128`), and `suh`/`svh` scaling
//! used by `Qwen4-35B-A3B-Sushi-STQ-3bpw`.

use half::{bf16, f16};
use rayon::prelude::*;

pub const TILE: usize = 16;
pub const TILE_VALUES: usize = TILE * TILE;
pub const HAD_DIM: usize = 128;
pub const HAD_SCALE: f32 = 0.088_388_35; // 1 / sqrt(128)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StqCodebook {
    Spec1W15,
    Pair1W16,
}

#[derive(Debug, Clone, Copy)]
struct PairRow {
    mult: u32,
    rot: u32,
    mask0: u32,
    mask1: u32,
}

/// Exact `spec1-w15` (digest `37f72431`) hash-mask pairs for even rates `n = 16, 18, ..., 128`.
const SPEC1_W15_ROWS: [(u32, u32); 57] = [
    (0x84d1_cf89, 0x8fe0_8947), // n16
    (0x84c1_cf49, 0x8fe4_8a47), // n18
    (0x84d1_cfe9, 0x8fe0_8a47), // n20
    (0x84d1_cfc9, 0x8ff0_8b67), // n22
    (0x84c1_cf49, 0x8fe0_8b47), // n24
    (0x84c1_cf99, 0x8fa0_8b66), // n26
    (0x862c_1d37, 0x8ff2_8c50), // n28
    (0x8464_1fb7, 0x8fa0_8c40), // n30
    (0x846c_1fa7, 0x8fe0_8c80), // n32
    (0x844c_1fd7, 0x8ffe_8c98), // n34
    (0x846c_1fa7, 0x8ffe_8d10), // n36
    (0x845c_1f77, 0x8ffa_8e10), // n38
    (0x843c_1fa7, 0x8ffe_8e40), // n40
    (0x843c_1fa7, 0x8ffe_8e40), // n42
    (0x842c_1fc7, 0x8fff_8f00), // n44
    (0x843c_1fb7, 0x8ffe_8f10), // n46
    (0x8418_1fb5, 0x8fe0_8f80), // n48
    (0x8408_1f75, 0x8ffa_8f72), // n50
    (0x8408_1f75, 0x8fd6_8fd0), // n52
    (0x8424_1f27, 0x8ffc_8fc0), // n54
    (0x8408_1f73, 0x8fe0_8f80), // n56
    (0x8408_1f75, 0x8fbe_8ff0), // n58
    (0x3fed_4cef, 0x8fe0_8fe0), // n60
    (0x3fed_4cef, 0x8fc1_8ff2), // n62
    (0x3fed_4cef, 0x8ff0_8ff0), // n64
    (0x3fed_4cef, 0x8fe2_8ff0), // n66
    (0x3fed_4cef, 0x8fe0_8fe0), // n68
    (0x8008_1b7b, 0x8ff0_8fc8), // n70
    (0x8008_1b7b, 0x8ff4_8fc0), // n72
    (0x4000_36cb, 0x8f44_8fff), // n74
    (0x4000_36cb, 0x8fe4_8fff), // n76
    (0x4000_36cb, 0x8f44_8ff9), // n78
    (0x8000_387b, 0x8fe0_8ff7), // n80
    (0x8000_387b, 0x8fc0_8fee), // n82
    (0x8000_3779, 0x8fe8_8ffe), // n84
    (0x8000_3779, 0x8fc8_8ffc), // n86
    (0x8000_3779, 0x8fca_8ffc), // n88
    (0x8000_3779, 0x8fcc_8ffe), // n90
    (0x8000_3879, 0x8ffc_8fef), // n92
    (0x5000_3851, 0x8ff9_8fff), // n94
    (0xd000_3751, 0x8ff9_8fff), // n96
    (0x5000_3851, 0x8ff9_8ff6), // n98
    (0xd000_3931, 0x8ff9_8fff), // n100
    (0xd000_3931, 0x8ff9_8ffa), // n102
    (0xd000_3931, 0x8ff4_8ffa), // n104
    (0x3000_31b1, 0x8ffb_8ffc), // n106
    (0x3000_31b1, 0x8ffa_8ffe), // n108
    (0x3000_31b1, 0x8ffb_8ffc), // n110
    (0xc000_31f1, 0x8ffe_8ffa), // n112
    (0x4000_31f1, 0x8ffe_8ffe), // n114
    (0x4000_31f1, 0x8ffe_8ffe), // n116
    (0x4000_3931, 0x8ffc_8ffc), // n118
    (0x4000_3931, 0x8ffc_8ffc), // n120
    (0x4000_3931, 0x8ff8_8ffe), // n122
    (0x4000_3931, 0x8ff8_8ffc), // n124
    (0x8000_3811, 0x8ffc_8ffc), // n126
    (0x8000_3811, 0x8ffc_8ffc), // n128
];

/// Exact `pair1-w16-v1` (digest `c089b4eb`) pair rows for even rates `n = 24, 26, ..., 64`.
const PAIR1_W16_ROWS: [PairRow; 21] = [
    PairRow {
        mult: 0x58F4_1BF3,
        rot: 3,
        mask0: 0x8ED7_8C13,
        mask1: 0x8EEE_8C03,
    }, // n24
    PairRow {
        mult: 0x58F4_1BF3,
        rot: 3,
        mask0: 0x8ED7_8C13,
        mask1: 0x8EEE_8C03,
    }, // n26
    PairRow {
        mult: 0x7AA2_BE15,
        rot: 3,
        mask0: 0x8ED7_8C13,
        mask1: 0x8ECE_8C03,
    }, // n28
    PairRow {
        mult: 0x7B22_9E11,
        rot: 3,
        mask0: 0x8ED7_8C13,
        mask1: 0x8ECE_8C03,
    }, // n30
    PairRow {
        mult: 0x3B22_BE15,
        rot: 3,
        mask0: 0x8ED7_8C13,
        mask1: 0x8ECE_8C03,
    }, // n32
    PairRow {
        mult: 0x46C6_3E17,
        rot: 19,
        mask0: 0x8F9A_8E6E,
        mask1: 0x8E25_8FFE,
    }, // n34
    PairRow {
        mult: 0x46C6_3E17,
        rot: 19,
        mask0: 0x8F9A_8E6E,
        mask1: 0x8E25_8FFE,
    }, // n36
    PairRow {
        mult: 0x46C6_3E17,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n38
    PairRow {
        mult: 0x46C6_3E17,
        rot: 19,
        mask0: 0x8F9A_8E6E,
        mask1: 0x8E25_8FFE,
    }, // n40
    PairRow {
        mult: 0xF75D_60FF,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n42
    PairRow {
        mult: 0xF75D_60FF,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n44
    PairRow {
        mult: 0xF75D_60FF,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n46
    PairRow {
        mult: 0xF75D_60FF,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n48
    PairRow {
        mult: 0xF75D_60FF,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n50
    PairRow {
        mult: 0xF75D_60FF,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n52
    PairRow {
        mult: 0xF75D_60FF,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FFE,
    }, // n54
    PairRow {
        mult: 0x8243_9F67,
        rot: 19,
        mask0: 0x8E6E_8F9A,
        mask1: 0x8E25_8FAE,
    }, // n56
    PairRow {
        mult: 0xE2C7_FC0D,
        rot: 19,
        mask0: 0x8F40_8FB0,
        mask1: 0x8F91_8F89,
    }, // n58
    PairRow {
        mult: 0xE2C7_FC0D,
        rot: 19,
        mask0: 0x8F40_8FA0,
        mask1: 0x8F11_8FC9,
    }, // n60
    PairRow {
        mult: 0xE2C7_FC0D,
        rot: 19,
        mask0: 0x8F40_8FA0,
        mask1: 0x8F11_8FC9,
    }, // n62
    PairRow {
        mult: 0xE2C7_FC0D,
        rot: 19,
        mask0: 0x8F40_8FA0,
        mask1: 0x8F11_8FC9,
    }, // n64
];

#[inline]
fn half_sum_scaled(halves: u32) -> f32 {
    let lo = f16::from_bits(halves as u16).to_f32();
    let hi = f16::from_bits((halves >> 16) as u16).to_f32();
    let sum = f16::from_f32(lo + hi).to_f32();
    f16::from_f32(sum * 4096.0).to_f32()
}

#[inline]
pub fn spec1_w15_params(n: usize) -> (u32, u32) {
    SPEC1_W15_ROWS[(n - 16) / 2]
}

#[inline]
pub fn pair1_w16_params(n: usize) -> (u32, u32, u32, u32) {
    let p = PAIR1_W16_ROWS[(n - 24) / 2];
    (p.mult, p.rot, p.mask0, p.mask1)
}

#[inline]
pub fn decode_spec1_w15(cw: u16, n: usize) -> f32 {
    let (mult, mask) = SPEC1_W15_ROWS[(n - 16) / 2];
    let masked_cw = (cw & 0x7FFF) as u32; // window = 15 bits
    half_sum_scaled(masked_cw.wrapping_mul(mult) & mask)
}

#[inline]
pub fn decode_pair1_w16(cw: u16, n: usize) -> [f32; 2] {
    let p = PAIR1_W16_ROWS[(n - 24) / 2];
    let prod = (cw as u32).wrapping_mul(p.mult);
    [
        half_sum_scaled(prod & p.mask0),
        half_sum_scaled(prod.rotate_left(p.rot) & p.mask1),
    ]
}

#[inline]
const fn build_tensor_core_perm() -> [usize; TILE_VALUES] {
    let mut out = [0usize; TILE_VALUES];
    let mut thread = 0;
    while thread < 32 {
        let row0 = (thread % 4) * 2;
        let row1 = row0 + 1;
        let row2 = row0 + 8;
        let row3 = row0 + 9;
        let col0 = thread / 4;
        let col1 = col0 + 8;
        let base = thread * 8;
        out[base] = row0 * 16 + col0;
        out[base + 1] = row1 * 16 + col0;
        out[base + 2] = row2 * 16 + col0;
        out[base + 3] = row3 * 16 + col0;
        out[base + 4] = row0 * 16 + col1;
        out[base + 5] = row1 * 16 + col1;
        out[base + 6] = row2 * 16 + col1;
        out[base + 7] = row3 * 16 + col1;
        thread += 1;
    }
    out
}

const TC_PERM: [usize; TILE_VALUES] = build_tensor_core_perm();

#[inline]
fn word_u32(words: &[u16], index: usize) -> u32 {
    (words[index * 2] as u32) | ((words[index * 2 + 1] as u32) << 16)
}

/// Unpacks 256 tail-biting 16-bit codewords from `words` of length `n` (even, 16..=128).
#[inline]
pub fn unpack_tile(words: &[u16], n: usize, out: &mut [u16; TILE_VALUES]) {
    let word_count = n / 2;
    let total = TILE * n;
    for thread in 0..128 {
        let e0 = ((thread * 2 + 1) * n) >> 4;
        let e1 = ((thread * 2 + 2) * n) >> 4;
        let bit0 = e0 + total - 16;
        let bit2 = e1 + total;
        let index0 = bit0 / 32;
        let index1 = (bit2 - 1) / 32;
        let shift = (index1 + 1) * 32 - bit2;
        let merged = ((word_u32(words, index0 % word_count) as u64) << 32)
            | (word_u32(words, index1 % word_count) as u64);
        let funnel = (merged >> shift) as u32;
        let fresh = e1 - e0;
        out[thread * 2] = ((funnel >> fresh) & 0xFFFF) as u16;
        out[thread * 2 + 1] = (funnel & 0xFFFF) as u16;
    }
}

/// Decodes one 16x16 STQ tile into row-major `[16, 16]` f32 values.
#[inline]
pub fn decode_tile(words: &[u16], n: usize, codebook: StqCodebook, out: &mut [f32; TILE_VALUES]) {
    let mut cws = [0u16; TILE_VALUES];
    unpack_tile(words, n, &mut cws);
    match codebook {
        StqCodebook::Spec1W15 => {
            for (i, &cw) in cws.iter().enumerate() {
                out[TC_PERM[i]] = decode_spec1_w15(cw, n);
            }
        }
        StqCodebook::Pair1W16 => {
            for j in 0..(TILE_VALUES / 2) {
                let w = decode_pair1_w16(cws[2 * j + 1], n);
                out[TC_PERM[2 * j]] = w[0];
                out[TC_PERM[2 * j + 1]] = w[1];
            }
        }
    }
}

/// In-place 128-point Fast Walsh-Hadamard Transform scaled by `1 / sqrt(128)`.
#[inline]
pub fn hadamard128(v: &mut [f32]) {
    debug_assert_eq!(v.len(), HAD_DIM);
    let mut step = 1;
    while step < HAD_DIM {
        let mut i = 0;
        while i < HAD_DIM {
            for j in 0..step {
                let a = v[i + j];
                let b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step *= 2;
    }
    for x in v.iter_mut() {
        *x *= HAD_SCALE;
    }
}

/// Streaming matrix-vector product `y = x @ W` directly on compressed STQ trellis weights
/// (`trellis: [in/16, out/16, n]`, `suh: [in]`, `svh: [out]`) with zero dense weight materialization!
/// Uses `rayon` across output tiles for fast multi-core execution.
#[allow(clippy::too_many_arguments)]
pub fn stq_matvec(
    x: &[f32],
    trellis: &[u16],
    suh_f16: &[u16],
    svh_f16: &[u16],
    in_dim: usize,
    out_dim: usize,
    n: usize,
    codebook: StqCodebook,
) -> Vec<f32> {
    assert_eq!(x.len(), in_dim);
    assert_eq!(suh_f16.len(), in_dim);
    assert_eq!(svh_f16.len(), out_dim);
    let it = in_dim / TILE;
    let ot = out_dim / TILE;
    assert_eq!(trellis.len(), it * ot * n);

    // 1. Input pre-rotation: sc = H128(x * suh)
    let mut sc = vec![0.0f32; in_dim];
    for i in 0..in_dim {
        sc[i] = x[i] * f16::from_bits(suh_f16[i]).to_f32();
    }
    for blk in sc.as_chunks_mut::<HAD_DIM>().0 {
        hadamard128(blk);
    }

    // 2. Parallel tile-wise accumulation over output 128-wide blocks (8 output tiles per block)
    let out_blocks = out_dim / HAD_DIM;
    let mut y = vec![0.0f32; out_dim];
    y.par_chunks_exact_mut(HAD_DIM)
        .enumerate()
        .for_each(|(ob, y_blk)| {
            let mut tile = [0.0f32; TILE_VALUES];
            for tn_rel in 0..(HAD_DIM / TILE) {
                let tn = ob * (HAD_DIM / TILE) + tn_rel;
                let y_sub = &mut y_blk[tn_rel * TILE..(tn_rel + 1) * TILE];
                for tk in 0..it {
                    let off = (tk * ot + tn) * n;
                    decode_tile(&trellis[off..off + n], n, codebook, &mut tile);
                    let sc_sub = &sc[tk * TILE..(tk + 1) * TILE];
                    for r in 0..TILE {
                        let sv = sc_sub[r];
                        let t_row = &tile[r * TILE..(r + 1) * TILE];
                        for c in 0..TILE {
                            y_sub[c] += sv * t_row[c];
                        }
                    }
                }
            }
            // 3. Output post-rotation: y = H128(y_blk) * svh
            hadamard128(y_blk);
            let sv_off = ob * HAD_DIM;
            for j in 0..HAD_DIM {
                y_blk[j] *= f16::from_bits(svh_f16[sv_off + j]).to_f32();
            }
        });
    let _ = out_blocks;
    y
}

#[inline]
fn word_u32_bytes(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Zero-copy unpack of 256 tail-biting 16-bit codewords directly from little-endian `u16` bytes.
#[inline]
pub fn unpack_tile_bytes(bytes: &[u8], n: usize, out: &mut [u16; TILE_VALUES]) {
    let word_count = n / 2;
    let total = TILE * n;
    for thread in 0..128 {
        let e0 = ((thread * 2 + 1) * n) >> 4;
        let e1 = ((thread * 2 + 2) * n) >> 4;
        let bit0 = e0 + total - 16;
        let bit2 = e1 + total;
        let index0 = bit0 / 32;
        let index1 = (bit2 - 1) / 32;
        let shift = (index1 + 1) * 32 - bit2;
        let merged = ((word_u32_bytes(bytes, index0 % word_count) as u64) << 32)
            | (word_u32_bytes(bytes, index1 % word_count) as u64);
        let funnel = (merged >> shift) as u32;
        let fresh = e1 - e0;
        out[thread * 2] = ((funnel >> fresh) & 0xFFFF) as u16;
        out[thread * 2 + 1] = (funnel & 0xFFFF) as u16;
    }
}

#[inline]
pub fn decode_tile_bytes(
    bytes: &[u8],
    n: usize,
    codebook: StqCodebook,
    out: &mut [f32; TILE_VALUES],
) {
    let mut cws = [0u16; TILE_VALUES];
    unpack_tile_bytes(bytes, n, &mut cws);
    match codebook {
        StqCodebook::Spec1W15 => {
            for (i, &cw) in cws.iter().enumerate() {
                out[TC_PERM[i]] = decode_spec1_w15(cw, n);
            }
        }
        StqCodebook::Pair1W16 => {
            for j in 0..(TILE_VALUES / 2) {
                let w = decode_pair1_w16(cws[2 * j + 1], n);
                out[TC_PERM[2 * j]] = w[0];
                out[TC_PERM[2 * j + 1]] = w[1];
            }
        }
    }
}

/// Zero-copy streaming matrix-vector product `y = x @ W` directly on safetensors byte slices.
#[allow(clippy::too_many_arguments)]
pub fn stq_matvec_bytes(
    x: &[f32],
    trellis_bytes: &[u8],
    suh_bytes: &[u8],
    svh_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    n: usize,
    codebook: StqCodebook,
) -> Vec<f32> {
    let it = in_dim / TILE;
    let ot = out_dim / TILE;
    let tile_bytes = n * 2;

    let mut sc = vec![0.0f32; in_dim];
    for i in 0..in_dim {
        let su =
            f16::from_bits(u16::from_le_bytes([suh_bytes[i * 2], suh_bytes[i * 2 + 1]])).to_f32();
        sc[i] = x[i] * su;
    }
    for blk in sc.as_chunks_mut::<HAD_DIM>().0 {
        hadamard128(blk);
    }

    let mut y = vec![0.0f32; out_dim];
    y.par_chunks_exact_mut(HAD_DIM)
        .enumerate()
        .for_each(|(ob, y_blk)| {
            let mut tile = [0.0f32; TILE_VALUES];
            for tn_rel in 0..(HAD_DIM / TILE) {
                let tn = ob * (HAD_DIM / TILE) + tn_rel;
                let y_sub = &mut y_blk[tn_rel * TILE..(tn_rel + 1) * TILE];
                for tk in 0..it {
                    let off = (tk * ot + tn) * tile_bytes;
                    decode_tile_bytes(
                        &trellis_bytes[off..off + tile_bytes],
                        n,
                        codebook,
                        &mut tile,
                    );
                    let sc_sub = &sc[tk * TILE..(tk + 1) * TILE];
                    for r in 0..TILE {
                        let sv = sc_sub[r];
                        let t_row = &tile[r * TILE..(r + 1) * TILE];
                        for c in 0..TILE {
                            y_sub[c] += sv * t_row[c];
                        }
                    }
                }
            }
            hadamard128(y_blk);
            let sv_off = ob * HAD_DIM;
            for (j, y_val) in y_blk.iter_mut().enumerate().take(HAD_DIM) {
                let b_idx = (sv_off + j) * 2;
                let sv =
                    f16::from_bits(u16::from_le_bytes([svh_bytes[b_idx], svh_bytes[b_idx + 1]]))
                        .to_f32();
                *y_val *= sv;
            }
        });
    y
}

/// Decodes an entire STQ matrix into dense `[in_dim, out_dim]` f32 (for testing & small projections).
pub fn stq_decode_dense(
    trellis: &[u16],
    suh_f16: &[u16],
    svh_f16: &[u16],
    in_dim: usize,
    out_dim: usize,
    n: usize,
    codebook: StqCodebook,
) -> Vec<f32> {
    let it = in_dim / TILE;
    let ot = out_dim / TILE;
    let mut dst = vec![0.0f32; in_dim * out_dim];
    let mut tile = [0.0f32; TILE_VALUES];
    for tk in 0..it {
        for tn in 0..ot {
            let off = (tk * ot + tn) * n;
            decode_tile(&trellis[off..off + n], n, codebook, &mut tile);
            for r in 0..TILE {
                for c in 0..TILE {
                    dst[(tk * TILE + r) * out_dim + tn * TILE + c] = tile[r * TILE + c];
                }
            }
        }
    }
    let mut col = [0.0f32; HAD_DIM];
    for b in (0..in_dim).step_by(HAD_DIM) {
        for j in 0..out_dim {
            for i in 0..HAD_DIM {
                col[i] = dst[(b + i) * out_dim + j];
            }
            hadamard128(&mut col);
            for i in 0..HAD_DIM {
                dst[(b + i) * out_dim + j] = col[i];
            }
        }
    }
    for i in 0..in_dim {
        let row = &mut dst[i * out_dim..(i + 1) * out_dim];
        for blk in row.as_chunks_mut::<HAD_DIM>().0 {
            hadamard128(blk);
        }
        let su = f16::from_bits(suh_f16[i]).to_f32();
        for (v, &sv) in row.iter_mut().zip(svh_f16.iter()) {
            *v *= su * f16::from_bits(sv).to_f32();
        }
    }
    dst
}

/// Decodes a requested subset of output columns `out_ids` (`0 <= id < out_dim`) directly from
/// safetensors byte slices into a compact `[out_ids.len(), in_dim]` f32 matrix (row `k` is the
/// exact weight vector `W[:, out_ids[k]]` so `dot(x, row_k) == stq_matvec_bytes(x)[out_ids[k]]`).
///
/// Only the distinct `HAD_DIM`-sized output blocks containing `out_ids` are decoded, in parallel.
#[allow(clippy::too_many_arguments)]
pub fn stq_decode_out_rows_bytes(
    out_ids: &[u32],
    trellis_bytes: &[u8],
    suh_bytes: &[u8],
    svh_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    n: usize,
    codebook: StqCodebook,
) -> Vec<f32> {
    if out_ids.is_empty() {
        return Vec::new();
    }
    let it = in_dim / TILE;
    let ot = out_dim / TILE;
    let tile_bytes = n * 2;
    let suh: Vec<f32> = (0..in_dim)
        .map(|i| {
            f16::from_bits(u16::from_le_bytes([suh_bytes[i * 2], suh_bytes[i * 2 + 1]])).to_f32()
        })
        .collect();

    // Group requested output indices by their independent 128-column Hadamard block.
    let mut block_map: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for (req_idx, &oid_u32) in out_ids.iter().enumerate() {
        let oid = oid_u32 as usize;
        debug_assert!(oid < out_dim, "out_id {oid} >= out_dim {out_dim}");
        block_map
            .entry(oid / HAD_DIM)
            .or_default()
            .push((req_idx, oid % HAD_DIM));
    }
    let blocks: Vec<(usize, Vec<(usize, usize)>)> = block_map.into_iter().collect();

    let decoded_blocks: Vec<Vec<(usize, Vec<f32>)>> = blocks
        .into_par_iter()
        .map(|(ob, reqs)| {
            // Decode [in_dim, HAD_DIM] for output block `ob`
            let mut blk = vec![0.0f32; in_dim * HAD_DIM];
            let mut tile = [0.0f32; TILE_VALUES];
            for tn_rel in 0..(HAD_DIM / TILE) {
                let tn = ob * (HAD_DIM / TILE) + tn_rel;
                for tk in 0..it {
                    let off = (tk * ot + tn) * tile_bytes;
                    decode_tile_bytes(
                        &trellis_bytes[off..off + tile_bytes],
                        n,
                        codebook,
                        &mut tile,
                    );
                    for r in 0..TILE {
                        let dst_row = (tk * TILE + r) * HAD_DIM + tn_rel * TILE;
                        blk[dst_row..dst_row + TILE]
                            .copy_from_slice(&tile[r * TILE..(r + 1) * TILE]);
                    }
                }
            }
            // Input-side Hadamard-128 per column
            let mut col = [0.0f32; HAD_DIM];
            for b in (0..in_dim).step_by(HAD_DIM) {
                for j in 0..HAD_DIM {
                    for i in 0..HAD_DIM {
                        col[i] = blk[(b + i) * HAD_DIM + j];
                    }
                    hadamard128(&mut col);
                    for i in 0..HAD_DIM {
                        blk[(b + i) * HAD_DIM + j] = col[i];
                    }
                }
            }
            // Output-side Hadamard-128 per row + suh/svh scaling
            let mut svh_blk = [0.0f32; HAD_DIM];
            for (j, sv) in svh_blk.iter_mut().enumerate() {
                let b_idx = (ob * HAD_DIM + j) * 2;
                *sv = f16::from_bits(u16::from_le_bytes([svh_bytes[b_idx], svh_bytes[b_idx + 1]]))
                    .to_f32();
            }
            for (i, &su) in suh.iter().enumerate() {
                let row = &mut blk[i * HAD_DIM..(i + 1) * HAD_DIM];
                hadamard128(row);
                for j in 0..HAD_DIM {
                    row[j] *= su * svh_blk[j];
                }
            }
            // Extract only the requested columns into contiguous [in_dim] rows
            reqs.into_iter()
                .map(|(req_idx, j_rel)| {
                    let mut w_row = vec![0.0f32; in_dim];
                    for i in 0..in_dim {
                        w_row[i] = blk[i * HAD_DIM + j_rel];
                    }
                    (req_idx, w_row)
                })
                .collect()
        })
        .collect();

    let mut out = vec![0.0f32; out_ids.len() * in_dim];
    for group in decoded_blocks {
        for (req_idx, w_row) in group {
            out[req_idx * in_dim..(req_idx + 1) * in_dim].copy_from_slice(&w_row);
        }
    }
    out
}

/// Dequantizes a single row of an MLX 8-bit affine quantized matrix (`group_size = 64`):
/// `w_u32: [rows, cols/4]`, `scales_bf16: [rows, cols/64]`, `biases_bf16: [rows, cols/64]`.
pub fn mlx_affine_8bit_row(
    w_u32: &[u32],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    row: usize,
    cols: usize,
) -> Vec<f32> {
    let words_per_row = cols / 4;
    let groups_per_row = cols / 64;
    let w_row = &w_u32[row * words_per_row..(row + 1) * words_per_row];
    let s_row = &scales_bf16[row * groups_per_row..(row + 1) * groups_per_row];
    let b_row = &biases_bf16[row * groups_per_row..(row + 1) * groups_per_row];

    let mut out = vec![0.0f32; cols];
    for g in 0..groups_per_row {
        let scale = bf16::from_bits(s_row[g]).to_f32();
        let bias = bf16::from_bits(b_row[g]).to_f32();
        for w_idx in 0..16 {
            let word = w_row[g * 16 + w_idx];
            let base = g * 64 + w_idx * 4;
            out[base] = (word & 0xFF) as f32 * scale + bias;
            out[base + 1] = ((word >> 8) & 0xFF) as f32 * scale + bias;
            out[base + 2] = ((word >> 16) & 0xFF) as f32 * scale + bias;
            out[base + 3] = ((word >> 24) & 0xFF) as f32 * scale + bias;
        }
    }
    out
}

/// Streaming matrix-vector product `y = W @ x` for MLX 8-bit affine quantized `W [out_dim, in_dim]`.
pub fn mlx_affine_8bit_matvec(
    x: &[f32],
    w_u32: &[u32],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), in_dim);
    let words_per_row = in_dim / 4;
    let groups_per_row = in_dim / 64;
    (0..out_dim)
        .into_par_iter()
        .map(|r| {
            let w_row = &w_u32[r * words_per_row..(r + 1) * words_per_row];
            let s_row = &scales_bf16[r * groups_per_row..(r + 1) * groups_per_row];
            let b_row = &biases_bf16[r * groups_per_row..(r + 1) * groups_per_row];
            let mut acc = 0.0f32;
            for g in 0..groups_per_row {
                let scale = bf16::from_bits(s_row[g]).to_f32();
                let bias = bf16::from_bits(b_row[g]).to_f32();
                let mut sum_wx = 0.0f32;
                let mut sum_x = 0.0f32;
                for w_idx in 0..16 {
                    let word = w_row[g * 16 + w_idx];
                    let base = g * 64 + w_idx * 4;
                    let x0 = x[base];
                    let x1 = x[base + 1];
                    let x2 = x[base + 2];
                    let x3 = x[base + 3];
                    sum_wx += (word & 0xFF) as f32 * x0
                        + ((word >> 8) & 0xFF) as f32 * x1
                        + ((word >> 16) & 0xFF) as f32 * x2
                        + ((word >> 24) & 0xFF) as f32 * x3;
                    sum_x += x0 + x1 + x2 + x3;
                }
                acc += sum_wx * scale + sum_x * bias;
            }
            acc
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use openphoton_core::Rng;

    #[test]
    fn stq_codebook_max_abs_matches_pinned_sushi_ceilings() {
        let max_spec1_96 = (0u32..32768)
            .map(|cw| decode_spec1_w15(cw as u16, 96).abs())
            .fold(0.0f32, f32::max);
        assert!((max_spec1_96 - 3.980_468_8).abs() < 1e-6);

        let max_pair1_24 = (0u32..65536)
            .flat_map(|cw| decode_pair1_w16(cw as u16, 24))
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!((max_pair1_24 - 2.734_375).abs() < 1e-6);

        let max_pair1_64 = (0u32..65536)
            .flat_map(|cw| decode_pair1_w16(cw as u16, 64))
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!((max_pair1_64 - 3.718_75).abs() < 1e-6);
    }

    #[test]
    fn stq_streaming_matvec_matches_dense_decode() {
        let mut rng = Rng::seed_from_u64(42);
        let in_dim = 128;
        let out_dim = 128;
        let n = 64;
        let trellis: Vec<u16> = (0..(in_dim / 16) * (out_dim / 16) * n)
            .map(|_| rng.next_u64() as u16)
            .collect();
        let suh: Vec<u16> = (0..in_dim)
            .map(|_| f16::from_f32(rng.next_normal() * 0.05).to_bits())
            .collect();
        let svh: Vec<u16> = (0..out_dim)
            .map(|_| f16::from_f32(rng.next_normal() * 0.5).to_bits())
            .collect();
        let x: Vec<f32> = (0..in_dim).map(|_| rng.next_normal()).collect();

        for cb in [StqCodebook::Spec1W15, StqCodebook::Pair1W16] {
            let y_stream = stq_matvec(&x, &trellis, &suh, &svh, in_dim, out_dim, n, cb);
            let w_dense = stq_decode_dense(&trellis, &suh, &svh, in_dim, out_dim, n, cb);
            let mut y_ref = vec![0.0f32; out_dim];
            for i in 0..in_dim {
                for j in 0..out_dim {
                    y_ref[j] += x[i] * w_dense[i * out_dim + j];
                }
            }
            for (a, b) in y_stream.iter().zip(y_ref.iter()) {
                assert!((a - b).abs() < 1e-4, "mismatch {a} vs {b} for {cb:?}");
            }
        }
    }

    #[test]
    fn stq_decode_out_rows_matches_matvec() {
        let mut rng = Rng::seed_from_u64(99);
        let in_dim = 256;
        let out_dim = 256;
        let n = 48;
        let trellis: Vec<u16> = (0..(in_dim / 16) * (out_dim / 16) * n)
            .map(|_| rng.next_u64() as u16)
            .collect();
        let suh: Vec<u16> = (0..in_dim)
            .map(|_| f16::from_f32(rng.next_normal() * 0.05).to_bits())
            .collect();
        let svh: Vec<u16> = (0..out_dim)
            .map(|_| f16::from_f32(rng.next_normal() * 0.5).to_bits())
            .collect();
        let trellis_b: Vec<u8> = trellis.iter().flat_map(|v| v.to_le_bytes()).collect();
        let suh_b: Vec<u8> = suh.iter().flat_map(|v| v.to_le_bytes()).collect();
        let svh_b: Vec<u8> = svh.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x: Vec<f32> = (0..in_dim).map(|_| rng.next_normal()).collect();

        let y_full = stq_matvec_bytes(
            &x,
            &trellis_b,
            &suh_b,
            &svh_b,
            in_dim,
            out_dim,
            n,
            StqCodebook::Spec1W15,
        );
        let req = [0u32, 7, 127, 128, 199, 255];
        let rows = stq_decode_out_rows_bytes(
            &req,
            &trellis_b,
            &suh_b,
            &svh_b,
            in_dim,
            out_dim,
            n,
            StqCodebook::Spec1W15,
        );
        for (ri, &oid) in req.iter().enumerate() {
            let row = &rows[ri * in_dim..(ri + 1) * in_dim];
            let dot: f32 = x.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (dot - y_full[oid as usize]).abs() < 1e-4,
                "row {oid} mismatch: {dot} vs {}",
                y_full[oid as usize]
            );
        }
    }
}
