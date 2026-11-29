#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint Q8_TYPE_SIZE = 34;

struct EmbedParams {
    ulong weight_offset;
    uint  n_tokens;
    uint  embed_dim;
};

kernel void kernel_embed_q8_0(
    device const uint*  tokens     [[buffer(0)]],
    device const uchar* weights    [[buffer(1)]],
    device float*       out        [[buffer(2)]],
    constant EmbedParams& p        [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint tok  = gid.y;
    if (elem >= p.embed_dim || tok >= p.n_tokens) return;

    uint blocks_per_row = p.embed_dim >> 5;
    uint block_idx = elem >> 5;
    uint j = elem & 31u;
    uint row = tokens[tok];

    device const uchar* bp =
        weights + p.weight_offset + (ulong(row) * ulong(blocks_per_row) + ulong(block_idx)) * Q8_TYPE_SIZE;
    float d = float(*reinterpret_cast<device const half*>(bp));
    float q = float(as_type<char>(bp[2 + j]));
    out[tok * p.embed_dim + elem] = q * d;
}

struct RmsNormParams {
    uint n_tokens;
    uint dim;
    float eps;
};

kernel void kernel_rms_norm(
    device const float* x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant RmsNormParams& p   [[buffer(3)]],
    uint tok                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (tok >= p.n_tokens) return;
    threadgroup float shared[8];

    device const float* xr = x + ulong(tok) * p.dim;
    device float* yr = out + ulong(tok) * p.dim;

    float sum_sq = 0.0f;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4* xr4 = reinterpret_cast<device const float4*>(xr);
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = xr4[i];
            sum_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = xr[i];
            sum_sq += v * v;
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) {
        shared[sg_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float val = (lane < 8u) ? shared[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0) {
            shared[0] = rsqrt(total / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rstd = shared[0];
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4* xr4 = reinterpret_cast<device const float4*>(xr);
        device const float4* w4  = reinterpret_cast<device const float4*>(weight);
        device float4* yr4       = reinterpret_cast<device float4*>(yr);
        for (uint i = tid; i < dim4; i += 256u) {
            yr4[i] = xr4[i] * rstd * w4[i];
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            yr[i] = xr[i] * rstd * weight[i];
        }
    }
}

// ---------------------------------------------------------------------------
// High-bandwidth Q8_0 helper: 4 lanes per 32-element block (8 quants/lane =
// two adjacent packed_char4 loads per single half scale), 8 blocks (256 elems)
// per simdgroup iteration, float4 dot & accumulation (immune to half overflow
// on massive-activation BOS/outlier channels in down_proj).
// ---------------------------------------------------------------------------
inline float dot8_q8_f(device const uchar* bp, uint q_chunk, float4 x0, float4 x1) {
    float d = float(*reinterpret_cast<device const half*>(bp));
    packed_char4 q0 = *reinterpret_cast<device const packed_char4*>(bp + 2 + q_chunk);
    packed_char4 q1 = *reinterpret_cast<device const packed_char4*>(bp + 2 + q_chunk + 4u);
    return (dot(x0, float4(q0)) + dot(x1, float4(q1))) * d;
}

// ---------------------------------------------------------------------------
// Decode Q8_0 matvec: 4 simdgroups/TG (128 threads), NR=2 rows/simdgroup
// -> 8 output rows per threadgroup (~160 GB/s cold DRAM on M1 Pro).
// `add_residual != 0` fuses `out[r] += dot`.
// ---------------------------------------------------------------------------
struct MatvecParams {
    ulong weight_offset;
    uint  in_dim;
    uint  out_dim;
    uint  add_residual;
};

kernel void kernel_matvec_q8_0(
    device const float* x       [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant MatvecParams& p    [[buffer(3)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 4u + sg_id) * 2u;
    if (row0 >= p.out_dim) return;

    uint n_blocks = p.in_dim >> 5;
    ulong row_bytes = ulong(n_blocks) * Q8_TYPE_SIZE;

    uint b_in_sg = lane >> 2;        // 0..7
    uint q_chunk = (lane & 3u) << 3; // 0, 8, 16, 24

    device const uchar* w0 = weights + p.weight_offset + ulong(row0) * row_bytes;

    if (row0 + 2u <= p.out_dim) {
        device const uchar* w1 = w0 + row_bytes;
        float s0 = 0.0f, s1 = 0.0f;

        for (uint b = b_in_sg; b < n_blocks; b += 8u) {
            device const float* xp = x + (b << 5) + q_chunk;
            float4 x0 = *reinterpret_cast<device const float4*>(xp);
            float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            ulong b_off = ulong(b) * Q8_TYPE_SIZE;

            s0 += dot8_q8_f(w0 + b_off, q_chunk, x0, x1);
            s1 += dot8_q8_f(w1 + b_off, q_chunk, x0, x1);
        }

        s0 = simd_sum(s0);
        s1 = simd_sum(s1);

        if (lane == 0) {
            if (p.add_residual != 0u) {
                out[row0 + 0u] += s0;
                out[row0 + 1u] += s1;
            } else {
                out[row0 + 0u] = s0;
                out[row0 + 1u] = s1;
            }
        }
    } else {
        float s0 = 0.0f;
        for (uint b = b_in_sg; b < n_blocks; b += 8u) {
            device const float* xp = x + (b << 5) + q_chunk;
            float4 x0 = *reinterpret_cast<device const float4*>(xp);
            float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            ulong b_off = ulong(b) * Q8_TYPE_SIZE;
            s0 += dot8_q8_f(w0 + b_off, q_chunk, x0, x1);
        }
        s0 = simd_sum(s0);
        if (lane == 0) {
            if (p.add_residual != 0u) out[row0] += s0;
            else out[row0] = s0;
        }
    }
}

// ---------------------------------------------------------------------------
// Wide-K Decode Q8_0 matvec (e.g. down_proj [2048 x 8192]):
// 1 simdgroup/TG (32 threads), NR=4 rows/sg -> 4x activation reuse for wide
// input vectors while launching enough threadgroups to saturate all GPU cores.
// ---------------------------------------------------------------------------
kernel void kernel_matvec_q8_0_wide_k(
    device const float* x       [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant MatvecParams& p    [[buffer(3)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id * 4u;
    if (row0 >= p.out_dim) return;

    uint n_blocks = p.in_dim >> 5;
    ulong row_bytes = ulong(n_blocks) * Q8_TYPE_SIZE;

    uint b_in_sg = lane >> 2;
    uint q_chunk = (lane & 3u) << 3;

    device const uchar* w0 = weights + p.weight_offset + ulong(row0) * row_bytes;
    device const uchar* w1 = w0 + row_bytes;
    device const uchar* w2 = w1 + row_bytes;
    device const uchar* w3 = w2 + row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (uint b = b_in_sg; b < n_blocks; b += 8u) {
        device const float* xp = x + (b << 5) + q_chunk;
        float4 x0 = *reinterpret_cast<device const float4*>(xp);
        float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        ulong b_off = ulong(b) * Q8_TYPE_SIZE;

        s0 += dot8_q8_f(w0 + b_off, q_chunk, x0, x1);
        s1 += dot8_q8_f(w1 + b_off, q_chunk, x0, x1);
        s2 += dot8_q8_f(w2 + b_off, q_chunk, x0, x1);
        s3 += dot8_q8_f(w3 + b_off, q_chunk, x0, x1);
    }

    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    s3 = simd_sum(s3);

    if (lane == 0 && row0 + 4u <= p.out_dim) {
        if (p.add_residual != 0u) {
            out[row0 + 0u] += s0;
            out[row0 + 1u] += s1;
            out[row0 + 2u] += s2;
            out[row0 + 3u] += s3;
        } else {
            out[row0 + 0u] = s0;
            out[row0 + 1u] = s1;
            out[row0 + 2u] = s2;
            out[row0 + 3u] = s3;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Decode Q + K + V matvec: 4 lanes/block, 1 sg/TG (32 threads),
// NR=2 -> 2 rows/TG for maximum core occupancy on small QKV matrices.
// ---------------------------------------------------------------------------
struct QkvParams {
    ulong q_offset;
    ulong k_offset;
    ulong v_offset;
    uint  in_dim;
    uint  q_dim;
    uint  kv_dim;
};

kernel void kernel_matvec_q8_0_qkv(
    device const float* x   [[buffer(0)]],
    device const uchar* wq  [[buffer(1)]],
    device const uchar* wk  [[buffer(2)]],
    device const uchar* wv  [[buffer(3)]],
    device float*       oq  [[buffer(4)]],
    device float*       ok  [[buffer(5)]],
    device float*       ov  [[buffer(6)]],
    constant QkvParams& p   [[buffer(7)]],
    uint tg_id              [[threadgroup_position_in_grid]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint global_row0 = tg_id * 2u;
    uint total_rows = p.q_dim + 2u * p.kv_dim;
    if (global_row0 >= total_rows) return;

    device const uchar* w_buf;
    ulong w_off;
    device float* dst;
    uint local_row0;
    uint local_dim;

    if (global_row0 < p.q_dim) {
        w_buf = wq; w_off = p.q_offset; dst = oq;
        local_row0 = global_row0; local_dim = p.q_dim;
    } else if (global_row0 < p.q_dim + p.kv_dim) {
        w_buf = wk; w_off = p.k_offset; dst = ok;
        local_row0 = global_row0 - p.q_dim; local_dim = p.kv_dim;
    } else {
        w_buf = wv; w_off = p.v_offset; dst = ov;
        local_row0 = global_row0 - p.q_dim - p.kv_dim; local_dim = p.kv_dim;
    }

    uint n_blocks = p.in_dim >> 5;
    ulong row_bytes = ulong(n_blocks) * Q8_TYPE_SIZE;
    uint b_in_sg = lane >> 2;
    uint q_chunk = (lane & 3u) << 3;

    device const uchar* w0 = w_buf + w_off + ulong(local_row0) * row_bytes;
    device const uchar* w1 = w0 + row_bytes;

    float s0 = 0.0f, s1 = 0.0f;
    for (uint b = b_in_sg; b < n_blocks; b += 8u) {
        device const float* xp = x + (b << 5) + q_chunk;
        float4 x0 = *reinterpret_cast<device const float4*>(xp);
        float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        ulong b_off = ulong(b) * Q8_TYPE_SIZE;

        s0 += dot8_q8_f(w0 + b_off, q_chunk, x0, x1);
        s1 += dot8_q8_f(w1 + b_off, q_chunk, x0, x1);
    }

    s0 = simd_sum(s0);
    s1 = simd_sum(s1);

    if (lane == 0 && local_row0 + 2u <= local_dim) {
        dst[local_row0 + 0u] = s0;
        dst[local_row0 + 1u] = s1;
    }
}

// ---------------------------------------------------------------------------
// Fused Decode Gate + Up + SiLU*Mul: 4 lanes/block, 4 sg/TG (128 threads),
// 1 (gate, up) pair per simdgroup = 2 weight streams/lane -> 4 outputs/TG.
// ---------------------------------------------------------------------------
struct GateUpParams {
    ulong gate_offset;
    ulong up_offset;
    uint  in_dim;
    uint  out_dim;
};

kernel void kernel_matvec_q8_0_gate_up_silu(
    device const float* x       [[buffer(0)]],
    device const uchar* w_gate  [[buffer(1)]],
    device const uchar* w_up    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant GateUpParams& p    [[buffer(4)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + sg_id;
    if (row >= p.out_dim) return;

    uint n_blocks = p.in_dim >> 5;
    ulong row_bytes = ulong(n_blocks) * Q8_TYPE_SIZE;

    uint b_in_sg = lane >> 2;
    uint q_chunk = (lane & 3u) << 3;

    device const uchar* g0 = w_gate + p.gate_offset + ulong(row) * row_bytes;
    device const uchar* u0 = w_up   + p.up_offset   + ulong(row) * row_bytes;

    float sg = 0.0f, su = 0.0f;
    for (uint b = b_in_sg; b < n_blocks; b += 8u) {
        device const float* xp = x + (b << 5) + q_chunk;
        float4 x0 = *reinterpret_cast<device const float4*>(xp);
        float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        ulong b_off = ulong(b) * Q8_TYPE_SIZE;

        sg += dot8_q8_f(g0 + b_off, q_chunk, x0, x1);
        su += dot8_q8_f(u0 + b_off, q_chunk, x0, x1);
    }

    sg = simd_sum(sg);
    su = simd_sum(su);
    if (lane == 0) {
        out[row] = (sg / (1.0f + exp(-sg))) * su;
    }
}

// ---------------------------------------------------------------------------
// Prefill Q8_0 GEMM (large M >= 64): 64x64x32 tiled simdgroup_matrix
// Padded shared-memory stride S=40 halves eliminates bank conflicts;
// branchless fast path for full interior tiles (3.2+ TFLOPS on M1 Pro).
// ---------------------------------------------------------------------------
struct MatmulParams {
    ulong weight_offset;
    uint  M;
    uint  N;
    uint  K;
    uint  add_residual;
};

kernel void kernel_matmul_q8_0_prefill_64x64(
    device const float* A       [[buffer(0)]],
    device const uchar* B       [[buffer(1)]],
    device float*       C       [[buffer(2)]],
    constant MatmulParams& p    [[buffer(3)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sg_id                 [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_pos.y * 64u;
    uint n0 = tg_pos.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint S = 40u;
    threadgroup half sA[64 * S];
    threadgroup half sB[64 * S];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    uint load_row = tid >> 2;        // 0..63
    uint load_col = (tid & 3u) << 3; // 0, 8, 16, 24

    uint n_blocks = p.K >> 5;
    ulong row_bytes = ulong(n_blocks) * Q8_TYPE_SIZE;

    device const float* a_row = A + ulong(m0 + load_row) * p.K + load_col;
    device const uchar* b_row = B + p.weight_offset + ulong(n0 + load_row) * row_bytes;

    threadgroup half4* da4 = reinterpret_cast<threadgroup half4*>(sA + load_row * S + load_col);
    threadgroup half4* db4 = reinterpret_cast<threadgroup half4*>(sB + load_row * S + load_col);

    bool full_tile = (m0 + 64u <= p.M) && (n0 + 64u <= p.N);

    if (full_tile) {
        simdgroup_float8x8 acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13;
        device float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        if (p.add_residual != 0u) {
            simdgroup_load(acc00, c0 +  0u, p.N);
            simdgroup_load(acc01, c0 +  8u, p.N);
            simdgroup_load(acc02, c0 + 16u, p.N);
            simdgroup_load(acc03, c0 + 24u, p.N);
            simdgroup_load(acc10, c1 +  0u, p.N);
            simdgroup_load(acc11, c1 +  8u, p.N);
            simdgroup_load(acc12, c1 + 16u, p.N);
            simdgroup_load(acc13, c1 + 24u, p.N);
        } else {
            acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint blk = 0; blk < n_blocks; ++blk) {
            device const float4* ap4 = reinterpret_cast<device const float4*>(a_row + (blk << 5));
            da4[0] = half4(ap4[0]);
            da4[1] = half4(ap4[1]);

            device const uchar* bp = b_row + ulong(blk) * Q8_TYPE_SIZE;
            half d = *reinterpret_cast<device const half*>(bp);
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(bp + 2 + load_col);
            db4[0] = half4(qp[0]) * d;
            db4[1] = half4(qp[1]) * d;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 mA0, mA1;
                simdgroup_half8x8 mB0, mB1, mB2, mB3;
                simdgroup_load(mA0, sA + (sg_m + 0u) * S + kk, S);
                simdgroup_load(mA1, sA + (sg_m + 8u) * S + kk, S);
                simdgroup_load(mB0, sB + (sg_n +  0u) * S + kk, S, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_n +  8u) * S + kk, S, ulong2(0, 0), true);
                simdgroup_load(mB2, sB + (sg_n + 16u) * S + kk, S, ulong2(0, 0), true);
                simdgroup_load(mB3, sB + (sg_n + 24u) * S + kk, S, ulong2(0, 0), true);

                simdgroup_multiply_accumulate(acc00, mA0, mB0, acc00);
                simdgroup_multiply_accumulate(acc01, mA0, mB1, acc01);
                simdgroup_multiply_accumulate(acc02, mA0, mB2, acc02);
                simdgroup_multiply_accumulate(acc03, mA0, mB3, acc03);
                simdgroup_multiply_accumulate(acc10, mA1, mB0, acc10);
                simdgroup_multiply_accumulate(acc11, mA1, mB1, acc11);
                simdgroup_multiply_accumulate(acc12, mA1, mB2, acc12);
                simdgroup_multiply_accumulate(acc13, mA1, mB3, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc00, c0 +  0u, p.N);
        simdgroup_store(acc01, c0 +  8u, p.N);
        simdgroup_store(acc02, c0 + 16u, p.N);
        simdgroup_store(acc03, c0 + 24u, p.N);
        simdgroup_store(acc10, c1 +  0u, p.N);
        simdgroup_store(acc11, c1 +  8u, p.N);
        simdgroup_store(acc12, c1 + 16u, p.N);
        simdgroup_store(acc13, c1 + 24u, p.N);
        return;
    }

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool valid_a = (m0 + load_row) < p.M;
    bool valid_b = (n0 + load_row) < p.N;

    for (uint blk = 0; blk < n_blocks; ++blk) {
        if (valid_a) {
            device const float4* ap4 = reinterpret_cast<device const float4*>(a_row + (blk << 5));
            da4[0] = half4(ap4[0]);
            da4[1] = half4(ap4[1]);
        } else {
            da4[0] = half4(0.0h);
            da4[1] = half4(0.0h);
        }

        if (valid_b) {
            device const uchar* bp = b_row + ulong(blk) * Q8_TYPE_SIZE;
            half d = *reinterpret_cast<device const half*>(bp);
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(bp + 2 + load_col);
            db4[0] = half4(qp[0]) * d;
            db4[1] = half4(qp[1]) * d;
        } else {
            db4[0] = half4(0.0h);
            db4[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_half8x8 mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, sA + (sg_m + 0u) * S + kk, S);
            simdgroup_load(mA1, sA + (sg_m + 8u) * S + kk, S);
            simdgroup_load(mB0, sB + (sg_n +  0u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_n +  8u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB2, sB + (sg_n + 16u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB3, sB + (sg_n + 24u) * S + kk, S, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, mA0, mB0, acc00);
            simdgroup_multiply_accumulate(acc01, mA0, mB1, acc01);
            simdgroup_multiply_accumulate(acc02, mA0, mB2, acc02);
            simdgroup_multiply_accumulate(acc03, mA0, mB3, acc03);
            simdgroup_multiply_accumulate(acc10, mA1, mB0, acc10);
            simdgroup_multiply_accumulate(acc11, mA1, mB1, acc11);
            simdgroup_multiply_accumulate(acc12, mA1, mB2, acc12);
            simdgroup_multiply_accumulate(acc13, mA1, mB3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Boundary tiles: reuse sA+sB (10 KiB >= float[64*32] = 8 KiB) in two N halves.
    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sA);
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        if ((sg_id & 1u) == half_idx) {
            simdgroup_store(acc00, sC + (sg_m + 0u) * 32u +  0u, 32u);
            simdgroup_store(acc01, sC + (sg_m + 0u) * 32u +  8u, 32u);
            simdgroup_store(acc02, sC + (sg_m + 0u) * 32u + 16u, 32u);
            simdgroup_store(acc03, sC + (sg_m + 0u) * 32u + 24u, 32u);
            simdgroup_store(acc10, sC + (sg_m + 8u) * 32u +  0u, 32u);
            simdgroup_store(acc11, sC + (sg_m + 8u) * 32u +  8u, 32u);
            simdgroup_store(acc12, sC + (sg_m + 8u) * 32u + 16u, 32u);
            simdgroup_store(acc13, sC + (sg_m + 8u) * 32u + 24u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_idx * 32u + load_col;
        if (valid_a && col_base < p.N) {
            device float* cp = C + ulong(m0 + load_row) * p.N + col_base;
            threadgroup const float* sc = sC + load_row * 32u + load_col;
            uint remain = min(8u, p.N - col_base);
            if (p.add_residual != 0u) {
                for (uint j = 0; j < remain; ++j) {
                    cp[j] += sc[j];
                }
            } else {
                for (uint j = 0; j < remain; ++j) {
                    cp[j] = sc[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Prefill Q8_0 GEMM (small M < 64): 32x64x32 tiled simdgroup_matrix (S=40)
kernel void kernel_matmul_q8_0_prefill_32x64(
    device const float* A       [[buffer(0)]],
    device const uchar* B       [[buffer(1)]],
    device float*       C       [[buffer(2)]],
    constant MatmulParams& p    [[buffer(3)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sg_id                 [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_pos.y * 32u;
    uint n0 = tg_pos.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint S = 40u;
    threadgroup half sA[32 * S];
    threadgroup half sB[64 * S];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    uint load_row = tid >> 2;
    uint load_col = (tid & 3u) << 3;

    uint n_blocks = p.K >> 5;
    ulong row_bytes = ulong(n_blocks) * Q8_TYPE_SIZE;

    bool full_tile = (m0 + 32u <= p.M) && (n0 + 64u <= p.N);
    bool valid_a  = (m0 + load_row) < p.M;
    bool valid_b0 = (n0 + load_row) < p.N;
    bool valid_b1 = (n0 + 32u + load_row) < p.N;

    device const float* a_row  = A + ulong(m0 + load_row) * p.K + load_col;
    device const uchar* b0_row = B + p.weight_offset + ulong(n0 + load_row) * row_bytes;
    device const uchar* b1_row = b0_row + 32ul * row_bytes;

    simdgroup_float8x8 acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13;
    if (full_tile && p.add_residual != 0u) {
        device const float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device const float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_load(acc00, c0 +  0u, p.N);
        simdgroup_load(acc01, c0 +  8u, p.N);
        simdgroup_load(acc02, c0 + 16u, p.N);
        simdgroup_load(acc03, c0 + 24u, p.N);
        simdgroup_load(acc10, c1 +  0u, p.N);
        simdgroup_load(acc11, c1 +  8u, p.N);
        simdgroup_load(acc12, c1 + 16u, p.N);
        simdgroup_load(acc13, c1 + 24u, p.N);
    } else {
        acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint blk = 0; blk < n_blocks; ++blk) {
        threadgroup half4* da4 = reinterpret_cast<threadgroup half4*>(sA + load_row * S + load_col);
        if (valid_a) {
            device const float4* ap4 = reinterpret_cast<device const float4*>(a_row + (blk << 5));
            da4[0] = half4(ap4[0]);
            da4[1] = half4(ap4[1]);
        } else {
            da4[0] = half4(0.0h);
            da4[1] = half4(0.0h);
        }

        ulong b_off = ulong(blk) * Q8_TYPE_SIZE;
        threadgroup half4* db0 = reinterpret_cast<threadgroup half4*>(sB + load_row * S + load_col);
        if (valid_b0) {
            device const uchar* bp = b0_row + b_off;
            half d = *reinterpret_cast<device const half*>(bp);
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(bp + 2 + load_col);
            db0[0] = half4(qp[0]) * d;
            db0[1] = half4(qp[1]) * d;
        } else {
            db0[0] = half4(0.0h);
            db0[1] = half4(0.0h);
        }

        threadgroup half4* db1 = reinterpret_cast<threadgroup half4*>(sB + (32u + load_row) * S + load_col);
        if (valid_b1) {
            device const uchar* bp = b1_row + b_off;
            half d = *reinterpret_cast<device const half*>(bp);
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(bp + 2 + load_col);
            db1[0] = half4(qp[0]) * d;
            db1[1] = half4(qp[1]) * d;
        } else {
            db1[0] = half4(0.0h);
            db1[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1;
            simdgroup_half8x8 mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, sA + (sg_m + 0u) * S + kk, S);
            simdgroup_load(mA1, sA + (sg_m + 8u) * S + kk, S);
            simdgroup_load(mB0, sB + (sg_n +  0u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_n +  8u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB2, sB + (sg_n + 16u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB3, sB + (sg_n + 24u) * S + kk, S, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, mA0, mB0, acc00);
            simdgroup_multiply_accumulate(acc01, mA0, mB1, acc01);
            simdgroup_multiply_accumulate(acc02, mA0, mB2, acc02);
            simdgroup_multiply_accumulate(acc03, mA0, mB3, acc03);
            simdgroup_multiply_accumulate(acc10, mA1, mB0, acc10);
            simdgroup_multiply_accumulate(acc11, mA1, mB1, acc11);
            simdgroup_multiply_accumulate(acc12, mA1, mB2, acc12);
            simdgroup_multiply_accumulate(acc13, mA1, mB3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_tile) {
        device float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_store(acc00, c0 +  0u, p.N);
        simdgroup_store(acc01, c0 +  8u, p.N);
        simdgroup_store(acc02, c0 + 16u, p.N);
        simdgroup_store(acc03, c0 + 24u, p.N);
        simdgroup_store(acc10, c1 +  0u, p.N);
        simdgroup_store(acc11, c1 +  8u, p.N);
        simdgroup_store(acc12, c1 + 16u, p.N);
        simdgroup_store(acc13, c1 + 24u, p.N);
        return;
    }

    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sB);
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        if ((sg_id & 1u) == half_idx) {
            simdgroup_store(acc00, sC + (sg_m + 0u) * 32u +  0u, 32u);
            simdgroup_store(acc01, sC + (sg_m + 0u) * 32u +  8u, 32u);
            simdgroup_store(acc02, sC + (sg_m + 0u) * 32u + 16u, 32u);
            simdgroup_store(acc03, sC + (sg_m + 0u) * 32u + 24u, 32u);
            simdgroup_store(acc10, sC + (sg_m + 8u) * 32u +  0u, 32u);
            simdgroup_store(acc11, sC + (sg_m + 8u) * 32u +  8u, 32u);
            simdgroup_store(acc12, sC + (sg_m + 8u) * 32u + 16u, 32u);
            simdgroup_store(acc13, sC + (sg_m + 8u) * 32u + 24u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_idx * 32u + load_col;
        if (valid_a && col_base < p.N) {
            device float* cp = C + ulong(m0 + load_row) * p.N + col_base;
            threadgroup const float* sc = sC + load_row * 32u + load_col;
            uint remain = min(8u, p.N - col_base);
            if (p.add_residual != 0u) {
                for (uint j = 0; j < remain; ++j) {
                    cp[j] += sc[j];
                }
            } else {
                for (uint j = 0; j < remain; ++j) {
                    cp[j] = sc[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// Fused RoPE (Q & K) + KV cache store
// ---------------------------------------------------------------------------
struct RopeKvParams {
    uint n_tokens;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint max_context;
    uint layer;
    uint rope_layout;
    uint defer_k_store;
};

kernel void kernel_rope_kv_store(
    device float*       q         [[buffer(0)]],
    device float*       k         [[buffer(1)]],
    device const float* v         [[buffer(2)]],
    device const float* rope_cos  [[buffer(3)]],
    device const float* rope_sin  [[buffer(4)]],
    device half*        kv_k      [[buffer(5)]],
    device half*        kv_v      [[buffer(6)]],
    constant RopeKvParams& p      [[buffer(7)]],
    uint3 gid                     [[thread_position_in_grid]]
) {
    uint half_dim = p.head_dim >> 1;
    uint d    = gid.x;
    uint head = gid.y;
    uint tok  = gid.z;
    if (d >= half_dim || head >= p.n_heads || tok >= p.n_tokens) return;

    uint pos = p.start_pos + tok;
    float c = rope_cos[ulong(pos) * half_dim + d];
    float s = rope_sin[ulong(pos) * half_dim + d];

    uint i0 = (p.rope_layout == 0u) ? (2u * d) : d;
    uint i1 = (p.rope_layout == 0u) ? (2u * d + 1u) : (d + half_dim);

    ulong q_off = (ulong(tok) * p.n_heads + head) * p.head_dim;
    float q0 = q[q_off + i0];
    float q1 = q[q_off + i1];
    q[q_off + i0] = fma(q0, c, -(q1 * s));
    q[q_off + i1] = fma(q0, s,   q1 * c);

    if (head < p.n_kv_heads) {
        ulong k_off = (ulong(tok) * p.n_kv_heads + head) * p.head_dim;
        float k0 = k[k_off + i0];
        float k1 = k[k_off + i1];
        float rk0 = fma(k0, c, -(k1 * s));
        float rk1 = fma(k0, s,   k1 * c);

        ulong cache_base =
            ((ulong(p.layer) * p.n_kv_heads + head) * p.max_context + pos) * p.head_dim;
        if (p.defer_k_store != 0u) {
            k[k_off + i0] = rk0;
            k[k_off + i1] = rk1;
        } else {
            kv_k[cache_base + i0] = half(rk0);
            kv_k[cache_base + i1] = half(rk1);
        }
        kv_v[cache_base + i0] = half(v[k_off + i0]);
        kv_v[cache_base + i1] = half(v[k_off + i1]);
    }
}

// ---------------------------------------------------------------------------
// Coalesced, Register-Resident Online-Softmax FlashAttention
// ---------------------------------------------------------------------------
struct AttentionParams {
    uint  n_tokens;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  max_context;
    uint  layer;
    float scale;
};

kernel void kernel_gqa_attention_decode_d64(
    device const float* q       [[buffer(0)]],
    device const half*  kv_k    [[buffer(1)]],
    device const half*  kv_v    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttentionParams& p [[buffer(4)]],
    uint head                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (head >= p.n_heads) return;

    uint n_keys = p.start_pos + 1u;
    uint kv_head = head / (p.n_heads / p.n_kv_heads);

    device const float2* qp = reinterpret_cast<device const float2*>(q + ulong(head) * 64u);
    float2 qv = qp[lane] * p.scale;

    ulong kv_base = (ulong(p.layer) * p.n_kv_heads + kv_head) * p.max_context * 64u;
    device const half2* k_base = reinterpret_cast<device const half2*>(kv_k + kv_base);
    device const half2* v_base = reinterpret_cast<device const half2*>(kv_v + kv_base);

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float2 o_sg = float2(0.0f);

    for (uint k_pos = sg_id; k_pos < n_keys; k_pos += 4u) {
        ulong row_off = ulong(k_pos) * 32u + lane;
        float2 kv = float2(k_base[row_off]);
        float score = simd_sum(dot(qv, kv));

        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);

        float2 vv = float2(v_base[row_off]);
        o_sg = o_sg * alpha + w * vv;
        l_sg = l_sg * alpha + w;
        m_sg = m_new;
    }

    threadgroup float  s_m[4];
    threadgroup float  s_l[4];
    threadgroup float2 s_o[4][32];

    if (lane == 0) {
        s_m[sg_id] = m_sg;
        s_l[sg_id] = l_sg;
    }
    s_o[sg_id][lane] = o_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float m_all = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float w0 = (s_m[0] == -INFINITY) ? 0.0f : exp(s_m[0] - m_all);
        float w1 = (s_m[1] == -INFINITY) ? 0.0f : exp(s_m[1] - m_all);
        float w2 = (s_m[2] == -INFINITY) ? 0.0f : exp(s_m[2] - m_all);
        float w3 = (s_m[3] == -INFINITY) ? 0.0f : exp(s_m[3] - m_all);

        float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        float2 o_all = (s_o[0][lane] * w0 + s_o[1][lane] * w1 +
                        s_o[2][lane] * w2 + s_o[3][lane] * w3) * inv_l;
        device float2* op = reinterpret_cast<device float2*>(out + ulong(head) * 64u);
        op[lane] = o_all;
    }
}

kernel void kernel_gqa_attention_prefill_d64(
    device const float* q       [[buffer(0)]],
    device const half*  kv_k    [[buffer(1)]],
    device const half*  kv_v    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttentionParams& p [[buffer(4)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint head = tg_pos.x;
    uint tok  = tg_pos.y;
    if (head >= p.n_heads || tok >= p.n_tokens) return;

    uint n_keys = p.start_pos + tok + 1u;
    uint kv_head = head / (p.n_heads / p.n_kv_heads);

    ulong q_off = (ulong(tok) * p.n_heads + head) * 64u;
    device const float2* qp = reinterpret_cast<device const float2*>(q + q_off);
    float2 qv = qp[lane] * p.scale;

    ulong kv_base = (ulong(p.layer) * p.n_kv_heads + kv_head) * p.max_context * 64u;
    device const half2* k_base = reinterpret_cast<device const half2*>(kv_k + kv_base);
    device const half2* v_base = reinterpret_cast<device const half2*>(kv_v + kv_base);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float2 o_run = float2(0.0f);

    for (uint k_pos = 0; k_pos < n_keys; ++k_pos) {
        ulong row_off = ulong(k_pos) * 32u + lane;
        float2 kv = float2(k_base[row_off]);
        float score = simd_sum(dot(qv, kv));

        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float w = exp(score - m_new);

        float2 vv = float2(v_base[row_off]);
        o_run = o_run * alpha + w * vv;
        l_run = l_run * alpha + w;
        m_run = m_new;
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device float2* op = reinterpret_cast<device float2*>(out + q_off);
    op[lane] = o_run * inv_l;
}

// ---------------------------------------------------------------------------
// Tiled simdgroup_matrix FlashAttention for prefill (D=64, M >= 16):
// BQ=32 queries x BK=32 keys per TG, 4 SGs (128 threads), 13.25 KiB shared
// memory (2 concurrent TGs/core on M1 Pro). Reuses sKV for K then V and sS
// for S/O-rescale/P; skips accO rescale when k0==0 or row max did not grow.
// 3.6x faster at M=512, 4.1x faster at M=1024 vs scalar prefill attention.
// ---------------------------------------------------------------------------
kernel void kernel_gqa_attention_prefill_flash_d64(
    device const float* q       [[buffer(0)]],
    device const half*  kv_k    [[buffer(1)]],
    device const half*  kv_v    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttentionParams& p [[buffer(4)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sg_id                 [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint head = tg_pos.x;
    uint q0   = tg_pos.y * 32u;
    if (head >= p.n_heads || q0 >= p.n_tokens) return;

    uint kv_head = head / (p.n_heads / p.n_kv_heads);
    ulong kv_base = (ulong(p.layer) * p.n_kv_heads + kv_head) * p.max_context * 64u;

    constexpr uint SD = 72u;
    threadgroup half  sQ[32 * SD];
    threadgroup half  sKV[32 * SD];
    threadgroup float sS[32 * 32];
    threadgroup float row_m[32];
    threadgroup float row_l[32];

    uint lr = tid >> 2;         // 0..31
    uint lc = (tid & 3u) << 4;  // 0, 16, 32, 48
    {
        threadgroup half4* dq = reinterpret_cast<threadgroup half4*>(sQ + lr * SD + lc);
        if (q0 + lr < p.n_tokens) {
            device const float4* sq = reinterpret_cast<device const float4*>(
                q + (ulong(q0 + lr) * p.n_heads + head) * 64u + lc);
            dq[0] = half4(sq[0] * p.scale);
            dq[1] = half4(sq[1] * p.scale);
            dq[2] = half4(sq[2] * p.scale);
            dq[3] = half4(sq[3] * p.scale);
        } else {
            dq[0] = half4(0); dq[1] = half4(0); dq[2] = half4(0); dq[3] = half4(0);
        }
    }
    if (tid < 32u) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 accO[8];
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        accO[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint max_q_in_tile = min(q0 + 32u, p.n_tokens) - 1u;
    uint max_keys = p.start_pos + max_q_in_tile + 1u;
    uint sgm = sg_id * 8u;
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sS);

    for (uint k0 = 0; k0 < max_keys; k0 += 32u) {
        {
            threadgroup half4* dk = reinterpret_cast<threadgroup half4*>(sKV + lr * SD + lc);
            if (k0 + lr < max_keys) {
                device const half4* sk = reinterpret_cast<device const half4*>(
                    kv_k + kv_base + ulong(k0 + lr) * 64u + lc);
                dk[0] = sk[0]; dk[1] = sk[1]; dk[2] = sk[2]; dk[3] = sk[3];
            } else {
                dk[0] = half4(0); dk[1] = half4(0); dk[2] = half4(0); dk[3] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 64u; d += 8u) {
            simdgroup_half8x8 mq, mk0, mk1, mk2, mk3;
            simdgroup_load(mq,  sQ  + sgm * SD + d, SD);
            simdgroup_load(mk0, sKV +  0u * SD + d, SD, ulong2(0, 0), true);
            simdgroup_load(mk1, sKV +  8u * SD + d, SD, ulong2(0, 0), true);
            simdgroup_load(mk2, sKV + 16u * SD + d, SD, ulong2(0, 0), true);
            simdgroup_load(mk3, sKV + 24u * SD + d, SD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, mq, mk0, s0);
            simdgroup_multiply_accumulate(s1, mq, mk1, s1);
            simdgroup_multiply_accumulate(s2, mq, mk2, s2);
            simdgroup_multiply_accumulate(s3, mq, mk3, s3);
        }
        simdgroup_store(s0, sS + sgm * 32u +  0u, 32u);
        simdgroup_store(s1, sS + sgm * 32u +  8u, 32u);
        simdgroup_store(s2, sS + sgm * 32u + 16u, 32u);
        simdgroup_store(s3, sS + sgm * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4* dv = reinterpret_cast<threadgroup half4*>(sKV + lr * SD + lc);
            if (k0 + lr < max_keys) {
                device const half4* sv = reinterpret_cast<device const half4*>(
                    kv_v + kv_base + ulong(k0 + lr) * 64u + lc);
                dv[0] = sv[0]; dv[1] = sv[1]; dv[2] = sv[2]; dv[3] = sv[3];
            } else {
                dv[0] = half4(0); dv[1] = half4(0); dv[2] = half4(0); dv[3] = half4(0);
            }
        }

        float alphas[8];
        half  p_reg[8];
        bool  need_rescale = false;
        bool  full_causal_ok = (k0 + 32u <= p.start_pos + q0);
        for (uint r = 0; r < 8u; ++r) {
            uint row = sgm + r;
            float sc;
            if (full_causal_ok) {
                sc = sS[row * 32u + lane];
            } else {
                uint q_pos = p.start_pos + q0 + row;
                uint k_pos = k0 + lane;
                sc = (k_pos <= q_pos && k_pos < max_keys) ? sS[row * 32u + lane] : -INFINITY;
            }
            float tile_m = simd_max(sc);
            float m_old = row_m[row];
            float m_new = max(m_old, tile_m);
            float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float p_val = (sc == -INFINITY) ? 0.0f : exp(sc - m_new);
            float tile_l = simd_sum(p_val);
            p_reg[r] = half(p_val);
            alphas[r] = alpha;
            if (k0 > 0u && alpha != 1.0f) need_rescale = true;
            if (lane == 0) {
                row_m[row] = m_new;
                row_l[row] = row_l[row] * alpha + tile_l;
            }
        }

        if (simd_any(need_rescale)) {
            for (uint h = 0; h < 2u; ++h) {
                simdgroup_store(accO[h * 4u + 0u], sS + sgm * 32u +  0u, 32u);
                simdgroup_store(accO[h * 4u + 1u], sS + sgm * 32u +  8u, 32u);
                simdgroup_store(accO[h * 4u + 2u], sS + sgm * 32u + 16u, 32u);
                simdgroup_store(accO[h * 4u + 3u], sS + sgm * 32u + 24u, 32u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint r = 0; r < 8u; ++r) {
                    sS[(sgm + r) * 32u + lane] *= alphas[r];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(accO[h * 4u + 0u], sS + sgm * 32u +  0u, 32u);
                simdgroup_load(accO[h * 4u + 1u], sS + sgm * 32u +  8u, 32u);
                simdgroup_load(accO[h * 4u + 2u], sS + sgm * 32u + 16u, 32u);
                simdgroup_load(accO[h * 4u + 3u], sS + sgm * 32u + 24u, 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            sP[(sgm + r) * 32u + lane] = p_reg[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, sP + sgm * 32u + kk, 32u);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sKV + kk * SD + j * 8u, SD);
                simdgroup_multiply_accumulate(accO[j], mp, mv, accO[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint h = 0; h < 2u; ++h) {
        simdgroup_store(accO[h * 4u + 0u], sS + sgm * 32u +  0u, 32u);
        simdgroup_store(accO[h * 4u + 1u], sS + sgm * 32u +  8u, 32u);
        simdgroup_store(accO[h * 4u + 2u], sS + sgm * 32u + 16u, 32u);
        simdgroup_store(accO[h * 4u + 3u], sS + sgm * 32u + 24u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 8u; ++r) {
            uint row = sgm + r;
            if (q0 + row < p.n_tokens) {
                float inv_l = (row_l[row] > 0.0f) ? (1.0f / row_l[row]) : 0.0f;
                out[(ulong(q0 + row) * p.n_heads + head) * 64u + h * 32u + lane] =
                    sS[row * 32u + lane] * inv_l;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_gqa_attention_generic(
    device const float* q       [[buffer(0)]],
    device const half*  kv_k    [[buffer(1)]],
    device const half*  kv_v    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttentionParams& p [[buffer(4)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint head = tg_pos.x;
    uint tok  = tg_pos.y;
    if (head >= p.n_heads || tok >= p.n_tokens) return;

    uint n_keys = p.start_pos + tok + 1u;
    uint kv_head = head / (p.n_heads / p.n_kv_heads);
    ulong q_off = (ulong(tok) * p.n_heads + head) * p.head_dim;
    ulong kv_base = (ulong(p.layer) * p.n_kv_heads + kv_head) * p.max_context * p.head_dim;

    float qv[8];
    float ov[8];
    uint n_iters = (p.head_dim + 31u) >> 5;
    for (uint i = 0; i < n_iters; ++i) {
        uint d = i * 32u + lane;
        qv[i] = (d < p.head_dim) ? (q[q_off + d] * p.scale) : 0.0f;
        ov[i] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint k_pos = 0; k_pos < n_keys; ++k_pos) {
        device const half* kp = kv_k + kv_base + ulong(k_pos) * p.head_dim;
        float partial = 0.0f;
        for (uint i = 0; i < n_iters; ++i) {
            uint d = i * 32u + lane;
            if (d < p.head_dim) partial += qv[i] * float(kp[d]);
        }
        float score = simd_sum(partial);
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float w = exp(score - m_new);

        device const half* vp = kv_v + kv_base + ulong(k_pos) * p.head_dim;
        for (uint i = 0; i < n_iters; ++i) {
            uint d = i * 32u + lane;
            if (d < p.head_dim) ov[i] = ov[i] * alpha + w * float(vp[d]);
        }
        l_run = l_run * alpha + w;
        m_run = m_new;
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint i = 0; i < n_iters; ++i) {
        uint d = i * 32u + lane;
        if (d < p.head_dim) out[q_off + d] = ov[i] * inv_l;
    }
}

// ---------------------------------------------------------------------------
// Elementwise SiLU * up and in-place residual add (used for prefill M > 1)
// ---------------------------------------------------------------------------
kernel void kernel_silu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      len  [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]
) {
    uint idx = gid << 2;
    if (idx + 4u <= len) {
        float4 g = *reinterpret_cast<device const float4*>(gate + idx);
        float4 u = *reinterpret_cast<device const float4*>(up + idx);
        *reinterpret_cast<device float4*>(out + idx) = (g / (1.0f + exp(-g))) * u;
    } else {
        for (uint i = idx; i < len; ++i) {
            float g = gate[i];
            out[i] = (g / (1.0f + exp(-g))) * up[i];
        }
    }
}

kernel void kernel_add_inplace(
    device float*       dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint&      len [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= len) return;
    dst[gid] += src[gid];
}

// ---------------------------------------------------------------------------
// Two-stage GPU Argmax with lowest-index tie-breaking & non-finite detection
// Eliminates 512 KB logits memcpy + CPU scan during greedy decode.
// ---------------------------------------------------------------------------
struct ArgmaxOut {
    uint  token_id;
    float logit;
    uint  non_finite;
    uint  _pad;
};

inline bool argmax_better(float v_a, uint i_a, float v_b, uint i_b) {
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

kernel void kernel_argmax_stage1(
    device const float* logits   [[buffer(0)]],
    device float*       part_val [[buffer(1)]],
    device uint*        part_idx [[buffer(2)]],
    device uint*        part_nf  [[buffer(3)]],
    constant uint&      len      [[buffer(4)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    // 256 threadgroups x 256 threads = 65536 stride.
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint  nf = 0u;

    for (uint i = tg_id * 256u + tid; i < len; i += 65536u) {
        float v = logits[i];
        if (!isfinite(v)) {
            nf = 1u;
        } else if (argmax_better(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint  oi = simd_shuffle_down(best_i, offset);
        nf |= simd_shuffle_down(nf, offset);
        if (argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    threadgroup uint  s_nf[8];
    if (lane == 0) {
        s_v[sg_id] = best_v;
        s_i[sg_id] = best_i;
        s_nf[sg_id] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float bv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  bi = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
        uint  bn = (lane < 8u) ? s_nf[lane] : 0u;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(bv, offset);
            uint  oi = simd_shuffle_down(bi, offset);
            bn |= simd_shuffle_down(bn, offset);
            if (argmax_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            part_val[tg_id] = bv;
            part_idx[tg_id] = bi;
            part_nf[tg_id]  = bn;
        }
    }
}

kernel void kernel_argmax_stage2(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device const uint*  part_nf  [[buffer(2)]],
    device ArgmaxOut*   result   [[buffer(3)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    float best_v = part_val[tid];
    uint  best_i = part_idx[tid];
    uint  nf     = part_nf[tid];

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint  oi = simd_shuffle_down(best_i, offset);
        nf |= simd_shuffle_down(nf, offset);
        if (argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    threadgroup uint  s_nf[8];
    if (lane == 0) {
        s_v[sg_id] = best_v;
        s_i[sg_id] = best_i;
        s_nf[sg_id] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float bv = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  bi = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
        uint  bn = (lane < 8u) ? s_nf[lane] : 0u;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(bv, offset);
            uint  oi = simd_shuffle_down(bi, offset);
            bn |= simd_shuffle_down(bn, offset);
            if (argmax_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            result[0].token_id   = (bi == 0xFFFFFFFFu) ? 0u : bi;
            result[0].logit      = bv;
            result[0].non_finite = bn;
            result[0]._pad       = 0u;
        }
    }
}

// ===========================================================================
// Universal Llama / Qwen2.5 / Qwen3 extensions:
//   - Headwise Q/K RMSNorm (Qwen3 BeforeRope & AfterRope + direct KV store)
//   - 2D bias broadcast (Qwen2/2.5 Q/K/V biases)
//   - Coalesced d=128 decode FlashAttention (Qwen3 & Llama-3-8B)
//   - Native zero-copy Q4_K, Q6_K, F16, and BF16 embeddings, decode matvecs,
//     fused Q4_K gate+up+silu, and tiled simdgroup_matrix prefill GEMMs.
// ===========================================================================

struct HeadRmsNormParams {
    uint  n_tokens;
    uint  n_heads;
    uint  head_dim;
    uint  start_pos;
    uint  max_context;
    uint  layer;
    uint  store_to_kv;
    float eps;
};

kernel void kernel_headwise_rms_norm(
    device float*       x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device half*        kv_k    [[buffer(2)]],
    constant HeadRmsNormParams& p [[buffer(3)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint head = tg_pos.x;
    uint tok  = tg_pos.y;
    if (head >= p.n_heads || tok >= p.n_tokens) return;

    ulong base = (ulong(tok) * p.n_heads + head) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = x[base + d];
        sum_sq += v * v;
    }
    float total = simd_sum(sum_sq);
    float rstd = rsqrt(total / float(p.head_dim) + p.eps);

    if (p.store_to_kv != 0u) {
        uint pos = p.start_pos + tok;
        ulong cache_base =
            ((ulong(p.layer) * p.n_heads + head) * p.max_context + pos) * p.head_dim;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = x[base + d] * rstd * weight[d];
            x[base + d] = v;
            kv_k[cache_base + d] = half(v);
        }
    } else {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            x[base + d] = x[base + d] * rstd * weight[d];
        }
    }
}

struct Bias2dParams {
    uint n_tokens;
    uint cols;
};

kernel void kernel_add_bias_2d(
    device float*       data [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant Bias2dParams& p [[buffer(2)]],
    uint2 gid                [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint tok = gid.y;
    if (col >= p.cols || tok >= p.n_tokens) return;
    data[ulong(tok) * p.cols + col] += bias[col];
}

// Coalesced 4-SG online-softmax FlashAttention for decode with head_dim == 128
kernel void kernel_gqa_attention_decode_d128(
    device const float* q       [[buffer(0)]],
    device const half*  kv_k    [[buffer(1)]],
    device const half*  kv_v    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttentionParams& p [[buffer(4)]],
    uint head                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (head >= p.n_heads) return;

    uint n_keys = p.start_pos + 1u;
    uint kv_head = head / (p.n_heads / p.n_kv_heads);

    device const float4* qp = reinterpret_cast<device const float4*>(q + ulong(head) * 128u);
    float4 qv = qp[lane] * p.scale;

    ulong kv_base = (ulong(p.layer) * p.n_kv_heads + kv_head) * p.max_context * 128u;
    device const half4* k_base = reinterpret_cast<device const half4*>(kv_k + kv_base);
    device const half4* v_base = reinterpret_cast<device const half4*>(kv_v + kv_base);

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    for (uint k_pos = sg_id; k_pos < n_keys; k_pos += 4u) {
        ulong row_off = ulong(k_pos) * 32u + lane;
        float4 kv = float4(k_base[row_off]);
        float score = simd_sum(dot(qv, kv));

        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float w = exp(score - m_new);

        float4 vv = float4(v_base[row_off]);
        o_sg = o_sg * alpha + w * vv;
        l_sg = l_sg * alpha + w;
        m_sg = m_new;
    }

    threadgroup float  s_m[4];
    threadgroup float  s_l[4];
    threadgroup float4 s_o[4][32];

    if (lane == 0) {
        s_m[sg_id] = m_sg;
        s_l[sg_id] = l_sg;
    }
    s_o[sg_id][lane] = o_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float m_all = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float w0 = (s_m[0] == -INFINITY) ? 0.0f : exp(s_m[0] - m_all);
        float w1 = (s_m[1] == -INFINITY) ? 0.0f : exp(s_m[1] - m_all);
        float w2 = (s_m[2] == -INFINITY) ? 0.0f : exp(s_m[2] - m_all);
        float w3 = (s_m[3] == -INFINITY) ? 0.0f : exp(s_m[3] - m_all);

        float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        float4 o_all = (s_o[0][lane] * w0 + s_o[1][lane] * w1 +
                        s_o[2][lane] * w2 + s_o[3][lane] * w3) * inv_l;
        device float4* op = reinterpret_cast<device float4*>(out + ulong(head) * 128u);
        op[lane] = o_all;
    }
}

// ---------------------------------------------------------------------------
// Q4_K (144 B / 256 vals), Q6_K (210 B / 256 vals), F16, BF16 helpers
// ---------------------------------------------------------------------------
constant uint Q4_K_BLOCK_BYTES = 144u;
constant uint Q6_K_BLOCK_BYTES = 210u;

inline uchar2 get_scale_min_k4(uint j, device const uchar* scales) {
    if (j < 4u) {
        return uchar2(scales[j] & 63u, scales[j + 4u] & 63u);
    }
    uchar sc = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6) << 4);
    uchar mn = (scales[j + 4u] >> 4)    | ((scales[j]      >> 6) << 4);
    return uchar2(sc, mn);
}

inline float dequant_q4_k_elem(device const uchar* bp, uint idx) {
    float d    = float(*reinterpret_cast<device const half*>(bp));
    float dmin = float(*reinterpret_cast<device const half*>(bp + 2));
    uint chunk = idx >> 6;
    uint sub   = (idx >> 5) & 1u;
    uint l     = idx & 31u;
    uchar2 sm  = get_scale_min_k4(chunk * 2u + sub, bp + 4);
    uchar qb   = bp[16u + chunk * 32u + l];
    uint qv    = (sub == 0u) ? (qb & 0x0Fu) : (qb >> 4);
    return (d * float(sm.x)) * float(qv) - (dmin * float(sm.y));
}

inline float dequant_q6_k_elem(device const uchar* bp, uint idx) {
    float d  = float(*reinterpret_cast<device const half*>(bp + 208));
    uint hf  = idx >> 7;
    uint grp = (idx >> 5) & 3u;
    uint l   = idx & 31u;
    uint is  = l >> 4;
    uint q_off = hf * 64u + ((grp & 1u) != 0u ? 32u : 0u) + l;
    uchar ql_b = bp[q_off];
    uint ql_n  = (grp < 2u) ? (ql_b & 0x0Fu) : (ql_b >> 4);
    uint qh_b  = (bp[128u + hf * 32u + l] >> (grp * 2u)) & 3u;
    int qv     = int(ql_n | (qh_b << 4)) - 32;
    float sc   = float(as_type<char>(bp[192u + hf * 8u + is + grp * 2u]));
    return d * sc * float(qv);
}

inline float bf16_bits_to_float(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// ---------------------------------------------------------------------------
// Embeddings for Q4_K, Q6_K, F16, BF16
// ---------------------------------------------------------------------------
kernel void kernel_embed_q4_k(
    device const uint*  tokens  [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint tok  = gid.y;
    if (elem >= p.embed_dim || tok >= p.n_tokens) return;
    uint sblocks_per_row = p.embed_dim >> 8;
    uint sb = elem >> 8;
    uint idx = elem & 255u;
    uint row = tokens[tok];
    device const uchar* bp =
        weights + p.weight_offset + (ulong(row) * ulong(sblocks_per_row) + ulong(sb)) * Q4_K_BLOCK_BYTES;
    out[ulong(tok) * p.embed_dim + elem] = dequant_q4_k_elem(bp, idx);
}

kernel void kernel_embed_q6_k(
    device const uint*  tokens  [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint tok  = gid.y;
    if (elem >= p.embed_dim || tok >= p.n_tokens) return;
    uint sblocks_per_row = p.embed_dim >> 8;
    uint sb = elem >> 8;
    uint idx = elem & 255u;
    uint row = tokens[tok];
    device const uchar* bp =
        weights + p.weight_offset + (ulong(row) * ulong(sblocks_per_row) + ulong(sb)) * Q6_K_BLOCK_BYTES;
    out[ulong(tok) * p.embed_dim + elem] = dequant_q6_k_elem(bp, idx);
}

kernel void kernel_embed_f16(
    device const uint*  tokens  [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint tok  = gid.y;
    if (elem >= p.embed_dim || tok >= p.n_tokens) return;
    uint row = tokens[tok];
    device const half* wp = reinterpret_cast<device const half*>(weights + p.weight_offset);
    out[ulong(tok) * p.embed_dim + elem] = float(wp[ulong(row) * p.embed_dim + elem]);
}

kernel void kernel_embed_bf16(
    device const uint*  tokens  [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint tok  = gid.y;
    if (elem >= p.embed_dim || tok >= p.n_tokens) return;
    uint row = tokens[tok];
    device const ushort* wp = reinterpret_cast<device const ushort*>(weights + p.weight_offset);
    out[ulong(tok) * p.embed_dim + elem] = bf16_bits_to_float(wp[ulong(row) * p.embed_dim + elem]);
}

// ---------------------------------------------------------------------------
// High-bandwidth Q4_K Decode Matvec:
// 16 lanes/super-block (2 super-blocks/iter), 64-bit ushort4 loads + zero-cost
// as_type<uchar4> + ushort branchless scale decode, NR=4 rows/sg, NSG=2 (64 thr,
// 8 rows/TG), float4 dots (~100 GB/s cold DRAM, overflow-proof on all layers).
// ---------------------------------------------------------------------------
inline uchar4 get_sm4_chunk_u16(uint chunk, device const ushort* sc16) {
    if (chunk < 2u) {
        ushort s0 = sc16[chunk];
        ushort m0 = sc16[chunk + 2u];
        return uchar4(s0 & 63u, m0 & 63u, (s0 >> 8) & 63u, (m0 >> 8) & 63u);
    }
    uint j0 = chunk - 2u;
    ushort hi  = sc16[4u + j0];
    ushort loS = sc16[j0];
    ushort loM = sc16[2u + j0];
    return uchar4(
        (hi & 0x0Fu)         | (((loS >> 6)  & 3u) << 4),
        ((hi >> 4)  & 0x0Fu) | (((loM >> 6)  & 3u) << 4),
        ((hi >> 8)  & 0x0Fu) | (((loS >> 14) & 3u) << 4),
        ((hi >> 12) & 0x0Fu) | (((loM >> 14) & 3u) << 4));
}

inline float dot_q4_k_8b(
    device const uchar* b,
    uint chunk,
    uint l0,
    float4 xl0, float4 xl1, float sum_xl,
    float4 xh0, float4 xh1, float sum_xh
) {
    half2 dm = *reinterpret_cast<device const half2*>(b);
    uchar4 sm = get_sm4_chunk_u16(chunk, reinterpret_cast<device const ushort*>(b + 4));
    ushort4 qs = *reinterpret_cast<device const ushort4*>(b + 16u + chunk * 32u + l0);
    uchar4 q0 = as_type<uchar4>(qs.xy);
    uchar4 q1 = as_type<uchar4>(qs.zw);
    float dl = dot(xl0, float4(q0 & 0x0Fu)) + dot(xl1, float4(q1 & 0x0Fu));
    float dh = dot(xh0, float4(q0 >> 4))    + dot(xh1, float4(q1 >> 4));
    return float(dm.x) * (float(sm.x) * dl + float(sm.z) * dh)
         - float(dm.y) * (float(sm.y) * sum_xl + float(sm.w) * sum_xh);
}

kernel void kernel_matvec_q4_k(
    device const float* x       [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant MatvecParams& p    [[buffer(3)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 2u + sg_id) * 4u;
    if (row0 >= p.out_dim) return;

    uint n_sblocks = p.in_dim >> 8;
    ulong row_bytes = ulong(n_sblocks) * Q4_K_BLOCK_BYTES;
    device const uchar* w0 = weights + p.weight_offset + ulong(row0) * row_bytes;

    uint sb0   = lane >> 4;          // 0 or 1
    uint sub   = lane & 15u;
    uint chunk = sub >> 2;           // 0..3
    uint l0    = (sub & 3u) << 3;    // 0, 8, 16, 24

    if (row0 + 4u <= p.out_dim) {
        device const uchar* w1 = w0 + row_bytes;
        device const uchar* w2 = w1 + row_bytes;
        device const uchar* w3 = w2 + row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        for (uint sb = sb0; sb < n_sblocks; sb += 2u) {
            uint x_lo = (sb << 8) + chunk * 64u + l0;
            float4 xl0 = *reinterpret_cast<device const float4*>(x + x_lo);
            float4 xl1 = *reinterpret_cast<device const float4*>(x + x_lo + 4u);
            float4 xh0 = *reinterpret_cast<device const float4*>(x + x_lo + 32u);
            float4 xh1 = *reinterpret_cast<device const float4*>(x + x_lo + 36u);
            float4 sl = xl0 + xl1, sh = xh0 + xh1;
            float sum_xl = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xh = (sh.x + sh.y) + (sh.z + sh.w);

            ulong sb_off = ulong(sb) * Q4_K_BLOCK_BYTES;
            s0 += dot_q4_k_8b(w0 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            s1 += dot_q4_k_8b(w1 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            s2 += dot_q4_k_8b(w2 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            s3 += dot_q4_k_8b(w3 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
        }

        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (lane == 0) {
            if (p.add_residual != 0u) {
                out[row0 + 0u] += s0; out[row0 + 1u] += s1;
                out[row0 + 2u] += s2; out[row0 + 3u] += s3;
            } else {
                out[row0 + 0u] = s0; out[row0 + 1u] = s1;
                out[row0 + 2u] = s2; out[row0 + 3u] = s3;
            }
        }
    } else {
        uint n_rows = p.out_dim - row0;
        float s[3] = {0.0f, 0.0f, 0.0f};
        for (uint sb = sb0; sb < n_sblocks; sb += 2u) {
            uint x_lo = (sb << 8) + chunk * 64u + l0;
            float4 xl0 = *reinterpret_cast<device const float4*>(x + x_lo);
            float4 xl1 = *reinterpret_cast<device const float4*>(x + x_lo + 4u);
            float4 xh0 = *reinterpret_cast<device const float4*>(x + x_lo + 32u);
            float4 xh1 = *reinterpret_cast<device const float4*>(x + x_lo + 36u);
            float4 sl = xl0 + xl1, sh = xh0 + xh1;
            float sum_xl = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xh = (sh.x + sh.y) + (sh.z + sh.w);
            ulong sb_off = ulong(sb) * Q4_K_BLOCK_BYTES;
            for (uint r = 0; r < n_rows; ++r) {
                s[r] += dot_q4_k_8b(w0 + ulong(r) * row_bytes + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            }
        }
        for (uint r = 0; r < n_rows; ++r) {
            float v = simd_sum(s[r]);
            if (lane == 0) {
                if (p.add_residual != 0u) out[row0 + r] += v;
                else out[row0 + r] = v;
            }
        }
    }
}

// Fused high-bandwidth Q4_K Decode Gate + Up + SiLU*Mul:
// 16 lanes/sb, 2 pairs/sg (4 streams/lane -> same ~100 GB/s as NR=4), 2 sg/TG (64 thr, 4 outputs/TG)
kernel void kernel_matvec_q4_k_gate_up_silu(
    device const float* x       [[buffer(0)]],
    device const uchar* w_gate  [[buffer(1)]],
    device const uchar* w_up    [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant GateUpParams& p    [[buffer(4)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 2u + sg_id) * 2u;
    if (row0 >= p.out_dim) return;

    uint n_sblocks = p.in_dim >> 8;
    ulong row_bytes = ulong(n_sblocks) * Q4_K_BLOCK_BYTES;
    device const uchar* g0 = w_gate + p.gate_offset + ulong(row0) * row_bytes;
    device const uchar* u0 = w_up   + p.up_offset   + ulong(row0) * row_bytes;

    uint sb0   = lane >> 4;
    uint sub   = lane & 15u;
    uint chunk = sub >> 2;
    uint l0    = (sub & 3u) << 3;

    if (row0 + 2u <= p.out_dim) {
        device const uchar* g1 = g0 + row_bytes;
        device const uchar* u1 = u0 + row_bytes;
        float sg0 = 0.0f, su0 = 0.0f, sg1 = 0.0f, su1 = 0.0f;
        for (uint sb = sb0; sb < n_sblocks; sb += 2u) {
            uint x_lo = (sb << 8) + chunk * 64u + l0;
            float4 xl0 = *reinterpret_cast<device const float4*>(x + x_lo);
            float4 xl1 = *reinterpret_cast<device const float4*>(x + x_lo + 4u);
            float4 xh0 = *reinterpret_cast<device const float4*>(x + x_lo + 32u);
            float4 xh1 = *reinterpret_cast<device const float4*>(x + x_lo + 36u);
            float4 sl = xl0 + xl1, sh = xh0 + xh1;
            float sum_xl = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xh = (sh.x + sh.y) + (sh.z + sh.w);

            ulong sb_off = ulong(sb) * Q4_K_BLOCK_BYTES;
            sg0 += dot_q4_k_8b(g0 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            su0 += dot_q4_k_8b(u0 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            sg1 += dot_q4_k_8b(g1 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            su1 += dot_q4_k_8b(u1 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
        }
        sg0 = simd_sum(sg0); su0 = simd_sum(su0); sg1 = simd_sum(sg1); su1 = simd_sum(su1);
        if (lane == 0) {
            out[row0 + 0u] = (sg0 / (1.0f + exp(-sg0))) * su0;
            out[row0 + 1u] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    } else {
        float sg0 = 0.0f, su0 = 0.0f;
        for (uint sb = sb0; sb < n_sblocks; sb += 2u) {
            uint x_lo = (sb << 8) + chunk * 64u + l0;
            float4 xl0 = *reinterpret_cast<device const float4*>(x + x_lo);
            float4 xl1 = *reinterpret_cast<device const float4*>(x + x_lo + 4u);
            float4 xh0 = *reinterpret_cast<device const float4*>(x + x_lo + 32u);
            float4 xh1 = *reinterpret_cast<device const float4*>(x + x_lo + 36u);
            float4 sl = xl0 + xl1, sh = xh0 + xh1;
            float sum_xl = (sl.x + sl.y) + (sl.z + sl.w);
            float sum_xh = (sh.x + sh.y) + (sh.z + sh.w);
            ulong sb_off = ulong(sb) * Q4_K_BLOCK_BYTES;
            sg0 += dot_q4_k_8b(g0 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
            su0 += dot_q4_k_8b(u0 + sb_off, chunk, l0, xl0, xl1, sum_xl, xh0, xh1, sum_xh);
        }
        sg0 = simd_sum(sg0); su0 = simd_sum(su0);
        if (lane == 0) {
            out[row0] = (sg0 / (1.0f + exp(-sg0))) * su0;
        }
    }
}

// ---------------------------------------------------------------------------
// High-bandwidth 2B-aligned Q6_K Decode Matvec:
// 16 lanes/super-block (2 super-blocks/iter), 1 sg/TG (32 thr), NR=4 rows/sg
// -> 4 rows/TG, ushort 2B-aligned loads + as_type<uchar4>, float4 dots (~96 GB/s).
// ---------------------------------------------------------------------------
inline float dot_q6_k_8b(
    device const uchar* b,
    uint hf,
    uint grp_pair,
    uint l0,
    uint is,
    float4 x_lo0, float4 x_lo1,
    float4 x_hi0, float4 x_hi1
) {
    float d = float(*reinterpret_cast<device const half*>(b + 208));
    uint s_off = 192u + hf * 8u + is + grp_pair * 2u;
    float sc_lo = d * float(as_type<char>(b[s_off]));
    float sc_hi = d * float(as_type<char>(b[s_off + 4u]));

    device const ushort* qlp = reinterpret_cast<device const ushort*>(b + hf * 64u + grp_pair * 32u + l0);
    device const ushort* qhp = reinterpret_cast<device const ushort*>(b + 128u + hf * 32u + l0);
    uchar4 qla = as_type<uchar4>(ushort2(qlp[0], qlp[1]));
    uchar4 qlb = as_type<uchar4>(ushort2(qlp[2], qlp[3]));
    uchar4 qha = as_type<uchar4>(ushort2(qhp[0], qhp[1]));
    uchar4 qhb = as_type<uchar4>(ushort2(qhp[2], qhp[3]));
    uint sh_lo = grp_pair * 2u;
    uint sh_hi = sh_lo + 4u;

    float4 q0a = float4(short4((qla & 0x0Fu) | (((qha >> sh_lo) & 3u) << 4)) - 32);
    float4 q0b = float4(short4((qlb & 0x0Fu) | (((qhb >> sh_lo) & 3u) << 4)) - 32);
    float4 q1a = float4(short4((qla >> 4)    | (((qha >> sh_hi) & 3u) << 4)) - 32);
    float4 q1b = float4(short4((qlb >> 4)    | (((qhb >> sh_hi) & 3u) << 4)) - 32);
    return sc_lo * (dot(x_lo0, q0a) + dot(x_lo1, q0b))
         + sc_hi * (dot(x_hi0, q1a) + dot(x_hi1, q1b));
}

kernel void kernel_matvec_q6_k(
    device const float* x       [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant MatvecParams& p    [[buffer(3)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row0 = tg_id * 4u;
    if (row0 >= p.out_dim) return;

    uint n_sblocks = p.in_dim >> 8;
    ulong row_bytes = ulong(n_sblocks) * Q6_K_BLOCK_BYTES;
    device const uchar* w0 = weights + p.weight_offset + ulong(row0) * row_bytes;

    uint sb0      = lane >> 4;           // 0 or 1
    uint sub      = lane & 15u;
    uint hf       = sub >> 3;            // 0 or 1
    uint grp_pair = (sub >> 2) & 1u;     // 0 or 1
    uint l0       = (sub & 3u) << 3;     // 0, 8, 16, 24
    uint is       = l0 >> 4;             // 0 or 1

    if (row0 + 4u <= p.out_dim) {
        device const uchar* w1 = w0 + row_bytes;
        device const uchar* w2 = w1 + row_bytes;
        device const uchar* w3 = w2 + row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        for (uint sb = sb0; sb < n_sblocks; sb += 2u) {
            uint y_lo = (sb << 8) + hf * 128u + grp_pair * 32u + l0;
            float4 x_lo0 = *reinterpret_cast<device const float4*>(x + y_lo);
            float4 x_lo1 = *reinterpret_cast<device const float4*>(x + y_lo + 4u);
            float4 x_hi0 = *reinterpret_cast<device const float4*>(x + y_lo + 64u);
            float4 x_hi1 = *reinterpret_cast<device const float4*>(x + y_lo + 68u);

            ulong sb_off = ulong(sb) * Q6_K_BLOCK_BYTES;
            s0 += dot_q6_k_8b(w0 + sb_off, hf, grp_pair, l0, is, x_lo0, x_lo1, x_hi0, x_hi1);
            s1 += dot_q6_k_8b(w1 + sb_off, hf, grp_pair, l0, is, x_lo0, x_lo1, x_hi0, x_hi1);
            s2 += dot_q6_k_8b(w2 + sb_off, hf, grp_pair, l0, is, x_lo0, x_lo1, x_hi0, x_hi1);
            s3 += dot_q6_k_8b(w3 + sb_off, hf, grp_pair, l0, is, x_lo0, x_lo1, x_hi0, x_hi1);
        }

        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (lane == 0) {
            if (p.add_residual != 0u) {
                out[row0 + 0u] += s0; out[row0 + 1u] += s1;
                out[row0 + 2u] += s2; out[row0 + 3u] += s3;
            } else {
                out[row0 + 0u] = s0; out[row0 + 1u] = s1;
                out[row0 + 2u] = s2; out[row0 + 3u] = s3;
            }
        }
    } else {
        uint n_rows = p.out_dim - row0;
        float s[3] = {0.0f, 0.0f, 0.0f};
        for (uint sb = sb0; sb < n_sblocks; sb += 2u) {
            uint y_lo = (sb << 8) + hf * 128u + grp_pair * 32u + l0;
            float4 x_lo0 = *reinterpret_cast<device const float4*>(x + y_lo);
            float4 x_lo1 = *reinterpret_cast<device const float4*>(x + y_lo + 4u);
            float4 x_hi0 = *reinterpret_cast<device const float4*>(x + y_lo + 64u);
            float4 x_hi1 = *reinterpret_cast<device const float4*>(x + y_lo + 68u);
            ulong sb_off = ulong(sb) * Q6_K_BLOCK_BYTES;
            for (uint r = 0; r < n_rows; ++r) {
                s[r] += dot_q6_k_8b(w0 + ulong(r) * row_bytes + sb_off, hf, grp_pair, l0, is, x_lo0, x_lo1, x_hi0, x_hi1);
            }
        }
        for (uint r = 0; r < n_rows; ++r) {
            float v = simd_sum(s[r]);
            if (lane == 0) {
                if (p.add_residual != 0u) out[row0 + r] += v;
                else out[row0 + r] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// F16 / BF16 Decode Matvec: 4 sg/TG (128 threads), NR=2 rows/sg (8 rows/TG)
// ---------------------------------------------------------------------------
kernel void kernel_matvec_f16(
    device const float* x       [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant MatvecParams& p    [[buffer(3)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 4u + sg_id) * 2u;
    if (row0 >= p.out_dim) return;
    device const half* wp = reinterpret_cast<device const half*>(weights + p.weight_offset);
    uint k4 = p.in_dim >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    if (row0 + 2u <= p.out_dim) {
        device const half4* w0 = reinterpret_cast<device const half4*>(wp + ulong(row0) * p.in_dim);
        device const half4* w1 = reinterpret_cast<device const half4*>(wp + ulong(row0 + 1u) * p.in_dim);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            s0 += dot(xv, float4(w0[i]));
            s1 += dot(xv, float4(w1[i]));
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1);
        if (lane == 0) {
            if (p.add_residual != 0u) { out[row0] += s0; out[row0 + 1u] += s1; }
            else                      { out[row0]  = s0; out[row0 + 1u]  = s1; }
        }
    } else {
        device const half4* w0 = reinterpret_cast<device const half4*>(wp + ulong(row0) * p.in_dim);
        float s0 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) s0 += dot(x4[i], float4(w0[i]));
        s0 = simd_sum(s0);
        if (lane == 0) {
            if (p.add_residual != 0u) out[row0] += s0;
            else out[row0] = s0;
        }
    }
}

kernel void kernel_matvec_bf16(
    device const float* x       [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant MatvecParams& p    [[buffer(3)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id * 4u + sg_id) * 2u;
    if (row0 >= p.out_dim) return;
    device const ushort* wp = reinterpret_cast<device const ushort*>(weights + p.weight_offset);
    uint k4 = p.in_dim >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    if (row0 + 2u <= p.out_dim) {
        device const ushort4* w0 = reinterpret_cast<device const ushort4*>(wp + ulong(row0) * p.in_dim);
        device const ushort4* w1 = reinterpret_cast<device const ushort4*>(wp + ulong(row0 + 1u) * p.in_dim);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            ushort4 b0 = w0[i];
            ushort4 b1 = w1[i];
            float4 f0 = float4(bf16_bits_to_float(b0.x), bf16_bits_to_float(b0.y),
                               bf16_bits_to_float(b0.z), bf16_bits_to_float(b0.w));
            float4 f1 = float4(bf16_bits_to_float(b1.x), bf16_bits_to_float(b1.y),
                               bf16_bits_to_float(b1.z), bf16_bits_to_float(b1.w));
            s0 += dot(xv, f0);
            s1 += dot(xv, f1);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1);
        if (lane == 0) {
            if (p.add_residual != 0u) { out[row0] += s0; out[row0 + 1u] += s1; }
            else                      { out[row0]  = s0; out[row0 + 1u]  = s1; }
        }
    } else {
        device const ushort4* w0 = reinterpret_cast<device const ushort4*>(wp + ulong(row0) * p.in_dim);
        float s0 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            ushort4 b0 = w0[i];
            float4 f0 = float4(bf16_bits_to_float(b0.x), bf16_bits_to_float(b0.y),
                               bf16_bits_to_float(b0.z), bf16_bits_to_float(b0.w));
            s0 += dot(x4[i], f0);
        }
        s0 = simd_sum(s0);
        if (lane == 0) {
            if (p.add_residual != 0u) out[row0] += s0;
            else out[row0] = s0;
        }
    }
}

// ---------------------------------------------------------------------------
// Tiled simdgroup_matrix Prefill GEMMs (64x64x32, S=40, fused add_residual)
// for Q4_K, Q6_K, and F16/BF16 (MatmulParams.add_residual bit 0 = add_residual,
// bit 1 = is_bf16 for half kernel).
// ---------------------------------------------------------------------------
kernel void kernel_matmul_q4_k_prefill_64x64(
    device const float* A       [[buffer(0)]],
    device const uchar* B       [[buffer(1)]],
    device float*       C       [[buffer(2)]],
    constant MatmulParams& p    [[buffer(3)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sg_id                 [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_pos.y * 64u;
    uint n0 = tg_pos.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint S = 40u;
    threadgroup half sA[64 * S];
    threadgroup half sB[64 * S];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;
    uint load_row = tid >> 2;
    uint load_col = (tid & 3u) << 3;

    uint n_blocks = p.K >> 5;
    uint n_sblocks = p.K >> 8;
    ulong row_bytes = ulong(n_sblocks) * Q4_K_BLOCK_BYTES;

    bool full_tile = (m0 + 64u <= p.M) && (n0 + 64u <= p.N);
    bool valid_a = (m0 + load_row) < p.M;
    bool valid_b = (n0 + load_row) < p.N;
    bool add_res = (p.add_residual & 1u) != 0u;

    device const float* a_row = A + ulong(m0 + load_row) * p.K + load_col;
    device const uchar* b_row = B + p.weight_offset + ulong(n0 + load_row) * row_bytes;
    threadgroup half4* da4 = reinterpret_cast<threadgroup half4*>(sA + load_row * S + load_col);
    threadgroup half4* db4 = reinterpret_cast<threadgroup half4*>(sB + load_row * S + load_col);

    simdgroup_float8x8 acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13;
    if (full_tile && add_res) {
        device const float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device const float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_load(acc00, c0 +  0u, p.N); simdgroup_load(acc01, c0 +  8u, p.N);
        simdgroup_load(acc02, c0 + 16u, p.N); simdgroup_load(acc03, c0 + 24u, p.N);
        simdgroup_load(acc10, c1 +  0u, p.N); simdgroup_load(acc11, c1 +  8u, p.N);
        simdgroup_load(acc12, c1 + 16u, p.N); simdgroup_load(acc13, c1 + 24u, p.N);
    } else {
        acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint blk = 0; blk < n_blocks; ++blk) {
        if (valid_a) {
            device const float4* ap4 = reinterpret_cast<device const float4*>(a_row + (blk << 5));
            da4[0] = half4(ap4[0]);
            da4[1] = half4(ap4[1]);
        } else {
            da4[0] = half4(0.0h);
            da4[1] = half4(0.0h);
        }

        if (valid_b) {
            uint sb = blk >> 3;
            uint sub_in_sb = blk & 7u;
            uint chunk = sub_in_sb >> 1;
            uint hi_nib = sub_in_sb & 1u;
            device const uchar* bp = b_row + ulong(sb) * Q4_K_BLOCK_BYTES;
            half d = *reinterpret_cast<device const half*>(bp);
            half dmin = *reinterpret_cast<device const half*>(bp + 2);
            uchar2 sm = get_scale_min_k4(sub_in_sb, bp + 4);
            half dl = d * half(sm.x);
            half ml = dmin * half(sm.y);
            device const uchar* qp = bp + 16u + chunk * 32u + load_col;
            if (hi_nib == 0u) {
                db4[0] = half4(qp[0] & 0x0Fu, qp[1] & 0x0Fu, qp[2] & 0x0Fu, qp[3] & 0x0Fu) * dl - ml;
                db4[1] = half4(qp[4] & 0x0Fu, qp[5] & 0x0Fu, qp[6] & 0x0Fu, qp[7] & 0x0Fu) * dl - ml;
            } else {
                db4[0] = half4(qp[0] >> 4, qp[1] >> 4, qp[2] >> 4, qp[3] >> 4) * dl - ml;
                db4[1] = half4(qp[4] >> 4, qp[5] >> 4, qp[6] >> 4, qp[7] >> 4) * dl - ml;
            }
        } else {
            db4[0] = half4(0.0h);
            db4[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, sA + (sg_m + 0u) * S + kk, S);
            simdgroup_load(mA1, sA + (sg_m + 8u) * S + kk, S);
            simdgroup_load(mB0, sB + (sg_n +  0u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_n +  8u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB2, sB + (sg_n + 16u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB3, sB + (sg_n + 24u) * S + kk, S, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, mA0, mB0, acc00);
            simdgroup_multiply_accumulate(acc01, mA0, mB1, acc01);
            simdgroup_multiply_accumulate(acc02, mA0, mB2, acc02);
            simdgroup_multiply_accumulate(acc03, mA0, mB3, acc03);
            simdgroup_multiply_accumulate(acc10, mA1, mB0, acc10);
            simdgroup_multiply_accumulate(acc11, mA1, mB1, acc11);
            simdgroup_multiply_accumulate(acc12, mA1, mB2, acc12);
            simdgroup_multiply_accumulate(acc13, mA1, mB3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_tile) {
        device float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_store(acc00, c0 +  0u, p.N); simdgroup_store(acc01, c0 +  8u, p.N);
        simdgroup_store(acc02, c0 + 16u, p.N); simdgroup_store(acc03, c0 + 24u, p.N);
        simdgroup_store(acc10, c1 +  0u, p.N); simdgroup_store(acc11, c1 +  8u, p.N);
        simdgroup_store(acc12, c1 + 16u, p.N); simdgroup_store(acc13, c1 + 24u, p.N);
        return;
    }

    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sA);
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        if ((sg_id & 1u) == half_idx) {
            simdgroup_store(acc00, sC + (sg_m + 0u) * 32u +  0u, 32u);
            simdgroup_store(acc01, sC + (sg_m + 0u) * 32u +  8u, 32u);
            simdgroup_store(acc02, sC + (sg_m + 0u) * 32u + 16u, 32u);
            simdgroup_store(acc03, sC + (sg_m + 0u) * 32u + 24u, 32u);
            simdgroup_store(acc10, sC + (sg_m + 8u) * 32u +  0u, 32u);
            simdgroup_store(acc11, sC + (sg_m + 8u) * 32u +  8u, 32u);
            simdgroup_store(acc12, sC + (sg_m + 8u) * 32u + 16u, 32u);
            simdgroup_store(acc13, sC + (sg_m + 8u) * 32u + 24u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_idx * 32u + load_col;
        if (valid_a && col_base < p.N) {
            device float* cp = C + ulong(m0 + load_row) * p.N + col_base;
            threadgroup const float* sc = sC + load_row * 32u + load_col;
            uint remain = min(8u, p.N - col_base);
            if (add_res) {
                for (uint j = 0; j < remain; ++j) cp[j] += sc[j];
            } else {
                for (uint j = 0; j < remain; ++j) cp[j] = sc[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_matmul_q6_k_prefill_64x64(
    device const float* A       [[buffer(0)]],
    device const uchar* B       [[buffer(1)]],
    device float*       C       [[buffer(2)]],
    constant MatmulParams& p    [[buffer(3)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sg_id                 [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_pos.y * 64u;
    uint n0 = tg_pos.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint S = 40u;
    threadgroup half sA[64 * S];
    threadgroup half sB[64 * S];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;
    uint load_row = tid >> 2;
    uint load_col = (tid & 3u) << 3;

    uint n_blocks = p.K >> 5;
    uint n_sblocks = p.K >> 8;
    ulong row_bytes = ulong(n_sblocks) * Q6_K_BLOCK_BYTES;

    bool full_tile = (m0 + 64u <= p.M) && (n0 + 64u <= p.N);
    bool valid_a = (m0 + load_row) < p.M;
    bool valid_b = (n0 + load_row) < p.N;
    bool add_res = (p.add_residual & 1u) != 0u;

    device const float* a_row = A + ulong(m0 + load_row) * p.K + load_col;
    device const uchar* b_row = B + p.weight_offset + ulong(n0 + load_row) * row_bytes;
    threadgroup half4* da4 = reinterpret_cast<threadgroup half4*>(sA + load_row * S + load_col);
    threadgroup half4* db4 = reinterpret_cast<threadgroup half4*>(sB + load_row * S + load_col);

    simdgroup_float8x8 acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13;
    if (full_tile && add_res) {
        device const float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device const float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_load(acc00, c0 +  0u, p.N); simdgroup_load(acc01, c0 +  8u, p.N);
        simdgroup_load(acc02, c0 + 16u, p.N); simdgroup_load(acc03, c0 + 24u, p.N);
        simdgroup_load(acc10, c1 +  0u, p.N); simdgroup_load(acc11, c1 +  8u, p.N);
        simdgroup_load(acc12, c1 + 16u, p.N); simdgroup_load(acc13, c1 + 24u, p.N);
    } else {
        acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint blk = 0; blk < n_blocks; ++blk) {
        if (valid_a) {
            device const float4* ap4 = reinterpret_cast<device const float4*>(a_row + (blk << 5));
            da4[0] = half4(ap4[0]);
            da4[1] = half4(ap4[1]);
        } else {
            da4[0] = half4(0.0h);
            da4[1] = half4(0.0h);
        }

        if (valid_b) {
            uint sb = blk >> 3;
            uint sub_in_sb = blk & 7u;
            uint hf = sub_in_sb >> 2;
            uint grp = sub_in_sb & 3u;
            uint is = load_col >> 4; // 0 for col 0/8, 1 for col 16/24 (constant across all 8 elems!)
            device const uchar* bp = b_row + ulong(sb) * Q6_K_BLOCK_BYTES;
            half d = *reinterpret_cast<device const half*>(bp + 208);
            half sc = d * half(as_type<char>(bp[192u + hf * 8u + is + grp * 2u]));
            device const uchar* qlp = bp + hf * 64u + ((grp & 1u) != 0u ? 32u : 0u) + load_col;
            device const uchar* qhp = bp + 128u + hf * 32u + load_col;
            uint qh_shift = grp * 2u;
            half vals[8];
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                uint ql_n = (grp < 2u) ? (qlp[j] & 0x0Fu) : (qlp[j] >> 4);
                uint qh_b = (qhp[j] >> qh_shift) & 3u;
                vals[j] = half(int(ql_n | (qh_b << 4)) - 32) * sc;
            }
            db4[0] = half4(vals[0], vals[1], vals[2], vals[3]);
            db4[1] = half4(vals[4], vals[5], vals[6], vals[7]);
        } else {
            db4[0] = half4(0.0h);
            db4[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, sA + (sg_m + 0u) * S + kk, S);
            simdgroup_load(mA1, sA + (sg_m + 8u) * S + kk, S);
            simdgroup_load(mB0, sB + (sg_n +  0u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_n +  8u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB2, sB + (sg_n + 16u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB3, sB + (sg_n + 24u) * S + kk, S, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, mA0, mB0, acc00);
            simdgroup_multiply_accumulate(acc01, mA0, mB1, acc01);
            simdgroup_multiply_accumulate(acc02, mA0, mB2, acc02);
            simdgroup_multiply_accumulate(acc03, mA0, mB3, acc03);
            simdgroup_multiply_accumulate(acc10, mA1, mB0, acc10);
            simdgroup_multiply_accumulate(acc11, mA1, mB1, acc11);
            simdgroup_multiply_accumulate(acc12, mA1, mB2, acc12);
            simdgroup_multiply_accumulate(acc13, mA1, mB3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_tile) {
        device float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_store(acc00, c0 +  0u, p.N); simdgroup_store(acc01, c0 +  8u, p.N);
        simdgroup_store(acc02, c0 + 16u, p.N); simdgroup_store(acc03, c0 + 24u, p.N);
        simdgroup_store(acc10, c1 +  0u, p.N); simdgroup_store(acc11, c1 +  8u, p.N);
        simdgroup_store(acc12, c1 + 16u, p.N); simdgroup_store(acc13, c1 + 24u, p.N);
        return;
    }

    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sA);
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        if ((sg_id & 1u) == half_idx) {
            simdgroup_store(acc00, sC + (sg_m + 0u) * 32u +  0u, 32u);
            simdgroup_store(acc01, sC + (sg_m + 0u) * 32u +  8u, 32u);
            simdgroup_store(acc02, sC + (sg_m + 0u) * 32u + 16u, 32u);
            simdgroup_store(acc03, sC + (sg_m + 0u) * 32u + 24u, 32u);
            simdgroup_store(acc10, sC + (sg_m + 8u) * 32u +  0u, 32u);
            simdgroup_store(acc11, sC + (sg_m + 8u) * 32u +  8u, 32u);
            simdgroup_store(acc12, sC + (sg_m + 8u) * 32u + 16u, 32u);
            simdgroup_store(acc13, sC + (sg_m + 8u) * 32u + 24u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_idx * 32u + load_col;
        if (valid_a && col_base < p.N) {
            device float* cp = C + ulong(m0 + load_row) * p.N + col_base;
            threadgroup const float* sc = sC + load_row * 32u + load_col;
            uint remain = min(8u, p.N - col_base);
            if (add_res) {
                for (uint j = 0; j < remain; ++j) cp[j] += sc[j];
            } else {
                for (uint j = 0; j < remain; ++j) cp[j] = sc[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_matmul_half_prefill_64x64(
    device const float* A       [[buffer(0)]],
    device const uchar* B       [[buffer(1)]],
    device float*       C       [[buffer(2)]],
    constant MatmulParams& p    [[buffer(3)]],
    uint2 tg_pos                [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sg_id                 [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tg_pos.y * 64u;
    uint n0 = tg_pos.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint S = 40u;
    threadgroup half sA[64 * S];
    threadgroup half sB[64 * S];

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;
    uint load_row = tid >> 2;
    uint load_col = (tid & 3u) << 3;

    uint n_blocks = p.K >> 5;
    bool full_tile = (m0 + 64u <= p.M) && (n0 + 64u <= p.N);
    bool valid_a = (m0 + load_row) < p.M;
    bool valid_b = (n0 + load_row) < p.N;
    bool add_res = (p.add_residual & 1u) != 0u;
    bool is_bf16 = (p.add_residual & 2u) != 0u;

    device const float* a_row = A + ulong(m0 + load_row) * p.K + load_col;
    device const uchar* b_row = B + p.weight_offset + (ulong(n0 + load_row) * p.K + load_col) * 2ul;
    threadgroup half4* da4 = reinterpret_cast<threadgroup half4*>(sA + load_row * S + load_col);
    threadgroup half4* db4 = reinterpret_cast<threadgroup half4*>(sB + load_row * S + load_col);

    simdgroup_float8x8 acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13;
    if (full_tile && add_res) {
        device const float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device const float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_load(acc00, c0 +  0u, p.N); simdgroup_load(acc01, c0 +  8u, p.N);
        simdgroup_load(acc02, c0 + 16u, p.N); simdgroup_load(acc03, c0 + 24u, p.N);
        simdgroup_load(acc10, c1 +  0u, p.N); simdgroup_load(acc11, c1 +  8u, p.N);
        simdgroup_load(acc12, c1 + 16u, p.N); simdgroup_load(acc13, c1 + 24u, p.N);
    } else {
        acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint blk = 0; blk < n_blocks; ++blk) {
        if (valid_a) {
            device const float4* ap4 = reinterpret_cast<device const float4*>(a_row + (blk << 5));
            da4[0] = half4(ap4[0]);
            da4[1] = half4(ap4[1]);
        } else {
            da4[0] = half4(0.0h);
            da4[1] = half4(0.0h);
        }

        if (valid_b) {
            device const uchar* bp = b_row + ulong(blk << 5) * 2ul;
            if (is_bf16) {
                device const ushort4* up = reinterpret_cast<device const ushort4*>(bp);
                ushort4 u0 = up[0], u1 = up[1];
                db4[0] = half4(bf16_bits_to_float(u0.x), bf16_bits_to_float(u0.y),
                               bf16_bits_to_float(u0.z), bf16_bits_to_float(u0.w));
                db4[1] = half4(bf16_bits_to_float(u1.x), bf16_bits_to_float(u1.y),
                               bf16_bits_to_float(u1.z), bf16_bits_to_float(u1.w));
            } else {
                device const half4* hp = reinterpret_cast<device const half4*>(bp);
                db4[0] = hp[0];
                db4[1] = hp[1];
            }
        } else {
            db4[0] = half4(0.0h);
            db4[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mA0, mA1, mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, sA + (sg_m + 0u) * S + kk, S);
            simdgroup_load(mA1, sA + (sg_m + 8u) * S + kk, S);
            simdgroup_load(mB0, sB + (sg_n +  0u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_n +  8u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB2, sB + (sg_n + 16u) * S + kk, S, ulong2(0, 0), true);
            simdgroup_load(mB3, sB + (sg_n + 24u) * S + kk, S, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, mA0, mB0, acc00);
            simdgroup_multiply_accumulate(acc01, mA0, mB1, acc01);
            simdgroup_multiply_accumulate(acc02, mA0, mB2, acc02);
            simdgroup_multiply_accumulate(acc03, mA0, mB3, acc03);
            simdgroup_multiply_accumulate(acc10, mA1, mB0, acc10);
            simdgroup_multiply_accumulate(acc11, mA1, mB1, acc11);
            simdgroup_multiply_accumulate(acc12, mA1, mB2, acc12);
            simdgroup_multiply_accumulate(acc13, mA1, mB3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_tile) {
        device float* c0 = C + ulong(m0 + sg_m + 0u) * p.N + n0 + sg_n;
        device float* c1 = C + ulong(m0 + sg_m + 8u) * p.N + n0 + sg_n;
        simdgroup_store(acc00, c0 +  0u, p.N); simdgroup_store(acc01, c0 +  8u, p.N);
        simdgroup_store(acc02, c0 + 16u, p.N); simdgroup_store(acc03, c0 + 24u, p.N);
        simdgroup_store(acc10, c1 +  0u, p.N); simdgroup_store(acc11, c1 +  8u, p.N);
        simdgroup_store(acc12, c1 + 16u, p.N); simdgroup_store(acc13, c1 + 24u, p.N);
        return;
    }

    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sA);
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        if ((sg_id & 1u) == half_idx) {
            simdgroup_store(acc00, sC + (sg_m + 0u) * 32u +  0u, 32u);
            simdgroup_store(acc01, sC + (sg_m + 0u) * 32u +  8u, 32u);
            simdgroup_store(acc02, sC + (sg_m + 0u) * 32u + 16u, 32u);
            simdgroup_store(acc03, sC + (sg_m + 0u) * 32u + 24u, 32u);
            simdgroup_store(acc10, sC + (sg_m + 8u) * 32u +  0u, 32u);
            simdgroup_store(acc11, sC + (sg_m + 8u) * 32u +  8u, 32u);
            simdgroup_store(acc12, sC + (sg_m + 8u) * 32u + 16u, 32u);
            simdgroup_store(acc13, sC + (sg_m + 8u) * 32u + 24u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint col_base = n0 + half_idx * 32u + load_col;
        if (valid_a && col_base < p.N) {
            device float* cp = C + ulong(m0 + load_row) * p.N + col_base;
            threadgroup const float* sc = sC + load_row * 32u + load_col;
            uint remain = min(8u, p.N - col_base);
            if (add_res) {
                for (uint j = 0; j < remain; ++j) cp[j] += sc[j];
            } else {
                for (uint j = 0; j < remain; ++j) cp[j] = sc[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
