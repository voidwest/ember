#include "q8_kernels.hpp"

#if defined(__aarch64__)

#include <arm_neon.h>
#include <cmath>
#include <cstring>

namespace {

constexpr std::size_t kQ8BlockSize = 32;
constexpr std::size_t kQ8TypeSize = 34;

[[gnu::always_inline]] inline float load_f16_scale(const uint8_t* ptr) noexcept {
    __fp16 h;
    std::memcpy(&h, ptr, sizeof(h));
    return static_cast<float>(h);
}

[[gnu::always_inline]] inline float32x4_t load_4_f16_scales_contiguous(const uint8_t* ptr) noexcept {
    float16x4_t h;
    std::memcpy(&h, ptr, sizeof(h));
    return vcvt_f32_f16(h);
}

// ---------------------------------------------------------------------------
// Prefill Q8_0 GEMM: zero-spill half-block split C=2 x G=4 micro-kernel
// ---------------------------------------------------------------------------
//
// Splitting each 32-quant block into two 16-quant passes keeps only `C` weight
// registers live at once instead of `2*C`, allowing `C=2, G=4` (16 rows x 2
// cols = 32 outputs, 8 accumulators + 8 dots + 2 weights + 4 activations = 22
// NEON registers -> zero stack spills) with 4x weight reuse and 2x activation
// reuse. Every `(row, col)` computes `sum += (f32(dot) * ws) * xs` in ascending
// block order with `-ffp-contract=off` (bit-identical to the scalar oracle).
template <std::size_t C, std::size_t G>
[[gnu::always_inline]] inline void q8_gemm_tile(
    const EmberQ8x4Block* __restrict__ packed,
    std::size_t blocks,
    const uint8_t* __restrict__ w_base,
    std::size_t row_bytes,
    float32x4_t acc[C][G]
) noexcept {
    for (std::size_t c = 0; c < C; ++c) {
        for (std::size_t g = 0; g < G; ++g) {
            acc[c][g] = vdupq_n_f32(0.0f);
        }
    }

    const int32x4_t zero = vdupq_n_s32(0);

    for (std::size_t b = 0; b < blocks; ++b) {
        int32x4_t dot[C][G];

        // First 16 quants of block `b`: load w0[0..C] once, reuse across all G.
        {
            int8x16_t w0[C];
            for (std::size_t c = 0; c < C; ++c) {
                const uint8_t* wp = w_base + c * row_bytes + b * kQ8TypeSize;
                w0[c] = vld1q_s8(reinterpret_cast<const int8_t*>(wp + 2));
            }
            for (std::size_t g = 0; g < G; ++g) {
                const int8_t* q = packed[g * blocks + b].quants;
                const int8x16_t x0 = vld1q_s8(q + 0);
                const int8x16_t x1 = vld1q_s8(q + 16);
                const int8x16_t x2 = vld1q_s8(q + 32);
                const int8x16_t x3 = vld1q_s8(q + 48);
                for (std::size_t c = 0; c < C; ++c) {
                    int32x4_t d = vdotq_laneq_s32(zero, x0, w0[c], 0);
                    d = vdotq_laneq_s32(d, x1, w0[c], 1);
                    d = vdotq_laneq_s32(d, x2, w0[c], 2);
                    dot[c][g] = vdotq_laneq_s32(d, x3, w0[c], 3);
                }
            }
        }

        // Second 16 quants + scale & accumulate.
        {
            int8x16_t w1[C];
            float ws[C];
            for (std::size_t c = 0; c < C; ++c) {
                const uint8_t* wp = w_base + c * row_bytes + b * kQ8TypeSize;
                ws[c] = load_f16_scale(wp);
                w1[c] = vld1q_s8(reinterpret_cast<const int8_t*>(wp + 18));
            }
            for (std::size_t g = 0; g < G; ++g) {
                const EmberQ8x4Block& xb = packed[g * blocks + b];
                const int8_t* q = xb.quants;
                const int8x16_t x4 = vld1q_s8(q + 64);
                const int8x16_t x5 = vld1q_s8(q + 80);
                const int8x16_t x6 = vld1q_s8(q + 96);
                const int8x16_t x7 = vld1q_s8(q + 112);
                const float32x4_t xs = vld1q_f32(xb.scales);
                for (std::size_t c = 0; c < C; ++c) {
                    int32x4_t d = vdotq_laneq_s32(dot[c][g], x4, w1[c], 0);
                    d = vdotq_laneq_s32(d, x5, w1[c], 1);
                    d = vdotq_laneq_s32(d, x6, w1[c], 2);
                    d = vdotq_laneq_s32(d, x7, w1[c], 3);

                    const float32x4_t fdot = vcvtq_f32_s32(d);
                    const float32x4_t scaled = vmulq_f32(vmulq_n_f32(fdot, ws[c]), xs);
                    acc[c][g] = vaddq_f32(acc[c][g], scaled);
                }
            }
        }
    }
}

template <std::size_t C, std::size_t G>
[[gnu::always_inline]] inline void q8_gemm_store(
    const float32x4_t acc[C][G],
    float* __restrict__ out,
    std::size_t out_features,
    std::size_t rows,
    std::size_t g0,
    std::size_t c0
) noexcept {
    for (std::size_t c = 0; c < C; ++c) {
        for (std::size_t g = 0; g < G; ++g) {
            alignas(16) float vals[4];
            vst1q_f32(vals, acc[c][g]);
            const std::size_t base_row = 4 * (g0 + g);
            if (base_row + 4 <= rows) {
                out[(base_row + 0) * out_features + c0 + c] = vals[0];
                out[(base_row + 1) * out_features + c0 + c] = vals[1];
                out[(base_row + 2) * out_features + c0 + c] = vals[2];
                out[(base_row + 3) * out_features + c0 + c] = vals[3];
            } else {
                for (std::size_t r = 0; r < 4; ++r) {
                    if (base_row + r < rows) {
                        out[(base_row + r) * out_features + c0 + c] = vals[r];
                    }
                }
            }
        }
    }
}

template <std::size_t G>
void q8_gemm_columns(
    const EmberQ8x4Block* __restrict__ packed,
    std::size_t rows,
    const uint8_t* __restrict__ weights,
    std::size_t out_features,
    std::size_t blocks,
    std::size_t g,
    std::size_t c0,
    std::size_t c1,
    float* __restrict__ out
) noexcept {
    constexpr std::size_t kTileCols = 2;
    const std::size_t row_bytes = blocks * kQ8TypeSize;
    const EmberQ8x4Block* x = packed + g * blocks;

    std::size_t c = c0;
    while (c + kTileCols <= c1) {
        float32x4_t acc[kTileCols][G];
        q8_gemm_tile<kTileCols, G>(x, blocks, weights + c * row_bytes, row_bytes, acc);
        q8_gemm_store<kTileCols, G>(acc, out, out_features, rows, g, c);
        c += kTileCols;
    }
    while (c < c1) {
        float32x4_t acc[1][G];
        q8_gemm_tile<1, G>(x, blocks, weights + c * row_bytes, row_bytes, acc);
        q8_gemm_store<1, G>(acc, out, out_features, rows, g, c);
        c += 1;
    }
}

// ---------------------------------------------------------------------------
// Decode Q8_0 matvec: 2-row contiguous + 4-row interleaved stripes
// ---------------------------------------------------------------------------

[[gnu::always_inline]] inline void q8_decode_rows_2(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w0_row,
    const uint8_t* __restrict__ w1_row,
    std::size_t blocks,
    float* __restrict__ out
) noexcept {
    float32x2_t sum = vdup_n_f32(0.0f);
    const int32x4_t zero = vdupq_n_s32(0);

    for (std::size_t b = 0; b < blocks; ++b) {
        const uint8_t* xp = x + b * kQ8TypeSize;
        const uint8_t* wp0 = w0_row + b * kQ8TypeSize;
        const uint8_t* wp1 = w1_row + b * kQ8TypeSize;

        const float xs = load_f16_scale(xp);
        const int8x16_t x0 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 2));
        const int8x16_t x1 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 18));

        int32x4_t d0 = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(wp0 + 2)));
        int32x4_t d1 = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(wp1 + 2)));
        d0 = vdotq_s32(d0, x1, vld1q_s8(reinterpret_cast<const int8_t*>(wp0 + 18)));
        d1 = vdotq_s32(d1, x1, vld1q_s8(reinterpret_cast<const int8_t*>(wp1 + 18)));

        const int32x4_t p01 = vpaddq_s32(d0, d1);
        const int32x2_t dots = vpadd_s32(vget_low_s32(p01), vget_high_s32(p01));

        const float32x2_t ws = {load_f16_scale(wp0), load_f16_scale(wp1)};
        const float32x2_t prod = vmul_n_f32(vmul_f32(vcvt_f32_s32(dots), ws), xs);
        sum = vadd_f32(sum, prod);
    }

    vst1_f32(out, sum);
}

[[gnu::always_inline]] inline void q8_decode_rows_1(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w_row,
    std::size_t blocks,
    float* __restrict__ out
) noexcept {
    float sum = 0.0f;
    const int32x4_t zero = vdupq_n_s32(0);

    for (std::size_t b = 0; b < blocks; ++b) {
        const uint8_t* xp = x + b * kQ8TypeSize;
        const uint8_t* wp = w_row + b * kQ8TypeSize;

        const float xs = load_f16_scale(xp);
        const float ws = load_f16_scale(wp);
        const int8x16_t x0 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 2));
        const int8x16_t x1 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 18));

        int32x4_t d = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(wp + 2)));
        d = vdotq_s32(d, x1, vld1q_s8(reinterpret_cast<const int8_t*>(wp + 18)));

        const float dot_f = static_cast<float>(vaddvq_s32(d));
        sum += (dot_f * ws) * xs;
    }

    *out = sum;
}

[[gnu::always_inline]] inline void q8_decode_interleaved_4(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ q_stripe,
    const uint8_t* __restrict__ s_stripe,
    std::size_t blocks,
    float* __restrict__ out
) noexcept {
    float32x4_t sum = vdupq_n_f32(0.0f);
    const int32x4_t zero = vdupq_n_s32(0);

    for (std::size_t b = 0; b < blocks; ++b) {
        const uint8_t* xp = x + b * kQ8TypeSize;
        const uint8_t* qp = q_stripe + b * 128;
        const uint8_t* sp = s_stripe + b * 8;

        const float xs = load_f16_scale(xp);
        const int8x16_t x0 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 2));
        const int8x16_t x1 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 18));

        const float32x4_t ws = load_4_f16_scales_contiguous(sp);

        int32x4_t d0 = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 0)));
        int32x4_t d1 = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 32)));
        int32x4_t d2 = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 64)));
        int32x4_t d3 = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 96)));

        d0 = vdotq_s32(d0, x1, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 16)));
        d1 = vdotq_s32(d1, x1, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 48)));
        d2 = vdotq_s32(d2, x1, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 80)));
        d3 = vdotq_s32(d3, x1, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 112)));

        const int32x4_t dots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        const float32x4_t prod = vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(dots), ws), xs);
        sum = vaddq_f32(sum, prod);
    }

    vst1q_f32(out, sum);
}

[[gnu::always_inline]] inline void q8_decode_interleaved_1(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ q_lane,
    const uint8_t* __restrict__ s_lane,
    std::size_t blocks,
    float* __restrict__ out
) noexcept {
    float sum = 0.0f;
    const int32x4_t zero = vdupq_n_s32(0);

    for (std::size_t b = 0; b < blocks; ++b) {
        const uint8_t* xp = x + b * kQ8TypeSize;
        const uint8_t* qp = q_lane + b * 128;
        const uint8_t* sp = s_lane + b * 8;

        const float xs = load_f16_scale(xp);
        const float ws = load_f16_scale(sp);
        const int8x16_t x0 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 2));
        const int8x16_t x1 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 18));

        int32x4_t d = vdotq_s32(zero, x0, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 0)));
        d = vdotq_s32(d, x1, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 16)));

        const float dot_f = static_cast<float>(vaddvq_s32(d));
        sum += (dot_f * ws) * xs;
    }

    *out = sum;
}

[[gnu::noinline]] void quantize_q8_0_block_scalar(const float* v, uint8_t* out) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float m = std::fabs(v[i]);
        if (m > amax || std::isnan(m)) {
            amax = m;
        }
    }
    const float scale = amax / 127.0f;
    const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
    const __fp16 h = static_cast<__fp16>(scale);
    std::memcpy(out, &h, sizeof(h));
    for (int i = 0; i < 32; ++i) {
        const float q = std::round(v[i] * inv_scale);
        int8_t qi;
        if (std::isnan(q)) {
            qi = 0;
        } else if (q <= -127.0f) {
            qi = -127;
        } else if (q >= 127.0f) {
            qi = 127;
        } else {
            qi = static_cast<int8_t>(q);
        }
        out[2 + i] = static_cast<uint8_t>(qi);
    }
}

} // namespace

extern "C" {

void ember_cpp_q8_gemm_pack_group(
    const uint8_t* __restrict__ x_group,
    std::size_t valid_rows,
    std::size_t blocks,
    EmberQ8x4Block* __restrict__ dst
) {
    const std::size_t row_bytes = blocks * kQ8TypeSize;
    if (valid_rows == 4) {
        const uint8_t* r0 = x_group;
        const uint8_t* r1 = x_group + row_bytes;
        const uint8_t* r2 = x_group + 2 * row_bytes;
        const uint8_t* r3 = x_group + 3 * row_bytes;

        for (std::size_t b = 0; b < blocks; ++b) {
            const uint8_t* p0 = r0 + b * kQ8TypeSize;
            const uint8_t* p1 = r1 + b * kQ8TypeSize;
            const uint8_t* p2 = r2 + b * kQ8TypeSize;
            const uint8_t* p3 = r3 + b * kQ8TypeSize;

            EmberQ8x4Block& out = dst[b];
            out.scales[0] = load_f16_scale(p0);
            out.scales[1] = load_f16_scale(p1);
            out.scales[2] = load_f16_scale(p2);
            out.scales[3] = load_f16_scale(p3);

            const int32x4_t a0 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 2)));
            const int32x4_t a1 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 2)));
            const int32x4_t a2 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 2)));
            const int32x4_t a3 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 2)));

            const int32x4_t t0 = vzip1q_s32(a0, a2);
            const int32x4_t t1 = vzip2q_s32(a0, a2);
            const int32x4_t t2 = vzip1q_s32(a1, a3);
            const int32x4_t t3 = vzip2q_s32(a1, a3);

            vst1q_s8(out.quants + 0, vreinterpretq_s8_s32(vzip1q_s32(t0, t2)));
            vst1q_s8(out.quants + 16, vreinterpretq_s8_s32(vzip2q_s32(t0, t2)));
            vst1q_s8(out.quants + 32, vreinterpretq_s8_s32(vzip1q_s32(t1, t3)));
            vst1q_s8(out.quants + 48, vreinterpretq_s8_s32(vzip2q_s32(t1, t3)));

            const int32x4_t b0 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 18)));
            const int32x4_t b1 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 18)));
            const int32x4_t b2 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 18)));
            const int32x4_t b3 = vreinterpretq_s32_s8(vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 18)));

            const int32x4_t u0 = vzip1q_s32(b0, b2);
            const int32x4_t u1 = vzip2q_s32(b0, b2);
            const int32x4_t u2 = vzip1q_s32(b1, b3);
            const int32x4_t u3 = vzip2q_s32(b1, b3);

            vst1q_s8(out.quants + 64, vreinterpretq_s8_s32(vzip1q_s32(u0, u2)));
            vst1q_s8(out.quants + 80, vreinterpretq_s8_s32(vzip2q_s32(u0, u2)));
            vst1q_s8(out.quants + 96, vreinterpretq_s8_s32(vzip1q_s32(u1, u3)));
            vst1q_s8(out.quants + 112, vreinterpretq_s8_s32(vzip2q_s32(u1, u3)));
        }
        return;
    }

    std::memset(dst, 0, blocks * sizeof(EmberQ8x4Block));
    for (std::size_t r = 0; r < valid_rows; ++r) {
        const uint8_t* src = x_group + r * row_bytes;
        for (std::size_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * kQ8TypeSize;
            EmberQ8x4Block& out = dst[b];
            out.scales[r] = load_f16_scale(p);
            for (std::size_t i = 0; i < kQ8BlockSize / 4; ++i) {
                std::memcpy(&out.quants[16 * i + 4 * r], p + 2 + 4 * i, 4);
            }
        }
    }
}

void ember_cpp_q8_gemm_task(
    const EmberQ8x4Block* __restrict__ packed,
    std::size_t rows,
    const uint8_t* __restrict__ weights,
    std::size_t out_features,
    std::size_t blocks,
    std::size_t g0,
    std::size_t g1,
    std::size_t c0,
    std::size_t c1,
    float* __restrict__ out
) {
    // 4 four-row groups (16 rows) x 2 cols evenly divides TASK_GROUPS = 16.
    std::size_t g = g0;
    while (g + 4 <= g1) {
        q8_gemm_columns<4>(packed, rows, weights, out_features, blocks, g, c0, c1, out);
        g += 4;
    }
    while (g + 2 <= g1) {
        q8_gemm_columns<2>(packed, rows, weights, out_features, blocks, g, c0, c1, out);
        g += 2;
    }
    while (g < g1) {
        q8_gemm_columns<1>(packed, rows, weights, out_features, blocks, g, c0, c1, out);
        g += 1;
    }
}

void ember_cpp_q8_decode_rows(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ weights,
    std::size_t blocks,
    std::size_t out_rows,
    float* __restrict__ out
) {
    const std::size_t row_bytes = blocks * kQ8TypeSize;
    std::size_t r = 0;
    // Two concurrent weight streams per core saturate Apple Silicon's
    // multi-core memory prefetcher cleanly across 4-8 threads; four streams
    // per core thrash shared L2/SLC streams under multi-threaded decode.
    for (; r + 2 <= out_rows; r += 2) {
        q8_decode_rows_2(
            x,
            weights + r * row_bytes,
            weights + (r + 1) * row_bytes,
            blocks,
            out + r
        );
    }
    for (; r < out_rows; ++r) {
        q8_decode_rows_1(x, weights + r * row_bytes, blocks, out + r);
    }
}

void ember_cpp_q8_decode_interleaved(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ quants,
    const uint8_t* __restrict__ scales,
    std::size_t blocks,
    std::size_t start,
    std::size_t out_rows,
    float* __restrict__ out
) {
    std::size_t done = 0;
    while (done < out_rows && ((start + done) % 4) != 0) {
        const std::size_t row = start + done;
        const std::size_t stripe = row / 4;
        const std::size_t lane = row % 4;
        q8_decode_interleaved_1(
            x,
            quants + stripe * blocks * 128 + lane * 32,
            scales + stripe * blocks * 8 + lane * 2,
            blocks,
            out + done
        );
        done += 1;
    }
    while (done + 4 <= out_rows) {
        const std::size_t stripe = (start + done) / 4;
        q8_decode_interleaved_4(
            x,
            quants + stripe * blocks * 128,
            scales + stripe * blocks * 8,
            blocks,
            out + done
        );
        done += 4;
    }
    while (done < out_rows) {
        const std::size_t row = start + done;
        const std::size_t stripe = row / 4;
        const std::size_t lane = row % 4;
        q8_decode_interleaved_1(
            x,
            quants + stripe * blocks * 128 + lane * 32,
            scales + stripe * blocks * 8 + lane * 2,
            blocks,
            out + done
        );
        done += 1;
    }
}

void ember_cpp_quantize_q8_0_blocks(
    const float* __restrict__ src,
    std::size_t blocks,
    uint8_t* __restrict__ dst
) {
    const float32x4_t lo = vdupq_n_f32(-127.0f);
    const float32x4_t hi = vdupq_n_f32(127.0f);

    for (std::size_t b = 0; b < blocks; ++b) {
        const float* v = src + b * kQ8BlockSize;
        uint8_t* out = dst + b * kQ8TypeSize;

        const float32x4_t v0 = vld1q_f32(v + 0);
        const float32x4_t v1 = vld1q_f32(v + 4);
        const float32x4_t v2 = vld1q_f32(v + 8);
        const float32x4_t v3 = vld1q_f32(v + 12);
        const float32x4_t v4 = vld1q_f32(v + 16);
        const float32x4_t v5 = vld1q_f32(v + 20);
        const float32x4_t v6 = vld1q_f32(v + 24);
        const float32x4_t v7 = vld1q_f32(v + 28);

        // ARM `fmax`/`fmaxv` propagate NaN, so any NaN or Inf fails `isfinite`.
        const float32x4_t m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
        const float32x4_t m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
        const float32x4_t m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
        const float32x4_t m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
        const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

        const float scale = amax / 127.0f;
        const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
        if (!std::isfinite(amax) || !std::isfinite(inv_scale)) [[unlikely]] {
            quantize_q8_0_block_scalar(v, out);
            continue;
        }

        const __fp16 h = static_cast<__fp16>(scale);
        std::memcpy(out, &h, sizeof(h));

        const float32x4_t inv_v = vdupq_n_f32(inv_scale);
        auto quant4 = [&](float32x4_t x) noexcept -> int32x4_t {
            // `vrndaq_f32` rounds ties away from zero, matching `f32::round`.
            const float32x4_t r = vrndaq_f32(vmulq_f32(x, inv_v));
            return vcvtq_s32_f32(vminq_f32(vmaxq_f32(r, lo), hi));
        };

        const int16x8_t s01 = vcombine_s16(vmovn_s32(quant4(v0)), vmovn_s32(quant4(v1)));
        const int16x8_t s23 = vcombine_s16(vmovn_s32(quant4(v2)), vmovn_s32(quant4(v3)));
        const int16x8_t s45 = vcombine_s16(vmovn_s32(quant4(v4)), vmovn_s32(quant4(v5)));
        const int16x8_t s67 = vcombine_s16(vmovn_s32(quant4(v6)), vmovn_s32(quant4(v7)));

        vst1q_s8(reinterpret_cast<int8_t*>(out + 2), vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
        vst1q_s8(reinterpret_cast<int8_t*>(out + 18), vcombine_s8(vmovn_s16(s45), vmovn_s16(s67)));
    }
}

} // extern "C"

#endif // defined(__aarch64__)
