#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

// Matches `q8_gemm::Q8x4Block` (`#[repr(C, align(16))]`).
struct alignas(16) EmberQ8x4Block {
    int8_t quants[4 * 32];
    float scales[4];
};

static_assert(sizeof(EmberQ8x4Block) == 144, "EmberQ8x4Block layout mismatch");
static_assert(alignof(EmberQ8x4Block) == 16, "EmberQ8x4Block alignment mismatch");

// Pack up to 4 Q8_0 activation rows (`valid_rows` in 1..=4) of `blocks` blocks
// each into `dst[0..blocks]` using NEON 4x4 32-bit transposes.
void ember_cpp_q8_gemm_pack_group(
    const uint8_t* x_group,
    std::size_t valid_rows,
    std::size_t blocks,
    EmberQ8x4Block* dst
);

// Execute one parallel GEMM task covering row-groups `[g0, g1)` and output
// columns `[c0, c1)`. Bit-identical to Ember's scalar Q8_0 block-order oracle.
void ember_cpp_q8_gemm_task(
    const EmberQ8x4Block* packed,
    std::size_t rows,
    const uint8_t* weights,
    std::size_t out_features,
    std::size_t blocks,
    std::size_t g0,
    std::size_t g1,
    std::size_t c0,
    std::size_t c1,
    float* out
);

// Single-row Q8_0 decode matvec over contiguous weight rows:
// `out[r] = dot(x, weights[r])` for `r in 0..out_rows`.
// Bit-identical to `simd::aarch64::matmul_q8_0_decode_dotprod`.
void ember_cpp_q8_decode_rows(
    const uint8_t* x,
    const uint8_t* weights,
    std::size_t blocks,
    std::size_t out_rows,
    float* out
);

// Single-row Q8_0 decode matvec over 4-row interleaved weight stripes (`lm_head`).
// Computes rows `[start, start + out_rows)`.
// Bit-identical to `simd::aarch64::matmul_q8_0_interleaved_dotprod`.
void ember_cpp_q8_decode_interleaved(
    const uint8_t* x,
    const uint8_t* quants,
    const uint8_t* scales,
    std::size_t blocks,
    std::size_t start,
    std::size_t out_rows,
    float* out
);

// Quantize `blocks` contiguous 32-float blocks from `src` into Q8_0 bytes `dst`
// (`blocks * 34` bytes). Bit-identical to `quant::quantize_q8_0_blocks`,
// including NaN/Inf preservation.
void ember_cpp_quantize_q8_0_blocks(
    const float* src,
    std::size_t blocks,
    uint8_t* dst
);

} // extern "C"
