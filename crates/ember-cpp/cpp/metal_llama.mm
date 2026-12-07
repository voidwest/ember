#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/vm_page_size.h>

#include "metal_llama.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Generated at build time from `metal_kernels.metal` via `build.rs`.
#include "metal_kernels_embedded.inc"

void set_error(char* err_buf, std::size_t err_cap, const std::string& msg) {
    if (err_buf && err_cap > 0) {
        std::size_t n = std::min(msg.size(), err_cap - 1);
        std::memcpy(err_buf, msg.data(), n);
        err_buf[n] = '\0';
    }
}

struct MetalWeightBinding {
    id<MTLBuffer> buffer = nil;
    id<MTLBuffer> bias = nil;
    uint64_t offset = 0;
    uint32_t out_features = 0;
    uint32_t in_features = 0;
    uint32_t dtype = EMBER_METAL_DTYPE_Q8_0;
};

struct MetalLayerBuffers {
    id<MTLBuffer> attn_norm = nil;
    id<MTLBuffer> ffn_norm = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-6f;
    MetalWeightBinding q_proj;
    MetalWeightBinding k_proj;
    MetalWeightBinding v_proj;
    MetalWeightBinding o_proj;
    MetalWeightBinding gate_proj;
    MetalWeightBinding up_proj;
    MetalWeightBinding down_proj;
};

struct EmbedParams {
    uint64_t weight_offset;
    uint32_t n_tokens;
    uint32_t embed_dim;
};

struct RmsNormParams {
    uint32_t n_tokens;
    uint32_t dim;
    float eps;
};

struct MatvecParams {
    uint64_t weight_offset;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t add_residual;
};

struct QkvParams {
    uint64_t q_offset;
    uint64_t k_offset;
    uint64_t v_offset;
    uint32_t in_dim;
    uint32_t q_dim;
    uint32_t kv_dim;
};

struct GateUpParams {
    uint64_t gate_offset;
    uint64_t up_offset;
    uint32_t in_dim;
    uint32_t out_dim;
};

struct MatmulParams {
    uint64_t weight_offset;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t add_residual;
};

struct RopeKvParams {
    uint32_t n_tokens;
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_context;
    uint32_t layer;
    uint32_t rope_layout;
    uint32_t defer_k_store;
};

struct HeadRmsNormParams {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t max_context;
    uint32_t layer;
    uint32_t store_to_kv;
    float eps;
};

struct Bias2dParams {
    uint32_t n_tokens;
    uint32_t cols;
};

struct AttentionParams {
    uint32_t n_tokens;
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_context;
    uint32_t layer;
    float scale;
};

struct ArgmaxOut {
    uint32_t token_id;
    float logit;
    uint32_t non_finite;
    uint32_t _pad;
};
static_assert(sizeof(ArgmaxOut) == 16, "ArgmaxOut must be 16-byte aligned for Metal offsets");
constexpr uint32_t kMaxGreedyBatch = 32u;

} // namespace

struct EmberMetalLlamaEngine {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLComputePipelineState> pso_embed = nil;
    id<MTLComputePipelineState> pso_embed_q4_k = nil;
    id<MTLComputePipelineState> pso_embed_q6_k = nil;
    id<MTLComputePipelineState> pso_embed_f16 = nil;
    id<MTLComputePipelineState> pso_embed_bf16 = nil;
    id<MTLComputePipelineState> pso_rms_norm = nil;
    id<MTLComputePipelineState> pso_head_rms_norm = nil;
    id<MTLComputePipelineState> pso_add_bias_2d = nil;
    id<MTLComputePipelineState> pso_matvec = nil;
    id<MTLComputePipelineState> pso_matvec_wide_k = nil;
    id<MTLComputePipelineState> pso_matvec_qkv = nil;
    id<MTLComputePipelineState> pso_matvec_gate_up_silu = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k_gate_up_silu = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k = nil;
    id<MTLComputePipelineState> pso_matvec_f16 = nil;
    id<MTLComputePipelineState> pso_matvec_bf16 = nil;
    id<MTLComputePipelineState> pso_matmul_64x64 = nil;
    id<MTLComputePipelineState> pso_matmul_32x64 = nil;
    id<MTLComputePipelineState> pso_matmul_q4_k_64x64 = nil;
    id<MTLComputePipelineState> pso_matmul_q6_k_64x64 = nil;
    id<MTLComputePipelineState> pso_matmul_half_64x64 = nil;
    id<MTLComputePipelineState> pso_rope_kv = nil;
    id<MTLComputePipelineState> pso_attn_decode_d64 = nil;
    id<MTLComputePipelineState> pso_attn_decode_d128 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_d64 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_flash_d64 = nil;
    id<MTLComputePipelineState> pso_attn_generic = nil;
    id<MTLComputePipelineState> pso_silu_mul = nil;
    id<MTLComputePipelineState> pso_add_inplace = nil;
    id<MTLComputePipelineState> pso_argmax_s1 = nil;
    id<MTLComputePipelineState> pso_argmax_s2 = nil;

    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t embed_dim = 0;
    uint32_t head_dim = 0;
    uint32_t inter_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t max_context = 0;
    uint32_t rope_layout = 0;
    uint32_t qk_norm_order = 0;
    float final_norm_eps = 1e-5f;

    std::unordered_map<const void*, id<MTLBuffer>> mmap_buffers;

    MetalWeightBinding embed_tokens;
    MetalWeightBinding lm_head;
    id<MTLBuffer> final_norm = nil;
    id<MTLBuffer> rope_cos = nil;
    id<MTLBuffer> rope_sin = nil;
    std::vector<MetalLayerBuffers> layers;

    id<MTLBuffer> kv_k = nil;
    id<MTLBuffer> kv_v = nil;

    uint32_t scratch_tokens = 0;
    id<MTLBuffer> buf_tokens = nil;
    id<MTLBuffer> buf_x = nil;
    id<MTLBuffer> buf_norm = nil;
    id<MTLBuffer> buf_q = nil;
    id<MTLBuffer> buf_k = nil;
    id<MTLBuffer> buf_v = nil;
    id<MTLBuffer> buf_attn = nil;
    id<MTLBuffer> buf_proj = nil;
    id<MTLBuffer> buf_gate = nil;
    id<MTLBuffer> buf_up = nil;
    id<MTLBuffer> buf_logits = nil;
    id<MTLBuffer> buf_arg_val = nil;
    id<MTLBuffer> buf_arg_idx = nil;
    id<MTLBuffer> buf_arg_nf = nil;
    id<MTLBuffer> buf_arg_out = nil;
    // Lazily allocated shared staging buffer used only by hooked forward passes.
    id<MTLBuffer> buf_hook_tmp = nil;
    uint64_t hook_tmp_bytes = 0;

    bool ensure_hook_staging(uint64_t min_bytes, std::string& err) {
        if (buf_hook_tmp != nil && hook_tmp_bytes >= min_bytes) {
            return true;
        }
        uint64_t alloc_bytes = std::max<uint64_t>(min_bytes, 4096u);
        buf_hook_tmp = [device newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
        if (buf_hook_tmp == nil) {
            err = "failed to allocate Metal hook staging buffer";
            return false;
        }
        hook_tmp_bytes = alloc_bytes;
        return true;
    }

    void encode_add_inplace(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> dst,
        id<MTLBuffer> src,
        uint32_t len
    ) {
        [enc setComputePipelineState:pso_add_inplace];
        [enc setBuffer:dst offset:0 atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBytes:&len length:sizeof(len) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(len, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min(len, 256u), 1, 1)];
    }

    bool ensure_scratch(uint32_t n_tokens, std::string& err) {
        if (n_tokens <= scratch_tokens && buf_x != nil) {
            return true;
        }
        uint32_t cap = std::max(n_tokens, std::max(scratch_tokens * 2u, 16u));
        const uint64_t q_dim = uint64_t(n_heads) * head_dim;
        const uint64_t kv_dim = uint64_t(n_kv_heads) * head_dim;

        auto alloc_shared = [&](uint64_t bytes) -> id<MTLBuffer> {
            return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        auto alloc_private = [&](uint64_t bytes) -> id<MTLBuffer> {
            return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        };

        buf_tokens = alloc_shared(uint64_t(cap) * sizeof(uint32_t));
        buf_x      = alloc_private(uint64_t(cap) * embed_dim * sizeof(float));
        buf_norm   = alloc_private(uint64_t(cap) * embed_dim * sizeof(float));
        buf_q      = alloc_private(uint64_t(cap) * q_dim * sizeof(float));
        buf_k      = alloc_private(uint64_t(cap) * kv_dim * sizeof(float));
        buf_v      = alloc_private(uint64_t(cap) * kv_dim * sizeof(float));
        buf_attn   = alloc_private(uint64_t(cap) * q_dim * sizeof(float));
        buf_proj   = alloc_private(uint64_t(cap) * embed_dim * sizeof(float));
        buf_gate   = alloc_private(uint64_t(cap) * inter_dim * sizeof(float));
        buf_up     = alloc_private(uint64_t(cap) * inter_dim * sizeof(float));
        if (buf_logits == nil) {
            buf_logits  = alloc_shared(uint64_t(vocab_size) * sizeof(float));
            buf_arg_val = alloc_private(256u * sizeof(float));
            buf_arg_idx = alloc_private(256u * sizeof(uint32_t));
            buf_arg_nf  = alloc_private(256u * sizeof(uint32_t));
            buf_arg_out = alloc_shared(uint64_t(kMaxGreedyBatch) * sizeof(ArgmaxOut));
        }

        if (!buf_tokens || !buf_x || !buf_norm || !buf_q || !buf_k || !buf_v ||
            !buf_attn || !buf_proj || !buf_gate || !buf_up || !buf_logits ||
            !buf_arg_val || !buf_arg_idx || !buf_arg_nf || !buf_arg_out) {
            err = "failed to allocate Metal activation scratch buffers";
            return false;
        }
        scratch_tokens = cap;
        return true;
    }

    MetalWeightBinding bind_weight(const EmberMetalWeightDesc& w, std::string& err) {
        MetalWeightBinding b;
        b.out_features = w.out_features;
        b.in_features = w.in_features;
        b.dtype = w.dtype;

        if (w.bias_ptr != nullptr) {
            b.bias = [device newBufferWithBytes:w.bias_ptr
                                         length:uint64_t(w.out_features) * sizeof(float)
                                        options:MTLResourceStorageModeShared];
            if (b.bias == nil) {
                err = "failed to create Metal bias buffer";
                return b;
            }
        }

        if (w.mmap_base != nullptr && w.mmap_len > 0) {
            auto it = mmap_buffers.find(w.mmap_base);
            if (it != mmap_buffers.end()) {
                b.buffer = it->second;
                b.offset = w.byte_offset;
                return b;
            }
            const std::size_t page_size = vm_page_size;
            const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(w.mmap_base);
            if ((addr % page_size) == 0) {
                const std::size_t aligned_len = (w.mmap_len + page_size - 1) & ~(page_size - 1);
                id<MTLBuffer> mapped = [device
                    newBufferWithBytesNoCopy:const_cast<uint8_t*>(w.mmap_base)
                                      length:aligned_len
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil];
                if (mapped != nil) {
                    mmap_buffers.emplace(w.mmap_base, mapped);
                    b.buffer = mapped;
                    b.offset = w.byte_offset;
                    return b;
                }
            }
        }

        id<MTLBuffer> copied = [device newBufferWithBytes:w.data_ptr
                                                   length:w.data_len
                                                  options:MTLResourceStorageModeShared];
        if (copied == nil) {
            err = "failed to create Metal weight buffer";
            return b;
        }
        b.buffer = copied;
        b.offset = 0;
        return b;
    }

    void encode_bias_if_present(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> data_buf,
        const MetalWeightBinding& w,
        uint32_t M
    ) {
        if (w.bias == nil) return;
        Bias2dParams bp{M, w.out_features};
        [enc setComputePipelineState:pso_add_bias_2d];
        [enc setBuffer:data_buf offset:0 atIndex:0];
        [enc setBuffer:w.bias offset:0 atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(w.out_features, M, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min(w.out_features, 256u), 1, 1)];
    }

    void encode_linear(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> input_buf,
        uint64_t input_offset,
        const MetalWeightBinding& w,
        id<MTLBuffer> output_buf,
        uint32_t M,
        bool add_residual = false
    ) {
        if (M == 1u) {
            MatvecParams params{w.offset, w.in_features, w.out_features, add_residual ? 1u : 0u};
            if (w.dtype == EMBER_METAL_DTYPE_Q8_0) {
                if (w.in_features >= 4096u && w.out_features <= 4096u && (w.out_features % 4u) == 0u) {
                    [enc setComputePipelineState:pso_matvec_wide_k];
                    [enc setBuffer:input_buf offset:input_offset atIndex:0];
                    [enc setBuffer:w.buffer offset:0 atIndex:1];
                    [enc setBuffer:output_buf offset:0 atIndex:2];
                    [enc setBytes:&params length:sizeof(params) atIndex:3];
                    uint32_t tgs = w.out_features / 4u;
                    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_matvec];
                    [enc setBuffer:input_buf offset:input_offset atIndex:0];
                    [enc setBuffer:w.buffer offset:0 atIndex:1];
                    [enc setBuffer:output_buf offset:0 atIndex:2];
                    [enc setBytes:&params length:sizeof(params) atIndex:3];
                    uint32_t tgs = (w.out_features + 7u) / 8u;
                    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else if (w.dtype == EMBER_METAL_DTYPE_Q4_K) {
                [enc setComputePipelineState:pso_matvec_q4_k];
                [enc setBuffer:input_buf offset:input_offset atIndex:0];
                [enc setBuffer:w.buffer offset:0 atIndex:1];
                [enc setBuffer:output_buf offset:0 atIndex:2];
                [enc setBytes:&params length:sizeof(params) atIndex:3];
                uint32_t tgs = (w.out_features + 7u) / 8u;
                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (w.dtype == EMBER_METAL_DTYPE_Q6_K) {
                [enc setComputePipelineState:pso_matvec_q6_k];
                [enc setBuffer:input_buf offset:input_offset atIndex:0];
                [enc setBuffer:w.buffer offset:0 atIndex:1];
                [enc setBuffer:output_buf offset:0 atIndex:2];
                [enc setBytes:&params length:sizeof(params) atIndex:3];
                uint32_t tgs = (w.out_features + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                id<MTLComputePipelineState> pso =
                    (w.dtype == EMBER_METAL_DTYPE_BF16) ? pso_matvec_bf16 : pso_matvec_f16;
                [enc setComputePipelineState:pso];
                [enc setBuffer:input_buf offset:input_offset atIndex:0];
                [enc setBuffer:w.buffer offset:0 atIndex:1];
                [enc setBuffer:output_buf offset:0 atIndex:2];
                [enc setBytes:&params length:sizeof(params) atIndex:3];
                uint32_t tgs = (w.out_features + 7u) / 8u;
                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (w.dtype == EMBER_METAL_DTYPE_Q8_0 && M < 64u) {
            MatmulParams params{w.offset, M, w.out_features, w.in_features, add_residual ? 1u : 0u};
            [enc setComputePipelineState:pso_matmul_32x64];
            [enc setBuffer:input_buf offset:input_offset atIndex:0];
            [enc setBuffer:w.buffer offset:0 atIndex:1];
            [enc setBuffer:output_buf offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            uint32_t gx = (w.out_features + 63u) / 64u;
            uint32_t gy = (M + 31u) / 32u;
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            uint32_t flags = add_residual ? 1u : 0u;
            id<MTLComputePipelineState> pso = pso_matmul_64x64;
            if (w.dtype == EMBER_METAL_DTYPE_Q4_K) {
                pso = pso_matmul_q4_k_64x64;
            } else if (w.dtype == EMBER_METAL_DTYPE_Q6_K) {
                pso = pso_matmul_q6_k_64x64;
            } else if (w.dtype == EMBER_METAL_DTYPE_F16) {
                pso = pso_matmul_half_64x64;
            } else if (w.dtype == EMBER_METAL_DTYPE_BF16) {
                pso = pso_matmul_half_64x64;
                flags |= 2u;
            }
            MatmulParams params{w.offset, M, w.out_features, w.in_features, flags};
            [enc setComputePipelineState:pso];
            [enc setBuffer:input_buf offset:input_offset atIndex:0];
            [enc setBuffer:w.buffer offset:0 atIndex:1];
            [enc setBuffer:output_buf offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            uint32_t gx = (w.out_features + 63u) / 64u;
            uint32_t gy = (M + 63u) / 64u;
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_bias_if_present(enc, output_buf, w, M);
    }

    void encode_embed(
        id<MTLComputeCommandEncoder> enc,
        uint32_t n_tokens,
        id<MTLBuffer> tok_buf,
        uint64_t tok_offset
    ) {
        EmbedParams ep{embed_tokens.offset, n_tokens, embed_dim};
        id<MTLComputePipelineState> emb_pso = pso_embed;
        if (embed_tokens.dtype == EMBER_METAL_DTYPE_Q4_K) emb_pso = pso_embed_q4_k;
        else if (embed_tokens.dtype == EMBER_METAL_DTYPE_Q6_K) emb_pso = pso_embed_q6_k;
        else if (embed_tokens.dtype == EMBER_METAL_DTYPE_F16) emb_pso = pso_embed_f16;
        else if (embed_tokens.dtype == EMBER_METAL_DTYPE_BF16) emb_pso = pso_embed_bf16;
        [enc setComputePipelineState:emb_pso];
        [enc setBuffer:tok_buf offset:tok_offset atIndex:0];
        [enc setBuffer:embed_tokens.buffer offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(embed_dim, n_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min(embed_dim, 256u), 1, 1)];
    }

    // Encode pre-attention RMSNorm, QKV projections, optional QK-norm, RoPE+KV
    // store, and causal GQA FlashAttention into `buf_attn` (`[n_tokens, q_dim]`).
    void encode_layer_to_attention_heads(
        id<MTLComputeCommandEncoder> enc,
        uint32_t l,
        uint32_t n_tokens,
        uint32_t start_pos
    ) {
        const MetalLayerBuffers& layer = layers[l];
        const uint32_t q_dim = n_heads * head_dim;
        const uint32_t kv_dim = n_kv_heads * head_dim;
        const uint32_t half_head = head_dim / 2u;
        const float attn_scale = 1.0f / std::sqrt(float(head_dim));
        const bool is_d64 = (head_dim == 64u);
        const bool is_d128 = (head_dim == 128u);

        // Pre-attention RMSNorm
        {
            RmsNormParams rp{n_tokens, embed_dim, layer.norm_eps};
            [enc setComputePipelineState:pso_rms_norm];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:layer.attn_norm offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Q, K, V projections
        const bool qkv_all_q8 =
            (layer.q_proj.dtype == EMBER_METAL_DTYPE_Q8_0) &&
            (layer.k_proj.dtype == EMBER_METAL_DTYPE_Q8_0) &&
            (layer.v_proj.dtype == EMBER_METAL_DTYPE_Q8_0);
        if (n_tokens == 1u && qkv_all_q8 && (q_dim % 2u == 0u) && (kv_dim % 2u == 0u)) {
            QkvParams qkv{
                layer.q_proj.offset, layer.k_proj.offset, layer.v_proj.offset,
                embed_dim, q_dim, kv_dim
            };
            [enc setComputePipelineState:pso_matvec_qkv];
            [enc setBuffer:buf_norm offset:0 atIndex:0];
            [enc setBuffer:layer.q_proj.buffer offset:0 atIndex:1];
            [enc setBuffer:layer.k_proj.buffer offset:0 atIndex:2];
            [enc setBuffer:layer.v_proj.buffer offset:0 atIndex:3];
            [enc setBuffer:buf_q offset:0 atIndex:4];
            [enc setBuffer:buf_k offset:0 atIndex:5];
            [enc setBuffer:buf_v offset:0 atIndex:6];
            [enc setBytes:&qkv length:sizeof(qkv) atIndex:7];
            uint32_t tgs = (q_dim + 2u * kv_dim + 1u) / 2u;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            encode_bias_if_present(enc, buf_q, layer.q_proj, 1u);
            encode_bias_if_present(enc, buf_k, layer.k_proj, 1u);
            encode_bias_if_present(enc, buf_v, layer.v_proj, 1u);
        } else {
            encode_linear(enc, buf_norm, 0, layer.q_proj, buf_q, n_tokens);
            encode_linear(enc, buf_norm, 0, layer.k_proj, buf_k, n_tokens);
            encode_linear(enc, buf_norm, 0, layer.v_proj, buf_v, n_tokens);
        }

        // Optional Qwen3 QK-norm (BeforeRope)
        if (qk_norm_order == 1u) {
            if (layer.q_norm != nil) {
                HeadRmsNormParams hp{n_tokens, n_heads, head_dim, start_pos, max_context, l, 0u, layer.qk_norm_eps};
                [enc setComputePipelineState:pso_head_rms_norm];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:layer.q_norm offset:0 atIndex:1];
                [enc setBuffer:kv_k offset:0 atIndex:2];
                [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, n_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (layer.k_norm != nil) {
                HeadRmsNormParams hp{n_tokens, n_kv_heads, head_dim, start_pos, max_context, l, 0u, layer.qk_norm_eps};
                [enc setComputePipelineState:pso_head_rms_norm];
                [enc setBuffer:buf_k offset:0 atIndex:0];
                [enc setBuffer:layer.k_norm offset:0 atIndex:1];
                [enc setBuffer:kv_k offset:0 atIndex:2];
                [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, n_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }

        // Fused RoPE + KV cache store (defers K cache write when AfterRope k_norm applies)
        const bool defer_k_store = (qk_norm_order == 0u) && (layer.k_norm != nil);
        {
            RopeKvParams rkp{
                n_tokens, start_pos, n_heads, n_kv_heads,
                head_dim, max_context, l, rope_layout,
                defer_k_store ? 1u : 0u
            };
            [enc setComputePipelineState:pso_rope_kv];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:buf_k offset:0 atIndex:1];
            [enc setBuffer:buf_v offset:0 atIndex:2];
            [enc setBuffer:rope_cos offset:0 atIndex:3];
            [enc setBuffer:rope_sin offset:0 atIndex:4];
            [enc setBuffer:kv_k offset:0 atIndex:5];
            [enc setBuffer:kv_v offset:0 atIndex:6];
            [enc setBytes:&rkp length:sizeof(rkp) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(half_head, n_heads, n_tokens)
                threadsPerThreadgroup:MTLSizeMake(std::min(half_head, 64u), 1, 1)];
        }

        // Optional Qwen3 QK-norm (AfterRope): K norm also writes directly to kv_k!
        if (qk_norm_order == 0u) {
            if (layer.q_norm != nil) {
                HeadRmsNormParams hp{n_tokens, n_heads, head_dim, start_pos, max_context, l, 0u, layer.qk_norm_eps};
                [enc setComputePipelineState:pso_head_rms_norm];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:layer.q_norm offset:0 atIndex:1];
                [enc setBuffer:kv_k offset:0 atIndex:2];
                [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, n_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (layer.k_norm != nil) {
                HeadRmsNormParams hp{n_tokens, n_kv_heads, head_dim, start_pos, max_context, l, 1u, layer.qk_norm_eps};
                [enc setComputePipelineState:pso_head_rms_norm];
                [enc setBuffer:buf_k offset:0 atIndex:0];
                [enc setBuffer:layer.k_norm offset:0 atIndex:1];
                [enc setBuffer:kv_k offset:0 atIndex:2];
                [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, n_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }

        // Coalesced register-resident GQA causal FlashAttention
        {
            AttentionParams ap{
                n_tokens, start_pos, n_heads, n_kv_heads,
                head_dim, max_context, l, attn_scale
            };
            if (is_d64 && n_tokens == 1u) {
                [enc setComputePipelineState:pso_attn_decode_d64];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:kv_k offset:0 atIndex:1];
                [enc setBuffer:kv_v offset:0 atIndex:2];
                [enc setBuffer:buf_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (is_d128 && n_tokens == 1u) {
                [enc setComputePipelineState:pso_attn_decode_d128];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:kv_k offset:0 atIndex:1];
                [enc setBuffer:kv_v offset:0 atIndex:2];
                [enc setBuffer:buf_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (is_d64 && n_tokens >= 16u) {
                [enc setComputePipelineState:pso_attn_prefill_flash_d64];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:kv_k offset:0 atIndex:1];
                [enc setBuffer:kv_v offset:0 atIndex:2];
                [enc setBuffer:buf_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, (n_tokens + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (is_d64) {
                [enc setComputePipelineState:pso_attn_prefill_d64];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:kv_k offset:0 atIndex:1];
                [enc setBuffer:kv_v offset:0 atIndex:2];
                [enc setBuffer:buf_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, n_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_attn_generic];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:kv_k offset:0 atIndex:1];
                [enc setBuffer:kv_v offset:0 atIndex:2];
                [enc setBuffer:buf_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, n_tokens, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
    }

    // Encode pre-MLP RMSNorm + Gate/Up + SiLU*Mul into `buf_gate`, then
    // `down_proj` either fused into `buf_x` (`add_residual=true`) or standalone
    // into `buf_proj` (`add_residual=false`, for pre-residual `after-mlp` hooks).
    void encode_layer_mlp(
        id<MTLComputeCommandEncoder> enc,
        uint32_t l,
        uint32_t n_tokens,
        bool fuse_residual
    ) {
        const MetalLayerBuffers& layer = layers[l];
        const uint32_t total_inter = n_tokens * inter_dim;
        id<MTLBuffer> down_dst = fuse_residual ? buf_x : buf_proj;

        // Pre-MLP RMSNorm
        {
            RmsNormParams rp{n_tokens, embed_dim, layer.norm_eps};
            [enc setComputePipelineState:pso_rms_norm];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:layer.ffn_norm offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const bool gu_no_bias = (layer.gate_proj.bias == nil) && (layer.up_proj.bias == nil);
        const bool gu_both_q8 = gu_no_bias &&
            (layer.gate_proj.dtype == EMBER_METAL_DTYPE_Q8_0) &&
            (layer.up_proj.dtype == EMBER_METAL_DTYPE_Q8_0);
        const bool gu_both_q4k = gu_no_bias &&
            (layer.gate_proj.dtype == EMBER_METAL_DTYPE_Q4_K) &&
            (layer.up_proj.dtype == EMBER_METAL_DTYPE_Q4_K);
        if (n_tokens == 1u && (gu_both_q8 || gu_both_q4k)) {
            GateUpParams gup{
                layer.gate_proj.offset,
                layer.up_proj.offset,
                layer.gate_proj.in_features,
                layer.gate_proj.out_features
            };
            [enc setComputePipelineState:(gu_both_q8 ? pso_matvec_gate_up_silu
                                                     : pso_matvec_q4_k_gate_up_silu)];
            [enc setBuffer:buf_norm offset:0 atIndex:0];
            [enc setBuffer:layer.gate_proj.buffer offset:0 atIndex:1];
            [enc setBuffer:layer.up_proj.buffer offset:0 atIndex:2];
            [enc setBuffer:buf_gate offset:0 atIndex:3];
            [enc setBytes:&gup length:sizeof(gup) atIndex:4];
            uint32_t tgs = (layer.gate_proj.out_features + 3u) / 4u;
            uint32_t thr = gu_both_q8 ? 128u : 64u;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];

            encode_linear(enc, buf_gate, 0, layer.down_proj, down_dst, 1u, fuse_residual);
        } else {
            encode_linear(enc, buf_norm, 0, layer.gate_proj, buf_gate, n_tokens);
            encode_linear(enc, buf_norm, 0, layer.up_proj, buf_up, n_tokens);
            [enc setComputePipelineState:pso_silu_mul];
            [enc setBuffer:buf_gate offset:0 atIndex:0];
            [enc setBuffer:buf_up offset:0 atIndex:1];
            [enc setBuffer:buf_gate offset:0 atIndex:2];
            [enc setBytes:&total_inter length:sizeof(total_inter) atIndex:3];
            uint32_t silu_threads = (total_inter + 3u) / 4u;
            [enc dispatchThreads:MTLSizeMake(silu_threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear(enc, buf_gate, 0, layer.down_proj, down_dst, n_tokens, fuse_residual);
        }
    }

    void encode_final_norm(id<MTLComputeCommandEncoder> enc, uint32_t n_tokens) {
        const uint64_t last_x_offset = uint64_t(n_tokens - 1u) * embed_dim * sizeof(float);
        RmsNormParams rp{1u, embed_dim, final_norm_eps};
        [enc setComputePipelineState:pso_rms_norm];
        [enc setBuffer:buf_x offset:last_x_offset atIndex:0];
        [enc setBuffer:final_norm offset:0 atIndex:1];
        [enc setBuffer:buf_norm offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_forward(
        id<MTLComputeCommandEncoder> enc,
        uint32_t n_tokens,
        uint32_t start_pos,
        bool append_argmax,
        id<MTLBuffer> tok_buf = nil,
        uint64_t tok_offset = 0u,
        uint64_t arg_out_offset = 0u
    ) {
        if (tok_buf == nil) {
            tok_buf = buf_tokens;
        }
        // 1. Token embeddings (Q8_0 / Q4_K / Q6_K / F16 / BF16 -> f32)
        encode_embed(enc, n_tokens, tok_buf, tok_offset);

        // 2. Transformer layers
        for (uint32_t l = 0; l < n_layers; ++l) {
            encode_layer_to_attention_heads(enc, l, n_tokens, start_pos);
            // O projection + fused residual add (both decode and prefill!)
            encode_linear(enc, buf_attn, 0, layers[l].o_proj, buf_x, n_tokens, true);
            encode_layer_mlp(enc, l, n_tokens, true);
        }

        // 3. Final RMSNorm on last token only + LM head (M = 1)
        encode_final_norm(enc, n_tokens);
        encode_linear(enc, buf_norm, 0, lm_head, buf_logits, 1u);

        // 4. Optional GPU argmax (avoids 512 KB logits memcpy on greedy decode)
        if (append_argmax) {
            [enc setComputePipelineState:pso_argmax_s1];
            [enc setBuffer:buf_logits offset:0 atIndex:0];
            [enc setBuffer:buf_arg_val offset:0 atIndex:1];
            [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
            [enc setBuffer:buf_arg_nf offset:0 atIndex:3];
            [enc setBytes:&vocab_size length:sizeof(vocab_size) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_argmax_s2];
            [enc setBuffer:buf_arg_val offset:0 atIndex:0];
            [enc setBuffer:buf_arg_idx offset:0 atIndex:1];
            [enc setBuffer:buf_arg_nf offset:0 atIndex:2];
            [enc setBuffer:buf_arg_out offset:arg_out_offset atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
};

extern "C" {

int ember_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

EmberMetalLlamaEngine* ember_metal_llama_create(
    const EmberMetalLlamaDesc* desc,
    uint32_t max_context_len,
    char* err_buf,
    std::size_t err_cap
) {
    if (!desc || !desc->layers || desc->n_layers == 0) {
        set_error(err_buf, err_cap, "invalid Metal Llama descriptor");
        return nullptr;
    }
    if (desc->head_dim > 256 || (desc->head_dim % 2) != 0) {
        set_error(err_buf, err_cap, "Metal attention supports even head_dim <= 256");
        return nullptr;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_error(err_buf, err_cap, "no Metal GPU device available");
            return nullptr;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            set_error(err_buf, err_cap, "failed to create Metal command queue");
            return nullptr;
        }

        NSError* ns_err = nil;
        NSString* src = [NSString stringWithUTF8String:kEmberMetalShadersSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&ns_err];
        if (!lib) {
            std::string msg = "Metal shader compilation failed: ";
            msg += ns_err ? ns_err.localizedDescription.UTF8String : "unknown error";
            set_error(err_buf, err_cap, msg);
            return nullptr;
        }

        auto make_pso = [&](const char* fn_name, std::string& err) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
            if (!fn) {
                err = std::string("missing Metal kernel: ") + fn_name;
                return nil;
            }
            NSError* pso_err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pso_err];
            if (!pso) {
                err = std::string("pipeline creation failed for ") + fn_name + ": " +
                      (pso_err ? pso_err.localizedDescription.UTF8String : "unknown");
                return nil;
            }
            return pso;
        };

        auto* engine = new EmberMetalLlamaEngine();
        engine->device = dev;
        engine->queue = queue;
        engine->library = lib;
        engine->n_layers = desc->n_layers;
        engine->n_heads = desc->n_heads;
        engine->n_kv_heads = desc->n_kv_heads;
        engine->embed_dim = desc->embed_dim;
        engine->head_dim = desc->head_dim;
        engine->inter_dim = desc->inter_dim;
        engine->vocab_size = desc->vocab_size;
        engine->max_context = std::min(max_context_len, desc->max_seq_len);
        engine->rope_layout = desc->rope_layout;
        engine->qk_norm_order = desc->qk_norm_order;
        engine->final_norm_eps = desc->final_norm_eps;

        std::string err;
        engine->pso_embed                    = make_pso("kernel_embed_q8_0", err);                    if (!err.empty()) goto fail;
        engine->pso_embed_q4_k               = make_pso("kernel_embed_q4_k", err);                    if (!err.empty()) goto fail;
        engine->pso_embed_q6_k               = make_pso("kernel_embed_q6_k", err);                    if (!err.empty()) goto fail;
        engine->pso_embed_f16                = make_pso("kernel_embed_f16", err);                     if (!err.empty()) goto fail;
        engine->pso_embed_bf16               = make_pso("kernel_embed_bf16", err);                    if (!err.empty()) goto fail;
        engine->pso_rms_norm                 = make_pso("kernel_rms_norm", err);                      if (!err.empty()) goto fail;
        engine->pso_head_rms_norm            = make_pso("kernel_headwise_rms_norm", err);             if (!err.empty()) goto fail;
        engine->pso_add_bias_2d              = make_pso("kernel_add_bias_2d", err);                   if (!err.empty()) goto fail;
        engine->pso_matvec                   = make_pso("kernel_matvec_q8_0", err);                   if (!err.empty()) goto fail;
        engine->pso_matvec_wide_k            = make_pso("kernel_matvec_q8_0_wide_k", err);            if (!err.empty()) goto fail;
        engine->pso_matvec_qkv               = make_pso("kernel_matvec_q8_0_qkv", err);               if (!err.empty()) goto fail;
        engine->pso_matvec_gate_up_silu      = make_pso("kernel_matvec_q8_0_gate_up_silu", err);      if (!err.empty()) goto fail;
        engine->pso_matvec_q4_k              = make_pso("kernel_matvec_q4_k", err);                   if (!err.empty()) goto fail;
        engine->pso_matvec_q4_k_gate_up_silu = make_pso("kernel_matvec_q4_k_gate_up_silu", err);      if (!err.empty()) goto fail;
        engine->pso_matvec_q6_k              = make_pso("kernel_matvec_q6_k", err);                   if (!err.empty()) goto fail;
        engine->pso_matvec_f16               = make_pso("kernel_matvec_f16", err);                    if (!err.empty()) goto fail;
        engine->pso_matvec_bf16              = make_pso("kernel_matvec_bf16", err);                   if (!err.empty()) goto fail;
        engine->pso_matmul_64x64             = make_pso("kernel_matmul_q8_0_prefill_64x64", err);     if (!err.empty()) goto fail;
        engine->pso_matmul_32x64             = make_pso("kernel_matmul_q8_0_prefill_32x64", err);     if (!err.empty()) goto fail;
        engine->pso_matmul_q4_k_64x64        = make_pso("kernel_matmul_q4_k_prefill_64x64", err);     if (!err.empty()) goto fail;
        engine->pso_matmul_q6_k_64x64        = make_pso("kernel_matmul_q6_k_prefill_64x64", err);     if (!err.empty()) goto fail;
        engine->pso_matmul_half_64x64        = make_pso("kernel_matmul_half_prefill_64x64", err);     if (!err.empty()) goto fail;
        engine->pso_rope_kv                  = make_pso("kernel_rope_kv_store", err);                 if (!err.empty()) goto fail;
        engine->pso_attn_decode_d64          = make_pso("kernel_gqa_attention_decode_d64", err);      if (!err.empty()) goto fail;
        engine->pso_attn_decode_d128         = make_pso("kernel_gqa_attention_decode_d128", err);     if (!err.empty()) goto fail;
        engine->pso_attn_prefill_d64         = make_pso("kernel_gqa_attention_prefill_d64", err);     if (!err.empty()) goto fail;
        engine->pso_attn_prefill_flash_d64   = make_pso("kernel_gqa_attention_prefill_flash_d64", err); if (!err.empty()) goto fail;
        engine->pso_attn_generic             = make_pso("kernel_gqa_attention_generic", err);         if (!err.empty()) goto fail;
        engine->pso_silu_mul                 = make_pso("kernel_silu_mul", err);                      if (!err.empty()) goto fail;
        engine->pso_add_inplace              = make_pso("kernel_add_inplace", err);                   if (!err.empty()) goto fail;
        engine->pso_argmax_s1                = make_pso("kernel_argmax_stage1", err);                 if (!err.empty()) goto fail;
        engine->pso_argmax_s2                = make_pso("kernel_argmax_stage2", err);                 if (!err.empty()) goto fail;

        engine->embed_tokens = engine->bind_weight(desc->embed_tokens, err);
        if (!err.empty()) goto fail;
        engine->lm_head = engine->bind_weight(desc->lm_head, err);
        if (!err.empty()) goto fail;

        engine->final_norm = [dev newBufferWithBytes:desc->final_norm
                                              length:uint64_t(desc->embed_dim) * sizeof(float)
                                             options:MTLResourceStorageModeShared];
        {
            const uint64_t rope_bytes =
                uint64_t(engine->max_context) * (desc->head_dim / 2) * sizeof(float);
            engine->rope_cos = [dev newBufferWithBytes:desc->rope_cos
                                                length:rope_bytes
                                               options:MTLResourceStorageModeShared];
            engine->rope_sin = [dev newBufferWithBytes:desc->rope_sin
                                                length:rope_bytes
                                               options:MTLResourceStorageModeShared];
        }
        if (!engine->final_norm || !engine->rope_cos || !engine->rope_sin) {
            err = "failed to allocate Metal norm/RoPE buffers";
            goto fail;
        }

        engine->layers.resize(desc->n_layers);
        for (uint32_t l = 0; l < desc->n_layers; ++l) {
            const EmberMetalLayerDesc& src_l = desc->layers[l];
            MetalLayerBuffers& dst_l = engine->layers[l];
            dst_l.norm_eps = src_l.norm_eps;
            dst_l.qk_norm_eps = src_l.qk_norm_eps;
            dst_l.attn_norm = [dev newBufferWithBytes:src_l.attn_norm
                                               length:uint64_t(desc->embed_dim) * sizeof(float)
                                              options:MTLResourceStorageModeShared];
            dst_l.ffn_norm  = [dev newBufferWithBytes:src_l.ffn_norm
                                               length:uint64_t(desc->embed_dim) * sizeof(float)
                                              options:MTLResourceStorageModeShared];
            if (!dst_l.attn_norm || !dst_l.ffn_norm) {
                err = "failed to allocate Metal layer norm buffers";
                goto fail;
            }
            if (src_l.q_norm != nullptr) {
                dst_l.q_norm = [dev newBufferWithBytes:src_l.q_norm
                                                length:uint64_t(desc->head_dim) * sizeof(float)
                                               options:MTLResourceStorageModeShared];
                if (!dst_l.q_norm) { err = "failed to allocate Metal q_norm buffer"; goto fail; }
            }
            if (src_l.k_norm != nullptr) {
                dst_l.k_norm = [dev newBufferWithBytes:src_l.k_norm
                                                length:uint64_t(desc->head_dim) * sizeof(float)
                                               options:MTLResourceStorageModeShared];
                if (!dst_l.k_norm) { err = "failed to allocate Metal k_norm buffer"; goto fail; }
            }
            dst_l.q_proj    = engine->bind_weight(src_l.q_proj, err);    if (!err.empty()) goto fail;
            dst_l.k_proj    = engine->bind_weight(src_l.k_proj, err);    if (!err.empty()) goto fail;
            dst_l.v_proj    = engine->bind_weight(src_l.v_proj, err);    if (!err.empty()) goto fail;
            dst_l.o_proj    = engine->bind_weight(src_l.o_proj, err);    if (!err.empty()) goto fail;
            dst_l.gate_proj = engine->bind_weight(src_l.gate_proj, err); if (!err.empty()) goto fail;
            dst_l.up_proj   = engine->bind_weight(src_l.up_proj, err);   if (!err.empty()) goto fail;
            dst_l.down_proj = engine->bind_weight(src_l.down_proj, err); if (!err.empty()) goto fail;
        }

        {
            const uint64_t kv_bytes = uint64_t(desc->n_layers) * desc->n_kv_heads *
                                      engine->max_context * desc->head_dim * sizeof(uint16_t);
            engine->kv_k = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
            engine->kv_v = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
            if (!engine->kv_k || !engine->kv_v) {
                err = "failed to allocate Metal KV cache";
                goto fail;
            }
        }

        if (!engine->ensure_scratch(16, err)) {
            goto fail;
        }
        return engine;

    fail:
        delete engine;
        set_error(err_buf, err_cap, err);
        return nullptr;
    }
}

void ember_metal_llama_destroy(EmberMetalLlamaEngine* engine) {
    @autoreleasepool {
        delete engine;
    }
}

void ember_metal_llama_device_name(
    const EmberMetalLlamaEngine* engine,
    char* name_buf,
    std::size_t name_cap
) {
    if (!engine || !name_buf || name_cap == 0) return;
    @autoreleasepool {
        const char* s = engine->device.name.UTF8String;
        if (!s) s = "unknown";
        set_error(name_buf, name_cap, s);
    }
}

int ember_metal_llama_forward_last_logits(
    EmberMetalLlamaEngine* engine,
    const uint32_t* token_ids,
    uint32_t n_tokens,
    uint32_t start_pos,
    float* logits_out,
    char* err_buf,
    std::size_t err_cap
) {
    if (!engine || !token_ids || !logits_out || n_tokens == 0) {
        set_error(err_buf, err_cap, "invalid arguments to Metal forward pass");
        return -1;
    }
    if (start_pos + n_tokens > engine->max_context) {
        set_error(err_buf, err_cap, "sequence position exceeds Metal KV cache capacity");
        return -2;
    }

    @autoreleasepool {
        std::string err;
        if (!engine->ensure_scratch(n_tokens, err)) {
            set_error(err_buf, err_cap, err);
            return -3;
        }

        std::memcpy(engine->buf_tokens.contents, token_ids, uint64_t(n_tokens) * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        engine->encode_forward(enc, n_tokens, start_pos, false);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal command buffer failed: ";
            msg += cb.error ? cb.error.localizedDescription.UTF8String : "unknown error";
            set_error(err_buf, err_cap, msg);
            return -4;
        }

        std::memcpy(logits_out, engine->buf_logits.contents, uint64_t(engine->vocab_size) * sizeof(float));
        return 0;
    }
}

int ember_metal_llama_forward_greedy(
    EmberMetalLlamaEngine* engine,
    const uint32_t* token_ids,
    uint32_t n_tokens,
    uint32_t start_pos,
    uint32_t* token_out,
    float* logit_out,
    char* err_buf,
    std::size_t err_cap
) {
    if (!engine || !token_ids || !token_out || !logit_out || n_tokens == 0) {
        set_error(err_buf, err_cap, "invalid arguments to Metal greedy forward pass");
        return -1;
    }
    if (start_pos + n_tokens > engine->max_context) {
        set_error(err_buf, err_cap, "sequence position exceeds Metal KV cache capacity");
        return -2;
    }

    @autoreleasepool {
        std::string err;
        if (!engine->ensure_scratch(n_tokens, err)) {
            set_error(err_buf, err_cap, err);
            return -3;
        }

        std::memcpy(engine->buf_tokens.contents, token_ids, uint64_t(n_tokens) * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        engine->encode_forward(enc, n_tokens, start_pos, true);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal command buffer failed: ";
            msg += cb.error ? cb.error.localizedDescription.UTF8String : "unknown error";
            set_error(err_buf, err_cap, msg);
            return -4;
        }

        const ArgmaxOut* res = reinterpret_cast<const ArgmaxOut*>(engine->buf_arg_out.contents);
        if (res->non_finite != 0u || res->token_id >= engine->vocab_size) {
            set_error(err_buf, err_cap, "Metal greedy forward produced non-finite logits");
            return -5;
        }
        *token_out = res->token_id;
        *logit_out = res->logit;
        return 0;
    }
}

int ember_metal_llama_decode_greedy_steps(
    EmberMetalLlamaEngine* engine,
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t* tokens_out,
    float* logits_out,
    char* err_buf,
    std::size_t err_cap
) {
    if (!engine || !tokens_out || !logits_out || n_steps == 0 || n_steps > kMaxGreedyBatch) {
        set_error(err_buf, err_cap, "invalid arguments to Metal greedy batch decode");
        return -1;
    }
    if (start_pos + n_steps > engine->max_context) {
        set_error(err_buf, err_cap, "sequence position exceeds Metal KV cache capacity");
        return -2;
    }

    @autoreleasepool {
        std::string err;
        if (!engine->ensure_scratch(1u, err)) {
            set_error(err_buf, err_cap, err);
            return -3;
        }

        std::memcpy(engine->buf_tokens.contents, &first_token, sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t s = 0; s < n_steps; ++s) {
            id<MTLBuffer> tok_buf = (s == 0u) ? engine->buf_tokens : engine->buf_arg_out;
            uint64_t tok_off = (s == 0u) ? 0u : uint64_t(s - 1u) * sizeof(ArgmaxOut);
            uint64_t out_off = uint64_t(s) * sizeof(ArgmaxOut);
            engine->encode_forward(enc, 1u, start_pos + s, true, tok_buf, tok_off, out_off);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal command buffer failed: ";
            msg += cb.error ? cb.error.localizedDescription.UTF8String : "unknown error";
            set_error(err_buf, err_cap, msg);
            return -4;
        }

        const ArgmaxOut* outs = reinterpret_cast<const ArgmaxOut*>(engine->buf_arg_out.contents);
        for (uint32_t s = 0; s < n_steps; ++s) {
            if (outs[s].non_finite != 0u || outs[s].token_id >= engine->vocab_size ||
                !std::isfinite(outs[s].logit)) {
                set_error(err_buf, err_cap, "Metal greedy batch decode produced non-finite logits");
                return -5;
            }
            tokens_out[s] = outs[s].token_id;
            logits_out[s] = outs[s].logit;
        }
        return 0;
    }
}

int ember_metal_llama_forward_hooked(
    EmberMetalLlamaEngine* engine,
    const uint32_t* token_ids,
    uint32_t n_tokens,
    uint32_t start_pos,
    const uint8_t* layer_masks,
    uint8_t global_mask,
    EmberMetalHookCallback callback,
    void* user_data,
    float* logits_out,
    char* err_buf,
    std::size_t err_cap
) {
    if (!engine || !token_ids || !logits_out || n_tokens == 0) {
        set_error(err_buf, err_cap, "invalid arguments to Metal hooked forward pass");
        return -1;
    }
    if (start_pos + n_tokens > engine->max_context) {
        set_error(err_buf, err_cap, "sequence position exceeds Metal KV cache capacity");
        return -2;
    }

    bool any_layer_hook = false;
    if (layer_masks != nullptr) {
        for (uint32_t l = 0; l < engine->n_layers; ++l) {
            if (layer_masks[l] != 0u) {
                any_layer_hook = true;
                break;
            }
        }
    }
    const bool need_before_logits = (global_mask & EMBER_METAL_GLOBAL_BEFORE_LOGITS) != 0u;
    const bool need_after_logits  = (global_mask & EMBER_METAL_GLOBAL_AFTER_LOGITS) != 0u;

    if (!any_layer_hook && !need_before_logits && !need_after_logits) {
        return ember_metal_llama_forward_last_logits(
            engine, token_ids, n_tokens, start_pos, logits_out, err_buf, err_cap
        );
    }
    if (!callback) {
        set_error(err_buf, err_cap, "hooked Metal forward pass requires a non-null callback");
        return -1;
    }

    @autoreleasepool {
        std::string err;
        if (!engine->ensure_scratch(n_tokens, err)) {
            set_error(err_buf, err_cap, err);
            return -3;
        }
        const uint32_t q_dim = engine->n_heads * engine->head_dim;
        const uint64_t max_hook_elems = std::max(
            uint64_t(n_tokens) * engine->embed_dim,
            uint64_t(n_tokens) * q_dim
        );
        if (any_layer_hook || need_before_logits) {
            if (!engine->ensure_hook_staging(max_hook_elems * sizeof(float), err)) {
                set_error(err_buf, err_cap, err);
                return -3;
            }
        }

        std::memcpy(engine->buf_tokens.contents, token_ids, uint64_t(n_tokens) * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [engine->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto flush_and_hook = [&](
            uint32_t stage,
            uint32_t layer,
            id<MTLBuffer> gpu_buf,
            uint32_t rows,
            uint32_t cols
        ) -> int {
            const uint64_t nbytes = uint64_t(rows) * uint64_t(cols) * sizeof(float);
            [enc endEncoding];
            {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:gpu_buf
                        sourceOffset:0
                            toBuffer:engine->buf_hook_tmp
                   destinationOffset:0
                                size:nbytes];
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::string msg = "Metal command buffer failed before hook: ";
                msg += cb.error ? cb.error.localizedDescription.UTF8String : "unknown error";
                set_error(err_buf, err_cap, msg);
                return -4;
            }

            uint32_t mutated = 0u;
            int cb_rc = callback(
                user_data,
                stage,
                layer,
                reinterpret_cast<float*>(engine->buf_hook_tmp.contents),
                rows,
                cols,
                &mutated,
                err_buf,
                err_cap
            );
            if (cb_rc != 0) {
                return -6;
            }

            cb = [engine->queue commandBuffer];
            if (mutated != 0u) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:engine->buf_hook_tmp
                        sourceOffset:0
                            toBuffer:gpu_buf
                   destinationOffset:0
                                size:nbytes];
                [blit endEncoding];
            }
            enc = [cb computeCommandEncoder];
            return 0;
        };

        // 1. Token embeddings
        engine->encode_embed(enc, n_tokens, engine->buf_tokens, 0u);

        // 2. Transformer layers
        for (uint32_t l = 0; l < engine->n_layers; ++l) {
            const uint8_t mask = layer_masks ? layer_masks[l] : 0u;

            if (mask & EMBER_METAL_LAYER_BEFORE_LAYER) {
                int rc = flush_and_hook(
                    EMBER_METAL_STAGE_BEFORE_LAYER, l, engine->buf_x, n_tokens, engine->embed_dim
                );
                if (rc != 0) return rc;
            }

            engine->encode_layer_to_attention_heads(enc, l, n_tokens, start_pos);

            if (mask & EMBER_METAL_LAYER_BEFORE_O_PROJ) {
                int rc = flush_and_hook(
                    EMBER_METAL_STAGE_BEFORE_O_PROJ, l, engine->buf_attn, n_tokens, q_dim
                );
                if (rc != 0) return rc;
            }

            if (mask & EMBER_METAL_LAYER_AFTER_ATTENTION) {
                // De-fuse o_proj residual add so hook observes/intervenes pre-residual.
                engine->encode_linear(enc, engine->buf_attn, 0, engine->layers[l].o_proj,
                                      engine->buf_proj, n_tokens, false);
                int rc = flush_and_hook(
                    EMBER_METAL_STAGE_AFTER_ATTENTION, l, engine->buf_proj, n_tokens, engine->embed_dim
                );
                if (rc != 0) return rc;
                engine->encode_add_inplace(enc, engine->buf_x, engine->buf_proj,
                                           n_tokens * engine->embed_dim);
            } else {
                engine->encode_linear(enc, engine->buf_attn, 0, engine->layers[l].o_proj,
                                      engine->buf_x, n_tokens, true);
            }

            if (mask & EMBER_METAL_LAYER_AFTER_MLP) {
                // De-fuse down_proj residual add so hook observes/intervenes pre-residual.
                engine->encode_layer_mlp(enc, l, n_tokens, false);
                int rc = flush_and_hook(
                    EMBER_METAL_STAGE_AFTER_MLP, l, engine->buf_proj, n_tokens, engine->embed_dim
                );
                if (rc != 0) return rc;
                engine->encode_add_inplace(enc, engine->buf_x, engine->buf_proj,
                                           n_tokens * engine->embed_dim);
            } else {
                engine->encode_layer_mlp(enc, l, n_tokens, true);
            }

            if (mask & EMBER_METAL_LAYER_AFTER_LAYER) {
                int rc = flush_and_hook(
                    EMBER_METAL_STAGE_AFTER_LAYER, l, engine->buf_x, n_tokens, engine->embed_dim
                );
                if (rc != 0) return rc;
            }
        }

        // 3. Final RMSNorm on last token only
        engine->encode_final_norm(enc, n_tokens);
        if (need_before_logits) {
            int rc = flush_and_hook(
                EMBER_METAL_STAGE_BEFORE_LOGITS, 0u, engine->buf_norm, 1u, engine->embed_dim
            );
            if (rc != 0) return rc;
        }

        // 4. LM head (M = 1) into shared `buf_logits`
        engine->encode_linear(enc, engine->buf_norm, 0, engine->lm_head, engine->buf_logits, 1u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::string msg = "Metal command buffer failed: ";
            msg += cb.error ? cb.error.localizedDescription.UTF8String : "unknown error";
            set_error(err_buf, err_cap, msg);
            return -4;
        }

        if (need_after_logits) {
            uint32_t mutated = 0u;
            int cb_rc = callback(
                user_data,
                EMBER_METAL_STAGE_AFTER_LOGITS,
                0u,
                reinterpret_cast<float*>(engine->buf_logits.contents),
                1u,
                engine->vocab_size,
                &mutated,
                err_buf,
                err_cap
            );
            if (cb_rc != 0) {
                return -6;
            }
        }

        std::memcpy(logits_out, engine->buf_logits.contents, uint64_t(engine->vocab_size) * sizeof(float));
        return 0;
    }
}

} // extern "C"
