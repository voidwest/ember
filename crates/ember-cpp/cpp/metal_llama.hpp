#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

enum EmberMetalWeightDtype : uint32_t {
    EMBER_METAL_DTYPE_Q8_0 = 0,
    EMBER_METAL_DTYPE_Q4_K = 1,
    EMBER_METAL_DTYPE_Q6_K = 2,
    EMBER_METAL_DTYPE_F16  = 3,
    EMBER_METAL_DTYPE_BF16 = 4,
};

// Describes one quantized or half-precision weight matrix backed either by a
// shared mmap region (zero-copy via `newBufferWithBytesNoCopy`) or owned bytes.
struct EmberMetalWeightDesc {
    // Base pointer of the backing mmap (if `mmap_len > 0`), otherwise null.
    const uint8_t* mmap_base;
    std::size_t mmap_len;
    // Byte offset from `mmap_base` (or ignored when `mmap_len == 0`).
    std::size_t byte_offset;
    // Direct data pointer (used when `mmap_len == 0` or if NoCopy fails).
    const uint8_t* data_ptr;
    std::size_t data_len;
    // Optional F32 bias of length `out_features` (Qwen2/2.5 Q/K/V), or null.
    const float* bias_ptr;
    uint32_t out_features;
    uint32_t in_features;
    uint32_t dtype;
    uint32_t _pad;
};

struct EmberMetalLayerDesc {
    const float* attn_norm;
    const float* ffn_norm;
    // Optional Qwen3 headwise RMSNorm weights of shape [head_dim], or null.
    const float* q_norm;
    const float* k_norm;
    float norm_eps;
    float qk_norm_eps;
    EmberMetalWeightDesc q_proj;
    EmberMetalWeightDesc k_proj;
    EmberMetalWeightDesc v_proj;
    EmberMetalWeightDesc o_proj;
    EmberMetalWeightDesc gate_proj;
    EmberMetalWeightDesc up_proj;
    EmberMetalWeightDesc down_proj;
};

struct EmberMetalLlamaDesc {
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t embed_dim;
    uint32_t head_dim;
    uint32_t inter_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    // 0 = AdjacentPair (Llama), 1 = SplitHalf (Qwen)
    uint32_t rope_layout;
    // 0 = AfterRope (Qwen3 GGUF default), 1 = BeforeRope
    uint32_t qk_norm_order;
    float final_norm_eps;
    const float* final_norm;
    // Precomputed RoPE tables of shape [max_seq_len, head_dim / 2].
    const float* rope_cos;
    const float* rope_sin;
    EmberMetalWeightDesc embed_tokens;
    EmberMetalWeightDesc lm_head;
    const EmberMetalLayerDesc* layers;
};

struct EmberMetalLlamaEngine;

// Returns 1 if a Metal GPU device is available on this host, 0 otherwise.
int ember_metal_is_available(void);

// Create a Metal Llama execution engine. Returns null on failure and writes a
// human-readable diagnostic into `err_buf` (if non-null and `err_cap > 0`).
EmberMetalLlamaEngine* ember_metal_llama_create(
    const EmberMetalLlamaDesc* desc,
    uint32_t max_context_len,
    char* err_buf,
    std::size_t err_cap
);

// Destroy the engine and release all Metal buffers and pipelines.
void ember_metal_llama_destroy(EmberMetalLlamaEngine* engine);

// Copy the Metal GPU device name into `name_buf` (null-terminated).
void ember_metal_llama_device_name(
    const EmberMetalLlamaEngine* engine,
    char* name_buf,
    std::size_t name_cap
);

// Run a full forward pass for `n_tokens` starting at `start_pos` in a single
// Metal command buffer, writing the last token's `[vocab_size]` logits into
// `logits_out`. Returns 0 on success, non-zero on error.
int ember_metal_llama_forward_last_logits(
    EmberMetalLlamaEngine* engine,
    const uint32_t* token_ids,
    uint32_t n_tokens,
    uint32_t start_pos,
    float* logits_out,
    char* err_buf,
    std::size_t err_cap
);

// Run a full forward pass and compute greedy argmax directly on GPU without
// copying the `[vocab_size]` logits buffer back to CPU.
// Writes the winning token ID to `*token_out` and its logit to `*logit_out`.
// Returns 0 on success, non-zero on error (including non-finite logits).
int ember_metal_llama_forward_greedy(
    EmberMetalLlamaEngine* engine,
    const uint32_t* token_ids,
    uint32_t n_tokens,
    uint32_t start_pos,
    uint32_t* token_out,
    float* logit_out,
    char* err_buf,
    std::size_t err_cap
);

// Run `n_steps` (1..=32) autoregressive single-token greedy decode steps inside
// a single Metal command buffer, starting by feeding `first_token` at `start_pos`
// and feeding each step's GPU argmax output directly into the next step's
// embedding lookup without returning to the CPU between tokens.
// Writes `n_steps` predicted tokens to `tokens_out` and their logits to `logits_out`.
int ember_metal_llama_decode_greedy_steps(
    EmberMetalLlamaEngine* engine,
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t* tokens_out,
    float* logits_out,
    char* err_buf,
    std::size_t err_cap
);

// Semantic hook stage IDs matching `ActivationStage` in `ember-core`.
enum EmberMetalHookStage : uint32_t {
    EMBER_METAL_STAGE_BEFORE_LAYER    = 0,
    EMBER_METAL_STAGE_BEFORE_O_PROJ   = 1,
    EMBER_METAL_STAGE_AFTER_ATTENTION = 2,
    EMBER_METAL_STAGE_AFTER_MLP       = 3,
    EMBER_METAL_STAGE_AFTER_LAYER     = 4,
    EMBER_METAL_STAGE_BEFORE_LOGITS   = 5,
    EMBER_METAL_STAGE_AFTER_LOGITS    = 6,
};

// Bitmask flags for per-layer `layer_masks[l]`.
enum EmberMetalLayerHookBits : uint8_t {
    EMBER_METAL_LAYER_BEFORE_LAYER    = 1u << 0,
    EMBER_METAL_LAYER_BEFORE_O_PROJ   = 1u << 1,
    EMBER_METAL_LAYER_AFTER_ATTENTION = 1u << 2,
    EMBER_METAL_LAYER_AFTER_MLP       = 1u << 3,
    EMBER_METAL_LAYER_AFTER_LAYER     = 1u << 4,
};

// Bitmask flags for `global_mask`.
enum EmberMetalGlobalHookBits : uint8_t {
    EMBER_METAL_GLOBAL_BEFORE_LOGITS = 1u << 0,
    EMBER_METAL_GLOBAL_AFTER_LOGITS  = 1u << 1,
};

// Synchronous hook callback invoked on unified shared f32 storage when a
// selected hook site fires. `data` contains `rows * cols` contiguous floats.
// Set `*mutated = 1` if `data` was modified in place; return 0 on success or
// non-zero to abort the forward pass (writing a message into `err_buf`).
typedef int (*EmberMetalHookCallback)(
    void* user_data,
    uint32_t stage,
    uint32_t layer,
    float* data,
    uint32_t rows,
    uint32_t cols,
    uint32_t* mutated,
    char* err_buf,
    std::size_t err_cap
);

// Run a full forward pass with selective activation observation/intervention.
// Unhooked layers remain fused in a single Metal command buffer; hooked sites
// synchronize and de-fuse only where enabled by `layer_masks` / `global_mask`.
// `layer_masks` must have length `n_layers` (or be null if no per-layer hooks).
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
);

} // extern "C"
