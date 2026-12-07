//! Thin Rust FFI bindings to Ember's surgical C++20 SIMD kernels.
//!
//! Every kernel compiled here uses `-ffp-contract=off` and preserves Ember's
//! exact block accumulation order so outputs remain bit-identical to the
//! scalar and Rust reference kernels.

#![deny(unsafe_op_in_unsafe_fn)]

/// Four Q8_0 activation rows of one block, interleaved in 4-byte groups.
/// Layout-identical to `EmberQ8x4Block` in `cpp/q8_kernels.hpp`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Q8x4Block {
    pub quants: [i8; 4 * 32],
    pub scales: [f32; 4],
}

impl Q8x4Block {
    pub const ZERO: Self = Self {
        quants: [0; 4 * 32],
        scales: [0.0; 4],
    };
}

#[cfg(target_arch = "aarch64")]
unsafe extern "C" {
    fn ember_cpp_q8_gemm_pack_group(
        x_group: *const u8,
        valid_rows: usize,
        blocks: usize,
        dst: *mut Q8x4Block,
    );

    fn ember_cpp_q8_gemm_task(
        packed: *const Q8x4Block,
        rows: usize,
        weights: *const u8,
        out_features: usize,
        blocks: usize,
        g0: usize,
        g1: usize,
        c0: usize,
        c1: usize,
        out: *mut f32,
    );

    fn ember_cpp_q8_decode_rows(
        x: *const u8,
        weights: *const u8,
        blocks: usize,
        out_rows: usize,
        out: *mut f32,
    );

    fn ember_cpp_q8_decode_interleaved(
        x: *const u8,
        quants: *const u8,
        scales: *const u8,
        blocks: usize,
        start: usize,
        out_rows: usize,
        out: *mut f32,
    );

    fn ember_cpp_quantize_q8_0_blocks(src: *const f32, blocks: usize, dst: *mut u8);
}

/// Pack `valid_rows` (1..=4) Q8_0 activation rows of `blocks` blocks each into
/// `dst` using the C++20 NEON transpose kernel.
///
/// # Safety
/// Requires aarch64 NEON + FP16. `x_group` must contain at least
/// `valid_rows * blocks * 34` bytes, `valid_rows` must be in `1..=4`, and
/// `dst` must hold at least `blocks` entries.
#[cfg(target_arch = "aarch64")]
pub unsafe fn q8_gemm_pack_group(
    x_group: *const u8,
    valid_rows: usize,
    blocks: usize,
    dst: *mut Q8x4Block,
) {
    // SAFETY: caller upholds CPU feature, row count, and buffer bounds.
    unsafe {
        ember_cpp_q8_gemm_pack_group(x_group, valid_rows, blocks, dst);
    }
}

/// Execute one parallel Q8_0 prefill GEMM task for row-groups `g0..g1` and
/// output columns `c0..c1`.
///
/// # Safety
/// Requires aarch64 NEON + dotprod + FP16. Buffers must satisfy the validated
/// GEMM shapes and disjoint output ownership across concurrent tasks.
#[cfg(target_arch = "aarch64")]
#[allow(
    clippy::too_many_arguments,
    reason = "FFI kernel signature: buffers, shapes and tile bounds stay explicit"
)]
pub unsafe fn q8_gemm_task(
    packed: *const Q8x4Block,
    rows: usize,
    weights: *const u8,
    out_features: usize,
    blocks: usize,
    g0: usize,
    g1: usize,
    c0: usize,
    c1: usize,
    out: *mut f32,
) {
    // SAFETY: caller upholds CPU feature, bounds, and disjoint task output.
    unsafe {
        ember_cpp_q8_gemm_task(
            packed,
            rows,
            weights,
            out_features,
            blocks,
            g0,
            g1,
            c0,
            c1,
            out,
        );
    }
}

/// Single-row Q8_0 decode matvec over contiguous weight rows.
///
/// # Safety
/// Requires aarch64 NEON + dotprod + FP16. `x` must hold `blocks * 34` bytes,
/// `weights` must hold `out_rows * blocks * 34` bytes, and `out` must hold
/// `out_rows` writable floats.
#[cfg(target_arch = "aarch64")]
pub unsafe fn q8_decode_rows(
    x: *const u8,
    weights: *const u8,
    blocks: usize,
    out_rows: usize,
    out: *mut f32,
) {
    // SAFETY: caller upholds CPU feature and buffer bounds.
    unsafe {
        ember_cpp_q8_decode_rows(x, weights, blocks, out_rows, out);
    }
}

/// Single-row Q8_0 decode matvec over 4-row interleaved weight stripes.
///
/// # Safety
/// Requires aarch64 NEON + dotprod + FP16. `x`, `quants`, `scales`, and `out`
/// must cover rows `start..start + out_rows` of `blocks` blocks each.
#[cfg(target_arch = "aarch64")]
pub unsafe fn q8_decode_interleaved(
    x: *const u8,
    quants: *const u8,
    scales: *const u8,
    blocks: usize,
    start: usize,
    out_rows: usize,
    out: *mut f32,
) {
    // SAFETY: caller upholds CPU feature and buffer bounds.
    unsafe {
        ember_cpp_q8_decode_interleaved(x, quants, scales, blocks, start, out_rows, out);
    }
}

/// Quantize `blocks` contiguous 32-float blocks into Q8_0 bytes (`blocks * 34`).
///
/// # Safety
/// Requires aarch64 NEON + FP16. `src` must hold `blocks * 32` floats and `dst`
/// must hold `blocks * 34` writable bytes.
#[cfg(target_arch = "aarch64")]
pub unsafe fn quantize_q8_0_blocks(src: *const f32, blocks: usize, dst: *mut u8) {
    // SAFETY: caller upholds CPU feature and buffer bounds.
    unsafe {
        ember_cpp_quantize_q8_0_blocks(src, blocks, dst);
    }
}

/// Objective-C++ / Metal GPU execution bridge (macOS only, `metal` feature).
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal {
    use std::ffi::CStr;

    /// Weight encoding dtype matching `EmberMetalWeightDtype`.
    pub const DTYPE_Q8_0: u32 = 0;
    pub const DTYPE_Q4_K: u32 = 1;
    pub const DTYPE_Q6_K: u32 = 2;
    pub const DTYPE_F16: u32 = 3;
    pub const DTYPE_BF16: u32 = 4;

    /// Hook stage IDs matching `EmberMetalHookStage`.
    pub const STAGE_BEFORE_LAYER: u32 = 0;
    pub const STAGE_BEFORE_O_PROJ: u32 = 1;
    pub const STAGE_AFTER_ATTENTION: u32 = 2;
    pub const STAGE_AFTER_MLP: u32 = 3;
    pub const STAGE_AFTER_LAYER: u32 = 4;
    pub const STAGE_BEFORE_LOGITS: u32 = 5;
    pub const STAGE_AFTER_LOGITS: u32 = 6;

    /// Per-layer hook bitmask flags matching `EmberMetalLayerHookBits`.
    pub const LAYER_BEFORE_LAYER: u8 = 1 << 0;
    pub const LAYER_BEFORE_O_PROJ: u8 = 1 << 1;
    pub const LAYER_AFTER_ATTENTION: u8 = 1 << 2;
    pub const LAYER_AFTER_MLP: u8 = 1 << 3;
    pub const LAYER_AFTER_LAYER: u8 = 1 << 4;

    /// Global hook bitmask flags matching `EmberMetalGlobalHookBits`.
    pub const GLOBAL_BEFORE_LOGITS: u8 = 1 << 0;
    pub const GLOBAL_AFTER_LOGITS: u8 = 1 << 1;

    /// Synchronous C callback matching `EmberMetalHookCallback`.
    pub type HookCallback = unsafe extern "C" fn(
        user_data: *mut core::ffi::c_void,
        stage: u32,
        layer: u32,
        data: *mut f32,
        rows: u32,
        cols: u32,
        mutated: *mut u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    /// Raw descriptor for one quantized or half-precision weight matrix (zero-copy mmap or owned bytes).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct WeightDesc {
        pub mmap_base: *const u8,
        pub mmap_len: usize,
        pub byte_offset: usize,
        pub data_ptr: *const u8,
        pub data_len: usize,
        pub bias_ptr: *const f32,
        pub out_features: u32,
        pub in_features: u32,
        pub dtype: u32,
        pub _pad: u32,
    }

    /// Raw descriptor for one Llama/Qwen transformer layer.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct LayerDesc {
        pub attn_norm: *const f32,
        pub ffn_norm: *const f32,
        pub q_norm: *const f32,
        pub k_norm: *const f32,
        pub norm_eps: f32,
        pub qk_norm_eps: f32,
        pub q_proj: WeightDesc,
        pub k_proj: WeightDesc,
        pub v_proj: WeightDesc,
        pub o_proj: WeightDesc,
        pub gate_proj: WeightDesc,
        pub up_proj: WeightDesc,
        pub down_proj: WeightDesc,
    }

    /// Raw descriptor for a complete Llama / Qwen2.5 / Qwen3 model.
    #[repr(C)]
    pub struct LlamaDesc {
        pub n_layers: u32,
        pub n_heads: u32,
        pub n_kv_heads: u32,
        pub embed_dim: u32,
        pub head_dim: u32,
        pub inter_dim: u32,
        pub vocab_size: u32,
        pub max_seq_len: u32,
        pub rope_layout: u32,
        pub qk_norm_order: u32,
        pub final_norm_eps: f32,
        pub final_norm: *const f32,
        pub rope_cos: *const f32,
        pub rope_sin: *const f32,
        pub embed_tokens: WeightDesc,
        pub lm_head: WeightDesc,
        pub layers: *const LayerDesc,
    }

    #[repr(C)]
    pub struct EngineHandle {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        fn ember_metal_is_available() -> i32;
        fn ember_metal_llama_create(
            desc: *const LlamaDesc,
            max_context_len: u32,
            err_buf: *mut u8,
            err_cap: usize,
        ) -> *mut EngineHandle;
        fn ember_metal_llama_destroy(engine: *mut EngineHandle);
        fn ember_metal_llama_device_name(
            engine: *const EngineHandle,
            name_buf: *mut u8,
            name_cap: usize,
        );
        fn ember_metal_llama_forward_last_logits(
            engine: *mut EngineHandle,
            token_ids: *const u32,
            n_tokens: u32,
            start_pos: u32,
            logits_out: *mut f32,
            err_buf: *mut u8,
            err_cap: usize,
        ) -> i32;
        fn ember_metal_llama_forward_greedy(
            engine: *mut EngineHandle,
            token_ids: *const u32,
            n_tokens: u32,
            start_pos: u32,
            token_out: *mut u32,
            logit_out: *mut f32,
            err_buf: *mut u8,
            err_cap: usize,
        ) -> i32;
        fn ember_metal_llama_decode_greedy_steps(
            engine: *mut EngineHandle,
            first_token: u32,
            start_pos: u32,
            n_steps: u32,
            tokens_out: *mut u32,
            logits_out: *mut f32,
            err_buf: *mut u8,
            err_cap: usize,
        ) -> i32;
        fn ember_metal_llama_forward_hooked(
            engine: *mut EngineHandle,
            token_ids: *const u32,
            n_tokens: u32,
            start_pos: u32,
            layer_masks: *const u8,
            global_mask: u8,
            callback: HookCallback,
            user_data: *mut core::ffi::c_void,
            logits_out: *mut f32,
            err_buf: *mut u8,
            err_cap: usize,
        ) -> i32;
    }

    fn read_c_string(buf: &[u8]) -> String {
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        CStr::from_bytes_with_nul(&buf[..=nul.min(buf.len() - 1)])
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    /// Whether a Metal GPU device is available to this process.
    pub fn is_available() -> bool {
        // SAFETY: side-effect-free device query.
        unsafe { ember_metal_is_available() != 0 }
    }

    /// Create a Metal Llama engine from validated model pointers.
    ///
    /// # Safety
    /// Every pointer inside `desc` (including any zero-copy `mmap_base`) must
    /// remain valid for the lifetime of the returned `EngineHandle`.
    pub unsafe fn create_engine(
        desc: &LlamaDesc,
        max_context_len: u32,
    ) -> Result<*mut EngineHandle, String> {
        let mut err = [0u8; 512];
        // SAFETY: caller upholds pointer lifetimes in `desc`.
        let handle =
            unsafe { ember_metal_llama_create(desc, max_context_len, err.as_mut_ptr(), err.len()) };
        if handle.is_null() {
            return Err(read_c_string(&err));
        }
        Ok(handle)
    }

    /// Destroy a Metal Llama engine.
    ///
    /// # Safety
    /// `handle` must be a valid non-null handle returned by [`create_engine`]
    /// and must not be used afterward.
    pub unsafe fn destroy_engine(handle: *mut EngineHandle) {
        // SAFETY: caller transfers exclusive ownership of `handle`.
        unsafe {
            ember_metal_llama_destroy(handle);
        }
    }

    /// Query the GPU device name.
    ///
    /// # Safety
    /// `handle` must be a live handle returned by [`create_engine`].
    pub unsafe fn device_name(handle: *const EngineHandle) -> String {
        let mut buf = [0u8; 256];
        // SAFETY: caller guarantees `handle` is live and `buf` is writable.
        unsafe {
            ember_metal_llama_device_name(handle, buf.as_mut_ptr(), buf.len());
        }
        read_c_string(&buf)
    }

    /// Run a forward pass over `token_ids` starting at `start_pos`, writing the
    /// last token's logits into `logits_out`.
    ///
    /// # Safety
    /// `handle` must be live and exclusively borrowed, and `logits_out.len()`
    /// must equal the model's `vocab_size`.
    pub unsafe fn forward_last_logits(
        handle: *mut EngineHandle,
        token_ids: &[u32],
        start_pos: u32,
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        let mut err = [0u8; 512];
        let n_tokens = u32::try_from(token_ids.len())
            .map_err(|_| "token batch length exceeds u32".to_string())?;
        // SAFETY: caller guarantees `handle` is live and `logits_out` is sized for vocab.
        let rc = unsafe {
            ember_metal_llama_forward_last_logits(
                handle,
                token_ids.as_ptr(),
                n_tokens,
                start_pos,
                logits_out.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(read_c_string(&err));
        }
        Ok(())
    }

    /// Run a forward pass over `token_ids` starting at `start_pos` and compute
    /// greedy argmax directly on GPU, returning `(token_id, max_logit)`.
    ///
    /// # Safety
    /// `handle` must be live and exclusively borrowed.
    pub unsafe fn forward_greedy(
        handle: *mut EngineHandle,
        token_ids: &[u32],
        start_pos: u32,
    ) -> Result<(u32, f32), String> {
        let mut err = [0u8; 512];
        let mut token_out = 0u32;
        let mut logit_out = 0.0f32;
        let n_tokens = u32::try_from(token_ids.len())
            .map_err(|_| "token batch length exceeds u32".to_string())?;
        // SAFETY: caller guarantees `handle` is live; output pointers are valid locals.
        let rc = unsafe {
            ember_metal_llama_forward_greedy(
                handle,
                token_ids.as_ptr(),
                n_tokens,
                start_pos,
                &mut token_out,
                &mut logit_out,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(read_c_string(&err));
        }
        Ok((token_out, logit_out))
    }

    /// Run `tokens_out.len()` (`1..=32`) autoregressive greedy decode steps
    /// in a single Metal command buffer, feeding `first_token` at `start_pos`
    /// and chaining each step's GPU argmax directly into the next step's
    /// embedding lookup on GPU.
    ///
    /// # Safety
    /// `handle` must be live and exclusively borrowed.
    pub unsafe fn decode_greedy_steps(
        handle: *mut EngineHandle,
        first_token: u32,
        start_pos: u32,
        tokens_out: &mut [u32],
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        if tokens_out.len() != logits_out.len() {
            return Err("tokens_out and logits_out length mismatch".to_string());
        }
        let n_steps = u32::try_from(tokens_out.len())
            .map_err(|_| "greedy step batch exceeds u32".to_string())?;
        let mut err = [0u8; 512];
        // SAFETY: caller guarantees `handle` is live; output slices have length `n_steps`.
        let rc = unsafe {
            ember_metal_llama_decode_greedy_steps(
                handle,
                first_token,
                start_pos,
                n_steps,
                tokens_out.as_mut_ptr(),
                logits_out.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(read_c_string(&err));
        }
        Ok(())
    }

    /// Run a forward pass over `token_ids` starting at `start_pos` with
    /// selective per-layer / global hook callbacks on unified shared memory.
    ///
    /// # Safety
    /// `handle` must be live and exclusively borrowed, `layer_masks.len()`
    /// must match the model's `n_layers` (or be empty), `logits_out.len()`
    /// must equal `vocab_size`, and `user_data` must be valid for the duration
    /// of this call whenever `callback` is invoked.
    #[allow(
        clippy::too_many_arguments,
        reason = "FFI hook bridge mirrors C ABI parameters explicitly"
    )]
    pub unsafe fn forward_hooked(
        handle: *mut EngineHandle,
        token_ids: &[u32],
        start_pos: u32,
        layer_masks: &[u8],
        global_mask: u8,
        callback: HookCallback,
        user_data: *mut core::ffi::c_void,
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        let mut err = [0u8; 512];
        let n_tokens = u32::try_from(token_ids.len())
            .map_err(|_| "token batch length exceeds u32".to_string())?;
        let masks_ptr = if layer_masks.is_empty() {
            core::ptr::null()
        } else {
            layer_masks.as_ptr()
        };
        // SAFETY: caller upholds handle liveness, mask/logits lengths, and callback user_data validity.
        let rc = unsafe {
            ember_metal_llama_forward_hooked(
                handle,
                token_ids.as_ptr(),
                n_tokens,
                start_pos,
                masks_ptr,
                global_mask,
                callback,
                user_data,
                logits_out.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(read_c_string(&err));
        }
        Ok(())
    }
}
