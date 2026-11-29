//! Apple Silicon Metal GPU execution session for Q8_0 Llama models.
//!
//! Wraps the Objective-C++ / MSL engine in `ember-cpp` with Rust lifetime
//! tracking: a [`MetalLlamaSession`] borrows the loaded [`Llama`] model so
//! zero-copy `newBufferWithBytesNoCopy` views over the GGUF `Mmap` remain
//! statically valid for the entire session.
//!
//! Note on determinism: Metal GPU execution uses hardware `simdgroup_matrix`
//! (`half` inputs with `float32` accumulation) for prefill and parallel
//! `simd_sum` reductions for decode. It is numerically close to CPU `reference`
//! (typically <1e-2 max logit delta, matching greedy tokens) rather than
//! bit-identical, and is therefore opt-in.

use crate::backend::CpuBackend;
use crate::half_weight::{HalfDtype, HalfWeight};
use crate::llama::{Llama, LlamaEmbedding, QkNormOrder, RopeLayout};
use crate::model::{Linear, WeightKindView};
use crate::quant::QuantizedWeight;
use crate::quant_k::{KQuantDtype, KQuantWeight};
use ember_cpp::metal as ffi;
use std::marker::PhantomData;

/// Returns `true` if a Metal GPU device is available to this process.
pub fn is_available() -> bool {
    ffi::is_available()
}

fn q8_weight_desc(w: &QuantizedWeight, bias_ptr: *const f32) -> Result<ffi::WeightDesc, String> {
    let data = w.data();
    let (mmap_base, mmap_len, byte_offset) = w.mmap_backing().unwrap_or((std::ptr::null(), 0, 0));
    let out_features = u32::try_from(w.out_features())
        .map_err(|_| "weight out_features exceeds u32".to_string())?;
    let in_features =
        u32::try_from(w.in_features()).map_err(|_| "weight in_features exceeds u32".to_string())?;
    Ok(ffi::WeightDesc {
        mmap_base,
        mmap_len,
        byte_offset,
        data_ptr: data.as_ptr(),
        data_len: data.len(),
        bias_ptr,
        out_features,
        in_features,
        dtype: ffi::DTYPE_Q8_0,
        _pad: 0,
    })
}

fn kquant_weight_desc(w: &KQuantWeight, bias_ptr: *const f32) -> Result<ffi::WeightDesc, String> {
    let data = w.data();
    let (mmap_base, mmap_len, byte_offset) = w.mmap_backing().unwrap_or((std::ptr::null(), 0, 0));
    let out_features = u32::try_from(w.out_features())
        .map_err(|_| "K-quant out_features exceeds u32".to_string())?;
    let in_features = u32::try_from(w.in_features())
        .map_err(|_| "K-quant in_features exceeds u32".to_string())?;
    let dtype = match w.dtype() {
        KQuantDtype::Q4K => ffi::DTYPE_Q4_K,
        KQuantDtype::Q6K => ffi::DTYPE_Q6_K,
    };
    Ok(ffi::WeightDesc {
        mmap_base,
        mmap_len,
        byte_offset,
        data_ptr: data.as_ptr(),
        data_len: data.len(),
        bias_ptr,
        out_features,
        in_features,
        dtype,
        _pad: 0,
    })
}

fn half_weight_desc(w: &HalfWeight, bias_ptr: *const f32) -> Result<ffi::WeightDesc, String> {
    let bits = w.bits();
    let (mmap_base, mmap_len, byte_offset) = w.mmap_backing().unwrap_or((std::ptr::null(), 0, 0));
    let out_features = u32::try_from(w.out_features())
        .map_err(|_| "half weight out_features exceeds u32".to_string())?;
    let in_features = u32::try_from(w.in_features())
        .map_err(|_| "half weight in_features exceeds u32".to_string())?;
    let dtype = match w.dtype() {
        HalfDtype::F16 => ffi::DTYPE_F16,
        HalfDtype::Bf16 => ffi::DTYPE_BF16,
    };
    Ok(ffi::WeightDesc {
        mmap_base,
        mmap_len,
        byte_offset,
        data_ptr: bits.as_ptr().cast::<u8>(),
        data_len: w.byte_len(),
        bias_ptr,
        out_features,
        in_features,
        dtype,
        _pad: 0,
    })
}

fn linear_desc(linear: &Linear<CpuBackend>, name: &str) -> Result<ffi::WeightDesc, String> {
    let bias_ptr = linear
        .bias()
        .map_or(std::ptr::null(), |b| b.data().as_ptr());
    match linear.weight_kind() {
        WeightKindView::Q8_0(w) => q8_weight_desc(w, bias_ptr),
        WeightKindView::KQuant(w) => kquant_weight_desc(w, bias_ptr),
        WeightKindView::Half(w) => half_weight_desc(w, bias_ptr),
        WeightKindView::F32(_) => Err(format!(
            "Metal session requires Q8_0, Q4_K, Q6_K, F16, or BF16 weight for {name} (got F32)"
        )),
    }
}

fn embedding_desc(embed: &LlamaEmbedding<CpuBackend>) -> Result<ffi::WeightDesc, String> {
    match embed {
        LlamaEmbedding::Q8_0(w) => q8_weight_desc(w, std::ptr::null()),
        LlamaEmbedding::KQuant(w) => kquant_weight_desc(w, std::ptr::null()),
        LlamaEmbedding::Half(w) => half_weight_desc(w, std::ptr::null()),
        LlamaEmbedding::F32(_) => Err(
            "Metal session requires Q8_0, Q4_K, Q6_K, F16, or BF16 token embeddings (got F32)"
                .into(),
        ),
    }
}

/// Stateful Metal GPU inference session borrowing a loaded [`Llama`] model
/// (supports Llama, Qwen2/2.5 with QKV biases, and Qwen3 with QK-norm across
/// Q8_0, Q4_K, Q6_K, F16, and BF16 weights).
pub struct MetalLlamaSession<'a> {
    handle: *mut ffi::EngineHandle,
    vocab_size: usize,
    max_context: usize,
    _model: PhantomData<&'a Llama<CpuBackend>>,
}

impl<'a> MetalLlamaSession<'a> {
    /// Build a Metal execution session for a Llama / Qwen2.5 / Qwen3 model.
    /// All quantized and half-precision weights stay zero-copy on unified
    /// memory when file-mapped.
    pub fn try_new(model: &'a Llama<CpuBackend>, max_context_len: usize) -> Result<Self, String> {
        let embed_desc = embedding_desc(&model.embed_tokens)?;
        let head_desc = linear_desc(&model.head, "lm_head")?;

        if model.blocks.is_empty() {
            return Err("Llama model has no transformer blocks".into());
        }

        let mut layers = Vec::with_capacity(model.blocks.len());
        let mut inter_dim: Option<usize> = None;

        for (idx, block) in model.blocks.iter().enumerate() {
            let q = linear_desc(&block.self_attn.q_proj, &format!("layer {idx} q_proj"))?;
            let k = linear_desc(&block.self_attn.k_proj, &format!("layer {idx} k_proj"))?;
            let v = linear_desc(&block.self_attn.v_proj, &format!("layer {idx} v_proj"))?;
            let o = linear_desc(&block.self_attn.o_proj, &format!("layer {idx} o_proj"))?;
            let gate = linear_desc(&block.mlp.gate_proj, &format!("layer {idx} gate_proj"))?;
            let up = linear_desc(&block.mlp.up_proj, &format!("layer {idx} up_proj"))?;
            let down = linear_desc(&block.mlp.down_proj, &format!("layer {idx} down_proj"))?;

            let gate_out = gate.out_features as usize;
            match inter_dim {
                Some(prev) if prev != gate_out => {
                    return Err("Metal session requires uniform MLP intermediate dim".into());
                }
                None => inter_dim = Some(gate_out),
                _ => {}
            }

            let q_norm = block
                .self_attn
                .q_norm
                .as_ref()
                .map_or(std::ptr::null(), |t| t.data().as_ptr());
            let k_norm = block
                .self_attn
                .k_norm
                .as_ref()
                .map_or(std::ptr::null(), |t| t.data().as_ptr());

            layers.push(ffi::LayerDesc {
                attn_norm: block.input_layernorm.data().as_ptr(),
                ffn_norm: block.post_attention_layernorm.data().as_ptr(),
                q_norm,
                k_norm,
                norm_eps: block.norm_eps,
                qk_norm_eps: block.self_attn.qk_norm_eps,
                q_proj: q,
                k_proj: k,
                v_proj: v,
                o_proj: o,
                gate_proj: gate,
                up_proj: up,
                down_proj: down,
            });
        }

        let inter_dim = inter_dim.ok_or_else(|| "missing MLP intermediate dim".to_string())?;
        let first_attn = &model.blocks[0].self_attn;
        let rope_layout = match model.config.rope_layout {
            RopeLayout::AdjacentPair => 0u32,
            RopeLayout::SplitHalf => 1u32,
        };
        let qk_norm_order = match model.config.qk_norm_order {
            QkNormOrder::AfterRope => 0u32,
            QkNormOrder::BeforeRope => 1u32,
        };
        let clamped_ctx = max_context_len.min(model.config.max_seq_len);

        let to_u32 = |v: usize, name: &str| {
            u32::try_from(v).map_err(|_| format!("{name} ({v}) exceeds u32"))
        };

        let desc = ffi::LlamaDesc {
            n_layers: to_u32(model.config.n_layers, "n_layers")?,
            n_heads: to_u32(model.config.n_heads, "n_heads")?,
            n_kv_heads: to_u32(model.config.n_kv_heads, "n_kv_heads")?,
            embed_dim: to_u32(model.config.embed_dim, "embed_dim")?,
            head_dim: to_u32(model.config.head_dim, "head_dim")?,
            inter_dim: to_u32(inter_dim, "inter_dim")?,
            vocab_size: to_u32(model.config.vocab_size, "vocab_size")?,
            max_seq_len: to_u32(model.config.max_seq_len, "max_seq_len")?,
            rope_layout,
            qk_norm_order,
            final_norm_eps: model.config.norm_eps,
            final_norm: model.norm.data().as_ptr(),
            rope_cos: first_attn.rope_cos.data().as_ptr(),
            rope_sin: first_attn.rope_sin.data().as_ptr(),
            embed_tokens: embed_desc,
            lm_head: head_desc,
            layers: layers.as_ptr(),
        };

        // SAFETY: `model` is borrowed for `'a`, keeping every weight/mmap,
        // norm, and RoPE table valid for the lifetime of this session. `layers`
        // is only read during `create_engine`.
        let handle = unsafe { ffi::create_engine(&desc, to_u32(clamped_ctx, "max_context")?) }?;
        Ok(Self {
            handle,
            vocab_size: model.config.vocab_size,
            max_context: clamped_ctx,
            _model: PhantomData,
        })
    }

    /// Name of the active Metal GPU device (e.g. `"Apple M1 Pro"`).
    pub fn device_name(&self) -> String {
        // SAFETY: `self.handle` is live until `Drop`.
        unsafe { ffi::device_name(self.handle) }
    }

    /// Maximum sequence length allocated in the GPU KV cache.
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Run prefill (`token_ids.len() > 1`) or single-token decode
    /// (`token_ids.len() == 1`) starting at `start_pos`, writing the last
    /// token's `[vocab_size]` logits into `logits_out`.
    pub fn forward_last_logits_into(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        if logits_out.len() != self.vocab_size {
            return Err(format!(
                "Metal logits buffer length {} != vocab_size {}",
                logits_out.len(),
                self.vocab_size
            ));
        }
        let start_u32 =
            u32::try_from(start_pos).map_err(|_| format!("start_pos ({start_pos}) exceeds u32"))?;
        // SAFETY: `self.handle` is live and exclusively borrowed, and
        // `logits_out` matches `self.vocab_size`.
        unsafe { ffi::forward_last_logits(self.handle, token_ids, start_u32, logits_out) }
    }

    /// Run prefill or single-token decode starting at `start_pos` and select
    /// the greedy argmax token directly on GPU (no logits copy back to CPU).
    pub fn forward_greedy(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
    ) -> Result<(u32, f32), String> {
        let start_u32 =
            u32::try_from(start_pos).map_err(|_| format!("start_pos ({start_pos}) exceeds u32"))?;
        // SAFETY: `self.handle` is live and exclusively borrowed.
        unsafe { ffi::forward_greedy(self.handle, token_ids, start_u32) }
    }

    /// Run `tokens_out.len()` (`1..=32`) autoregressive single-token greedy decode
    /// steps in one Metal command buffer, feeding `first_token` at `start_pos`
    /// and chaining each step's GPU argmax directly into the next step's
    /// embedding lookup without returning to the CPU between tokens.
    pub fn decode_greedy_steps(
        &mut self,
        first_token: u32,
        start_pos: usize,
        tokens_out: &mut [u32],
        logits_out: &mut [f32],
    ) -> Result<(), String> {
        let start_u32 =
            u32::try_from(start_pos).map_err(|_| format!("start_pos ({start_pos}) exceeds u32"))?;
        // SAFETY: `self.handle` is live and exclusively borrowed.
        unsafe {
            ffi::decode_greedy_steps(self.handle, first_token, start_u32, tokens_out, logits_out)
        }
    }
}

impl Drop for MetalLlamaSession<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was allocated by `create_engine` and is never
        // used after `Drop`.
        unsafe {
            ffi::destroy_engine(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::llama::{LlamaAttention, LlamaBlock, LlamaConfig, LlamaMlp};
    use crate::quant::{Q8_0_BLOCK_SIZE, Q8_0_TYPE_SIZE};
    use crate::quant_k::{Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K};
    use crate::sampler::argmax_token;
    use crate::tensor::{compute_rope_freqs, CpuTensor};

    fn make_q4_k(out_features: usize, in_features: usize, seed: usize) -> KQuantWeight {
        assert!(in_features.is_multiple_of(QK_K));
        let n_blocks = out_features * (in_features / QK_K);
        let mut data = vec![0u8; n_blocks * Q4_K_BLOCK_BYTES];
        for b in 0..n_blocks {
            let off = b * Q4_K_BLOCK_BYTES;
            let d = half::f16::from_f32(0.004 + ((b + seed) % 5) as f32 * 0.001);
            let dmin = half::f16::from_f32(0.002 + ((b * 3 + seed) % 4) as f32 * 0.0005);
            data[off..off + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            data[off + 2..off + 4].copy_from_slice(&dmin.to_bits().to_le_bytes());
            for i in 0..12 {
                data[off + 4 + i] = (((b * 7 + i * 11 + seed * 5) % 47) as u8) & 0x3F;
            }
            for i in 0..128 {
                let lo = ((b * 13 + i * 17 + seed) % 16) as u8;
                let hi = ((b * 19 + i * 23 + seed * 3) % 16) as u8;
                data[off + 16 + i] = lo | (hi << 4);
            }
        }
        KQuantWeight::try_new(data, [out_features, in_features], KQuantDtype::Q4K).unwrap()
    }

    fn make_q6_k(out_features: usize, in_features: usize, seed: usize) -> KQuantWeight {
        assert!(in_features.is_multiple_of(QK_K));
        let n_blocks = out_features * (in_features / QK_K);
        let mut data = vec![0u8; n_blocks * Q6_K_BLOCK_BYTES];
        for b in 0..n_blocks {
            let off = b * Q6_K_BLOCK_BYTES;
            for i in 0..128 {
                data[off + i] = ((b * 11 + i * 19 + seed * 7) % 256) as u8;
            }
            for i in 0..64 {
                data[off + 128 + i] = ((b * 17 + i * 29 + seed * 13) % 256) as u8;
            }
            for i in 0..16 {
                let s = (((b * 5 + i * 3 + seed) % 15) as i8) - 7;
                data[off + 192 + i] = s as u8;
            }
            let d = half::f16::from_f32(0.002 + ((b + seed) % 5) as f32 * 0.0004);
            data[off + 208..off + 210].copy_from_slice(&d.to_bits().to_le_bytes());
        }
        KQuantWeight::try_new(data, [out_features, in_features], KQuantDtype::Q6K).unwrap()
    }

    fn make_q8(out_features: usize, in_features: usize, seed: usize) -> QuantizedWeight {
        assert!(in_features.is_multiple_of(Q8_0_BLOCK_SIZE));
        let blocks = out_features * in_features / Q8_0_BLOCK_SIZE;
        let mut data = Vec::with_capacity(blocks * Q8_0_TYPE_SIZE);
        for b in 0..blocks {
            let d = half::f16::from_f32(0.005 + ((b + seed) % 7) as f32 * 0.001);
            data.extend_from_slice(&d.to_bits().to_le_bytes());
            for j in 0..Q8_0_BLOCK_SIZE {
                let q = (((b * 17 + j * 13 + seed) % 31) as i8) - 15;
                data.push(q as u8);
            }
        }
        QuantizedWeight::try_new(data, vec![out_features, in_features]).unwrap()
    }

    fn make_half(
        out_features: usize,
        in_features: usize,
        dtype: HalfDtype,
        seed: usize,
    ) -> HalfWeight {
        let mut bits = Vec::with_capacity(out_features * in_features);
        for i in 0..(out_features * in_features) {
            let v = (((i * 31 + seed * 17) % 101) as f32 - 50.0) * 0.003;
            let b = match dtype {
                HalfDtype::F16 => half::f16::from_f32(v).to_bits(),
                HalfDtype::Bf16 => (v.to_bits() >> 16) as u16,
            };
            bits.push(b);
        }
        HalfWeight::from_bits(dtype, vec![in_features, out_features], bits)
    }

    fn assert_logits_close(cpu: &[f32], gpu: &[f32], label: &str, max_rel: f32) {
        assert_eq!(cpu.len(), gpu.len());
        let mut max_abs = 0.0f32;
        let mut max_mag = 0.0f32;
        let mut dot = 0.0f64;
        let mut nc = 0.0f64;
        let mut ng = 0.0f64;
        for (&a, &b) in cpu.iter().zip(gpu.iter()) {
            assert!(
                b.is_finite(),
                "{label}: Metal produced non-finite logit {b}"
            );
            max_abs = max_abs.max((a - b).abs());
            max_mag = max_mag.max(a.abs());
            dot += f64::from(a) * f64::from(b);
            nc += f64::from(a) * f64::from(a);
            ng += f64::from(b) * f64::from(b);
        }
        let cos = dot / (nc.sqrt() * ng.sqrt()).max(1e-30);
        let rel = max_abs / max_mag.max(1.0);
        eprintln!(
            "  [{label}] max_abs={max_abs:.6} max_mag={max_mag:.3} rel={rel:.5} cos={cos:.6}"
        );
        assert!(
            rel < max_rel && cos > 0.9995,
            "{label}: max_abs={max_abs:.6} rel={rel:.5} (tol {max_rel}), cos={cos:.6}"
        );
    }

    #[test]
    fn metal_mixed_q4_k_q6_k_matches_cpu_prefill_decode_and_greedy_batch() {
        if !is_available() {
            return;
        }
        let backend = CpuBackend;
        let (n_layers, embed_dim, inter_dim, n_heads, n_kv_heads, head_dim, vocab_size, max_seq) =
            (2, 256, 512, 4, 2, 64, 128, 64);
        let (rope_cos, rope_sin) = compute_rope_freqs(max_seq, head_dim, 10_000.0, None);
        let blocks = (0..n_layers)
            .map(|l| {
                let s = l * 10 + 1;
                let attn = LlamaAttention::new(
                    Linear::new_k(make_q4_k(embed_dim, embed_dim, s), None),
                    Linear::new_k(make_q4_k(n_kv_heads * head_dim, embed_dim, s + 1), None),
                    Linear::new_k(make_q6_k(n_kv_heads * head_dim, embed_dim, s + 2), None),
                    Linear::new_k(make_q4_k(embed_dim, embed_dim, s + 3), None),
                    rope_cos.clone(),
                    rope_sin.clone(),
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    RopeLayout::AdjacentPair,
                    QkNormOrder::AfterRope,
                    None,
                    None,
                );
                let mlp = LlamaMlp::new(
                    Linear::new_k(make_q4_k(inter_dim, embed_dim, s + 4), None),
                    Linear::new_k(make_q4_k(inter_dim, embed_dim, s + 5), None),
                    Linear::new_k(make_q6_k(embed_dim, inter_dim, s + 6), None),
                );
                LlamaBlock::new(
                    CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                    attn,
                    CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                    mlp,
                    1e-5,
                )
            })
            .collect();

        let model = Llama::from_test_parts(
            LlamaEmbedding::KQuant(make_q6_k(vocab_size, embed_dim, 99)),
            blocks,
            CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
            Linear::new_k(make_q6_k(vocab_size, embed_dim, 101), None),
            LlamaConfig {
                n_layers,
                n_heads,
                n_kv_heads,
                embed_dim,
                head_dim,
                max_seq_len: max_seq,
                rope_theta: 10_000.0,
                norm_eps: 1e-5,
                rope_layout: RopeLayout::AdjacentPair,
                qk_norm_order: QkNormOrder::AfterRope,
                vocab_size,
            },
        );

        let prompt: Vec<u32> = (0..17).map(|i| (i * 7 + 3) % vocab_size as u32).collect();
        let mut cpu_cache = model.create_cache(&backend, max_seq);
        let cpu_pre = model
            .forward_last_logits_with_cache(&backend, &prompt, &mut cpu_cache, 0)
            .unwrap();

        let mut session = MetalLlamaSession::try_new(&model, max_seq).unwrap();
        let mut gpu_pre = vec![0.0f32; vocab_size];
        session
            .forward_last_logits_into(&prompt, 0, &mut gpu_pre)
            .unwrap();
        assert_logits_close(backend.data(&cpu_pre), &gpu_pre, "Q4_K+Q6_K prefill", 2e-2);

        let mut cur_tok = argmax_token(&gpu_pre) as u32;
        let mut gpu_single_tokens = Vec::new();
        for step in 0..4 {
            let cpu_dec = model
                .forward_last_logits_with_cache(
                    &backend,
                    &[cur_tok],
                    &mut cpu_cache,
                    prompt.len() + step,
                )
                .unwrap();
            let mut gpu_dec = vec![0.0f32; vocab_size];
            session
                .forward_last_logits_into(&[cur_tok], prompt.len() + step, &mut gpu_dec)
                .unwrap();
            assert_logits_close(backend.data(&cpu_dec), &gpu_dec, "Q4_K+Q6_K decode", 2e-2);
            cur_tok = argmax_token(&gpu_dec) as u32;
            gpu_single_tokens.push(cur_tok);
        }

        // Verify GPU-autonomous greedy batch reproduces single-token Metal decode identically
        let (first_tok, _) = session.forward_greedy(&prompt, 0).unwrap();
        assert_eq!(first_tok as usize, argmax_token(&gpu_pre));
        let mut batch_toks = [0u32; 4];
        let mut batch_logits = [0.0f32; 4];
        session
            .decode_greedy_steps(first_tok, prompt.len(), &mut batch_toks, &mut batch_logits)
            .unwrap();
        assert_eq!(batch_toks.as_slice(), gpu_single_tokens.as_slice());
    }

    #[test]
    fn metal_qwen3_qk_norm_d128_half_matches_cpu() {
        if !is_available() {
            return;
        }
        let backend = CpuBackend;
        for order in [QkNormOrder::AfterRope, QkNormOrder::BeforeRope] {
            let (
                n_layers,
                embed_dim,
                inter_dim,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                max_seq,
            ) = (2, 256, 512, 2, 1, 128, 96, 32);
            let (rope_cos, rope_sin) = compute_rope_freqs(max_seq, head_dim, 1_000_000.0, None);
            let blocks = (0..n_layers)
                .map(|l| {
                    let s = l * 10 + 3;
                    let qn: Vec<f32> = (0..head_dim).map(|d| 0.8 + (d % 7) as f32 * 0.05).collect();
                    let kn: Vec<f32> = (0..head_dim).map(|d| 0.9 + (d % 5) as f32 * 0.06).collect();
                    let attn = LlamaAttention::new(
                        Linear::new_half(make_half(embed_dim, embed_dim, HalfDtype::F16, s), None),
                        Linear::new_half(
                            make_half(head_dim, embed_dim, HalfDtype::F16, s + 1),
                            None,
                        ),
                        Linear::new_half(
                            make_half(head_dim, embed_dim, HalfDtype::F16, s + 2),
                            None,
                        ),
                        Linear::new_half(
                            make_half(embed_dim, embed_dim, HalfDtype::F16, s + 3),
                            None,
                        ),
                        rope_cos.clone(),
                        rope_sin.clone(),
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        RopeLayout::SplitHalf,
                        order,
                        Some(CpuTensor::from_data(vec![head_dim], qn)),
                        Some(CpuTensor::from_data(vec![head_dim], kn)),
                    )
                    .with_qk_norm_eps(1e-6);
                    let mlp = LlamaMlp::new(
                        Linear::new_half(
                            make_half(inter_dim, embed_dim, HalfDtype::Bf16, s + 4),
                            None,
                        ),
                        Linear::new_half(
                            make_half(inter_dim, embed_dim, HalfDtype::Bf16, s + 5),
                            None,
                        ),
                        Linear::new_half(
                            make_half(embed_dim, inter_dim, HalfDtype::Bf16, s + 6),
                            None,
                        ),
                    );
                    LlamaBlock::new(
                        CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                        attn,
                        CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                        mlp,
                        1e-6,
                    )
                })
                .collect();

            let model = Llama::from_test_parts(
                LlamaEmbedding::Half(make_half(vocab_size, embed_dim, HalfDtype::F16, 77)),
                blocks,
                CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                Linear::new_half(make_half(vocab_size, embed_dim, HalfDtype::F16, 88), None),
                LlamaConfig {
                    n_layers,
                    n_heads,
                    n_kv_heads,
                    embed_dim,
                    head_dim,
                    max_seq_len: max_seq,
                    rope_theta: 1_000_000.0,
                    norm_eps: 1e-6,
                    rope_layout: RopeLayout::SplitHalf,
                    qk_norm_order: order,
                    vocab_size,
                },
            );

            let prompt = [1u32, 5, 11, 23, 42, 7];
            let mut cpu_cache = model.create_cache(&backend, max_seq);
            let cpu_pre = model
                .forward_last_logits_with_cache(&backend, &prompt, &mut cpu_cache, 0)
                .unwrap();
            let mut session = MetalLlamaSession::try_new(&model, max_seq).unwrap();
            let mut gpu_pre = vec![0.0f32; vocab_size];
            session
                .forward_last_logits_into(&prompt, 0, &mut gpu_pre)
                .unwrap();
            assert_logits_close(backend.data(&cpu_pre), &gpu_pre, "Qwen3 prefill", 0.005);

            let cpu_dec = model
                .forward_last_logits_with_cache(&backend, &[9], &mut cpu_cache, prompt.len())
                .unwrap();
            let mut gpu_dec = vec![0.0f32; vocab_size];
            session
                .forward_last_logits_into(&[9], prompt.len(), &mut gpu_dec)
                .unwrap();
            assert_logits_close(backend.data(&cpu_dec), &gpu_dec, "Qwen3 d128 decode", 0.005);
        }
    }

    #[test]
    fn metal_qwen25_qkv_biases_q8_matches_cpu() {
        if !is_available() {
            return;
        }
        let backend = CpuBackend;
        let (n_layers, embed_dim, inter_dim, n_heads, n_kv_heads, head_dim, vocab_size, max_seq) =
            (2, 128, 256, 2, 1, 64, 64, 32);
        let (rope_cos, rope_sin) = compute_rope_freqs(max_seq, head_dim, 1_000_000.0, None);
        let blocks = (0..n_layers)
            .map(|l| {
                let s = l * 10 + 5;
                let qb: Vec<f32> = (0..embed_dim)
                    .map(|i| ((i % 9) as f32 - 4.0) * 0.05)
                    .collect();
                let kb: Vec<f32> = (0..head_dim)
                    .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
                    .collect();
                let vb: Vec<f32> = (0..head_dim)
                    .map(|i| ((i % 5) as f32 - 2.0) * 0.03)
                    .collect();
                let attn = LlamaAttention::new(
                    Linear::new_q8_0(
                        make_q8(embed_dim, embed_dim, s),
                        Some(CpuTensor::from_data(vec![embed_dim], qb)),
                    ),
                    Linear::new_q8_0(
                        make_q8(head_dim, embed_dim, s + 1),
                        Some(CpuTensor::from_data(vec![head_dim], kb)),
                    ),
                    Linear::new_q8_0(
                        make_q8(head_dim, embed_dim, s + 2),
                        Some(CpuTensor::from_data(vec![head_dim], vb)),
                    ),
                    Linear::new_q8_0(make_q8(embed_dim, embed_dim, s + 3), None),
                    rope_cos.clone(),
                    rope_sin.clone(),
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    RopeLayout::SplitHalf,
                    QkNormOrder::AfterRope,
                    None,
                    None,
                );
                let mlp = LlamaMlp::new(
                    Linear::new_q8_0(make_q8(inter_dim, embed_dim, s + 4), None),
                    Linear::new_q8_0(make_q8(inter_dim, embed_dim, s + 5), None),
                    Linear::new_q8_0(make_q8(embed_dim, inter_dim, s + 6), None),
                );
                LlamaBlock::new(
                    CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                    attn,
                    CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                    mlp,
                    1e-6,
                )
            })
            .collect();

        let model = Llama::from_test_parts(
            LlamaEmbedding::Q8_0(make_q8(vocab_size, embed_dim, 55)),
            blocks,
            CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
            Linear::new_q8_0(make_q8(vocab_size, embed_dim, 66), None),
            LlamaConfig {
                n_layers,
                n_heads,
                n_kv_heads,
                embed_dim,
                head_dim,
                max_seq_len: max_seq,
                rope_theta: 1_000_000.0,
                norm_eps: 1e-6,
                rope_layout: RopeLayout::SplitHalf,
                qk_norm_order: QkNormOrder::AfterRope,
                vocab_size,
            },
        );

        let prompt = [2u32, 8, 15, 29, 3, 19, 44, 7, 12];
        let mut cpu_cache = model.create_cache(&backend, max_seq);
        let cpu_pre = model
            .forward_last_logits_with_cache(&backend, &prompt, &mut cpu_cache, 0)
            .unwrap();
        let mut session = MetalLlamaSession::try_new(&model, max_seq).unwrap();
        let mut gpu_pre = vec![0.0f32; vocab_size];
        session
            .forward_last_logits_into(&prompt, 0, &mut gpu_pre)
            .unwrap();
        assert_logits_close(
            backend.data(&cpu_pre),
            &gpu_pre,
            "Qwen2.5 bias prefill",
            0.03,
        );

        let cpu_dec = model
            .forward_last_logits_with_cache(&backend, &[4], &mut cpu_cache, prompt.len())
            .unwrap();
        let mut gpu_dec = vec![0.0f32; vocab_size];
        session
            .forward_last_logits_into(&[4], prompt.len(), &mut gpu_dec)
            .unwrap();
        assert_logits_close(
            backend.data(&cpu_dec),
            &gpu_dec,
            "Qwen2.5 bias decode",
            0.03,
        );
    }

    #[test]
    #[ignore = "full-scale 1B Q4_K_M Metal GPU throughput benchmark"]
    fn bench_metal_llama_1b_q4_k_m_throughput() {
        if !is_available() {
            return;
        }
        use std::time::Instant;

        // Exact Llama-3.2-1B Q4_K_M geometry (16 layers, embed=2048, inter=8192,
        // 32Q/8KV, head_dim=64, vocab=128256): Q4_K on q/k/o/gate/up, Q6_K on
        // v/down/embed/lm_head (~770 MB cold weights).
        let (n_layers, embed_dim, inter_dim, n_heads, n_kv_heads, head_dim, vocab_size, max_seq) =
            (16, 2048, 8192, 32, 8, 64, 128_256, 1024);

        let fast_q4k = |out_f: usize, in_f: usize| -> KQuantWeight {
            let n_blocks = out_f * (in_f / QK_K);
            let mut data = vec![0x21u8; n_blocks * Q4_K_BLOCK_BYTES];
            let d = half::f16::from_f32(0.002).to_bits().to_le_bytes();
            let dm = half::f16::from_f32(0.001).to_bits().to_le_bytes();
            for b in 0..n_blocks {
                let off = b * Q4_K_BLOCK_BYTES;
                data[off..off + 2].copy_from_slice(&d);
                data[off + 2..off + 4].copy_from_slice(&dm);
            }
            KQuantWeight::try_new(data, [out_f, in_f], KQuantDtype::Q4K).unwrap()
        };
        let fast_q6k = |out_f: usize, in_f: usize| -> KQuantWeight {
            let n_blocks = out_f * (in_f / QK_K);
            let mut data = vec![0x11u8; n_blocks * Q6_K_BLOCK_BYTES];
            let d = half::f16::from_f32(0.001).to_bits().to_le_bytes();
            for b in 0..n_blocks {
                let off = b * Q6_K_BLOCK_BYTES;
                data[off + 208..off + 210].copy_from_slice(&d);
            }
            KQuantWeight::try_new(data, [out_f, in_f], KQuantDtype::Q6K).unwrap()
        };

        let (rope_cos, rope_sin) = compute_rope_freqs(max_seq, head_dim, 500_000.0, None);
        let blocks = (0..n_layers)
            .map(|_| {
                let attn = LlamaAttention::new(
                    Linear::new_k(fast_q4k(embed_dim, embed_dim), None),
                    Linear::new_k(fast_q4k(n_kv_heads * head_dim, embed_dim), None),
                    Linear::new_k(fast_q6k(n_kv_heads * head_dim, embed_dim), None),
                    Linear::new_k(fast_q4k(embed_dim, embed_dim), None),
                    rope_cos.clone(),
                    rope_sin.clone(),
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    RopeLayout::AdjacentPair,
                    QkNormOrder::AfterRope,
                    None,
                    None,
                );
                let mlp = LlamaMlp::new(
                    Linear::new_k(fast_q4k(inter_dim, embed_dim), None),
                    Linear::new_k(fast_q4k(inter_dim, embed_dim), None),
                    Linear::new_k(fast_q6k(embed_dim, inter_dim), None),
                );
                LlamaBlock::new(
                    CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                    attn,
                    CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
                    mlp,
                    1e-5,
                )
            })
            .collect();

        let emb = fast_q6k(vocab_size, embed_dim);
        let head = Linear::new_k(emb.clone(), None);
        let model = Llama::from_test_parts(
            LlamaEmbedding::KQuant(emb),
            blocks,
            CpuTensor::from_data(vec![embed_dim], vec![1.0; embed_dim]),
            head,
            LlamaConfig {
                n_layers,
                n_heads,
                n_kv_heads,
                embed_dim,
                head_dim,
                max_seq_len: max_seq,
                rope_theta: 500_000.0,
                norm_eps: 1e-5,
                rope_layout: RopeLayout::AdjacentPair,
                qk_norm_order: QkNormOrder::AfterRope,
                vocab_size,
            },
        );

        let mut session = MetalLlamaSession::try_new(&model, max_seq).unwrap();
        eprintln!("Metal Q4_K_M 1B bench on: {}", session.device_name());

        for (p_len, n_dec) in [(128usize, 128usize), (512usize, 32usize)] {
            let prompt: Vec<u32> = (0..p_len)
                .map(|i| ((i * 13 + 1) % vocab_size) as u32)
                .collect();
            // Warmup
            let (mut tok, _) = session.forward_greedy(&prompt, 0).unwrap();
            let mut toks = [0u32; 16];
            let mut lgs = [0.0f32; 16];
            session
                .decode_greedy_steps(tok, p_len, &mut toks[..8], &mut lgs[..8])
                .unwrap();

            let mut pre_samples = Vec::new();
            let mut dec_samples = Vec::new();
            for _ in 0..3 {
                let t0 = Instant::now();
                let (t_first, _) = session.forward_greedy(&prompt, 0).unwrap();
                pre_samples.push(p_len as f64 / t0.elapsed().as_secs_f64());

                let t1 = Instant::now();
                tok = t_first;
                let mut done = 0usize;
                while done < n_dec {
                    let chunk = (n_dec - done).min(16);
                    session
                        .decode_greedy_steps(
                            tok,
                            p_len + done,
                            &mut toks[..chunk],
                            &mut lgs[..chunk],
                        )
                        .unwrap();
                    tok = toks[chunk - 1];
                    done += chunk;
                }
                dec_samples.push(n_dec as f64 / t1.elapsed().as_secs_f64());
            }
            pre_samples.sort_by(|a, b| a.total_cmp(b));
            dec_samples.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "  Q4_K_M 1B (p={p_len}, n={n_dec}): prefill={:.1} tok/s | decode={:.1} tok/s (peak {:.1})",
                pre_samples[1], dec_samples[1], dec_samples[2]
            );
        }
    }
}
