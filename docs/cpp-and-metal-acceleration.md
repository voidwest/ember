# Surgical C++20 CPU kernels and Apple Silicon Metal GPU backend

Ember keeps its orchestration, GGUF loader, tokenizer, execution plans, and interpretability instrumentation in Rust, while optionally delegating the hottest numerical inner loops to a standalone crate (`crates/ember-cpp`) behind two opt-in Cargo features:

- `--features cpp-kernels` — C++20 AArch64 NEON + `dotprod` + `fp16` CPU kernels (`crates/ember-cpp/cpp/q8_kernels.cpp`), compiled with `-ffp-contract=off` and verified **100% bit-identical** to Ember's scalar/Rust Q8_0 oracles.
- `--features metal` — Zero-copy Objective-C++ / Metal GPU inference engine (`crates/ember-cpp/cpp/metal_llama.mm` + `crates/ember-cpp/cpp/metal_kernels.metal`) supporting **Llama, Qwen2/2.5 (QKV biases), and Qwen3 (headwise QK-norm `BeforeRope`/`AfterRope` and `head_dim=128`)** across **Q8_0, Q4_K, Q6_K, F16, and BF16** weights on Apple Silicon.

Both features are strictly opt-in. Pure-Rust headless builds (`cargo build --no-default-features`) and `crates/ember-core/build.rs` provenance guarantees remain untouched.

## Build and usage

```bash
# Release build with both C++20 CPU kernels and Metal GPU support (macOS arm64)
cargo build --release --no-default-features --features cpp-kernels,metal --bin ember

# Single-prompt generation on Metal (temperature=0 uses GPU-autonomous greedy decode)
target/release/ember \
  --model Llama-3.2-1B-Instruct-Q8_0.gguf \
  --tokenizer tokenizer.json \
  --arch llama \
  --prompt "The capital of France is" \
  --max-tokens 64 \
  --temperature 0 \
  --benchmark \
  --metal

# Decode and prefill benchmark on Metal with CPU parity verification
target/release/ember bench-decode \
  --model Llama-3.2-1B-Instruct-Q8_0.gguf \
  --prompt-tokens 512 \
  --tokens 32 \
  --warmups 1 \
  --repetitions 3 \
  --metal \
  --metal-greedy \
  --metal-verify
# Run a v0.5 experiment or layer/head/feature sweep on Metal GPU
target/release/ember experiment run \
  examples/experiments/morphology-layerwise-capture.toml \
  --metal \
  --output runs/morphology-metal

target/release/ember experiment run \
  examples/experiments/morphology-layer-sweep.toml \
  --metal \
  --output runs/morphology-sweep-metal
```

`ember experiment run --metal` (including `[sweep]` specs) and single-prompt `ember --metal` with `--capture-activations`, `--activation-patch`, `--zero-layer-output`, or `--activation-stats` support all seven semantic hook sites (`before-layer`, `before-o-proj` / `attention-heads`, `after-attention`, `after-mlp`, `after-layer`, `before-logits`, `after-logits`). Unhooked layers remain fused in a single Metal command buffer; hooked sites synchronize via unified shared memory (`MTLResourceStorageModeShared`) and de-fuse residual adds only where active. Metal experiment bundles remain offline-verifiable (`ember experiment verify`), record an explicit deterministic `metal-gpu` warning in `semantic-manifest.json`, and record the GPU device in `runtime.json`. `--metal` still conflicts with CPU-only diagnostic modes (`--trace`, `--probe`, `--dump-logits`, `--dump-layers`, `--demo`, `--interactive`, `--variant`, and `[attribution]`/`[probe]` bridge specs).

## Test environment

All measurements below were collected on the same machine and model file:

- **Hardware:** Apple M1 Pro (10-core CPU: 8 P-cores + 2 E-cores, `FEAT_DotProd=1`, `FEAT_FP16=1`, `FEAT_I8MM=0`, `FEAT_SME=0`; 16-core Metal GPU; 200 GB/s theoretical unified memory bandwidth)
- **Compiler / Toolchain:** Apple clang 21.0.0, Rust `1.100.0` (release profile, thin LTO)
- **Model:** `Llama-3.2-1B-Instruct-Q8_0.gguf` (1,321,083,008 bytes / 1.23 GiB, 16 layers, `embed_dim=2048`, `inter_dim=8192`, `n_heads=32`, `n_kv_heads=8`, `head_dim=64`, `vocab_size=128256`, tied Q8_0 embeddings / `lm_head`)

---

## End-to-end performance summary

### Prefill throughput (tok/s)

| Prompt length | Pure Rust (4t) | Pure Rust (8t) | C++20 CPU (`cpp-kernels`, 8t) | Metal v2 (full logits) | Metal v4 (`--metal-greedy`) | Metal v5 (FlashAttn + fused residual) | Gain vs 8t Pure Rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p=128` | 343.2 | 562.3 | 614.5 (+9.3%) | 1,235.3 | 1,373.4 | **1,382.5** | **2.46×** |
| `p=512` | — | 567.9 | 614.2 (+8.1%) | 1,243.9 | 1,370.4 | **1,497.4** | **2.64×** |
| `p=1024` | — | — | 554.2 | — | — | **1,471.1** | **2.65× vs 8t C++ CPU** |

### Decode throughput (tok/s)

| Context / workload | Pure Rust (4t) | Pure Rust (8t) | C++20 CPU (`cpp-kernels`, 8t) | Metal v2 (full logits) | Metal v4 (`--metal-greedy`) | Metal v5 (`--metal-greedy`) | Gain vs 8t Pure Rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p=128, n=128` (median) | 61.8 | 72.1 | 73.6 (+2.0%) | 110.2 | 113.5 | **114.5** (peak **116.8**) | **1.59×** |
| `p=512, n=32` (median) | — | 69.8 | 74.1 (+6.2%) | 97.5 | 107.2 | **103.8** (peak **113.3**) | **1.49×–1.62×** |
| `p=1024, n=32` (median) | — | — | 66.6 | — | — | **95.9** (peak **105.3**) | **1.44×–1.58× vs 8t C++ CPU** |
| CLI greedy (`n=64`, cold) | — | 70.5 eval/s | — | — | **115.0 eval/s** | — | **1.63×** |

At 114.5–116.8 tok/s on the 1.23 GiB model, Metal decode sustains **~151–154 GB/s** end-to-end effective memory bandwidth across all 16 transformer layers, KV-cache attention, RoPE, RMSNorm, `lm_head`, and GPU argmax (~76% of M1 Pro's 200 GB/s theoretical LPDDR5 peak; pure matvec microbenchmarks on cold mmap weights peak at ~165.5 GB/s).

---

## Stage-by-stage optimization breakdown

### Stage 1: Surgical C++20 ARM64 CPU kernels (`--features cpp-kernels`)

Implemented in `crates/ember-cpp/cpp/q8_kernels.hpp` and `crates/ember-cpp/cpp/q8_kernels.cpp`, compiled with `-std=c++20 -O3 -ffp-contract=off -march=armv8.2-a+dotprod+fp16`:

1. **`ember_cpp_quantize_q8_0_blocks`** (wired into `crates/ember-core/src/quant.rs`):
   - Vectorizes activation quantization (`f32 -> Q8_0`) with NEON `vmaxnmvq_f32`, `vrndaq_f32`, saturating narrowing (`vqmovn_s32` / `vqmovn_s16`), and hardware `__fp16` conversion.
   - Preserves Ember's NaN/Inf contract by falling back to the exact scalar reference whenever `!std::isfinite(amax) || !std::isfinite(inv_scale)`.
   - Measured **7.23× faster** than scalar Rust block quantization in isolation.
2. **`ember_cpp_q8_gemm_pack_group` & `ember_cpp_q8_gemm_task`** (wired into `crates/ember-core/src/q8_gemm.rs`):
   - Uses NEON 4×4 `vzip` transposes to pack activation tiles and a register-clean half-block split `C=2 × G=4` `vdotq_s32` GEMM tile (zero inner-loop stack spills, evenly dividing `TASK_GROUPS = 16`).
   - Reaches **250.2 GOPS/core** on M1 Pro (98.4% of the per-block instruction-issue ceiling without `FEAT_I8MM`).
   - Lifted end-to-end CPU prefill by **+8.7%** at 4 threads (`343.2 -> 373.0 tok/s`) and **+9.3%** at 8 threads (`562.3 -> 614.5 tok/s`).
3. **`ember_cpp_q8_decode_rows` & `ember_cpp_q8_decode_interleaved`** (wired into `crates/ember-core/src/simd/aarch64.rs`):
   - 2-row NEON `vdotq_s32` + `vpadd` decode kernel and 4-row contiguous `vcvt_f32_f16` + `vpaddq_s32` interleaved kernel.
   - Lifted 8-thread CPU decode by **+2.0%** at `p=128` (`72.1 -> 73.6 tok/s`) and **+6.2%** at `p=512` (`69.8 -> 74.1 tok/s`).

**Bit-identity verification:** With `-ffp-contract=off` and strict scalar block accumulation order, `cpp-kernels` passes all 273 `ember-core` unit tests and produces **identical prefill logits SHA-256 digests** to pure Rust (`34b4d161ada27cfa` at `p=128`, `a57fce14b64b68f5` at `p=512`).

### Stage 2: Metal GPU engine v1 → v2 (zero-copy mmap + coalesced attention)

Implemented in `crates/ember-cpp/cpp/metal_llama.mm`, `crates/ember-cpp/cpp/metal_kernels.metal`, and `crates/ember-core/src/metal.rs`:

- **Zero-copy weight binding:** Page-aligned GGUF mmap slices are bound directly via `newBufferWithBytesNoCopy:... deallocator:nil` (zero extra RAM copy; Rust's `MetalLlamaSession<'a>` borrows `&'a Llama<CpuBackend>` so the mmap outlives the GPU engine by construction).
- **Single-command-buffer execution:** All 16 layers + final RMSNorm + `lm_head` encode into a single `MTLCommandBuffer` using `MTLResourceStorageModePrivate` scratch and FP16 KV-cache buffers.
- **Fused decode kernels:** Combined `Q+K+V` matvec (`kernel_matvec_q8_0_qkv`), fused `Gate+Up+SiLU*Mul` (`kernel_matvec_q8_0_gate_up_silu`), and fused `o_proj`/`down_proj` residual accumulation (`add_residual`).
- **Coalesced register-resident FlashAttention (decode):** Replaced uncoalesced per-lane K/V reads (which added ~2.1 ms/tok at `p=512`) with a 32-lane `half2` online-softmax kernel (`kernel_gqa_attention_decode_d64`, 4 simdgroups/TG splitting the K sequence), dropping `p=512` attention overhead to ~0.03 ms/tok and bringing Metal v2 to **110.2 tok/s decode** and **1,243.9 tok/s prefill**.

### Stage 3: Metal v3 → v4 (shape-optimal 4-lane decode + GPU-autonomous greedy decode)

- **Cold-DRAM per-shape tuning:** Microbenchmarking all five exact Llama-3.2-1B decode weight shapes in cold 1.25 GiB DRAM revealed that a single threadgroup geometry leaves bandwidth on the table across different `(K, N)` aspect ratios. Switching to 4 lanes/block (`dot8_q8_f`, 8 quants per single `half` scale load) with shape-specialized geometries pushed cold matvec throughput to ~160–165 GB/s:
  - `kernel_matvec_q8_0` (`NR=2, NSG=4`, 128 thr/TG) for `o_proj` and `lm_head` (`lm_head` improved from `1.79 ms` to `1.50 ms`).
  - `kernel_matvec_q8_0_wide_k` (`NR=4, NSG=1`, 32 thr/TG) for `down_proj` (`[2048 × 8192]`, 4× activation reuse on the 32 KiB `buf_gate` vector; improved from `2.02 ms` to `1.73 ms`).
  - `kernel_matvec_q8_0_qkv` (`NR=2, NSG=1`, 32 thr/TG; improved from `0.85 ms` to `0.67 ms`).
  - `kernel_matvec_q8_0_gate_up_silu` (`1` pair/sg, `NSG=4`, 128 thr/TG; `3.45 ms` / 165.5 GB/s on real mmap weights).
- **Two-stage GPU argmax + GPU-autonomous greedy batching:**
  - `kernel_argmax_stage1` + `kernel_argmax_stage2` eliminate the 512 KiB logits copy and CPU scan during greedy decode while preserving lowest-index tie-breaking and non-finite detection.
  - Profiling command-buffer wall time vs `GPUEndTime - GPUStartTime` revealed **0.36–0.45 ms/token** of pure CPU↔GPU commit/wakeup sync latency. `ember_metal_llama_decode_greedy_steps` chains up to 32 true autoregressive greedy steps inside one `MTLCommandBuffer` by binding `buf_arg_out[s-1]` directly as `kernel_embed_q8_0`'s token input for step `s`. This lifted sustained greedy decode from ~107.6 tok/s to **114.5 tok/s** (peak **116.8 tok/s**) and cold CLI text generation to **115.0 eval/s**.

### Stage 4: Metal v5 (13.25 KiB tiled `simdgroup_matrix` FlashAttention + fused prefill residuals)

- **Tiled `simdgroup_matrix` prefill FlashAttention (`kernel_gqa_attention_prefill_flash_d64`):**
  - Processes `BQ=32` queries × `BK=32` keys per threadgroup (`4` simdgroups = 128 threads), using hardware `simdgroup_multiply_accumulate` for both `S = Q·K^T` and `O += P·V`.
  - Reuses a single `sKV[32 × 72]` buffer for `K` then `V`, and aliases `sP` into `sS[32 × 32]`, fitting in **13.25 KiB** threadgroup memory (2 concurrent TGs/core on M1 Pro) and skipping `accO` rescaling when `k0 == 0` or row maxima do not increase.
  - Isolated 16-layer attention speedup (max diff vs scalar FP32 attention `6.8e-5`):
    - `M=128`: `4.70 ms -> 2.09 ms` (**2.25×**)
    - `M=512`: `54.46 ms -> 15.04 ms` (**3.62×**, saving 39.4 ms)
    - `M=1024`: `205.73 ms -> 50.70 ms` (**4.06×**, saving 155.0 ms)
- **Prefill GEMM optimizations:**
  - Padded shared-memory stride `S=40` halves + branchless `full_tile` interior loop in both `kernel_matmul_q8_0_prefill_64x64` (reaching **3.46 TFLOPS** under `MTLMathModeSafe`) and `kernel_matmul_q8_0_prefill_32x64`.
  - Fused `add_residual` directly into both prefill GEMM kernels via initial `simdgroup_load` of `C`, removing all 32 `kernel_add_inplace` dispatches, 32 GPU pipeline barriers, and ~256 MB of residual read/write traffic at `p=512`.
  - Vectorized `kernel_silu_mul` with `float4`.
  - End-to-end prefill rose from `1,235–1,244 tok/s` (v2) to **1,382.5–1,392.8 tok/s** (`p=128`), **1,497.4 tok/s** (`p=512`), and **1,471.1 tok/s** (`p=1024`).

### Stage 5: Universal Metal support (`Q4_K`, `Q6_K`, `F16`/`BF16`, Qwen2.5 biases, Qwen3 QK-norm + `d128`)

Extended `EmberMetalWeightDesc`, `MetalLlamaSession`, and `metal_kernels.metal` to run mixed-quantization models (such as `Q4_K_M`, which mixes `Q4_K` and `Q6_K` per tensor), half-precision (`F16`/`BF16`), Qwen2/2.5 (`SplitHalf` RoPE + F32 Q/K/V biases via `kernel_add_bias_2d`), and Qwen3 (`kernel_headwise_rms_norm` supporting both `BeforeRope` and `AfterRope` with direct KV-cache store + coalesced 4-SG `kernel_gqa_attention_decode_d128` for `head_dim=128`).

- **Native `Q4_K` and `Q6_K` GPU kernel tuning:**
  - Initial scalar-byte 32-lane `Q4_K`/`Q6_K` kernels hit `69.7 tok/s` on a full-scale Llama-3.2-1B `Q4_K_M` topology (`embed=2048, inter=8192, vocab=128256`, ~836 MB: `Q4_K` on `q/k/o/gate/up`, `Q6_K` on `v/down/embed/lm_head`).
  - Moving to 16-lanes-per-super-block (2 super-blocks/iter) with 64-bit `ushort4` loads + zero-cost `as_type<uchar4>` + branchless `ushort` scale decoding (`NR=4, NSG=2` for `Q4_K` and fused `Q4_K` SwiGLU; `NR=4, NSG=1` with 2-byte-aligned `ushort` loads for `Q6_K`; overflow-proof `float4` dots) lifted cold `Q4_K` matvec bandwidth from `59.1 GB/s` to **101.6 GB/s** (+72%) and end-to-end 1B `Q4_K_M` throughput (`bench_metal_llama_1b_q4_k_m_throughput`):
    - `p=128, n=128`: **1,106.2 tok/s** prefill | **100.6 tok/s** decode (peak **102.5 tok/s**, +44.3% over initial K-quant kernels)
    - `p=512, n=32`: **1,203.8 tok/s** prefill | **91.5 tok/s** decode (peak **97.1 tok/s**)
- **Automated Metal GPU parity suite (`crates/ember-core/src/metal.rs`, `metal::tests`):**
  - `metal_mixed_q4_k_q6_k_matches_cpu_prefill_decode_and_greedy_batch`: mixed `Q4_K`+`Q6_K` prefill (`M=17`, boundary tile + FlashAttention), 4 decode steps (`cos = 0.99988–0.99995`), and exact 4/4 token agreement for GPU-autonomous `decode_greedy_steps`.
  - `metal_qwen3_qk_norm_d128_half_matches_cpu`: `F16` + `BF16` weights with `SplitHalf` RoPE, `head_dim=128` (`kernel_gqa_attention_decode_d128`), and both `AfterRope` and `BeforeRope` QK-norm (`cos = 0.999999` prefill, `cos = 1.000000` / `rel = 0.00032` decode).
  - `metal_qwen25_qkv_biases_q8_matches_cpu`: `SplitHalf` RoPE + non-zero F32 `q/k/v` biases on both prefill and fused QKV decode (`cos = 0.99980–0.99987`).
  - `metal_hooked_captures_all_seven_sites_match_cpu`: captures all 7 semantic hook sites across prefill and decode (`24` site captures, every capture `cos >= 0.9990`, logits `cos = 0.99988–0.99993`).
  - `metal_hooked_interventions_match_cpu_causal_effects`: simultaneous `AfterMlp` zeroing, `BeforeOProj` single-head scaling, `AfterAttention` scaling, and `AfterLogits` shifting match CPU causal logits (`cos = 0.99987` prefill, `0.99967` decode).
- **Real-model Metal experiment & sweep check (`Llama-3.2-1B-Instruct-Q8_0.gguf`, Apple M1 Pro):**
  - `examples/experiments/morphology-layerwise-capture.toml --metal`: 100% token and text agreement vs CPU `reference`, all 32 captures across 16 layers at `cos = 0.9996–0.9999`, `154.5 ms` wall clock, 22/22 `verify` checks passed.
  - `examples/experiments/morphology-layer-sweep.toml --metal`: 17 verified bundles (baseline + 16 layer-patching points reusing one `MetalLlamaSession`) in **2.2 s** after a `0.7 s` model load.

Reproduce the Metal GPU parity suite and 1B `Q4_K_M` benchmark on Apple Silicon:

```bash
cargo test --release -p ember-core --features cpp-kernels,metal --lib metal::tests -- --nocapture
cargo test --release -p ember-core --features cpp-kernels,metal --lib bench_metal_llama_1b_q4_k_m_throughput -- --ignored --nocapture
```

---

## Numerical parity and edge cases caught

Because Metal uses FP16 `simdgroup_matrix` tiles for prefill and FP16 KV cache storage, Metal logits are close—not bit-identical—to CPU FP32. `--metal-verify` checks both logits cosine similarity and GPU argmax agreement against the CPU oracle:

| Context | Phase | CPU top-1 | Metal logits top-1 | Metal GPU argmax | `gpu_argmax_matches_logits` | `greedy_match` | Max abs diff | Cosine similarity |
|---|---|---:|---:|---:|:---:|:---:|---:|---:|
| `p=128` | Prefill | 5821 | 40523 | 40523 | `true` | `false` (near-tie) | 0.275 | 0.999942 |
| `p=128` | Decode step 0 | 201 | 201 | 201 | `true` | `true` | 0.237 | 0.999952 |
| `p=512` | Prefill | 426 | 426 | 426 | `true` | `true` | 0.192 | 0.999855 |
| `p=512` | Decode step 0 | 128000 | 128000 | 128000 | `true` | `true` | 0.155 | 0.999962 |
| `p=1024` | Prefill | 13 | 13 | 13 | `true` | `true` | 0.128 | 0.999925 |
| `p=1024` | Decode step 0 | 5809 | 5809 | 5809 | `true` | `true` | 0.288 | 0.999905 |

### Edge case caught: `half4` overflow on Llama-3 BOS massive activations
During `p=512` `--metal-greedy` testing, step 0 predicted Llama-3's `<|begin_of_text|>` token (`128000`), whose massive-activation MLP channels in `silu(gate) * up` exceeded `HALF_MAX` (`65,504`) inside a `half4` dot product in `down_proj` (and `MTLMathModeFast` broke `-INFINITY` / `isfinite` guards). Switching decode `dot8_q8_f` to `float4` dot products and keeping `MTLMathModeSafe` completely eliminated the overflow with negligible (<1%) throughput impact.

---

## Rejected experiments (measured and discarded)

- **CPU `q8_gemm_tile<4,3>`:** Produced ~440 stack spill ops and an awkward `16 % 3 = 1` tail; replaced by half-block `C=2 × G=4`.
- **CPU software `__builtin_prefetch` (`prfm`):** Fought M1 Pro's hardware stride prefetcher and regressed both Q8 decode and GEMM.
- **CPU 4-row Q8 decode (`dec4`):** +13% faster on 1 thread, but ~20% slower at 4–8 threads due to L2/SLC stream thrashing; kept 2-row `dec2`.
- **Metal 2-lane/block `NR=4` decode:** High register pressure (16 `float4` activation registers) dropped decode from 95.5 to 82.9 tok/s.
- **Metal uniform `NR=4, NSG=2` decode:** Fast on isolated `[8192 × 2048]` (`157 GB/s`), but hurt occupancy on `o_proj`/`down_proj`/`lm_head` under `MTLMathModeSafe`, regressing full decode from 110.2 to 104.9 tok/s; replaced with shape-specialized 4-lane/block kernels.
- **Metal `64×64` 4-SG (`16` accumulators/SG), `64×128` 8-SG, and double-buffered prefill GEMM:** Register/shared-memory pressure reduced `gate[512×8192×2048]` throughput from `3.46 TFLOPS` (`64×64` 8-SG `S=40`) down to `2.43–3.12 TFLOPS`.
- **Metal `MTLMathModeFast`:** Saved <0.9% on matvecs while breaking `-INFINITY` and `isfinite()` guarantees in FlashAttention and GPU argmax; kept `MTLMathModeSafe`.
