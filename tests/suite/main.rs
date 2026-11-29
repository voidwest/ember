//! Consolidated integration test binary for all fast, model-free suites.
//!
//! Only `integration`, `agent_e2e`, and `k_parity` stay as standalone binaries
//! because CI workflows invoke them by `--test <name>`.

#[path = "../common/gguf.rs"]
#[allow(dead_code)]
mod gguf;

mod agent_runtime;
mod arabic_streaming;
mod audio_preprocessing;
mod bundle_compatibility;
mod cache_coalesce;
mod contracts;
mod converse_machine;
mod duplex;
mod embedding_parity;
mod multimodal;
mod property;
mod sweep_compatibility;
