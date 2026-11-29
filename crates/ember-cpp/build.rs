use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cpp/q8_kernels.hpp");
    println!("cargo:rerun-if-changed=cpp/q8_kernels.cpp");
    println!("cargo:rerun-if-changed=cpp/metal_llama.hpp");
    println!("cargo:rerun-if-changed=cpp/metal_llama.mm");
    println!("cargo:rerun-if-changed=cpp/metal_kernels.metal");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if target_arch == "aarch64" {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .file("cpp/q8_kernels.cpp")
            .include("cpp")
            .flag_if_supported("-std=c++20")
            .flag_if_supported("-O3")
            // Preserve Ember's strict non-FMA IEEE arithmetic contract so C++
            // kernels stay bit-identical to the scalar and Rust oracles.
            .flag_if_supported("-ffp-contract=off")
            // Safe behind runtime feature detection (`dotprod` + `fp16`) in
            // ember-core before any symbol here is invoked.
            .flag_if_supported("-march=armv8.2-a+dotprod+fp16")
            .warnings(true);
        build.compile("ember_cpp_kernels");
    }

    if target_os == "macos" && std::env::var_os("CARGO_FEATURE_METAL").is_some() {
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set by cargo"));
        let msl = fs::read_to_string("cpp/metal_kernels.metal")
            .expect("read cpp/metal_kernels.metal");
        let embedded = format!(
            "static const char* const kEmberMetalShadersSource = R\"EMBER_MSL(\n{msl}\n)EMBER_MSL\";\n"
        );
        fs::write(out_dir.join("metal_kernels_embedded.inc"), embedded)
            .expect("write embedded Metal shader header");

        let mut metal_build = cc::Build::new();
        metal_build
            .cpp(true)
            .file("cpp/metal_llama.mm")
            .include("cpp")
            .include(&out_dir)
            .flag("-std=c++20")
            .flag("-O3")
            .flag("-fobjc-arc")
            .warnings(true);
        metal_build.compile("ember_metal_llama");

        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
