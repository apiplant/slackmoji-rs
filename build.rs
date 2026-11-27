use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/cuda/sampler.cu");
    println!("cargo:rerun-if-changed=src/cuda/depthwise_conv2d.cu");
    println!("cargo:rerun-if-changed=src/cuda/rms_norm.cu");
    println!("cargo:rerun-if-changed=src/cuda/silu.cu");
    println!("cargo:rerun-if-changed=src/cuda/clip_pool_gather.cu");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let archive = out_dir.join("libslackmoji_cuda.a");
    let status = Command::new("nvcc")
        .args([
            "--lib",
            "-Xcompiler",
            "-fPIC",
            "src/cuda/sampler.cu",
            "src/cuda/depthwise_conv2d.cu",
            "src/cuda/rms_norm.cu",
            "src/cuda/silu.cu",
            "src/cuda/clip_pool_gather.cu",
            "-o",
        ])
        .arg(&archive)
        .status()
        .expect("the `cuda` feature requires nvcc from the NVIDIA CUDA toolkit");
    assert!(
        status.success(),
        "nvcc failed to build the SlackMoji CUDA kernels"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=slackmoji_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
}
