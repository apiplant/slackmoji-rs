# Packaging

The release archive contains one executable plus its README, license, and attribution notice. No model files are bundled; the binary fetches the pinned public Tessera ONNX files into the user's cache on first use.

Portable CPU release targets are Linux x86_64, Linux ARM64, and Apple Silicon. A separate Linux x86_64 CUDA build requires `nvcc` to build and `libcudart` plus the compatible NVIDIA driver to run. The CUDA model path and palette kernel are optional Cargo features. CPU archives include no model files; model source and converted Candle graphs are cached outside the install directory after first use.

Templates for Debian/Ubuntu, Homebrew, and Arch Linux are included. The repository currently provides packaging metadata and release archives; it does not publish package repositories or install keys automatically.
