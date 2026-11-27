# Packaging

The release archive contains one executable plus its README, license, and attribution notice. No model files are bundled; the binary fetches the pinned public Tessera ONNX files into the user's cache on first use.

Portable CPU release targets are Linux x86_64, Linux ARM64, and Apple Silicon. Linux x86_64 also gets a CUDA archive built against CUDA 12.4 and an Arch-native CUDA archive when that build succeeds. CUDA builds use an available GPU automatically; a compatible NVIDIA driver and CUDA runtime are required. CPU archives include no model files; model source and converted Candle graphs are cached outside the install directory after first use.

Templates for Debian/Ubuntu, Homebrew, and Arch Linux are included. The repository currently provides packaging metadata and release archives; it does not publish package repositories or install keys automatically.
