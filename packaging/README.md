# Release packages

Each tagged release publishes CPU archives for Linux x86_64, Linux arm64, and
macOS Apple Silicon, plus a Linux x86_64 CUDA archive. The release workflow
builds Debian packages for amd64 and arm64, a CUDA Debian package, and Arch CPU
and CUDA packages. The Arch CUDA build is best effort; when it fails, the Arch
CUDA package uses the portable CUDA archive. Homebrew, apt, and pacman packages
are published to the shared ApiPlant repositories when their release
credentials are configured.

Packages include the executable, documentation, and license/attribution
notices; model files are fetched to the user's cache on first use. CUDA
packages need a compatible NVIDIA driver and CUDA runtime. The model and
derived generator are licensed CC BY-NC 4.0 for non-commercial use.

## Install

Homebrew on macOS Apple Silicon or Linux:

```sh
brew tap apiplant/tap
brew install apiplant/tap/slackmoji-rs
```

For Debian/Ubuntu and Arch Linux, add the signed ApiPlant apt or pacman
repository using the setup commands in the [project README](../README.md), then
install `slackmoji-rs`. Use `slackmoji-rs-cuda` on Linux x86_64 for CUDA. Direct
CPU and CUDA archives are listed on the [GitHub releases page](https://github.com/apiplant/slackmoji-rs/releases).
