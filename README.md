# slackmoji-rs

[Project site](https://slackmoji-rs.apiplant.com/) · [Examples](https://slackmoji-rs.apiplant.com/examples) · [Documentation](https://slackmoji-rs.apiplant.com/docs)

Cloudflare Pages builds `website/` from the `main` branch on each push.

Generate 16 × 16 pixel emoji from a text prompt with Tessera-small. This project packages a Rust CLI, local ntex API, and SolidJS interface in one native executable. Candle evaluates the pinned ONNX graphs in process; CPU builds need no separate inference runtime. CUDA builds require the NVIDIA driver and `libcudart` at runtime.

**Model and source license:** CC BY-NC 4.0. This model and derivative generator are for non-commercial use. Attribute Jagrat Patel / TheJagStudio and the cfahlgren1 Slack Moji port. See [NOTICE](NOTICE) and [LICENSE](LICENSE).

## Install

Install the CPU build with Homebrew, apt, or pacman. The model files download
to your user cache on the first run.

### Homebrew

macOS Apple Silicon and Linux:

```sh
brew tap apiplant/tap
brew install apiplant/tap/slackmoji-rs
```

### Debian and Ubuntu

Add the signed ApiPlant apt repository once, then install:

```sh
curl -fsSL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main' | sudo tee /etc/apt/sources.list.d/apiplant.list >/dev/null
sudo apt update
sudo apt install slackmoji-rs
```

On Linux x86_64 with a compatible NVIDIA driver and CUDA 12.4 runtime, install
`slackmoji-rs-cuda` instead.

### Arch Linux

Add the signed ApiPlant pacman repository once, then install:

```sh
curl -fsSL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg
keyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ {print $5; exit}')
sudo pacman-key --add /tmp/apiplant.gpg
sudo pacman-key --finger "$keyid" && sudo pacman-key --lsign-key "$keyid"
printf '\n[apiplant]\nSigLevel = Required DatabaseOptional\nServer = https://apiplant.github.io/pacman/$arch\n' | sudo tee -a /etc/pacman.conf >/dev/null
sudo pacman -Sy slackmoji-rs
```

The Arch CUDA package is `slackmoji-rs-cuda`; it needs the NVIDIA driver and
CUDA runtime. See the [GitHub releases page](https://github.com/apiplant/slackmoji-rs/releases)
for direct CPU and CUDA archives.

## Quick start

Build and generate a contact sheet:

```sh
cargo build --release
./target/release/slackmoji-rs fetch
./target/release/slackmoji-rs generate "a sleepy cat with a tiny crown" cat.png --count 4 --seed 7
```

The first run downloads about 118 MB of public model files, then converts both ONNX graphs into Candle-compatible cached files using Rust. For this revision, source and converted graphs occupy about 643 MiB together. The converted graphs are written to temporary files and atomically installed; conversion runs once per model revision/conversion version. Both source and converted files remain under `$XDG_CACHE_HOME/slackmoji-rs/models/<revision>`, or `~/.cache/slackmoji-rs/models/<revision>` when `XDG_CACHE_HOME` is unset. Set `SLACKMOJI_MODELS_DIR` or pass `--models-dir` to choose a directory. Downloads are pinned to an immutable Hugging Face revision, checked for their expected size, and atomically installed. `HF_TOKEN`, when set, is sent only as an Authorization header.

Start the browser UI and API:

```sh
./target/release/slackmoji-rs serve
```

Open `http://127.0.0.1:8080`. The UI is compiled from SolidJS 2 and served by the same executable. It posts prompts to the local generator; no prompt or image is sent to a hosted service.

## CLI

```text
slackmoji-rs fetch
slackmoji-rs generate <PROMPT> <OUTPUT.png> [--count 4] [--seed 0] [--steps 16] [--guidance 3] [--size 128]
slackmoji-rs serve [--addr 127.0.0.1:8080] [--queue-size 1] [--max-body-mib 1]
```

Generation creates a transparent PNG contact sheet with up to eight variations. The default output sprite size is 128 × 128 using nearest-neighbor scaling. The seed controls the Rust sampler's random stream. The model's 16 × 16 token grid, 512-color palette, CLIP text encoding, classifier-free guidance, self-conditioning, cosine mask schedule, Gumbel confidence noise, and 3 × 3 spatial NMS are retained.

## HTTP API

`GET /health` returns `ready`. `POST /generate` accepts JSON and returns an `image/png` contact sheet:

```sh
curl http://127.0.0.1:8080/generate \
  -H 'content-type: application/json' \
  -d '{"prompt":"a happy cactus","count":4,"seed":7}' \
  -o cactus.png
```

The body accepts `prompt`, `count`, `seed`, `steps`, `guidance`, and `size`. Requests are validated, uploads are limited, and inference runs on a dedicated worker thread so model execution does not block ntex request workers. The default bind address is localhost; use an access-controlled proxy before exposing the API on a network.

## Backends and builds

The portable build runs Candle on CPU:

```sh
cargo build --release --locked
```

An NVIDIA build enables Candle CUDA and the project's custom inference kernels:

```sh
cargo build --release --locked --features cuda
./target/release/slackmoji-rs generate "a fire taco" taco.png
```

CUDA builds need `nvcc`, the CUDA toolkit, `libcudart` at runtime, and a compatible NVIDIA driver. A CUDA build selects an available GPU automatically; use `--device cpu` to force CPU or `--device cuda` to require CUDA. Custom CUDA kernels fuse depthwise Conv2D, RMSNorm, SiLU, and sampling. The project Cargo config selects `CUDARC_CUDA_VERSION=13040` for CUDA 13.5 because pinned `cudarc` 0.19.10 supports bindings through 13.4. An exported `CUDARC_CUDA_VERSION` overrides that default; for CUDA 12.4 use `CUDARC_CUDA_VERSION=12040` before building. The release workflow sets this for its CUDA 12.4 container.

Vite builds the local SolidJS tool into `ui/`; Cargo embeds those generated assets in the executable. Node and pnpm are only needed to build from source:

```sh
cd studio
pnpm install --frozen-lockfile
pnpm check
pnpm build
```

The generated `ui/` files are served by ntex from the Rust executable. Vite's dev server proxies `/generate` and `/health` to `127.0.0.1:8080`; run `slackmoji-rs serve` in another terminal to try it.

## Packaging

CPU release archives contain the single `slackmoji-rs` executable, documentation, and license. The binary embeds the SolidJS bundle and includes the Candle inference engine; model files are fetched to the external cache on first use. CUDA archives are separate and require `libcudart` plus the NVIDIA driver at runtime. Release workflows target Linux x86_64, Linux ARM64, and Apple Silicon for CPU builds. Packaging templates for Debian, Homebrew, and Arch Linux are in [`packaging/`](packaging/README.md).

## Model and performance status

The app uses the official int8 ONNX export of [Tessera-small](https://huggingface.co/thejagstudio/tessera-small), its CLIP ViT-B/32 text encoder, tokenizer, and color palette from the pinned [Tessera ONNX repository](https://huggingface.co/cfahlgren1/tessera-small-onnx/tree/bef21be58afea4d16be21f5fbe85eaa0cae69290). The source [Slack Moji Space](https://huggingface.co/spaces/cfahlgren1/slack-moji) describes 16-step masked diffusion and reports about one second for four sprites on WebGPU. That browser result is not a comparable measurement of this Candle build.

On an RTX 4090, Rust Candle generated four 16×16 sprites in **129.6 ms** median versus **138.7 ms** for Python ONNX Runtime CUDA. Both used 16 steps and seed 7 across 20 timed calls. Direct generation excludes HTTP and PNG encoding. The CUDA self-test matches 243/256 argmax values (94.9%) with mean top-logit error 0.0810. See [the performance notes](docs/performance.md) for the full comparison.

## Library use

```rust,no_run
use slackmoji_rs::{Config, GenerateOptions, SlackMoji};

let model = SlackMoji::new(Config::default())?;
let sprites = model.generate(
    "a tiny frog wearing a crown",
    &GenerateOptions { count: 4, seed: 7, ..Default::default() },
)?;
println!("generated {} sprites", sprites.len());
# Ok::<(), anyhow::Error>(())
```

## Attribution

- Tessera-small by Jagrat Patel / TheJagStudio, CC BY-NC 4.0.
- Slack Moji Space and int8 ONNX export by cfahlgren1, CC BY-NC 4.0.
- CLIP ViT-B/32 text encoder by OpenAI, MIT.
- This project preserves the upstream non-commercial restriction. See [`NOTICE`](NOTICE) for source links and model revision.
