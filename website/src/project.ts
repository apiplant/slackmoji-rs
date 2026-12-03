export type PreviewKind = "speech" | "document" | "emoji";
type Link = { label: string; href: string };
type Section = { id: string; title: string; text: string; code?: string; routes?: [string, string][]; links?: Link[] };
type Project = {
  name: string; kind: PreviewKind; headline: string; description: string;
  exampleTitle: string; exampleHeading: string; exampleDescription: string;
  downloads: Link[]; exampleCommand: string; serve: string; docsIntro: string;
  modelLabel: string; modelUrl: string;
  features: { title: string; text: string }[]; docs: Section[];
};

export const project: Project = {
  name: "slackmoji-rs", kind: "emoji",
  headline: "Pixel emoji from a prompt.",
  description: "Run Tessera-small locally with Rust and Candle. Generate transparent emoji variations from the CLI, HTTP API, or local browser tool.",
  exampleTitle: "Four Tessera-small variations",
  exampleHeading: "A sleepy cat with a tiny crown",
  exampleDescription: "The Rust CUDA build generated four variations from the same prompt with seed 7. The transparent contact sheet is ready to download.",
  downloads: [{ label: "Download PNG", href: "/media/sleepy-cats.png" }],
  exampleCommand: 'slackmoji-rs --device cuda generate "a sleepy cat with a tiny crown" sleepy-cats.png --count 4 --seed 7',
  serve: "slackmoji-rs serve",
  docsIntro: "Install the generator with a package manager, then create transparent pixel emoji from a prompt or a local API call.",
  modelLabel: "Original Slack Moji Space", modelUrl: "https://huggingface.co/spaces/cfahlgren1/slack-moji",
  features: [
    { title: "16 × 16 pixel art", text: "Tessera-small samples a 16 × 16 grid. PNG exports scale with nearest-neighbor to keep edges crisp." },
    { title: "Prompt and seed", text: "Generate up to eight variations and set the sampler seed to reproduce an output." },
    { title: "One executable", text: "CPU and NVIDIA CUDA builds serve the same browser tool and PNG generation API." },
  ],
  docs: [
    { id: "install", title: "Install with a package manager", text: "Install the CPU build with Homebrew, apt, or pacman. Add the signed ApiPlant repository once for apt or pacman. Model files download to your user cache on the first run. On Linux x86_64, apt and pacman also provide slackmoji-rs-cuda for systems with a compatible NVIDIA driver and CUDA 12.4 runtime.",
      code: `# macOS Apple Silicon or Linux
brew tap apiplant/tap
brew install apiplant/tap/slackmoji-rs

# Debian or Ubuntu
curl -fsSL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main' | sudo tee /etc/apt/sources.list.d/apiplant.list >/dev/null
sudo apt update
sudo apt install slackmoji-rs

# Arch Linux
curl -fsSL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg
keyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ {print $5; exit}')
sudo pacman-key --add /tmp/apiplant.gpg
sudo pacman-key --finger "$keyid" && sudo pacman-key --lsign-key "$keyid"
printf '\\n[apiplant]\\nSigLevel = Required DatabaseOptional\\nServer = https://apiplant.github.io/pacman/$arch\\n' | sudo tee -a /etc/pacman.conf >/dev/null
sudo pacman -Sy slackmoji-rs` },
    { id: "source-build", title: "Build from source", text: "Build the local SolidJS tool before compiling the executable. NVIDIA builds use --features cuda and require the compatible CUDA toolkit and driver.",
      code: "pnpm --dir studio install --frozen-lockfile\npnpm --dir studio build\ncargo build --release --locked" },
    { id: "cli", title: "CLI", text: "Choose a prompt and an output path. The generated contact sheet uses transparent PNG and 128 × 128 sprites by default.",
      code: 'slackmoji-rs fetch\nslackmoji-rs generate "a happy cactus" cactus.png --count 4 --seed 7' },
    { id: "models", title: "Models and cache", text: "The executable downloads the Tessera export and builds Candle-compatible files in its local cache. Use fetch to do this ahead of time.",
      links: [{ label: "Tessera-small model card", href: "https://huggingface.co/thejagstudio/tessera-small" }, { label: "ONNX export", href: "https://huggingface.co/cfahlgren1/tessera-small-onnx" }] },
    { id: "server", title: "Local tool and API", text: "Open http://127.0.0.1:8080 to generate and download emoji in the browser. Prompts and output stay with the local server.",
      code: `slackmoji-rs serve
curl http://127.0.0.1:8080/generate \\
  -H 'Content-Type: application/json' \\
  -d '{"prompt":"a happy cactus","count":4,"seed":7}' -o cactus.png`,
      routes: [["POST /generate", "Generate a transparent PNG contact sheet from JSON."], ["GET /health", "Check server readiness."]] },
    { id: "license", title: "License", text: "Tessera-small and the Slack Moji port are CC BY-NC 4.0 and for non-commercial use. Tessera-small is by Jagrat Patel / TheJagStudio. The Space and int8 export are by cfahlgren1.",
      links: [{ label: "CC BY-NC 4.0 terms", href: "https://creativecommons.org/licenses/by-nc/4.0/" }] },
  ],
};
