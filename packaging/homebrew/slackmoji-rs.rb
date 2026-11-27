# Rendered from this template by the tagged release workflow.
class SlackmojiRs < Formula
  desc "Local Rust text-to-pixel-emoji generation with Tessera-small"
  homepage "https://slackmoji-rs.apiplant.com"
  version "@VERSION@"
  license "CC-BY-NC-4.0"

  on_macos do
    on_arm do
      url "https://github.com/apiplant/slackmoji-rs/releases/download/v@VERSION@/slackmoji-rs-v@VERSION@-aarch64-apple-darwin.tar.gz"
      sha256 "@SHA_MACOS_ARM64@"
    end
  end
  on_linux do
    on_intel do
      url "https://github.com/apiplant/slackmoji-rs/releases/download/v@VERSION@/slackmoji-rs-v@VERSION@-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "@SHA_LINUX_X86_64@"
    end
    on_arm do
      url "https://github.com/apiplant/slackmoji-rs/releases/download/v@VERSION@/slackmoji-rs-v@VERSION@-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "@SHA_LINUX_ARM64@"
    end
  end

  def install
    bin.install "slackmoji-rs"
    doc.install "README.md", "NOTICE"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/slackmoji-rs --version")
  end
end
