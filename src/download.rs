//! Fetch the pinned, public ONNX bundle for the Candle inference engine.

use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail};

pub const MODEL_REPO: &str = "cfahlgren1/tessera-small-onnx";
pub const MODEL_REVISION: &str = "bef21be58afea4d16be21f5fbe85eaa0cae69290";
pub const CONVERSION_REVISION: &str = "candle-v1";
#[cfg(feature = "cuda")]
pub const CUDA_F16_MATMUL_CONVERSION_REVISION: &str = "candle-cuda-f16-matmul-v1";

#[derive(Clone, Copy)]
struct ModelFile {
    name: &'static str,
    size: u64,
}

const FILES: &[ModelFile] = &[
    ModelFile {
        name: "tessera_w8.onnx",
        size: 50_834_182,
    },
    ModelFile {
        name: "clip_text_w8.onnx",
        size: 64_060_515,
    },
    ModelFile {
        name: "tokenizer.json",
        size: 2_224_041,
    },
    ModelFile {
        name: "palette.json",
        size: 8_394,
    },
    ModelFile {
        name: "selftest.json",
        size: 2_508,
    },
];

pub fn model_file(model_dir: &Path, name: &str) -> PathBuf {
    model_dir.join(name)
}

pub fn candle_model_file(model_dir: &Path, stem: &str) -> PathBuf {
    model_dir.join(format!("{stem}.{CONVERSION_REVISION}.onnx"))
}

#[cfg(feature = "cuda")]
pub fn candle_f16_matmul_model_file(model_dir: &Path, stem: &str) -> PathBuf {
    model_dir.join(format!("{stem}.{CUDA_F16_MATMUL_CONVERSION_REVISION}.onnx"))
}

/// Download missing model files to temporary paths and atomically install only
/// complete files. The models are public; `HF_TOKEN` is honored if configured.
pub fn ensure_models(model_dir: &Path) -> Result<()> {
    fs::create_dir_all(model_dir).with_context(|| format!("creating {}", model_dir.display()))?;
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(180))
        .build();
    let token = std::env::var("HF_TOKEN").ok();

    for file in FILES {
        let destination = model_file(model_dir, file.name);
        if destination
            .metadata()
            .is_ok_and(|meta| meta.len() == file.size)
        {
            continue;
        }
        fetch_file(&agent, *file, &destination, token.as_deref())?;
    }

    for stem in ["clip_text_w8", "tessera_w8"] {
        let source = model_file(model_dir, &format!("{stem}.onnx"));
        let destination = candle_model_file(model_dir, stem);
        if destination.metadata().is_ok_and(|meta| meta.len() > 0) {
            continue;
        }
        let temporary = destination.with_extension("onnx.part");
        if temporary.exists() {
            fs::remove_file(&temporary)
                .with_context(|| format!("removing {}", temporary.display()))?;
        }
        eprintln!("Converting {} to Candle graph cache", source.display());
        super::prepare_candle_model(&source, &temporary)?;
        File::open(&temporary)?.sync_all()?;
        fs::rename(&temporary, &destination)
            .with_context(|| format!("installing converted model {}", destination.display()))?;
    }

    #[cfg(feature = "cuda")]
    {
        let source = candle_model_file(model_dir, "tessera_w8");
        let destination = candle_f16_matmul_model_file(model_dir, "tessera_w8");
        if !destination.metadata().is_ok_and(|meta| meta.len() > 0) {
            let temporary = destination.with_extension("onnx.part");
            if temporary.exists() {
                fs::remove_file(&temporary)
                    .with_context(|| format!("removing {}", temporary.display()))?;
            }
            eprintln!(
                "Preparing CUDA mixed precision graph cache from {}",
                source.display()
            );
            super::prepare_candle_f16_matmul_model(&source, &temporary)?;
            File::open(&temporary)?.sync_all()?;
            fs::rename(&temporary, &destination).with_context(|| {
                format!(
                    "installing CUDA mixed precision graph cache {}",
                    destination.display()
                )
            })?;
        }
    }
    Ok(())
}

fn fetch_file(
    agent: &ureq::Agent,
    file: ModelFile,
    destination: &Path,
    token: Option<&str>,
) -> Result<()> {
    let temporary = destination.with_extension(format!(
        "{}.part",
        destination
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
    ));
    if temporary.exists() {
        fs::remove_file(&temporary).with_context(|| format!("removing {}", temporary.display()))?;
    }

    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        MODEL_REPO, MODEL_REVISION, file.name
    );
    eprintln!(
        "Downloading {} ({:.1} MiB)",
        file.name,
        file.size as f64 / 1_048_576.0
    );
    let mut request = agent.get(&url);
    if let Some(token) = token {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    let response = match request.call() {
        Ok(response) => response,
        Err(ureq::Error::Status(401 | 403, _)) if token.is_none() => {
            bail!("Hugging Face denied access to {MODEL_REPO}; set HF_TOKEN and retry")
        }
        Err(error) => return Err(error).with_context(|| format!("downloading {}", file.name)),
    };
    if response.status() != 200 {
        bail!(
            "unexpected HTTP {} while downloading {}",
            response.status(),
            file.name
        );
    }

    let mut output = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)
        .with_context(|| format!("creating {}", temporary.display()))?;
    let mut body = response.into_reader();
    let mut buffer = [0u8; 256 * 1024];
    loop {
        let read = body
            .read(&mut buffer)
            .with_context(|| format!("reading {}", file.name))?;
        if read == 0 {
            break;
        }
        output
            .write_all(&buffer[..read])
            .with_context(|| format!("writing {}", temporary.display()))?;
    }
    output
        .sync_all()
        .with_context(|| format!("syncing {}", temporary.display()))?;
    let actual = File::open(&temporary)?.metadata()?.len();
    if actual != file.size {
        bail!(
            "incomplete or changed model file {}: downloaded {actual} bytes, expected {}; remove {} and retry",
            file.name,
            file.size,
            temporary.display()
        );
    }
    fs::rename(&temporary, destination)
        .with_context(|| format!("installing model file {}", destination.display()))?;
    Ok(())
}
