use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use ntex::web;
use serde::Deserialize;
use slackmoji_rs::{
    Config, GenerateOptions, SlackMoji, default_models_dir, download::ensure_models,
};
use std::{path::PathBuf, sync::mpsc};

#[derive(Parser)]
#[command(
    name = "slackmoji-rs",
    version,
    about = "Generate 16x16 pixel emoji with Tessera-small"
)]
struct Args {
    #[arg(long, global = true, env = "SLACKMOJI_DEVICE", default_value = if cfg!(feature = "cuda") { "auto" } else { "cpu" })]
    device: String,
    #[arg(long, global = true, env = "SLACKMOJI_MODELS_DIR", default_value_os_t = default_models_dir())]
    models_dir: PathBuf,
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Generate a transparent PNG contact sheet of pixel emoji.
    Generate {
        /// A short description, for example "a sleepy cat with a tiny crown".
        prompt: String,
        /// Where to save the PNG contact sheet.
        output: PathBuf,
        #[arg(long, default_value_t = 4)]
        count: usize,
        #[arg(long, default_value_t = 0)]
        seed: u32,
        #[arg(long, default_value_t = 16)]
        steps: usize,
        #[arg(long, default_value_t = 3.0)]
        guidance: f32,
        #[arg(long, default_value_t = 128)]
        size: u32,
    },
    /// Download model files into the local cache without running inference.
    Fetch,
    /// Compare one-pass model logits with the pinned upstream self-test.
    CheckModel,
    /// Start the local web UI and JSON-to-PNG API.
    Serve {
        #[arg(long, env = "SLACKMOJI_ADDR", default_value = "127.0.0.1:8080")]
        addr: String,
        #[arg(long, env = "SLACKMOJI_QUEUE_SIZE", default_value_t = 1)]
        queue_size: usize,
        #[arg(long, env = "SLACKMOJI_MAX_BODY_MIB", default_value_t = 1)]
        max_body_mib: usize,
    },
}

struct InferenceJob {
    prompt: String,
    options: GenerateOptions,
    reply: futures_channel::oneshot::Sender<Result<Vec<u8>>>,
}

#[derive(Deserialize)]
struct GenerateRequest {
    prompt: String,
    count: Option<usize>,
    seed: Option<u32>,
    steps: Option<usize>,
    guidance: Option<f32>,
    size: Option<u32>,
}

impl GenerateRequest {
    fn options(self) -> (String, GenerateOptions) {
        let defaults = GenerateOptions::default();
        (
            self.prompt,
            GenerateOptions {
                count: self.count.unwrap_or(defaults.count),
                seed: self.seed.unwrap_or(defaults.seed),
                steps: self.steps.unwrap_or(defaults.steps),
                guidance: self.guidance.unwrap_or(defaults.guidance),
                size: self.size.unwrap_or(defaults.size),
            },
        )
    }
}

#[ntex::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let config = Config {
        model_dir: args.models_dir,
        device: args.device,
    };
    match args.command {
        Action::Fetch => {
            ensure_models(&config.model_dir)?;
            eprintln!(
                "Tessera-small model files ready in {}",
                config.model_dir.display()
            );
        }
        Action::CheckModel => {
            let model = SlackMoji::new(config)?;
            let result = model.self_test()?;
            eprintln!(
                "Tessera self-test: {}/{} argmax matches ({:.1}%), mean top-logit error {:.4}",
                result.matching_argmax,
                result.total,
                100.0 * result.matching_argmax as f64 / result.total as f64,
                result.mean_top_logit_error,
            );
            if result.matching_argmax as f64 / (result.total as f64) < 0.80
                || result.mean_top_logit_error > 0.5
            {
                bail!(
                    "model self-test did not meet upstream tolerances (80% argmax, 0.5 mean top-logit error)"
                );
            }
        }
        Action::Generate {
            prompt,
            output,
            count,
            seed,
            steps,
            guidance,
            size,
        } => {
            let model = SlackMoji::new(config)?;
            let png = model.generate_png(
                &prompt,
                &GenerateOptions {
                    count,
                    seed,
                    steps,
                    guidance,
                    size,
                },
            )?;
            std::fs::write(&output, png)
                .with_context(|| format!("writing {}", output.display()))?;
            eprintln!("Saved {} sprite(s) to {}", count, output.display());
        }
        Action::Serve {
            addr,
            queue_size,
            max_body_mib,
        } => {
            if queue_size == 0 {
                bail!("--queue-size must be greater than zero");
            }
            if max_body_mib == 0 {
                bail!("--max-body-mib must be greater than zero");
            }
            let max_body_bytes = max_body_mib
                .checked_mul(1024 * 1024)
                .context("--max-body-mib is too large")?;
            eprintln!(
                "Loading Tessera-small models with Candle ({})",
                config.device
            );
            let model = SlackMoji::new(config)?;
            let (worker_tx, worker_rx) = mpsc::sync_channel::<InferenceJob>(queue_size);
            std::thread::Builder::new()
                .name("slackmoji-inference".into())
                .spawn(move || {
                    for job in worker_rx {
                        let result = model.generate_png(&job.prompt, &job.options);
                        let _ = job.reply.send(result);
                    }
                })?;

            let server = web::HttpServer::new(async move |_| {
                let handler_worker = worker_tx.clone();
                web::App::new()
                    .service(web::resource("/").route(web::get().to(index)))
                    .service(web::resource("/assets/app.js").route(web::get().to(app_js)))
                    .service(web::resource("/assets/app.css").route(web::get().to(app_css)))
                    .service(web::resource("/health").route(web::get().to(async || "ready")))
                    .service(web::resource("/generate").route(web::post().to(
                        move |body: web::types::Payload| {
                            generate(body, handler_worker.clone(), max_body_bytes)
                        },
                    )))
            })
            .bind(&addr, ntex::SharedCfg::default())?;
            print_server_ready(&addr);
            server.run().await?;
        }
    }
    Ok(())
}

fn print_server_ready(addr: &str) {
    let host = addr
        .replace("0.0.0.0", "localhost")
        .replace("[::]", "localhost");
    eprintln!("\n  Slackmoji Rust · local Tessera-small inference");
    eprintln!("  UI   http://{host}/");
    eprintln!("  API  POST http://{host}/generate");
    eprintln!("  Health check: GET http://{host}/health\n");
}

async fn index() -> web::HttpResponse {
    web::HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(include_str!("../ui/index.html"))
}

async fn app_js() -> web::HttpResponse {
    web::HttpResponse::Ok()
        .content_type("text/javascript; charset=utf-8")
        .body(include_bytes!("../ui/assets/app.js").as_slice())
}

async fn app_css() -> web::HttpResponse {
    web::HttpResponse::Ok()
        .content_type("text/css; charset=utf-8")
        .body(include_bytes!("../ui/assets/app.css").as_slice())
}

async fn generate(
    mut body: web::types::Payload,
    worker: mpsc::SyncSender<InferenceJob>,
    max_body_bytes: usize,
) -> web::HttpResponse {
    let mut bytes = Vec::new();
    while let Some(chunk) = body.recv().await {
        match chunk {
            Ok(chunk) => bytes.extend_from_slice(&chunk),
            Err(_) => return web::HttpResponse::BadRequest().body("invalid JSON request body"),
        }
        if bytes.len() > max_body_bytes {
            return web::HttpResponse::PayloadTooLarge().body("request exceeds --max-body-mib");
        }
    }
    let request = match serde_json::from_slice::<GenerateRequest>(&bytes) {
        Ok(request) => request,
        Err(error) => {
            return web::HttpResponse::BadRequest().body(format!("invalid request JSON: {error}"));
        }
    };
    let (prompt, options) = request.options();
    let (tx, rx) = futures_channel::oneshot::channel();
    if worker
        .try_send(InferenceJob {
            prompt,
            options,
            reply: tx,
        })
        .is_err()
    {
        let mut response = web::HttpResponse::ServiceUnavailable();
        response.set_header("Retry-After", "2");
        return response.body("inference queue is full; retry shortly");
    }
    match rx.await {
        Ok(Ok(png)) => web::HttpResponse::Ok().content_type("image/png").body(png),
        Ok(Err(error)) => web::HttpResponse::BadRequest().body(error.to_string()),
        Err(_) => web::HttpResponse::InternalServerError().body("inference worker failed"),
    }
}
