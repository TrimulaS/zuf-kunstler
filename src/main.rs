mod canvas;
mod config;
mod engine;
mod logger;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path as AxumPath, State,
    },
    http::StatusCode,
    response::{Html, IntoResponse, Json},
    routing::{get, post},
    Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use canvas::{CanvasBounds, SparseCanvas, TILE_SIZE};
use chrono::Local;
use clap::Parser;
use config::{
    list_presets, load_preset, save_preset, FractalConfig, LiveDriftConfig, RadiusVectorParams,
};
use engine::{execute_generation_run, RunTelemetry};
use futures_util::{SinkExt, StreamExt};
use logger::{GlobalLogger, MAX_LOG_BYTES};
use parking_lot::RwLock;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::PathBuf,
    process::Command,
    sync::{
        atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::broadcast;

const INDEX_HTML: &str = include_str!("../static/index.html");

#[derive(Parser, Debug)]
#[command(name = "procgen-studio", about = "High-Performance Procedural Image Generator")]
struct CliArgs {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    #[arg(long, default_value = "./renders")]
    output_dir: PathBuf,

    #[arg(long, default_value = "./presets")]
    preset_dir: PathBuf,

    #[arg(long, default_value = "./logs")]
    log_dir: PathBuf,

    #[arg(long)]
    headless: bool,

    #[arg(long)]
    preset: Option<String>,

    #[arg(long)]
    batch: Option<usize>,
}

#[derive(Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerEvent {
    Reset {
        bg: [u8; 4],
        tile_size: i64,
    },
    Progress {
        running: bool,
        completed_iters: u64,
        total_iters: u64,
        batch_current: usize,
        batch_total: usize,
        iters_per_sec: u64,
        bounds: BoundsDto,
        heads: Vec<[i64; 2]>,
        tile_count: usize,
        ram_mb: f64,
        active_seed: u64,
        status_msg: String,
    },
    Saved {
        filename: String,
        width: u32,
        height: u32,
    },
}

#[derive(Clone, Serialize)]
struct BoundsDto {
    min_x: i64,
    min_y: i64,
    max_x: i64,
    max_y: i64,
    has_content: bool,
}

impl From<CanvasBounds> for BoundsDto {
    fn from(b: CanvasBounds) -> Self {
        Self {
            min_x: b.min_x,
            min_y: b.min_y,
            max_x: b.max_x,
            max_y: b.max_y,
            has_content: b.has_content,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
enum WsClientMsg {
    Action {
        action: String,
    },
    Viewport {
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        zoom: f64,
    },
}

#[derive(Clone, Copy, Debug)]
struct ViewportState {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    zoom: f64,
}

struct AppState {
    canvas: RwLock<Arc<SparseCanvas>>,
    generation_id: AtomicU64,
    run_counter: AtomicU64,
    running: AtomicBool,
    cancel_flag: RwLock<Arc<AtomicBool>>,
    tx_events: broadcast::Sender<String>,
    output_dir: PathBuf,
    preset_dir: PathBuf,
    logger: Arc<GlobalLogger>,
}

#[derive(Deserialize)]
struct SavePresetReq {
    name: String,
    params: RadiusVectorParams,
}

#[derive(Deserialize)]
struct RandomizeReq {
    total_iterations: Option<u64>,
    batch_count: Option<usize>,
    live_drift: Option<LiveDriftConfig>,
}

#[derive(Deserialize)]
struct SaveViewportReq {
    min_x: i64,
    min_y: i64,
    max_x: i64,
    max_y: i64,
}

#[tokio::main]
async fn main() {
    let args = CliArgs::parse();
    std::fs::create_dir_all(&args.output_dir).ok();
    std::fs::create_dir_all(&args.preset_dir).ok();

    let logger = Arc::new(GlobalLogger::new(&args.log_dir));
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    logger.log(
        "APP_LAUNCH",
        &format!(
            "ProcGen Studio v0.1.0 started | mode={} | bind={}:{} | logical_cpus={} | output_dir={:?} | presets_dir={:?} | log_cap={}MB",
            if args.headless { "headless" } else { "server" },
            args.host,
            args.port,
            cpu_threads,
            args.output_dir,
            args.preset_dir,
            MAX_LOG_BYTES / (1024 * 1024)
        ),
    );

    if list_presets(&args.preset_dir).is_empty() {
        let _ = save_preset(&args.preset_dir, "default_nebula", &RadiusVectorParams::default());
    }

    if args.headless {
        run_headless(&args, &logger).await;
        return;
    }

    let (tx_events, _) = broadcast::channel::<String>(4096);
    let initial_canvas = Arc::new(SparseCanvas::new([10, 12, 18, 255]));

    let state = Arc::new(AppState {
        canvas: RwLock::new(initial_canvas),
        generation_id: AtomicU64::new(1),
        run_counter: AtomicU64::new(0),
        running: AtomicBool::new(false),
        cancel_flag: RwLock::new(Arc::new(AtomicBool::new(false))),
        tx_events,
        output_dir: args.output_dir.clone(),
        preset_dir: args.preset_dir.clone(),
        logger,
    });

    let app = Router::new()
        .route("/", get(|| async { Html(INDEX_HTML) }))
        .route("/ws", get(ws_handler))
        .route("/api/defaults", get(|| async { Json(RadiusVectorParams::default()) }))
        .route("/api/randomize", post(api_randomize))
        .route("/api/randomize_fractal", post(|| async { Json(FractalConfig::randomized_chain()) }))
        .route("/api/start", post(api_start))
        .route("/api/cancel", post(api_cancel))
        .route("/api/clear", post(api_clear))
        .route("/api/open_folder", post(api_open_folder))
        .route("/api/save_partial", post(api_save_partial))
        .route("/api/save_viewport", post(api_save_viewport))
        .route("/api/presets", get(api_list_presets).post(api_save_preset))
        .route("/api/presets/:name", get(api_load_preset))
        .route("/api/logs", get(api_get_logs))
        .route("/api/logs/clear", post(api_clear_logs))
        .with_state(state);

    let addr = format!("{}:{}", args.host, args.port);
    println!("=============================================================");
    println!(" ProcGen Studio running at http://{}", addr);
    println!(" Output directory : {:?}", args.output_dir);
    println!(" Presets directory: {:?}", args.preset_dir);
    println!(" Global log file  : {:?}/procgen.log (50 MB rotating cap)", args.log_dir);
    println!("=============================================================");

    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn run_headless(args: &CliArgs, logger: &GlobalLogger) {
    let params = if let Some(ref p_path) = args.preset {
        let data = std::fs::read_to_string(p_path).expect("Failed to read preset JSON");
        serde_json::from_str(&data).expect("Invalid preset JSON")
    } else {
        RadiusVectorParams::default()
    };

    let count = args.batch.unwrap_or(params.batch_count).max(1);
    println!("Starting headless batch run: {} image(s)...", count);

    for i in 1..=count {
        let mut run_params = params.clone();
        let this_seed = run_params
            .seed
            .unwrap_or_else(|| rand::thread_rng().gen())
            .wrapping_add((i - 1) as u64);
        run_params.seed = Some(this_seed);

        let keyframes = Arc::new(run_params.build_morph_keyframes(this_seed));
        let settings_json = serde_json::to_string(&*keyframes).unwrap_or_default();
        logger.log(
            "HEADLESS_START",
            &format!("Batch [{}/{}] | seed={} | keyframes={}", i, count, this_seed, settings_json),
        );

        let canvas = Arc::new(SparseCanvas::new(run_params.background_rgba));
        let cancel = Arc::new(AtomicBool::new(false));
        let heads = (0..run_params.emitter_count.max(1))
            .map(|_| (AtomicI64::new(0), AtomicI64::new(0)))
            .collect();
        let telem = Arc::new(RunTelemetry {
            completed_iterations: AtomicU64::new(0),
            active_heads: heads,
        });

        let start = Instant::now();
        execute_generation_run(Arc::clone(&canvas), run_params, keyframes, cancel, telem);
        let elapsed = start.elapsed();

        let ts = Local::now().format("%Y%m%d_%H%M%S_%3f");
        let out_file = args.output_dir.join(format!("procgen_{}_{:03}.png", ts, i));
        match canvas.export_png_streaming(&out_file) {
            Ok((w, h)) => {
                let msg = format!(
                    "Batch [{}/{}] saved {:?} ({}x{}) in {:.2?}",
                    i, count, out_file, w, h, elapsed
                );
                println!("{}", msg);
                logger.log("HEADLESS_DONE", &msg);
            }
            Err(e) => {
                eprintln!("[{}/{}] Save failed: {}", i, count, e);
                logger.log("HEADLESS_ERR", &format!("Batch [{}/{}] failed: {}", i, count, e));
            }
        }
    }
}

async fn api_get_logs(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let (content, size_bytes) = state.logger.read_tail(128 * 1024);
    Json(serde_json::json!({
        "content": content,
        "size_mb": (size_bytes as f64) / (1024.0 * 1024.0),
        "max_mb": (MAX_LOG_BYTES as f64) / (1024.0 * 1024.0)
    }))
}

async fn api_clear_logs(State(state): State<Arc<AppState>>) -> StatusCode {
    state.logger.clear();
    state.logger.log("LOG_CLEARED", "Global log cleared by user from Web UI");
    StatusCode::OK
}

async fn api_randomize(Json(req): Json<RandomizeReq>) -> Json<RadiusVectorParams> {
    let keep = match (req.total_iterations, req.batch_count) {
        (Some(it), Some(b)) => Some((it, b)),
        _ => None,
    };
    Json(RadiusVectorParams::randomized(keep, req.live_drift))
}

async fn api_list_presets(State(state): State<Arc<AppState>>) -> Json<Vec<String>> {
    Json(list_presets(&state.preset_dir))
}

async fn api_save_preset(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SavePresetReq>,
) -> Result<Json<Vec<String>>, (StatusCode, String)> {
    save_preset(&state.preset_dir, &req.name, &req.params)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    state.logger.log(
        "PRESET_SAVED",
        &format!(
            "Saved preset '{}' | settings={}",
            req.name,
            serde_json::to_string(&req.params).unwrap_or_default()
        ),
    );
    Ok(Json(list_presets(&state.preset_dir)))
}

async fn api_load_preset(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<RadiusVectorParams>, (StatusCode, String)> {
    load_preset(&state.preset_dir, &name)
        .map(|p| {
            state.logger.log("PRESET_LOADED", &format!("Loaded preset '{}'", name));
            Json(p)
        })
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))
}

async fn api_cancel(State(state): State<Arc<AppState>>) -> StatusCode {
    state.cancel_flag.read().store(true, Ordering::SeqCst);
    state.logger.log("GEN_CANCEL_REQ", "Cancellation requested via HTTP API");
    StatusCode::OK
}

async fn api_clear(State(state): State<Arc<AppState>>) -> Result<StatusCode, (StatusCode, String)> {
    if state.running.load(Ordering::SeqCst) {
        return Err((StatusCode::CONFLICT, "Cannot clear while generating".into()));
    }
    let bg = state.canvas.read().bg;
    *state.canvas.write() = Arc::new(SparseCanvas::new(bg));
    state.generation_id.fetch_add(1, Ordering::SeqCst);
    state.logger.log("CANVAS_CLEARED", "Canvas cleared by user");

    broadcast_event(
        &state.tx_events,
        &ServerEvent::Reset {
            bg,
            tile_size: TILE_SIZE,
        },
    );
    broadcast_event(
        &state.tx_events,
        &ServerEvent::Progress {
            running: false,
            completed_iters: 0,
            total_iters: 0,
            batch_current: 1,
            batch_total: 1,
            iters_per_sec: 0,
            bounds: BoundsDto {
                min_x: -256,
                min_y: -256,
                max_x: 256,
                max_y: 256,
                has_content: false,
            },
            heads: vec![],
            tile_count: 0,
            ram_mb: 0.0,
            active_seed: 0,
            status_msg: "Canvas cleared".into(),
        },
    );
    Ok(StatusCode::OK)
}

async fn api_open_folder(
    State(state): State<Arc<AppState>>,
) -> Result<StatusCode, (StatusCode, String)> {
    let abs_path = std::fs::canonicalize(&state.output_dir)
        .unwrap_or_else(|_| state.output_dir.clone());
    Command::new("xdg-open")
        .arg(&abs_path)
        .spawn()
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to open folder: {}", e),
            )
        })?;
    Ok(StatusCode::OK)
}

async fn api_save_partial(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let canvas = Arc::clone(&*state.canvas.read());
    let out_dir = state.output_dir.clone();

    let res = tokio::task::spawn_blocking(move || {
        let ts = Local::now().format("%Y%m%d_%H%M%S_%3f");
        let filename = format!("procgen_full_{}.png", ts);
        let full_path = out_dir.join(&filename);
        canvas
            .export_png_streaming(&full_path)
            .map(|(w, h)| (filename, w, h))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    match res {
        Ok((filename, width, height)) => {
            state.logger.log(
                "EXPORT_FULL",
                &format!("Saved full canvas PNG '{}' ({}x{})", filename, width, height),
            );
            broadcast_event(
                &state.tx_events,
                &ServerEvent::Saved {
                    filename: filename.clone(),
                    width,
                    height,
                },
            );
            Ok(Json(serde_json::json!({
                "filename": filename,
                "width": width,
                "height": height
            })))
        }
        Err(e) => Err((StatusCode::BAD_REQUEST, e)),
    }
}

async fn api_save_viewport(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SaveViewportReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let canvas = Arc::clone(&*state.canvas.read());
    let out_dir = state.output_dir.clone();

    let res = tokio::task::spawn_blocking(move || {
        let ts = Local::now().format("%Y%m%d_%H%M%S_%3f");
        let filename = format!("procgen_view_{}.png", ts);
        let full_path = out_dir.join(&filename);
        canvas
            .export_viewport_png(&full_path, req.min_x, req.min_y, req.max_x, req.max_y)
            .map(|(w, h)| (filename, w, h))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    match res {
        Ok((filename, width, height)) => {
            state.logger.log(
                "EXPORT_VIEW",
                &format!(
                    "Saved viewport crop '{}' ({}x{}) rect=[({},{})..({},{})]",
                    filename, width, height, req.min_x, req.min_y, req.max_x, req.max_y
                ),
            );
            broadcast_event(
                &state.tx_events,
                &ServerEvent::Saved {
                    filename: filename.clone(),
                    width,
                    height,
                },
            );
            Ok(Json(serde_json::json!({
                "filename": filename,
                "width": width,
                "height": height
            })))
        }
        Err(e) => Err((StatusCode::BAD_REQUEST, e)),
    }
}

async fn api_start(
    State(state): State<Arc<AppState>>,
    Json(params): Json<RadiusVectorParams>,
) -> Result<StatusCode, (StatusCode, String)> {
    if state
        .running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err((StatusCode::CONFLICT, "Generation is already running".into()));
    }

    let cancel = Arc::new(AtomicBool::new(false));
    *state.cancel_flag.write() = Arc::clone(&cancel);

    let state_cl = Arc::clone(&state);
    tokio::spawn(async move {
        let batch_total = params.batch_count.max(1);
        let run_seq = state_cl.run_counter.fetch_add(1, Ordering::SeqCst);

        let base_seed = match params.seed {
            Some(s) if params.auto_advance_seed => {
                s.wrapping_add(run_seq.wrapping_mul(0x517C_C1B7_2722_0A95))
            }
            Some(s) => s,
            None => rand::thread_rng().gen(),
        };

        let mut last_used_seed = base_seed;

        for batch_idx in 1..=batch_total {
            if cancel.load(Ordering::SeqCst) {
                break;
            }

            let mut run_params = params.clone();
            let this_seed = base_seed.wrapping_add((batch_idx - 1) as u64);
            last_used_seed = this_seed;
            run_params.seed = Some(this_seed);

            let keyframes = Arc::new(run_params.build_morph_keyframes(this_seed));

            state_cl.logger.log(
                "GEN_START",
                &format!(
                    "Run #{} [batch {}/{}] | seed={} | iters={} | threads={} | clear_prev={} | morph_keyframes={} | settings={}",
                    run_seq + 1,
                    batch_idx,
                    batch_total,
                    this_seed,
                    run_params.total_iterations,
                    run_params.emitter_count,
                    run_params.clear_canvas,
                    keyframes.len(),
                    serde_json::to_string(&*keyframes).unwrap_or_default()
                ),
            );

            let active_canvas = if run_params.clear_canvas {
                let fresh = Arc::new(SparseCanvas::new(run_params.background_rgba));
                *state_cl.canvas.write() = Arc::clone(&fresh);
                state_cl.generation_id.fetch_add(1, Ordering::SeqCst);

                broadcast_event(
                    &state_cl.tx_events,
                    &ServerEvent::Reset {
                        bg: run_params.background_rgba,
                        tile_size: TILE_SIZE,
                    },
                );
                fresh
            } else {
                Arc::clone(&*state_cl.canvas.read())
            };

            let heads = (0..run_params.emitter_count.max(1))
                .map(|_| (AtomicI64::new(0), AtomicI64::new(0)))
                .collect();
            let telem = Arc::new(RunTelemetry {
                completed_iterations: AtomicU64::new(0),
                active_heads: heads,
            });

            let canvas_worker = Arc::clone(&active_canvas);
            let kf_worker = Arc::clone(&keyframes);
            let cancel_worker = Arc::clone(&cancel);
            let telem_worker = Arc::clone(&telem);
            let total_iters = run_params.total_iterations;

            let mut worker_handle = tokio::task::spawn_blocking(move || {
                execute_generation_run(
                    canvas_worker,
                    run_params,
                    kf_worker,
                    cancel_worker,
                    telem_worker,
                );
            });

            let run_start = Instant::now();
            let mut interval = tokio::time::interval(Duration::from_millis(50));

            loop {
                tokio::select! {
                    _ = &mut worker_handle => {
                        let elapsed = run_start.elapsed();
                        let done_iters = telem.completed_iterations.load(Ordering::Relaxed);
                        let b = active_canvas.bounds();
                        let w = if b.has_content { b.max_x - b.min_x + 1 } else { 0 };
                        let h = if b.has_content { b.max_y - b.min_y + 1 } else { 0 };
                        let ips = ((done_iters as f64) / elapsed.as_secs_f64().max(0.001)) as u64;
                        let cancelled = cancel.load(Ordering::SeqCst);

                        state_cl.logger.log(
                            if cancelled { "GEN_CANCELLED" } else { "GEN_COMPLETE" },
                            &format!(
                                "Run #{} [batch {}/{}] | completed={}/{} iters | elapsed={:.2?} | speed={} it/s | canvas={}x{} | tiles={} ({:.1} MB)",
                                run_seq + 1,
                                batch_idx,
                                batch_total,
                                done_iters,
                                total_iters,
                                elapsed,
                                ips,
                                w,
                                h,
                                active_canvas.tile_count(),
                                (active_canvas.estimated_ram_bytes() as f64) / (1024.0 * 1024.0)
                            ),
                        );

                        broadcast_progress(
                            &state_cl,
                            &active_canvas,
                            &telem,
                            true,
                            total_iters,
                            batch_idx,
                            batch_total,
                            run_start,
                            this_seed,
                            if cancelled { "Cancelled (Partial Canvas Retained)" } else { "Completed" },
                        );
                        break;
                    }
                    _ = interval.tick() => {
                        broadcast_progress(
                            &state_cl,
                            &active_canvas,
                            &telem,
                            true,
                            total_iters,
                            batch_idx,
                            batch_total,
                            run_start,
                            this_seed,
                            "Generating...",
                        );
                    }
                }
            }

            if batch_total > 1 && !cancel.load(Ordering::SeqCst) {
                let ts = Local::now().format("%Y%m%d_%H%M%S_%3f");
                let filename = format!("procgen_batch_{}_{:03}.png", ts, batch_idx);
                let full_path = state_cl.output_dir.join(&filename);
                let save_canvas = Arc::clone(&active_canvas);

                if let Ok(Ok((w, h))) = tokio::task::spawn_blocking(move || {
                    save_canvas.export_png_streaming(&full_path)
                })
                .await
                {
                    state_cl.logger.log(
                        "BATCH_SAVED",
                        &format!("Saved batch file '{}' ({}x{})", filename, w, h),
                    );
                    broadcast_event(
                        &state_cl.tx_events,
                        &ServerEvent::Saved {
                            filename,
                            width: w,
                            height: h,
                        },
                    );
                }
            }
        }

        let final_canvas = Arc::clone(&*state_cl.canvas.read());
        let final_bounds = final_canvas.bounds();
        let was_cancelled = cancel.load(Ordering::SeqCst);
        broadcast_event(
            &state_cl.tx_events,
            &ServerEvent::Progress {
                running: false,
                completed_iters: if was_cancelled { 0 } else { params.total_iterations },
                total_iters: params.total_iterations,
                batch_current: batch_total,
                batch_total,
                iters_per_sec: 0,
                bounds: final_bounds.into(),
                heads: vec![],
                tile_count: final_canvas.tile_count(),
                ram_mb: (final_canvas.estimated_ram_bytes() as f64) / (1024.0 * 1024.0),
                active_seed: last_used_seed,
                status_msg: if was_cancelled {
                    "Cancelled — Partial canvas retained".into()
                } else {
                    "Idle — Ready".into()
                },
            },
        );

        state_cl.running.store(false, Ordering::SeqCst);
    });

    Ok(StatusCode::ACCEPTED)
}

#[allow(clippy::too_many_arguments)]
fn broadcast_progress(
    state: &AppState,
    canvas: &SparseCanvas,
    telem: &RunTelemetry,
    running: bool,
    total_iters: u64,
    batch_current: usize,
    batch_total: usize,
    run_start: Instant,
    active_seed: u64,
    status_msg: &str,
) {
    let done = telem.completed_iterations.load(Ordering::Relaxed);
    let secs = run_start.elapsed().as_secs_f64().max(0.001);
    let ips = ((done as f64) / secs) as u64;
    let heads: Vec<[i64; 2]> = telem
        .active_heads
        .iter()
        .map(|(hx, hy)| [hx.load(Ordering::Relaxed), hy.load(Ordering::Relaxed)])
        .collect();

    broadcast_event(
        &state.tx_events,
        &ServerEvent::Progress {
            running,
            completed_iters: done,
            total_iters,
            batch_current,
            batch_total,
            iters_per_sec: ips,
            bounds: canvas.bounds().into(),
            heads,
            tile_count: canvas.tile_count(),
            ram_mb: (canvas.estimated_ram_bytes() as f64) / (1024.0 * 1024.0),
            active_seed,
            status_msg: status_msg.to_string(),
        },
    );
}

fn broadcast_event(tx: &broadcast::Sender<String>, ev: &ServerEvent) {
    if let Ok(json) = serde_json::to_string(ev) {
        let _ = tx.send(json);
    }
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

fn encode_tile_mip_png(canvas: &SparseCanvas, tx: i32, ty: i32, step: usize) -> Option<(u64, Vec<u8>)> {
    let tile = canvas.tiles.get(&(tx, ty))?;
    let ver = tile.version.load(Ordering::Relaxed);
    let out_dim = (TILE_SIZE as usize) / step;

    let mut out = Vec::with_capacity(8 * 1024);
    {
        let data = tile.data.lock();
        let mut encoder = png::Encoder::new(&mut out, out_dim as u32, out_dim as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().ok()?;

        if step == 1 {
            writer.write_image_data(data.as_slice()).ok()?;
        } else {
            let mut mip = vec![0u8; out_dim * out_dim * 4];
            for y in 0..out_dim {
                let src_y = y * step;
                for x in 0..out_dim {
                    let src_x = x * step;
                    let s_idx = (src_y * (TILE_SIZE as usize) + src_x) * 4;
                    let d_idx = (y * out_dim + x) * 4;
                    mip[d_idx..d_idx + 4].copy_from_slice(&data[s_idx..s_idx + 4]);
                }
            }
            writer.write_image_data(&mip).ok()?;
        }
    }
    Some((ver, out))
}

async fn handle_socket(socket: WebSocket, state: Arc<AppState>) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.tx_events.subscribe();

    let viewport = Arc::new(RwLock::new(ViewportState {
        min_x: -1024.0,
        min_y: -1024.0,
        max_x: 1024.0,
        max_y: 1024.0,
        zoom: 1.0,
    }));

    {
        let canvas = Arc::clone(&*state.canvas.read());
        if let Ok(reset_msg) = serde_json::to_string(&ServerEvent::Reset {
            bg: canvas.bg,
            tile_size: TILE_SIZE,
        }) {
            let _ = sender.send(Message::Text(reset_msg)).await;
        }
    }

    let vp_recv = Arc::clone(&viewport);
    let state_recv = Arc::clone(&state);
    let mut recv_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = receiver.next().await {
            if let Message::Text(txt) = msg {
                if let Ok(parsed) = serde_json::from_str::<WsClientMsg>(&txt) {
                    match parsed {
                        WsClientMsg::Action { action } if action == "cancel" => {
                            state_recv.cancel_flag.read().store(true, Ordering::SeqCst);
                            state_recv.logger.log("GEN_CANCEL_REQ", "Cancellation triggered via WebSocket");
                        }
                        WsClientMsg::Viewport {
                            min_x,
                            min_y,
                            max_x,
                            max_y,
                            zoom,
                        } => {
                            *vp_recv.write() = ViewportState {
                                min_x,
                                min_y,
                                max_x,
                                max_y,
                                zoom,
                            };
                        }
                        _ => {}
                    }
                }
            }
        }
    });

    let state_send = Arc::clone(&state);
    let vp_send = Arc::clone(&viewport);
    let mut send_task = tokio::spawn(async move {
        let mut tile_tick = tokio::time::interval(Duration::from_millis(55));
        let mut sent_versions: HashMap<(i32, i32), (u64, usize)> = HashMap::new();
        let mut last_gen_id = state_send.generation_id.load(Ordering::SeqCst);

        loop {
            tokio::select! {
                ev = rx.recv() => {
                    match ev {
                        Ok(msg) => {
                            if sender.send(Message::Text(msg)).await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = tile_tick.tick() => {
                    let cur_gen = state_send.generation_id.load(Ordering::SeqCst);
                    if cur_gen != last_gen_id {
                        sent_versions.clear();
                        last_gen_id = cur_gen;
                    }

                    let vp = *vp_send.read();
                    let step = if vp.zoom >= 0.45 {
                        1
                    } else if vp.zoom >= 0.20 {
                        2
                    } else if vp.zoom >= 0.08 {
                        4
                    } else {
                        8
                    };

                    let min_tx = (vp.min_x / (TILE_SIZE as f64)).floor() as i32 - 1;
                    let max_tx = (vp.max_x / (TILE_SIZE as f64)).ceil() as i32 + 1;
                    let min_ty = (vp.min_y / (TILE_SIZE as f64)).floor() as i32 - 1;
                    let max_ty = (vp.max_y / (TILE_SIZE as f64)).ceil() as i32 + 1;

                    let canvas = Arc::clone(&*state_send.canvas.read());
                    let mut candidates: Vec<(i32, i32)> = Vec::new();

                    for entry in canvas.tiles.iter() {
                        let (tx, ty) = *entry.key();
                        if tx >= min_tx && tx <= max_tx && ty >= min_ty && ty <= max_ty {
                            let ver = entry.value().version.load(Ordering::Relaxed);
                            if sent_versions.get(&(tx, ty)) != Some(&(ver, step)) {
                                candidates.push((tx, ty));
                            }
                        }
                    }

                    if candidates.is_empty() {
                        continue;
                    }

                    let cap = if state_send.running.load(Ordering::Relaxed) { 40 } else { 180 };
                    candidates.truncate(cap);

                    let encoded = tokio::task::spawn_blocking(move || {
                        let mut out = Vec::with_capacity(candidates.len());
                        for (tx, ty) in candidates {
                            if let Some((ver, bytes)) = encode_tile_mip_png(&canvas, tx, ty, step) {
                                out.push((tx, ty, ver, step, B64.encode(&bytes)));
                            }
                        }
                        out
                    })
                    .await
                    .unwrap_or_default();

                    for (tx, ty, ver, st, png_b64) in encoded {
                        sent_versions.insert((tx, ty), (ver, st));
                        let payload = serde_json::json!({
                            "type": "tile_update",
                            "tx": tx,
                            "ty": ty,
                            "png_b64": png_b64
                        })
                        .to_string();
                        if sender.send(Message::Text(payload)).await.is_err() {
                            return;
                        }
                    }
                }
            }
        }
    });

    tokio::select! {
        _ = (&mut send_task) => recv_task.abort(),
        _ = (&mut recv_task) => send_task.abort(),
    }
}
