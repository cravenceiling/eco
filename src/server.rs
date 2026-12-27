use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Command;
use tokio::sync::watch;
use tokio::task::JoinSet;
use transcribe_cpp::{CancelToken, Model, RunOptions, Session, SessionOptions};

use crate::config::{Config, tilde};
use crate::network::{HomeNetwork, Verdict};

const MAX_UPLOAD_BYTES: usize = 50 * 1024 * 1024;
// The upload cap limits compressed bytes; this limits decoded PCM (64 KB/s).
const MAX_AUDIO_SECONDS: usize = 15 * 60;
// Checking the router can run subprocesses, so one answer serves a burst of connections.
const ROUTER_CHECK_TTL: Duration = Duration::from_secs(5);
const ROUTER_CHECK_TIMEOUT: Duration = Duration::from_secs(2);
// Each connection waiting on a router check holds a file descriptor; past this many, new
// ones are dropped at once so a stalled check can't use up the descriptors that
// transcription needs for temp files and ffmpeg pipes.
const MAX_WAITING: usize = 64;
const SAMPLE_RATE: usize = 16_000;

struct AppState {
    token: String,
    model_id: String,
    ffmpeg: PathBuf,
    // A session runs one transcription at a time.
    session: Mutex<Session>,
}

type Shared = Arc<AppState>;

pub fn run(config: Config) -> Result<(), String> {
    env_logger::Builder::new().filter_level(log::LevelFilter::Warn).filter_module("eco", log::LevelFilter::Info).init();
    // The library logs buffer sizes and decoder stats on every run at info/debug;
    // the filter above keeps only its warnings and errors.
    transcribe_cpp::init_logging();

    let home = config.home_network;
    let ffmpeg = config.ffmpeg()?;
    let model = Model::load(&config.model).map_err(|e| format!("Could not load {}: {e}", tilde(&config.model)))?;
    // On a GPU backend the decoder still runs on the CPU as one tiny graph per token, and a
    // thread pool makes every step wait for its slowest thread. The CPU backend keeps the pool
    // because its encoder runs on those threads.
    let session = if model.backend().eq_ignore_ascii_case("cpu") {
        model.session()
    } else {
        model.session_with(&SessionOptions { n_threads: 1, ..Default::default() })
    };
    let state = Arc::new(AppState {
        token: config.token,
        model_id: config.model.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
        ffmpeg,
        session: Mutex::new(session.map_err(|e| e.to_string())?),
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/audio/transcriptions", post(transcribe))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(state.clone());

    let runtime = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        let listener = TcpListener::bind(config.listen)
            .await
            .map_err(|e| format!("Could not listen on {}: {e}", config.listen))?;
        match home {
            Some(_) => log::info!("serving {} on http://{} (home network only)", state.model_id, config.listen),
            None => log::warn!("serving {} on http://{} on every network", state.model_id, config.listen),
        }
        axum::serve(Gate { listener, home, router_check: None, waiting: JoinSet::new() }, app)
            .await
            .map_err(|e| e.to_string())
    })
}

/// A router check's answer once it is done: (when it finished, is home).
type RouterCheck = watch::Receiver<Option<(Instant, bool)>>;

/// Drops connections the home-network check refuses, before any HTTP is read.
struct Gate {
    listener: TcpListener,
    home: Option<HomeNetwork>,
    /// The latest router check.
    router_check: Option<RouterCheck>,
    /// LAN connections waiting on a router check, so a slow check holds up only them.
    waiting: JoinSet<(TcpStream, SocketAddr, bool)>,
}

impl Gate {
    /// The router check to go by: the latest one if fresh or still running, else a new one.
    fn router_check(&mut self, home: HomeNetwork) -> RouterCheck {
        if let Some(result) = &self.router_check {
            let current = match *result.borrow() {
                Some((finished, _)) => finished.elapsed() < ROUTER_CHECK_TTL,
                // Never a second check while one runs: a hung arp would leave a blocking-pool
                // thread behind each time, and transcription shares that pool.
                None => true,
            };
            if current {
                return result.clone();
            }
        }
        let (tx, rx) = watch::channel(None);
        tokio::task::spawn_blocking(move || {
            let is_home = home.is_current();
            let _ = tx.send(Some((Instant::now(), is_home)));
        });
        self.router_check = Some(rx.clone());
        rx
    }
}

impl axum::serve::Listener for Gate {
    type Io = TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (TcpStream, SocketAddr) {
        loop {
            let (stream, peer, allowed) = tokio::select! {
                (stream, peer) = axum::serve::Listener::accept(&mut self.listener) => {
                    let Some(home) = self.home else { return (stream, peer) };
                    let Ok(local) = stream.local_addr() else { continue };
                    let allowed = match home.judge(peer.ip(), local.ip()) {
                        Verdict::Allow => true,
                        Verdict::Refuse => false,
                        Verdict::AllowIfHome => {
                            let mut check = self.router_check(home);
                            let known = *check.borrow();
                            match known {
                                Some((_, is_home)) => is_home,
                                None if self.waiting.len() >= MAX_WAITING => {
                                    log::warn!("{peer} refused: {MAX_WAITING} connections already wait on the router check");
                                    continue;
                                }
                                None => {
                                    // A timeout refuses only this connection; the check runs on,
                                    // and its real answer is the one cached for the next.
                                    self.waiting.spawn(async move {
                                        let answer =
                                            tokio::time::timeout(ROUTER_CHECK_TIMEOUT, check.wait_for(Option::is_some)).await;
                                        let is_home = matches!(answer, Ok(Ok(r)) if matches!(*r, Some((_, true))));
                                        (stream, peer, is_home)
                                    });
                                    continue;
                                }
                            }
                        }
                    };
                    (stream, peer, allowed)
                }
                Some(Ok(waited)) = self.waiting.join_next() => waited,
            };
            if allowed {
                return (stream, peer);
            }
            log::info!("{peer} refused: not on the home network");
        }
    }

    fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }
}

fn api_error(status: StatusCode, message: impl Into<String>) -> Response {
    let body = json!({ "error": { "message": message.into(), "type": "invalid_request_error" } });
    (status, Json(body)).into_response()
}

fn token_matches(state: &AppState, headers: &HeaderMap) -> bool {
    let given = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).unwrap_or("");
    let given = given.strip_prefix("Bearer ").unwrap_or("").as_bytes();
    let expected = state.token.as_bytes();
    // Constant-time so response timing doesn't reveal how much of the key matched.
    given.len() == expected.len() && given.iter().zip(expected).fold(0, |acc, (a, b)| acc | (a ^ b)) == 0
}

fn unauthorized() -> Response {
    api_error(StatusCode::UNAUTHORIZED, "Missing or wrong API key.")
}

async fn health(State(state): State<Shared>) -> Response {
    Json(json!({ "ok": true, "model": state.model_id })).into_response()
}

async fn models(State(state): State<Shared>, headers: HeaderMap) -> Response {
    if !token_matches(&state, &headers) {
        return unauthorized();
    }
    Json(json!({ "object": "list", "data": [{ "id": state.model_id, "object": "model", "owned_by": "local" }] }))
        .into_response()
}

async fn transcribe(State(state): State<Shared>, headers: HeaderMap, mut multipart: Multipart) -> Response {
    if !token_matches(&state, &headers) {
        return unauthorized();
    }
    let mut audio = None;
    let mut response_format = String::from("json");
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(e) => return api_error(e.status(), e.body_text()),
        };
        let name = field.name().unwrap_or("").to_owned();
        let bytes = match field.bytes().await {
            Ok(bytes) => bytes,
            Err(e) => return api_error(e.status(), e.body_text()),
        };
        match name.as_str() {
            "file" => audio = Some(bytes),
            "response_format" => response_format = String::from_utf8_lossy(&bytes).into_owned(),
            _ => {}
        }
    }
    let Some(audio) = audio else {
        return api_error(StatusCode::BAD_REQUEST, r#"Multipart field "file" is required."#);
    };

    let started = Instant::now();
    let pcm = match decode_to_pcm(&state.ffmpeg, &audio).await {
        Ok(pcm) => pcm,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("Could not decode audio: {e}")),
    };
    let duration = pcm.len() as f64 / SAMPLE_RATE as f64;
    let (text, language) = if pcm.is_empty() {
        (String::new(), None)
    } else {
        // axum drops this future when the client disconnects, but the blocking task
        // still waits for the session and runs the clip. The token is per request so
        // a drop can only stop its own run, never another one. Parakeet models without a
        // VAD head check it only when a run starts, so a run in progress goes to the end.
        let token = CancelToken::new();
        let _cancel_on_drop = CancelOnDrop(token.clone());
        let run = tokio::task::spawn_blocking(move || {
            let mut session = state.session.lock().unwrap_or_else(PoisonError::into_inner);
            if token.is_cancelled() {
                log::info!("client left while queued; skipped {duration:.1}s of audio");
                return None;
            }
            let run_started = Instant::now();
            session.set_cancel_token(&token);
            let result = session.run(&pcm, &RunOptions::default());
            session.clear_cancel_token();
            if let Err(transcribe_cpp::Error::Aborted { .. }) = result {
                log::info!(
                    "client left; stopped {duration:.1}s of audio after {:.2}s",
                    run_started.elapsed().as_secs_f64()
                );
            }
            Some(result.map(|t| (t.text.trim().to_owned(), t.language)))
        });
        // None only comes back after the client left, and then nothing awaits it.
        match run.await {
            Ok(None) => return StatusCode::REQUEST_TIMEOUT.into_response(),
            Ok(Some(Ok(result))) => result,
            Ok(Some(Err(e))) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Transcription failed: {e}"));
            }
            Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Transcription crashed: {e}")),
        }
    };
    log::info!("transcribed {duration:.1}s of audio in {:.2}s", started.elapsed().as_secs_f64());

    match response_format.as_str() {
        "text" => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response(),
        "verbose_json" => {
            Json(json!({ "task": "transcribe", "language": language, "duration": duration, "text": text }))
                .into_response()
        }
        _ => Json(json!({ "text": text })).into_response(),
    }
}

/// Cancels a request's transcription when the handler future is dropped. After the
/// run returns the session no longer holds the token, so a late cancel is a no-op.
struct CancelOnDrop(CancelToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Decodes any container ffmpeg understands into 16 kHz mono f32 PCM, up to
/// `MAX_AUDIO_SECONDS`.
async fn decode_to_pcm(ffmpeg: &Path, audio: &[u8]) -> Result<Vec<f32>, String> {
    // A file, not stdin: MP4/M4A as Android records it keeps its index at the
    // end, which ffmpeg can't seek back to in a pipe, and then it exits 0 with
    // no audio.
    let input = tempfile::NamedTempFile::new().map_err(|e| format!("could not create a temp file: {e}"))?;
    tokio::fs::write(input.path(), audio).await.map_err(|e| format!("could not write a temp file: {e}"))?;
    let output = Command::new(ffmpeg)
        .args(["-v", "error", "-xerror", "-i"])
        .arg(input.path())
        .args([
            "-t",
            &MAX_AUDIO_SECONDS.to_string(),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|e| format!("could not start ffmpeg: {e}"))?;
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    if !output.status.success() || (output.stdout.is_empty() && !stderr.is_empty()) {
        return Err(if stderr.is_empty() { "ffmpeg could not decode the audio".into() } else { stderr });
    }
    if output.stdout.len() >= MAX_AUDIO_SECONDS * SAMPLE_RATE * size_of::<f32>() {
        log::warn!("audio longer than {} minutes was cut off", MAX_AUDIO_SECONDS / 60);
    }
    let (samples, _) = output.stdout.as_chunks::<4>();
    Ok(samples.iter().map(|b| f32::from_le_bytes(*b)).collect())
}
