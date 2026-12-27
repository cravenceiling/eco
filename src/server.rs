use std::net::SocketAddr;
use std::ops::Range;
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
use transcribe_cpp::{Model, RunOptions, Session};

use crate::config::{Config, tilde};
use crate::network::{HomeNetwork, Verdict};

const MAX_UPLOAD_BYTES: usize = 50 * 1024 * 1024;
// The upload cap limits compressed bytes; this limits decoded PCM (64 KB/s).
const MAX_AUDIO_SECONDS: usize = 15 * 60;
// Checking the router can run subprocesses, so one answer serves a burst of connections.
const ROUTER_CHECK_TTL: Duration = Duration::from_secs(5);
const ROUTER_CHECK_TIMEOUT: Duration = Duration::from_secs(2);
const SAMPLE_RATE: usize = 16_000;
// Parakeet without a VAD head runs offline audio as one pass with full attention, so encoder
// time grows with the square of the length. Longer audio is transcribed in pieces of at most
// this length; shorter audio goes to the model untouched.
const PIECE_SECONDS: usize = 60;
// A cut lands in the middle of the quietest stretch of this length. Energy is summed per hop.
const CUT_WINDOW_MS: usize = 300;
const HOP_MS: usize = 10;
const HOP: usize = SAMPLE_RATE * HOP_MS / 1000;
// In fast speech with no pause to cut at, a piece can start mid-word and the decoder can stay
// on blanks for tens of seconds, or for the whole piece. A piece whose first word comes later
// than this after its first sound is decoded again joined to the piece before it, so the
// decoder crosses the cut already running.
const LATE_FIRST_WORD_MS: i64 = 3000;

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
    let state = Arc::new(AppState {
        token: config.token,
        model_id: config.model.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
        ffmpeg,
        session: Mutex::new(model.session().map_err(|e| e.to_string())?),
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
        axum::serve(Gate { listener, home, last_router_check: None }, app).await.map_err(|e| e.to_string())
    })
}

/// Drops connections the home-network check refuses, before any HTTP is read.
struct Gate {
    listener: TcpListener,
    home: Option<HomeNetwork>,
    last_router_check: Option<(Instant, bool)>,
}

impl Gate {
    async fn is_home(&mut self, home: HomeNetwork) -> bool {
        if let Some((at, result)) = self.last_router_check
            && at.elapsed() < ROUTER_CHECK_TTL
        {
            return result;
        }
        let lookup = tokio::task::spawn_blocking(move || home.is_current());
        let result = matches!(tokio::time::timeout(ROUTER_CHECK_TIMEOUT, lookup).await, Ok(Ok(true)));
        self.last_router_check = Some((Instant::now(), result));
        result
    }
}

impl axum::serve::Listener for Gate {
    type Io = TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (TcpStream, SocketAddr) {
        loop {
            let (stream, peer) = axum::serve::Listener::accept(&mut self.listener).await;
            let Some(home) = self.home else { return (stream, peer) };
            let Ok(local) = stream.local_addr() else { continue };
            let allowed = match home.judge(peer.ip(), local.ip()) {
                Verdict::Allow => true,
                Verdict::AllowIfHome => self.is_home(home).await,
                Verdict::Refuse => false,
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
        let run = tokio::task::spawn_blocking(move || {
            let mut session = state.session.lock().unwrap_or_else(PoisonError::into_inner);
            transcribe_pieces(&mut session, &pcm)
        });
        match run.await {
            Ok(Ok(result)) => result,
            Ok(Err(e)) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Transcription failed: {e}")),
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

/// Transcribes `pcm` piece by piece and joins the texts. When a late piece can't be joined to
/// the one before it within two pieces' length, the whole clip is transcribed in one pass.
fn transcribe_pieces(session: &mut Session, pcm: &[f32]) -> Result<(String, Option<String>), transcribe_cpp::Error> {
    let options = RunOptions::default();
    let energy: Vec<f32> = pcm.chunks(HOP).map(|hop| hop.iter().map(|x| x * x).sum()).collect();
    // A hop this loud counts as sound. Silence, which rightly yields no words, sits far below a
    // tenth of the median hop of any clip that holds speech.
    let mut sorted = energy.clone();
    let floor = *sorted.select_nth_unstable_by(energy.len() / 2, f32::total_cmp).1 / 10.0;
    // (first sample, text) of each decoded span.
    let mut spans: Vec<(usize, String)> = Vec::new();
    let mut language = None;
    for piece in pieces(&energy, pcm.len()) {
        let transcript = session.run(&pcm[piece.clone()], &options)?;
        language = language.or(transcript.language);
        let hops = piece.start / HOP..piece.end.div_ceil(HOP);
        let sound_ms = energy[hops].iter().position(|&e| e >= floor).map(|hop| (hop * HOP_MS) as i64);
        let late = match (sound_ms, transcript.words.first()) {
            (None, _) => false,
            (Some(sound_ms), Some(word)) => word.t0_ms > sound_ms + LATE_FIRST_WORD_MS,
            (Some(_), None) => transcript.text.trim().is_empty(),
        };
        match spans.last_mut() {
            Some((start, text)) if late => {
                if piece.end - *start > 2 * PIECE_SECONDS * SAMPLE_RATE {
                    let whole = session.run(pcm, &options)?;
                    return Ok((whole.text.trim().to_owned(), whole.language));
                }
                *text = session.run(&pcm[*start..piece.end], &options)?.text.trim().to_owned();
            }
            _ => spans.push((piece.start, transcript.text.trim().to_owned())),
        }
    }
    let texts: Vec<&str> = spans.iter().map(|(_, text)| text.as_str()).filter(|text| !text.is_empty()).collect();
    Ok((texts.join(" "), language))
}

/// Splits audio of `len` samples, given its per-hop `energy`, into pieces of at most
/// `PIECE_SECONDS`. Each cut goes in the quietest `CUT_WINDOW_MS` of the second half of the
/// piece, so it falls in a pause between words wherever the speaker leaves one, and no piece is
/// shorter than half the limit except the last.
fn pieces(energy: &[f32], len: usize) -> Vec<Range<usize>> {
    const MAX: usize = PIECE_SECONDS * SAMPLE_RATE;
    const WINDOW: usize = CUT_WINDOW_MS / HOP_MS;
    let mut out = Vec::new();
    let mut start = 0;
    while len - start > MAX {
        let first = (start + MAX / 2) / HOP;
        let quietest = (first..(start + MAX) / HOP - WINDOW)
            .min_by(|&a, &b| energy[a..a + WINDOW].iter().sum::<f32>().total_cmp(&energy[b..b + WINDOW].iter().sum()))
            .unwrap_or(first);
        let cut = (quietest + WINDOW / 2) * HOP;
        out.push(start..cut);
        start = cut;
    }
    out.push(start..len);
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_long_audio_at_the_quietest_point_in_each_second_half() {
        let seconds = |s: f64| (s * SAMPLE_RATE as f64) as usize;
        // 130 s of loud signal with a soft dip at 40 s, a silent gap at 50 s and one at 95 s.
        // The dip at 20 s is quieter still but lies in the first half of the first piece.
        let mut pcm = vec![0.5f32; seconds(130.0)];
        pcm[seconds(20.0)..seconds(20.3)].fill(0.0);
        pcm[seconds(40.0)..seconds(40.3)].fill(0.1);
        pcm[seconds(50.0)..seconds(50.3)].fill(0.0);
        pcm[seconds(95.0)..seconds(95.3)].fill(0.0);
        let energy: Vec<f32> = pcm.chunks(HOP).map(|hop| hop.iter().map(|x| x * x).sum()).collect();
        assert_eq!(
            pieces(&energy, pcm.len()),
            [0..seconds(50.15), seconds(50.15)..seconds(95.15), seconds(95.15)..seconds(130.0)]
        );

        // A minute or less is one piece, whatever it holds.
        let minute = 0..seconds(60.0);
        assert_eq!(pieces(&energy[..minute.end / HOP], minute.end), [minute]);
    }
}
