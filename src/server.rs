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
use tokio::sync::watch;
use tokio::task::JoinSet;
use transcribe_cpp::{CancelToken, Model, RunOptions, Session, SessionOptions, Transcript};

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
// Parakeet without a VAD head runs offline audio as one pass with full attention, so encoder
// time grows with the square of the length. Audio longer than CHUNK_ABOVE_SECONDS is
// transcribed in pieces of at most PIECE_SECONDS; shorter audio goes to the model untouched.
// Under five minutes, pieces saved at most 3 s in testing, less than a stall's fallback costs.
const CHUNK_ABOVE_SECONDS: usize = 300;
const PIECE_SECONDS: usize = 120;
// A cut lands in the middle of the quietest stretch of this length. Energy is summed per hop.
const CUT_WINDOW_MS: usize = 300;
const HOP_MS: usize = 10;
const HOP: usize = SAMPLE_RATE * HOP_MS / 1000;
// A hop counts as sound when it is louder than the floor and within the range of the clip's
// loud hops (its 99th percentile). The floor keeps digital silence and a quiet room from
// counting as sound; the range does the same for room noise under louder speech.
const SOUND_FLOOR_DBFS: f32 = -50.0;
const SOUND_RANGE_DB: f32 = 20.0;
// In fast speech with no pause to cut at, a piece can start mid-word and the decoder can stay
// on blanks for tens of seconds, and a piece can skip seconds of speech in its middle. A run
// that passes more than this much sound without a word has stalled.
const STALL_SOUND_MS: usize = 3000;
// A cut with no sound for this many hops before or after it sits in a pause, where a new
// sentence may well start.
const PAUSE_HOPS: usize = 50;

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
        // a drop can only stop its own runs, never another one. Parakeet models without a
        // VAD head check it only when a run starts, so a run in progress goes to the end
        // and a long clip stops at the next piece.
        let token = CancelToken::new();
        let _cancel_on_drop = CancelOnDrop(token.clone());
        let run = tokio::task::spawn_blocking(move || {
            let run_started = Instant::now();
            let mut runs = 0;
            // Locked per run, so short requests can go between the pieces of a long one.
            let result = transcribe_pieces(&pcm, |audio| {
                let mut session = state.session.lock().unwrap_or_else(PoisonError::into_inner);
                if token.is_cancelled() {
                    return Err(transcribe_cpp::Error::Aborted { message: "client left".into(), partial: None });
                }
                runs += 1;
                session.set_cancel_token(&token);
                let result = session.run(audio, &RunOptions::default());
                session.clear_cancel_token();
                result
            });
            if let Err(transcribe_cpp::Error::Aborted { .. }) = result {
                log::info!(
                    "client left; stopped {duration:.1}s of audio after {runs} runs in {:.2}s",
                    run_started.elapsed().as_secs_f64()
                );
            }
            result
        });
        // An abort only comes back after the client left, and then nothing awaits it.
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

/// Cancels a request's transcription when the handler future is dropped. After the
/// last run returns the session no longer holds the token, so a late cancel is a no-op.
struct CancelOnDrop(CancelToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Transcribes `pcm` with `run`, in pieces when it is long, and joins the texts. A piece the
/// decoder stalls on is decoded again joined to the span before it. When there is no span
/// before it, the join would be longer than two pieces or half the clip, or the join stalls
/// too, the whole clip is decoded in one pass.
fn transcribe_pieces(
    pcm: &[f32],
    mut run: impl FnMut(&[f32]) -> Result<Transcript, transcribe_cpp::Error>,
) -> Result<(String, Option<String>), transcribe_cpp::Error> {
    if pcm.len() <= CHUNK_ABOVE_SECONDS * SAMPLE_RATE {
        let transcript = run(pcm)?;
        return Ok((transcript.text.trim().to_owned(), transcript.language));
    }
    let energy: Vec<f32> = pcm.chunks(HOP).map(|hop| hop.iter().map(|x| x * x).sum()).collect();
    let sound = sound_hops(&energy);
    // (first sample, text) of each decoded span.
    let mut spans: Vec<(usize, String)> = Vec::new();
    let mut language = None;
    for piece in pieces(&energy, pcm.len()) {
        let transcript = run(&pcm[piece.clone()])?;
        language = language.or_else(|| transcript.language.clone());
        if !stalled(&sound, piece.clone(), &transcript) {
            spans.push((piece.start, transcript.text.trim().to_owned()));
            continue;
        }
        // A join over half the clip costs about as much as the pass over all of it.
        if let Some((start, text)) = spans.last_mut()
            && piece.end - *start <= (2 * PIECE_SECONDS * SAMPLE_RATE).min(pcm.len() / 2)
        {
            let joined = run(&pcm[*start..piece.end])?;
            if !stalled(&sound, *start..piece.end, &joined) {
                *text = joined.text.trim().to_owned();
                continue;
            }
        }
        let whole = run(pcm)?;
        return Ok((whole.text.trim().to_owned(), whole.language));
    }
    Ok((join_spans(&spans, &sound), language))
}

/// Joins span texts with a space. A cut inside a sentence makes the text after it start with a
/// capital; when the text before the cut doesn't end a sentence and the cut isn't in a pause,
/// a first word of one capital and then only lowercase letters is lowercased ("I" and "I'm"
/// keep theirs).
fn join_spans(spans: &[(usize, String)], sound: &[bool]) -> String {
    let mut out = String::new();
    for (start, text) in spans.iter().filter(|(_, text)| !text.is_empty()) {
        let hop = start / HOP;
        let before = &sound[hop.saturating_sub(PAUSE_HOPS)..hop.min(sound.len())];
        let after = &sound[hop.min(sound.len())..(hop + PAUSE_HOPS).min(sound.len())];
        let in_pause = !before.contains(&true) || !after.contains(&true);
        let word = text.split(|c: char| !c.is_alphanumeric() && c != '\'').next().unwrap_or("");
        let mid_sentence = !out.is_empty() && !out.ends_with(['.', '?', '!']) && !in_pause;
        let mut letters = word.chars();
        let capitalised = letters.next().is_some_and(char::is_uppercase)
            && !letters.as_str().is_empty()
            && letters.all(char::is_lowercase);
        if !out.is_empty() {
            out.push(' ');
        }
        let mut chars = text.chars();
        if mid_sentence
            && capitalised
            && let Some(first) = chars.next()
        {
            out.extend(first.to_lowercase());
            out.push_str(chars.as_str());
        } else {
            out.push_str(text);
        }
    }
    out
}

/// Marks each hop of `energy` that counts as sound.
fn sound_hops(energy: &[f32]) -> Vec<bool> {
    let mut sorted = energy.to_vec();
    let loud = *sorted.select_nth_unstable_by(energy.len() * 99 / 100, f32::total_cmp).1;
    let floor = HOP as f32 * 10f32.powf(SOUND_FLOOR_DBFS / 10.0);
    let threshold = floor.max(loud * 10f32.powf(-SOUND_RANGE_DB / 10.0));
    energy.iter().map(|&e| e > threshold).collect()
}

/// Whether a run over the samples `span` passed more than `STALL_SOUND_MS` of sound without a
/// word: before its first word, between two words or after its last. Text without word times
/// can't be judged and counts as fine.
fn stalled(sound: &[bool], span: Range<usize>, transcript: &Transcript) -> bool {
    if transcript.words.is_empty() && !transcript.text.trim().is_empty() {
        return false;
    }
    let hop = |ms: i64| (span.start + ms.max(0) as usize * SAMPLE_RATE / 1000).min(span.end) / HOP;
    let starts = transcript.words.iter().map(|word| hop(word.t0_ms)).chain([span.end / HOP]);
    let ends = [span.start / HOP].into_iter().chain(transcript.words.iter().map(|word| hop(word.t1_ms)));
    ends.zip(starts).any(|(from, to)| sound[from.min(to)..to].iter().filter(|&&s| s).count() * HOP_MS > STALL_SOUND_MS)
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
    use transcribe_cpp::Word;

    fn seconds(s: f64) -> usize {
        (s * SAMPLE_RATE as f64) as usize
    }

    fn energy(pcm: &[f32]) -> Vec<f32> {
        pcm.chunks(HOP).map(|hop| hop.iter().map(|x| x * x).sum()).collect()
    }

    fn word(t0: f64, t1: f64) -> Word {
        Word { t0_ms: (t0 * 1000.0) as i64, t1_ms: (t1 * 1000.0) as i64, text: "word".into(), ..Default::default() }
    }

    fn transcript(text: &str, words: Vec<Word>) -> Transcript {
        Transcript { text: text.into(), words, ..Default::default() }
    }

    #[test]
    fn silence_and_quiet_rooms_are_not_sound() {
        let zeros = vec![0.0f32; seconds(10.0)];
        assert!(!sound_hops(&energy(&zeros)).contains(&true));

        // -60 dBFS everywhere sits under the -50 dBFS floor.
        let hum = vec![0.001f32; seconds(10.0)];
        assert!(!sound_hops(&energy(&hum)).contains(&true));

        // A room at -40 dBFS clears the floor but sits 30 dB under speech at -10 dBFS.
        let mut room = vec![0.01f32; seconds(10.0)];
        room[seconds(2.0)..seconds(4.0)].fill(0.3);
        let sound = sound_hops(&energy(&room));
        assert_eq!(sound.iter().filter(|&&s| s).count(), 200);
        assert!(sound[200..400].iter().all(|&s| s));
    }

    #[test]
    fn a_run_stalls_when_it_passes_three_seconds_of_sound_without_a_word() {
        let loud = vec![true; 2000];
        let quiet = vec![false; 2000];
        let span = 0..seconds(20.0);
        let every_two_seconds = (0..10).map(|i| word(2.0 * i as f64, 2.0 * i as f64 + 0.5)).collect();
        assert!(!stalled(&loud, span.clone(), &transcript("ok", every_two_seconds)));
        // 9.5 s of sound between two words.
        assert!(stalled(&loud, span.clone(), &transcript("ok", vec![word(0.0, 0.5), word(10.0, 19.5)])));
        // 4 s of sound before the first word, or after the last.
        assert!(stalled(&loud, span.clone(), &transcript("ok", vec![word(4.0, 20.0)])));
        assert!(stalled(&loud, span.clone(), &transcript("ok", vec![word(0.0, 16.0)])));
        assert!(stalled(&loud, span.clone(), &transcript("", vec![])));
        // Silence yields no words and is no stall; text without word times can't be judged.
        assert!(!stalled(&quiet, span.clone(), &transcript("", vec![])));
        assert!(!stalled(&loud, span, &transcript("ok", vec![])));
    }

    #[test]
    fn a_cut_inside_a_sentence_loses_its_capital() {
        let sound = vec![true; 2000];
        let join = |texts: [&str; 2], sound: &[bool]| {
            join_spans(&[(0, texts[0].to_owned()), (seconds(10.0), texts[1].to_owned())], sound)
        };
        assert_eq!(join(["We drove to the", "Market at noon."], &sound), "We drove to the market at noon.");
        assert_eq!(join(["We drove home.", "Then we ate."], &sound), "We drove home. Then we ate.");
        assert_eq!(join(["We drove to the", "I think."], &sound), "We drove to the I think.");
        assert_eq!(join(["We drove to the", "NASA site."], &sound), "We drove to the NASA site.");
        assert_eq!(join(["We drove to the", ""], &sound), "We drove to the");
        // A cut in a pause may well start a new sentence.
        let mut paused = sound.clone();
        paused[1000..1050].fill(false);
        assert_eq!(join(["We drove to the", "Market at noon."], &paused), "We drove to the Market at noon.");
    }

    #[test]
    fn cuts_long_audio_at_the_quietest_point_in_each_second_half() {
        // 260 s of loud signal with a soft dip at 80 s, a silent gap at 100 s and one at 190 s.
        // The dip at 40 s is quieter still but lies in the first half of the first piece.
        let mut pcm = vec![0.5f32; seconds(260.0)];
        pcm[seconds(40.0)..seconds(40.3)].fill(0.0);
        pcm[seconds(80.0)..seconds(80.3)].fill(0.1);
        pcm[seconds(100.0)..seconds(100.3)].fill(0.0);
        pcm[seconds(190.0)..seconds(190.3)].fill(0.0);
        let energy = energy(&pcm);
        assert_eq!(
            pieces(&energy, pcm.len()),
            [0..seconds(100.15), seconds(100.15)..seconds(190.15), seconds(190.15)..seconds(260.0)]
        );

        // Two minutes or less is one piece, whatever it holds.
        let two_minutes = 0..seconds(120.0);
        assert_eq!(pieces(&energy[..two_minutes.end / HOP], two_minutes.end), [two_minutes]);
    }

    /// Runs `transcribe_pieces` with a decoder that writes one word per second of loud audio,
    /// except in seconds `deaf` says it misses given the run's span in seconds. Returns the
    /// text and the span of every run, in whole seconds; a run's text is its span.
    fn transcribe_fake(pcm: &[f32], deaf: impl Fn(Range<usize>, usize) -> bool) -> (String, Vec<Range<usize>>) {
        let mut runs = Vec::new();
        let (text, _) = transcribe_pieces(pcm, |audio| {
            let start = (audio.as_ptr() as usize - pcm.as_ptr() as usize) / size_of::<f32>();
            let span = start / SAMPLE_RATE..(start + audio.len()).div_ceil(SAMPLE_RATE);
            runs.push(span.clone());
            let words = (span.clone())
                .filter(|&s| s * SAMPLE_RATE + SAMPLE_RATE / 2 < pcm.len())
                .filter(|&s| pcm[s * SAMPLE_RATE + SAMPLE_RATE / 2].abs() > 0.1 && !deaf(span.clone(), s))
                .map(|s| word((s - span.start) as f64, (s - span.start) as f64 + 0.5))
                .collect();
            Ok(transcript(&format!("{}-{}", span.start, span.end), words))
        })
        .unwrap();
        (text, runs)
    }

    #[test]
    fn five_minutes_or_less_is_one_run() {
        let pcm = vec![0.3f32; seconds(300.0)];
        let (text, runs) = transcribe_fake(&pcm, |_, _| false);
        assert_eq!(text, "0-300");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0], 0..300);
    }

    #[test]
    fn silence_and_a_quiet_room_never_trigger_a_second_run() {
        // 15 minutes of digital silence.
        let zeros = vec![0.0f32; seconds(900.0)];
        let (_, runs) = transcribe_fake(&zeros, |_, _| false);
        assert_eq!(runs.len(), 14);
        assert!(runs.windows(2).all(|w| w[0].end - 1 <= w[1].start && w[1].start < w[0].end));

        // 15 minutes that are 80% a room at -40 dBFS, with 15 s of speech every 75 s.
        let mut room = vec![0.01f32; seconds(900.0)];
        for k in 0..12 {
            room[seconds(75.0 * k as f64)..seconds(75.0 * k as f64 + 15.0)].fill(0.3);
        }
        let (_, runs) = transcribe_fake(&room, |_, _| false);
        assert_eq!(runs.len(), 13);
        assert!(runs.windows(2).all(|w| w[0].end - 1 <= w[1].start && w[1].start < w[0].end));
    }

    #[test]
    fn a_run_that_fails_stops_the_pieces_after_it() {
        // The request handler fails a run this way once its client has left.
        let mut runs = 0;
        let result = transcribe_pieces(&loud(500.0), |_| {
            runs += 1;
            Err(transcribe_cpp::Error::Aborted { message: "client left".into(), partial: None })
        });
        assert!(matches!(result, Err(transcribe_cpp::Error::Aborted { .. })));
        assert_eq!(runs, 1);
    }

    /// Loud audio of `len` seconds cut at 100.15 s, 210.15 s, 320.15 s and 430.15 s.
    fn loud(len: f64) -> Vec<f32> {
        let mut pcm = vec![0.3f32; seconds(len)];
        for gap in [100.0, 210.0, 320.0, 430.0].into_iter().filter(|&gap| gap < len) {
            pcm[seconds(gap)..seconds(gap + 0.3)].fill(0.0);
        }
        pcm
    }

    #[test]
    fn a_stalled_piece_is_decoded_again_joined_to_the_one_before() {
        // Started mid-word at 210 s, the decoder misses 212 s to 218 s.
        let (text, runs) = transcribe_fake(&loud(500.0), |run, s| run.start == 210 && (212..218).contains(&s));
        assert_eq!(text, "0-101 100-321 320-431 430-500");
        assert_eq!(runs, [0..101, 100..211, 210..321, 100..321, 320..431, 430..500]);
    }

    #[test]
    fn a_stall_a_join_cannot_fix_falls_back_to_one_pass_over_the_clip() {
        // Only a pass from the start of the clip hears 212 s to 218 s.
        let deaf_unless_whole = |run: Range<usize>, s| run != (0..500) && (212..218).contains(&s);
        let (text, runs) = transcribe_fake(&loud(500.0), deaf_unless_whole);
        assert_eq!(text, "0-500");
        assert_eq!(runs, [0..101, 100..211, 210..321, 100..321, 0..500]);

        // A stall in the first piece has no piece before it to join.
        let (text, runs) = transcribe_fake(&loud(500.0), |run, s| run == (0..101) && (50..56).contains(&s));
        assert_eq!(text, "0-500");
        assert_eq!(runs, [0..101, 0..500]);

        // In 400 s, a join from 100 s to 321 s would cover over half the clip.
        let (text, runs) = transcribe_fake(&loud(400.0), |run, s| run.start == 210 && (212..218).contains(&s));
        assert_eq!(text, "0-400");
        assert_eq!(runs, [0..101, 100..211, 210..321, 0..400]);

        // A second stall right after a join would make a join longer than two pieces.
        let deaf = |run: Range<usize>, s| {
            (run.start == 100 && (102..108).contains(&s)) || (run.start == 210 && (212..218).contains(&s))
        };
        let (text, runs) = transcribe_fake(&loud(500.0), deaf);
        assert_eq!(text, "0-500");
        assert_eq!(runs, [0..101, 100..211, 0..211, 210..321, 0..500]);
    }
}
