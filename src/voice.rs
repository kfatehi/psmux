// Push-to-talk. Hold a key, speak, release; the words appear in the pane you were in.
//
// This side owns the microphone, the key, and the cursor. It does not know what a recogniser is:
// it opens a socket to the voice daemon, streams raw audio while the key is down, and reads back
// text. The credentials, the vendor, and the vocabulary all live on the daemon, which is what lets
// a session on a remote host be dictated to from the machine you are sitting at.
//
// Why here and not in an external tool: a Windows console app sees key *release*
// (`KeyEventKind::Release`), which no POSIX terminal does — so hold-to-talk is only implementable
// where the input loop already is. And the pane is not a guess: the loop knows exactly which pane
// the key was pressed in, which removes the "delivered to the wrong window" hazard entirely.
//
// Protocol: docs/voice-in-seam.md in the claude-code-voice repo.
//   POST /stt?rate=16000   chunked s16le mono in, NDJSON {partial}/{final} out

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

const TARGET_RATE: u32 = 16_000;

/// What the status line needs to know, and nothing more.
#[derive(Clone, Default)]
pub struct VoiceStatus {
    pub listening: bool,
    pub partial: String,
    pub error: Option<String>,
}

/// An edit to the pane's input line.
///
/// Words appear *while you speak*, the way the native voice input does — so the recogniser
/// changing its mind has to be expressible. It does that constantly: "the plus clip" becomes "the
/// +CLIP" three tokens later. Rubbing out and retyping the tail is the whole mechanism.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// Characters, not bytes: a backspace erases a grapheme and the pane counts in characters.
    Rub(usize),
    Type(String),
}

/// The live text and the edits needed to get the pane to match it.
#[derive(Default)]
struct Ledger {
    /// Exactly what we have typed into the pane, so we know what is ours to erase.
    inserted: String,
    queue: Vec<Edit>,
}

impl Ledger {
    /// Bring the pane from what we typed to what the recogniser now believes.
    ///
    /// Only the tail moves. Partials are stable at the front and volatile at the end, so diffing
    /// on the common prefix means a sentence being refined mid-air rubs out three characters, not
    /// the whole line — which is the difference between watching it think and watching it flicker.
    fn revise(&mut self, next: &str) {
        let keep = self
            .inserted
            .chars()
            .zip(next.chars())
            .take_while(|(a, b)| a == b)
            .count();

        let rub = self.inserted.chars().count() - keep;
        if rub > 0 {
            self.queue.push(Edit::Rub(rub));
        }
        let tail: String = next.chars().skip(keep).collect();
        if !tail.is_empty() {
            self.queue.push(Edit::Type(tail));
        }
        self.inserted = next.to_string();
    }

    /// Take back everything we typed — for an abandoned phrase.
    fn withdraw(&mut self) {
        let n = self.inserted.chars().count();
        if n > 0 {
            self.queue.push(Edit::Rub(n));
        }
        self.inserted.clear();
    }
}

pub struct Voice {
    url: String,
    token: Option<String>,
    status: Arc<Mutex<VoiceStatus>>,
    /// Cleared on release; the capture thread watches it to know when to stop.
    holding: Arc<AtomicBool>,
    /// What we have typed into the pane, and what still needs typing.
    ledger: Arc<Mutex<Ledger>>,
    /// Set when the recogniser has sent its last word for this phrase.
    settled: Arc<AtomicBool>,
}

impl Voice {
    /// `url` is the daemon, e.g. `http://127.0.0.1:8765`. Unset means the feature is off entirely —
    /// no microphone is opened, no thread is spawned.
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("CCV_URL").unwrap_or_else(|_| "http://127.0.0.1:8765".to_string());
        std::env::var("PSMUX_VOICE").ok().filter(|v| v != "off")?;
        Some(Self {
            url,
            token: std::env::var("CCV_TOKEN").ok().filter(|t| !t.is_empty()),
            status: Arc::new(Mutex::new(VoiceStatus::default())),
            holding: Arc::new(AtomicBool::new(false)),
            ledger: Arc::new(Mutex::new(Ledger::default())),
            settled: Arc::new(AtomicBool::new(true)),
        })
    }

    pub fn status(&self) -> VoiceStatus {
        self.status.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn is_listening(&self) -> bool {
        self.holding.load(Ordering::SeqCst)
    }

    /// Key down. Opens the microphone and starts streaming; returns immediately.
    pub fn start(&mut self) {
        if self.is_listening() {
            return;
        }
        self.holding.store(true, Ordering::SeqCst);
        {
            let mut s = self.status.lock().unwrap();
            *s = VoiceStatus { listening: true, partial: String::new(), error: None };
        }

        // A new phrase starts from an empty ledger: whatever the last one typed has been accepted
        // by the user (or edited by them), and is no longer ours to rub out.
        if let Ok(mut ledger) = self.ledger.lock() {
            *ledger = Ledger::default();
        }
        self.settled.store(false, Ordering::SeqCst);

        let url = self.url.clone();
        let token = self.token.clone();
        let status = Arc::clone(&self.status);
        let holding = Arc::clone(&self.holding);
        let ledger = Arc::clone(&self.ledger);
        let settled = Arc::clone(&self.settled);

        // A recorded phrase can stand in for the microphone, which is what lets the whole live
        // path — start, the reader thread, the ledger, take_edits — be exercised without a person
        // holding a key. The client calls exactly these functions.
        let recorded = std::env::var("PSMUX_VOICE_FILE").ok().and_then(|p| std::fs::read(p).ok());

        thread::spawn(move || {
            if let Err(err) = run_phrase_with(&url, token.as_deref(), &status, &holding, &ledger, &settled, recorded) {
                if let Ok(mut s) = status.lock() {
                    s.listening = false;
                    s.error = Some(err.clone());
                }
                settled.store(true, Ordering::SeqCst);
            }
        });
    }

    /// Edits the input loop should apply to the pane, right now.
    ///
    /// Drained every frame rather than pushed from the audio side, so typing into the pane only
    /// ever happens on the thread that owns it.
    pub fn take_edits(&self) -> Vec<Edit> {
        match self.ledger.lock() {
            Ok(mut ledger) => std::mem::take(&mut ledger.queue),
            Err(_) => Vec::new(),
        }
    }

    /// True once the recogniser has finished this phrase — the point at which the text on screen
    /// is final and the ledger can be forgotten.
    pub fn is_settled(&self) -> bool {
        self.settled.load(Ordering::SeqCst)
    }

    /// Abandon the phrase: stop listening and take back every character we typed.
    pub fn cancel(&mut self) {
        self.holding.store(false, Ordering::SeqCst);
        if let Ok(mut ledger) = self.ledger.lock() {
            ledger.withdraw();
        }
        if let Ok(mut s) = self.status.lock() {
            s.listening = false;
            s.partial.clear();
        }
    }

    /// Key up. Closes the microphone; the words are already on screen.
    ///
    /// Nothing blocks here, and that is the point of streaming the partials in as they arrive: by
    /// the time the key comes up the sentence is already typed, and the recogniser's last word only
    /// corrects its tail a moment later. Waiting for a final before typing anything is what makes
    /// dictation feel like sending a request; this makes it feel like talking.
    pub fn stop(&mut self) {
        if !self.is_listening() {
            return;
        }
        self.holding.store(false, Ordering::SeqCst);
        if let Ok(mut s) = self.status.lock() {
            s.listening = false;
        }
    }
}

/// Run one phrase from a recorded file and print the edits it would make.
///
/// `psmux voice-selftest <file.pcm>` — 16 kHz mono s16le in, the stream of rubs and typings out.
/// It exercises everything the held key does except the microphone and the key itself: the socket,
/// the chunked upload, the NDJSON parse, and the ledger's mind-changing. When dictation misbehaves,
/// this says whether the fault is in the audio or in the wire.
pub fn selftest(path: &str) -> i32 {
    let url = std::env::var("CCV_URL").unwrap_or_else(|_| "http://127.0.0.1:8765".to_string());
    let audio = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!("cannot read {path}: {err}");
            return 1;
        }
    };

    println!("daemon: {url}");
    println!("audio:  {} bytes ({:.1}s at 16k)", audio.len(), audio.len() as f32 / 32_000.0);

    // Drive the same calls the input loop makes — start(), take_edits(), stop() — with the file
    // standing in for the microphone. Testing the internals proved the wire and still let a broken
    // public path ship, so this one goes through the front door.
    std::env::set_var("PSMUX_VOICE", "on");
    let mut voice = match Voice::from_env() {
        Some(v) => v,
        None => {
            eprintln!("voice is disabled");
            return 1;
        }
    };
    voice.start();

    let mut typed = String::new();
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        let edits = voice.take_edits();
        for edit in edits {
            match edit {
                Edit::Rub(n) => {
                    for _ in 0..n { typed.pop(); }
                    println!("  rub {n:>3}  -> {typed}");
                }
                Edit::Type(text) => {
                    typed.push_str(&text);
                    println!("  type      -> {typed}");
                }
            }
        }
        if voice.is_settled() {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    voice.stop();

    if let Some(err) = voice.status().error {
        eprintln!("error: {err}");
        return 1;
    }
    println!("
final: {typed}");
    if typed.trim().is_empty() { 1 } else { 0 }
}

/// One phrase, start to finish: microphone open, audio out, text back.
fn run_phrase(
    url: &str,
    token: Option<&str>,
    status: &Arc<Mutex<VoiceStatus>>,
    holding: &Arc<AtomicBool>,
    ledger: &Arc<Mutex<Ledger>>,
    settled: &Arc<AtomicBool>,
) -> Result<(), String> {
    run_phrase_with(url, token, status, holding, ledger, settled, None)
}

fn run_phrase_with(
    url: &str,
    token: Option<&str>,
    status: &Arc<Mutex<VoiceStatus>>,
    holding: &Arc<AtomicBool>,
    ledger: &Arc<Mutex<Ledger>>,
    settled: &Arc<AtomicBool>,
    recorded: Option<Vec<u8>>,
) -> Result<(), String> {
    let (host, port, path) = split_url(url)?;

    let socket = TcpStream::connect((host.as_str(), port))
        .map_err(|e| format!("voice daemon unreachable: {e}"))?;
    socket.set_nodelay(true).ok();
    let mut writer = socket.try_clone().map_err(|e| e.to_string())?;

    // Chunked, because the length is not known until the user lets go — which is the entire point.
    let mut head = format!(
        "POST {path}/stt?rate={TARGET_RATE} HTTP/1.1\r\n\
         Host: {host}:{port}\r\n\
         Content-Type: audio/l16\r\n\
         Transfer-Encoding: chunked\r\n\
         Connection: close\r\n"
    );
    if let Some(token) = token {
        head.push_str(&format!("x-ccv-token: {token}\r\n"));
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes()).map_err(|e| e.to_string())?;

    // Reader thread: every line the daemon sends becomes an edit to the pane. Partials included —
    // that is what makes the words appear as they are spoken instead of in one lump at the end.
    let status_rx = Arc::clone(status);
    let ledger_rx = Arc::clone(ledger);
    let settled_rx = Arc::clone(settled);
    thread::spawn(move || {
        let mut lines = BufReader::new(socket);
        let mut header_done = false;
        let mut line = String::new();
        loop {
            line.clear();
            match lines.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            if !header_done {
                if line.trim().is_empty() {
                    header_done = true;
                }
                continue;
            }
            // Chunked transfer sizes are interleaved with the payload; NDJSON lines are the ones
            // that start with a brace, and anything else is framing we do not need to decode.
            let body = line.trim();
            if !body.starts_with('{') {
                continue;
            }
            if let Some(partial) = json_string_field(body, "partial") {
                if let Ok(mut s) = status_rx.lock() {
                    s.partial = partial.clone();
                }
                if let Ok(mut l) = ledger_rx.lock() {
                    l.revise(&partial);
                }
            } else if let Some(text) = json_string_field(body, "final") {
                // The last word usually only corrects the tail of what is already on screen, so
                // this is a three-character rub rather than a rewrite.
                if let Ok(mut l) = ledger_rx.lock() {
                    l.revise(&text);
                }
                settled_rx.store(true, Ordering::SeqCst);
                return;
            } else if let Some(err) = json_string_field(body, "error") {
                if let Ok(mut s) = status_rx.lock() {
                    s.error = Some(err);
                }
                // Leave what was typed: the user watched it appear and can edit or delete it.
                // Silently rubbing out their sentence because the socket died is worse.
                settled_rx.store(true, Ordering::SeqCst);
                return;
            }
        }
        settled_rx.store(true, Ordering::SeqCst);
    });

    match recorded {
        // Paced at roughly real time: the recogniser's endpoint detection is listening for a
        // pause, and a file poured in at disk speed is a different signal entirely.
        Some(pcm) => {
            for frame in pcm.chunks(3200) {
                write_chunk(&mut writer, frame)?;
                thread::sleep(Duration::from_millis(100));
            }
        }
        None => stream_microphone(&mut writer, holding)?,
    }

    // Zero-length chunk: "that is all the audio". The daemon then waits for the recogniser's tail
    // before answering, which is why release-to-text is not instant.
    writer.write_all(b"0\r\n\r\n").map_err(|e| e.to_string())?;
    writer.flush().ok();
    Ok(())
}

/// Open the default input device and write frames until the key comes up.
fn stream_microphone(writer: &mut TcpStream, holding: &Arc<AtomicBool>) -> Result<(), String> {
    let device = cpal::default_host()
        .default_input_device()
        .ok_or_else(|| "no microphone".to_string())?;
    let config = device
        .default_input_config()
        .map_err(|e| format!("no usable microphone config: {e}"))?;

    let rate = config.sample_rate().0;
    let channels = config.channels() as usize;
    let (tx, rx) = mpsc::channel::<Vec<i16>>();

    // The callback runs on the audio thread: it may not allocate for long, block, or do I/O.
    // Convert to mono 16 kHz here and hand whole frames to the socket thread.
    let build = |tx: Sender<Vec<i16>>| {
        let err_fn = |_| {};
        match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                &config.clone().into(),
                move |data: &[f32], _: &_| {
                    let mono = downmix_f32(data, channels);
                    let _ = tx.send(resample(&mono, rate));
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream(
                &config.clone().into(),
                move |data: &[i16], _: &_| {
                    let mono: Vec<f32> = downmix_i16(data, channels);
                    let _ = tx.send(resample(&mono, rate));
                },
                err_fn,
                None,
            ),
            other => return Err(format!("unsupported sample format: {other:?}")),
        }
        .map_err(|e| format!("could not open the microphone: {e}"))
    };

    let stream = build(tx)?;
    stream.play().map_err(|e| e.to_string())?;

    let deadline = Instant::now() + Duration::from_secs(120); // a key held by a cat is not a phrase
    while holding.load(Ordering::SeqCst) && Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(samples) => {
                if samples.is_empty() {
                    continue;
                }
                let mut bytes = Vec::with_capacity(samples.len() * 2);
                for s in samples {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                write_chunk(writer, &bytes)?;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    drop(stream); // closes the microphone: nothing is captured after the key comes up
    Ok(())
}

fn write_chunk(writer: &mut TcpStream, bytes: &[u8]) -> Result<(), String> {
    writer
        .write_all(format!("{:x}\r\n", bytes.len()).as_bytes())
        .and_then(|_| writer.write_all(bytes))
        .and_then(|_| writer.write_all(b"\r\n"))
        .map_err(|e| format!("voice upload failed: {e}"))
}

fn downmix_f32(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

fn downmix_i16(data: &[i16], channels: usize) -> Vec<f32> {
    let scaled: Vec<f32> = data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
    downmix_f32(&scaled, channels)
}

/// Linear resample to 16 kHz. Speech at this rate is what the recogniser wants, and it is a third
/// of the bytes of the 48 kHz most devices default to.
fn resample(mono: &[f32], from_rate: u32) -> Vec<i16> {
    let to_i16 = |v: f32| (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
    if from_rate == TARGET_RATE || mono.is_empty() {
        return mono.iter().copied().map(to_i16).collect();
    }
    let ratio = from_rate as f32 / TARGET_RATE as f32;
    let out_len = (mono.len() as f32 / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f32 * ratio;
        let idx = pos as usize;
        let frac = pos - idx as f32;
        let a = mono[idx.min(mono.len() - 1)];
        let b = mono[(idx + 1).min(mono.len() - 1)];
        out.push(to_i16(a + (b - a) * frac));
    }
    out
}

fn split_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url.strip_prefix("http://").unwrap_or(url);
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].trim_end_matches('/').to_string()),
        None => (rest, String::new()),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse().map_err(|_| "bad port".to_string())?),
        None => (authority.to_string(), 80),
    };
    Ok((host, port, path))
}

/// Enough JSON for three known one-field shapes. A parser dependency for `{"final":"…"}` would be
/// a poor trade in a terminal multiplexer.
fn json_string_field(line: &str, field: &str) -> Option<String> {
    let key = format!("\"{field}\":\"");
    let start = line.find(&key)? + key.len();
    let mut out = String::new();
    let mut chars = line[start..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                }
                escaped => out.push(escaped),
            },
            _ => out.push(c),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_fields_the_daemon_sends() {
        assert_eq!(json_string_field(r#"{"partial":"hello there"}"#, "partial").unwrap(), "hello there");
        assert_eq!(json_string_field(r#"{"final":"a \"quoted\" word"}"#, "final").unwrap(), "a \"quoted\" word");
        assert_eq!(json_string_field(r#"{"error":"nope"}"#, "final"), None);
    }

    #[test]
    fn splits_the_daemon_url() {
        assert_eq!(split_url("http://127.0.0.1:8765").unwrap(), ("127.0.0.1".into(), 8765, String::new()));
        assert_eq!(split_url("http://box.local:9000/voice").unwrap(), ("box.local".into(), 9000, "/voice".into()));
    }

    #[test]
    fn resampling_48k_to_16k_keeps_a_third_of_the_samples() {
        let input: Vec<f32> = (0..480).map(|i| (i as f32 / 480.0) - 0.5).collect();
        assert_eq!(resample(&input, 48_000).len(), 160);
    }

    #[test]
    fn already_16k_audio_is_passed_through_untouched() {
        let input = vec![0.5f32; 160];
        assert_eq!(resample(&input, 16_000).len(), 160);
    }

    #[test]
    fn a_growing_phrase_only_types_the_new_words() {
        let mut ledger = Ledger::default();
        ledger.revise("the plus");
        ledger.revise("the plus clip");
        assert_eq!(ledger.queue, vec![Edit::Type("the plus".into()), Edit::Type(" clip".into())]);
    }

    #[test]
    fn a_recogniser_changing_its_mind_rubs_out_only_the_tail() {
        // "the plus clip" -> "the +CLIP": everything after "the " is wrong, nothing before it is.
        let mut ledger = Ledger::default();
        ledger.revise("the plus clip");
        ledger.queue.clear();
        ledger.revise("the +CLIP");
        assert_eq!(ledger.queue, vec![Edit::Rub(9), Edit::Type("+CLIP".into())]);
    }

    #[test]
    fn rubbing_counts_characters_rather_than_bytes() {
        // A pane erases a character per backspace; counting the four bytes of an em dash would
        // eat three characters of the user's own text.
        let mut ledger = Ledger::default();
        ledger.revise("café — x");
        ledger.queue.clear();
        ledger.revise("café");
        assert_eq!(ledger.queue, vec![Edit::Rub(4)]);
    }

    #[test]
    fn an_abandoned_phrase_takes_back_everything_it_typed() {
        let mut ledger = Ledger::default();
        ledger.revise("half a sentence");
        ledger.queue.clear();
        ledger.withdraw();
        assert_eq!(ledger.queue, vec![Edit::Rub(15)]);
        assert!(ledger.inserted.is_empty());
    }

    #[test]
    fn an_unchanged_partial_types_nothing_at_all() {
        let mut ledger = Ledger::default();
        ledger.revise("steady");
        ledger.queue.clear();
        ledger.revise("steady");
        assert!(ledger.queue.is_empty(), "a repeated partial must not flicker the line");
    }

    #[test]
    fn stereo_is_folded_to_one_channel() {
        // Left and right averaged, not interleaved through to the recogniser.
        assert_eq!(downmix_f32(&[1.0, 0.0, 0.5, 0.5], 2), vec![0.5, 0.5]);
    }
}
