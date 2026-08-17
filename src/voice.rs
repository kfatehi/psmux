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
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

const TARGET_RATE: u32 = 16_000;

/// How long capture continues after the key comes up.
///
/// Long enough to catch the tail of the word you were still saying as you released, and the audio the
/// device had not handed over yet; short enough that nobody would describe it as recording after you
/// let go. The microphone still closes on this side of a blink.
const GRACE_MS: u64 = 400;

/// What the status line needs to know, and nothing more.
#[derive(Clone, Default)]
pub struct VoiceStatus {
    pub listening: bool,
    pub partial: String,
    pub error: Option<String>,
}

/// The eight heights a level meter can draw in one cell.
const METER_GLYPHS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// One column of the meter: which glyph, and how hot it is (0 quiet … 3 peaking).
///
/// Height and colour both carry the level, because either alone is thin. Height is hard to read
/// at one character tall, and colour alone says nothing at a glance about the shape of a phrase —
/// together they make a row of cells read as a waveform rather than as a progress bar.
/// The lowest glyph is a baseline rather than a blank: a meter that empties to nothing looks
/// switched off, and "listening but hearing silence" is exactly the state worth showing.
pub fn meter_cell(level: f32) -> (char, u8) {
    let idx = ((level.clamp(0.0, 1.0) * 8.0) as usize).min(7);
    let heat = match idx {
        0..=1 => 0,
        2..=4 => 1,
        5..=6 => 2,
        _ => 3,
    };
    (METER_GLYPHS[idx], heat)
}

/// Which key `voice-key` names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TalkKey {
    /// Space — withheld and decided rather than swallowed, because it is a character.
    Space,
    /// A key a pane never needs, swallowed outright.
    Key(crossterm::event::KeyCode),
    /// Not a key we can hold. Push-to-talk is off rather than bound to something surprising.
    Unknown,
}

/// Read `voice-key`. Case-insensitive; unknown names disable rather than guess.
pub fn parse_talk_key(name: &str) -> TalkKey {
    use crossterm::event::KeyCode;
    match name.trim().to_ascii_uppercase().as_str() {
        "SPACE" => TalkKey::Space,
        "F1" => TalkKey::Key(KeyCode::F(1)), "F2" => TalkKey::Key(KeyCode::F(2)),
        "F3" => TalkKey::Key(KeyCode::F(3)), "F4" => TalkKey::Key(KeyCode::F(4)),
        "F5" => TalkKey::Key(KeyCode::F(5)), "F6" => TalkKey::Key(KeyCode::F(6)),
        "F7" => TalkKey::Key(KeyCode::F(7)), "F8" => TalkKey::Key(KeyCode::F(8)),
        "F9" => TalkKey::Key(KeyCode::F(9)), "F10" => TalkKey::Key(KeyCode::F(10)),
        "F11" => TalkKey::Key(KeyCode::F(11)), "F12" => TalkKey::Key(KeyCode::F(12)),
        "INSERT" => TalkKey::Key(KeyCode::Insert),
        "SCROLLLOCK" => TalkKey::Key(KeyCode::ScrollLock),
        _ => TalkKey::Unknown,
    }
}

/// What the caller should do about a space bar event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpaceAction {
    /// Nothing yet — the press is undecided, or the event was a repeat to be swallowed.
    Wait,
    /// It was a tap. Type the space into the pane, now.
    TypeSpace,
    /// It was a hold. Open the microphone; the space is never sent.
    Listen,
    /// The hold is over. Close the microphone.
    Stop,
}

/// Space as the talk key: telling a tap from a hold.
///
/// Space is what the hand expects and what Claude Code's own voice input uses, and it is the one
/// key that cannot simply be swallowed, because it is also a character. So a press is held back
/// until it is known which it was:
///
///   another key arrives → a tap. Type the space, then that key.
///   the key comes up    → a tap. Type the space.
///   the threshold passes, or the key auto-repeats → a hold. The space is dropped entirely.
///
/// Claude Code types the space and deletes it afterwards, because a raw terminal receives no key
/// release — a held space arrives as a stream of identical bytes and there is nothing else to go
/// on. A Windows console *does* report release, so nothing here needs undoing: the space that
/// would have to be rubbed out is never sent. That matters most in the panes that are not text
/// prompts, where a stray space pages a file or toggles a selection and a backspace does not put
/// it back.
///
/// The cost is that a tapped space is late by however long it took to rule out a hold. Bounded by
/// the threshold, and in practice invisible: typing the next character releases it immediately, so
/// the only space ever actually delayed is one at the end of a word followed by a pause — which is
/// a moment the user is already pausing.
pub struct SpaceTalk {
    hold: Duration,
    /// When the undecided press happened.
    pending: Option<Instant>,
    listening: bool,
}

impl SpaceTalk {
    pub fn new(hold: Duration) -> Self {
        Self { hold, pending: None, listening: false }
    }

    /// True while a space has been seen and withheld — the caller must not let the pane have it.
    pub fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// `voice-hold-time` changed under us. Applied to the next press, not the one in flight.
    pub fn set_hold(&mut self, hold: Duration) {
        self.hold = hold;
    }

    /// The hold could not be served — no daemon, no microphone — so the key falls back to being a
    /// key and the swallowed space is owed back.
    ///
    /// A feature that is on by default cannot cost a character when it is unavailable. Without
    /// this, holding space with the daemon down silently eats it: the space never reaches the
    /// pane, no words arrive to replace it, and nothing on screen explains where it went.
    pub fn refund(&mut self) -> SpaceAction {
        self.listening = false;
        self.pending = None;
        SpaceAction::TypeSpace
    }

    pub fn is_listening(&self) -> bool {
        self.listening
    }

    pub fn press(&mut self, now: Instant) -> SpaceAction {
        if self.listening {
            // Auto-repeat while the microphone is open. Swallowed; otherwise the pane fills with
            // spaces for as long as you talk.
            SpaceAction::Wait
        } else if self.pending.take().is_some() {
            // A second press with the first still undecided can only be auto-repeat — a deliberate
            // double space releases in between — so it is proof of a hold on its own, and on a
            // machine set to a short repeat delay it arrives before our own timer fires.
            self.listening = true;
            SpaceAction::Listen
        } else {
            self.pending = Some(now);
            SpaceAction::Wait
        }
    }

    pub fn release(&mut self) -> SpaceAction {
        if self.listening {
            self.listening = false;
            return SpaceAction::Stop;
        }
        if self.pending.take().is_some() {
            return SpaceAction::TypeSpace;
        }
        SpaceAction::Wait
    }

    /// Any other key. You do not type the next character of a word while still holding the space
    /// before it, so this settles an undecided press as a tap.
    pub fn other_key(&mut self) -> SpaceAction {
        if self.pending.take().is_some() {
            SpaceAction::TypeSpace
        } else {
            SpaceAction::Wait
        }
    }

    /// Called every loop iteration. `down` is the physical key, which the key events cannot always
    /// answer for: a space let go while another window has focus produces no release record at
    /// all, and without this the microphone would stay open until its own two-minute cutoff with
    /// nothing on screen to say why.
    pub fn tick(&mut self, now: Instant, down: bool) -> SpaceAction {
        if let Some(pressed_at) = self.pending {
            if !down {
                self.pending = None;
                return SpaceAction::TypeSpace;
            }
            if now.duration_since(pressed_at) >= self.hold {
                self.pending = None;
                self.listening = true;
                return SpaceAction::Listen;
            }
        }
        if self.listening && !down {
            self.listening = false;
            return SpaceAction::Stop;
        }
        SpaceAction::Wait
    }

    /// The phrase was abandoned (Escape). Nothing is owed to the pane.
    pub fn cancel(&mut self) {
        self.pending = None;
        self.listening = false;
    }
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
    /// How loud the last audio frame was, 0.0–1.0, for the meter.
    level: Arc<AtomicU32>,
}

/// Where the daemon is, when the `voice-url` option does not say.
///
/// `CCV_URL` is not psmux configuration — it is the variable the claude-code-voice hooks already
/// read to find the machine with the speakers, and a session that has one usually wants the
/// microphone pointed at the same place. Consulted only as a fallback, so the option always wins.
pub fn resolve_url(configured: &str) -> String {
    if !configured.trim().is_empty() {
        return configured.trim().to_string();
    }
    std::env::var("CCV_URL")
        .ok()
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:8765".to_string())
}

impl Voice {
    /// `url` is the daemon, e.g. `http://127.0.0.1:8765`.
    ///
    /// Nothing is opened here: no microphone, no socket, no thread. Constructing one is cheap
    /// enough that the client rebuilds it when `voice-url` changes rather than mutating it.
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_string(),
            // The one thing still read from the environment, deliberately: a shared secret in a
            // config file that `show-options` prints back is worse than one in the environment.
            token: std::env::var("CCV_TOKEN").ok().filter(|t| !t.is_empty()),
            status: Arc::new(Mutex::new(VoiceStatus::default())),
            holding: Arc::new(AtomicBool::new(false)),
            ledger: Arc::new(Mutex::new(Ledger::default())),
            settled: Arc::new(AtomicBool::new(true)),
            level: Arc::new(AtomicU32::new(0)),
        }
    }

    pub fn status(&self) -> VoiceStatus {
        self.status.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Loudness of the audio arriving right now, 0.0 (silence) to 1.0 (clipping).
    ///
    /// Proof that the microphone is hearing *you*, which is the one thing the words appearing in
    /// the pane cannot show: a partial that never arrives looks the same whether the recogniser is
    /// thinking, the socket is dead, or the wrong input device is selected. A bar that moves when
    /// you speak separates the last case from the other two instantly, and it is the only failure
    /// of the three the user can fix themselves.
    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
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
        self.level.store(0, Ordering::Relaxed);

        let url = self.url.clone();
        let token = self.token.clone();
        let status = Arc::clone(&self.status);
        let holding = Arc::clone(&self.holding);
        let ledger = Arc::clone(&self.ledger);
        let settled = Arc::clone(&self.settled);
        let level = Arc::clone(&self.level);

        // A recorded phrase can stand in for the microphone, which is what lets the whole live
        // path — start, the reader thread, the ledger, take_edits — be exercised without a person
        // holding a key. The client calls exactly these functions.
        //
        // The last environment variable here, and deliberately not an option: it exists to make a
        // test possible, not to configure anything, and a `set -g` for it would put a debugging
        // hook in `show-options` next to the settings people actually mean to change.
        let recorded = std::env::var("PSMUX_VOICE_FILE").ok().and_then(|p| std::fs::read(p).ok());

        thread::spawn(move || {
            if let Err(err) = run_phrase_with(&url, token.as_deref(), &status, &holding, &ledger, &settled, &level, recorded) {
                if let Ok(mut s) = status.lock() {
                    s.listening = false;
                    s.error = Some(err.clone());
                }
                settled.store(true, Ordering::SeqCst);
            }
            level.store(0, Ordering::Relaxed);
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

    /// The phrase went wrong and put nothing in the pane — daemon down, no microphone, socket
    /// refused. Distinct from an error that arrives mid-sentence, which leaves words behind that
    /// the user watched appear and can edit.
    pub fn failed_with_nothing_typed(&self) -> bool {
        let errored = self.status.lock().map(|s| s.error.is_some()).unwrap_or(false);
        errored && self.ledger.lock().map(|l| l.inserted.is_empty()).unwrap_or(false)
    }

    /// Abandon the phrase: stop listening and take back every character we typed.
    pub fn cancel(&mut self) {
        self.holding.store(false, Ordering::SeqCst);
        self.level.store(0, Ordering::Relaxed);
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
        self.level.store(0, Ordering::Relaxed);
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
    let url = resolve_url("");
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
    let mut voice = Voice::new(&url);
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
fn run_phrase_with(
    url: &str,
    token: Option<&str>,
    status: &Arc<Mutex<VoiceStatus>>,
    holding: &Arc<AtomicBool>,
    ledger: &Arc<Mutex<Ledger>>,
    settled: &Arc<AtomicBool>,
    level: &Arc<AtomicU32>,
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
                let samples: Vec<f32> = frame
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / i16::MAX as f32)
                    .collect();
                publish_level(level, &samples);
                write_chunk(&mut writer, frame)?;
                thread::sleep(Duration::from_millis(100));
            }
        }
        None => stream_microphone(&mut writer, holding, level)?,
    }

    // Zero-length chunk: "that is all the audio". The daemon then waits for the recogniser's tail
    // before answering, which is why release-to-text is not instant.
    writer.write_all(b"0\r\n\r\n").map_err(|e| e.to_string())?;
    writer.flush().ok();
    Ok(())
}

/// How loud a frame is, on a scale the eye can read: 0.0 at silence, 1.0 at clipping.
///
/// Written from the audio callback, so it may not allocate, block, or take a lock — hence a bare
/// atomic rather than a field on the status mutex the rest of this file uses.
///
/// Two shaping decisions, both because a linear meter of speech is a flat line at the bottom of
/// the scale. Loudness is mapped in dB across -55..-8, which is where conversational speech
/// actually sits; and the fall is smoothed while the rise is not, so a syllable jumps the bar
/// immediately and the gaps between words do not strobe it.
fn publish_level(level: &AtomicU32, mono: &[f32]) {
    if mono.is_empty() {
        return;
    }
    let rms = (mono.iter().map(|s| s * s).sum::<f32>() / mono.len() as f32).sqrt();
    let db = 20.0 * rms.max(1e-6).log10();
    let scaled = ((db + 55.0) / 47.0).clamp(0.0, 1.0);

    let prev = f32::from_bits(level.load(Ordering::Relaxed));
    let next = if scaled > prev { scaled } else { prev * 0.7 + scaled * 0.3 };
    level.store(next.to_bits(), Ordering::Relaxed);
}

/// Open the default input device and write frames until the key comes up.
fn stream_microphone(
    writer: &mut TcpStream,
    holding: &Arc<AtomicBool>,
    level: &Arc<AtomicU32>,
) -> Result<(), String> {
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
        // The meter is fed from here rather than from the socket thread so it moves with the
        // microphone, not with the upload: a stalled connection should leave the bar dancing and
        // the words absent, which is a different picture from a dead input device.
        let lvl_f32 = Arc::clone(level);
        let lvl_i16 = Arc::clone(level);
        match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                &config.clone().into(),
                move |data: &[f32], _: &_| {
                    let mono = downmix_f32(data, channels);
                    publish_level(&lvl_f32, &mono);
                    let _ = tx.send(resample(&mono, rate));
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream(
                &config.clone().into(),
                move |data: &[i16], _: &_| {
                    let mono: Vec<f32> = downmix_i16(data, channels);
                    publish_level(&lvl_i16, &mono);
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
    // Keep recording for a moment after the key comes up.
    //
    // You release as you finish the word, not after it: the last syllable is still being spoken while
    // the key is travelling, and the capture device is holding audio it has not handed over yet.
    // Stopping on the release edge loses both, which is why "the lazy dog" arrived as "the lazy".
    //
    // Measured, and it is not a guess about decoders: the one phrase in a run that came back whole
    // had 2.59s of audio where the failures had 2.08s — the SAME sentence. Appending 600ms of silence
    // on the daemon side did nothing (Soniox ingested it — its finalize latency tripled — and the
    // transcript was still short), which is what proves the words were never captured rather than
    // never decoded. Silence cannot stand in for audio that does not exist.
    let mut grace_until: Option<Instant> = None;
    while Instant::now() < deadline {
        if !holding.load(Ordering::SeqCst) {
            match grace_until {
                None => grace_until = Some(Instant::now() + Duration::from_millis(GRACE_MS)),
                Some(until) if Instant::now() >= until => break,
                Some(_) => {}
            }
        }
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
    // Close the microphone first — nothing new is captured after the key comes up — and only THEN
    // drain what it already handed over.
    //
    // The loop above exits the instant `holding` clears, which is the instant the key is released.
    // But the audio callback runs on its own thread and has already pushed frames into the channel
    // that nobody has read yet: the last ~100ms of speech, sitting in a queue, thrown away when this
    // function returned. That is the last word of every phrase — "over the lazy" with no "dog", and
    // "Was I supp" for a sentence that kept going.
    //
    // Dropping the stream before draining is what makes this terminate: the sender goes with it, so
    // the channel reports Disconnected once it is empty instead of blocking for more.
    drop(stream);
    while let Ok(samples) = rx.recv() {
        if samples.is_empty() {
            continue;
        }
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        write_chunk(writer, &bytes)?;
    }
    level.store(0, Ordering::Relaxed);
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

    fn talk() -> SpaceTalk {
        SpaceTalk::new(Duration::from_millis(250))
    }

    #[test]
    fn voice_key_names_are_read_case_insensitively() {
        use crossterm::event::KeyCode;
        assert_eq!(parse_talk_key("space"), TalkKey::Space);
        assert_eq!(parse_talk_key("  SPACE "), TalkKey::Space);
        assert_eq!(parse_talk_key("f9"), TalkKey::Key(KeyCode::F(9)));
        // An unreadable name turns push-to-talk off rather than binding something surprising —
        // a key that opens a microphone is not one to guess at.
        assert_eq!(parse_talk_key("banana"), TalkKey::Unknown);
        assert_eq!(parse_talk_key(""), TalkKey::Unknown);
    }

    #[test]
    fn the_configured_url_wins_over_the_environment() {
        assert_eq!(resolve_url("http://box.local:9000"), "http://box.local:9000");
        assert_eq!(resolve_url("  http://box.local:9000  "), "http://box.local:9000");
    }

    #[test]
    fn a_hold_nobody_could_serve_hands_the_space_back() {
        // Daemon down. The space was swallowed on the way in, so it has to be paid back, or
        // holding space on a machine with no daemon silently eats a character.
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        t.tick(now + Duration::from_millis(300), true);
        assert!(t.is_listening());
        assert_eq!(t.refund(), SpaceAction::TypeSpace);
        assert!(!t.is_listening() && !t.is_pending());
        assert_eq!(t.release(), SpaceAction::Wait, "and the release must not pay it twice");
    }

    #[test]
    fn changing_the_hold_time_does_not_disturb_a_press_in_flight() {
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        t.set_hold(Duration::from_millis(600));
        assert!(t.is_pending(), "the undecided press must survive the option landing");
        assert_eq!(t.tick(now + Duration::from_millis(300), true), SpaceAction::Wait);
        assert_eq!(t.tick(now + Duration::from_millis(600), true), SpaceAction::Listen);
    }

    #[test]
    fn a_tapped_space_still_types_a_space() {
        let mut t = talk();
        assert_eq!(t.press(Instant::now()), SpaceAction::Wait, "nothing may reach the pane yet");
        assert_eq!(t.release(), SpaceAction::TypeSpace);
        assert!(!t.is_listening());
    }

    #[test]
    fn typing_the_next_letter_settles_the_space_immediately() {
        // The whole reason the delay is invisible in practice: "a b" does not wait 250ms for its
        // space, because pressing 'b' proves the space was a tap.
        let mut t = talk();
        t.press(Instant::now());
        assert_eq!(t.other_key(), SpaceAction::TypeSpace);
        assert!(!t.is_pending());
        assert_eq!(t.release(), SpaceAction::Wait, "and the release must not type a second one");
    }

    #[test]
    fn holding_past_the_threshold_opens_the_microphone_and_eats_the_space() {
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        assert_eq!(t.tick(now + Duration::from_millis(200), true), SpaceAction::Wait);
        assert_eq!(t.tick(now + Duration::from_millis(250), true), SpaceAction::Listen);
        assert!(t.is_listening());
        // The space is gone for good — there is nothing to rub out of the pane afterwards.
        assert_eq!(t.release(), SpaceAction::Stop);
        assert!(!t.is_listening());
    }

    #[test]
    fn a_deliberate_double_space_types_two_spaces() {
        // The one thing that must not be mistaken for auto-repeat: two taps in quick succession.
        // They are distinguishable because a real tap releases in between, and a repeat does not.
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        assert_eq!(t.release(), SpaceAction::TypeSpace);
        t.press(now + Duration::from_millis(120));
        assert_eq!(t.release(), SpaceAction::TypeSpace);
        assert!(!t.is_listening());
    }

    #[test]
    fn an_auto_repeat_is_proof_of_a_hold_on_its_own() {
        // A machine set to a 250ms repeat delay repeats before our own timer fires. Treating the
        // repeat as a second tap would type two spaces and never listen.
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        assert_eq!(t.press(now + Duration::from_millis(240)), SpaceAction::Listen);
        assert_eq!(t.press(now + Duration::from_millis(270)), SpaceAction::Wait, "and later repeats are swallowed");
    }

    #[test]
    fn a_release_missed_while_another_window_had_focus_still_ends_the_phrase() {
        // Alt-tab away mid-phrase and let go: no release record ever arrives. Without the physical
        // key poll the microphone stays open until the two-minute cutoff.
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        t.tick(now + Duration::from_millis(300), true);
        assert!(t.is_listening());
        assert_eq!(t.tick(now + Duration::from_millis(400), false), SpaceAction::Stop);
        assert!(!t.is_listening());
    }

    #[test]
    fn a_press_whose_release_was_missed_is_typed_rather_than_swallowed() {
        // The same lost-focus case, but before the threshold: it was a tap, and the space is owed.
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        assert_eq!(t.tick(now + Duration::from_millis(50), false), SpaceAction::TypeSpace);
        assert!(!t.is_pending() && !t.is_listening());
    }

    #[test]
    fn escaping_a_phrase_owes_the_pane_nothing() {
        let now = Instant::now();
        let mut t = talk();
        t.press(now);
        t.tick(now + Duration::from_millis(300), true);
        t.cancel();
        assert_eq!(t.release(), SpaceAction::Wait, "a cancelled phrase must not leave a space behind");
    }

    #[test]
    fn the_meter_never_empties_to_a_blank_cell() {
        // "Listening, hearing nothing" and "not listening" must not look the same.
        assert_eq!(meter_cell(0.0), ('▁', 0));
        assert_eq!(meter_cell(1.0), ('█', 3));
        assert_eq!(meter_cell(2.0), ('█', 3), "a clipping frame must not index past the last glyph");
        let (glyph, heat) = meter_cell(0.5);
        assert_eq!(glyph, '▅');
        assert_eq!(heat, 1);
    }

    #[test]
    fn silence_reads_at_the_bottom_of_the_meter_and_speech_does_not() {
        let quiet = AtomicU32::new(0);
        publish_level(&quiet, &[0.0; 512]);
        assert_eq!(f32::from_bits(quiet.load(Ordering::Relaxed)), 0.0);

        // A conversational -26 dBFS has to land somewhere the eye can see it. A linear meter puts
        // it at 0.05 — indistinguishable from silence, which is the whole reason for the dB map.
        let speech = AtomicU32::new(0);
        publish_level(&speech, &[0.05; 512]);
        let v = f32::from_bits(speech.load(Ordering::Relaxed));
        assert!(v > 0.5 && v < 0.8, "speech should sit in the middle of the meter, got {v}");
    }

    #[test]
    fn the_meter_jumps_on_a_syllable_and_eases_back_down() {
        // Asymmetric on purpose: gaps between words are shorter than the eye's flicker threshold,
        // so a symmetric meter strobes rather than reads.
        let level = AtomicU32::new(0);
        publish_level(&level, &[0.3; 512]);
        let loud = f32::from_bits(level.load(Ordering::Relaxed));

        publish_level(&level, &[0.0; 512]);
        let after_one_gap = f32::from_bits(level.load(Ordering::Relaxed));
        assert!(after_one_gap > 0.0 && after_one_gap < loud, "fall must be gradual, got {after_one_gap}");
    }

    #[test]
    fn stereo_is_folded_to_one_channel() {
        // Left and right averaged, not interleaved through to the recogniser.
        assert_eq!(downmix_f32(&[1.0, 0.0, 0.5, 0.5], 2), vec![0.5, 0.5]);
    }
}
