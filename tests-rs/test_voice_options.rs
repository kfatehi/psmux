// The `voice*` options: config file → AppState → the wire the client reads.
//
// Push-to-talk is configured in `.psmux.conf`, not the environment. That is not a style choice:
// an environment variable has to be exported before the session starts, in every shell that
// might start one, and a feature you have to remember to switch on is one you do not have. The
// options default to working — `voice on`, `voice-key space` — so a fresh install talks.
//
// The client is a separate process from the server, and `set -g` is a server command. So the
// values travel over the render-state JSON like every other client-side option. These tests pin
// both halves of that trip, because a value that parses correctly and never reaches the client
// is indistinguishable from one that was never set.

use super::*;

fn mock_app() -> AppState {
    AppState::new("voice_option_probe".to_string())
}

/// The wire the client reads: the JSON object the server appends the voice options to.
fn dumped(app: &AppState) -> String {
    let mut buf = String::from("{\"layout\":null}");
    crate::server::helpers::append_voice_json(&mut buf, app);
    buf
}

#[test]
fn voice_is_on_by_default_with_space_as_the_key() {
    let app = mock_app();
    assert!(app.voice, "a feature you must remember to switch on is one you do not have");
    assert_eq!(app.voice_key, "space");
    assert_eq!(app.voice_hold_time_ms, 250);
    assert_eq!(app.voice_url, "", "empty means the client resolves it, not that it is broken");
}

#[test]
fn the_config_file_can_set_every_voice_option() {
    let mut app = mock_app();
    parse_config_content(&mut app, "set -g voice off\nset -g voice-key F9\nset -g voice-hold-time 400\nset -g voice-url http://box.local:9000\n");
    assert!(!app.voice);
    assert_eq!(app.voice_key, "F9");
    assert_eq!(app.voice_hold_time_ms, 400);
    assert_eq!(app.voice_url, "http://box.local:9000");
}

#[test]
fn a_hold_time_that_is_not_a_number_leaves_the_default_alone() {
    // Better a working default than a zero-millisecond threshold, which would make every space
    // in the file a hold and the space bar unusable for typing.
    let mut app = mock_app();
    parse_config_content(&mut app, "set -g voice-hold-time soon\n");
    assert_eq!(app.voice_hold_time_ms, 250);
}

#[test]
fn the_options_reach_the_client_over_the_wire() {
    let mut app = mock_app();
    parse_config_content(&mut app, "set -g voice-key f9\nset -g voice-hold-time 400\n");
    let json = dumped(&app);
    assert!(json.contains("\"voice\":true"), "got {json}");
    assert!(json.contains("\"voice_key\":\"f9\""), "got {json}");
    assert!(json.contains("\"voice_hold_time\":400"), "got {json}");
    assert!(json.contains("\"voice_url\":\"\""), "got {json}");
    assert!(json.starts_with('{') && json.ends_with('}'), "must stay one object: {json}");
}

#[test]
fn a_url_with_quotes_in_it_cannot_break_the_frame() {
    // The whole render state travels in this object. An unescaped character here does not
    // corrupt the voice options, it corrupts the frame, and the client's parse of everything
    // else fails with it.
    let mut app = mock_app();
    app.voice_url = "http://a\"b\\c".to_string();
    let json = dumped(&app);
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("must stay parseable");
    assert_eq!(parsed["voice_url"], "http://a\"b\\c");
}

#[test]
fn appending_to_something_that_is_not_an_object_is_a_no_op() {
    // The helper runs on the render path after several other appenders. If an earlier one left
    // the buffer mid-write, adding fields would produce a frame nobody can parse.
    let app = mock_app();
    let mut buf = String::from("not json");
    crate::server::helpers::append_voice_json(&mut buf, &app);
    assert_eq!(buf, "not json");
}
