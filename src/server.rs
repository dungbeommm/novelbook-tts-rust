//! Minimal HTTP server (std-only) for demos / HF Spaces:
//!   GET  /                  -> demo page (form + audio player)
//!   GET  /v1/models         -> {"data":[{"id": engine}, ...]}
//!   POST /v1/audio/speech   -> OpenAI-compatible: {"model","input","voice"}
//!                              returns audio/wav
//! Requests are serialized (engines load per request and are not shared).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Mutex;

static LOCK: Mutex<()> = Mutex::new(());

const PAGE: &str = r#"<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NovelBook TTS — Rust</title>
<style>body{font-family:system-ui;max-width:640px;margin:2rem auto;padding:0 1rem}
textarea{width:100%;height:90px}select,input{margin:.3rem 0}button{padding:.5rem 1rem}</style>
</head><body>
<h2>NovelBook TTS — bản Rust</h2>
<label>Engine <select id="engine">
<option>korva</option><option>supertonic</option><option>vieneu-turbo</option>
<option>vieneu-nano</option><option>piper</option><option>vifast</option>
</select></label><br>
<label>Giọng <input id="voice" placeholder="(mặc định của engine)"></label><br>
<textarea id="text">Xin chào, đây là bản Rust của module NovelBook TTS.</textarea><br>
<button id="go">Đọc</button> <span id="status"></span><br><br>
<audio id="player" controls style="width:100%"></audio>
<script>
document.getElementById('go').onclick = async () => {
  const st = document.getElementById('status'); st.textContent = 'Đang tạo tiếng... (lần đầu mỗi engine sẽ tải model, hơi lâu)';
  try {
    const r = await fetch('/v1/audio/speech', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({model: engine.value, input: text.value, voice: voice.value || undefined})});
    if (!r.ok) { st.textContent = 'Lỗi: ' + await r.text(); return; }
    const blob = await r.blob();
    player.src = URL.createObjectURL(blob); player.play(); st.textContent = 'Xong.';
  } catch(e) { st.textContent = 'Lỗi: ' + e; }
};
</script></body></html>"#;

fn respond(stream: &mut std::net::TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle(mut stream: std::net::TcpStream) {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = pos + 4;
                    break;
                }
                if buf.len() > 65536 {
                    return;
                }
            }
            Err(_) => return,
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("").to_string();
    // Strip any query string (HF's embed iframe adds ?__theme=... etc.)
    let path = raw_path.split('?').next().unwrap_or("").to_string();
    let content_length: usize = head
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    let mut body: Vec<u8> = buf[header_end..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }

    match (method.as_str(), path.as_str()) {
        ("GET", "/") => respond(&mut stream, "200 OK", "text/html; charset=utf-8", PAGE.as_bytes()),
        ("GET", "/v1/models") => {
            let models: Vec<String> = crate::ENGINES
                .iter()
                .map(|e| format!("{{\"id\":\"{e}\",\"object\":\"model\"}}"))
                .collect();
            let json = format!("{{\"object\":\"list\",\"data\":[{}]}}", models.join(","));
            respond(&mut stream, "200 OK", "application/json", json.as_bytes());
        }
        ("POST", "/v1/audio/speech") => {
            let req: serde_json::Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return respond(&mut stream, "400 Bad Request", "text/plain", format!("bad json: {e}").as_bytes());
                }
            };
            let model = req["model"].as_str().unwrap_or("korva").to_string();
            let input = req["input"].as_str().unwrap_or("").to_string();
            let voice = req["voice"].as_str().map(|s| s.to_string());
            let lang = req["language"].as_str().unwrap_or("vi").to_string();
            if input.trim().is_empty() {
                return respond(&mut stream, "400 Bad Request", "text/plain", b"input is empty");
            }
            let _guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
            match crate::synthesize(&model, &input, voice.as_deref(), &lang) {
                Ok(res) => match crate::audio::wav_bytes(&res.samples, res.sample_rate) {
                    Ok(wav) => respond(&mut stream, "200 OK", "audio/wav", &wav),
                    Err(e) => respond(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
                },
                Err(e) => respond(&mut stream, "500 Internal Server Error", "text/plain", e.as_bytes()),
            }
        }
        _ => respond(&mut stream, "404 Not Found", "text/plain", b"not found"),
    }
}

pub fn serve(port: u16) -> i32 {
    let listener = match TcpListener::bind(("0.0.0.0", port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {port}: {e}");
            return 1;
        }
    };
    println!("novelbook-tts serving on 0.0.0.0:{port}");
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                std::thread::spawn(move || handle(s));
            }
            Err(_) => continue,
        }
    }
    0
}
