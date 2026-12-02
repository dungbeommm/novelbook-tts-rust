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
<label>Giọng <select id="voice"><option value="">(mặc định của engine)</option></select></label><br>
<textarea id="text">Xin chào, đây là bản Rust của module NovelBook TTS.</textarea><br>
<button id="go">Đọc</button> <span id="status"></span><br><br>
<audio id="player" controls style="width:100%"></audio>
<script>
async function loadVoices() {
  const sel = document.getElementById('voice');
  sel.innerHTML = '<option value="">(mặc định của engine)</option>';
  try {
    const r = await fetch('/v1/voices?engine=' + encodeURIComponent(engine.value));
    const d = await r.json();
    for (const v of d.voices) {
      const o = document.createElement('option');
      o.value = v.id; o.textContent = v.name;
      sel.appendChild(o);
    }
  } catch(e) {}
}
document.getElementById('engine').onchange = loadVoices;
loadVoices();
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

/// Run `novelbook-tts say ...` in a fresh child process and return the WAV.
fn synthesize_subprocess(
    engine: &str,
    text: &str,
    voice: Option<&str>,
    lang: &str,
) -> Result<Vec<u8>, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out_path = std::env::temp_dir().join(format!("novelbook-tts-{}-{stamp}.wav", std::process::id()));
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["say", "--engine", engine, "--text", text, "--lang", lang, "--out"])
        .arg(&out_path);
    if let Some(v) = voice {
        if !v.is_empty() {
            cmd.args(["--voice", v]);
        }
    }
    let output = cmd.output().map_err(|e| e.to_string())?;
    let result = if output.status.success() {
        std::fs::read(&out_path).map_err(|e| e.to_string())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(if stderr.is_empty() {
            format!("synthesis failed ({})", output.status)
        } else {
            stderr
        })
    };
    let _ = std::fs::remove_file(&out_path);
    result
}

fn urldecode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Full voice list per engine as (id, display name) pairs.
fn voices_for(engine: &str) -> Result<Vec<(String, String)>, String> {
    fn pairs(ids: &[&str]) -> Vec<(String, String)> {
        ids.iter().map(|s| (s.to_string(), s.to_string())).collect()
    }
    match engine {
        "korva" => Ok(pairs(&[
            "bao_kim", "gia_bao", "hoang_nam", "huu_dat", "khanh_vy", "ngoc_huyen",
            "phuong_linh", "quang_huy", "quynh_nhu", "thanh_phong",
        ])),
        "supertonic" => Ok(pairs(&[
            "F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5",
        ])),
        "piper" => {
            let mut keys: Vec<String> = crate::catalog::piper_model_files().keys().cloned().collect();
            keys.sort();
            Ok(keys.into_iter().map(|k| (k.clone(), k)).collect())
        }
        "vifast" => Ok(pairs(&["ngochuyen"])),
        "vieneu-turbo" => {
            let (voices, _) = crate::vieneu_turbo::load_preset_voices(1024)?;
            let mut names: Vec<String> = voices.keys().cloned().collect();
            names.sort();
            Ok(names.into_iter().map(|n| (n.clone(), n)).collect())
        }
        "vieneu-nano" => Ok(crate::vieneu_nano::voice_list()),
        other => Err(format!("unknown engine: {other}")),
    }
}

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
    // Split off any query string (HF's embed iframe adds ?__theme=... etc.)
    let (path, query) = match raw_path.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_path.clone(), String::new()),
    };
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
        ("GET", "/v1/voices") => {
            let engine = query
                .split('&')
                .find_map(|kv| kv.split_once('=').and_then(|(k, v)| (k == "engine").then(|| v.to_string())))
                .unwrap_or_else(|| "korva".to_string());
            let engine = urldecode(&engine);
            match voices_for(&engine) {
                Ok(voices) => {
                    let items: Vec<String> = voices
                        .iter()
                        .map(|(id, name)| {
                            format!(
                                "{{\"id\":{},\"name\":{}}}",
                                serde_json::Value::String(id.clone()),
                                serde_json::Value::String(name.clone())
                            )
                        })
                        .collect();
                    let json = format!(
                        "{{\"engine\":{},\"voices\":[{}]}}",
                        serde_json::Value::String(engine),
                        items.join(",")
                    );
                    respond(&mut stream, "200 OK", "application/json", json.as_bytes());
                }
                Err(e) => respond(&mut stream, "400 Bad Request", "text/plain", e.as_bytes()),
            }
        }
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
            // Synthesize in a child process: ONNX Runtime allows only ONE
            // environment per process, and the upstream ViFast engine creates
            // its own — in-process mixing breaks whichever engine runs second.
            match synthesize_subprocess(&model, &input, voice.as_deref(), &lang) {
                Ok(wav) => respond(&mut stream, "200 OK", "audio/wav", &wav),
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
