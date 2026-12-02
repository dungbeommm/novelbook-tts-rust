//! Shared ONNX Runtime environment (ort rc.15 is `load-dynamic`: the
//! runtime library is loaded from a dylib at startup).
//!
//! Dylib resolution order: `$ORT_DYLIB_PATH`, `$NOVELBOOK_TTS_ORT_DYLIB`,
//! `<exe dir>/ort-lib/libonnxruntime.so`, `<exe dir>/libonnxruntime.so`,
//! `./ort-lib/libonnxruntime.so`. The repo ships `ort-lib/libonnxruntime.so`
//! (extracted from the official onnxruntime 1.31.0 wheel).

use std::path::PathBuf;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;

static ENV: OnceLock<Environment> = OnceLock::new();

fn dylib_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for var in ["ORT_DYLIB_PATH", "NOVELBOOK_TTS_ORT_DYLIB"] {
        if let Ok(p) = std::env::var(var) {
            if !p.is_empty() {
                out.push(PathBuf::from(p));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("ort-lib").join("libonnxruntime.so"));
            out.push(dir.join("libonnxruntime.so"));
        }
    }
    out.push(PathBuf::from("ort-lib/libonnxruntime.so"));
    out
}

pub fn environment() -> Result<&'static Environment, String> {
    if let Some(e) = ENV.get() {
        return Ok(e);
    }
    let mut last_err = String::new();
    for cand in dylib_candidates() {
        if !cand.is_file() {
            continue;
        }
        match ort::init_from(&cand) {
            Ok(builder) => match builder.with_name("novelbook-tts").build() {
                Ok(env) => return Ok(ENV.get_or_init(|| env)),
                Err(e) => last_err = format!("ORT init ({}): {e}", cand.display()),
            },
            Err(e) => last_err = format!("ORT load ({}): {e}", cand.display()),
        }
    }
    Err(format!(
        "could not load ONNX Runtime dylib (set ORT_DYLIB_PATH to libonnxruntime.so): {last_err}"
    ))
}

pub fn build_session(path: &std::path::Path, intra_threads: Option<usize>) -> Result<Session, String> {
    let env = environment()?;
    let mut builder = Session::builder(env).map_err(|e| e.to_string())?;
    if let Some(n) = intra_threads {
        builder = builder.with_intra_threads(n).map_err(|e| e.to_string())?;
    }
    builder.commit_from_file(path).map_err(|e| e.to_string())
}
