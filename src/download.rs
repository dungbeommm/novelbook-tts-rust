//! Verified file downloads (Content-Length checked, retried) — the Python
//! module learned the hard way that a silently truncated ONNX file loads as
//! a corrupt graph, so every fetch here verifies the byte count.

use std::io::Read;
use std::path::{Path, PathBuf};

pub fn cache_root() -> PathBuf {
    if let Ok(d) = std::env::var("NOVELBOOK_TTS_CACHE") {
        return PathBuf::from(d);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".cache").join("novelbook-tts-rs")
}

pub fn ensure_file(url: &str, dest: &Path) -> Result<PathBuf, String> {
    if dest.exists() && std::fs::metadata(dest).map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(dest.to_path_buf());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = dest.with_extension("part");
    let mut last_err = String::new();
    for _ in 0..3 {
        match download_once(url, &tmp) {
            Ok(()) => {
                std::fs::rename(&tmp, dest).map_err(|e| e.to_string())?;
                return Ok(dest.to_path_buf());
            }
            Err(e) => {
                last_err = e;
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    Err(format!("download failed after 3 tries: {url}: {last_err}"))
}

fn agent() -> &'static ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT.get_or_init(|| {
        // Platform verifier: trust the OS cert store (works behind
        // TLS-intercepting proxies where webpki roots fail).
        let tls = ureq::tls::TlsConfig::builder()
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .build();
        ureq::Agent::config_builder()
            .tls_config(tls)
            .build()
            .new_agent()
    })
}

fn download_once(url: &str, tmp: &Path) -> Result<(), String> {
    let mut resp = agent()
        .get(url)
        .header("User-Agent", "novelbook-tts-rs/0.1")
        .call()
        .map_err(|e| e.to_string())?;
    let expected: Option<u64> = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok());
    let mut file = std::fs::File::create(tmp).map_err(|e| e.to_string())?;
    let mut reader = resp.body_mut().as_reader();
    let written = std::io::copy(&mut reader, &mut file).map_err(|e| e.to_string())?;
    if let Some(exp) = expected {
        if written != exp {
            return Err(format!("truncated download: {written} != {exp} bytes"));
        }
    }
    Ok(())
}

pub fn hf_file(repo: &str, rel: &str, dest_root: &Path) -> Result<PathBuf, String> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/{rel}");
    ensure_file(&url, &dest_root.join(rel))
}

pub const BUCKET_RESOLVE: &str = "https://huggingface.co/buckets/uri410/NovelBook_Cloud/resolve";

pub fn bucket_file(rel: &str, dest_root: &Path) -> Result<PathBuf, String> {
    let url = format!("{BUCKET_RESOLVE}/{rel}");
    ensure_file(&url, &dest_root.join("bucket").join(rel))
}
