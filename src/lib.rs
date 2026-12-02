//! novelbook-tts (Rust) — one API for every TTS engine in Young's
//! `uri410/NovelBook_Cloud` bucket catalog:
//!
//!   korva / supertonic — Supertonic-family ONNX pipeline (this crate)
//!   vieneu-turbo       — VieNeu v3 Turbo, torch-free ONNX "lite" engine port
//!   vieneu-nano        — VieNeu v3 Nano ONNX flow-matching port
//!   piper              — VITS via ONNX + libespeak-ng phonemizer
//!   vifast             — upstream Rust engine (feature `vifast-upstream`)
//!
//! This is the Rust port of the Python `novelbook_tts` module; model files
//! are the upstream ONNX packages (the bucket zips hold MNN / encrypted
//! `.vmodel` containers for the vBook Android app and cannot run outside
//! it — same conclusion as the Python module).

pub mod audio;
pub mod catalog;
pub mod server;
pub mod ort_env;
pub mod download;
pub mod espeak;
pub mod npz;
pub mod piper;
pub mod supertonic;
pub mod vieneu_g2p;
pub mod vieneu_nano;
pub mod vieneu_turbo;
pub mod vifast;

pub struct SynthResult {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub engine: String,
    pub voice: String,
}

/// Engine names accepted by [`synthesize`].
pub const ENGINES: &[&str] = &[
    "korva",
    "supertonic",
    "vieneu-turbo",
    "vieneu-nano",
    "piper",
    "vifast",
];

/// One-shot synthesis with default options. `voice` semantics per engine:
/// korva/supertonic — style name (e.g. "F1", "bao_kim"); piper — bucket
/// voice id (e.g. "ngochuyen"); vieneu-* — preset voice name; vifast —
/// voice id of the model pair (e.g. "ngochuyen").
pub fn synthesize(
    engine: &str,
    text: &str,
    voice: Option<&str>,
    lang: &str,
) -> Result<SynthResult, String> {
    match engine {
        "korva" | "supertonic" => {
            let v = voice.unwrap_or(if engine == "korva" { "bao_kim" } else { "F1" });
            let mut e = supertonic::SupertonicEngine::load(engine, &[v.to_string()])?;
            let (samples, sr, voice) = e.synthesize(text, Some(v), lang, 1.05, 42)?;
            Ok(SynthResult { samples, sample_rate: sr, engine: engine.into(), voice })
        }
        "piper" => {
            let v = voice.unwrap_or("ngochuyen");
            let mut e = piper::PiperEngine::load(v)?;
            let (samples, sr, voice) = e.synthesize(text, 0)?;
            Ok(SynthResult { samples, sample_rate: sr, engine: "piper".into(), voice })
        }
        "vieneu-nano" => {
            let mut e = vieneu_nano::VieneuNanoEngine::load()?;
            let (samples, sr, voice) = e.synthesize(text, voice)?;
            Ok(SynthResult { samples, sample_rate: sr, engine: "vieneu-nano".into(), voice })
        }
        "vieneu-turbo" => {
            let mut e = vieneu_turbo::VieneuTurboEngine::load()?;
            let (samples, sr, voice) = e.synthesize(text, voice)?;
            Ok(SynthResult { samples, sample_rate: sr, engine: "vieneu-turbo".into(), voice })
        }
        "vifast" => {
            let (samples, sr, voice) = vifast::synthesize(text, voice)?;
            Ok(SynthResult { samples, sample_rate: sr, engine: "vifast".into(), voice })
        }
        other => Err(format!("unknown engine: {other}")),
    }
}
