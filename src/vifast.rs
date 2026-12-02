//! ViFast backend.
//!
//! With feature `vifast-upstream`, synthesis runs through the upstream
//! project's own Rust engine (`vifasttts-engine` + `vifasttts-ort` from
//! vifast-oss/ViFastTts) — ViFast is the one engine whose production
//! runtime is already Rust (their Python engine is a port of it).
//!
//! Without the feature, this module explains how to enable it; the plain
//! ONNX pair (acoustic.onnx + vocoder.onnx, e.g. HF
//! `dvchd/vifasttts-ngochuyen-small`) is consumed by that engine.

#[cfg(feature = "vifast-upstream")]
mod upstream {
    use std::path::PathBuf;

    pub fn synthesize(text: &str, voice: Option<&str>) -> Result<(Vec<f32>, u32, String), String> {
        let voice = voice.unwrap_or("ngochuyen").to_string();
        let dir = model_dir(&voice)?;
        let bundle = vifasttts_ort::load_paths(
            dir.join("onnx").join("acoustic.onnx"),
            dir.join("onnx").join("vocoder.onnx"),
        )
        .map_err(|e| format!("vifast load_paths: {e}"))?;
        let mut engine = vifasttts_engine::SynthesisEngine::new(
            bundle.acoustic,
            bundle.vocoder,
            bundle.info,
        );
        let options = vifasttts_engine::SynthesisOptions::default();
        let result = futures::executor::block_on(engine.synthesize(text, &options))
            .map_err(|e| format!("vifast synthesize: {e}"))?;
        Ok((result.waveform, result.sample_rate, voice))
    }

    fn model_dir(voice: &str) -> Result<PathBuf, String> {
        // plain ONNX pair from HF dvchd/vifasttts-<voice>-small
        let root = crate::download::cache_root().join(format!("vifast-{voice}"));
        let repo = format!("dvchd/vifasttts-{voice}-small");
        crate::download::hf_file(&repo, "onnx/acoustic.onnx", &root)?;
        crate::download::hf_file(&repo, "onnx/vocoder.onnx", &root)?;
        Ok(root)
    }
}

#[cfg(feature = "vifast-upstream")]
pub fn synthesize(text: &str, voice: Option<&str>) -> Result<(Vec<f32>, u32, String), String> {
    upstream::synthesize(text, voice)
}

#[cfg(not(feature = "vifast-upstream"))]
pub fn synthesize(_text: &str, _voice: Option<&str>) -> Result<(Vec<f32>, u32, String), String> {
    Err(
        "vifast engine not compiled in: rebuild with `--features vifast-upstream` \
         (uses the upstream ViFastTts Rust engine crates)"
            .to_string(),
    )
}
