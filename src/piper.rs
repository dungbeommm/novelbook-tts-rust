//! Piper (VITS) backend — Rust port of the Python module's Piper path.
//! Plain `.onnx` voices only (the bucket's per-voice zips hold encrypted
//! `VMD1` containers for the vBook app; the same bucket stores plain
//! voices under `tts/piper/models/<voice>/`, and those are what we load).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::value::TensorRef;

use crate::download;
use crate::espeak;

pub const BUCKET_VOICES: &[&str] = &[
    "ngochuyen",
    "kinhphat",
    "taian4",
    "thientam",
    "vunga",
    "calmwoman3688",
    "vais1000medium",
];

pub fn check_not_encrypted(model_path: &Path) -> Result<(), String> {
    let mut buf = [0u8; 4];
    use std::io::Read;
    std::fs::File::open(model_path)
        .map_err(|e| e.to_string())?
        .read_exact(&mut buf)
        .map_err(|e| e.to_string())?;
    if &buf == b"VMD1" || &buf == b"VFT1" {
        return Err(format!(
            "{} is an encrypted .vmodel container for the vBook app and cannot run outside it. \
             Use the plain .onnx voice from tts/piper/models/<voice>/ in the bucket.",
            model_path.display()
        ));
    }
    Ok(())
}

pub fn fetch_voice(voice: &str) -> Result<(PathBuf, PathBuf), String> {
    // bucket layout: tts/piper/models/<voice>/<file>.onnx (+ .onnx.json)
    let root = download::cache_root();
    let dir_rel = format!("tts/piper/models/{voice}");
    // The exact filename varies per voice; the Python module resolved it from
    // the bucket listing — we probe the known listing captured in the catalog.
    let listing = crate::catalog::piper_model_files();
    let file = listing
        .get(voice)
        .ok_or_else(|| format!("unknown piper voice: {voice}"))?;
    let model = download::bucket_file(&format!("{dir_rel}/{file}"), &root)?;
    let config = download::bucket_file(&format!("{dir_rel}/{file}.json"), &root)?;
    Ok((model, config))
}

pub struct PiperEngine {
    pub name: String,
    pub voice_name: String,
    pub sample_rate: u32,
    session: Session,
    phoneme_id_map: HashMap<String, Vec<i64>>,
    espeak_voice: String,
    num_speakers: i64,
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
    has_sid: bool,
}

impl PiperEngine {
    pub fn load(voice: &str) -> Result<Self, String> {
        let (model, config) = fetch_voice(voice)?;
        Self::from_files(&model, &config, voice)
    }

    pub fn from_files(model_path: &Path, config_path: &Path, voice_name: &str) -> Result<Self, String> {
        check_not_encrypted(model_path)?;
        let cfg_text = std::fs::read_to_string(config_path).map_err(|e| e.to_string())?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_text).map_err(|e| e.to_string())?;
        let mut phoneme_id_map = HashMap::new();
        if let Some(obj) = cfg["phoneme_id_map"].as_object() {
            for (k, v) in obj {
                let ids: Vec<i64> = v
                    .as_array()
                    .map(|a| a.iter().map(|x| x.as_i64().unwrap_or(0)).collect())
                    .unwrap_or_default();
                phoneme_id_map.insert(k.clone(), ids);
            }
        }
        let session = crate::ort_env::build_session(model_path, None)?;
        let has_sid = session
            .inputs()
            .iter()
            .any(|i| i.name() == "sid");
        Ok(Self {
            name: "piper".to_string(),
            voice_name: voice_name.to_string(),
            sample_rate: cfg["audio"]["sample_rate"].as_u64().unwrap_or(22050) as u32,
            session,
            phoneme_id_map,
            espeak_voice: cfg["espeak"]["voice"].as_str().unwrap_or("en").to_string(),
            num_speakers: cfg["num_speakers"].as_i64().unwrap_or(1),
            noise_scale: cfg["inference"]["noise_scale"].as_f64().unwrap_or(0.667) as f32,
            length_scale: cfg["inference"]["length_scale"].as_f64().unwrap_or(1.0) as f32,
            noise_w: cfg["inference"]["noise_w"].as_f64().unwrap_or(0.8) as f32,
            has_sid,
        })
    }

    pub fn voices(&self) -> Vec<String> {
        vec![self.voice_name.clone()]
    }

    fn phonemes_to_ids(&self, phonemes: &[String]) -> Vec<i64> {
        let pad_id = self.phoneme_id_map.get("_").map(|v| v[0]).unwrap_or(0);
        let bos_id = self.phoneme_id_map.get("^").map(|v| v[0]).unwrap_or(1);
        let eos_id = self.phoneme_id_map.get("$").map(|v| v[0]).unwrap_or(2);
        let mut ids = vec![bos_id];
        for ph in phonemes {
            ids.push(pad_id);
            if let Some(mapped) = self.phoneme_id_map.get(ph) {
                ids.extend(mapped.iter().copied());
            }
        }
        ids.push(pad_id);
        ids.push(eos_id);
        ids
    }

    fn synthesize_sentence(&mut self, phonemes: &[String], speaker_id: i64) -> Result<Vec<f32>, String> {
        let ids = self.phonemes_to_ids(phonemes);
        let n = ids.len();
        let x = Array2::from_shape_vec((1, n), ids).map_err(|e| e.to_string())?.into_dyn();
        let x_lengths = Array1::from(vec![n as i64]).into_dyn();
        let scales = Array1::from(vec![self.noise_scale, self.length_scale, self.noise_w]).into_dyn();
        let sid = Array1::from(vec![speaker_id]).into_dyn();
        let mut inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
            ("input", TensorRef::from_array_view(x.view()).map_err(|e| e.to_string())?.into()),
            ("input_lengths", TensorRef::from_array_view(x_lengths.view()).map_err(|e| e.to_string())?.into()),
            ("scales", TensorRef::from_array_view(scales.view()).map_err(|e| e.to_string())?.into()),
        ];
        if self.has_sid && self.num_speakers > 1 {
            inputs.push(("sid", TensorRef::from_array_view(sid.view()).map_err(|e| e.to_string())?.into()));
        }
        let outputs = self.session.run(inputs).map_err(|e| format!("piper run: {e}"))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        Ok(data.to_vec())
    }

    pub fn synthesize(&mut self, text: &str, speaker_id: i64) -> Result<(Vec<f32>, u32, String), String> {
        let sentences = espeak::phonemize(&self.espeak_voice, text)?;
        let mut samples: Vec<f32> = Vec::new();
        for (i, sentence) in sentences.iter().enumerate() {
            if sentence.is_empty() {
                continue;
            }
            let wav = self.synthesize_sentence(sentence, speaker_id)?;
            if i > 0 {
                samples.extend(std::iter::repeat(0.0).take((0.2 * self.sample_rate as f32) as usize));
            }
            samples.extend(wav);
        }
        Ok((samples, self.sample_rate, self.voice_name.clone()))
    }
}
