//! Supertonic-family backend (Rust port of the Python module's
//! `engines/supertonic.py`, itself adapted from Supertone's official
//! reference `py/helper.py`, MIT): runs BOTH Supertonic 3 and Korva —
//! identical ONNX graph signatures and voice-style JSON format.
//!
//! Pipeline: duration_predictor -> text_encoder -> vector_estimator
//! (flow matching, `total_step` steps) -> vocoder.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2, Array3, ArrayD, IxDyn};
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::value::TensorRef;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use unicode_normalization::UnicodeNormalization;

use crate::download;

pub const AVAILABLE_LANGS: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr",
    "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk",
    "vi", "na",
];

const HF_REPOS: &[(&str, &str)] = &[
    ("supertonic", "Supertone/supertonic-3"),
    ("korva", "dogenthq/KorvaTTS"),
];

const MODEL_FILES: &[&str] = &[
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
];

pub fn fetch_model(engine: &str, voices: &[String]) -> Result<PathBuf, String> {
    let repo = HF_REPOS
        .iter()
        .find(|(n, _)| *n == engine)
        .map(|(_, r)| *r)
        .ok_or_else(|| format!("unknown supertonic-family engine: {engine}"))?;
    let root = download::cache_root().join(engine);
    for rel in MODEL_FILES {
        download::hf_file(repo, rel, &root)?;
    }
    for v in voices {
        download::hf_file(repo, &format!("voice_styles/{v}.json"), &root)?;
    }
    Ok(root)
}

fn length_to_mask(lengths: &[i64], max_len: Option<usize>) -> Array3<f32> {
    let max_len = max_len.unwrap_or_else(|| *lengths.iter().max().unwrap_or(&0) as usize);
    let mut mask = Array3::<f32>::zeros((lengths.len(), 1, max_len));
    for (i, &l) in lengths.iter().enumerate() {
        for j in 0..(l as usize).min(max_len) {
            mask[[i, 0, j]] = 1.0;
        }
    }
    mask
}

const ABBREVIATIONS: &[&str] = &[
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Ph.D.", "etc.", "e.g.", "i.e.", "vs.",
    "Inc.", "Ltd.", "Co.", "Corp.", "St.", "Ave.", "Blvd.",
];

/// Sentence-aware chunking (approximation of the reference regex splitter:
/// split after [.!?] + whitespace, except after known abbreviations and
/// single-capital initials like "A.").
pub fn chunk_text(text: &str, max_len: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    for paragraph in text.trim().split("\n\n") {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() {
            continue;
        }
        let sentences = split_sentences(paragraph);
        let mut current = String::new();
        for s in sentences {
            if current.chars().count() + s.chars().count() + 1 <= max_len {
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(&s);
            } else {
                if !current.is_empty() {
                    chunks.push(current.trim().to_string());
                }
                current = s;
            }
        }
        if !current.is_empty() {
            chunks.push(current.trim().to_string());
        }
    }
    chunks
}

fn split_sentences(paragraph: &str) -> Vec<String> {
    let chars: Vec<char> = paragraph.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if (c == '.' || c == '!' || c == '?')
            && i + 1 < chars.len()
            && chars[i + 1].is_whitespace()
        {
            // word ending at i (inclusive)
            let mut j = i;
            let mut word = String::new();
            while j > 0 && !chars[j - 1].is_whitespace() {
                j -= 1;
                word.insert(0, chars[j]);
            }
            word.push(c);
            let is_abbrev = ABBREVIATIONS.iter().any(|a| word.ends_with(a));
            let is_initial = {
                let w: Vec<char> = word.chars().collect();
                w.len() == 2 && w[0].is_uppercase() && w[1] == '.'
            };
            if !is_abbrev && !is_initial {
                let sentence: String = chars[start..=i].iter().collect();
                out.push(sentence.trim().to_string());
                start = i + 1;
            }
        }
        i += 1;
    }
    if start < chars.len() {
        let rest: String = chars[start..].iter().collect();
        if !rest.trim().is_empty() {
            out.push(rest.trim().to_string());
        }
    }
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

fn is_emoji(c: char) -> bool {
    let u = c as u32;
    matches!(u,
        0x1F600..=0x1F64F | 0x1F300..=0x1F5FF | 0x1F680..=0x1F6FF | 0x1F700..=0x1F77F
        | 0x1F780..=0x1F7FF | 0x1F800..=0x1F8FF | 0x1F900..=0x1F9FF | 0x1FA00..=0x1FA6F
        | 0x1FA70..=0x1FAFF | 0x2600..=0x26FF | 0x2700..=0x27BF | 0x1F1E6..=0x1F1FF)
        || matches!(c, '♥' | '☆' | '♡' | '©' | '\\')
}

pub struct UnicodeProcessor {
    indexer: Vec<i64>,
}

impl UnicodeProcessor {
    pub fn new(indexer_path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(indexer_path).map_err(|e| e.to_string())?;
        let indexer: Vec<i64> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        Ok(Self { indexer })
    }

    fn preprocess(&self, text: &str, lang: &str) -> Result<String, String> {
        let mut text: String = text.nfkd().filter(|&c| !is_emoji(c)).collect();
        for (k, v) in [
            ("–", "-"),
            ("‑", "-"),
            ("—", "-"),
            ("_", " "),
            ("\u{201c}", "\""),
            ("\u{201d}", "\""),
            ("\u{2018}", "'"),
            ("\u{2019}", "'"),
            ("´", "'"),
            ("`", "'"),
            ("[", " "),
            ("]", " "),
            ("|", " "),
            ("/", " "),
            ("#", " "),
            ("→", " "),
            ("←", " "),
        ] {
            text = text.replace(k, v);
        }
        for (k, v) in [("@", " at "), ("e.g.,", "for example, "), ("i.e.,", "that is, ")] {
            text = text.replace(k, v);
        }
        for (k, v) in [
            (" ,", ","),
            (" .", "."),
            (" !", "!"),
            (" ?", "?"),
            (" ;", ";"),
            (" :", ":"),
            (" '", "'"),
        ] {
            text = text.replace(k, v);
        }
        while text.contains("\"\"") {
            text = text.replace("\"\"", "\"");
        }
        while text.contains("''") {
            text = text.replace("''", "'");
        }
        text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        const TERMINALS: &[char] = &[
            '.', '!', '?', ';', ':', ',', '\'', '"', ')', ']', '}', '…', '。', '」', '』', '】',
            '〉', '》', '›', '»',
        ];
        if !text.chars().last().map(|c| TERMINALS.contains(&c)).unwrap_or(false) {
            text.push('.');
        }
        if !AVAILABLE_LANGS.contains(&lang) {
            return Err(format!("Invalid language: {lang}"));
        }
        Ok(format!("<{lang}>{text}</{lang}>"))
    }

    /// Returns (text_ids [1, L] i64, text_mask [1, 1, L] f32).
    pub fn encode(&self, text: &str, lang: &str) -> Result<(Array2<i64>, Array3<f32>), String> {
        let text = self.preprocess(text, lang)?;
        let chars: Vec<char> = text.chars().collect();
        let mut ids = Array2::<i64>::zeros((1, chars.len()));
        for (i, c) in chars.iter().enumerate() {
            let idx = self.indexer.get(*c as usize).copied().unwrap_or(0);
            ids[[0, i]] = idx;
        }
        let mask = length_to_mask(&[chars.len() as i64], None);
        Ok((ids, mask))
    }
}

#[derive(Clone)]
pub struct Style {
    pub ttl: ArrayD<f32>, // [1, 50, 256]
    pub dp: ArrayD<f32>,  // [1, 8, 16]
}

fn array_from_json(v: &serde_json::Value) -> Result<ArrayD<f32>, String> {
    let dims: Vec<usize> = v["dims"]
        .as_array()
        .ok_or("style dims missing")?
        .iter()
        .map(|d| d.as_u64().unwrap_or(0) as usize)
        .collect();
    fn flatten(v: &serde_json::Value, out: &mut Vec<f32>) {
        match v {
            serde_json::Value::Array(items) => {
                for it in items {
                    flatten(it, out);
                }
            }
            serde_json::Value::Number(n) => out.push(n.as_f64().unwrap_or(0.0) as f32),
            _ => {}
        }
    }
    let mut data: Vec<f32> = Vec::new();
    flatten(&v["data"], &mut data);
    if data.is_empty() {
        return Err("style data missing".into());
    }
    ArrayD::from_shape_vec(IxDyn(&dims), data).map_err(|e| e.to_string())
}

pub fn load_style(model_dir: &Path, voice: &str) -> Result<Style, String> {
    let json_path = model_dir.join("voice_styles").join(format!("{voice}.json"));
    if json_path.exists() {
        let text = std::fs::read_to_string(&json_path).map_err(|e| e.to_string())?;
        let style: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        return Ok(Style {
            ttl: array_from_json(&style["style_ttl"])?,
            dp: array_from_json(&style["style_dp"])?,
        });
    }
    let bin_path = model_dir.join("styles").join(format!("{voice}.bin"));
    if bin_path.exists() {
        let raw = std::fs::read(&bin_path).map_err(|e| e.to_string())?;
        let floats: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ttl = ArrayD::from_shape_vec(IxDyn(&[1, 50, 256]), floats[..50 * 256].to_vec())
            .map_err(|e| e.to_string())?;
        let dp = ArrayD::from_shape_vec(
            IxDyn(&[1, 8, 16]),
            floats[50 * 256..50 * 256 + 8 * 16].to_vec(),
        )
        .map_err(|e| e.to_string())?;
        return Ok(Style { ttl, dp });
    }
    Err(format!("voice style not found: {voice} in {}", model_dir.display()))
}

fn build_session(path: &Path) -> Result<Session, String> {
    crate::ort_env::build_session(path, None)
}

fn run_copy(
    sess: &mut Session,
    inputs: Vec<(&str, SessionInputValue<'_>)>,
) -> Result<Vec<(Vec<usize>, Vec<f32>)>, String> {
    let outputs = sess
        .run(inputs)
        .map_err(|e| format!("ort run failed: {e}"))?;
    let mut out = Vec::new();
    for i in 0..outputs.len() {
        let v = &outputs[i];
        let (shape, data) = v
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract f32 failed: {e}"))?;
        out.push((shape.iter().map(|&d| d as usize).collect(), data.to_vec()));
    }
    Ok(out)
}

pub struct SupertonicEngine {
    pub name: String,
    pub model_dir: PathBuf,
    pub sample_rate: u32,
    base_chunk_size: usize,
    chunk_compress_factor: usize,
    ldim: usize,
    pub total_step: usize,
    dp: Session,
    text_enc: Session,
    vector_est: Session,
    vocoder: Session,
    processor: UnicodeProcessor,
    styles: HashMap<String, Style>,
}

impl SupertonicEngine {
    pub fn new(model_dir: &Path, name: &str, total_step: Option<usize>) -> Result<Self, String> {
        let onnx_dir = model_dir.join("onnx");
        let cfg_text =
            std::fs::read_to_string(onnx_dir.join("tts.json")).map_err(|e| e.to_string())?;
        let cfgs: serde_json::Value =
            serde_json::from_str(&cfg_text).map_err(|e| e.to_string())?;
        Ok(Self {
            name: name.to_string(),
            model_dir: model_dir.to_path_buf(),
            sample_rate: cfgs["ae"]["sample_rate"].as_u64().unwrap_or(44100) as u32,
            base_chunk_size: cfgs["ae"]["base_chunk_size"].as_u64().unwrap_or(512) as usize,
            chunk_compress_factor: cfgs["ttl"]["chunk_compress_factor"]
                .as_u64()
                .unwrap_or(6) as usize,
            ldim: cfgs["ttl"]["latent_dim"].as_u64().unwrap_or(24) as usize,
            total_step: total_step.unwrap_or(if name == "korva" { 8 } else { 5 }),
            dp: build_session(&onnx_dir.join("duration_predictor.onnx"))?,
            text_enc: build_session(&onnx_dir.join("text_encoder.onnx"))?,
            vector_est: build_session(&onnx_dir.join("vector_estimator.onnx"))?,
            vocoder: build_session(&onnx_dir.join("vocoder.onnx"))?,
            processor: UnicodeProcessor::new(&onnx_dir.join("unicode_indexer.json"))?,
            styles: HashMap::new(),
        })
    }

    pub fn load(engine: &str, voices: &[String]) -> Result<Self, String> {
        let dir = fetch_model(engine, voices)?;
        Self::new(&dir, engine, None)
    }

    pub fn voices(&self) -> Vec<String> {
        let d = self.model_dir.join("voice_styles");
        if d.is_dir() {
            let mut v: Vec<String> = std::fs::read_dir(&d)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter_map(|e| {
                            e.file_name().to_str().and_then(|n| n.strip_suffix(".json").map(|s| s.to_string()))
                        })
                        .collect()
                })
                .unwrap_or_default();
            v.sort();
            return v;
        }
        let d = self.model_dir.join("styles");
        if d.is_dir() {
            let mut v: Vec<String> = std::fs::read_dir(&d)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter_map(|e| {
                            e.file_name().to_str().and_then(|n| n.strip_suffix(".bin").map(|s| s.to_string()))
                        })
                        .collect()
                })
                .unwrap_or_default();
            v.sort();
            return v;
        }
        Vec::new()
    }

    fn style(&mut self, voice: &str) -> Result<Style, String> {
        if let Some(s) = self.styles.get(voice) {
            return Ok(s.clone());
        }
        let s = load_style(&self.model_dir, voice)?;
        self.styles.insert(voice.to_string(), s.clone());
        Ok(s)
    }

    fn infer_chunk(
        &mut self,
        text: &str,
        lang: &str,
        style: &Style,
        speed: f32,
        seed: u64,
    ) -> Result<Vec<f32>, String> {
        let (text_ids, text_mask) = self.processor.encode(text, lang)?;
        let text_ids_d = text_ids.clone().into_dyn();
        let text_mask_d = text_mask.clone().into_dyn();
        let dur_out = run_copy(
            &mut self.dp,
            vec![
                ("text_ids", TensorRef::from_array_view(text_ids_d.view()).map_err(|e| e.to_string())?.into()),
                ("style_dp", TensorRef::from_array_view(style.dp.view()).map_err(|e| e.to_string())?.into()),
                ("text_mask", TensorRef::from_array_view(text_mask_d.view()).map_err(|e| e.to_string())?.into()),
            ],
        )?;
        let dur: Vec<f32> = dur_out[0].1.iter().map(|d| d / speed).collect();
        let text_ids_d = text_ids.into_dyn();
        let text_mask_d = text_mask.into_dyn();
        let enc_out = run_copy(
            &mut self.text_enc,
            vec![
                ("text_ids", TensorRef::from_array_view(text_ids_d.view()).map_err(|e| e.to_string())?.into()),
                ("style_ttl", TensorRef::from_array_view(style.ttl.view()).map_err(|e| e.to_string())?.into()),
                ("text_mask", TensorRef::from_array_view(text_mask_d.view()).map_err(|e| e.to_string())?.into()),
            ],
        )?;
        let (te_shape, te_data) = enc_out.into_iter().next().ok_or("text_encoder: no output")?;
        let text_emb = ArrayD::from_shape_vec(IxDyn(&te_shape), te_data).map_err(|e| e.to_string())?;

        let wav_len_max = dur.iter().fold(0f32, |a, &b| a.max(b)) * self.sample_rate as f32;
        let wav_lengths: Vec<i64> = dur
            .iter()
            .map(|d| (d * self.sample_rate as f32) as i64)
            .collect();
        let chunk = self.base_chunk_size * self.chunk_compress_factor;
        let latent_len = ((wav_len_max as usize) + chunk - 1) / chunk;
        let latent_dim = self.ldim * self.chunk_compress_factor;
        let latent_lengths: Vec<i64> = wav_lengths
            .iter()
            .map(|l| (l + chunk as i64 - 1) / chunk as i64)
            .collect();
        let latent_mask = length_to_mask(&latent_lengths, None).into_dyn();
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let normal = StandardNormal;
        let mut xt = Array3::<f32>::zeros((1, latent_dim, latent_len));
        for i in 0..latent_dim {
            for j in 0..latent_len {
                let v: f32 = normal.sample(&mut rng);
                xt[[0, i, j]] = v * latent_mask[[0, 0, j]];
            }
        }
        let mut xt_d = xt.into_dyn();
        let total = Array1::<f32>::from(vec![self.total_step as f32]).into_dyn();
        for step in 0..self.total_step {
            let cur = Array1::<f32>::from(vec![step as f32]).into_dyn();
            let out = run_copy(
                &mut self.vector_est,
                vec![
                    ("noisy_latent", TensorRef::from_array_view(xt_d.view()).map_err(|e| e.to_string())?.into()),
                    ("text_emb", TensorRef::from_array_view(text_emb.view()).map_err(|e| e.to_string())?.into()),
                    ("style_ttl", TensorRef::from_array_view(style.ttl.view()).map_err(|e| e.to_string())?.into()),
                    ("text_mask", TensorRef::from_array_view(text_mask_d.view()).map_err(|e| e.to_string())?.into()),
                    ("latent_mask", TensorRef::from_array_view(latent_mask.view()).map_err(|e| e.to_string())?.into()),
                    ("current_step", TensorRef::from_array_view(cur.view()).map_err(|e| e.to_string())?.into()),
                    ("total_step", TensorRef::from_array_view(total.view()).map_err(|e| e.to_string())?.into()),
                ],
            )?;
            let (shape, data) = out.into_iter().next().ok_or("vector_estimator: no output")?;
            xt_d = ArrayD::from_shape_vec(IxDyn(&shape), data).map_err(|e| e.to_string())?;
        }
        let voc_out = run_copy(
            &mut self.vocoder,
            vec![("latent", TensorRef::from_array_view(xt_d.view()).map_err(|e| e.to_string())?.into())],
        )?;
        Ok(voc_out.into_iter().next().ok_or("vocoder: no output")?.1)
    }

    pub fn synthesize(
        &mut self,
        text: &str,
        voice: Option<&str>,
        lang: &str,
        speed: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, u32, String), String> {
        let voice = voice
            .map(|v| v.to_string())
            .or_else(|| self.voices().into_iter().next())
            .ok_or("no voice available")?;
        let style = self.style(&voice)?;
        let max_len = if lang == "ko" || lang == "ja" { 120 } else { 300 };
        let mut samples: Vec<f32> = Vec::new();
        for (i, chunk) in chunk_text(text, max_len).iter().enumerate() {
            let wav = self.infer_chunk(chunk, lang, &style, speed, seed + i as u64)?;
            if i > 0 {
                samples.extend(std::iter::repeat(0.0).take((0.3 * self.sample_rate as f32) as usize));
            }
            samples.extend(wav);
        }
        Ok((samples, self.sample_rate, voice))
    }
}
