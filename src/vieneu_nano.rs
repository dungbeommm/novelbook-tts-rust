//! VieNeu-TTS v3 Nano — Rust port of the SDK's torch-free ONNX engine
//! (`vieneu/v3nano.py`): text_encoder -> duration_predictor ->
//! vector_estimator (Euler flow matching with CFG) -> codec_decoder.
//! 24 kHz, preset voices (192-d x-vector + [50, 256] style tokens).

use std::collections::HashMap;
use std::path::PathBuf;

use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::value::TensorRef;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::download;
use crate::npz;
use crate::vieneu_g2p as g;

const NANO_REPO: &str = "pnnbao-ump/VieNeu-TTS-v3-Nano";
const GRAPH_FILES: &[&str] = &[
    "text_encoder.onnx",
    "duration_predictor.onnx",
    "vector_estimator.onnx",
    "codec_decoder.onnx",
    "config.json",
    "constants.npz",
];
pub const SAMPLE_RATE: u32 = 24_000;
const MAX_CHUNK_SECONDS: f32 = 15.0;

#[derive(Clone)]
pub struct NanoVoice {
    pub speaker_emb: Vec<f32>,   // 192
    pub style: Vec<f32>,         // 50*256 row-major
}

fn build_session(path: &std::path::Path) -> Result<Session, String> {
    crate::ort_env::build_session(path, Some(4))
}

fn run_f32(sess: &mut Session, inputs: Vec<(&str, SessionInputValue<'_>)>) -> Result<Vec<(Vec<usize>, Vec<f32>)>, String> {
    let outputs = sess.run(inputs).map_err(|e| format!("ort run: {e}"))?;
    let mut out = Vec::new();
    for i in 0..outputs.len() {
        let (shape, data) = outputs[i]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        out.push((shape.iter().map(|&d| d as usize).collect(), data.to_vec()));
    }
    Ok(out)
}

pub struct VieneuNanoEngine {
    s_text: Session,
    s_dur: Session,
    s_ve: Session,
    s_dec: Session,
    vocab: HashMap<char, i64>,
    bos: i64,
    eos: i64,
    pad: i64,
    fps: f32,
    null_spk: Vec<f32>,
    null_style: Vec<f32>,
    null_ctx: (Vec<usize>, Vec<f32>),
    emotion_map: HashMap<String, String>,
    pub voices: HashMap<String, NanoVoice>,
    pub default_voice: String,
    pub steps: usize,
    pub cfg_scale: f32,
}

impl VieneuNanoEngine {
    pub fn load() -> Result<Self, String> {
        let root = download::cache_root().join("vieneu-nano");
        for f in GRAPH_FILES {
            download::hf_file(NANO_REPO, f, &root)?;
        }
        let cfg_text = std::fs::read_to_string(root.join("config.json")).map_err(|e| e.to_string())?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_text).map_err(|e| e.to_string())?;
        let mut vocab = HashMap::new();
        if let Some(obj) = cfg["vocab"].as_object() {
            for (k, v) in obj {
                if let Some(c) = k.chars().next() {
                    if k.chars().count() == 1 {
                        vocab.insert(c, v.as_i64().unwrap_or(0));
                    }
                }
            }
        }
        // multi-char vocab keys (if any) are handled via string map below
        let constants = npz::load_npz(&root.join("constants.npz"))?;
        let null_spk = constants
            .get("null_spk")
            .ok_or("constants: null_spk missing")?
            .data
            .clone();
        let null_style = constants
            .get("null_style")
            .ok_or("constants: null_style missing")?
            .data
            .clone();
        let mut emotion_map = HashMap::new();
        if let Some(obj) = cfg["emotion_tags"].as_object() {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    emotion_map.insert(k.clone(), s.to_string());
                }
            }
        }
        let mut s_text = build_session(&root.join("text_encoder.onnx"))?;
        // null context (voice-independent): ids [bos, eos] + null style
        let null_ids = Array2::from_shape_vec((1, 2), vec![cfg["bos_id"].as_i64().unwrap_or(1), cfg["eos_id"].as_i64().unwrap_or(2)])
            .map_err(|e| e.to_string())?
            .into_dyn();
        let null_style_arr = Array3::from_shape_vec((1, 50, 256), null_style.clone())
            .map_err(|e| e.to_string())?
            .into_dyn();
        let out = run_f32(
            &mut s_text,
            vec![
                ("ids", TensorRef::from_array_view(null_ids.view()).map_err(|e| e.to_string())?.into()),
                ("style", TensorRef::from_array_view(null_style_arr.view()).map_err(|e| e.to_string())?.into()),
            ],
        )?;
        let null_ctx = out.into_iter().next().ok_or("text_encoder: no output")?;

        let (mut voices, default_voice) = load_preset_voices()?;
        // Merge the bucket package's 29 voices (best effort: the SDK presets
        // keep priority on display-name keys; bucket voices are added under
        // both their id and any display name not already taken).
        if let Ok(bucket) = load_bucket_voices() {
            for (id, name, voice) in bucket {
                voices.entry(id).or_insert_with(|| voice.clone());
                voices.entry(name).or_insert(voice);
            }
        }
        Ok(Self {
            s_text,
            s_dur: build_session(&root.join("duration_predictor.onnx"))?,
            s_ve: build_session(&root.join("vector_estimator.onnx"))?,
            s_dec: build_session(&root.join("codec_decoder.onnx"))?,
            vocab,
            bos: cfg["bos_id"].as_i64().unwrap_or(1),
            eos: cfg["eos_id"].as_i64().unwrap_or(2),
            pad: cfg["pad_id"].as_i64().unwrap_or(0),
            fps: cfg["flow_fps"].as_f64().unwrap_or(15.625) as f32,
            null_spk,
            null_style,
            null_ctx,
            emotion_map,
            voices,
            default_voice,
            steps: 16,
            cfg_scale: 3.0,
        })
    }

    pub fn voice_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.voices.keys().cloned().collect();
        v.sort();
        v
    }

    fn encode_phones(&self, phones: &str) -> Vec<i64> {
        let mut s = phones.to_string();
        for (tag, ch) in &self.emotion_map {
            s = s.replace(tag, ch);
        }
        let mut ids = vec![self.bos];
        for ch in s.chars() {
            if let Some(&i) = self.vocab.get(&ch) {
                ids.push(i);
            }
        }
        ids.push(self.eos);
        ids
    }

    fn infer_chunk(
        &mut self,
        phonemes: &str,
        voice: &NanoVoice,
        seed: u64,
    ) -> Result<Vec<f32>, String> {
        let ids_vec = self.encode_phones(phonemes);
        let l = ids_vec.len();
        let ids = Array2::from_shape_vec((1, l), ids_vec.clone())
            .map_err(|e| e.to_string())?
            .into_dyn();
        let style = Array3::from_shape_vec((1, 50, 256), voice.style.clone())
            .map_err(|e| e.to_string())?
            .into_dyn();
        let spk = Array2::from_shape_vec((1, 192), voice.speaker_emb.clone())
            .map_err(|e| e.to_string())?
            .into_dyn();
        let ctx_out = run_f32(
            &mut self.s_text,
            vec![
                ("ids", TensorRef::from_array_view(ids.view()).map_err(|e| e.to_string())?.into()),
                ("style", TensorRef::from_array_view(style.view()).map_err(|e| e.to_string())?.into()),
            ],
        )?;
        let (ctx_shape, ctx_data) = ctx_out.into_iter().next().ok_or("text_encoder: no output")?;
        let ctx = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&ctx_shape), ctx_data)
            .map_err(|e| e.to_string())?;
        let mask: Vec<bool> = ids_vec.iter().map(|&i| i != self.pad).collect();
        let ctx_mask = Array2::from_shape_vec((1, l), mask.clone())
            .map_err(|e| e.to_string())?
            .into_dyn();
        // duration: scalar log-seconds in a [1] tensor (bool mask input)
        let dur_out = {
            let dur_inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
                ("ctx", TensorRef::from_array_view(ctx.view()).map_err(|e| e.to_string())?.into()),
                ("ctx_mask", TensorRef::from_array_view(ctx_mask.view()).map_err(|e| e.to_string())?.into()),
                ("spk", TensorRef::from_array_view(spk.view()).map_err(|e| e.to_string())?.into()),
            ];
            let outputs = self
                .s_dur
                .run(dur_inputs)
                .map_err(|e| format!("duration run: {e}"))?;
            let (_, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            data[0]
        };
        let secs = (dur_out.exp()).min(MAX_CHUNK_SECONDS);
        let t_frames = ((secs * self.fps).round() as usize).max(2);
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let normal = StandardNormal;
        let mut x = Array3::<f32>::zeros((1, 144, t_frames));
        for i in 0..144 {
            for j in 0..t_frames {
                let v: f32 = normal.sample(&mut rng);
                x[[0, i, j]] = v;
            }
        }
        let n = self.steps.max(1);
        let u: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
        let sway = 0.0f64;
        let tg: Vec<f64> = u
            .iter()
            .map(|&u| u + sway * ((std::f64::consts::FRAC_PI_2 * u).cos() - 1.0 + u))
            .collect();
        let null_ctx = ndarray::ArrayD::from_shape_vec(
            ndarray::IxDyn(&self.null_ctx.0),
            self.null_ctx.1.clone(),
        )
        .map_err(|e| e.to_string())?;
        let null_mask = Array2::from_shape_vec((1, 2), vec![true, true])
            .map_err(|e| e.to_string())?
            .into_dyn();
        let null_spk_arr = Array2::from_shape_vec((1, 192), self.null_spk.clone())
            .map_err(|e| e.to_string())?
            .into_dyn();
        let null_style_arr = Array3::from_shape_vec((1, 50, 256), self.null_style.clone())
            .map_err(|e| e.to_string())?
            .into_dyn();
        for i in 0..n {
            let t = Array1::from(vec![tg[i] as f32]).into_dyn();
            let x_d = x.clone().into_dyn();
            let v_out = run_f32(
                &mut self.s_ve,
                vec![
                    ("x", TensorRef::from_array_view(x_d.view()).map_err(|e| e.to_string())?.into()),
                    ("t", TensorRef::from_array_view(t.view()).map_err(|e| e.to_string())?.into()),
                    ("ctx", TensorRef::from_array_view(ctx.view()).map_err(|e| e.to_string())?.into()),
                    ("ctx_mask", TensorRef::from_array_view(ctx_mask.view()).map_err(|e| e.to_string())?.into()),
                    ("spk", TensorRef::from_array_view(spk.view()).map_err(|e| e.to_string())?.into()),
                    ("style", TensorRef::from_array_view(style.view()).map_err(|e| e.to_string())?.into()),
                ],
            )?;
            let mut v = v_out.into_iter().next().ok_or("vector_estimator: no output")?.1;
            if self.cfg_scale > 0.0 {
                let t2 = Array1::from(vec![tg[i] as f32]).into_dyn();
                let x_d2 = x.clone().into_dyn();
                let vu_out = run_f32(
                    &mut self.s_ve,
                    vec![
                        ("x", TensorRef::from_array_view(x_d2.view()).map_err(|e| e.to_string())?.into()),
                        ("t", TensorRef::from_array_view(t2.view()).map_err(|e| e.to_string())?.into()),
                        ("ctx", TensorRef::from_array_view(null_ctx.view()).map_err(|e| e.to_string())?.into()),
                        ("ctx_mask", TensorRef::from_array_view(null_mask.view()).map_err(|e| e.to_string())?.into()),
                        ("spk", TensorRef::from_array_view(null_spk_arr.view()).map_err(|e| e.to_string())?.into()),
                        ("style", TensorRef::from_array_view(null_style_arr.view()).map_err(|e| e.to_string())?.into()),
                    ],
                )?;
                let vu = vu_out.into_iter().next().ok_or("vector_estimator null: no output")?.1;
                for (a, b) in v.iter_mut().zip(vu.iter()) {
                    *a = b + self.cfg_scale * (*a - b);
                }
            }
            let dt = (tg[i + 1] - tg[i]) as f32;
            for (idx, val) in x.iter_mut().enumerate() {
                *val += dt * v[idx];
            }
        }
        let x_d = x.into_dyn();
        let dec_out = run_f32(
            &mut self.s_dec,
            vec![("x", TensorRef::from_array_view(x_d.view()).map_err(|e| e.to_string())?.into())],
        )?;
        let wav: Vec<f32> = dec_out
            .into_iter()
            .next()
            .ok_or("codec_decoder: no output")?
            .1
            .iter()
            .map(|s| s.clamp(-1.0, 1.0))
            .collect();
        Ok(g::trim_and_fade(&wav, SAMPLE_RATE))
    }

    pub fn synthesize(
        &mut self,
        text: &str,
        voice: Option<&str>,
    ) -> Result<(Vec<f32>, u32, String), String> {
        let name = voice.unwrap_or(&self.default_voice).to_string();
        let voice = self
            .voices
            .get(&name)
            .cloned()
            .ok_or_else(|| format!("voice '{name}' not found. Available: {:?}", self.voice_names()))?;
        let (chunks, gaps) = g::normalize_chunks_v3(text, 140, 20)?;
        if chunks.is_empty() {
            return Ok((Vec::new(), SAMPLE_RATE, name));
        }
        let mut wavs = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            let ph = g::phonemize_with_emotions(chunk)?;
            wavs.push(self.infer_chunk(&ph, &voice, 1234 + i as u64)?);
        }
        let silence_ps: Vec<f32> = gaps.iter().map(|gp| g::gap_silence(gp)).collect();
        Ok((g::join_chunks(&wavs, SAMPLE_RATE, &silence_ps), SAMPLE_RATE, name))
    }
}

/// Preset voices: SDK assets JSON (voices_v3_nano.json) when available
/// (VIENEU_ASSETS_DIR or a local vieneu pip install), else the bucket
/// package layout voices/<id>/{speaker.emb.txt, style.txt}.
/// The 29 voices of the bucket package `vieneu-v3-nano-v4.zip`
/// (id in the zip's `voices/<id>/` folders, display name from the catalog).
pub const BUCKET_VOICES: &[(&str, &str)] = &[
    ("minh_quan", "Minh Quân"),
    ("minh_quan_pro", "Minh Quân Pro"),
    ("adam_bua", "Adam bựa"),
    ("truc_ly", "Trúc Ly"),
    ("anh_khoi", "Anh Khôi"),
    ("mai_anh", "Mai Anh"),
    ("thuy_dung", "Thùy Dung"),
    ("thien_tam_duc", "Thiền Tâm Đức"),
    ("ngoc_huyen", "Ngọc Huyền"),
    ("quang_son", "Quang Sơn"),
    ("ngoc_tran", "Ngọc Trân"),
    ("minh_duc", "Minh Đức"),
    ("pham_tuyen", "Phạm Tuyên"),
    ("thai_son", "Thái Sơn"),
    ("xuan_vinh", "Xuân Vĩnh"),
    ("thanh_binh", "Thanh Bình"),
    ("ngoc_linh", "Ngọc Linh"),
    ("doan_trang", "Đoan Trang"),
    ("thuc_doan", "Thục Đoan"),
    ("minh_triet", "Minh Triết"),
    ("my_duyen", "Mỹ Duyên"),
    ("quynh_anh", "Quỳnh Anh"),
    ("duc_tri", "Đức Trí"),
    ("kim_thanh", "Kim Thanh"),
    ("adam", "Adam"),
    ("manh_dung", "Mạnh Dũng"),
    ("ai_han", "Ái Hân"),
    ("huu_quan", "Hữu Quân"),
    ("xuan_tien", "Xuân Tiên"),
];

fn parse_float_list(text: &str) -> Vec<f32> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .collect()
}

/// Load the bucket zip's voices: `voices/<id>/speaker.emb.txt` (192 floats)
/// + `voices/<id>/style.txt` (50x256 floats), comma separated.
pub fn load_bucket_voices() -> Result<Vec<(String, String, NanoVoice)>, String> {
    use std::io::Read;
    let root = crate::download::cache_root();
    let zip_path = crate::download::bucket_file(
        "tts/models/vieneu-nano/vieneu-v3-nano-v4.zip",
        &root,
    )?;
    let file = std::fs::File::open(&zip_path).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (id, name) in BUCKET_VOICES {
        let (mut spk_txt, mut style_txt) = (String::new(), String::new());
        if let Ok(mut e) = zip.by_name(&format!("voices/{id}/speaker.emb.txt")) {
            e.read_to_string(&mut spk_txt).map_err(|e| e.to_string())?;
        }
        if let Ok(mut e) = zip.by_name(&format!("voices/{id}/style.txt")) {
            e.read_to_string(&mut style_txt).map_err(|e| e.to_string())?;
        }
        let speaker_emb = parse_float_list(&spk_txt);
        let style = parse_float_list(&style_txt);
        if speaker_emb.len() == 192 && style.len() == 50 * 256 {
            out.push((id.to_string(), name.to_string(), NanoVoice { speaker_emb, style }));
        }
    }
    if out.is_empty() {
        return Err("no bucket nano voices parsed".into());
    }
    Ok(out)
}

/// Full voice list for UI purposes: bucket voices (id + display name),
/// then SDK preset names not already covered. Does not download the zip.
pub fn voice_list() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = BUCKET_VOICES
        .iter()
        .map(|(id, name)| (id.to_string(), name.to_string()))
        .collect();
    if let Ok((presets, _)) = load_preset_voices() {
        let covered: std::collections::HashSet<&str> =
            BUCKET_VOICES.iter().map(|(_, n)| *n).collect();
        let mut extra: Vec<String> = presets
            .keys()
            .filter(|k| !covered.contains(k.as_str()))
            .cloned()
            .collect();
        extra.sort();
        for name in extra {
            out.push((name.clone(), name));
        }
    }
    out
}

pub fn load_preset_voices() -> Result<(HashMap<String, NanoVoice>, String), String> {
    if let Some(dir) = assets_dir() {
        let path = dir.join("voices_v3_nano.json");
        if path.exists() {
            let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let data: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            let mut voices = HashMap::new();
            if let Some(presets) = data["presets"].as_object() {
                for (name, v) in presets {
                    let speaker_emb: Vec<f32> = v["speaker_emb"]
                        .as_array()
                        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect())
                        .unwrap_or_default();
                    let mut style = Vec::new();
                    if let Some(rows) = v["style"].as_array() {
                        for row in rows {
                            if let Some(cells) = row.as_array() {
                                style.extend(cells.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32));
                            }
                        }
                    }
                    if speaker_emb.len() == 192 && style.len() == 50 * 256 {
                        voices.insert(name.clone(), NanoVoice { speaker_emb, style });
                    }
                }
            }
            let default = data["default_voice"]
                .as_str()
                .map(|s| s.to_string())
                .filter(|d| voices.contains_key(d))
                .or_else(|| voices.keys().next().cloned())
                .unwrap_or_default();
            return Ok((voices, default));
        }
    }
    Err("voices_v3_nano.json not found (set VIENEU_ASSETS_DIR to the vieneu assets folder)".into())
}

pub fn assets_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("VIENEU_ASSETS_DIR") {
        return Some(PathBuf::from(d));
    }
    let home = std::env::var("HOME").ok()?;
    let p = PathBuf::from(format!(
        "{home}/workspace/tts-module/.venv/lib/python3.12/site-packages/vieneu/assets"
    ));
    if p.exists() {
        Some(p)
    } else {
        None
    }
}
