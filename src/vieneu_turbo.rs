//! VieNeu-TTS v3 Turbo — Rust port of the SDK's torch-free ONNX "lite"
//! engine (`vieneu/_v3_turbo_engine/onnx_runtime_lite.py`): prefill +
//! decode-step transformer with KV cache (embeddings / heads / sampling in
//! plain Rust instead of NumPy), a 1-layer cached acoustic decoder that
//! samples 16 MOSS codebooks per frame, and the MOSS codec ONNX decoder.
//! 48 kHz, preset voices (192-d x-vector + reference codes).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;

use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::value::TensorRef;
use rand::Rng;

use crate::download;
use crate::npz::{self, NpyArray};
use crate::vieneu_g2p as g;

const TURBO_REPO: &str = "pnnbao-ump/VieNeu-TTS-v3-Turbo";
const CODEC_REPO: &str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX";
const GRAPH_FILES: &[&str] = &[
    "vieneu_prefill.onnx",
    "vieneu_decode_step.onnx",
    "vieneu_acoustic_cached.onnx",
    "vieneu_backbone_shared.data",
    "vieneu_v3_heads.npz",
    "config.json",
    "tokenizer.json",
];
const CODEC_FILES: &[&str] = &[
    "moss_audio_tokenizer_decode_full.onnx",
    "moss_audio_tokenizer_decode_shared.data",
];
pub const SAMPLE_RATE: u32 = 48_000;
const REP_WINDOW: usize = 64;

#[derive(Clone)]
pub struct TurboVoice {
    pub speaker_emb: Vec<f32>,        // 192
    pub codes: Vec<Vec<i64>>,         // (T, n_vq)
}

fn build_session(path: &std::path::Path) -> Result<Session, String> {
    crate::ort_env::build_session(path, Some(4))
}

fn out_f32(outputs: &ort::session::SessionOutputs<'_>, i: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
    let (shape, data) = outputs[i]
        .try_extract_tensor::<f32>()
        .map_err(|e| e.to_string())?;
    Ok((shape.iter().map(|&d| d as usize).collect(), data.to_vec()))
}

struct ChannelWindow {
    seen: HashMap<i64, usize>,
    order: VecDeque<i64>,
    window: usize,
}
impl ChannelWindow {
    fn new(window: usize) -> Self {
        Self { seen: HashMap::new(), order: VecDeque::new(), window }
    }
    fn add(&mut self, code: i64) {
        *self.seen.entry(code).or_insert(0) += 1;
        if self.window > 0 {
            self.order.push_back(code);
            if self.order.len() > self.window {
                let old = self.order.pop_front().unwrap();
                if let Some(c) = self.seen.get_mut(&old) {
                    if *c <= 1 {
                        self.seen.remove(&old);
                    } else {
                        *c -= 1;
                    }
                }
            }
        }
    }
    fn codes(&self) -> Vec<i64> {
        self.seen.keys().copied().collect()
    }
    fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

pub struct VieneuTurboEngine {
    sess_pre: Session,
    sess_dec: Session,
    sess_ac: Session,
    sess_codec: Session,
    tokenizer: tokenizers::Tokenizer,
    n_vq: usize,
    hidden: usize,
    layers: usize,
    l_loc: usize,
    nh_loc: usize,
    hd_loc: usize,
    audio_pad: i64,
    tps: i64,
    tpe: i64,
    sgs: i64,
    eos_speech: i64,
    ref_slot: i64,
    default_style_id: i64,
    text_emb: NpyArray,   // (Vt, H)
    audio_emb: NpyArray,  // (n_vq, Va, H)
    xvec_w: Option<NpyArray>,
    xvec_b: Option<Vec<f32>>,
    xvec_ln_w: Option<Vec<f32>>,
    xvec_ln_b: Option<Vec<f32>>,
    xvec_ln_eps: f32,
    pub voices: HashMap<String, TurboVoice>,
    pub default_voice: String,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl VieneuTurboEngine {
    pub fn load() -> Result<Self, String> {
        let root = download::cache_root().join("vieneu-turbo").join("onnx_update");
        for f in GRAPH_FILES {
            download::hf_file(TURBO_REPO, &format!("onnx_update/{f}"), &download::cache_root().join("vieneu-turbo"))?;
        }
        let codec_root = download::cache_root().join("moss-codec");
        for f in CODEC_FILES {
            download::hf_file(CODEC_REPO, f, &codec_root)?;
        }
        let cfg: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("config.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let heads = npz::load_npz(&root.join("vieneu_v3_heads.npz"))?;
        let text_emb = heads.get("text_emb").ok_or("heads: text_emb missing")?.clone();
        let audio_emb = heads.get("audio_emb").ok_or("heads: audio_emb missing")?.clone();
        let get = |k: &str| heads.get(k).map(|a| a.data.clone());
        let (voices, default_voice) = load_preset_voices(audio_pad_default(&cfg))?;
        Ok(Self {
            sess_pre: build_session(&root.join("vieneu_prefill.onnx"))?,
            sess_dec: build_session(&root.join("vieneu_decode_step.onnx"))?,
            sess_ac: build_session(&root.join("vieneu_acoustic_cached.onnx"))?,
            sess_codec: build_session(&codec_root.join("moss_audio_tokenizer_decode_full.onnx"))?,
            tokenizer: tokenizers::Tokenizer::from_file(root.join("tokenizer.json"))
                .map_err(|e| e.to_string())?,
            n_vq: cfg["n_vq"].as_u64().unwrap_or(16) as usize,
            hidden: cfg["hidden_size"].as_u64().unwrap_or(768) as usize,
            layers: cfg["num_hidden_layers"].as_u64().unwrap_or(12) as usize,
            l_loc: cfg["local_num_hidden_layers"].as_u64().unwrap_or(1) as usize,
            nh_loc: cfg["local_num_attention_heads"].as_u64().unwrap_or(8) as usize,
            hd_loc: 768 / 8,
            audio_pad: cfg["audio_pad_token_id"].as_i64().unwrap_or(1024),
            tps: cfg["text_prompt_start_token_id"].as_i64().unwrap_or(3),
            tpe: cfg["text_prompt_end_token_id"].as_i64().unwrap_or(4),
            sgs: cfg["speech_generation_start_token_id"].as_i64().unwrap_or(5),
            eos_speech: cfg["speech_generation_end_token_id"].as_i64().unwrap_or(6),
            ref_slot: cfg["audio_ref_slot_token_id"].as_i64().unwrap_or(7),
            default_style_id: cfg["default_style_token_id"].as_i64().unwrap_or(16),
            text_emb,
            audio_emb,
            xvec_w: heads.get("xvec_w").cloned(),
            xvec_b: get("xvec_b"),
            xvec_ln_w: get("xvec_ln_w"),
            xvec_ln_b: get("xvec_ln_b"),
            xvec_ln_eps: heads
                .get("xvec_ln_eps")
                .map(|a| a.data.first().copied().unwrap_or(1e-5))
                .unwrap_or(1e-5),
            voices,
            default_voice,
            temperature: 0.8,
            top_k: 25,
            top_p: 0.95,
            repetition_penalty: 1.2,
        })
    }

    pub fn voice_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.voices.keys().cloned().collect();
        v.sort();
        v
    }

    fn speaker_anchor(&self, speaker_emb: &[f32]) -> Result<Vec<f32>, String> {
        let w = self.xvec_w.as_ref().ok_or("heads.npz has no xvec_proj")?;
        let b = self.xvec_b.as_ref().unwrap();
        let h = self.hidden;
        // w shape (H, spk_dim) row-major
        let spk_dim = w.shape[1];
        let mut v = vec![0f32; h];
        for i in 0..h {
            let mut acc = b[i];
            for j in 0..spk_dim {
                acc += speaker_emb[j] * w.data[i * spk_dim + j];
            }
            v[i] = acc;
        }
        let mean = v.iter().sum::<f32>() / h as f32;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / h as f32;
        let denom = (var + self.xvec_ln_eps).sqrt();
        let ln_w = self.xvec_ln_w.as_ref().unwrap();
        let ln_b = self.xvec_ln_b.as_ref().unwrap();
        Ok(v.iter()
            .enumerate()
            .map(|(i, x)| (x - mean) / denom * ln_w[i] + ln_b[i])
            .collect())
    }

    /// rows (T, n_vq+1) -> embeds (1, T, H)
    fn embed_rows(&self, rows: &[(i64, Vec<i64>)], anchor: Option<&[f32]>) -> Vec<f32> {
        let h = self.hidden;
        let vt_stride = h;
        let va = self.audio_emb.shape[1];
        let mut out = vec![0f32; rows.len() * h];
        for (t, (text_id, codes)) in rows.iter().enumerate() {
            let base = *text_id as usize * vt_stride;
            out[t * h..t * h + h].copy_from_slice(&self.text_emb.data[base..base + h]);
            for ch in 0..self.n_vq {
                let id = codes[ch];
                if id != self.audio_pad {
                    let abase = (ch * va + id as usize) * h;
                    for i in 0..h {
                        out[t * h + i] += self.audio_emb.data[abase + i];
                    }
                }
            }
            if let Some(a) = anchor {
                for i in 0..h {
                    out[t * h + i] += a[i];
                }
            }
        }
        out
    }

    fn build_rows(&self, phonemes: &str, voice: &TurboVoice) -> Vec<(i64, Vec<i64>)> {
        let enc = self
            .tokenizer
            .encode(phonemes, false)
            .expect("tokenizer encode");
        let phone_ids: Vec<i64> = enc.get_ids().iter().map(|&i| i as i64).collect();
        let mut text_ids = vec![self.default_style_id, self.tps];
        text_ids.extend(phone_ids);
        text_ids.push(self.tpe);
        let mut rows: Vec<(i64, Vec<i64>)> = text_ids
            .iter()
            .map(|&t| (t, vec![self.audio_pad; self.n_vq]))
            .collect();
        for frame in &voice.codes {
            rows.push((self.ref_slot, frame.clone()));
        }
        rows
    }

    fn sample(
        &self,
        logits: &[f32],
        rep_pen: f32,
        prev: Option<&ChannelWindow>,
        rng: &mut impl Rng,
    ) -> i64 {
        let mut logits = logits.to_vec();
        if (rep_pen - 1.0).abs() > 1e-6 {
            if let Some(hist) = prev {
                if !hist.is_empty() {
                    for idx in hist.codes() {
                        let sel = logits[idx as usize];
                        logits[idx as usize] = if sel < 0.0 { sel * rep_pen } else { sel / rep_pen };
                    }
                }
            }
        }
        if self.temperature <= 0.0 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as i64)
                .unwrap_or(0);
        }
        for v in logits.iter_mut() {
            *v /= self.temperature;
        }
        let vocab = logits.len();
        let mut cand: Vec<usize> = if self.top_k > 0 && self.top_k < vocab {
            let mut idx: Vec<usize> = (0..vocab).collect();
            let k = self.top_k;
            idx.select_nth_unstable_by(vocab - k, |&a, &b| {
                logits[a].partial_cmp(&logits[b]).unwrap()
            });
            idx[vocab - k..].to_vec()
        } else {
            (0..vocab).collect()
        };
        cand.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        let mut p: Vec<f32> = cand.iter().map(|&i| logits[i]).collect();
        let max = p.iter().fold(f32::MIN, |a, &b| a.max(b));
        let mut sum = 0f32;
        for v in p.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in p.iter_mut() {
            *v /= sum;
        }
        if self.top_p < 1.0 {
            let mut cum = 0f32;
            let mut total = 0f32;
            for v in p.iter_mut() {
                cum += *v;
                if cum - *v >= self.top_p {
                    *v = 0.0;
                }
                total += *v;
            }
            if total > 0.0 {
                for v in p.iter_mut() {
                    *v /= total;
                }
            }
        }
        let r: f32 = rng.random();
        let mut cum = 0f32;
        for (i, &prob) in p.iter().enumerate() {
            cum += prob;
            if r < cum {
                return cand[i] as i64;
            }
        }
        cand[cand.len() - 1] as i64
    }

    fn acoustic_frame(
        &mut self,
        h: &[f32],
        hist: &mut Option<Vec<ChannelWindow>>,
        rng: &mut impl Rng,
    ) -> Result<(Vec<i64>, bool), String> {
        let hidden = self.hidden;
        // token_emb (1, 2, H) = [cond, text_emb[sgs]]
        let mut tok = Vec::with_capacity(2 * hidden);
        tok.extend_from_slice(h);
        let sgs_base = self.sgs as usize * hidden;
        tok.extend_from_slice(&self.text_emb.data[sgs_base..sgs_base + hidden]);
        let tok_arr = Array3::from_shape_vec((1, 2, hidden), tok)
            .map_err(|e| e.to_string())?
            .into_dyn();
        let pos = Array2::from_shape_vec((1, 2), vec![0i64, 1])
            .map_err(|e| e.to_string())?
            .into_dyn();
        let empty = Array4::<f32>::zeros((1, self.nh_loc, 0, self.hd_loc)).into_dyn();
        let mut feed: Vec<(&str, SessionInputValue<'_>)> = vec![
            ("token_emb", TensorRef::from_array_view(tok_arr.view()).map_err(|e| e.to_string())?.into()),
            ("position_ids", TensorRef::from_array_view(pos.view()).map_err(|e| e.to_string())?.into()),
        ];
        let mut names: Vec<String> = Vec::new();
        for i in 0..self.l_loc {
            names.push(format!("past_k_{i}"));
            names.push(format!("past_v_{i}"));
        }
        for n in &names {
            feed.push((n.as_str(), TensorRef::from_array_view(empty.view()).map_err(|e| e.to_string())?.into()));
        }
        let out = self.sess_ac.run(feed).map_err(|e| format!("acoustic run: {e}"))?;
        let mut hidden_out = out_f32(&out, 0)?.1;
        let mut pk: Vec<Vec<f32>> = Vec::new();
        let mut pv: Vec<Vec<f32>> = Vec::new();
        let mut pk_shapes: Vec<Vec<usize>> = Vec::new();
        for i in 0..self.l_loc {
            let (s, d) = out_f32(&out, 1 + i)?;
            pk_shapes.push(s);
            pk.push(d);
            pv.push(out_f32(&out, 1 + self.l_loc + i)?.1);
        }
        drop(out);
        let slot0: Vec<f32> = hidden_out[0..hidden].to_vec();
        let va = self.audio_emb.shape[1];
        let mut codes: Vec<i64> = Vec::with_capacity(self.n_vq);
        // channel 0 from hidden[0,1]
        {
            let vec1: Vec<f32> = hidden_out[hidden..2 * hidden].to_vec();
            let logits = matvec_t(&self.audio_emb.data[0..va * hidden], &vec1, va, hidden);
            let code = self.sample(&logits, self.repetition_penalty, hist.as_ref().map(|hh| &hh[0]), rng);
            if let Some(hh) = hist.as_mut() {
                hh[0].add(code);
            }
            codes.push(code);
        }
        for ch in 1..self.n_vq {
            let prev_code = codes[ch - 1];
            let ebase = ((ch - 1) * va + prev_code as usize) * hidden;
            let emb: Vec<f32> = self.audio_emb.data[ebase..ebase + hidden].to_vec();
            let tok1 = Array3::from_shape_vec((1, 1, hidden), emb)
                .map_err(|e| e.to_string())?
                .into_dyn();
            let pos1 = Array2::from_shape_vec((1, 1), vec![(ch + 1) as i64])
                .map_err(|e| e.to_string())?
                .into_dyn();
            let mut feed: Vec<(&str, SessionInputValue<'_>)> = vec![
                ("token_emb", TensorRef::from_array_view(tok1.view()).map_err(|e| e.to_string())?.into()),
                ("position_ids", TensorRef::from_array_view(pos1.view()).map_err(|e| e.to_string())?.into()),
            ];
            let mut past_arrays: Vec<ndarray::ArrayD<f32>> = Vec::new();
            for i in 0..self.l_loc {
                past_arrays.push(
                    ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&pk_shapes[i]), pk[i].clone())
                        .map_err(|e| e.to_string())?,
                );
                past_arrays.push(
                    ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&pk_shapes[i]), pv[i].clone())
                        .map_err(|e| e.to_string())?,
                );
            }
            for (idx, n) in names.iter().enumerate() {
                feed.push((n.as_str(), TensorRef::from_array_view(past_arrays[idx].view()).map_err(|e| e.to_string())?.into()));
            }
            let out = self.sess_ac.run(feed).map_err(|e| format!("acoustic step: {e}"))?;
            hidden_out = out_f32(&out, 0)?.1;
            for i in 0..self.l_loc {
                let (s, d) = out_f32(&out, 1 + i)?;
                pk_shapes[i] = s;
                pk[i] = d;
                pv[i] = out_f32(&out, 1 + self.l_loc + i)?.1;
            }
            drop(out);
            let logits = matvec_t(
                &self.audio_emb.data[ch * va * hidden..(ch + 1) * va * hidden],
                &hidden_out,
                va,
                hidden,
            );
            let code = self.sample(&logits, self.repetition_penalty, hist.as_ref().map(|hh| &hh[ch]), rng);
            if let Some(hh) = hist.as_mut() {
                hh[ch].add(code);
            }
            codes.push(code);
        }
        // text head on slot0 -> eos?
        let text_logits = matvec_t(&self.text_emb.data, &slot0, self.text_emb.shape[0], hidden);
        let eos = text_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as i64)
            .unwrap_or(-1)
            == self.eos_speech;
        Ok((codes, eos))
    }

    fn generate_frames(
        &mut self,
        phonemes: &str,
        voice: &TurboVoice,
        max_new_frames: usize,
        rng: &mut impl Rng,
    ) -> Result<Vec<Vec<i64>>, String> {
        let anchor = self.speaker_anchor(&voice.speaker_emb)?;
        let rows = self.build_rows(phonemes, voice);
        let t_prompt = rows.len();
        let embeds = self.embed_rows(&rows, Some(&anchor));
        let emb_arr = Array3::from_shape_vec((1, t_prompt, self.hidden), embeds)
            .map_err(|e| e.to_string())?
            .into_dyn();
        let pre_inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
            ("inputs_embeds", TensorRef::from_array_view(emb_arr.view()).map_err(|e| e.to_string())?.into()),
        ];
        let pre = self
            .sess_pre
            .run(pre_inputs)
            .map_err(|e| format!("prefill: {e}"))?;
        let mut h = {
            let (shape, data) = out_f32(&pre, 0)?;
            let t = shape[1];
            data[(t - 1) * self.hidden..t * self.hidden].to_vec()
        };
        let mut past: Vec<(Vec<usize>, Vec<f32>, Vec<f32>)> = Vec::new(); // (shape, k, v) per layer
        for i in 0..self.layers {
            let (s, k) = out_f32(&pre, 1 + i)?;
            let (_, v) = out_f32(&pre, 1 + self.layers + i)?;
            past.push((s, k, v));
        }
        drop(pre);
        let mut hist: Option<Vec<ChannelWindow>> = if (self.repetition_penalty - 1.0).abs() > 1e-6 {
            Some((0..self.n_vq).map(|_| ChannelWindow::new(REP_WINDOW)).collect())
        } else {
            None
        };
        let mut frames: Vec<Vec<i64>> = Vec::new();
        for t in 0..max_new_frames {
            let (codes, eos) = self.acoustic_frame(&h, &mut hist, rng)?;
            frames.push(codes.clone());
            if eos {
                break;
            }
            // decode step with the new slot row
            let slot = vec![(self.sgs, codes)];
            let se = self.embed_rows(&slot, Some(&anchor));
            let se_arr = Array3::from_shape_vec((1, 1, self.hidden), se)
                .map_err(|e| e.to_string())?
                .into_dyn();
            let pos = Array2::from_shape_vec((1, 1), vec![(t_prompt + t) as i64])
                .map_err(|e| e.to_string())?
                .into_dyn();
            let mut feed: Vec<(&str, SessionInputValue<'_>)> = vec![
                ("inputs_embeds", TensorRef::from_array_view(se_arr.view()).map_err(|e| e.to_string())?.into()),
                ("position_ids", TensorRef::from_array_view(pos.view()).map_err(|e| e.to_string())?.into()),
            ];
            let mut past_arrays: Vec<ndarray::ArrayD<f32>> = Vec::new();
            let mut names: Vec<String> = Vec::new();
            for i in 0..self.layers {
                let (shape, k, v) = &past[i];
                past_arrays.push(ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(shape), k.clone()).map_err(|e| e.to_string())?);
                past_arrays.push(ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(shape), v.clone()).map_err(|e| e.to_string())?);
                names.push(format!("past_k_{i}"));
                names.push(format!("past_v_{i}"));
            }
            for (idx, n) in names.iter().enumerate() {
                feed.push((n.as_str(), TensorRef::from_array_view(past_arrays[idx].view()).map_err(|e| e.to_string())?.into()));
            }
            let out = self.sess_dec.run(feed).map_err(|e| format!("decode step: {e}"))?;
            h = out_f32(&out, 0)?.1[0..self.hidden].to_vec();
            for i in 0..self.layers {
                let (s, k) = out_f32(&out, 1 + i)?;
                let (_, v) = out_f32(&out, 1 + self.layers + i)?;
                past[i] = (s, k, v);
            }
            drop(out);
        }
        Ok(frames)
    }

    fn decode_codes(&mut self, frames: &[Vec<i64>]) -> Result<Vec<f32>, String> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let t = frames.len();
        let mut codes = Vec::with_capacity(t * self.n_vq);
        for f in frames {
            codes.extend(f.iter().map(|&c| c as i32));
        }
        let codes_arr = Array3::from_shape_vec((1, t, self.n_vq), codes)
            .map_err(|e| e.to_string())?
            .into_dyn();
        let lens = Array1::from(vec![t as i32]).into_dyn();
        let codec_inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
            ("audio_codes", TensorRef::from_array_view(codes_arr.view()).map_err(|e| e.to_string())?.into()),
            ("audio_code_lengths", TensorRef::from_array_view(lens.view()).map_err(|e| e.to_string())?.into()),
        ];
        let out = self
            .sess_codec
            .run(codec_inputs)
            .map_err(|e| format!("codec decode: {e}"))?;
        let (shape, data) = out_f32(&out, 0)?;
        // (1, C, N) -> mono mean over channels
        let channels = shape[1];
        let n = shape[2];
        let mut mono = vec![0f32; n];
        for c in 0..channels {
            for i in 0..n {
                mono[i] += data[c * n + i] / channels as f32;
            }
        }
        Ok(mono)
    }

    fn infer_chunk(&mut self, phonemes: &str, voice: &TurboVoice) -> Result<Vec<f32>, String> {
        let mut rng = rand::rng();
        let cap = g::max_expected_frames(phonemes);
        let max_frames = 300usize.min(cap);
        let mut frames = self.generate_frames(phonemes, voice, max_frames, &mut rng)?;
        let mut wav = self.decode_codes(&frames)?;
        // babble guard (same as the SDK lite engine)
        let mut best = g::babble_suspect(&wav, SAMPLE_RATE, phonemes, max_frames, frames.len());
        let mut tries = 0;
        while best.0 && tries < g::BABBLE_MAX_RETRIES {
            let f2 = self.generate_frames(phonemes, voice, max_frames, &mut rng)?;
            tries += 1;
            if f2.is_empty() {
                continue;
            }
            let w2 = self.decode_codes(&f2)?;
            let cand = g::babble_suspect(&w2, SAMPLE_RATE, phonemes, max_frames, f2.len());
            if g::babble_prefer(&cand, &best) {
                frames = f2;
                wav = w2;
                best = cand;
            }
        }
        let _ = frames;
        Ok(wav)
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
        let (chunks, gaps) = g::normalize_chunks_v3(text, 256, 20)?;
        if chunks.is_empty() {
            return Ok((Vec::new(), SAMPLE_RATE, name));
        }
        let mut wavs = Vec::new();
        for chunk in &chunks {
            let ph = g::phonemize_with_emotions(chunk)?;
            wavs.push(self.infer_chunk(&ph, &voice)?);
        }
        let silence_ps: Vec<f32> = gaps.iter().map(|gp| g::gap_silence(gp)).collect();
        Ok((g::join_chunks(&wavs, SAMPLE_RATE, &silence_ps), SAMPLE_RATE, name))
    }
}

fn audio_pad_default(cfg: &serde_json::Value) -> i64 {
    cfg["audio_pad_token_id"].as_i64().unwrap_or(1024)
}

/// logits = W @ v where W is (rows, hidden) row-major.
fn matvec_t(w: &[f32], v: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows];
    for r in 0..rows {
        let row = &w[r * hidden..(r + 1) * hidden];
        out[r] = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

use ndarray::Array4;

pub fn load_preset_voices(_audio_pad: i64) -> Result<(HashMap<String, TurboVoice>, String), String> {
    if let Some(dir) = crate::vieneu_nano::assets_dir() {
        let path = dir.join("voices_v3_turbo.json");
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
                    let mut codes: Vec<Vec<i64>> = Vec::new();
                    if let Some(rows) = v["codes"].as_array() {
                        for row in rows {
                            if let Some(cells) = row.as_array() {
                                codes.push(cells.iter().map(|x| x.as_i64().unwrap_or(0)).collect());
                            }
                        }
                    }
                    // strip_encoder_pad_frame: drop a trailing encoder pad frame
                    if codes.len() > 1 && codes[codes.len() - 1][0] == 455 {
                        codes.pop();
                    }
                    if speaker_emb.len() == 192 && !codes.is_empty() {
                        voices.insert(name.clone(), TurboVoice { speaker_emb, codes });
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
    Err("voices_v3_turbo.json not found (set VIENEU_ASSETS_DIR to the vieneu assets folder)".into())
}

// keep HashSet import used even if sampling path changes
#[allow(dead_code)]
fn _unused(_: &HashSet<i64>) {}
