//! VieNeu text front-end: sea-g2p (the upstream Rust crate — the same core
//! the Python SDK wraps) + ports of the `vieneu_utils` helpers the engines
//! use: phonemize-with-emotions, v3 chunking with gap classes, trim/fade,
//! chunk joining, frame-cap and babble guard.

use std::path::PathBuf;
use std::sync::OnceLock;

use sea_g2p_rs::g2p::G2PEngine;
use sea_g2p_rs::lang::vi::Normalizer;

use crate::download;

pub struct G2p {
    engine: G2PEngine,
    normalizer: Normalizer,
}

static G2P: OnceLock<Result<G2p, String>> = OnceLock::new();

fn dict_path() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("SEA_G2P_BIN") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Ok(p);
        }
    }
    // local pip package (dev machines that also run the Python module)
    let home = std::env::var("HOME").unwrap_or_default();
    let pip = PathBuf::from(format!(
        "{home}/workspace/tts-module/.venv/lib/python3.12/site-packages/sea_g2p/sea_g2p.bin"
    ));
    if pip.exists() {
        return Ok(pip);
    }
    let dest = download::cache_root().join("sea_g2p.bin");
    download::ensure_file(
        "https://raw.githubusercontent.com/pnnbao97/sea-g2p/main/python/sea_g2p/sea_g2p.bin",
        &dest,
    )
}

pub fn g2p() -> Result<&'static G2p, String> {
    G2P.get_or_init(|| {
        let dict = dict_path()?;
        let engine = G2PEngine::new(dict.to_str().ok_or("dict path not utf8")?)
            .map_err(|e| e.to_string())?;
        let normalizer = Normalizer::new("vi", dict.to_str());
        Ok(G2p { engine, normalizer })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

impl G2p {
    pub fn normalize(&self, text: &str, punc_norm: bool) -> String {
        self.normalizer.normalize(text, punc_norm)
    }
    pub fn phonemize_normalized(&self, normalized: &str) -> String {
        self.engine.phonemize(normalized)
    }
    /// SEAPipeline.run(text, punc_norm) equivalent.
    pub fn pipeline(&self, text: &str, punc_norm: bool) -> String {
        let n = self.normalize(text, punc_norm);
        self.engine.phonemize(&n)
    }
}

pub fn punc_norm(text: &str) -> String {
    sea_g2p_rs::punc::apply_punc_norm(text)
}

const EMOTION_TAGS: &[(&str, usize)] = &[
    ("chuckle", 1),
    ("cười", 1),
    ("cuoi", 1),
    ("sigh", 2),
    ("thở dài", 2),
    ("tho dai", 2),
    ("clear throat", 3),
    ("hắng giọng", 3),
    ("hang giong", 3),
];

fn emotion_tag_token(tag: &str) -> Option<String> {
    let t = tag.trim();
    if t.starts_with("<|") {
        return Some(t.to_string());
    }
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t)
        .trim()
        .to_lowercase();
    EMOTION_TAGS
        .iter()
        .find(|(k, _)| *k == inner)
        .map(|(_, k)| format!("<|emotion_{k}|>"))
}

/// Port of `phonemize_text_with_emotions` (fast path = pipeline with
/// punc_norm; emotion fragments are phonemized without punc_norm and the
/// whole chunk is punc-normed at the end).
pub fn phonemize_with_emotions(text: &str) -> Result<String, String> {
    let g = g2p()?;
    if !text.contains('[') && !text.contains("<|emotion_") {
        return Ok(g.pipeline(text, true));
    }
    // split keeping [..] and <|emotion_k|> spans
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            if let Some(end) = chars[i..].iter().position(|&c| c == ']') {
                parts.push(std::mem::take(&mut cur));
                parts.push(chars[i..=i + end].iter().collect());
                i += end + 1;
                continue;
            }
        }
        if chars[i] == '<' && text[chars[i..].iter().collect::<String>().len()..].starts_with("") {
            // handled below via string find
        }
        cur.push(chars[i]);
        i += 1;
    }
    parts.push(cur);
    // NOTE: <|emotion_k|> spans inside `cur` are passed through by the
    // emotion_tag_token check below only when they are standalone parts;
    // inline ones are detected here:
    let mut out = String::new();
    for part in &parts {
        if let Some(tok) = emotion_tag_token(part) {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&tok);
            continue;
        }
        if part.trim().is_empty() {
            continue;
        }
        let ph = g.pipeline(part, false);
        if ph.is_empty() {
            continue;
        }
        if out.is_empty() {
            out = ph;
        } else if matches!(ph.chars().next(), Some(c) if ".,!?;:…)]}\"'’”".contains(c)) {
            out.push_str(&ph);
        } else {
            out.push(' ');
            out.push_str(&ph);
        }
    }
    Ok(punc_norm(&out))
}

// ─── chunking (port of normalize_to_chunks_v3_with_gaps, simplified
// _split_long_part: balanced word cuts without the connector-word tables) ───

pub const V3_GAP_SILENCE: &[(&str, f32)] = &[("para", 0.70), ("sentence", 0.50), ("minor", 0.30)];

pub fn gap_silence(gap: &str) -> f32 {
    V3_GAP_SILENCE
        .iter()
        .find(|(k, _)| *k == gap)
        .map(|(_, v)| *v)
        .unwrap_or(0.50)
}

fn split_sentences_simple(text: &str) -> Vec<String> {
    // quote-aware-lite sentence scan: split after .!?… (+ trailing closers)
    // followed by whitespace or end.
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let closers = [')', ']', '}', '"', '\'', '’', '”', '」', '』'];
    while i < chars.len() {
        if ".!?…".contains(chars[i]) {
            let mut j = i + 1;
            while j < chars.len() && closers.contains(&chars[j]) {
                j += 1;
            }
            if j >= chars.len() || chars[j].is_whitespace() {
                let s: String = chars[start..j].iter().collect();
                let s = s.trim().to_string();
                if !s.is_empty() {
                    out.push(s);
                }
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if start < chars.len() {
        let s: String = chars[start..].iter().collect();
        let s = s.trim().to_string();
        if !s.is_empty() {
            out.push(s);
        }
    }
    out
}

fn tail_slack(max_chars: usize) -> usize {
    15.min(max_chars / 8)
}

fn fits(cur_len: usize, add_len: usize, max_chars: usize) -> bool {
    let total = if cur_len > 0 { cur_len + 1 + add_len } else { add_len };
    let slack = tail_slack(max_chars);
    total <= max_chars || (add_len <= slack && total <= max_chars + slack)
}

const NUMBER_WORDS: &[&str] = &[
    "không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy", "tám", "chín",
    "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "linh", "lẻ", "phẩy", "chấm",
];

fn is_number_word(tok: &str) -> bool {
    let key = tok.trim_matches(|c| "\"'“”‘’()[]«»…".contains(c)).to_lowercase();
    NUMBER_WORDS.contains(&key.as_str()) || (!key.is_empty() && key.chars().all(|c| c.is_ascii_digit()))
}

fn span_len(words: &[String], start: usize, end: usize) -> usize {
    if end <= start {
        return 0;
    }
    words[start..end].iter().map(|w| w.chars().count()).sum::<usize>() + (end - start - 1)
}

fn split_long_part(part: &str, max_chars: usize) -> Vec<String> {
    let words: Vec<String> = part.split_whitespace().map(|s| s.to_string()).collect();
    let mut pieces = Vec::new();
    let mut start = 0usize;
    while start < words.len() {
        let rest = span_len(&words, start, words.len());
        if rest <= max_chars {
            pieces.push(words[start..].join(" "));
            break;
        }
        let mut full = start + 1;
        while full < words.len() && span_len(&words, start, full + 1) <= max_chars {
            full += 1;
        }
        if fits(span_len(&words, start, full), span_len(&words, full, words.len()), max_chars) {
            pieces.push(words[start..].join(" "));
            break;
        }
        let n_pieces = (rest + max_chars - 1) / max_chars;
        let target = rest as f64 / n_pieces as f64;
        // nearest valid cut to target, never splitting a number phrase
        let mut best: Option<(f64, usize)> = None;
        let mut end_cap = start + 1;
        for j in start + 1..words.len() {
            let left = span_len(&words, start, j);
            if left > max_chars {
                break;
            }
            end_cap = j;
            if is_number_word(&words[j - 1]) && is_number_word(&words[j]) {
                continue;
            }
            let d = (left as f64 - target).abs();
            if best.map(|(bd, _)| d < bd).unwrap_or(true) {
                best = Some((d, j));
            }
        }
        let end = best.map(|(_, j)| j).unwrap_or(end_cap);
        pieces.push(words[start..end].join(" "));
        start = end;
    }
    pieces
}

fn pack_sentences(sentences: &[String], max_chars: usize) -> Vec<String> {
    let mut final_chunks: Vec<String> = Vec::new();
    let mut buffer = String::new();
    let blen = |s: &str| s.chars().count();
    for sentence in sentences {
        let sentence = sentence.trim();
        if sentence.is_empty() {
            continue;
        }
        if blen(sentence) > max_chars {
            if !buffer.is_empty() {
                final_chunks.push(std::mem::take(&mut buffer));
            }
            // split on minor punctuation first
            let mut parts: Vec<String> = Vec::new();
            let mut cur = String::new();
            let chars: Vec<char> = sentence.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                cur.push(chars[i]);
                if ",;:".contains(chars[i]) && i + 1 < chars.len() && chars[i + 1] == ' ' {
                    parts.push(cur.trim().to_string());
                    cur = String::new();
                    i += 1;
                }
                i += 1;
            }
            if !cur.trim().is_empty() {
                parts.push(cur.trim().to_string());
            }
            for part in parts {
                if part.is_empty() {
                    continue;
                }
                if fits(blen(&buffer), blen(&part), max_chars) {
                    if !buffer.is_empty() {
                        buffer.push(' ');
                    }
                    buffer.push_str(&part);
                } else {
                    if !buffer.is_empty() {
                        final_chunks.push(std::mem::take(&mut buffer));
                    }
                    buffer = part;
                    if blen(&buffer) > max_chars {
                        let pieces = split_long_part(&buffer, max_chars);
                        let n = pieces.len();
                        for (k, p) in pieces.into_iter().enumerate() {
                            if k + 1 == n {
                                buffer = p;
                            } else {
                                final_chunks.push(p);
                            }
                        }
                    }
                }
            }
        } else if !buffer.is_empty() && !fits(blen(&buffer), blen(sentence), max_chars) {
            final_chunks.push(std::mem::take(&mut buffer));
            buffer = sentence.to_string();
        } else {
            if !buffer.is_empty() {
                buffer.push(' ');
            }
            buffer.push_str(sentence);
        }
    }
    if !buffer.is_empty() {
        final_chunks.push(buffer);
    }
    final_chunks
        .into_iter()
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect()
}

fn classify_gap(chunk: &str) -> String {
    let c = chunk.trim_end();
    if matches!(c.chars().last(), Some('.') | Some('!') | Some('?')) {
        "sentence".to_string()
    } else {
        "minor".to_string()
    }
}

fn effective_len(chunk: &str) -> usize {
    let mut s = chunk.to_string();
    for k in 1..=3 {
        s = s.replace(&format!("<|emotion_{k}|>"), "");
    }
    s.trim().chars().count()
}

fn merge_short_chunks(
    mut chunks: Vec<String>,
    mut gaps: Vec<String>,
    min_chars: usize,
) -> (Vec<String>, Vec<String>) {
    while chunks.len() > 1 {
        let short: Vec<usize> = (0..chunks.len())
            .filter(|&i| effective_len(&chunks[i]) < min_chars)
            .collect();
        if short.is_empty() {
            break;
        }
        let i = *short
            .iter()
            .min_by_key(|&&k| effective_len(&chunks[k]))
            .unwrap();
        // prefer right unless the right boundary is a paragraph break
        let go_right = if i + 1 < chunks.len() && gaps.get(i).map(|g| g != "para").unwrap_or(false) {
            true
        } else if i > 0 {
            false
        } else {
            true
        };
        if go_right && i + 1 < chunks.len() {
            let next = chunks.remove(i + 1);
            chunks[i] = format!("{} {}", chunks[i], next);
            gaps.remove(i);
        } else if i > 0 {
            let cur = chunks.remove(i);
            chunks[i - 1] = format!("{} {}", chunks[i - 1], cur);
            gaps.remove(i - 1);
        } else {
            break;
        }
    }
    (chunks, gaps)
}

/// Port of `normalize_to_chunks_v3_with_gaps`: normalize sentence by
/// sentence (keeps the normalizer's regex inputs small, like upstream),
/// pack, punc-norm, classify gaps, merge short chunks.
pub fn normalize_chunks_v3(text: &str, max_chars: usize, min_chunk_chars: usize) -> Result<(Vec<String>, Vec<String>), String> {
    let g = g2p()?;
    if text.trim().is_empty() {
        return Ok((vec![], vec![]));
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut gaps: Vec<String> = Vec::new();
    for para in text.trim().split('\n') {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        let sentences: Vec<String> = split_sentences_simple(para)
            .iter()
            .map(|s| g.normalize(s, false))
            .collect();
        let para_chunks = pack_sentences(&sentences, max_chars);
        if para_chunks.is_empty() {
            continue;
        }
        if !chunks.is_empty() {
            gaps.push("para".to_string());
        }
        for (j, ch) in para_chunks.into_iter().enumerate() {
            if j > 0 {
                gaps.push("sentence".to_string()); // reclassified below
            }
            chunks.push(ch);
        }
    }
    chunks = chunks.iter().map(|c| punc_norm(c)).collect();
    gaps = gaps
        .iter()
        .enumerate()
        .map(|(i, g)| {
            if g == "para" {
                g.clone()
            } else {
                classify_gap(&chunks[i])
            }
        })
        .collect();
    Ok(merge_short_chunks(chunks, gaps, min_chunk_chars))
}

// ─── audio utils (ports from vieneu_utils.core_utils) ───

pub const EDGE_THRESH_DB: f32 = -45.0;
pub const EDGE_KEEP_S: f32 = 0.04;
pub const EDGE_FADE_S: f32 = 0.015;

pub fn edge_silence(wav: &[f32], sr: u32) -> (usize, usize) {
    let win = ((0.01 * sr as f32) as usize).max(1);
    let n_win = wav.len() / win;
    if n_win == 0 {
        return (wav.len(), 0);
    }
    let thresh = 10f32.powf(EDGE_THRESH_DB / 20.0);
    let mut first: Option<usize> = None;
    let mut last: Option<usize> = None;
    for w in 0..n_win {
        let seg = &wav[w * win..(w + 1) * win];
        let env = seg.iter().map(|s| s.abs()).sum::<f32>() / win as f32;
        if env > thresh {
            if first.is_none() {
                first = Some(w);
            }
            last = Some(w);
        }
    }
    match (first, last) {
        (Some(f), Some(l)) => (f * win, wav.len() - (l + 1) * win),
        _ => (wav.len(), 0),
    }
}

pub fn trim_and_fade(wav: &[f32], sr: u32) -> Vec<f32> {
    if wav.is_empty() {
        return Vec::new();
    }
    let (lead, tail) = edge_silence(wav, sr);
    let keep = (EDGE_KEEP_S * sr as f32) as usize;
    let a = lead.saturating_sub(keep);
    let b = wav.len() - tail.saturating_sub(keep);
    let mut out = wav[a..b.max(a)].to_vec();
    let n = ((EDGE_FADE_S * sr as f32) as usize).min(out.len() / 2);
    if n > 0 {
        for i in 0..n {
            let r = 0.5 - 0.5 * (std::f32::consts::PI * i as f32 / n as f32).cos();
            out[i] *= r;
            let m = out.len();
            out[m - 1 - i] *= r;
        }
    }
    out
}

pub fn pause_pad_samples(prev: &[f32], next: &[f32], sr: u32, pause_s: f32) -> usize {
    let (lead_prev, mut tail) = edge_silence(prev, sr);
    if lead_prev == prev.len() {
        tail = prev.len();
    }
    let (lead, _) = edge_silence(next, sr);
    let want = (pause_s * sr as f32) as i64;
    (want - tail as i64 - lead as i64).max(0) as usize
}

/// Join chunks with per-gap minimum silences (v3 path of join_audio_chunks).
pub fn join_chunks(chunks: &[Vec<f32>], sr: u32, silence_ps: &[f32]) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    let mut out = chunks[0].clone();
    for i in 1..chunks.len() {
        let pause = silence_ps.get(i - 1).copied().unwrap_or(0.0);
        let pad = pause_pad_samples(&chunks[i - 1], &chunks[i], sr, pause);
        out.extend(std::iter::repeat(0.0).take(pad));
        out.extend_from_slice(&chunks[i]);
    }
    out
}

// ─── frame cap + babble guard ───

pub const MAX_FRAMES_PER_PHONE: f32 = 2.0;
const FRAME_CAP_SLACK: i64 = 24;
pub const BABBLE_MAX_RETRIES: usize = 2;

fn strip_markup(phonemes: &str) -> String {
    let mut s = phonemes.to_string();
    for k in 1..=3 {
        s = s.replace(&format!("<|emotion_{k}|>"), "");
    }
    s.replace("<en>", "").replace("</en>", "")
}

pub fn is_cue_only(phonemes: &str) -> bool {
    phonemes.contains("<|emotion_")
        && !strip_markup(phonemes).chars().any(|c| c.is_alphabetic())
}

const IPA_VOWELS: &[char] = &[
    'a', 'e', 'i', 'o', 'u', 'y', 'æ', 'ɐ', 'ɑ', 'ɒ', 'ɔ', 'ə', 'ɘ', 'ɛ', 'ɜ', 'ɤ', 'ɯ', 'ɵ', 'ø',
    'œ', 'ʉ', 'ʊ', 'ʌ', 'ɪ', 'ɨ', 'ɚ', 'ɝ', 'ᵻ', 'ᵿ',
];

pub fn syllable_count(phonemes: &str) -> usize {
    let stripped = strip_markup(phonemes);
    let mut total = 0usize;
    for tok in stripped.split_whitespace() {
        let (mut groups, mut in_v, mut consonant_seen) = (0usize, false, true);
        for ch in tok.chars() {
            if IPA_VOWELS.contains(&ch) {
                if !in_v && consonant_seen {
                    groups += 1;
                }
                in_v = true;
                consonant_seen = false;
            } else if ch == 'ː' || ch == 'ˈ' || ch == 'ˌ' || ch.is_ascii_digit() {
                if (ch == 'ˈ' || ch == 'ˌ') && groups > 0 {
                    in_v = false;
                    consonant_seen = true;
                } else {
                    in_v = false;
                }
            } else {
                in_v = false;
                consonant_seen = true;
            }
        }
        if tok.chars().any(|c| c.is_alphabetic()) {
            total += groups.max(1);
        }
    }
    total
}

pub fn max_expected_frames(phonemes: &str) -> usize {
    let stripped = strip_markup(phonemes);
    let eff_len = stripped.chars().count();
    let mut cap = FRAME_CAP_SLACK + (MAX_FRAMES_PER_PHONE * eff_len as f32).ceil() as i64;
    if is_cue_only(phonemes) {
        return cap.min(13) as usize;
    }
    if !phonemes.contains("<|emotion_") {
        let syl = syllable_count(phonemes).max(1);
        if syl <= 4 && eff_len <= 24 * syl {
            cap = cap.min(13 + 5 * (syl as i64 - 1));
        }
    }
    cap as usize
}

pub fn count_speech_bursts(wav: &[f32], sr: u32) -> usize {
    let hop = ((sr as f32 * 0.010) as usize).max(1);
    let n = wav.len() / hop;
    if n == 0 {
        return 0;
    }
    let mut env = Vec::with_capacity(n);
    for w in 0..n {
        let seg = &wav[w * hop..(w + 1) * hop];
        env.push((seg.iter().map(|s| s * s).sum::<f32>() / hop as f32).sqrt());
    }
    let peak = env.iter().fold(0f32, |a, &b| a.max(b));
    if peak <= 1e-6 {
        return 0;
    }
    let thresh = peak * 10f32.powf(-18.0 / 20.0);
    let min_gap = 6usize; // 60 ms / 10 ms
    let min_len = 3usize; // 30 ms / 10 ms
    let mut bursts: Vec<(usize, usize)> = Vec::new();
    let (mut start, mut last_on) = (None::<usize>, None::<usize>);
    for (i, &e) in env.iter().enumerate() {
        if e > thresh {
            if start.is_none() {
                start = Some(i);
            } else if let Some(l) = last_on {
                if i - l > min_gap {
                    bursts.push((start.unwrap(), l));
                    start = Some(i);
                }
            }
            last_on = Some(i);
        }
    }
    if let (Some(s), Some(l)) = (start, last_on) {
        bursts.push((s, l));
    }
    bursts.iter().filter(|(a, b)| b - a + 1 >= min_len).count()
}

/// (suspect, syllables, bursts, n_frames)
pub fn babble_suspect(
    wav: &[f32],
    sr: u32,
    phonemes: &str,
    cap_frames: usize,
    n_frames: usize,
) -> (bool, usize, usize, usize) {
    if is_cue_only(phonemes) {
        return (n_frames >= cap_frames.saturating_sub(1), 0, 0, n_frames);
    }
    let syl = syllable_count(phonemes);
    if syl == 0 || syl > 3 || phonemes.contains("<|emotion_") {
        return (false, syl, 0, 0);
    }
    let bursts = count_speech_bursts(wav, sr);
    let hit_cap = syl <= 2 && n_frames >= cap_frames.saturating_sub(1);
    ((bursts > syl) || hit_cap, syl, bursts, n_frames)
}

pub fn babble_prefer(new: &(bool, usize, usize, usize), old: &(bool, usize, usize, usize)) -> bool {
    if new.0 != old.0 {
        return !new.0;
    }
    new.2 < old.2 || (new.2 == old.2 && new.3 < old.3)
}
