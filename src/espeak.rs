//! Minimal FFI over libespeak-ng replicating piper's `espeakbridge`
//! phonemizer (the bridge piper-tts / piper-phonemize use):
//! espeak_TextToPhonemes in IPA mode (0x02), clause by clause; language
//! switch flags like `(en)` are stripped, the clause terminator is kept as
//! a phoneme, `,`/`:`/`;` clauses get a trailing space, and the phoneme
//! string is NFD-decomposed so every codepoint is one "phoneme" for the
//! Piper `phoneme_id_map`.
//!
//! Requires libespeak-ng at runtime (Debian/Ubuntu: `apt install
//! libespeak-ng1` / espeak-ng). Set ESPEAK_DATA_PATH to override the data
//! directory (defaults to the system one).

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::OnceLock;

#[link(name = "espeak-ng")]
extern "C" {
    fn espeak_ng_InitializePath(path: *const c_char) -> c_int;
    fn espeak_ng_Initialize(result: *mut c_void) -> c_int;
    fn espeak_SetVoiceByName(name: *const c_char) -> c_int;
    fn espeak_TextToPhonemes(
        textptr: *mut *const c_char,
        textmode: c_int,
        phonememode: c_int,
    ) -> *const c_char;
}

static INIT: OnceLock<()> = OnceLock::new();

fn find_data_dir() -> Option<String> {
    if let Ok(p) = std::env::var("ESPEAK_DATA_PATH") {
        if !p.is_empty() {
            return Some(p);
        }
    }
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("../../native/espeak-ng-data"));
            candidates.push(dir.join("native/espeak-ng-data"));
        }
    }
    candidates.push(std::path::PathBuf::from("native/espeak-ng-data"));
    candidates.push(std::path::PathBuf::from("/usr/share/espeak-ng-data"));
    candidates.push(std::path::PathBuf::from("/usr/lib/x86_64-linux-gnu/espeak-ng-data"));
    for c in candidates {
        if c.join("voices").exists() || c.join("lang").exists() {
            return Some(c.to_string_lossy().into_owned());
        }
    }
    None
}

fn ensure_init() -> Result<(), String> {
    INIT.get_or_init(|| unsafe {
        match find_data_dir() {
            Some(p) => {
                let c = CString::new(p.as_str()).unwrap();
                espeak_ng_InitializePath(c.as_ptr());
            }
            None => {
                espeak_ng_InitializePath(std::ptr::null());
            }
        }
        espeak_ng_Initialize(std::ptr::null_mut());
    });
    Ok(())
}

const TERMINATORS: &[char] = &[',', '.', ':', ';', '!', '?'];

/// Phonemize `text` with espeak voice `voice` (e.g. "vi"), returning
/// sentences of phoneme codepoints — same shape as piper's
/// EspeakPhonemizer.phonemize().
pub fn phonemize(voice: &str, text: &str) -> Result<Vec<Vec<String>>, String> {
    ensure_init()?;
    unsafe {
        let v = CString::new(voice).map_err(|e| e.to_string())?;
        if espeak_SetVoiceByName(v.as_ptr()) != 0 {
            return Err(format!("espeak: failed to set voice {voice}"));
        }
    }
    let c_text = CString::new(text).map_err(|e| e.to_string())?;
    let bytes = c_text.as_bytes_with_nul();
    let base = bytes.as_ptr() as *const c_char;
    let mut ptr: *const c_char = base;
    let total = text.len();
    let mut sentences: Vec<Vec<String>> = Vec::new();
    let mut sentence: Vec<String> = Vec::new();
    loop {
        let offset_before = unsafe { ptr.offset_from(base) } as usize;
        if offset_before >= total {
            break;
        }
        let phonemes_ptr = unsafe { espeak_TextToPhonemes(&mut ptr, 1, 0x02) };
        let offset_after = unsafe { ptr.offset_from(base) } as usize;
        if phonemes_ptr.is_null() {
            break;
        }
        let raw = unsafe { std::ffi::CStr::from_ptr(phonemes_ptr) }
            .to_string_lossy()
            .into_owned();
        // consumed source span tells us the clause terminator espeak stopped at
        let consumed = &text[offset_before..offset_after.min(total)];
        let terminator = consumed.chars().find(|c| TERMINATORS.contains(c));
        // strip (lang) switch flags
        let mut cleaned = String::new();
        let mut depth = 0i32;
        for ch in raw.chars() {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ if depth == 0 => cleaned.push(ch),
                _ => {}
            }
        }
        if let Some(t) = terminator {
            cleaned.push(t);
            if matches!(t, ',' | ':' | ';') {
                cleaned.push(' ');
            }
        }
        for ch in cleaned.nfd() {
            sentence.push(ch.to_string());
        }
        let end_of_sentence = matches!(terminator, Some('.') | Some('!') | Some('?'));
        if end_of_sentence {
            sentences.push(std::mem::take(&mut sentence));
        }
        if offset_after >= total {
            break;
        }
        if offset_after == offset_before {
            break; // safety: no progress
        }
    }
    if !sentence.is_empty() {
        sentences.push(sentence);
    }
    Ok(sentences)
}

use unicode_normalization::UnicodeNormalization;
