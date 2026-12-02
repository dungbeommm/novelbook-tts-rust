//! CLI: novelbook-tts <engines|voices|say>
//!
//!   novelbook-tts engines
//!   novelbook-tts voices <engine>
//!   novelbook-tts say --engine korva --voice bao_kim --text "..." --out out.wav
//!   novelbook-tts say --engine vieneu-turbo --text "Xin chào" --out out.wav

use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    let code = match cmd {
        "engines" => {
            for e in novelbook_tts::ENGINES {
                println!("{e}");
            }
            0
        }
        "voices" => voices(&args[1..]),
        "say" => say(&args[1..]),
        "serve" => {
            let port: u16 = get(&args[1..], "--port")
                .and_then(|p| p.parse().ok())
                .or_else(|| std::env::var("PORT").ok().and_then(|p| p.parse().ok()))
                .unwrap_or(7860);
            novelbook_tts::server::serve(port)
        }
        _ => {
            eprintln!("usage: novelbook-tts <engines|voices|say|serve> ...");
            2
        }
    };
    std::process::exit(code);
}

fn get(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn voices(args: &[String]) -> i32 {
    let engine = match args.first() {
        Some(e) => e.clone(),
        None => {
            eprintln!("usage: novelbook-tts voices <engine>");
            return 2;
        }
    };
    let result: Result<Vec<String>, String> = (|| {
        Ok(match engine.as_str() {
            "korva" | "supertonic" => {
                let v = if engine == "korva" { "bao_kim" } else { "F1" };
                let e = novelbook_tts::supertonic::SupertonicEngine::load(
                    &engine,
                    &[v.to_string()],
                )?;
                e.voices()
            }
            "piper" => novelbook_tts::piper::BUCKET_VOICES
                .iter()
                .map(|s| s.to_string())
                .collect(),
            "vieneu-nano" => {
                let e = novelbook_tts::vieneu_nano::VieneuNanoEngine::load()?;
                e.voice_names()
            }
            "vieneu-turbo" => {
                let e = novelbook_tts::vieneu_turbo::VieneuTurboEngine::load()?;
                e.voice_names()
            }
            "vifast" => vec!["ngochuyen".to_string()],
            other => return Err(format!("unknown engine: {other}")),
        })
    })();
    match result {
        Ok(v) => {
            for name in v {
                println!("{name}");
            }
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn say(args: &[String]) -> i32 {
    let engine = get(args, "--engine").unwrap_or_else(|| "korva".to_string());
    let voice = get(args, "--voice");
    let lang = get(args, "--lang").unwrap_or_else(|| "vi".to_string());
    let text = match get(args, "--text") {
        Some(t) => t,
        None => {
            eprintln!("usage: novelbook-tts say --engine <e> [--voice <v>] --text \"...\" --out out.wav");
            return 2;
        }
    };
    let out = PathBuf::from(get(args, "--out").unwrap_or_else(|| "out.wav".to_string()));
    match novelbook_tts::synthesize(&engine, &text, voice.as_deref(), &lang) {
        Ok(r) => {
            if let Err(e) = novelbook_tts::audio::write_wav_i16(&out, &r.samples, r.sample_rate) {
                eprintln!("error writing wav: {e}");
                return 1;
            }
            let secs = r.samples.len() as f32 / r.sample_rate as f32;
            println!(
                "{} voice={} sr={} dur={:.2}s rms={:.3} peak={:.3} -> {}",
                r.engine,
                r.voice,
                r.sample_rate,
                secs,
                novelbook_tts::audio::rms(&r.samples),
                novelbook_tts::audio::peak(&r.samples),
                out.display()
            );
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}
