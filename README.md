# novelbook-tts (Rust)

Rust port of the Python `novelbook_tts` module — one CLI running **all six**
TTS engines from Young's NovelBook catalog:

| Engine | Implementation |
|---|---|
| Korva | in-crate ONNX pipeline (shared with Supertonic) |
| Supertonic 3 | in-crate ONNX pipeline |
| VieNeu Turbo | in-crate port of the vieneu "lite" ONNX engine (sea-g2p-rs for G2P) |
| VieNeu Nano | in-crate ONNX pipeline (sea-g2p-rs for G2P) |
| Piper | in-crate VITS + espeak-ng FFI phonemizer |
| ViFast | upstream Rust engine (`vifasttts-engine` + `vifasttts-ort`), feature-gated |

## Build

```bash
cargo build --release                      # 5 engines (no ViFast)
cargo build --release --features vifast-upstream   # + ViFast
```

## Runtime requirements

- **ONNX Runtime 1.31.0 dylib** (ort rc.15 is `load-dynamic`): the repo ships
  `ort-lib/libonnxruntime.so` (extracted from the official onnxruntime wheel).
  Point `ORT_DYLIB_PATH` at it, or place it next to the binary in `ort-lib/`.
- **espeak-ng** (Piper phonemizer): system `libespeak-ng.so` + data
  (`apt install espeak-ng libespeak-ng-dev`; `ESPEAK_DATA_PATH` overrides the
  data dir). On this VM a stub `libpcaudio.so.0` satisfies the audio-playback
  dependency — playback is never used, only phoneme extraction.
- VieNeu preset voices are read from the vieneu Python SDK assets when present
  (`VIENEU_ASSETS_DIR` overrides); sea-g2p dictionary: `SEA_G2P_BIN` env, else
  the pip package, else downloaded from GitHub into the cache.

Models are downloaded on first use into `~/.cache/novelbook-tts-rs/`
(`NOVELBOOK_TTS_CACHE` overrides) with Content-Length verification + retries.

## Use

```bash
export ORT_DYLIB_PATH=$PWD/ort-lib/libonnxruntime.so
./target/release/novelbook-tts engines
./target/release/novelbook-tts voices korva
./target/release/novelbook-tts say --engine korva --voice bao_kim \
    --text "Xin chào, đây là giọng Korva Bảo Kim." --out korva.wav
```

Test results vs the Python module: see `tests/RESULTS.md`.
