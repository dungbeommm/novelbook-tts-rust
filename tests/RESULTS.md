# Rust port — smoke test results (2026-12-02)

Same test sentences as the Python module (`~/workspace/tts-module/tests/RESULTS.md`).
Stats measured on the written WAV files with the Python smoke tool.

| Engine | Voice | Rust | Python baseline | Note |
|---|---|---|---|---|
| korva | bao_kim | 44.1 kHz, 2.93s, rms 0.160 | 2.93s, rms 0.168 | duration identical |
| supertonic | F1 (en) | 44.1 kHz, 3.34s, rms 0.041 | 3.34s, rms 0.053 | duration identical |
| vieneu-turbo | Hải Đăng | 48 kHz, 2.24s, rms 0.108 | 2.08s, rms 0.103 | sampling → frame count varies |
| vieneu-nano | Minh Quân | 24 kHz, 2.14s, rms 0.144 | 2.12s, rms 0.148 | |
| piper | ngochuyen | 22.05 kHz, 2.48s, rms 0.129 | 2.45s, rms 0.202 | VITS noise differs |
| vifast | ngochuyen | 24 kHz, 2.40s, rms 0.158 | 2.40s, rms 0.158 | **identical** (deterministic upstream Rust engine) |

All 6 engines synthesize real speech. Sample WAVs in this folder.
