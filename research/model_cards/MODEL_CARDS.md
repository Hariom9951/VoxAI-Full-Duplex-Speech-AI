# VoxAI Model Cards & Dataset Documentation

## 1. ASR Models
| Model | Repository | Params | Languages | License | Intended Use in VoxAI |
|---|---|---|---|---|---|
| Whisper Tiny | `openai/whisper-tiny` | 39M | Multilingual (EN, HI, etc.) | MIT | Low-footprint ASR & LoRA fine-tuning baseline |
| Whisper Base | `openai/whisper-base` | 74M | Multilingual (EN, HI, etc.) | MIT | Higher-accuracy multilingual ASR & optional FT |
| Faster-Whisper Tiny | `Systran/faster-whisper-tiny` | 39M (INT8 CT2) | Multilingual (EN, HI, etc.) | MIT | Low-latency CPU/GPU streaming transcription |
| Wav2Vec2 Base 960h | `facebook/wav2vec2-base-960h` | 95M | English only | Apache-2.0 | CTC acoustic-encoder baseline vs encoder-decoder Whisper |

## 2. TTS Models
| Engine | Repository | License | Sample Rate | Notes |
|---|---|---|---|---|
| Kokoro-82M | `hexgrad/Kokoro-82M` | Apache-2.0 | 24,000 Hz | Multilingual neural TTS (EN, HI, ES, FR, JA, ZH) |
| Piper TTS | `rhasspy/piper-voices` | MIT | 22,050 Hz | Fast VITS ONNX edge CPU synthesis |
| Browser Web Speech | W3C Web Speech API | Browser native | N/A | Zero-RAM server cost for Profile A Render free tier |

## 3. Full-Duplex Engines
- **Engine A (Modular Cascaded Pipeline):** Silero VAD (MIT) -> Faster-Whisper/Whisper -> Turn/Barge-In State Machine (adapted from Hugging Face `speech-to-speech`, Apache-2.0) -> Groq / Ollama / Local LLM -> Kokoro / Piper / Browser TTS.
- **Engine B (Native Kyutai Moshi):** Mimi 24 kHz -> 12.5 Hz neural audio codec + 7B Temporal/Depth Transformer (`kyutai/moshiko-pytorch-bf16`, code MIT / weights CC-BY 4.0). Requires >=16–24 GB VRAM/unified memory.

## 4. Custom ML Models (Phase 7)
- **Logistic Regression (`StandardScaler + LogisticRegression`):** 37-dim tabular acoustic + VAD feature vector (`13 MFCC mean`, `13 MFCC std`, `mel energy mean/std`, `ZCR mean/std`, `RMS mean/std`, `spectral centroid mean/std`, `speech/silence duration`, `speech ratio`).
- **Random Forest (`RandomForestClassifier`):** Nonlinear ensemble over the same 37-dim feature vector with validation hyperparameter search (`n_estimators`, `max_depth`).
- **Bidirectional LSTM (`AudioSequenceLSTM`):** 2-layer BiLSTM over `(100, 16)` frame-level sequence features (`13 MFCC + ZCR + RMS + normalized spectral centroid`).
