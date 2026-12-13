# Third-Party Notices and Attribution

VoxAI – Full-Duplex Speech AI is an original modular application and speech AI research platform.
It builds upon architecture insights, protocols, and open-source ecosystem components from the following projects.
All upstream licenses, copyright notices, and model licenses are preserved and acknowledged below.

---

## 1. Hugging Face `speech-to-speech`
- **Repository:** https://github.com/huggingface/speech-to-speech
- **License:** Apache License 2.0
- **Copyright:** Copyright 2024 The HuggingFace Inc. team
- **Usage & Attribution:**
  - Studied and adapted modular cascaded pipeline patterns (`VAD -> STT -> LLM -> TTS`), Silero VAD boundary handling, Smart Turn end-of-turn analysis patterns, and false-interruption / barge-in suspension-and-recovery concepts (`RetainedAudio`, word-count gating, quiet-gap rewind, fade-in).
  - Kept strictly in `references/speech-to-speech/` locally (excluded from Git via `.gitignore`).

## 2. Kyutai Labs `moshi`
- **Repository:** https://github.com/kyutai-labs/moshi
- **Code License:**
  - Python (`moshi/`, `moshi_mlx/`) & Web Client (`client/`): MIT License (Copyright (c) Kyutai, all rights reserved; incorporates parts of Meta AudioCraft under MIT License, Copyright (c) Meta Platforms, Inc. and affiliates).
  - Rust backend (`rust/`): Apache License 2.0.
- **Model Weights License:** CC-BY 4.0 (`kyutai/moshika-*`, `kyutai/moshiko-*`, Mimi codec).
- **Citation:**
  > Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N. (2024). *Moshi: a speech-text foundation model for real-time dialogue*. arXiv:2410.00037.
- **Usage & Attribution:**
  - Studied and integrated Kyutai's dual-stream full-duplex architecture (Mimi 24 kHz -> 12.5 Hz streaming neural codec + Temporal/Depth Transformer `LMGen` inner-monologue streaming) and binary WebSocket protocol (`0x00` handshake, `0x01` Opus audio, `0x02` UTF-8 text tokens).
  - Kept strictly in `references/moshi/` locally (excluded from Git via `.gitignore`).

## 3. Open-Source Speech & ML Models
| Component / Model | Authors / Maintainers | License |
|---|---|---|
| OpenAI Whisper (`tiny`, `base`) | OpenAI | MIT |
| Faster-Whisper (CTranslate2) | SYSTRAN / Guillaume Klein | MIT |
| Wav2Vec2 (`facebook/wav2vec2-base-960h`) | Meta AI | Apache-2.0 |
| Silero VAD | Silero Team | MIT |
| Kokoro-82M (`hexgrad/Kokoro-82M`) | hexgrad | Apache-2.0 |
| Piper TTS | Rhasspy / Open Home Foundation | MIT |
| Hugging Face Transformers, Datasets, PEFT | Hugging Face | Apache-2.0 |
| PyTorch, Torchaudio | PyTorch / Meta | BSD-3-Clause |
| Scikit-learn, SciPy, Librosa, FastAPI, MLflow | Respective contributors | BSD / MIT / Apache-2.0 |

## 4. Public Datasets (Referenced / Subset-Evaluated)
| Dataset | License | Notes |
|---|---|---|
| LibriSpeech (`openslr/librispeech_asr` / `hf-internal-testing/librispeech_asr_dummy`) | CC-BY 4.0 | Clean English read speech for ASR WER/CER benchmarking |
| Google Speech Commands (`speech_commands` v0.02) | CC-BY 4.0 | Spoken commands classification |
| Common Voice (Mozilla) | CC0 1.0 | Multilingual ASR evaluation (requires HF acceptance/subset) |
| AMI Meeting Corpus | CC-BY 4.0 | Multi-speaker conversational & overlapping speech |
| MUSAN | CC-BY 4.0 | Music, speech, and noise corpus for noise augmentation |
