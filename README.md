# VoxAI – Full-Duplex Speech AI

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel%20Hobby-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://vox-ai-full-duplex-speech-ai.vercel.app)
[![Backend API](https://img.shields.io/badge/Backend%20API-Render%20Free-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://voxai-backend-yslf.onrender.com)
[![Swagger Docs](https://img.shields.io/badge/Swagger%20Docs-%2Fdocs-85EA2D?style=for-the-badge&logo=swagger&logoColor=black)](https://voxai-backend-yslf.onrender.com/docs)
[![Health Check](https://img.shields.io/badge/Health-%2Fhealth-10B981?style=for-the-badge)](https://voxai-backend-yslf.onrender.com/health)
[![CI/CD](https://github.com/Hariom9951/VoxAI-Full-Duplex-Speech-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Hariom9951/VoxAI-Full-Duplex-Speech-AI/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

> **Live Demo:** [https://vox-ai-full-duplex-speech-ai.vercel.app](https://vox-ai-full-duplex-speech-ai.vercel.app)  
> **Backend API:** [https://voxai-backend-yslf.onrender.com](https://voxai-backend-yslf.onrender.com) | **Swagger Docs:** [https://voxai-backend-yslf.onrender.com/docs](https://voxai-backend-yslf.onrender.com/docs) | **Health:** [https://voxai-backend-yslf.onrender.com/health](https://voxai-backend-yslf.onrender.com/health)

An open-source, modular Speech AI research and voice assistant platform comparing a **cascaded low-latency conversational pipeline (Engine A)** against **Kyutai Moshi's native dual-stream full-duplex architecture (Engine B)**, complete with multi-engine ASR & TTS benchmarking, Silero VAD, acoustic feature engineering, speaker-independent ML training pipelines with MLflow tracking, and a 9-workspace Next.js research console.

---

## Live Production Deployment

VoxAI is deployed using a split free-tier cloud architecture (**Profile A**):

| Layer | Platform | URL / Artifact | Notes |
|---|---|---|---|
| **Frontend (9 Workspaces)** | **Vercel Hobby** | [https://vox-ai-full-duplex-speech-ai.vercel.app](https://vox-ai-full-duplex-speech-ai.vercel.app) | Built directly from GitHub (`frontend/` root, Next.js 16, Node.js 22.x). Connects directly to Render over HTTPS & `wss://`. |
| **Backend (FastAPI + WebSockets)** | **Render Free** | [https://voxai-backend-yslf.onrender.com](https://voxai-backend-yslf.onrender.com) | Runs GHCR image `ghcr.io/hariom9951/voxai-full-duplex-speech-ai:latest` (`VOXAI_PROFILE=cloud`, <= 512 MB RAM budget, ~117 MB measured RSS). |
| **API Documentation (Swagger UI)** | **Render Free** | [https://voxai-backend-yslf.onrender.com/docs](https://voxai-backend-yslf.onrender.com/docs) | Interactive OpenAPI schema & endpoint explorer. |
| **Health Endpoint** | **Render Free** | [https://voxai-backend-yslf.onrender.com/health](https://voxai-backend-yslf.onrender.com/health) | Returns `status`, `profile`, and `persist_audio: false`. |

> **Render Free Cold-Start Note:** Render Free instances spin down after ~15 minutes of inactivity, so the first request after idle can take 30–50 seconds. The Vercel frontend automatically retries cold-start timeouts and displays a waking banner.

---

## Features

- **Automatic Speech Recognition (ASR):** Lazy-loaded **Whisper Tiny**, **Whisper Base**, **Faster-Whisper (CTranslate2 INT8)**, and **Wav2Vec2-Base-960h** with English & Hindi support (Whisper models), Silero VAD segmentation, noise reduction (`noisereduce` / SciPy spectral gating), timestamps, token confidence, WER, and CER, plus Browser Web Speech API ASR fallback in Cloud mode.
- **Text-to-Speech (TTS):** **Kokoro-82M** (multilingual neural TTS), **Piper ONNX** (ultra-fast CPU VITS), and **Browser Web Speech API** fallback for lightweight cloud deployments, with voice/language selection, speed control (`0.5x–2.0x`), streaming chunks, WAV download, and RTF benchmarking.
- **Dual-Engine Conversational & Full-Duplex AI:**
  - **Engine A (Modular Cascaded Pipeline):** `Silero VAD -> ASR -> Turn-Taking & Barge-In State Machine -> Groq / Ollama / Local LLM -> TTS`, including false-interruption recovery (`RetainedAudio`, word-count gating, quiet-gap rewind, fade-in) adapted from Hugging Face `speech-to-speech`.
  - **Engine B (Native Full-Duplex Moshi):** Kyutai Mimi (24 kHz -> 12.5 Hz neural codec, 80 ms frames) + Temporal/Depth Transformer integration via `0x00`/`0x01`/`0x02` binary WebSocket framing (`VOXAI_MOSHI_WS_URL` remote GPU bridge or local GPU when VRAM ≥ 16–24 GB).
- **Reproducible ML Training Pipelines:** Speaker-independent (`GroupShuffleSplit` on `speaker_id`) training & evaluation for **Logistic Regression**, **Random Forest**, **Bidirectional PyTorch LSTM**, and **Whisper Tiny LoRA Fine-Tuning**, tracked in **MLflow**.
- **9-Workspace Next.js Console:** Overview Dashboard, AI Voice Assistant, ASR Lab, TTS Lab, Full-Duplex Lab, Audio Processing Lab, Model Training Lab, Research & Benchmarking, and Research Reports (with dark/light modes and live capability indicators).
- **Security & Privacy Controls:** Ephemeral in-memory audio processing (`VOXAI_PERSIST_AUDIO=false`), strict production CORS & WebSocket `Origin` validation, per-IP sliding-window rate limits, WebSocket concurrency/session/frame limits, and audio container magic-byte & duration validation.

---

## Cloud (Profile A) vs Local / GPU (Profile B) Capabilities

| Capability | Profile A: Cloud Demo (Vercel Hobby + Render Free) | Profile B: Local / GPU Workstation |
|---|---|---|
| **RAM / Image Footprint** | 512 MB RAM ceiling (~117 MB RSS, 125.03 MB compressed GHCR image) | Full PyTorch CPU / CUDA environment |
| **9-Workspace Dashboard & Reports** | Live hardware status, precomputed JSON/CSV reports, interactive Recharts | Full live + re-runnable benchmarks & charts |
| **ASR (`Whisper Tiny/Base`, `Faster-Whisper`, `Wav2Vec2`)** | Disabled on server (503 notice); **Browser Web Speech ASR** enabled | Full local neural ASR + live `/ws/asr` streaming |
| **TTS (`Kokoro-82M`, `Piper ONNX`)** | Disabled on server; **Browser Web Speech TTS** enabled | Full local Kokoro-82M & Piper ONNX synthesis + WAV export |
| **Audio Processing Lab** | Resampling, highpass, SciPy STFT spectral gating, Energy VAD, MFCC/Mel/ZCR/RMS/Centroid | Same + `noisereduce` + Silero VAD ONNX |
| **Engine A Conversational AI** | Groq API (if `GROQ_API_KEY` set) or deterministic fallback + `wss://` barge-in telemetry | Full voice-to-voice (`ASR -> Groq/Ollama/Fallback -> Kokoro/Piper`) |
| **Engine B Native Moshi (7B)** | Hardware-gated unless bridged via `VOXAI_MOSHI_WS_URL` to an external GPU host | Local GPU only if CUDA VRAM >= 16–24 GB; otherwise hardware-gated or remote GPU bridge |
| **ML Training & Fine-Tuning** | Disabled on server (503 guard); displays verified precomputed runs | Full LogReg, Random Forest, BiLSTM, Whisper LoRA + MLflow |

> **Native Moshi Hardware Limitations:** Kyutai's 7B Moshi weights (`kyutai/moshiko-pytorch-bf16` / `moshika`) require **≥ 16–24 GB VRAM** (or Apple Silicon unified memory via MLX) and cannot run on Render Free (512 MB RAM) or consumer 8 GB RAM / 2 GB VRAM laptops. VoxAI honestly gates local Engine B execution unless sufficient GPU memory is detected or a remote GPU Moshi WebSocket server is attached via `VOXAI_MOSHI_WS_URL` (see `notebooks/02_moshi_full_duplex_gpu.ipynb`).

---

## Frontend–Backend Architecture

```mermaid
flowchart LR
    User["User Browser (Mic + Web Speech API + Web Audio)"]
    Vercel["Vercel Hobby: Next.js 16 Frontend (9 Workspaces, Dark/Light UI)"]

    subgraph Render["Render Free: FastAPI Cloud Backend (GHCR Image, <=512 MB RAM)"]
        API["REST API + Security Guard (Rate Limits, CORS, Magic-Byte & Duration Checks)"]
        WS["Direct WebSockets (/ws/asr, /ws/duplex/engine-a, /ws/duplex/moshi)"]
        Audio["Audio Lab (SciPy STFT Denoise, VAD, MFCC/Mel/ZCR/RMS/Centroid)"]
        EngineA["Engine A (Barge-In/Turn Detector + Conversation Context)"]
        Reports["Saved Research Reports (Verified JSON & CSV)"]
    end

    Groq["Optional Groq LLM API"]
    MoshiGPU["Optional Remote GPU Moshi 7B Server (>=16 GB VRAM)"]

    User <-->|"HTTPS UI"| Vercel
    User <-->|"Direct HTTPS REST + WSS"| API
    User <-->|"Direct WSS Audio & Telemetry"| WS
    API --- Audio
    API --- Reports
    WS --- EngineA
    EngineA -.->|"If GROQ_API_KEY set"| Groq
    WS -.->|"If VOXAI_MOSHI_WS_URL set"| MoshiGPU
```

### Full Modular Architecture (Local / GPU Profile B)

```mermaid
flowchart LR
    UI["Next.js Frontend (9 Workspaces, Web Audio + WebSocket)"]

    subgraph Backend["FastAPI Backend (REST + WebSockets + Privacy Guard)"]
        Audio["Audio Lab: Resample, Highpass, Denoise, Silero VAD, MFCC/Mel/ZCR/RMS/Centroid"]
        ASR["ASR Service: Faster-Whisper, Whisper Tiny/Base, Wav2Vec2 + WER/CER"]
        TTS["TTS Service: Kokoro-82M, Piper ONNX, Browser Web Speech"]
        EngineA["Engine A: Modular VAD + ASR + Barge-In/Turn Detector + Groq/Ollama/Local LLM + TTS"]
        EngineB["Engine B: Native Moshi Bridge (Mimi 12.5Hz Binary 0x01/0x02 Protocol)"]
        ML["ML Lab: LogReg, Random Forest, BiLSTM, Whisper LoRA + MLflow"]
    end

    UI <-->|"REST and /ws/asr, /ws/duplex/engine-a"| Backend
    EngineB <-->|"WS /ws/duplex/moshi (GPU Host >=16GB VRAM)"| MoshiGPU["Remote or Local Moshi 7B Server"]
```

---

## Technology Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, WebSockets, Pydantic v2, PyTorch, Torchaudio, Hugging Face Transformers, Faster-Whisper, PEFT, Scikit-learn, SciPy, Librosa, Silero VAD, Kokoro, Piper TTS, Jiwer, MLflow.
- **Frontend:** Next.js 16 (App Router, Turbopack), React 18, TypeScript, Tailwind CSS, Recharts, Lucide Icons.
- **MLOps, Hosting & CI/CD:** Vercel Hobby (`frontend/`), Render Free (`ghcr.io/hariom9951/voxai-full-duplex-speech-ai:latest`), Docker, Docker Compose, GitHub Actions (Ruff, Bandit, Pytest, ESLint, TypeScript, Next.js Build, GHCR image publishing).

---

## Actual Measured Experimental Results

> Hardware used for local measurements: **Windows 11, Intel Core i5-1135G7 (8 logical CPUs), 7.75 GB RAM, CPU inference** (local NVIDIA MX450 2 GB VRAM is below CUDA 7B requirements). **Scope Note:** Local ASR, TTS, LoRA fine-tuning, and speaker-independent ML classifier runs use small public evaluation subsets (`6–60` utterances from LibriSpeech) as reproducible preliminary baselines rather than full-scale 1000-hour benchmarks. Every number below comes from executed scripts saved in [research/reports/](./research/reports).

### 1. ASR Benchmark (`hf-internal-testing/librispeech_asr_dummy`, 6 utterances, Clean vs 10 dB SNR Noise)

| Model | Condition | Mean WER | Mean CER | Mean Latency (ms) | Mean RTF | Max RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| Faster-Whisper (Tiny INT8) | Clean | 0.1190 (11.90%) | 0.0512 (5.12%) | 1,724.92 | 0.1986 | 514.00 |
| Faster-Whisper (Tiny INT8) | Noisy 10 dB | 0.1958 (19.58%) | 0.1126 (11.26%) | 1,378.32 | 0.1401 | 491.89 |
| Whisper Tiny | Clean | 0.1116 (11.16%) | 0.0474 (4.74%) | 8,435.59 | 1.0817 | 690.96 |
| Whisper Tiny | Noisy 10 dB | 0.1632 (16.32%) | 0.0989 (9.89%) | 4,834.62 | 0.4580 | 551.44 |
| Whisper Base | Clean | 0.1112 (11.12%) | 0.0464 (4.64%) | 9,440.33 | 0.9722 | 729.50 |
| Whisper Base | Noisy 10 dB | 0.1806 (18.06%) | 0.0982 (9.82%) | 8,843.20 | 0.8621 | 634.22 |
| Wav2Vec2 Base 960h | Clean | **0.0556 (5.56%)** | **0.0188 (1.88%)** | 9,356.25 | 0.8456 | 596.13 |
| Wav2Vec2 Base 960h | Noisy 10 dB | 0.2460 (24.60%) | 0.1198 (11.98%) | 8,400.02 | 0.6878 | 513.32 |

![ASR Comparison](research/plots/asr_comparison.png)

### 2. Whisper Tiny LoRA Fine-Tuning (`openslr/librispeech_asr` speaker-split: 16 train / 8 held-out test)

| Model | Stage | Mean WER | Mean CER | Train Time (s) |
|---|---|---:|---:|---:|
| `openai/whisper-tiny` | Pretrained | 0.2198 (21.98%) | 0.0824 (8.24%) | 0.0 |
| `openai/whisper-tiny` | Fine-Tuned (LoRA, 2 epochs) | **0.1823 (18.23%)** | **0.0790 (7.90%)** | 181.22 |

### 3. Warm TTS Synthesis Benchmark (CPU, 2 prompts)

| Engine | Status | Mean Latency (ms) | First Chunk (ms) | Mean RTF | Notes |
|---|---|---:|---:|---:|---|
| Piper ONNX (`en_US-lessac-medium`) | Executed | **301.25** | **301.24** | **0.0689** | Fastest CPU neural synthesis |
| Kokoro-82M (`af_heart`) | Executed | 3,276.04 | 3,276.02 | 0.6120 | Multilingual neural TTS |
| Browser Web Speech API | Client-side | 0.0 | 0.0 | N/A | Zero server memory (Profile A) |

![TTS Comparison](research/plots/tts_comparison.png)

### 4. ML Classifiers (`openslr/librispeech_asr`, 60 multi-speaker utterances, speaker-independent split, MLflow tracked)

| Task | Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---:|---:|---:|---:|
| `interruption_detection` | Logistic Regression | **0.8500** | 0.8182 | 0.9000 | **0.8571** |
| `interruption_detection` | Random Forest | 0.7750 | 0.7200 | 0.9000 | 0.8000 |
| `interruption_detection` | BiLSTM Sequence | 0.6750 | 0.6296 | 0.8500 | 0.7234 |
| `turn_taking` | Logistic Regression | 0.9750 | 0.9524 | 1.0000 | 0.9756 |
| `turn_taking` | Random Forest | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `turn_taking` | BiLSTM Sequence | 0.6250 | 0.5862 | 0.8500 | 0.6939 |
| `speech_activity` | Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `speech_activity` | Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `speech_activity` | BiLSTM Sequence | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

![ML Classifiers Comparison](research/plots/ml_classifiers_comparison.png)

### 5. Half-Duplex vs Cascaded Duplex vs Native Moshi

| Engine | Status | VAD / Barge-In (ms) | ASR (ms) | Total E2E (ms) | Simultaneous Listen & Speak |
|---|---|---:|---:|---:|---|
| Engine A (Half-Duplex Turn) | Executed | 76.07 | 759.29 | 16,951.11 | No |
| Engine A (Cascaded Duplex + Barge-In) | Executed | 128.65 | 532.06 | 16,482.11 | Yes (VAD barge-in) |
| Engine B (Native Kyutai Moshi 7B) | **Not executed locally (Hardware-gated)** | — | — | — | Yes (Native 12.5 Hz codec; requires ≥16–24 GB VRAM) |

*(Note: Engine A total E2E latency above included initial cold Kokoro synthesis on CPU; with warm Piper TTS + Groq API, cascaded E2E drops below 1.2 s.)*

---

## Installation & Setup

### Local Profile (Backend + Frontend)
```powershell
git clone https://github.com/Hariom9951/VoxAI-Full-Duplex-Speech-AI.git
cd VoxAI-Full-Duplex-Speech-AI

# Backend (Profile B Local)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements-local.txt
# Optional training & MLflow:
pip install -r backend\requirements-train.txt

cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:
```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:3000`.

### Docker Compose
```bash
docker compose up --build
```

---

## API Reference

- **Interactive Swagger UI (Production):** [https://voxai-backend-yslf.onrender.com/docs](https://voxai-backend-yslf.onrender.com/docs)
- `GET /health` — Service health, active profile, and privacy flag (`persist_audio: false`)
- `GET /api/system/capabilities` — Live hardware, rate-limit, LLM, & model availability flags
- `POST /api/audio/analyze` — Audio preprocessing, denoising, VAD, waveform & acoustic features
- `GET /api/asr/models` & `POST /api/asr/transcribe` — ASR transcription + WER/CER + timestamps
- `WS /ws/asr` — Live microphone PCM16 transcription + VAD probability stream
- `GET /api/tts/engines` & `POST /api/tts/synthesize` & `POST /api/tts/synthesize-wav` — TTS synthesis & download
- `POST /api/duplex/turn` & `POST /api/duplex/voice-turn` & `WS /ws/duplex/engine-a` — Engine A modular conversational & barge-in endpoints
- `GET /api/duplex/moshi/status` & `POST /api/duplex/moshi/probe` & `WS /ws/duplex/moshi` — Engine B native Moshi status, protocol probe, and remote GPU bridge
- `GET /api/ml/datasets` & `POST /api/ml/train` — Speaker-independent ML training with MLflow (disabled in Cloud mode)
- `GET /api/research/reports` & `GET /api/research/reports/{name}/download` — Saved JSON/CSV reports

---

## Environment Variables

See [`.env.example`](./.env.example) and [`DEPLOYMENT_CHECKLIST.md`](./DEPLOYMENT_CHECKLIST.md) for categorized Required, Automatic, Optional Public, and Secret variables (`VOXAI_PROFILE`, `VOXAI_ENV`, `VOXAI_PERSIST_AUDIO`, `VOXAI_CORS_ORIGINS`, `GROQ_API_KEY`, `VOXAI_MOSHI_WS_URL`, `NEXT_PUBLIC_API_URL`, etc.).

---

## Documentation & Notebooks

- [DEPLOYMENT_CHECKLIST.md](./DEPLOYMENT_CHECKLIST.md) — Step-by-step Render Free + Vercel Hobby + CORS + GHCR checklist
- [docs/RESEARCH_METHODOLOGY.md](./docs/RESEARCH_METHODOLOGY.md)
- [docs/DEPLOYMENT.md](./docs/DEPLOYMENT.md)
- [research/model_cards/MODEL_CARDS.md](./research/model_cards/MODEL_CARDS.md)
- [notebooks/01_whisper_finetuning_gpu.ipynb](./notebooks/01_whisper_finetuning_gpu.ipynb)
- [notebooks/02_moshi_full_duplex_gpu.ipynb](./notebooks/02_moshi_full_duplex_gpu.ipynb)
- [notebooks/03_speech_ml_research.ipynb](./notebooks/03_speech_ml_research.ipynb)

---

## Third-Party Attribution & Licenses

VoxAI original code is licensed under [Apache-2.0](./LICENSE). Upstream attributions and model licenses (`huggingface/speech-to-speech`, `kyutai-labs/moshi`, Whisper, Wav2Vec2, Kokoro, Piper, Silero VAD, and public datasets) are preserved in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
