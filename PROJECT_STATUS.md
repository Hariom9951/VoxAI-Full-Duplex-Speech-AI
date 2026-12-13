# VoxAI – Full-Duplex Speech AI: Project Status

Last updated: 2026-12-13

## Phase Tracker
| Phase | Name | Status | Verification & Notes |
|---|---|---|---|
| 1 | Repository analysis and system inspection | Completed | Analyzed `references/speech-to-speech` (Apache-2.0) and `references/moshi` (MIT/Apache-2.0/CC-BY-4.0). Audited hardware: Win11, i5-1135G7, 7.75 GB RAM, MX450 2 GB VRAM, C: 10.57 GB free -> venv/HF cache placed on D:. |
| 2 | Project architecture and Git initialization | Completed | Initialized independent Git repo (`main`), `.gitignore`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `.env.example`, separate requirement files, and remote `origin`. |
| 3 | ASR and audio preprocessing | Completed | Implemented `backend/app/audio/` (preprocessing, SciPy/noisereduce denoising, Silero VAD, MFCC/Mel/ZCR/RMS/Centroid) and `backend/app/asr/` (Faster-Whisper, Whisper Tiny, Whisper Base, Wav2Vec2, WER/CER). |
| 4 | Text-to-speech | Completed | Implemented `backend/app/tts/service.py` (Kokoro-82M, Piper ONNX, Browser Web Speech fallback, streaming + WAV download + RTF benchmark). |
| 5 | Conversational AI | Completed | Implemented Engine A (`backend/app/duplex/llm.py`, `barge_in.py`, `engine_a.py`) with Groq, Ollama, local fallback, and false-interruption recovery. |
| 6 | Native full-duplex integration | Completed | Implemented Engine B (`backend/app/duplex/engine_b_moshi.py`) with Mimi 12.5 Hz geometry, `0x00`/`0x01`/`0x02` binary framing, protocol probe, and remote GPU WebSocket bridge. Local 7B inference honestly gated on hardware < 16 GB VRAM. |
| 7 | ML training pipelines | Completed | Implemented `backend/app/ml/` (speaker-independent `GroupShuffleSplit`, Logistic Regression, Random Forest, PyTorch BiLSTM, Whisper Tiny LoRA FT, MLflow tracking). |
| 8 | Research and benchmarking | Completed | Executed real experiments (`backend/scripts/run_real_experiments.py`) and saved verified JSON/CSV reports in `research/reports/` and charts in `research/plots/`. |
| 9 | Frontend and backend integration | Completed | Built 9-workspace Next.js 15 TypeScript UI (`frontend/src/app/`) with dark/light modes, waveforms, Recharts charts, WebSockets, and `next build` passing. |
| 10 | Testing and optimization | Completed | `ruff check`, `bandit -c pyproject.toml -r app -ll`, `pytest -v` (12/12 passed), `npm run typecheck`, `npm test`, and `npm run build` all passing. |
| 11 | Docker and GitHub Actions | Completed | Fixed `.gitignore` (`lib/` -> `/lib/`), tracked `frontend/src/lib/`, added `.dockerignore`, configured GHCR images (`ghcr.io/hariom9951/voxai-full-duplex-speech-ai:latest`, 125.03 MB compressed), verified Profile A cloud RSS (116.8 MB), upgraded Next.js to 16.5.x (0 npm audit vulns), and hardened CORS/rate/WS limits for Render + Vercel. |
| 12 | Documentation and deployment | Completed | Updated `README.md`, `docs/DEPLOYMENT.md`, `.env.example`, `render.yaml`, and added `DEPLOYMENT_CHECKLIST.md` with exact Render Free + Vercel Hobby steps. |
