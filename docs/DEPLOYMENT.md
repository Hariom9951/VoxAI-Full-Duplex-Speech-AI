# VoxAI Deployment Guide (Profile A Cloud vs Profile B Local/GPU)

## Profile A: Free-Tier Cloud Deployment (Render Free + Vercel Hobby)
- **Backend (Render Free <= 512 MB RAM):** Uses prebuilt GHCR image `ghcr.io/hariom9951/voxai-full-duplex-speech-ai:latest` (`backend/Dockerfile.cloud` + `backend/requirements-cloud.txt`). Zero `torch`, `transformers`, or model weights are bundled; measured RSS is **116.8 MB**.
- **Frontend (Vercel Hobby):** Builds directly from GitHub with Root Directory `frontend/` (Node.js 22.x). WebSockets connect directly from the user's browser (`wss://`) to the Render backend without passing through Vercel Functions.
- **Security & Privacy Controls:**
  - `VOXAI_PERSIST_AUDIO=false` (ephemeral in-memory processing, no permanent disk recordings).
  - Production CORS disables `*` wildcards; REST and WebSocket `Origin` headers are validated against `VOXAI_CORS_ORIGINS` / `VOXAI_CORS_ORIGIN_REGEX`.
  - Per-IP sliding-window rate limits (`VOXAI_RATE_LIMIT_RPM`, `VOXAI_LLM_RATE_LIMIT_RPM`), WebSocket concurrency/session/message limits, audio magic-byte & duration validation (`VOXAI_MAX_AUDIO_DURATION_S`), and security headers (`nosniff`, `DENY`).
  - Optional external AI disclosure: when `GROQ_API_KEY` is configured on Render, conversation text turns are sent to Groq's API; otherwise Engine A uses the built-in local fallback.
- **Step-by-step instructions:** See [DEPLOYMENT_CHECKLIST.md](file:///c:/Users/HP/OneDrive/Desktop/VoxAI/DEPLOYMENT_CHECKLIST.md).

## Profile B: Full Local / Docker / GPU Setup
### Local Development
```powershell
python -m venv D:\voxai-venv
D:\voxai-venv\Scripts\pip install -r backend\requirements-local.txt
# Optional training & MLflow:
D:\voxai-venv\Scripts\pip install -r backend\requirements-train.txt
cd backend
D:\voxai-venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000

cd frontend
npm ci
npm run dev
```

### Docker Compose (Local Full Stack)
```bash
docker compose up --build
```

### Connecting Engine B (Native Moshi Full-Duplex)
1. Launch `notebooks/02_moshi_full_duplex_gpu.ipynb` on a GPU host with >=16–24 GB VRAM (e.g. L4 / A100).
2. Set `VOXAI_MOSHI_MODE=remote` and `VOXAI_MOSHI_WS_URL=wss://<moshi-gpu-tunnel>/api/chat` in Render or `.env`.
3. Restart/redeploy backend (no image rebuild required) and open `/full-duplex`.
