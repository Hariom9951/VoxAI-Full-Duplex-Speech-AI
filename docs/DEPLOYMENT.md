# VoxAI Deployment Guide (Profile A Cloud vs Profile B Local/GPU)

## Profile A: Lightweight Cloud Demo (Render Free Tier <= 512 MB RAM)
1. **Backend on Render:**
   - Connect the GitHub repository to Render (`render.yaml` Blueprint included).
   - Uses `backend/Dockerfile.cloud` and `backend/requirements-cloud.txt` (zero `torch` / `transformers` / model weights, keeping memory well below 512 MB).
   - Set environment variables:
     - `VOXAI_PROFILE=cloud`
     - `VOXAI_PERSIST_AUDIO=false`
     - `GROQ_API_KEY=<optional free-tier Groq key>`
2. **Frontend on Vercel or Render:**
   - Root directory: `frontend/`
   - Build command: `npm run build`
   - Environment variables:
     - `NEXT_PUBLIC_API_URL=https://<your-render-backend>.onrender.com`
     - `NEXT_PUBLIC_WS_URL=wss://<your-render-backend>.onrender.com`
     - `NEXT_PUBLIC_VOXAI_PROFILE=cloud`
3. **Supported in Profile A:**
   - Overview Dashboard (live hardware/profile flags)
   - AI Voice Assistant (Browser Web Speech TTS + Groq/Local LLM)
   - Audio Processing Lab (SciPy STFT spectral gating, MFCC, ZCR, RMS, Centroid, Energy VAD)
   - Research & Benchmarking + Research Reports (serves verified precomputed JSON/CSV reports)

## Profile B: Full Local / Docker / GPU Setup
### Local Development
```powershell
# Backend
python -m venv D:\voxai-venv
D:\voxai-venv\Scripts\pip install -r backend\requirements-local.txt
# Optional training & MLflow:
D:\voxai-venv\Scripts\pip install -r backend\requirements-train.txt
cd backend
D:\voxai-venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000

# Frontend
cd frontend
npm install
npm run dev
```

### Docker Compose
```bash
docker compose up --build
```

### Connecting Engine B (Native Moshi Full-Duplex)
1. Launch `notebooks/02_moshi_full_duplex_gpu.ipynb` on a GPU with >=16–24 GB VRAM (e.g. L4 / A100).
2. Set `VOXAI_MOSHI_MODE=remote` and `VOXAI_MOSHI_WS_URL=wss://<moshi-gpu-tunnel>/api/chat` in `.env`.
3. Restart the backend and open `/full-duplex` in the UI.
