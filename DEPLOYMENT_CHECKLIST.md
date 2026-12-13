# VoxAI Production Deployment Checklist (Render Free + Vercel Hobby)

Follow steps **A through J** in order. No paid services or databases are required.

---

## A. GitHub Container Registry (GHCR) Package Visibility Settings
1. Open your GitHub profile → **Packages** (`https://github.com/Hariom9951?tab=packages`).
2. Select package **`voxai-full-duplex-speech-ai`** (published from `backend/Dockerfile.cloud`).
3. Open **Package settings** → **Danger Zone** → **Change package visibility** → set to **Public** so Render Free can pull `ghcr.io/hariom9951/voxai-full-duplex-speech-ai:latest` without registry credentials.
   *(If you keep the package Private, you must configure a GitHub Classic PAT with `read:packages` in Render's Registry Credentials.)*

---

## B. Render Backend Deployment Settings (Existing Image)
1. Sign in to [Render](https://dashboard.render.com/) → **New +** → **Web Service** → **Deploy an existing image from a registry**.
2. Configure:
   - **Image URL:** `ghcr.io/hariom9951/voxai-full-duplex-speech-ai:latest`
   - **Name:** e.g. `voxai-backend`
   - **Region:** Choose nearest region (same general region as Vercel users reduces latency)
   - **Instance Type:** **Free** (512 MB RAM, 0.1 CPU)
   - **Health Check Path:** `/health`
   - **Docker Command:** Leave blank (uses `CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]`)

---

## C. Render Environment Variables
Add the following environment variables in Render → **Environment**:

| Key | Value | Category |
|---|---|---|
| `VOXAI_PROFILE` | `cloud` | Required |
| `VOXAI_ENV` | `production` | Required |
| `VOXAI_PERSIST_AUDIO` | `false` | Required |
| `VOXAI_CORS_ORIGINS` | `https://<your-vercel-domain>.vercel.app` | Required (set exact URL in Step G) |
| `GROQ_API_KEY` | `<your-groq-api-key>` | Optional Secret (leave unset for deterministic fallback) |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Optional Public |
| `VOXAI_MOSHI_MODE` | `disabled` | Optional Public (`remote` only if GPU server attached) |
| `VOXAI_MOSHI_WS_URL` | `wss://<your-gpu-moshi-tunnel>/api/chat` | Optional Public |
| `VOXAI_RATE_LIMIT_RPM` | `60` | Optional Public |
| `VOXAI_LLM_RATE_LIMIT_RPM` | `15` | Optional Public |
| `PORT` | *(Injected automatically by Render)* | Automatic |

---

## D. Backend Health Check Verification
1. Wait for Render deploy status to show **Live**.
2. Open `https://<your-render-service>.onrender.com/health` in a browser or run:
   ```bash
   curl -fsS https://<your-render-service>.onrender.com/health
   ```
3. Expected response:
   ```json
   {"status":"ok","service":"voxai-backend","profile":"cloud","persist_audio":false}
   ```

---

## E. Vercel Frontend Deployment Settings
1. Sign in to [Vercel](https://vercel.com/) → **Add New…** → **Project**.
2. Import GitHub repository `Hariom9951/VoxAI-Full-Duplex-Speech-AI`.
3. Configure Build & Output Settings:
   - **Framework Preset:** `Next.js`
   - **Root Directory:** `frontend`
   - **Node.js Version:** `22.x` (matches `frontend/package.json` `engines`)
   - **Install Command:** `npm ci` (or default `npm install`)
   - **Build Command:** `npm run build`

---

## F. Vercel Environment Variables
Add in Vercel → **Project Settings** → **Environment Variables** (Production & Preview):

| Key | Value | Category |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `https://<your-render-service>.onrender.com` *(no trailing slash)* | Required Public |
| `NEXT_PUBLIC_VOXAI_PROFILE` | `cloud` | Optional Public |
| `NEXT_PUBLIC_WS_URL` | *(Leave unset — auto-derives `wss://` from `NEXT_PUBLIC_API_URL`)* | Optional Public |

Never place `GROQ_API_KEY` or any secret in `NEXT_PUBLIC_*` variables.

Deploy the Vercel project and note the assigned production origin (e.g. `https://<your-project>.vercel.app`).

---

## G. Production CORS & WebSocket Origin Configuration
1. Go back to **Render** → your web service → **Environment**.
2. Set `VOXAI_CORS_ORIGINS` to your **exact** Vercel production origin (no trailing slash, no `*`):
   ```text
   https://<your-project>.vercel.app
   ```
   If you also have a custom domain, comma-separate them:
   ```text
   https://<your-project>.vercel.app,https://<your-custom-domain>
   ```
3. *(Optional for Vercel Preview URLs only)*: Set `VOXAI_CORS_ORIGIN_REGEX` to match your project's preview subdomains, e.g. `^https://voxai-.*-hariom9951\.vercel\.app$`.
4. Save changes on Render (restarts the service cleanly with zero image rebuild required).

---

## H. Post-Deployment Verification
1. **Overview Dashboard (`/`):** Confirm Profile shows `A (Cloud 512MB)`, hardware shows Linux container specs, saved benchmark count shows `5`, and `Browser TTS` / `Engine A` are `Available`.
2. **AI Voice Assistant (`/assistant`):** Send a text turn; verify reply via Groq (if `GROQ_API_KEY` set) or deterministic fallback (if unset) and Browser Web Speech playback.
3. **Speech Recognition Lab (`/asr`):** Test **Browser Speech ASR (Cloud-Safe)** with microphone permission + WER/CER calculation; confirm server Whisper/Wav2Vec2 gracefully report cloud-disabled notice.
4. **Text-to-Speech Lab (`/tts`):** Test **Browser Web Speech TTS**.
5. **Full-Duplex Lab (`/full-duplex`):** Test Engine A live `wss://` mic stream (`/ws/duplex/engine-a`) and verify Engine B Native Moshi reports hardware-gated unless `VOXAI_MOSHI_WS_URL` is configured.
6. **Audio Processing Lab (`/audio`):** Upload a short `.wav` file and confirm SNR, Silero/Energy VAD fallback, MFCCs, and waveform chart render.
7. **Model Training Lab (`/training`), Benchmarking (`/benchmarking`), & Research Reports (`/reports`):** Verify precomputed benchmark tables, Recharts plots, and `.json`/`.csv` report downloads load without errors.

---

## I. Troubleshooting Instructions
- **Slow initial load (30–50s):** Render Free instances sleep after 15 minutes of inactivity. The frontend automatically retries cold-start timeouts and shows a waking banner; refresh once if needed.
- **CORS error in browser DevTools:** Verify `VOXAI_CORS_ORIGINS` on Render matches `window.location.origin` **character-for-character** (exact `https://`, no trailing `/`).
- **WebSocket connection fails (`wss://`):** Ensure `NEXT_PUBLIC_API_URL` begins with `https://` (so `buildWebSocketUrl` produces `wss://`) and `VOXAI_CORS_ORIGINS` includes the Vercel origin (WebSockets check the `Origin` header).
- **Render pull error (`denied` / `unauthorized`):** Confirm GHCR package `voxai-full-duplex-speech-ai` visibility is set to **Public** (Step A).
- **429 Too Many Requests:** Built-in per-IP rate limiting (`VOXAI_RATE_LIMIT_RPM=60`, `VOXAI_LLM_RATE_LIMIT_RPM=15`) triggered; wait 60s or tune via Render env vars without rebuilding.

---

## J. Future Deployment / Update Procedure
1. Push changes to `main` on GitHub.
2. GitHub Actions (`VoxAI CI/CD`) automatically runs `backend-ci`, `frontend-ci`, and `docker-ghcr`, publishing an updated `ghcr.io/hariom9951/voxai-full-duplex-speech-ai:latest`.
3. Vercel automatically redeploys `frontend/` on `main` pushes.
4. On Render, click **Manual Deploy** → **Deploy latest image** (or enable Render's Deploy Hook webhook).
