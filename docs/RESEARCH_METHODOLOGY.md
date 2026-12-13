# VoxAI Research Methodology, Limitations & Future Work

## 1. Experimental Methodology
1. **Speaker-Independent Splitting:** All ML classification experiments (`speech_activity`, `turn_taking`, `interruption_detection`) use `GroupShuffleSplit` keyed by `speaker_id` (70% train / 15% val / 15% test). No speaker in the test fold ever appears in training or validation.
2. **Clean vs Noisy ASR Robustness:** Clean utterances from `hf-internal-testing/librispeech_asr_dummy` are evaluated verbatim and compared against controlled 10 dB SNR additive Gaussian noise versions using identical `jiwer` normalization (`WER` and `CER`).
3. **Latency & Resource Measurement:** Every inference benchmark records wall-clock latency (`ms`), Real-Time Factor (`RTF = latency_s / audio_duration_s`), and process Resident Set Size (`RSS MB`).
4. **Zero Fabricated Metrics:** Only measured outputs from executed runs are stored in `research/reports/*.json` and `*.csv`. Hardware-gated models (such as 7B Moshi on an 8 GB RAM / 2 GB MX450 machine) are explicitly flagged as not executed locally.

## 2. Limitations
- **Local Hardware Ceiling (8 GB RAM / 2 GB MX450 VRAM):** Native 7B Moshi inference requires ~16–24 GB VRAM; local evaluation of Engine B focuses on framing/protocol probes while full 7B inference is delegated to `notebooks/02_moshi_full_duplex_gpu.ipynb` or remote GPU WebSocket bridging (`VOXAI_MOSHI_WS_URL`).
- **Small Dataset Subsets:** Local experiments use `hf-internal-testing/librispeech_asr_dummy` (73 utterances) and controlled speaker-overlap mixing as a reproducible proxy for full AMI Meeting Corpus / MUSAN training.
- **Hindi ASR & TTS Coverage:** Whisper Tiny/Base and Kokoro (`hf_alpha`/`hm_omega`) support Hindi, whereas `facebook/wav2vec2-base-960h` is English-only.

## 3. Future Work
- Run full-scale AMI Meeting Corpus + MUSAN overlap training on Colab/A100 GPU.
- Benchmark Whisper Base & Large-v3-Turbo LoRA fine-tuning on Common Voice Hindi (`hi`) and English (`en`).
- Add WebRTC (`aiortc`) transport alongside WebSockets for ultra-low-jitter browser audio streaming.
