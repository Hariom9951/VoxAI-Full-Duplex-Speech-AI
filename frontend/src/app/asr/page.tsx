"use client";

import React, { useEffect, useRef, useState } from "react";
import { Mic, Square, Upload } from "lucide-react";
import { API_URL, WS_URL, apiFetch } from "@/lib/api";
import { downsampleBuffer, float32ToPcm16Bytes } from "@/lib/audio";
import { AlertBox, Badge, Button, Card, CardBody, CardHeader } from "@/components/ui";

interface ASRModelInfo {
  id: string;
  display_name: string;
  hf_repo: string;
  supported_languages: string[];
  available: boolean;
  notes: string;
}

interface ASRResult {
  model_id: string;
  display_name: string;
  text: string;
  language: string;
  confidence: number | null;
  segments: { start_s: number; end_s: number; text: string; confidence: number | null }[];
  audio_duration_s: number;
  inference_latency_ms: number;
  real_time_factor: number;
  memory_rss_mb: number | null;
  vad?: { backend: string; speech_duration_s: number; silence_duration_s: number } | null;
  metrics?: { wer: number; cer: number; reference: string; hypothesis: string } | null;
}

export default function ASRLabPage() {
  const [models, setModels] = useState<ASRModelInfo[]>([]);
  const [modelId, setModelId] = useState("faster-whisper");
  const [language, setLanguage] = useState("en");
  const [denoise, setDenoise] = useState(false);
  const [applyVad, setApplyVad] = useState(true);
  const [referenceText, setReferenceText] = useState("");
  const [result, setResult] = useState<ASRResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Live WS streaming
  const [liveActive, setLiveActive] = useState(false);
  const [vadProb, setVadProb] = useState(0);
  const wsRef = useRef<WebSocket | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    apiFetch<{ models: ASRModelInfo[] }>("/api/asr/models")
      .then((d) => setModels(d.models))
      .catch(() => {});
  }, []);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("model_id", modelId);
      fd.append("language", language);
      fd.append("denoise", String(denoise));
      fd.append("apply_vad", String(applyVad));
      fd.append("reference_text", referenceText);

      const resp = await fetch(`${API_URL}/api/asr/transcribe`, { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Transcription failed");
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Transcription failed");
    } finally {
      setLoading(false);
    }
  };

  const startLiveMic = async () => {
    setError(null);
    try {
      const ws = new WebSocket(`${WS_URL}/ws/asr`);
      wsRef.current = ws;
      ws.onopen = () => {
        ws.send(JSON.stringify({ type: "config", model_id: modelId, language }));
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "vad_level") {
          setVadProb(msg.speech_probability);
        } else if (msg.type === "final") {
          setResult(msg as ASRResult);
          setLoading(false);
        } else if (msg.type === "error") {
          setError(msg.detail);
          setLoading(false);
        }
      };

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const source = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      proc.onaudioprocess = (ev) => {
        if (ws.readyState !== WebSocket.OPEN) return;
        const down = downsampleBuffer(ev.inputBuffer.getChannelData(0), ctx.sampleRate, 16000);
        const pcm16 = float32ToPcm16Bytes(down);
        ws.send(pcm16.buffer);
      };
      source.connect(proc);
      proc.connect(ctx.destination);
      streamRef.current = stream;
      ctxRef.current = ctx;
      setLiveActive(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start microphone stream");
    }
  };

  const stopLiveMic = async () => {
    setLiveActive(false);
    setLoading(true);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    await ctxRef.current?.close();
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "flush" }));
    }
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Speech Recognition Lab (ASR)"
          subtitle="Benchmark Whisper Tiny, Whisper Base, Faster-Whisper, and Wav2Vec2 with Silero VAD, denoising, timestamps, WER & CER."
        />
        <CardBody className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {models.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setModelId(m.id)}
                className={`rounded-lg border p-3 text-left transition ${
                  modelId === m.id ? "border-primary bg-primary/10" : "border-border hover:bg-muted/50"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold">{m.display_name}</span>
                  <Badge variant={m.available ? "success" : "outline"}>
                    {m.available ? "Ready" : "Unavailable"}
                  </Badge>
                </div>
                <div className="mt-1 text-xs text-muted-foreground">{m.notes}</div>
                <div className="mt-2 text-[11px] text-muted-foreground">
                  Languages: {m.supported_languages.join(", ")}
                </div>
              </button>
            ))}
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <label className="text-xs font-medium space-y-1">
              <span>Language</span>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              >
                <option value="en">English (en)</option>
                <option value="hi">Hindi (hi — Whisper models)</option>
                <option value="auto">Auto-detect (Whisper)</option>
              </select>
            </label>
            <label className="flex items-center gap-2 text-sm pt-6">
              <input
                type="checkbox"
                checked={applyVad}
                onChange={(e) => setApplyVad(e.target.checked)}
              />
              Enable Silero VAD segmentation
            </label>
            <label className="flex items-center gap-2 text-sm pt-6">
              <input
                type="checkbox"
                checked={denoise}
                onChange={(e) => setDenoise(e.target.checked)}
              />
              Apply background noise reduction
            </label>
          </div>

          <label className="block text-xs font-medium space-y-1">
            <span>Reference Transcript (Optional — computes exact WER & CER)</span>
            <input
              type="text"
              value={referenceText}
              onChange={(e) => setReferenceText(e.target.value)}
              placeholder="Enter ground-truth text to compute Word Error Rate & Character Error Rate..."
              className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
            />
          </label>

          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90">
              <Upload className="h-4 w-4" />
              Upload Audio File
              <input type="file" accept="audio/*" onChange={handleFileUpload} className="hidden" />
            </label>

            {!liveActive ? (
              <Button variant="secondary" onClick={startLiveMic} disabled={loading}>
                <Mic className="h-4 w-4" /> Live Microphone (WebSocket)
              </Button>
            ) : (
              <Button variant="danger" onClick={stopLiveMic}>
                <Square className="h-4 w-4" /> Stop & Transcribe (VAD {(vadProb * 100).toFixed(0)}%)
              </Button>
            )}
          </div>

          {error && <AlertBox variant="error">{error}</AlertBox>}
          {loading && <div className="text-sm text-muted-foreground">Running ASR inference...</div>}

          {result && (
            <div className="space-y-4 rounded-xl border border-border bg-muted/20 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-sm font-semibold">{result.display_name}</div>
                <div className="flex flex-wrap gap-2">
                  <Badge>Lang: {result.language}</Badge>
                  <Badge>Latency: {result.inference_latency_ms} ms</Badge>
                  <Badge>RTF: {result.real_time_factor}</Badge>
                  {result.confidence !== null && (
                    <Badge variant="success">Confidence: {(result.confidence * 100).toFixed(1)}%</Badge>
                  )}
                </div>
              </div>

              <div className="rounded-lg border border-border bg-card p-3 text-base font-medium">
                {result.text || "(No speech transcribed)"}
              </div>

              {result.metrics && (
                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="rounded-lg border border-border bg-card p-3">
                    <div className="text-xs text-muted-foreground">Word Error Rate (WER)</div>
                    <div className="text-xl font-bold">{(result.metrics.wer * 100).toFixed(2)}%</div>
                  </div>
                  <div className="rounded-lg border border-border bg-card p-3">
                    <div className="text-xs text-muted-foreground">Character Error Rate (CER)</div>
                    <div className="text-xl font-bold">{(result.metrics.cer * 100).toFixed(2)}%</div>
                  </div>
                </div>
              )}

              {result.segments.length > 0 && (
                <div>
                  <div className="mb-2 text-xs font-semibold uppercase text-muted-foreground">
                    Timestamped Segments
                  </div>
                  <div className="space-y-1.5">
                    {result.segments.map((seg, idx) => (
                      <div
                        key={idx}
                        className="flex items-center justify-between rounded border border-border bg-card px-3 py-1.5 text-xs"
                      >
                        <span>
                          <strong className="text-primary">
                            [{seg.start_s.toFixed(2)}s → {seg.end_s.toFixed(2)}s]
                          </strong>{" "}
                          {seg.text}
                        </span>
                        {seg.confidence !== null && (
                          <span className="text-muted-foreground">
                            p={seg.confidence.toFixed(2)}
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </CardBody>
      </Card>
    </div>
  );
}
