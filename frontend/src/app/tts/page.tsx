"use client";

import React, { useEffect, useState } from "react";
import { Download, Play, Volume2 } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { playBase64Wav, speakBrowserTTS } from "@/lib/audio";
import { AlertBox, Badge, Button, Card, CardBody, CardHeader } from "@/components/ui";

interface TTSEngine {
  id: string;
  display_name: string;
  available: boolean;
  supports_streaming: boolean;
  languages: string[];
  voices: string[];
  sample_rate: number;
  notes: string;
}

export default function TTSLabPage() {
  const [engines, setEngines] = useState<TTSEngine[]>([]);
  const [engine, setEngine] = useState("browser");
  const [voice, setVoice] = useState("af_heart");
  const [language, setLanguage] = useState("en-us");
  const [speed, setSpeed] = useState(1.0);
  const [text, setText] = useState(
    "Hello! VoxAI supports Kokoro-82M, Piper ONNX, and Browser Web Speech synthesis with latency benchmarking."
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{
    engine: string;
    mode: string;
    sample_rate: number;
    audio_duration_s: number;
    inference_latency_ms: number;
    first_chunk_latency_ms: number;
    real_time_factor: number;
    audio_base64: string | null;
  } | null>(null);

  useEffect(() => {
    apiFetch<{ engines: TTSEngine[] }>("/api/tts/engines")
      .then((d) => {
        setEngines(d.engines);
        const firstAvail = d.engines.find((e) => e.available);
        if (firstAvail) setEngine(firstAvail.id);
      })
      .catch(() => {});
  }, []);

  const currentMeta = engines.find((e) => e.id === engine);

  const handleSynthesize = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<NonNullable<typeof result>>("/api/tts/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, engine, voice, language, speed }),
      });
      setResult(res);
      if (res.audio_base64) playBase64Wav(res.audio_base64);
      else if (res.mode === "client_web_speech_api") speakBrowserTTS(text, language, speed);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Synthesis failed");
    } finally {
      setLoading(false);
    }
  };

  const downloadWav = () => {
    if (!result?.audio_base64) return;
    const bin = atob(result.audio_base64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const blob = new Blob([bytes], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `voxai_${engine}.wav`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Text-to-Speech Lab (TTS)"
          subtitle="Compare Kokoro-82M, Piper ONNX, and lightweight Browser Web Speech API with speed control and RTF measurement."
        />
        <CardBody className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-3">
            {engines.map((eng) => (
              <button
                key={eng.id}
                type="button"
                onClick={() => {
                  setEngine(eng.id);
                  if (eng.voices.length > 0) setVoice(eng.voices[0]);
                }}
                className={`rounded-lg border p-3 text-left transition ${
                  engine === eng.id ? "border-primary bg-primary/10" : "border-border hover:bg-muted/50"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold">{eng.display_name}</span>
                  <Badge variant={eng.available ? "success" : "outline"}>
                    {eng.available ? "Available" : "Local Missing"}
                  </Badge>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">{eng.notes}</p>
              </button>
            ))}
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            <label className="text-xs font-medium space-y-1">
              <span>Voice</span>
              <select
                value={voice}
                onChange={(e) => setVoice(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              >
                {(currentMeta?.voices || ["browser-default"]).map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-xs font-medium space-y-1">
              <span>Language</span>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              >
                {(currentMeta?.languages || ["en-us"]).map((l) => (
                  <option key={l} value={l}>
                    {l}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-xs font-medium space-y-1">
              <span>Speed ({speed.toFixed(2)}x)</span>
              <input
                type="range"
                min={0.5}
                max={2.0}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                className="w-full pt-2"
              />
            </label>
          </div>

          <textarea
            rows={4}
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="w-full rounded-lg border border-border bg-background p-3 text-sm"
            placeholder="Enter text to synthesize..."
          />

          <div className="flex flex-wrap gap-3">
            <Button onClick={handleSynthesize} disabled={loading || !text.trim()}>
              <Volume2 className="h-4 w-4" /> {loading ? "Synthesizing..." : "Synthesize & Play"}
            </Button>
            {result?.audio_base64 && (
              <>
                <Button variant="secondary" onClick={() => playBase64Wav(result.audio_base64!)}>
                  <Play className="h-4 w-4" /> Replay
                </Button>
                <Button variant="secondary" onClick={downloadWav}>
                  <Download className="h-4 w-4" /> Download WAV
                </Button>
              </>
            )}
          </div>

          {error && <AlertBox variant="error">{error}</AlertBox>}

          {result && (
            <div className="grid gap-3 sm:grid-cols-4 rounded-lg border border-border bg-muted/20 p-4">
              <div>
                <div className="text-xs text-muted-foreground">Inference Latency</div>
                <div className="text-lg font-bold">{result.inference_latency_ms} ms</div>
              </div>
              <div>
                <div className="text-xs text-muted-foreground">First Chunk</div>
                <div className="text-lg font-bold">{result.first_chunk_latency_ms} ms</div>
              </div>
              <div>
                <div className="text-xs text-muted-foreground">Audio Duration</div>
                <div className="text-lg font-bold">{result.audio_duration_s} s</div>
              </div>
              <div>
                <div className="text-xs text-muted-foreground">Real-Time Factor</div>
                <div className="text-lg font-bold">{result.real_time_factor}</div>
              </div>
            </div>
          )}
        </CardBody>
      </Card>
    </div>
  );
}
