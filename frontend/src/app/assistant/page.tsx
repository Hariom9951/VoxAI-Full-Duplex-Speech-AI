"use client";

import React, { useRef, useState } from "react";
import { Mic, Send, Square, Trash2, Volume2 } from "lucide-react";
import { apiFetch, resolveApiUrl } from "@/lib/api";
import {
  downsampleBuffer,
  encodeFloat32ToWavBlob,
  playBase64Wav,
  speakBrowserTTS,
  stopBrowserTTS,
} from "@/lib/audio";
import { AlertBox, Badge, Button, Card, CardBody, CardHeader } from "@/components/ui";

interface TurnMessage {
  role: "user" | "assistant";
  text: string;
  latencies?: Record<string, number>;
  provider?: string;
}

export default function AssistantPage() {
  const [messages, setMessages] = useState<TurnMessage[]>([]);
  const [inputText, setInputText] = useState("");
  const [ttsEngine, setTtsEngine] = useState("browser");
  const [asrModel, setAsrModel] = useState("faster-whisper");
  const [language, setLanguage] = useState("en");
  const [recording, setRecording] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [waveform, setWaveform] = useState<number[]>(new Array(32).fill(0));

  const chunksRef = useRef<Float32Array[]>([]);
  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const sendTextTurn = async () => {
    if (!inputText.trim() || loading) return;
    const text = inputText.trim();
    setInputText("");
    setError(null);
    setLoading(true);
    setMessages((prev) => [...prev, { role: "user", text }]);
    try {
      const res = await apiFetch<{
        assistant_text: string;
        latencies_ms: Record<string, number>;
        llm_provider: string;
        tts_mode: string;
        audio_base64: string | null;
      }>("/api/duplex/turn", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: "assistant_ui",
          user_text: text,
          tts_engine: ttsEngine,
          language,
        }),
      });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: res.assistant_text,
          latencies: res.latencies_ms,
          provider: res.llm_provider,
        },
      ]);
      if (res.audio_base64) playBase64Wav(res.audio_base64);
      else if (res.tts_mode === "client_web_speech_api") speakBrowserTTS(res.assistant_text);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Turn failed");
    } finally {
      setLoading(false);
    }
  };

  const startRecording = async () => {
    setError(null);
    stopBrowserTTS();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const source = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      chunksRef.current = [];
      proc.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        chunksRef.current.push(new Float32Array(input));
        const bars = Array.from({ length: 32 }, (_, i) => {
          const idx = Math.floor((i * input.length) / 32);
          return Math.min(1, Math.abs(input[idx]) * 4);
        });
        setWaveform(bars);
      };
      source.connect(proc);
      proc.connect(ctx.destination);
      streamRef.current = stream;
      ctxRef.current = ctx;
      setRecording(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Microphone access denied");
    }
  };

  const stopAndSendAudio = async () => {
    setRecording(false);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    const sr = ctxRef.current?.sampleRate || 48000;
    await ctxRef.current?.close();

    const totalLen = chunksRef.current.reduce((s, c) => s + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunksRef.current) {
      merged.set(c, offset);
      offset += c.length;
    }
    const down = downsampleBuffer(merged, sr, 16000);
    const wavBlob = encodeFloat32ToWavBlob(down, 16000);

    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", wavBlob, "mic.wav");
      fd.append("session_id", "assistant_ui");
      fd.append("asr_model", asrModel);
      fd.append("tts_engine", ttsEngine);
      fd.append("language", language);

      const baseUrl = resolveApiUrl();
      if (!baseUrl) throw new Error("NEXT_PUBLIC_API_URL is not configured.");
      const resp = await fetch(`${baseUrl}/api/duplex/voice-turn`, { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Voice turn failed");
      setMessages((prev) => [
        ...prev,
        { role: "user", text: data.user_text || "(silence detected)" },
        {
          role: "assistant",
          text: data.assistant_text || "(no response)",
          latencies: data.latencies_ms,
          provider: data.llm_provider,
        },
      ]);
      if (data.audio_base64) playBase64Wav(data.audio_base64);
      else if (data.tts_mode === "client_web_speech_api" && data.assistant_text) {
        speakBrowserTTS(data.assistant_text);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Voice turn failed");
    } finally {
      setLoading(false);
      setWaveform(new Array(32).fill(0));
    }
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="AI Voice Assistant (Engine A: Modular ASR + LLM + TTS)"
          subtitle="Speak into your microphone or type a message. Supports Groq, Ollama, or local deterministic fallback."
          action={
            <Button variant="secondary" onClick={() => setMessages([])}>
              <Trash2 className="h-4 w-4" /> Clear
            </Button>
          }
        />
        <CardBody className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-3">
            <label className="text-xs font-medium space-y-1">
              <span>ASR Model</span>
              <select
                value={asrModel}
                onChange={(e) => setAsrModel(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              >
                <option value="faster-whisper">Faster-Whisper Tiny</option>
                <option value="whisper-tiny">Whisper Tiny</option>
                <option value="whisper-base">Whisper Base</option>
                <option value="wav2vec2">Wav2Vec2 960h (EN)</option>
              </select>
            </label>
            <label className="text-xs font-medium space-y-1">
              <span>TTS Engine</span>
              <select
                value={ttsEngine}
                onChange={(e) => setTtsEngine(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              >
                <option value="browser">Browser Web Speech (Cloud-Safe)</option>
                <option value="kokoro">Kokoro-82M (Local Neural)</option>
                <option value="piper">Piper ONNX (Local Neural)</option>
              </select>
            </label>
            <label className="text-xs font-medium space-y-1">
              <span>Language</span>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              >
                <option value="en">English (en)</option>
                <option value="hi">Hindi (hi)</option>
              </select>
            </label>
          </div>

          {error && <AlertBox variant="error">{error}</AlertBox>}

          {/* Live waveform visualizer */}
          <div className="flex h-12 items-center justify-center gap-1 rounded-lg border border-border bg-muted/40 px-4">
            {waveform.map((v, i) => (
              <div
                key={i}
                className="w-1.5 rounded-full bg-primary transition-all"
                style={{ height: `${Math.max(12, Math.round(v * 100))}%` }}
              />
            ))}
          </div>

          {/* Conversation log */}
          <div className="h-80 overflow-y-auto space-y-3 rounded-lg border border-border p-4 bg-background/50">
            {messages.length === 0 && (
              <p className="text-center text-sm text-muted-foreground pt-24">
                Start speaking or type a prompt below to begin a multi-turn session.
              </p>
            )}
            {messages.map((m, idx) => (
              <div
                key={idx}
                className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}
              >
                <div
                  className={`max-w-[80%] rounded-xl px-4 py-2.5 text-sm ${
                    m.role === "user"
                      ? "bg-primary text-primary-foreground"
                      : "bg-muted text-foreground"
                  }`}
                >
                  <div>{m.text}</div>
                  {m.latencies && (
                    <div className="mt-1.5 flex flex-wrap gap-1.5 text-[11px] opacity-80">
                      <Badge variant="outline">LLM: {m.provider}</Badge>
                      <Badge variant="outline">E2E: {m.latencies.total_e2e} ms</Badge>
                      <Badge variant="outline">ASR: {m.latencies.asr} ms</Badge>
                      <Badge variant="outline">TTS: {m.latencies.tts} ms</Badge>
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap gap-2">
            {!recording ? (
              <Button onClick={startRecording} disabled={loading}>
                <Mic className="h-4 w-4" /> Record Voice Turn
              </Button>
            ) : (
              <Button variant="danger" onClick={stopAndSendAudio}>
                <Square className="h-4 w-4" /> Stop & Send
              </Button>
            )}
            <Button variant="secondary" onClick={stopBrowserTTS}>
              <Volume2 className="h-4 w-4" /> Stop Playback
            </Button>
            <input
              type="text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && sendTextTurn()}
              placeholder="Or type a message..."
              className="flex-1 min-w-[200px] rounded-lg border border-border bg-background px-3 py-2 text-sm"
            />
            <Button onClick={sendTextTurn} disabled={loading || !inputText.trim()}>
              <Send className="h-4 w-4" /> {loading ? "Processing..." : "Send"}
            </Button>
          </div>
        </CardBody>
      </Card>
    </div>
  );
}
