"use client";

import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Mic, Radio, Square } from "lucide-react";
import { apiFetch, buildWebSocketUrl } from "@/lib/api";
import { downsampleBuffer, float32ToPcm16Bytes, speakBrowserTTS, stopBrowserTTS } from "@/lib/audio";
import { AlertBox, Badge, Button, Card, CardBody, CardHeader } from "@/components/ui";

interface MoshiStatus {
  engine: string;
  architecture: string;
  effective_state: string;
  local_gpu_feasible: boolean;
  remote_ws_url_configured: boolean;
  frame_rate_hz: number;
  frame_size_samples: number;
  theoretical_frame_latency_ms: number;
  practical_l4_latency_ms: number;
  blocker_reason: string | null;
}

export default function FullDuplexLabPage() {
  const [moshiStatus, setMoshiStatus] = useState<MoshiStatus | null>(null);
  const [probeResult, setProbeResult] = useState<string | null>(null);
  const [duplexMode, setDuplexMode] = useState<"half_duplex" | "cascaded_duplex">("cascaded_duplex");
  const [assistantSpeaking, setAssistantSpeaking] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [telemetry, setTelemetry] = useState<{
    speech_detected: boolean;
    barge_in_triggered: boolean;
    turn_complete_probability: number;
    detection_latency_ms: number;
    rms: number;
  } | null>(null);
  const [events, setEvents] = useState<string[]>([]);

  const [wsError, setWsError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    apiFetch<MoshiStatus>("/api/duplex/moshi/status")
      .then(setMoshiStatus)
      .catch(() => {});
  }, []);

  const runProbe = async () => {
    const res = await apiFetch<Record<string, unknown>>("/api/duplex/moshi/probe", { method: "POST" });
    setProbeResult(JSON.stringify(res, null, 2));
  };

  const simulateAssistantSpeech = () => {
    setAssistantSpeaking(true);
    const msg =
      "I am speaking continuously now. Try speaking into your microphone to test Engine A barge-in interruption detection.";
    speakBrowserTTS(msg);
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "state", assistant_speaking: true }));
    }
    setEvents((e) => ["Assistant started speaking (barge-in armed)", ...e.slice(0, 14)]);
  };

  const startDuplexStream = async () => {
    setWsError(null);
    const wsUrl = buildWebSocketUrl("/ws/duplex/engine-a");
    if (!wsUrl) {
      setWsError("WebSocket URL is not configured (NEXT_PUBLIC_API_URL missing).");
      return;
    }
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    ws.onerror = () => {
      setWsError("WebSocket connection failed. Check backend URL and CORS origin configuration.");
      setStreaming(false);
    };
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "state", assistant_speaking: assistantSpeaking }));
      setEvents((e) => ["Engine A duplex WebSocket connected", ...e]);
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "duplex_telemetry") {
        setTelemetry(msg);
        if (msg.barge_in_triggered) {
          stopBrowserTTS();
          setAssistantSpeaking(false);
          setEvents((e) => [
            `BARGE-IN DETECTED in ${msg.detection_latency_ms} ms — playback stopped!`,
            ...e.slice(0, 14),
          ]);
        }
      }
    };

    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    proc.onaudioprocess = (ev) => {
      if (ws.readyState !== WebSocket.OPEN) return;
      const down = downsampleBuffer(ev.inputBuffer.getChannelData(0), ctx.sampleRate, 16000);
      ws.send(float32ToPcm16Bytes(down).buffer);
    };
    src.connect(proc);
    proc.connect(ctx.destination);
    streamRef.current = stream;
    ctxRef.current = ctx;
    setStreaming(true);
  };

  const stopDuplexStream = async () => {
    setStreaming(false);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    await ctxRef.current?.close();
    wsRef.current?.close();
  };

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Engine A */}
        <Card>
          <CardHeader
            title="Engine A: Modular Cascaded Pipeline"
            subtitle="Silero VAD -> ASR -> Turn/Barge-In Detector -> LLM -> TTS"
            action={<Badge variant="success">Active</Badge>}
          />
          <CardBody className="space-y-4">
            {wsError && <AlertBox variant="error">{wsError}</AlertBox>}

            <div className="flex flex-wrap gap-2">
              <Button
                variant={duplexMode === "cascaded_duplex" ? "primary" : "secondary"}
                onClick={() => setDuplexMode("cascaded_duplex")}
              >
                Cascaded Full-Duplex (Barge-In)
              </Button>
              <Button
                variant={duplexMode === "half_duplex" ? "primary" : "secondary"}
                onClick={() => setDuplexMode("half_duplex")}
              >
                Half-Duplex (Turn-Based)
              </Button>
            </div>

            {wsError && <AlertBox variant="error">{wsError}</AlertBox>}

            <div className="flex flex-wrap gap-2">
              {!streaming ? (
                <Button onClick={startDuplexStream}>
                  <Mic className="h-4 w-4" /> Start Duplex Mic Stream
                </Button>
              ) : (
                <Button variant="danger" onClick={stopDuplexStream}>
                  <Square className="h-4 w-4" /> Stop Mic Stream
                </Button>
              )}
              <Button variant="secondary" onClick={simulateAssistantSpeech}>
                <Radio className="h-4 w-4" /> Simulate Assistant Speaking
              </Button>
            </div>

            {telemetry && (
              <div className="grid grid-cols-2 gap-3 rounded-lg border border-border bg-muted/20 p-3 text-xs">
                <div>
                  Speech Detected:{" "}
                  <strong>{telemetry.speech_detected ? "YES" : "No"}</strong>
                </div>
                <div>
                  Barge-In:{" "}
                  <strong className={telemetry.barge_in_triggered ? "text-rose-500" : ""}>
                    {telemetry.barge_in_triggered ? "TRIGGERED" : "Idle"}
                  </strong>
                </div>
                <div>
                  Turn-Complete Prob: <strong>{(telemetry.turn_complete_probability * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  Detect Latency: <strong>{telemetry.detection_latency_ms} ms</strong>
                </div>
              </div>
            )}

            <div className="h-40 overflow-y-auto rounded-lg border border-border bg-background p-3 text-xs space-y-1">
              {events.length === 0 ? (
                <span className="text-muted-foreground">Duplex events will appear here...</span>
              ) : (
                events.map((ev, i) => <div key={i}>• {ev}</div>)
              )}
            </div>
          </CardBody>
        </Card>

        {/* Engine B */}
        <Card>
          <CardHeader
            title="Engine B: Native Kyutai Moshi Full-Duplex"
            subtitle="End-to-end 24kHz -> 12.5Hz Mimi codec + Temporal/Depth Transformer + Inner Monologue"
            action={
              <Badge
                variant={
                  moshiStatus?.effective_state === "local_gpu_ready" ||
                  moshiStatus?.effective_state === "remote_gpu_bridge_configured"
                    ? "success"
                    : "warning"
                }
              >
                {moshiStatus?.effective_state === "local_gpu_ready"
                  ? "Local GPU Ready"
                  : moshiStatus?.effective_state === "remote_gpu_bridge_configured"
                  ? "Remote GPU Bridge"
                  : "Hardware Gated"}
              </Badge>
            }
          />
          <CardBody className="space-y-4">
            {moshiStatus && (
              <>
                <div className="grid grid-cols-2 gap-3 text-xs rounded-lg border border-border p-3">
                  <div>Frame Rate: <strong>{moshiStatus.frame_rate_hz} Hz</strong></div>
                  <div>Frame Size: <strong>{moshiStatus.frame_size_samples} samples (80 ms)</strong></div>
                  <div>Theoretical Codec Latency: <strong>{moshiStatus.theoretical_frame_latency_ms} ms</strong></div>
                  <div>L4 GPU Latency (Paper): <strong>~{moshiStatus.practical_l4_latency_ms} ms</strong></div>
                </div>

                {moshiStatus.blocker_reason ? (
                  <AlertBox variant="warning" title="7B Weights Not Loaded Locally (Honest Hardware Gate)">
                    <div className="flex items-start gap-2">
                      <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                      <span>{moshiStatus.blocker_reason}</span>
                    </div>
                  </AlertBox>
                ) : (
                  <AlertBox variant="info" title="Moshi Engine Ready">
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="h-4 w-4" />
                      <span>Native Moshi dual-stream endpoint is ready via /ws/duplex/moshi.</span>
                    </div>
                  </AlertBox>
                )}

                <Button variant="secondary" onClick={runProbe}>
                  Run Moshi Frame & Binary Protocol Probe
                </Button>

                {probeResult && (
                  <pre className="overflow-x-auto rounded-lg border border-border bg-muted/40 p-3 text-xs">
                    {probeResult}
                  </pre>
                )}
              </>
            )}
          </CardBody>
        </Card>
      </div>
    </div>
  );
}
