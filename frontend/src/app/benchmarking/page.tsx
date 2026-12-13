"use client";

import React, { useEffect, useState } from "react";
import { Play } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch } from "@/lib/api";
import { AlertBox, Badge, Button, Card, CardBody, CardHeader } from "@/components/ui";

interface ASRRow {
  model_id: string;
  condition: string;
  mean_wer: number | null;
  mean_cer: number | null;
  mean_latency_ms: number | null;
  mean_rtf: number | null;
  status: string;
}

interface MLRow {
  task: string;
  model: string;
  accuracy: number;
  f1_score: number;
}

interface TTSRow {
  engine: string;
  mean_latency_ms: number | null;
  mean_rtf: number | null;
  status: string;
}

interface ReportsMap {
  asr_benchmark?: { results?: ASRRow[] };
  ml_classifiers_benchmark?: { results?: MLRow[] };
  tts_benchmark?: { results?: TTSRow[] };
}

interface ReportsResponse {
  reports: ReportsMap;
}

export default function BenchmarkingPage() {
  const [reports, setReports] = useState<ReportsMap>({});
  const [running, setRunning] = useState(false);
  const [isCloudProfile, setIsCloudProfile] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadReports = () => {
    apiFetch<ReportsResponse>("/api/research/reports")
      .then((d) => setReports(d.reports))
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load reports"));
  };

  useEffect(() => {
    loadReports();
    apiFetch<{ profile: string }>("/api/system/capabilities")
      .then((c) => setIsCloudProfile(c.profile === "cloud"))
      .catch(() => {});
  }, []);

  const runASRBench = async () => {
    setRunning(true);
    setError(null);
    try {
      await apiFetch("/api/research/benchmark/asr", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          models: ["faster-whisper", "whisper-tiny", "wav2vec2"],
          num_samples: 5,
          include_noisy: true,
        }),
      });
      loadReports();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Benchmark failed");
    } finally {
      setRunning(false);
    }
  };

  const asrRows: ASRRow[] = reports.asr_benchmark?.results || [];
  const mlRows: MLRow[] = reports.ml_classifiers_benchmark?.results || [];
  const ttsRows: TTSRow[] = reports.tts_benchmark?.results || [];

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Research & Benchmarking"
          subtitle="Real measured experiments — zero fabricated metrics. Unexecuted benchmarks are explicitly marked."
          action={
            <Button onClick={runASRBench} disabled={running || isCloudProfile}>
              <Play className="h-4 w-4" />{" "}
              {isCloudProfile ? "Cloud Mode (Precomputed)" : running ? "Running ASR Bench..." : "Run ASR Benchmark"}
            </Button>
          }
        />
        <CardBody className="space-y-6">
          {error && <AlertBox variant="error">{error}</AlertBox>}

          {asrRows.length > 0 ? (
            <>
              <div className="h-72 rounded-lg border border-border p-3">
                <div className="mb-2 text-xs font-semibold">
                  ASR Word Error Rate (WER %) — Clean vs Noisy (10 dB SNR)
                </div>
                <ResponsiveContainer width="100%" height="90%">
                  <BarChart
                    data={asrRows
                      .filter((r) => r.mean_wer !== null)
                      .map((r) => ({
                        name: `${r.model_id} (${r.condition})`,
                        WER_pct: Number(((r.mean_wer ?? 0) * 100).toFixed(2)),
                        Latency_ms: r.mean_latency_ms,
                      }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="WER_pct" name="WER (%)" fill="#3b82f6" />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-border text-muted-foreground">
                      <th className="py-2 pr-3">Model</th>
                      <th className="py-2 pr-3">Condition</th>
                      <th className="py-2 pr-3">WER</th>
                      <th className="py-2 pr-3">CER</th>
                      <th className="py-2 pr-3">Latency (ms)</th>
                      <th className="py-2 pr-3">RTF</th>
                      <th className="py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {asrRows.map((r, i) => (
                      <tr key={i} className="border-b border-border/50">
                        <td className="py-2 pr-3 font-medium">{r.model_id}</td>
                        <td className="py-2 pr-3">{r.condition}</td>
                        <td className="py-2 pr-3">{r.mean_wer ?? "N/A"}</td>
                        <td className="py-2 pr-3">{r.mean_cer ?? "N/A"}</td>
                        <td className="py-2 pr-3">{r.mean_latency_ms ?? "N/A"}</td>
                        <td className="py-2 pr-3">{r.mean_rtf ?? "N/A"}</td>
                        <td className="py-2">
                          <Badge variant={r.status === "executed" ? "success" : "warning"}>
                            {r.status}
                          </Badge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <AlertBox variant="info">
              No saved ASR benchmark report loaded yet. Click &quot;Run ASR Benchmark&quot; in Profile B local mode.
            </AlertBox>
          )}

          {mlRows.length > 0 && (
            <div className="space-y-3">
              <div className="text-sm font-semibold">
                ML Classifiers Comparison (Logistic Regression vs Random Forest vs LSTM)
              </div>
              <div className="h-64 rounded-lg border border-border p-3">
                <ResponsiveContainer width="100%" height="90%">
                  <BarChart
                    data={mlRows.map((r) => ({
                      name: `${r.task}:${r.model}`,
                      Accuracy: Number((r.accuracy * 100).toFixed(1)),
                      F1: Number((r.f1_score * 100).toFixed(1)),
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 100]} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Accuracy" fill="#10b981" />
                    <Bar dataKey="F1" fill="#6366f1" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {ttsRows.length > 0 && (
            <div className="overflow-x-auto">
              <div className="mb-2 text-sm font-semibold">TTS Engine Comparison</div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="py-2 pr-3">Engine</th>
                    <th className="py-2 pr-3">Mean Latency (ms)</th>
                    <th className="py-2 pr-3">RTF</th>
                    <th className="py-2">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {ttsRows.map((r, i) => (
                    <tr key={i} className="border-b border-border/50">
                      <td className="py-2 pr-3 font-medium">{r.engine}</td>
                      <td className="py-2 pr-3">{r.mean_latency_ms ?? "N/A"}</td>
                      <td className="py-2 pr-3">{r.mean_rtf ?? "N/A"}</td>
                      <td className="py-2">
                        <Badge variant={r.status === "executed" ? "success" : "outline"}>
                          {r.status}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardBody>
      </Card>
    </div>
  );
}
