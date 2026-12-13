"use client";

import React, { useState } from "react";
import { Upload } from "lucide-react";
import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { resolveApiUrl } from "@/lib/api";
import { AlertBox, Badge, Card, CardBody, CardHeader } from "@/components/ui";

interface AudioAnalysis {
  filename: string;
  sample_rate: number;
  preprocessing: {
    denoise_method: string;
    before: { duration_s: number; rms_db: number; estimated_snr_db: number; zcr: number };
    after: { duration_s: number; rms_db: number; estimated_snr_db: number; zcr: number };
  };
  vad: {
    backend: string;
    speech_duration_s: number;
    silence_duration_s: number;
    speech_ratio: number;
    segments: { start_s: number; end_s: number; duration_s: number; confidence: number }[];
  };
  feature_dict: Record<string, number>;
  waveform_preview: number[];
}

export default function AudioProcessingLabPage() {
  const [denoise, setDenoise] = useState(true);
  const [analysis, setAnalysis] = useState<AudioAnalysis | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const onUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("denoise", String(denoise));
      const baseUrl = resolveApiUrl();
      if (!baseUrl) throw new Error("NEXT_PUBLIC_API_URL is not configured.");
      const resp = await fetch(`${baseUrl}/api/audio/analyze`, { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Audio analysis failed");
      setAnalysis(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Audio analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const chartData =
    analysis?.waveform_preview.map((amp, idx) => ({ idx, amp: Number(amp.toFixed(4)) })) || [];

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Audio Processing & Feature Engineering Lab"
          subtitle="Inspect preprocessing, background noise reduction, Silero VAD segments, MFCCs, ZCR, RMS, and Spectral Centroid."
        />
        <CardBody className="space-y-4">
          <div className="flex flex-wrap items-center gap-4">
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90">
              <Upload className="h-4 w-4" />
              Analyze Audio File
              <input type="file" accept="audio/*" onChange={onUpload} className="hidden" />
            </label>
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={denoise}
                onChange={(e) => setDenoise(e.target.checked)}
              />
              Enable Noise Reduction
            </label>
          </div>

          {error && <AlertBox variant="error">{error}</AlertBox>}
          {loading && <div className="text-sm text-muted-foreground">Extracting audio features...</div>}

          {analysis && (
            <div className="space-y-5">
              <div className="grid gap-3 sm:grid-cols-4">
                <div className="rounded-lg border border-border p-3">
                  <div className="text-xs text-muted-foreground">Before SNR / After SNR</div>
                  <div className="text-lg font-bold">
                    {analysis.preprocessing.before.estimated_snr_db} →{" "}
                    {analysis.preprocessing.after.estimated_snr_db} dB
                  </div>
                  <Badge variant="outline">{analysis.preprocessing.denoise_method}</Badge>
                </div>
                <div className="rounded-lg border border-border p-3">
                  <div className="text-xs text-muted-foreground">Speech / Silence</div>
                  <div className="text-lg font-bold">
                    {analysis.vad.speech_duration_s}s / {analysis.vad.silence_duration_s}s
                  </div>
                  <Badge variant="outline">{analysis.vad.backend}</Badge>
                </div>
                <div className="rounded-lg border border-border p-3">
                  <div className="text-xs text-muted-foreground">Spectral Centroid</div>
                  <div className="text-lg font-bold">
                    {analysis.feature_dict.spectral_centroid_mean.toFixed(1)} Hz
                  </div>
                </div>
                <div className="rounded-lg border border-border p-3">
                  <div className="text-xs text-muted-foreground">ZCR / RMS Mean</div>
                  <div className="text-lg font-bold">
                    {analysis.feature_dict.zcr_mean.toFixed(3)} /{" "}
                    {analysis.feature_dict.rms_mean.toFixed(4)}
                  </div>
                </div>
              </div>

              <div className="h-56 rounded-lg border border-border p-3">
                <div className="mb-2 text-xs font-medium text-muted-foreground">
                  Preprocessed Waveform ({analysis.filename})
                </div>
                <ResponsiveContainer width="100%" height="90%">
                  <AreaChart data={chartData}>
                    <XAxis dataKey="idx" hide />
                    <YAxis domain={[-1, 1]} hide />
                    <Tooltip />
                    <Area type="monotone" dataKey="amp" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.25} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </CardBody>
      </Card>
    </div>
  );
}
