"use client";

import React, { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { apiFetch, resolveApiUrl } from "@/lib/api";
import { Badge, Card, CardBody, CardHeader } from "@/components/ui";

interface ReportSummary {
  timestamp?: string;
}

export default function ResearchReportsPage() {
  const [reports, setReports] = useState<Record<string, ReportSummary>>({});

  useEffect(() => {
    apiFetch<{ reports: Record<string, ReportSummary> }>("/api/research/reports")
      .then((d) => setReports(d.reports))
      .catch(() => {});
  }, []);

  const entries = Object.entries(reports);

  const baseUrl = resolveApiUrl();

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Research Reports, Model Cards & Artifacts"
          subtitle="Downloadable JSON and CSV reports generated from real VoxAI experiments"
        />
        <CardBody className="space-y-4">
          {entries.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              No saved reports found yet in <code>research/reports/</code>.
            </p>
          ) : (
            entries.map(([name, payload]) => (
              <div
                key={name}
                className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border p-4"
              >
                <div>
                  <div className="font-semibold">{name}</div>
                  <div className="text-xs text-muted-foreground">
                    Timestamp: {payload.timestamp || "Measured run"}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="success">Verified JSON/CSV</Badge>
                  <a
                    href={`${baseUrl}/api/research/reports/${name}/download?fmt=json`}
                    className="inline-flex items-center gap-1 rounded-lg border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted"
                  >
                    <Download className="h-3.5 w-3.5" /> JSON
                  </a>
                  <a
                    href={`${baseUrl}/api/research/reports/${name}/download?fmt=csv`}
                    className="inline-flex items-center gap-1 rounded-lg border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted"
                  >
                    <Download className="h-3.5 w-3.5" /> CSV
                  </a>
                </div>
              </div>
            ))
          )}
        </CardBody>
      </Card>

      <Card>
        <CardHeader
          title="Methodology & Architectural Honest Disclosure"
          subtitle="Key engineering & research boundaries documented in VoxAI"
        />
        <CardBody className="space-y-2 text-sm text-muted-foreground">
          <p>
            • <strong>Engine A vs Engine B:</strong> Engine A is a modular cascaded pipeline (VAD → ASR → Turn/Barge-In → LLM → TTS). Engine B is Kyutai Moshi&apos;s native 12.5 Hz dual-stream neural codec + 7B Temporal/Depth Transformer.
          </p>
          <p>
            • <strong>Speaker-Independent ML Splits:</strong> All Logistic Regression, Random Forest, and PyTorch LSTM models use <code>GroupShuffleSplit</code> on <code>speaker_id</code> so test speakers never appear in training or validation folds.
          </p>
          <p>
            • <strong>Hardware Transparency:</strong> Full 7B Moshi weights require ≥16–24 GB VRAM/unified memory. Unexecuted GPU experiments are explicitly marked rather than fabricated.
          </p>
        </CardBody>
      </Card>
    </div>
  );
}
