"use client";

import React, { useEffect, useState } from "react";
import { Play } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { AlertBox, Badge, Button, Card, CardBody, CardHeader } from "@/components/ui";

interface DatasetMeta {
  id: string;
  name: string;
  hf_repo: string;
  license: string;
  access_status: string;
  recommended_subset: string;
  notes: string;
}

interface TrainSummary {
  task: string;
  dataset_source: string;
  split_sizes: { train: number; val: number; test: number; speaker_independent: boolean };
  models: {
    model: string;
    train_time_s: number;
    mlflow_run_id: string | null;
    test_metrics: {
      accuracy: number;
      precision: number;
      recall: number;
      f1_score: number;
      confusion_matrix: number[][];
    };
  }[];
}

export default function TrainingLabPage() {
  const [datasets, setDatasets] = useState<DatasetMeta[]>([]);
  const [task, setTask] = useState("interruption_detection");
  const [maxSamples, setMaxSamples] = useState(48);
  const [lstmEpochs, setLstmEpochs] = useState(10);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TrainSummary | null>(null);

  const [isCloudProfile, setIsCloudProfile] = useState(false);

  useEffect(() => {
    apiFetch<{ datasets: DatasetMeta[] }>("/api/ml/datasets")
      .then((d) => setDatasets(d.datasets))
      .catch(() => {});
    apiFetch<{ profile: string }>("/api/system/capabilities")
      .then((c) => setIsCloudProfile(c.profile === "cloud"))
      .catch(() => {});
  }, []);

  const runTraining = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiFetch<TrainSummary>("/api/ml/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task,
          dataset_source: "librispeech_multispeaker",
          max_samples: maxSamples,
          lstm_epochs: lstmEpochs,
        }),
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Training failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Model Training Lab (Speaker-Independent Splits + MLflow)"
          subtitle="Train Logistic Regression, Random Forest, and PyTorch LSTM on acoustic & VAD features."
        />
        <CardBody className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-3">
            <label className="text-xs font-medium space-y-1">
              <span>Target ML Task</span>
              <select
                value={task}
                onChange={(e) => setTask(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              >
                <option value="interruption_detection">Interruption / Overlap Detection</option>
                <option value="turn_taking">Turn-Taking Completion Prediction</option>
                <option value="speech_activity">Speech Activity Classification</option>
              </select>
            </label>
            <label className="text-xs font-medium space-y-1">
              <span>Utterance Subset Size</span>
              <input
                type="number"
                min={16}
                max={73}
                value={maxSamples}
                onChange={(e) => setMaxSamples(Number(e.target.value))}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              />
            </label>
            <label className="text-xs font-medium space-y-1">
              <span>LSTM Epochs</span>
              <input
                type="number"
                min={2}
                max={30}
                value={lstmEpochs}
                onChange={(e) => setLstmEpochs(Number(e.target.value))}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm"
              />
            </label>
          </div>

          {isCloudProfile && (
            <AlertBox variant="warning" title="Disabled in Profile A (Cloud 512 MB Mode)">
              Live ML training requires Profile B local/GPU execution. Precomputed speaker-independent results remain available in Benchmarking and Research Reports.
            </AlertBox>
          )}

          <Button onClick={runTraining} disabled={loading || isCloudProfile}>
            <Play className="h-4 w-4" /> {loading ? "Training Models..." : "Run Training Pipeline"}
          </Button>

          {error && <AlertBox variant="error">{error}</AlertBox>}

          {result && (
            <div className="space-y-4">
              <div className="flex flex-wrap gap-2 text-xs">
                <Badge variant="success">Speaker-Independent Split</Badge>
                <Badge>Train: {result.split_sizes.train}</Badge>
                <Badge>Val: {result.split_sizes.val}</Badge>
                <Badge>Test: {result.split_sizes.test}</Badge>
              </div>
              <div className="grid gap-4 md:grid-cols-3">
                {result.models.map((m) => (
                  <Card key={m.model}>
                    <CardBody className="space-y-2">
                      <div className="font-semibold">{m.model}</div>
                      <div className="text-xs text-muted-foreground">
                        Train time: {m.train_time_s}s
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>Accuracy: <strong>{(m.test_metrics.accuracy * 100).toFixed(1)}%</strong></div>
                        <div>F1: <strong>{(m.test_metrics.f1_score * 100).toFixed(1)}%</strong></div>
                        <div>Precision: <strong>{(m.test_metrics.precision * 100).toFixed(1)}%</strong></div>
                        <div>Recall: <strong>{(m.test_metrics.recall * 100).toFixed(1)}%</strong></div>
                      </div>
                      <div className="text-[11px] text-muted-foreground">
                        Confusion Matrix: {JSON.stringify(m.test_metrics.confusion_matrix)}
                      </div>
                      {m.mlflow_run_id && (
                        <div className="text-[11px] text-primary truncate">
                          MLflow Run: {m.mlflow_run_id}
                        </div>
                      )}
                    </CardBody>
                  </Card>
                ))}
              </div>
            </div>
          )}
        </CardBody>
      </Card>

      <Card>
        <CardHeader
          title="Public Speech Dataset Registry"
          subtitle="Verified dataset licenses, availability, and suitability for VoxAI tasks"
        />
        <CardBody className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="py-2 pr-4">Dataset</th>
                <th className="py-2 pr-4">License</th>
                <th className="py-2 pr-4">Access</th>
                <th className="py-2">Notes</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((d) => (
                <tr key={d.id} className="border-b border-border/50">
                  <td className="py-2.5 pr-4 font-medium">
                    {d.name}
                    <div className="text-[11px] text-muted-foreground">{d.hf_repo}</div>
                  </td>
                  <td className="py-2.5 pr-4">{d.license}</td>
                  <td className="py-2.5 pr-4">
                    <Badge variant="outline">{d.access_status}</Badge>
                  </td>
                  <td className="py-2.5 text-muted-foreground">{d.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </CardBody>
      </Card>
    </div>
  );
}
