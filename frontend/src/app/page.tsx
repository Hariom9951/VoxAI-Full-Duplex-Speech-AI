"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Activity, Cpu, Database, HardDrive, Mic, Radio, Server, Volume2 } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { AlertBox, Badge, Card, CardBody, CardHeader } from "@/components/ui";

interface Capabilities {
  profile: string;
  hardware: {
    os_name: string;
    python_version: string;
    cpu_count: number;
    total_ram_gb: number | null;
    free_ram_gb: number | null;
    disk_free_gb: number;
    cuda_available: boolean;
    gpu_name: string | null;
    gpu_vram_gb: number | null;
    process_rss_mb: number | null;
  };
  models: Record<string, boolean>;
  notes: { cloud_constraint?: string | null; moshi_hardware_note?: string | null };
}

export default function OverviewDashboardPage() {
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [reportsCount, setReportsCount] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [waking, setWaking] = useState(false);

  useEffect(() => {
    const wakeTimer = setTimeout(() => setWaking(true), 2000);
    async function load() {
      try {
        const [c, r] = await Promise.all([
          apiFetch<Capabilities>("/api/system/capabilities", { timeoutMs: 45000, retriesOnColdStart: 2 }),
          apiFetch<{ count: number }>("/api/research/reports", { timeoutMs: 45000, retriesOnColdStart: 1 }),
        ]);
        setCaps(c);
        setReportsCount(r.count);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to connect to backend API.");
      } finally {
        clearTimeout(wakeTimer);
        setWaking(false);
        setLoading(false);
      }
    }
    load();
    return () => clearTimeout(wakeTimer);
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">VoxAI – Full-Duplex Speech AI</h1>
          <p className="text-sm text-muted-foreground">
            Modular ASR + LLM + TTS vs Native Kyutai Moshi Full-Duplex Research Workbench
          </p>
        </div>
        {caps && (
          <Badge variant={caps.profile === "cloud" ? "warning" : "success"}>
            Profile: {caps.profile === "cloud" ? "A (Cloud 512MB)" : "B (Local / ML)"}
          </Badge>
        )}
      </div>

      {error && (
        <AlertBox variant="error" title="Backend Connection Error">
          {error}
        </AlertBox>
      )}

      {loading && (
        <div className="space-y-3">
          {waking && (
            <AlertBox variant="info" title="Waking Backend Service">
              Waiting for backend response (Render free-tier instances can take 30–50s on cold start)...
            </AlertBox>
          )}
          <div className="grid gap-4 md:grid-cols-4">
            {[1, 2, 3, 4].map((i) => (
              <div key={i} className="h-28 animate-pulse rounded-xl bg-muted" />
            ))}
          </div>
        </div>
      )}

      {caps && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardBody className="flex items-center gap-3">
                <Cpu className="h-8 w-8 text-primary" />
                <div>
                  <div className="text-xs text-muted-foreground">Compute & Python</div>
                  <div className="text-lg font-bold">
                    {caps.hardware.cpu_count} vCPU • Py {caps.hardware.python_version}
                  </div>
                  <div className="text-xs text-muted-foreground">{caps.hardware.os_name}</div>
                </div>
              </CardBody>
            </Card>
            <Card>
              <CardBody className="flex items-center gap-3">
                <Server className="h-8 w-8 text-accent" />
                <div>
                  <div className="text-xs text-muted-foreground">System Memory</div>
                  <div className="text-lg font-bold">
                    {caps.hardware.total_ram_gb ?? "N/A"} GB RAM
                  </div>
                  <div className="text-xs text-muted-foreground">
                    Process RSS: {caps.hardware.process_rss_mb ?? "N/A"} MB
                  </div>
                </div>
              </CardBody>
            </Card>
            <Card>
              <CardBody className="flex items-center gap-3">
                <HardDrive className="h-8 w-8 text-emerald-500" />
                <div>
                  <div className="text-xs text-muted-foreground">Accelerator / Disk</div>
                  <div className="text-lg font-bold">
                    {caps.hardware.cuda_available
                      ? `${caps.hardware.gpu_name} (${caps.hardware.gpu_vram_gb}GB)`
                      : "CPU Inference"}
                  </div>
                  <div className="text-xs text-muted-foreground">
                    Free Disk: {caps.hardware.disk_free_gb} GB
                  </div>
                </div>
              </CardBody>
            </Card>
            <Card>
              <CardBody className="flex items-center gap-3">
                <Database className="h-8 w-8 text-amber-500" />
                <div>
                  <div className="text-xs text-muted-foreground">Measured Reports</div>
                  <div className="text-lg font-bold">{reportsCount} Saved Benchmarks</div>
                  <div className="text-xs text-muted-foreground">Verified JSON & CSV</div>
                </div>
              </CardBody>
            </Card>
          </div>

          {caps.notes.cloud_constraint && (
            <AlertBox variant="warning" title="Profile A Lightweight Cloud Mode">
              {caps.notes.cloud_constraint}
            </AlertBox>
          )}
          {caps.notes.moshi_hardware_note && (
            <AlertBox variant="info" title="Native Moshi (Engine B) Hardware Notice">
              {caps.notes.moshi_hardware_note}
            </AlertBox>
          )}

          <Card>
            <CardHeader
              title="Model & Subsystem Availability"
              subtitle="Live capability flags probed directly from backend runtime"
            />
            <CardBody className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {Object.entries(caps.models).map(([key, avail]) => (
                <div
                  key={key}
                  className="flex items-center justify-between rounded-lg border border-border px-3.5 py-2.5"
                >
                  <span className="text-sm font-medium">{key.replaceAll("_", " ")}</span>
                  <Badge variant={avail ? "success" : "outline"}>
                    {avail ? "Available" : "Unavailable"}
                  </Badge>
                </div>
              ))}
            </CardBody>
          </Card>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            {[
              { href: "/assistant", title: "AI Voice Assistant", desc: "Real-time Engine A turn dialogue", icon: Activity },
              { href: "/asr", title: "ASR Lab", desc: "Whisper, Faster-Whisper, Wav2Vec2", icon: Mic },
              { href: "/tts", title: "TTS Lab", desc: "Kokoro, Piper, Browser Web Speech", icon: Volume2 },
              { href: "/full-duplex", title: "Full-Duplex Lab", desc: "Engine A vs Native Moshi Engine B", icon: Radio },
            ].map((card) => {
              const Icon = card.icon;
              return (
                <Link key={card.href} href={card.href}>
                  <Card className="h-full transition hover:border-primary/60">
                    <CardBody className="space-y-2">
                      <Icon className="h-6 w-6 text-primary" />
                      <div className="font-semibold">{card.title}</div>
                      <p className="text-xs text-muted-foreground">{card.desc}</p>
                    </CardBody>
                  </Card>
                </Link>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
