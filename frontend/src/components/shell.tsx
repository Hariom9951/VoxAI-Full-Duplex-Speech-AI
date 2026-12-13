"use client";

import React, { useEffect, useState, useSyncExternalStore } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  AudioWaveform,
  BarChart3,
  Bot,
  Cpu,
  FileText,
  FlaskConical,
  LayoutDashboard,
  Menu,
  Mic,
  Moon,
  Radio,
  Sun,
  Volume2,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/", label: "Overview Dashboard", icon: LayoutDashboard },
  { href: "/assistant", label: "AI Voice Assistant", icon: Bot },
  { href: "/asr", label: "Speech Recognition Lab", icon: Mic },
  { href: "/tts", label: "Text-to-Speech Lab", icon: Volume2 },
  { href: "/full-duplex", label: "Full-Duplex Lab", icon: Radio },
  { href: "/audio", label: "Audio Processing Lab", icon: AudioWaveform },
  { href: "/training", label: "Model Training Lab", icon: Cpu },
  { href: "/benchmarking", label: "Research & Benchmarking", icon: FlaskConical },
  { href: "/reports", label: "Research Reports", icon: FileText },
];

function subscribeTheme(callback: () => void): () => void {
  window.addEventListener("voxai-theme-change", callback);
  window.addEventListener("storage", callback);
  return () => {
    window.removeEventListener("voxai-theme-change", callback);
    window.removeEventListener("storage", callback);
  };
}

function getThemeSnapshot(): boolean {
  const saved = localStorage.getItem("voxai_theme");
  return saved ? saved === "dark" : true;
}

function getServerThemeSnapshot(): boolean {
  return true;
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const dark = useSyncExternalStore(subscribeTheme, getThemeSnapshot, getServerThemeSnapshot);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  const toggleTheme = () => {
    const next = !dark;
    localStorage.setItem("voxai_theme", next ? "dark" : "light");
    window.dispatchEvent(new Event("voxai-theme-change"));
  };

  return (
    <div className="min-h-screen bg-background text-foreground flex">
      {/* Sidebar */}
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 w-64 border-r border-border bg-card flex flex-col transition-transform lg:static lg:translate-x-0",
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        )}
      >
        <div className="flex items-center justify-between border-b border-border px-5 py-4">
          <Link href="/" className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold leading-none">VoxAI</div>
              <div className="text-[11px] text-muted-foreground">Full-Duplex Speech AI</div>
            </div>
          </Link>
          <button
            onClick={() => setMobileOpen(false)}
            className="rounded-md p-1 hover:bg-muted lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={cn(
                  "flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition",
                  active
                    ? "bg-primary/15 text-primary"
                    : "text-muted-foreground hover:bg-muted hover:text-foreground"
                )}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="border-t border-border p-4 text-xs text-muted-foreground">
          <div className="flex items-center justify-between">
            <span>Theme</span>
            <button
              onClick={toggleTheme}
              className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-muted"
            >
              {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              {dark ? "Light" : "Dark"}
            </button>
          </div>
          <div className="mt-2 flex items-center gap-1.5 text-[11px]">
            <BarChart3 className="h-3.5 w-3.5 text-primary" />
            <span>Open-Source Speech AI Lab</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="flex items-center justify-between border-b border-border bg-card/70 backdrop-blur px-4 py-3 lg:px-8">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-md border border-border p-1.5 hover:bg-muted lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <span className="text-sm font-medium text-muted-foreground">
              {NAV_ITEMS.find((n) => n.href === pathname)?.label || "VoxAI Workspace"}
            </span>
          </div>
          <div className="text-xs text-muted-foreground">
            Privacy: ephemeral audio (no default storage; Groq API used only if enabled on backend)
          </div>
        </header>
        <main className="flex-1 p-4 lg:p-8 max-w-7xl w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
