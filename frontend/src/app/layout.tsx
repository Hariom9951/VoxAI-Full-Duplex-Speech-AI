import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/shell";

export const metadata: Metadata = {
  title: "VoxAI – Full-Duplex Speech AI",
  description:
    "Speech AI research, ASR, TTS, Dual-Engine Full-Duplex Voice Assistant, and ML Training Platform",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
