import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

const appDir = path.resolve(process.cwd(), "src", "app");

const expectedPages = [
  "page.tsx",
  "assistant/page.tsx",
  "asr/page.tsx",
  "tts/page.tsx",
  "full-duplex/page.tsx",
  "audio/page.tsx",
  "training/page.tsx",
  "benchmarking/page.tsx",
  "reports/page.tsx",
];

test("all 9 VoxAI frontend workspaces exist", () => {
  for (const rel of expectedPages) {
    const full = path.join(appDir, rel);
    assert.equal(fs.existsSync(full), true, `Missing workspace page: ${rel}`);
  }
});

test("no hardcoded localhost URLs appear in workspace pages", () => {
  for (const rel of expectedPages) {
    const content = fs.readFileSync(path.join(appDir, rel), "utf-8");
    assert.equal(
      content.includes("127.0.0.1") || content.includes("localhost"),
      false,
      `Hardcoded localhost URL found in ${rel}`
    );
  }
});

test("WebSocket URL builder upgrades https to wss and http to ws", () => {
  const apiSource = fs.readFileSync(
    path.resolve(process.cwd(), "src", "lib", "api.ts"),
    "utf-8"
  );
  assert.equal(apiSource.includes('replace(/^https:/i, "wss:")'), true);
  assert.equal(apiSource.includes('replace(/^http:/i, "ws:")'), true);
  assert.equal(apiSource.includes("NEXT_PUBLIC_API_URL"), true);
});
