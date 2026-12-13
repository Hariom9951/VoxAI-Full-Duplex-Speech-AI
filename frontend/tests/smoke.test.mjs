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
