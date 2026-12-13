"""ASR evaluation metrics: Word Error Rate (WER) and Character Error Rate (CER)."""

from __future__ import annotations

import re
import string
from typing import Any

_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def normalize_transcript(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for fair WER/CER scoring."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def _levenshtein_distance(ref_seq: list[str], hyp_seq: list[str]) -> int:
    n, m = len(ref_seq), len(hyp_seq)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref_seq[i - 1] == hyp_seq[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer_cer(reference: str, hypothesis: str, normalize: bool = True) -> dict[str, Any]:
    """Compute WER and CER between reference and hypothesis strings."""
    ref_text = normalize_transcript(reference) if normalize else reference.strip()
    hyp_text = normalize_transcript(hypothesis) if normalize else hypothesis.strip()

    try:
        import jiwer

        wer = float(jiwer.wer(ref_text, hyp_text)) if ref_text else (0.0 if not hyp_text else 1.0)
        cer = float(jiwer.cer(ref_text, hyp_text)) if ref_text else (0.0 if not hyp_text else 1.0)
    except Exception:
        ref_words = ref_text.split()
        hyp_words = hyp_text.split()
        wer = (
            _levenshtein_distance(ref_words, hyp_words) / float(len(ref_words))
            if ref_words
            else (0.0 if not hyp_words else 1.0)
        )
        ref_chars = list(ref_text)
        hyp_chars = list(hyp_text)
        cer = (
            _levenshtein_distance(ref_chars, hyp_chars) / float(len(ref_chars))
            if ref_chars
            else (0.0 if not hyp_chars else 1.0)
        )

    return {
        "reference": ref_text,
        "hypothesis": hyp_text,
        "wer": round(wer, 4),
        "cer": round(cer, 4),
    }
