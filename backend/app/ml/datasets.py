"""Public speech dataset catalog, availability checks, and speaker-independent split builders."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from app.audio.features import extract_sequence_matrix, extract_utterance_features
from app.audio.preprocessing import TARGET_SAMPLE_RATE, load_audio_bytes, resample_audio
from app.audio.vad import SileroVADService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetInfo:
    id: str
    name: str
    hf_repo: str
    license: str
    tasks: list[str]
    access_status: str
    recommended_subset: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DATASET_CATALOG: list[DatasetInfo] = [
    DatasetInfo(
        id="librispeech_dummy",
        name="LibriSpeech ASR Clean Subset",
        hf_repo="hf-internal-testing/librispeech_asr_dummy",
        license="CC-BY 4.0",
        tasks=["asr_benchmark", "whisper_finetuning", "speech_activity", "turn_taking", "overlap_mixing"],
        access_status="open_no_auth",
        recommended_subset="validation (73 real multi-speaker utterances with speaker_id)",
        notes="Fast 73-utterance public clean English subset ideal for CPU/8GB RAM reproducible verification.",
    ),
    DatasetInfo(
        id="librispeech_full",
        name="LibriSpeech ASR (OpenSLR)",
        hf_repo="openslr/librispeech_asr",
        license="CC-BY 4.0",
        tasks=["asr_benchmark", "whisper_finetuning"],
        access_status="open_streaming",
        recommended_subset="clean / test.clean (streaming)",
        notes="1000h corpus; use streaming=True or Colab GPU for large-scale training.",
    ),
    DatasetInfo(
        id="speech_commands",
        name="Google Speech Commands v0.02",
        hf_repo="google/speech_commands",
        license="CC-BY 4.0",
        tasks=["speech_activity", "keyword_classification"],
        access_status="open_streaming",
        recommended_subset="v0.02 validation/test streaming subset",
        notes="105k 1-second spoken commands with speaker hashes.",
    ),
    DatasetInfo(
        id="ami_meeting",
        name="AMI Meeting Corpus",
        hf_repo="edinburghcstr/ami",
        license="CC-BY 4.0",
        tasks=["interruption_detection", "turn_taking", "overlapping_speech"],
        access_status="open_large_streaming",
        recommended_subset="ihm (Individual Headset Mic) / sdm",
        notes="100h multi-party meetings with natural overlapping speech & turn boundaries; large download recommended for Colab/GPU.",
    ),
    DatasetInfo(
        id="common_voice",
        name="Mozilla Common Voice",
        hf_repo="mozilla-foundation/common_voice_17_0",
        license="CC0 1.0",
        tasks=["asr_benchmark_en_hi", "whisper_finetuning"],
        access_status="gated_hf_token_required",
        recommended_subset="en / hi (requires HF dataset terms acceptance)",
        notes="Multilingual crowd-sourced ASR including Hindi (hi); gated on Hugging Face Hub.",
    ),
    DatasetInfo(
        id="musan",
        name="MUSAN (Music, Speech, and Noise)",
        hf_repo="OpenSLR SLR17 (openslr.org/17)",
        license="CC-BY 4.0",
        tasks=["noise_augmentation", "speech_vs_noise"],
        access_status="external_openslr_tarball",
        recommended_subset="noise / free-sound subset",
        notes="Standard noise/music corpus (~11 GB full archive); VoxAI also provides controlled SNR noise mixing.",
    ),
]


def list_datasets() -> list[dict[str, Any]]:
    return [d.to_dict() for d in DATASET_CATALOG]


def load_librispeech_samples(max_samples: int = 73) -> list[dict[str, Any]]:
    """Load real LibriSpeech utterances from hf-internal-testing/librispeech_asr_dummy."""
    from datasets import Audio, load_dataset

    ds = load_dataset(
        "hf-internal-testing/librispeech_asr_dummy",
        "clean",
        split="validation",
        revision="main",
    )
    # Decode via soundfile/scipy instead of torchcodec for cross-platform Windows compatibility
    ds = ds.cast_column("audio", Audio(decode=False))

    samples: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if idx >= max_samples:
            break
        audio_obj = row["audio"]
        if isinstance(audio_obj, dict) and audio_obj.get("bytes"):
            arr, sr = load_audio_bytes(audio_obj["bytes"], target_sr=TARGET_SAMPLE_RATE)
        elif isinstance(audio_obj, dict) and "array" in audio_obj:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate", TARGET_SAMPLE_RATE))
            if sr != TARGET_SAMPLE_RATE:
                arr = resample_audio(arr, sr, TARGET_SAMPLE_RATE)
        else:
            import soundfile as sf

            data, sr = sf.read(audio_obj["path"], dtype="float32")
            arr = np.asarray(data, dtype=np.float32)
            if sr != TARGET_SAMPLE_RATE:
                arr = resample_audio(arr, sr, TARGET_SAMPLE_RATE)
        samples.append(
            {
                "id": str(row.get("id", idx)),
                "speaker_id": str(row.get("speaker_id", f"spk_{idx}")),
                "text": str(row.get("text", "")),
                "audio": arr,
                "sample_rate": TARGET_SAMPLE_RATE,
            }
        )
    return samples


def load_librispeech_multispeaker(
    target_speakers: int = 8,
    max_per_speaker: int = 10,
) -> list[dict[str, Any]]:
    """Stream a balanced multi-speaker subset from openslr/librispeech_asr validation split."""
    from datasets import Audio, load_dataset

    ds = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="validation",
        streaming=True,
        revision="main",
    ).cast_column("audio", Audio(decode=False))

    per_spk_counts: dict[str, int] = {}
    samples: list[dict[str, Any]] = []

    for idx, row in enumerate(ds):
        spk = str(row.get("speaker_id", f"spk_{idx}"))
        count = per_spk_counts.get(spk, 0)
        if count >= max_per_speaker:
            if len(per_spk_counts) >= target_speakers and all(
                c >= max_per_speaker for c in per_spk_counts.values()
            ):
                break
            continue

        audio_obj = row["audio"]
        if isinstance(audio_obj, dict) and audio_obj.get("bytes"):
            arr, _ = load_audio_bytes(audio_obj["bytes"], target_sr=TARGET_SAMPLE_RATE)
        else:
            continue

        per_spk_counts[spk] = count + 1
        samples.append(
            {
                "id": str(row.get("id", idx)),
                "speaker_id": spk,
                "text": str(row.get("text", "")),
                "audio": arr,
                "sample_rate": TARGET_SAMPLE_RATE,
            }
        )
        if len(per_spk_counts) >= target_speakers and sum(per_spk_counts.values()) >= target_speakers * max_per_speaker:
            break

    return samples


def generate_synthetic_calibration_samples(num_speakers: int = 12, samples_per_speaker: int = 6, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic speech-like waveforms for offline CI unit tests only (never reported as real ASR benchmarks)."""
    rng = np.random.default_rng(seed)
    sr = TARGET_SAMPLE_RATE
    out: list[dict[str, Any]] = []
    for spk in range(num_speakers):
        f0 = 110.0 + spk * 14.0
        for u in range(samples_per_speaker):
            dur = float(rng.uniform(1.2, 2.2))
            t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            active = ((t >= 0.15) & (t <= dur - 0.35)).astype(np.float32)
            sig = active * (0.25 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t))
            sig += 0.01 * rng.standard_normal(t.size).astype(np.float32)
            out.append(
                {
                    "id": f"synth_{spk}_{u}",
                    "speaker_id": f"synth_spk_{spk}",
                    "text": "synthetic calibration tone",
                    "audio": sig.astype(np.float32),
                    "sample_rate": sr,
                }
            )
    return out


def build_classification_dataset(
    utterances: list[dict[str, Any]],
    *,
    task: str = "interruption_detection",
    seed: int = 42,
    max_seq_frames: int = 100,
) -> dict[str, Any]:
    """Construct labeled tabular + sequence datasets with speaker_id metadata for speaker-independent splits.

    Tasks:
    - speech_activity: real speech clips (label=1) vs ambient/noise/silence clips (label=0)
    - interruption_detection: single-speaker clips (label=0) vs two-speaker overlapping speech mixes (label=1)
    - turn_taking: mid-utterance incomplete slices with no trailing pause (label=0) vs complete utterance + trailing silence (label=1)
    """
    rng = np.random.default_rng(seed)
    vad = SileroVADService(allow_hub_download=False)
    sr = TARGET_SAMPLE_RATE

    X_tab: list[np.ndarray] = []
    X_seq: list[np.ndarray] = []
    y: list[int] = []
    groups: list[str] = []
    class_names = {
        "speech_activity": ["non_speech_noise", "speech"],
        "interruption_detection": ["single_speaker", "overlapping_interruption"],
        "turn_taking": ["user_continuing", "turn_complete"],
    }.get(task, ["negative", "positive"])

    def _add_item(wav: np.ndarray, label: int, spk_group: str) -> None:
        feats = extract_utterance_features(wav, sr=sr, vad=vad)
        seq = extract_sequence_matrix(wav, sr=sr, max_frames=max_seq_frames)
        X_tab.append(feats["vector"])
        X_seq.append(seq)
        y.append(label)
        groups.append(spk_group)

    if task == "speech_activity":
        for item in utterances:
            wav = item["audio"]
            spk = item["speaker_id"]
            clip_len = min(wav.size, int(1.5 * sr))
            _add_item(wav[:clip_len], 1, spk)
            # Negative: low-amplitude background/ambient noise or zeroed silence
            noise_level = float(rng.uniform(0.002, 0.02))
            noise_wav = (noise_level * rng.standard_normal(clip_len)).astype(np.float32)
            _add_item(noise_wav, 0, spk)

    elif task == "turn_taking":
        for item in utterances:
            wav = item["audio"]
            spk = item["speaker_id"]
            if wav.size < int(0.8 * sr):
                continue
            # Positive (1): utterance ending with >= 450ms natural/trailing pause
            body = wav[: min(wav.size, int(1.2 * sr))]
            pause = (0.002 * rng.standard_normal(int(0.55 * sr))).astype(np.float32)
            complete_wav = np.concatenate([body, pause])
            _add_item(complete_wav, 1, spk)

            # Negative (0): active mid-speech cut cleanly before completion (no trailing pause)
            mid_start = min(int(0.15 * sr), max(0, wav.size // 4))
            mid_end = min(wav.size, mid_start + int(1.0 * sr))
            incomplete_wav = wav[mid_start:mid_end]
            if incomplete_wav.size >= int(0.4 * sr):
                _add_item(incomplete_wav, 0, spk)

    elif task == "interruption_detection":
        # Group by speaker so overlap mixes only pair speakers cleanly and keep group id deterministic
        n = len(utterances)
        for i, item in enumerate(utterances):
            wav1 = item["audio"]
            spk1 = item["speaker_id"]
            win = int(1.5 * sr)
            seg1 = wav1[:win] if wav1.size >= win else np.pad(wav1, (0, win - wav1.size))
            _add_item(seg1, 0, spk1)

            # Find a partner utterance from a DIFFERENT speaker for genuine multi-speaker overlap
            partner = None
            for offset in range(1, n):
                cand = utterances[(i + offset) % n]
                if cand["speaker_id"] != spk1:
                    partner = cand
                    break
            if partner is None:
                partner = utterances[(i + 1) % n]

            wav2 = partner["audio"]
            seg2 = wav2[:win] if wav2.size >= win else np.pad(wav2, (0, win - wav2.size))
            # Barge-in starts partway through primary speaker's turn (0.2s - 0.6s offset)
            onset = int(rng.uniform(0.2, 0.6) * sr)
            gain = float(rng.uniform(0.6, 1.1))
            mixed = seg1.copy()
            overlap_len = win - onset
            mixed[onset:] = np.clip(mixed[onset:] + gain * seg2[:overlap_len], -1.0, 1.0)
            _add_item(mixed, 1, spk1)
    else:
        raise ValueError(f"Unsupported ML task '{task}'.")

    return {
        "task": task,
        "class_names": class_names,
        "X_tabular": np.stack(X_tab).astype(np.float32),
        "X_sequence": np.stack(X_seq).astype(np.float32),
        "y": np.array(y, dtype=np.int64),
        "groups": np.array(groups),
    }


def speaker_independent_split(
    X_tab: np.ndarray,
    X_seq: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Split into speaker-independent train (70%), val (15%), and test (15%) partitions."""
    from sklearn.model_selection import GroupShuffleSplit

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(X_tab, y, groups))

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(gss2.split(X_tab[temp_idx], y[temp_idx], groups[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    return {
        "train": (X_tab[train_idx], X_seq[train_idx], y[train_idx], groups[train_idx]),
        "val": (X_tab[val_idx], X_seq[val_idx], y[val_idx], groups[val_idx]),
        "test": (X_tab[test_idx], X_seq[test_idx], y[test_idx], groups[test_idx]),
    }
