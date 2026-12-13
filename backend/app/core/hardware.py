"""Runtime hardware, dependency, and model-capability inspection."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    python_version: str
    cpu_count: int
    total_ram_gb: float | None
    free_ram_gb: float | None
    disk_free_gb: float
    cuda_available: bool
    gpu_name: str | None
    gpu_vram_gb: float | None
    process_rss_mb: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _get_windows_ram_gb() -> tuple[float | None, float | None]:
    if platform.system() != "Windows":
        return None, None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total = round(stat.ullTotalPhys / (1024**3), 2)
            avail = round(stat.ullAvailPhys / (1024**3), 2)
            return total, avail
    except Exception:
        pass
    return None, None


def _get_posix_ram_gb() -> tuple[float | None, float | None]:
    if platform.system() == "Windows":
        return None, None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            info = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val_kb = int(parts[1].strip().split()[0])
                    info[key] = val_kb
        total = round(info["MemTotal"] / (1024**2), 2) if "MemTotal" in info else None
        avail = round(info["MemAvailable"] / (1024**2), 2) if "MemAvailable" in info else None
        return total, avail
    except Exception:
        return None, None


def get_process_rss_mb() -> float | None:
    """Best-effort current process memory in MB without mandatory psutil."""
    if _has_module("psutil"):
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    if platform.system() != "Windows":
        try:
            with open("/proc/self/statm", encoding="utf-8") as f:
                rss_pages = int(f.read().split()[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((rss_pages * page_size) / (1024**2), 2)
        except Exception:
            return None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024**2), 2)
    except Exception:
        pass
    return None


def inspect_hardware(path: str = ".") -> HardwareProfile:
    total_ram, free_ram = (
        _get_windows_ram_gb() if platform.system() == "Windows" else _get_posix_ram_gb()
    )
    usage = shutil.disk_usage(path)
    disk_free_gb = round(usage.free / (1024**3), 2)

    cuda_available = False
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    if _has_module("torch"):
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = torch.cuda.get_device_name(0)
                gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        except Exception:
            pass

    return HardwareProfile(
        os_name=f"{platform.system()} {platform.release()}",
        python_version=sys.version.split()[0],
        cpu_count=os.cpu_count() or 1,
        total_ram_gb=total_ram,
        free_ram_gb=free_ram,
        disk_free_gb=disk_free_gb,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        process_rss_mb=get_process_rss_mb(),
    )


def inspect_capabilities(is_cloud_profile: bool = False) -> dict[str, Any]:
    """Report real availability of ASR, TTS, Moshi, and training backends."""
    hw = inspect_hardware()
    has_torch = _has_module("torch")
    has_transformers = _has_module("transformers")
    has_fw = _has_module("faster_whisper")
    has_kokoro = _has_module("kokoro")
    has_piper = _has_module("piper") or shutil.which("piper") is not None
    has_moshi = _has_module("moshi")
    has_sklearn = _has_module("sklearn")
    has_mlflow = _has_module("mlflow")

    moshi_local_feasible = bool(
        not is_cloud_profile
        and has_moshi
        and hw.cuda_available
        and (hw.gpu_vram_gb or 0.0) >= 16.0
    )

    return {
        "profile": "cloud" if is_cloud_profile else "local",
        "hardware": hw.to_dict(),
        "packages": {
            "torch": has_torch,
            "transformers": has_transformers,
            "faster_whisper": has_fw,
            "kokoro": has_kokoro,
            "piper": has_piper,
            "moshi": has_moshi,
            "scikit_learn": has_sklearn,
            "mlflow": has_mlflow,
            "librosa": _has_module("librosa"),
            "noisereduce": _has_module("noisereduce"),
            "onnxruntime": _has_module("onnxruntime"),
        },
        "models": {
            "whisper_tiny": (not is_cloud_profile) and has_torch and has_transformers,
            "whisper_base": (not is_cloud_profile) and has_torch and has_transformers,
            "faster_whisper": (not is_cloud_profile) and has_fw,
            "wav2vec2": (not is_cloud_profile) and has_torch and has_transformers,
            "kokoro_tts": (not is_cloud_profile) and has_kokoro,
            "piper_tts": (not is_cloud_profile) and has_piper,
            "browser_tts": True,
            "engine_a_modular": True,
            "engine_b_moshi_local": moshi_local_feasible,
            "engine_b_moshi_remote_capable": True,
            "ml_training": (not is_cloud_profile) and has_sklearn,
        },
        "notes": {
            "cloud_constraint": "Profile A targets Render free tier (<=512 MB RAM); heavyweight local models are disabled."
            if is_cloud_profile
            else None,
            "moshi_hardware_note": (
                "Full 7B Moshi weights require >=16-24 GB VRAM/unified memory. "
                "Local GPU execution is disabled when hardware is insufficient; use remote Moshi server URL or Colab GPU notebook."
            )
            if not moshi_local_feasible
            else None,
        },
    }
