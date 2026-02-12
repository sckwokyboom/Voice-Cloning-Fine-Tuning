from __future__ import annotations

import importlib
import platform
import shutil
import sys
from typing import Any


def _module_version(module_name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return False, str(exc)
    ver = getattr(mod, "__version__", "unknown")
    return True, str(ver)


def run_doctor() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "python_ok": sys.version_info[:2] == (3, 11),
        "platform": platform.platform(),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "modules": {},
        "mps_available": False,
    }

    for module in ("torch", "torchaudio", "TTS", "faster_whisper"):
        ok, ver_or_err = _module_version(module)
        report["modules"][module] = {"ok": ok, "version_or_error": ver_or_err}

    try:
        import torch

        report["mps_available"] = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except Exception:
        report["mps_available"] = False

    return report
