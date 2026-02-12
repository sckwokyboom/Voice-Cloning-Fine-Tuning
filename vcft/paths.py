from __future__ import annotations

from pathlib import Path

from vcft.constants import SUPPORTED_AUDIO_EXTENSIONS


def is_supported_audio(path: Path, allowed_ext: tuple[str, ...] | list[str] = SUPPORTED_AUDIO_EXTENSIONS) -> bool:
    return path.suffix.lower() in {ext.lower() for ext in allowed_ext}


def resolve_audio_path(
    raw_path: str,
    jsonl_path: Path,
    project_root: Path,
    raw_audio_root: Path | None = None,
) -> tuple[Path, str]:
    candidate = Path(raw_path).expanduser()
    candidates: list[tuple[Path, str]] = []

    if candidate.is_absolute():
        candidates.append((candidate, "absolute"))
    else:
        candidates.append(((jsonl_path.parent / candidate), "jsonl_dir"))
        if raw_audio_root is not None:
            candidates.append(((raw_audio_root / candidate), "raw_audio_root"))
            candidates.append(((raw_audio_root / candidate.name), "raw_audio_root_basename"))
        candidates.append(((project_root / candidate), "project_root"))

    for path, source in candidates:
        resolved = path.resolve()
        if resolved.exists():
            return resolved, source

    fallback = candidates[0][0].resolve() if candidates else candidate.resolve()
    return fallback, "missing"
