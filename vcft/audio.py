from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

from vcft.utils import ensure_dir


def find_binary(name: str) -> str | None:
    return shutil.which(name)


def ffprobe_duration(path: Path, ffprobe_bin: str = "ffprobe") -> float:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return float(result.stdout.strip())


def convert_to_wav(
    input_path: Path,
    output_path: Path,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    ffmpeg_bin: str = "ffmpeg",
) -> None:
    ensure_dir(output_path.parent)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        str(output_path),
    ]
    subprocess.run(cmd, check=True, text=True, capture_output=True)


def _require_pydub():
    try:
        from pydub import AudioSegment
        from pydub.silence import split_on_silence
    except Exception as exc:
        raise RuntimeError(
            "pydub is required for segmentation. Install coqui-tts dependencies first."
        ) from exc
    return AudioSegment, split_on_silence


def _try_get_pydub():
    try:
        return _require_pydub()
    except Exception:
        return None


def split_audio_vad(
    wav_path: Path,
    out_dir: Path,
    *,
    min_silence_ms: int,
    silence_thresh_db: int,
    keep_silence_ms: int,
    target_min_sec: float,
    target_max_sec: float,
) -> list[Path]:
    pydub_mod = _try_get_pydub()
    if pydub_mod is None:
        return _split_audio_fixed_windows_ffmpeg(wav_path, out_dir, target_max_sec)

    AudioSegment, split_on_silence = pydub_mod
    ensure_dir(out_dir)
    audio = AudioSegment.from_file(str(wav_path))

    chunks = split_on_silence(
        audio,
        min_silence_len=min_silence_ms,
        silence_thresh=silence_thresh_db,
        keep_silence=keep_silence_ms,
    )
    if not chunks:
        chunks = [audio]

    normalized = _merge_small_chunks(chunks, target_min_sec, target_max_sec, AudioSegment)
    final_chunks = _hard_split_long_chunks(normalized, target_max_sec)

    out_paths: list[Path] = []
    for idx, segment in enumerate(final_chunks):
        seg_path = out_dir / f"seg_{idx:05d}.wav"
        segment.export(seg_path, format="wav")
        out_paths.append(seg_path)
    return out_paths


def split_audio_evenly(wav_path: Path, out_dir: Path, num_parts: int) -> list[Path]:
    if num_parts <= 1:
        return [wav_path]
    pydub_mod = _try_get_pydub()
    if pydub_mod is None:
        return _split_audio_evenly_ffmpeg(wav_path, out_dir, num_parts)
    AudioSegment, _ = pydub_mod
    audio = AudioSegment.from_file(str(wav_path))
    ensure_dir(out_dir)
    part_ms = math.ceil(len(audio) / num_parts)
    out_paths: list[Path] = []
    for i in range(num_parts):
        start = i * part_ms
        end = min((i + 1) * part_ms, len(audio))
        if end <= start:
            continue
        part = audio[start:end]
        p = out_dir / f"part_{i:03d}.wav"
        part.export(p, format="wav")
        out_paths.append(p)
    return out_paths


def load_audiosegment(path: Path):
    AudioSegment, _ = _require_pydub()
    return AudioSegment.from_file(str(path))


def clipping_ratio(segment) -> float:
    samples = segment.get_array_of_samples()
    if len(samples) == 0:
        return 0.0
    max_abs = float((1 << (8 * segment.sample_width - 1)) - 1)
    clipped = sum(1 for s in samples if abs(s) >= max_abs)
    return clipped / float(len(samples))


def validate_segment_metrics(
    *,
    duration_sec: float,
    text: str,
    has_ru_letters: bool,
    is_clipped: bool,
    is_silent: bool,
    min_segment_sec: float,
    max_segment_sec: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if duration_sec < min_segment_sec or duration_sec > max_segment_sec:
        reasons.append("duration_out_of_bounds")
    if not text.strip():
        reasons.append("empty_text")
    if not has_ru_letters:
        reasons.append("non_ru_text")
    if is_clipped:
        reasons.append("clipping")
    if is_silent:
        reasons.append("too_silent")
    return (len(reasons) == 0), reasons


def validate_segment_file(
    wav_path: Path,
    text: str,
    *,
    has_ru_letters: bool,
    min_segment_sec: float,
    max_segment_sec: float,
    max_clip_ratio: float,
    min_rms: int,
) -> tuple[bool, list[str], float]:
    pydub_mod = _try_get_pydub()
    if pydub_mod is None:
        duration_sec = ffprobe_duration(wav_path)
        clip = False
        silent = False
    else:
        segment = load_audiosegment(wav_path)
        duration_sec = len(segment) / 1000.0
        clip = clipping_ratio(segment) > max_clip_ratio
        silent = segment.rms < min_rms
    ok, reasons = validate_segment_metrics(
        duration_sec=duration_sec,
        text=text,
        has_ru_letters=has_ru_letters,
        is_clipped=clip,
        is_silent=silent,
        min_segment_sec=min_segment_sec,
        max_segment_sec=max_segment_sec,
    )
    return ok, reasons, duration_sec


def _merge_small_chunks(chunks, target_min_sec: float, target_max_sec: float, AudioSegment):
    target_min_ms = int(target_min_sec * 1000)
    target_max_ms = int(target_max_sec * 1000)
    merged: list = []
    buffer = AudioSegment.silent(duration=0)

    for chunk in chunks:
        if len(buffer) == 0:
            buffer = chunk
            continue
        if len(buffer) < target_min_ms:
            if len(buffer) + len(chunk) <= target_max_ms:
                buffer += chunk
            else:
                merged.append(buffer)
                buffer = chunk
        else:
            merged.append(buffer)
            buffer = chunk
    if len(buffer) > 0:
        merged.append(buffer)
    return merged


def _hard_split_long_chunks(chunks, target_max_sec: float):
    target_max_ms = int(target_max_sec * 1000)
    out = []
    for chunk in chunks:
        if len(chunk) <= target_max_ms:
            out.append(chunk)
            continue
        for start in range(0, len(chunk), target_max_ms):
            part = chunk[start : start + target_max_ms]
            if len(part) > 0:
                out.append(part)
    return out


def _split_audio_fixed_windows_ffmpeg(wav_path: Path, out_dir: Path, target_max_sec: float) -> list[Path]:
    ensure_dir(out_dir)
    duration = ffprobe_duration(wav_path)
    step = max(float(target_max_sec), 0.5)
    num_parts = max(1, math.ceil(duration / step))
    out_paths: list[Path] = []
    for idx in range(num_parts):
        start = idx * step
        remaining = max(duration - start, 0.0)
        if remaining <= 0:
            continue
        chunk_dur = min(step, remaining)
        out_path = out_dir / f"seg_{idx:05d}.wav"
        cmd = [
            find_binary("ffmpeg") or "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{chunk_dur:.3f}",
            "-i",
            str(wav_path),
            str(out_path),
        ]
        subprocess.run(cmd, check=True, text=True, capture_output=True)
        out_paths.append(out_path)
    return out_paths


def _split_audio_evenly_ffmpeg(wav_path: Path, out_dir: Path, num_parts: int) -> list[Path]:
    ensure_dir(out_dir)
    duration = ffprobe_duration(wav_path)
    part_dur = duration / num_parts
    out_paths: list[Path] = []
    for idx in range(num_parts):
        start = idx * part_dur
        remaining = max(duration - start, 0.0)
        if remaining <= 0:
            continue
        d = part_dur if idx < num_parts - 1 else remaining
        out_path = out_dir / f"part_{idx:03d}.wav"
        cmd = [
            find_binary("ffmpeg") or "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{d:.3f}",
            "-i",
            str(wav_path),
            str(out_path),
        ]
        subprocess.run(cmd, check=True, text=True, capture_output=True)
        out_paths.append(out_path)
    return out_paths
