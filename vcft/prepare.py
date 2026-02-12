from __future__ import annotations

import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vcft.audio import (
    convert_to_wav,
    ffprobe_duration,
    find_binary,
    split_audio_evenly,
    split_audio_vad,
    validate_segment_file,
)
from vcft.paths import is_supported_audio, resolve_audio_path
from vcft.text import (
    get_ru_char_limit,
    get_xtts_tokenizer,
    has_ru_letters,
    sanitize_text,
    split_text_to_limits,
)
from vcft.utils import ensure_dir, read_jsonl, write_jsonl


@dataclass
class PreparedItem:
    rel_wav_path: str
    text: str


def to_ljspeech_utt_id(rel_wav_path: str) -> str:
    """Convert a relative wav path to the LJSpeech utterance id."""
    name = Path(rel_wav_path).name
    utt_id = name
    while utt_id.lower().endswith(".wav"):
        utt_id = utt_id[:-4]
    return utt_id or Path(name).stem


def _load_asr_model(model_name: str, device: str, compute_type: str):
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise RuntimeError(
            "faster-whisper is required for ASR realignment. Install requirements first."
        ) from exc
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def _detect_asr_device(requested: str) -> str:
    if requested in {"cpu", "cuda"}:
        return requested
    # Faster-whisper does not currently expose MPS, use CPU on Apple Silicon.
    return "cpu"


def _transcribe_segment(asr_model: Any, wav_path: Path, language: str) -> str:
    segments, _ = asr_model.transcribe(str(wav_path), language=language, vad_filter=False)
    text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip())
    return sanitize_text(text)


def _write_metadata_csv(path: Path, rows: list[PreparedItem], *, use_ljspeech_ids: bool = False) -> None:
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="|")
        for row in rows:
            wav_ref = to_ljspeech_utt_id(row.rel_wav_path) if use_ljspeech_ids else row.rel_wav_path
            writer.writerow([wav_ref, row.text, row.text])


def _merge_chunks_to_max_parts(chunks: list[str], max_parts: int) -> list[str]:
    if max_parts <= 0:
        return [sanitize_text(" ".join(chunks))] if chunks else []
    if len(chunks) <= max_parts:
        return chunks
    merged: list[str] = []
    group_size = len(chunks) / max_parts
    start = 0.0
    for i in range(max_parts):
        end = round((i + 1) * group_size)
        start_i = round(start)
        part = " ".join(chunks[start_i:end]).strip()
        if part:
            merged.append(sanitize_text(part))
        start = (i + 1) * group_size
    return [m for m in merged if m]


def _split_train_eval(rows: list[PreparedItem], eval_share: float, seed: int) -> tuple[list[PreparedItem], list[PreparedItem]]:
    if not rows:
        return [], []
    rnd = random.Random(seed)
    shuffled = rows[:]
    rnd.shuffle(shuffled)
    eval_count = int(len(shuffled) * eval_share)
    if len(shuffled) > 1 and eval_count == 0:
        eval_count = 1
    eval_rows = shuffled[:eval_count]
    train_rows = shuffled[eval_count:]
    if not train_rows and eval_rows:
        train_rows, eval_rows = eval_rows, []
    return train_rows, eval_rows


def prepare_dataset(
    *,
    input_jsonl: Path,
    raw_audio_root: Path,
    out_dir: Path,
    project_root: Path,
    base_model_dir: Path,
    language: str,
    allowed_ext: list[str],
    sample_rate: int,
    channels: int,
    segmentation_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    disable_asr: bool = False,
) -> dict[str, Any]:
    ensure_dir(out_dir)
    wavs_dir = ensure_dir(out_dir / "wavs")
    staging_dir = ensure_dir(out_dir / "_staging")
    rejects_dir = ensure_dir(out_dir / "_rejects")

    rows = read_jsonl(input_jsonl)
    tokenizer = get_xtts_tokenizer(base_model_dir)
    soft_limit = get_ru_char_limit(base_model_dir) if language == "ru" else training_cfg["soft_char_limit_ru"]
    hard_limit = int(training_cfg["hard_token_limit"])

    use_asr = not disable_asr and bool(segmentation_cfg.get("enabled", True))
    asr_model = None
    if use_asr:
        asr_model = _load_asr_model(
            model_name=str(segmentation_cfg.get("asr_model", "small")),
            device=_detect_asr_device(str(segmentation_cfg.get("asr_device", "auto"))),
            compute_type=str(segmentation_cfg.get("asr_compute_type", "int8")),
        )

    manifest_rows: list[dict[str, Any]] = []
    kept_rows: list[PreparedItem] = []
    skipped_missing = 0
    skipped_duration = 0
    skipped_unsupported_ext = 0
    first_ref_wav: Path | None = None
    utt_id = 0

    for row_idx, row in enumerate(rows):
        source_path = str(row.get("path", "")).strip()
        source_text = sanitize_text(str(row.get("text", "")))
        if not source_path:
            manifest_rows.append(
                {
                    "id": f"src_{row_idx:06d}",
                    "source_path": "",
                    "resolved_path": "",
                    "wav_path": "",
                    "text": source_text,
                    "text_chars": len(source_text),
                    "duration_sec": 0.0,
                    "status": "rejected",
                    "notes": "missing_path",
                }
            )
            skipped_missing += 1
            continue

        resolved, resolved_from = resolve_audio_path(
            source_path,
            input_jsonl,
            project_root,
            raw_audio_root=raw_audio_root,
        )
        if not resolved.exists():
            manifest_rows.append(
                {
                    "id": f"src_{row_idx:06d}",
                    "source_path": source_path,
                    "resolved_path": str(resolved),
                    "wav_path": "",
                    "text": source_text,
                    "text_chars": len(source_text),
                    "duration_sec": 0.0,
                    "status": "rejected",
                    "notes": f"missing_path:{resolved_from}",
                }
            )
            skipped_missing += 1
            continue
        if not is_supported_audio(resolved, allowed_ext):
            manifest_rows.append(
                {
                    "id": f"src_{row_idx:06d}",
                    "source_path": source_path,
                    "resolved_path": str(resolved),
                    "wav_path": "",
                    "text": source_text,
                    "text_chars": len(source_text),
                    "duration_sec": 0.0,
                    "status": "rejected",
                    "notes": "unsupported_ext",
                }
            )
            skipped_unsupported_ext += 1
            continue

        staged_wav = staging_dir / f"source_{row_idx:06d}.wav"
        convert_to_wav(
            resolved,
            staged_wav,
            sample_rate=sample_rate,
            channels=channels,
            ffmpeg_bin=find_binary("ffmpeg") or "ffmpeg",
        )

        segments_dir = ensure_dir(staging_dir / f"segments_{row_idx:06d}")
        segment_paths = split_audio_vad(
            staged_wav,
            segments_dir,
            min_silence_ms=int(segmentation_cfg["min_silence_ms"]),
            silence_thresh_db=int(segmentation_cfg["silence_thresh_db"]),
            keep_silence_ms=int(segmentation_cfg["keep_silence_ms"]),
            target_min_sec=float(segmentation_cfg["target_min_sec"]),
            target_max_sec=float(segmentation_cfg["target_max_sec"]),
        )

        for seg_idx, seg_wav in enumerate(segment_paths):
            if use_asr and asr_model is not None:
                seg_text = _transcribe_segment(asr_model, seg_wav, language)
            else:
                seg_text = source_text
            seg_text = sanitize_text(seg_text)

            text_chunks = split_text_to_limits(
                seg_text,
                soft_char_limit=soft_limit,
                hard_token_limit=hard_limit,
                tokenizer=tokenizer,
                language=language,
            )
            if not text_chunks:
                text_chunks = [seg_text]

            seg_duration = ffprobe_duration(seg_wav)
            max_parts = max(1, int(seg_duration // float(segmentation_cfg["min_segment_sec"])))
            text_chunks = _merge_chunks_to_max_parts(text_chunks, max_parts)

            seg_parts = split_audio_evenly(seg_wav, ensure_dir(segments_dir / f"parts_{seg_idx:05d}"), len(text_chunks))
            if len(seg_parts) != len(text_chunks):
                min_len = min(len(seg_parts), len(text_chunks))
                seg_parts = seg_parts[:min_len]
                text_chunks = text_chunks[:min_len]

            for part_idx, (part_wav, part_text) in enumerate(zip(seg_parts, text_chunks)):
                part_text = sanitize_text(part_text)
                ok, reasons, duration = validate_segment_file(
                    part_wav,
                    part_text,
                    has_ru_letters=has_ru_letters(part_text),
                    min_segment_sec=float(segmentation_cfg["min_segment_sec"]),
                    max_segment_sec=float(segmentation_cfg["max_segment_sec"]),
                    max_clip_ratio=float(segmentation_cfg["max_clip_ratio"]),
                    min_rms=int(segmentation_cfg["min_rms"]),
                )
                manifest_item = {
                    "id": f"utt_{utt_id:06d}",
                    "source_path": source_path,
                    "resolved_path": str(resolved),
                    "wav_path": "",
                    "text": part_text,
                    "text_chars": len(part_text),
                    "duration_sec": duration,
                    "status": "kept" if ok else "rejected",
                    "notes": "ok" if ok else ",".join(reasons),
                }
                if ok:
                    dst_wav = wavs_dir / f"utt_{utt_id:06d}.wav"
                    shutil.copy2(part_wav, dst_wav)
                    rel_wav = str(dst_wav.relative_to(out_dir))
                    manifest_item["wav_path"] = rel_wav
                    kept_rows.append(PreparedItem(rel_wav_path=rel_wav, text=part_text))
                    if first_ref_wav is None:
                        first_ref_wav = dst_wav
                    utt_id += 1
                else:
                    skipped_duration += 1 if "duration_out_of_bounds" in reasons else 0
                    reject_copy = rejects_dir / f"rejected_{row_idx:06d}_{seg_idx:04d}_{part_idx:02d}.wav"
                    shutil.copy2(part_wav, reject_copy)
                manifest_rows.append(manifest_item)

    metadata_path = out_dir / "metadata.csv"
    train_path = out_dir / "train.csv"
    eval_path = out_dir / "eval.csv"
    manifest_path = out_dir / "manifest.jsonl"
    summary_path = out_dir / "prepare_summary.json"
    reference_path = out_dir / "reference_speaker.wav"

    _write_metadata_csv(metadata_path, kept_rows)
    train_rows, eval_rows = _split_train_eval(
        kept_rows,
        eval_share=float(training_cfg["eval_split"]),
        seed=int(training_cfg["split_seed"]),
    )
    _write_metadata_csv(train_path, train_rows, use_ljspeech_ids=True)
    _write_metadata_csv(eval_path, eval_rows, use_ljspeech_ids=True)
    write_jsonl(manifest_path, manifest_rows)
    if first_ref_wav and first_ref_wav.exists():
        shutil.copy2(first_ref_wav, reference_path)

    summary = {
        "manifest_rows": len(rows),
        "kept_items": len(kept_rows),
        "skipped_missing": skipped_missing,
        "skipped_duration": skipped_duration,
        "skipped_unsupported_ext": skipped_unsupported_ext,
        "segmentation_enabled": True,
        "segments_kept": len(kept_rows),
        "allowed_ext": allowed_ext,
        "converter": find_binary("ffmpeg"),
        "ffprobe": find_binary("ffprobe"),
        "language": language,
        "soft_char_limit": soft_limit,
        "hard_token_limit": hard_limit,
        "has_reference_speaker": bool(first_ref_wav),
    }
    import json

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
