from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vcft.emotions import apply_emotion_profile
from vcft.model_artifacts import build_missing_checkpoint_error, discover_xtts_artifacts
from vcft.text import get_ru_char_limit, get_xtts_tokenizer, split_text_to_limits
from vcft.utils import ensure_dir, read_jsonl


def detect_torch_device(preferred: str) -> str:
    if preferred in {"cpu", "mps"}:
        return preferred
    try:
        import torch
    except Exception:
        return "cpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _require_xtts():
    try:
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
    except Exception as exc:
        raise RuntimeError("coqui-tts is required for synthesize commands.") from exc
    return XttsConfig, Xtts


def _resolve_checkpoint_paths(model_dir: Path) -> tuple[Path, Path, Path]:
    discovery = discover_xtts_artifacts(model_dir)
    if discovery.config_path is None:
        raise FileNotFoundError(
            "Cannot find XTTS config.json under "
            f"{model_dir.expanduser().resolve()}. "
            "Pass a valid --model-dir that contains config.json."
        )
    if discovery.checkpoint_path is None or discovery.checkpoint_dir is None:
        raise FileNotFoundError(
            build_missing_checkpoint_error(
                model_dir=model_dir.expanduser().resolve(),
                discovery=discovery,
                include_hint=True,
            )
        )
    return discovery.config_path, discovery.checkpoint_dir, discovery.checkpoint_path


def _load_model(model_dir: Path, device: str):
    XttsConfig, Xtts = _require_xtts()
    config_path, ckpt_dir, checkpoint_path = _resolve_checkpoint_paths(model_dir)
    config = XttsConfig()
    config.load_json(str(config_path))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_path=str(checkpoint_path),
        eval=True,
    )

    if device == "mps":
        model.to("mps")
    elif device == "cpu":
        model.cpu()
    return model, config, ckpt_dir, checkpoint_path


def _resolve_speaker_wav(search_roots: list[Path], explicit_speaker_wav: Path | None) -> Path:
    if explicit_speaker_wav:
        p = explicit_speaker_wav.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"speaker_wav not found: {p}")
        return p

    checked: list[Path] = []
    deduped_roots = []
    for root in search_roots:
        resolved = root.expanduser().resolve()
        if resolved not in deduped_roots:
            deduped_roots.append(resolved)
    for root in deduped_roots:
        for candidate in (
            root / "reference_speaker.wav",
            root / "reference.wav",
            root / "samples" / "en_sample.wav",
        ):
            checked.append(candidate)
            if candidate.exists():
                return candidate.resolve()
    raise FileNotFoundError(
        "Speaker reference not found. Provide --speaker-wav or place reference_speaker.wav in one of: "
        + ", ".join(str(path) for path in deduped_roots)
        + f". Checked: {', '.join(str(path) for path in checked[:6])}"
    )


def _extract_waveform(output: Any) -> np.ndarray:
    import numpy as np

    if isinstance(output, dict):
        if "wav" in output:
            wav = output["wav"]
        elif "audio" in output:
            wav = output["audio"]
        else:
            raise ValueError(f"Unsupported synth output keys: {list(output.keys())}")
    else:
        wav = output
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.squeeze()
    return arr


def _write_wav(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    import numpy as np
    import wave

    ensure_dir(path.parent)
    clipped = np.clip(waveform, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def synthesize_to_file(
    *,
    model_dir: Path,
    text: str,
    out_wav: Path,
    language: str,
    emotion_profile: str,
    speaker_wav: Path | None,
    hard_token_limit: int,
    device: str,
) -> dict[str, Any]:
    selected_device = detect_torch_device(device)
    resolved_model_dir = model_dir.expanduser().resolve()
    model, config, loaded_ckpt_dir, checkpoint_path = _load_model(resolved_model_dir, selected_device)
    speaker_ref = _resolve_speaker_wav(
        [resolved_model_dir, loaded_ckpt_dir, loaded_ckpt_dir.parent],
        speaker_wav,
    )
    tokenizer = get_xtts_tokenizer(loaded_ckpt_dir)
    char_limit = get_ru_char_limit(loaded_ckpt_dir) if language == "ru" else 182

    emo_text, emo_params = apply_emotion_profile(text, emotion_profile)
    text_chunks = split_text_to_limits(
        emo_text,
        soft_char_limit=char_limit,
        hard_token_limit=hard_token_limit,
        tokenizer=tokenizer,
        language=language,
    )
    if not text_chunks:
        raise ValueError("Text is empty after preprocessing")

    all_wavs: list[np.ndarray] = []
    import numpy as np
    for chunk in text_chunks:
        out = model.synthesize(
            chunk,
            config,
            speaker_wav=str(speaker_ref),
            language=language,
            **emo_params,
        )
        wav_arr = _extract_waveform(out)
        all_wavs.append(wav_arr)

    joined = np.concatenate(all_wavs) if len(all_wavs) > 1 else all_wavs[0]
    sample_rate = int(getattr(getattr(config, "audio", None), "output_sample_rate", 24000))
    _write_wav(out_wav, joined, sample_rate)
    result = {
        "output_wav": str(out_wav),
        "num_chunks": len(text_chunks),
        "sample_rate": sample_rate,
        "model_dir": str(loaded_ckpt_dir),
        "checkpoint_path": str(checkpoint_path),
        "speaker_wav": str(speaker_ref),
        "emotion_profile": emotion_profile,
        "note": "Emotion profiles are heuristic text+sampling presets.",
    }
    (out_wav.with_suffix(".json")).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def batch_synthesize(
    *,
    model_dir: Path,
    phrases_jsonl: Path,
    out_dir: Path,
    language: str,
    emotion_profile: str,
    speaker_wav: Path | None,
    hard_token_limit: int,
    device: str,
) -> dict[str, Any]:
    ensure_dir(out_dir)
    rows = read_jsonl(phrases_jsonl)
    outputs: list[dict[str, Any]] = []

    for i, row in enumerate(rows):
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        out_wav = out_dir / f"phrase_{i:04d}.wav"
        meta = synthesize_to_file(
            model_dir=model_dir,
            text=text,
            out_wav=out_wav,
            language=language,
            emotion_profile=emotion_profile,
            speaker_wav=speaker_wav,
            hard_token_limit=hard_token_limit,
            device=device,
        )
        outputs.append(meta)
    summary = {"count": len(outputs), "out_dir": str(out_dir), "outputs": outputs}
    (out_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
