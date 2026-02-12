from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import warnings

try:
    import yaml
except Exception:  # pragma: no cover - optional at import-time
    yaml = None

from vcft.constants import DEFAULT_CONFIG_PATH


DEFAULT_CONFIG: dict[str, Any] = {
    "paths": {
        "project_root": ".",
        "transcripts_jsonl": "data/transcripts.jsonl",
        "raw_audio_root": "data/raw_audio",
        "dataset_out_dir": "data/dataset_ljspeech",
        "base_model_dir": "models/XTTS-v2",
        "finetuned_model_root": "models/XTTS-v2-finetuned",
    },
    "audio": {
        "allowed_ext": [".ogg", ".oga", ".wav", ".mp3", ".m4a", ".flac"],
        "sample_rate": 24000,
        "channels": 1,
    },
    "segmentation": {
        "enabled": True,
        "min_silence_ms": 350,
        "silence_thresh_db": -40,
        "keep_silence_ms": 160,
        "target_min_sec": 3.0,
        "target_max_sec": 12.0,
        "min_segment_sec": 2.0,
        "max_segment_sec": 14.0,
        "max_clip_ratio": 0.01,
        "min_rms": 150,
        "asr_model": "small",
        "asr_device": "auto",
        "asr_compute_type": "int8",
    },
    "training": {
        "language": "ru",
        "soft_char_limit_ru": 182,
        "hard_token_limit": 399,
        "eval_split": 0.05,
        "split_seed": 42,
        "batch_size": 2,
        "eval_batch_size": 2,
        "grad_accum_steps": 16,
        "epochs": 1,
        "save_step": 200,
        "num_loader_workers": 0,
        "max_steps": None,
    },
    "inference": {
        "language": "ru",
        "emotion_profile": "neutral",
        "speed": 1.0,
        "temperature": 0.65,
        "top_p": 0.85,
        "repetition_penalty": 10.0,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None) -> dict[str, Any]:
    cfg = deepcopy(DEFAULT_CONFIG)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        if yaml is None:
            warnings.warn(
                "PyYAML is not installed; using built-in default config values. "
                "Install dependencies with `pip install -r requirements.txt` to parse YAML config files.",
                RuntimeWarning,
            )
            return cfg
        user_cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(user_cfg, dict):
            raise ValueError(f"Config must be a mapping: {path}")
        cfg = _deep_merge(cfg, user_cfg)
    return cfg
