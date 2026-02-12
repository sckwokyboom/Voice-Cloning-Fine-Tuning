import shutil
from pathlib import Path

import pytest

from vcft.prepare import prepare_dataset


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_prepare_dataset_on_fixture_data(tmp_path: Path):
    try:
        import pydub  # noqa: F401
    except Exception:
        pytest.skip("pydub is required for segmentation")

    project_root = Path(__file__).resolve().parents[1]
    input_jsonl = project_root / "data/transcripts.jsonl"
    if not input_jsonl.exists():
        pytest.skip("fixture transcripts missing")

    out_dir = tmp_path / "dataset_ljspeech"
    summary = prepare_dataset(
        input_jsonl=input_jsonl,
        raw_audio_root=project_root / "data/raw_audio",
        out_dir=out_dir,
        project_root=project_root,
        base_model_dir=project_root / "models/XTTS-v2",
        language="ru",
        allowed_ext=[".ogg", ".oga", ".wav", ".mp3", ".m4a", ".flac"],
        sample_rate=24000,
        channels=1,
        segmentation_cfg={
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
        training_cfg={"soft_char_limit_ru": 182, "hard_token_limit": 399, "eval_split": 0.05, "split_seed": 42},
        disable_asr=True,
    )
    assert summary["manifest_rows"] >= 1
    assert (out_dir / "metadata.csv").exists()
    assert (out_dir / "prepare_summary.json").exists()
