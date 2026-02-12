import os
from pathlib import Path

from vcft.model_artifacts import (
    build_missing_checkpoint_error,
    discover_xtts_artifacts,
)


def test_discovery_prefers_model_pth_when_present(tmp_path: Path):
    model_dir = tmp_path / "run"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "best_model.pth").write_bytes(b"b")
    (model_dir / "model.pth").write_bytes(b"a")

    discovery = discover_xtts_artifacts(model_dir)

    assert discovery.checkpoint_path == (model_dir / "model.pth").resolve()
    assert discovery.checkpoint_dir == model_dir.resolve()
    assert discovery.config_path == (model_dir / "config.json").resolve()


def test_discovery_uses_best_model_when_model_missing(tmp_path: Path):
    model_dir = tmp_path / "run"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    old = model_dir / "best_model_10.pth"
    new = model_dir / "best_model_11.pth"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    old_mtime = os.stat(old).st_mtime
    os.utime(new, (old_mtime + 10, old_mtime + 10))

    discovery = discover_xtts_artifacts(model_dir)

    assert discovery.checkpoint_path == new.resolve()
    assert discovery.checkpoint_dir == model_dir.resolve()


def test_missing_checkpoint_error_contains_diagnostics_and_hint(tmp_path: Path):
    model_dir = tmp_path / "run"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    discovery = discover_xtts_artifacts(model_dir)
    error = build_missing_checkpoint_error(
        model_dir=model_dir,
        discovery=discovery,
        include_hint=True,
    )

    assert "model.pth" in error
    assert "config_dirs=" in error
    assert "--save-step 1 --max-steps 5" in error
    assert "checkpoint_path=<none>" in error
