from pathlib import Path

from vcft.paths import resolve_audio_path


def test_resolve_absolute_path(tmp_path: Path):
    audio = tmp_path / "a.ogg"
    audio.write_bytes(b"x")
    jsonl = tmp_path / "transcripts.jsonl"
    jsonl.write_text("", encoding="utf-8")
    resolved, source = resolve_audio_path(str(audio), jsonl, tmp_path)
    assert resolved == audio.resolve()
    assert source == "absolute"


def test_resolve_relative_from_jsonl_dir(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    audio = data_dir / "clip.ogg"
    audio.write_bytes(b"x")
    jsonl = data_dir / "transcripts.jsonl"
    jsonl.write_text("", encoding="utf-8")
    resolved, source = resolve_audio_path("clip.ogg", jsonl, tmp_path)
    assert resolved == audio.resolve()
    assert source == "jsonl_dir"


def test_resolve_relative_from_project_root(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    audio = data_dir / "clip.ogg"
    audio.write_bytes(b"x")
    jsonl_dir = tmp_path / "meta"
    jsonl_dir.mkdir()
    jsonl = jsonl_dir / "transcripts.jsonl"
    jsonl.write_text("", encoding="utf-8")
    resolved, source = resolve_audio_path("data/clip.ogg", jsonl, tmp_path)
    assert resolved == audio.resolve()
    assert source == "project_root"


def test_resolve_missing_path(tmp_path: Path):
    jsonl = tmp_path / "transcripts.jsonl"
    jsonl.write_text("", encoding="utf-8")
    resolved, source = resolve_audio_path("missing.ogg", jsonl, tmp_path)
    assert not resolved.exists()
    assert source == "missing"


def test_resolve_from_raw_audio_root(tmp_path: Path):
    raw_root = tmp_path / "data" / "raw_audio"
    raw_root.mkdir(parents=True)
    audio = raw_root / "voice.ogg"
    audio.write_bytes(b"x")
    jsonl = tmp_path / "data" / "meta" / "transcripts.jsonl"
    jsonl.parent.mkdir(parents=True)
    jsonl.write_text("", encoding="utf-8")
    resolved, source = resolve_audio_path(
        "voice.ogg",
        jsonl,
        project_root=tmp_path,
        raw_audio_root=raw_root,
    )
    assert resolved == audio.resolve()
    assert source in {"raw_audio_root", "raw_audio_root_basename"}
