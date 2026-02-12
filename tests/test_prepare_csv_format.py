from pathlib import Path

from vcft.prepare import PreparedItem, _write_metadata_csv, to_ljspeech_utt_id


def test_to_ljspeech_utt_id_from_rel_path():
    assert to_ljspeech_utt_id("wavs/utt_000123.wav") == "utt_000123"


def test_write_split_csv_uses_ljspeech_ids(tmp_path: Path):
    csv_path = tmp_path / "train.csv"
    rows = [PreparedItem(rel_wav_path="wavs/utt_000001.wav", text="тест")]
    _write_metadata_csv(csv_path, rows, use_ljspeech_ids=True)

    content = csv_path.read_text(encoding="utf-8").strip()
    assert content == "utt_000001|тест|тест"


def test_write_metadata_csv_keeps_relative_wav_paths(tmp_path: Path):
    csv_path = tmp_path / "metadata.csv"
    rows = [PreparedItem(rel_wav_path="wavs/utt_000001.wav", text="тест")]
    _write_metadata_csv(csv_path, rows)

    content = csv_path.read_text(encoding="utf-8").strip()
    assert content == "wavs/utt_000001.wav|тест|тест"
