from pathlib import Path

from vcft.text import get_ru_char_limit, split_text_to_limits


class DummyTokenizer:
    def encode(self, text, lang=None):
        return list(range(len(text.split())))


def test_split_text_respects_soft_limit():
    text = " ".join(["слово"] * 120)
    chunks = split_text_to_limits(text, soft_char_limit=60, tokenizer=None)
    assert len(chunks) > 1
    assert all(len(c) <= 60 for c in chunks)


def test_split_text_respects_token_limit():
    text = " ".join(["токен"] * 40)
    chunks = split_text_to_limits(
        text,
        soft_char_limit=1000,
        hard_token_limit=10,
        tokenizer=DummyTokenizer(),
        language="ru",
    )
    assert len(chunks) > 1
    assert all(len(c.split()) <= 10 for c in chunks)


def test_ru_char_limit_fallback_without_tts(tmp_path: Path):
    assert get_ru_char_limit(tmp_path) == 182
