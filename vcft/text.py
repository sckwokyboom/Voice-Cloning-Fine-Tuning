from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from vcft.constants import DEFAULT_HARD_TOKEN_LIMIT, DEFAULT_SOFT_CHAR_LIMIT_RU

_WS_RE = re.compile(r"\s+")
_PUNCT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_COMMA_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")
_RU_LETTER_RE = re.compile(r"[А-Яа-яЁё]")


def sanitize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def has_ru_letters(text: str) -> bool:
    return bool(_RU_LETTER_RE.search(text))


def _split_by_limit(tokens: list[str], limit: int) -> list[str]:
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for token in tokens:
        part_len = len(token) + (1 if buf else 0)
        if buf and cur_len + part_len > limit:
            chunks.append(" ".join(buf).strip())
            buf = [token]
            cur_len = len(token)
        else:
            buf.append(token)
            cur_len += part_len
    if buf:
        chunks.append(" ".join(buf).strip())
    return [c for c in chunks if c]


def split_text_soft(text: str, char_limit: int = DEFAULT_SOFT_CHAR_LIMIT_RU) -> list[str]:
    text = sanitize_text(text)
    if len(text) <= char_limit:
        return [text] if text else []

    segments: list[str] = []
    for sentence in _PUNCT_SPLIT_RE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= char_limit:
            segments.append(sentence)
            continue
        comma_parts = [s.strip() for s in _COMMA_SPLIT_RE.split(sentence) if s.strip()]
        if len(comma_parts) > 1:
            for part in comma_parts:
                if len(part) <= char_limit:
                    segments.append(part)
                else:
                    segments.extend(_split_by_limit(part.split(), char_limit))
        else:
            segments.extend(_split_by_limit(sentence.split(), char_limit))
    return [sanitize_text(s) for s in segments if s.strip()]


def get_xtts_tokenizer(model_dir: Path) -> Any | None:
    try:
        from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer
    except Exception:
        return None

    vocab_path = model_dir / "vocab.json"
    if not vocab_path.exists():
        return None
    try:
        return VoiceBpeTokenizer(str(vocab_path))
    except TypeError:
        try:
            return VoiceBpeTokenizer(vocab_file=str(vocab_path))
        except Exception:
            return None
    except Exception:
        return None


def get_ru_char_limit(model_dir: Path) -> int:
    tokenizer = get_xtts_tokenizer(model_dir)
    if tokenizer is None:
        return DEFAULT_SOFT_CHAR_LIMIT_RU
    char_limits = getattr(tokenizer, "char_limits", None)
    if isinstance(char_limits, dict):
        val = char_limits.get("ru")
        if isinstance(val, int) and val > 0:
            return val
    return DEFAULT_SOFT_CHAR_LIMIT_RU


def xtts_token_count(text: str, tokenizer: Any | None, language: str = "ru") -> int | None:
    if tokenizer is None:
        return None
    try:
        ids = tokenizer.encode(text, lang=language)
        return len(ids)
    except TypeError:
        try:
            ids = tokenizer.encode(text)
            return len(ids)
        except Exception:
            return None
    except Exception:
        return None


def _split_for_token_limit(text: str, tokenizer: Any, hard_token_limit: int, language: str) -> list[str]:
    count = xtts_token_count(text, tokenizer, language=language)
    if count is None or count <= hard_token_limit:
        return [text]

    words = text.split()
    if len(words) <= 1:
        return [text]

    mid = len(words) // 2
    left = " ".join(words[:mid]).strip()
    right = " ".join(words[mid:]).strip()

    out: list[str] = []
    for part in (left, right):
        if not part:
            continue
        out.extend(_split_for_token_limit(part, tokenizer, hard_token_limit, language))
    return out


def split_text_to_limits(
    text: str,
    *,
    soft_char_limit: int = DEFAULT_SOFT_CHAR_LIMIT_RU,
    hard_token_limit: int = DEFAULT_HARD_TOKEN_LIMIT,
    tokenizer: Any | None = None,
    language: str = "ru",
) -> list[str]:
    soft_chunks = split_text_soft(text, char_limit=soft_char_limit)
    if tokenizer is None:
        return soft_chunks

    final_chunks: list[str] = []
    for chunk in soft_chunks:
        final_chunks.extend(_split_for_token_limit(chunk, tokenizer, hard_token_limit, language))
    return [sanitize_text(c) for c in final_chunks if sanitize_text(c)]
