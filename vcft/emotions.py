from __future__ import annotations

from vcft.constants import EMOTION_PROFILES


def apply_emotion_profile(text: str, profile: str) -> tuple[str, dict[str, float]]:
    if profile not in EMOTION_PROFILES:
        raise ValueError(f"Unknown emotion profile: {profile}")

    text = text.strip()
    params = {
        "temperature": 0.65,
        "speed": 1.0,
        "top_p": 0.85,
        "repetition_penalty": 10.0,
    }

    if profile == "neutral":
        return text, params
    if profile == "happy":
        params.update({"temperature": 0.75, "speed": 1.06, "top_p": 0.9})
        if not text.endswith(("!", "!!")):
            text = text + "!"
        return text, params
    if profile == "sad":
        params.update({"temperature": 0.55, "speed": 0.92, "top_p": 0.8})
        if not text.endswith(("…", "...")):
            text = text + "..."
        return text, params
    if profile == "angry":
        params.update({"temperature": 0.9, "speed": 1.08, "top_p": 0.92})
        if not text.endswith("!"):
            text = text + "!"
        return text, params
    if profile == "calm":
        params.update({"temperature": 0.5, "speed": 0.9, "top_p": 0.75})
        return text, params

    params.update({"temperature": 0.82, "speed": 1.12, "top_p": 0.9})
    if not text.endswith(("!", "!!")):
        text = text + "!"
    return text, params
