from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS = (".ogg", ".oga", ".wav", ".mp3", ".m4a", ".flac")
DEFAULT_SOFT_CHAR_LIMIT_RU = 182
DEFAULT_HARD_TOKEN_LIMIT = 399
DEFAULT_CONFIG_PATH = Path("configs/pipeline.yaml")

EMOTION_PROFILES = ("neutral", "happy", "sad", "angry", "calm", "energetic")
