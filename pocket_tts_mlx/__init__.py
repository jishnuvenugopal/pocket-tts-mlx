"""pocket-tts-mlx: MLX backend for pocket-tts."""

__version__ = "0.3.0"

from pocket_tts_mlx.dictionary import DictionaryEntry, UserDictionary
from pocket_tts_mlx.models.tts_model import TTSModel

__all__ = ["DictionaryEntry", "TTSModel", "UserDictionary"]
