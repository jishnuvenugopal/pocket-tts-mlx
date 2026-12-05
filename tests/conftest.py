"""Shared fixtures: a character tokenizer that stands in for the cached ones in weight-free tests."""

import mlx.core as mx
import pytest


class CharTokenizer:
    """One token per character, after a leading piece as SentencePiece emits one.

    The chunker drops the first id of its punctuation probes, so the leading piece
    keeps sentence splitting working.
    """

    LEADING = 0

    def __init__(self, n_bins: int = 4000):
        self.n_bins = n_bins

    def encode(self, text: str) -> list[int]:
        return [self.LEADING] + [ord(c) % self.n_bins or 1 for c in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens if t != self.LEADING)

    def __call__(self, text: str) -> mx.array:
        return mx.array(self.encode(text))[None, :]


@pytest.fixture
def no_cached_tokenizer(monkeypatch):
    """Build models without reading a tokenizer from the Hugging Face cache."""
    import pocket_tts_mlx.conditioners.text as text

    monkeypatch.setattr(text, "build_tokenizer", lambda n_bins, path, kind="sentencepiece": CharTokenizer(n_bins))
