"""Shared fixtures: a character tokenizer that stands in for the cached ones in weight-free tests."""

import mlx.core as mx
import pytest


class CharTokenizer:
    def __init__(self, n_bins: int = 4000):
        self.n_bins = n_bins

    def encode(self, text: str) -> list[int]:
        return [ord(c) % self.n_bins for c in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)

    def __call__(self, text: str) -> mx.array:
        return mx.array(self.encode(text))[None, :]


@pytest.fixture
def no_cached_tokenizer(monkeypatch):
    """Build models without reading a tokenizer from the Hugging Face cache."""
    import pocket_tts_mlx.conditioners.text as text

    monkeypatch.setattr(text, "build_tokenizer", lambda n_bins, path, kind="sentencepiece": CharTokenizer(n_bins))
