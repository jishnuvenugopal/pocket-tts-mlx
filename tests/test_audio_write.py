"""Streaming WAV output (no weights, no network)."""

import io
import wave
from pathlib import Path

import numpy as np
import pytest

from pocket_tts_mlx.data.audio import stream_audio_chunks


def test_wav_file_header_gives_the_written_length(tmp_path: Path):
    output_file = tmp_path / "output.wav"
    stream_audio_chunks(output_file, iter([np.zeros(24000), np.zeros(24000)]), sample_rate=24000)
    with wave.open(str(output_file), "rb") as wav_file:
        # Two chunks plus 200 ms of silence.
        assert wav_file.getnframes() == 52800


def test_wav_is_closed_when_the_generation_fails(tmp_path: Path):
    # Upstream #451.
    output_file = tmp_path / "output.wav"

    def failing_chunks():
        yield np.zeros(24000)
        yield np.zeros(24000)
        raise RuntimeError("generation failed")

    with pytest.raises(RuntimeError, match="generation failed"):
        stream_audio_chunks(output_file, failing_chunks(), sample_rate=24000)
    with wave.open(str(output_file), "rb") as wav_file:
        assert wav_file.getnframes() == 52800


class _Unseekable(io.RawIOBase):
    def __init__(self):
        self.data = bytearray()

    def writable(self):
        return True

    def seekable(self):
        return False

    def write(self, b):
        self.data += b
        return len(b)


def test_unseekable_stream_keeps_the_streaming_header():
    stream = _Unseekable()
    stream_audio_chunks(stream, iter([np.zeros(24000)]), sample_rate=24000)
    # The data chunk size stays at the 1e9-frame placeholder (2 bytes per frame).
    data_size = int.from_bytes(bytes(stream.data[40:44]), "little")
    assert data_size == 2_000_000_000
