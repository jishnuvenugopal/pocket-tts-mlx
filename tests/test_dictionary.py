"""User pronunciation dictionaries (PR #5 by 2b3pro). No weights, no network."""

import json
from pathlib import Path

import mlx.core as mx
import pytest

import pocket_tts_mlx
import pocket_tts_mlx.models.tts_model as tts_module
from pocket_tts_mlx import DictionaryEntry, TTSModel, UserDictionary
from pocket_tts_mlx.dictionary import sections_for
from pocket_tts_mlx.main import load_cli_dictionaries
from pocket_tts_mlx.utils.config import load_config

CONFIG_DIR = Path(pocket_tts_mlx.__file__).parent / "config"


def test_literal_matches_whole_words_only():
    assert DictionaryEntry("API", "ay pee eye").apply("The API grew RAPIDLY.") == "The ay pee eye grew RAPIDLY."


def test_literal_ending_in_punctuation_still_matches():
    assert DictionaryEntry("Mr.", "Mister").apply("Mr. Smith") == "Mister Smith"


def test_literal_replacement_is_inserted_as_is():
    assert DictionaryEntry("path", r"C:\new\1").apply("the path") == r"the C:\new\1"


def test_case_insensitive_and_regex_entries():
    dictionary = UserDictionary.from_dict(
        {
            "english": [
                {"match": "mlx", "replace": "em el ex", "case_insensitive": True},
                {"match": r"Dr\.?\s+(\w+)", "replace": r"Doctor \1", "regex": True},
            ]
        }
    )
    assert dictionary.apply("Dr. Who uses MLX", "english") == "Doctor Who uses em el ex"


@pytest.mark.parametrize(
    "entry",
    [
        {"match": "(open", "replace": "x", "regex": True},
        {"match": "a", "replace": r"\2", "regex": True},
    ],
)
def test_bad_regex_fails_when_loaded(entry):
    with pytest.raises(ValueError, match="Invalid regex"):
        UserDictionary.from_dict({"english": [entry]})


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"english": [{"match": "a"}]}, "need 'match' and 'replace'"),
        ({"english": [{"match": "a", "replace": "b", "regx": True}]}, "Unknown keys"),
        ({"english": {"match": "a", "replace": "b"}}, "must be a list"),
        ({"english": [{"match": "", "replace": "b"}]}, "non-empty"),
    ],
)
def test_malformed_entries_are_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        UserDictionary.from_dict(raw)


@pytest.mark.parametrize(
    "language, sections",
    [
        ("english_7m_2026-10", ["english", "english_7m_2026-10", "common"]),
        ("french", ["french", "common"]),
        ("b6369a24", ["english", "b6369a24", "common"]),
        (None, ["common"]),
    ],
)
def test_sections_for_a_config(language, sections):
    assert sections_for(language) == sections


def test_family_then_config_then_common():
    dictionary = UserDictionary.from_dict(
        {
            "common": [{"match": "Robert", "replace": "Bobby"}],
            "english_2026-10": [{"match": "Rob", "replace": "Robert"}],
            "english": [{"match": "Bob", "replace": "Rob"}],
            "french": [{"match": "Bob", "replace": "Bobette"}],
        }
    )
    assert dictionary.apply("Hello Bob.", "english_2026-10") == "Hello Bobby."
    assert dictionary.apply("Hello Bob.", "english_7m_2026-10") == "Hello Rob."
    assert dictionary.apply("Hello Bob.", None) == "Hello Bob."


def test_merge_runs_later_entries_after_without_changing_inputs():
    base = UserDictionary.from_dict({"english": [{"match": "API", "replace": "ay pee eye"}]})
    later = UserDictionary.from_dict({"english": [{"match": "ay", "replace": "A"}]})
    assert base.merge(later).apply("API", "english") == "A pee eye"
    assert base.apply("API", "english") == "ay pee eye"


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
def test_file_loading(tmp_path, suffix):
    path = tmp_path / f"dictionary{suffix}"
    if suffix == ".json":
        path.write_text(json.dumps({"english": [{"match": "Café", "replace": "ka fay"}]}), encoding="utf-8")
    else:
        path.write_text("english:\n  - match: Café\n    replace: ka fay\n", encoding="utf-8")
    assert UserDictionary.load(path).apply("Le Café.", "english") == "Le ka fay."


def test_empty_yaml_is_an_empty_dictionary(tmp_path):
    path = tmp_path / "dictionary.yaml"
    path.write_text("", encoding="utf-8")
    assert UserDictionary.from_file(path).apply("text", "english") == "text"


def test_unsupported_extension(tmp_path):
    path = tmp_path / "dictionary.txt"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        UserDictionary.from_file(path)


def test_cli_merges_files_in_order(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.yaml"
    first.write_text(json.dumps({"english": [{"match": "MLX", "replace": "em el ex"}]}), encoding="utf-8")
    second.write_text("common:\n  - match: em\n    replace: M\n", encoding="utf-8")
    assert load_cli_dictionaries([str(first), str(second)]).apply("MLX", "english") == "M el ex"
    assert load_cli_dictionaries(None) is None
    with pytest.raises(FileNotFoundError):
        load_cli_dictionaries([str(tmp_path / "missing.json")])


@pytest.fixture
def model(no_cached_tokenizer) -> TTSModel:
    mx.random.seed(0)
    config_path = CONFIG_DIR / "english_2m_2026-10.yaml"
    config = load_config(config_path)
    model = TTSModel._assemble(config, 0.7, 1, None, config.default_eos_threshold)
    model.origin = config_path
    return model


def _chunked_text(model, monkeypatch, **kwargs):
    seen = []

    def spy(tokenizer, text, max_tokens, **kw):
        seen.append(text)
        return []  # nothing to generate

    monkeypatch.setattr(tts_module, "split_into_best_sentences", spy)
    assert list(model.generate_audio_stream({}, "Dr. Smith ships MLX.", **kwargs)) == []
    return seen[0]


def test_generation_applies_the_dictionary_before_chunking(model, monkeypatch, tmp_path):
    entries = {
        "english": [{"match": "Dr.", "replace": "Doctor"}],
        "english_2m_2026-10": [{"match": "MLX", "replace": "em el ex"}],
        "french": [{"match": "Smith", "replace": "Smeet"}],
    }
    expected = "Doctor Smith ships em el ex."
    assert _chunked_text(model, monkeypatch, dictionary=UserDictionary.from_dict(entries)) == expected
    path = tmp_path / "dictionary.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    assert _chunked_text(model, monkeypatch, dictionary=path) == expected
    assert _chunked_text(model, monkeypatch) == "Dr. Smith ships MLX."
