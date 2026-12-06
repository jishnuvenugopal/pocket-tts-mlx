"""User pronunciation dictionaries: text replacements applied before generation.

From PR #5 by 2b3pro. Only the user dictionary is ported. The PR's built-in rewrites of
decimals and currency are left out: upstream does not make them, and its chunker already
keeps decimal numbers whole.

A dictionary maps section names to entries:

    english:
      - match: MLX
        replace: em el ex
      - match: "Dr\\.?\\s+(\\w+)"
        replace: "Doctor \\1"
        regex: true
    common:
      - match: "&"
        replace: " and "

For a model loaded from config `english_7m_2026-10`, the sections `english` (the language
family, the config name up to its first underscore), `english_7m_2026-10` (the config name)
and `common` apply, in that order. Within a section, entries run in file order and each sees
the result of the ones before.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

COMMON_SECTION = "common"
# Configs whose name does not start with their language.
_FAMILY_ALIASES = {"b6369a24": "english"}
_ENTRY_KEYS = {"match", "replace", "regex", "case_insensitive"}


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


@dataclass(frozen=True)
class DictionaryEntry:
    """One replacement.

    A literal `match` (the default) only matches whole words: it is anchored with `\\b` on each
    side that starts or ends with a letter, digit or underscore, so "API" leaves "RAPIDLY"
    alone and "Mr." still matches before a space. Its `replace` is inserted as is. With
    `regex=True`, `match` is a Python regular expression and `replace` may use group
    references such as `\\1`.
    """

    match: str
    replace: str
    regex: bool = False
    case_insensitive: bool = False

    def compile(self) -> re.Pattern[str]:
        if not self.match:
            raise ValueError("A dictionary entry needs a non-empty 'match'")
        flags = re.IGNORECASE if self.case_insensitive else 0
        if self.regex:
            return re.compile(self.match, flags)
        prefix = r"\b" if _is_word_char(self.match[0]) else ""
        suffix = r"\b" if _is_word_char(self.match[-1]) else ""
        return re.compile(prefix + re.escape(self.match) + suffix, flags)

    def apply(self, text: str) -> str:
        pattern = self.compile()
        if self.regex:
            return pattern.sub(self.replace, text)
        return pattern.sub(lambda _: self.replace, text)


@dataclass
class UserDictionary:
    """Pronunciation overrides, per section (see the module docstring)."""

    entries: dict[str, list[DictionaryEntry]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Fail when the dictionary is loaded rather than halfway through a generation.
        for section, items in self.entries.items():
            for entry in items:
                try:
                    entry.compile()
                    if entry.regex:
                        entry.compile().sub(entry.replace, "")  # bad group references
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex in dictionary section {section!r}: {entry.match!r} ({exc})"
                    ) from exc

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, Iterable[Mapping[str, Any] | DictionaryEntry]]
    ) -> "UserDictionary":
        """Build a dictionary from {section: [{"match": ..., "replace": ...}, ...]}."""
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"A dictionary must map section names to lists of entries; got {type(raw).__name__}"
            )
        entries: dict[str, list[DictionaryEntry]] = {}
        for section, items in raw.items():
            if isinstance(items, (str, Mapping)) or not isinstance(items, Iterable):
                raise ValueError(f"Dictionary section {section!r} must be a list of entries")
            parsed = []
            for item in items:
                if isinstance(item, DictionaryEntry):
                    parsed.append(item)
                    continue
                if not isinstance(item, Mapping) or "match" not in item or "replace" not in item:
                    raise ValueError(
                        f"Dictionary entries in section {section!r} need 'match' and 'replace'; "
                        f"got {item!r}"
                    )
                unknown = set(item) - _ENTRY_KEYS
                if unknown:
                    raise ValueError(
                        f"Unknown keys {sorted(unknown)} in dictionary section {section!r}; "
                        f"allowed: {sorted(_ENTRY_KEYS)}"
                    )
                parsed.append(
                    DictionaryEntry(
                        match=str(item["match"]),
                        replace=str(item["replace"]),
                        regex=bool(item.get("regex", False)),
                        case_insensitive=bool(item.get("case_insensitive", False)),
                    )
                )
            entries[str(section)] = parsed
        return cls(entries=entries)

    @classmethod
    def from_file(cls, path: str | Path) -> "UserDictionary":
        """Load a .json, .yaml or .yml dictionary file (UTF-8)."""
        path = Path(path).expanduser()
        suffix = path.suffix.lower()
        text = path.read_text(encoding="utf-8")
        if suffix == ".json":
            raw = json.loads(text)
        elif suffix in {".yaml", ".yml"}:
            import yaml

            raw = yaml.safe_load(text)
        else:
            raise ValueError(f"Unsupported dictionary file {path}: use .json, .yaml or .yml")
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Dictionary file {path} must contain a mapping of sections to entries")
        return cls.from_dict(raw)

    @classmethod
    def load(cls, source: "UserDictionary | str | Path") -> "UserDictionary":
        """Return `source` if it is a dictionary, else load it from that file."""
        return source if isinstance(source, UserDictionary) else cls.from_file(source)

    def merge(self, other: "UserDictionary") -> "UserDictionary":
        """A new dictionary with the entries of `self`, then those of `other`, per section.

        Entries of `other` run later, so they see (and can override) what `self` produced.
        """
        merged = {section: list(items) for section, items in self.entries.items()}
        for section, items in other.entries.items():
            merged.setdefault(section, []).extend(items)
        return UserDictionary(entries=merged)

    def apply(self, text: str, language: str | None = None) -> str:
        """Apply the sections for `language` (a config name such as `english_2026-10`), then
        `common`. With no language, only `common` applies."""
        for section in sections_for(language):
            for entry in self.entries.get(section, ()):
                text = entry.apply(text)
        return text


def sections_for(language: str | None) -> list[str]:
    """Section names that apply to a config name, in the order they run."""
    sections: list[str] = []
    if language:
        family = _FAMILY_ALIASES.get(language, language.split("_", 1)[0])
        sections.append(family)
        if language != family:
            sections.append(language)
    sections.append(COMMON_SECTION)
    return sections
