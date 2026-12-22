"""Pinyin normalization, Chinese text-to-pinyin conversion, and syllable lookup."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pypinyin import Style, lazy_pinyin


DEFAULT_SYLLABLES_PATH = Path(__file__).resolve().parents[2] / "data" / "zh_syllables.json"

_TONE_STRIP_RE = re.compile(r"[1-5]")
_NON_ALPHA_RE = re.compile(r"[^a-z]")


@dataclass(frozen=True)
class SyllableInfo:
    syllable: str
    initial: str
    final: str

    @property
    def alignment_tokens(self) -> str:
        """Romanized token string for MMS_FA CTC alignment (maps v -> u for ü)."""
        return self.syllable.replace("v", "u")

    @property
    def initial_len(self) -> int:
        return len(self.initial)


class SyllableTable:
    """Lookup table for standard Mandarin toneless syllables."""

    def __init__(self, path: Path | str = DEFAULT_SYLLABLES_PATH) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.entries: dict[str, SyllableInfo] = {}
        for item in data["syllables"]:
            info = SyllableInfo(
                syllable=item["syllable"],
                initial=item["initial"],
                final=item["final"],
            )
            self.entries[info.syllable] = info

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, syllable: str) -> bool:
        return syllable in self.entries

    def get(self, syllable: str) -> SyllableInfo | None:
        return self.entries.get(normalize_pinyin(syllable))

    def all_syllables(self) -> list[SyllableInfo]:
        return list(self.entries.values())


def normalize_pinyin(raw: str) -> str:
    """Normalize a pinyin string to lowercase toneless ASCII (ü/u: -> v)."""
    s = raw.strip().lower()
    s = s.replace("ü", "v").replace("u:", "v")
    s = _TONE_STRIP_RE.sub("", s)
    s = _NON_ALPHA_RE.sub("", s)
    # Standardize j/q/x/y + v -> u (e.g., jv -> ju)
    if len(s) >= 2 and s[0] in ("j", "q", "x", "y") and "v" in s:
        s = s.replace("v", "u")
    return s


def text_to_pinyin_list(text: str) -> list[str]:
    """Convert Chinese text to a list of normalized toneless pinyin syllables."""
    clean_chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    if not clean_chars:
        return []
    raw_list = lazy_pinyin("".join(clean_chars), style=Style.NORMAL, v_to_u=False)
    return [normalize_pinyin(p) for p in raw_list]


def resolve_syllables(
    transcript_zh: str,
    pinyin_override: Iterable[str] | None,
    table: SyllableTable,
) -> list[tuple[str, SyllableInfo | None]]:
    """Return list of (character, SyllableInfo | None) for a transcript."""
    chars = [ch for ch in transcript_zh if "\u4e00" <= ch <= "\u9fff"]
    if pinyin_override:
        pinyins = [normalize_pinyin(p) for p in pinyin_override]
    else:
        pinyins = text_to_pinyin_list("".join(chars))

    if len(chars) != len(pinyins):
        # Fallback: if lengths mismatch (e.g. punctuation or erhua), align to pinyin list
        chars = chars[: len(pinyins)] + [""] * max(0, len(pinyins) - len(chars))

    return [(ch, table.get(py)) for ch, py in zip(chars, pinyins)]
