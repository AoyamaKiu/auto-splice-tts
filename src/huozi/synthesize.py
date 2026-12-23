"""Movable-type tonal Mandarin TTS synthesizer (籽岷活字印刷合成引擎)."""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pypinyin import Style, pinyin as pypinyin_func

from .en_phonics import english_to_pinyin
from .runtime_utils import (
    DEFAULT_APPROVED_PATH,
    DEFAULT_BLACKLIST_PATH,
    DEFAULT_CUSTOM_TRIMS_PATH,
    _normalize_slice,
    _trim_trailing_tail,
    normalize_phrase_tonal_key,
    normalize_tonal_pinyin,
)
from .syllable_splicer import SyllableSplicer

MODAL_CHAR_RELAX_SYLS = frozenset(
    {"a", "o", "e", "ei", "ao", "en", "ya", "wa", "yo", "la", "na", "ba", "ma", "hai", "he", "huo"}
)


def _fuzzy_base_candidates(py_base: str) -> list[str]:
    """Return Shanghai-accent fuzzy syllable candidates in priority order (R1 -> R2 -> R3)."""
    r1: list[str] = []
    if py_base.startswith(("zh", "ch", "sh")):
        r1.append(py_base[0] + py_base[2:])
    elif py_base.startswith(("z", "c", "s")) and len(py_base) >= 2:
        r1.append(py_base[0] + "h" + py_base[1:])

    def _swap_nasal(s: str) -> str | None:
        if s.endswith("eng"):
            return s[:-1]
        if s.endswith("en"):
            return s + "g"
        if s.endswith("ing"):
            return s[:-1]
        if s.endswith("in"):
            return s + "g"
        return None

    r2: list[str] = []
    n_self = _swap_nasal(py_base)
    if n_self:
        r2.append(n_self)

    r3: list[str] = []
    for cand in r1:
        n_cand = _swap_nasal(cand)
        if n_cand:
            r3.append(n_cand)
    if py_base == "ou":
        r3.append("o")

    seen: set[str] = {py_base}
    out: list[str] = []
    for cand in r1 + r2 + r3:
        if cand and cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out

DEFAULT_INDEX_PATH = Path("output/huozi_bank/tonal_index.json")
DEFAULT_PHRASE_INDEX_PATH = Path("output/huozi_bank/phrase_index.json")

_CN_DIGITS = "零一二三四五六七八九"
_CN_UNITS = ["", "十", "百", "千"]
_CN_BIG_UNITS = ["", "万", "亿"]

_PUNCT_PAUSES_MS = {
    "、": 120.0,
    "，": 220.0,
    ",": 220.0,
    "；": 240.0,
    ";": 240.0,
    "：": 240.0,
    ":": 240.0,
    "。": 380.0,
    ".": 380.0,
    "？": 400.0,
    "?": 400.0,
    "！": 400.0,
    "!": 400.0,
    "\n": 450.0,
}


def _int_to_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_zh(-n)
    if 10 <= n < 20:
        return "十" + (_CN_DIGITS[n % 10] if n % 10 != 0 else "")

    parts: list[str] = []
    big_idx = 0
    while n > 0:
        chunk = n % 10000
        if chunk > 0:
            chunk_str = ""
            zero_pending = False
            for u_idx in range(4):
                d = chunk % 10
                chunk //= 10
                if d == 0:
                    if chunk_str and not zero_pending:
                        zero_pending = True
                else:
                    if zero_pending:
                        chunk_str = "零" + chunk_str
                        zero_pending = False
                    chunk_str = _CN_DIGITS[d] + _CN_UNITS[u_idx] + chunk_str
            parts.append(chunk_str + _CN_BIG_UNITS[big_idx])
        elif parts and not parts[-1].startswith("零"):
            parts.append("零")
        n //= 10000
        big_idx += 1
    return "".join(reversed(parts)).rstrip("零")


def normalize_numbers_zh(text: str) -> str:
    """Convert Arabic numbers (years, decimals, integers) into spoken Chinese."""
    # Year pattern like 2026年 -> 二零二六年
    text = re.sub(
        r"(\d{4})年",
        lambda m: "".join(_CN_DIGITS[int(ch)] for ch in m.group(1)) + "年",
        text,
    )
    # Decimal or integer
    def _num_repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        if "." in raw:
            left, right = raw.split(".", 1)
            left_zh = _int_to_zh(int(left)) if left else "零"
            right_zh = "".join(_CN_DIGITS[int(ch)] for ch in right)
            return f"{left_zh}点{right_zh}"
        return _int_to_zh(int(raw))

    return re.sub(r"\d+(?:\.\d+)?", _num_repl, text)


def _normalize_rms(samples: np.ndarray, target_rms_db: float = -16.0, peak_db: float = -1.0) -> np.ndarray:
    if len(samples) == 0:
        return samples
    out = samples.astype(np.float32, copy=True)
    out -= np.mean(out)
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    out *= (10.0 ** (target_rms_db / 20.0)) / max(rms, 1e-6)
    peak_lim = 10.0 ** (peak_db / 20.0)
    mx = float(np.max(np.abs(out)))
    if mx > peak_lim:
        out *= peak_lim / mx
    return out


def compute_waveform_envelope(audio: np.ndarray, points: int = 100) -> list[float]:
    """Downsample audio waveform into a normalized 0.0~1.0 peak envelope array."""
    if points <= 0:
        return []
    if len(audio) == 0:
        return [0.0] * points
    abs_sig = np.abs(audio.astype(np.float32, copy=False))
    n = len(abs_sig)
    if n < points:
        raw = [float(abs_sig[min(n - 1, int(i * n / points))]) for i in range(points)]
    else:
        edges = np.linspace(0, n, points + 1, dtype=int)
        raw = [
            float(np.max(abs_sig[edges[i] : max(edges[i] + 1, edges[i + 1])]))
            for i in range(points)
        ]
    mx = max(raw) if raw else 0.0
    if mx <= 1e-9:
        return [0.0] * points
    return [round(min(1.0, v / mx), 4) for v in raw]


def encode_audio_bytes(audio: np.ndarray, sr: int, fmt: str = "WAV") -> tuple[bytes, str, str]:
    """Encode float32 mono audio to WAV (PCM_16) or OGG (Vorbis) bytes."""
    norm_fmt = (fmt or "WAV").strip().lower()
    buf = io.BytesIO()
    if norm_fmt == "ogg":
        sf.write(buf, audio, sr, format="OGG", subtype="VORBIS")
        return buf.getvalue(), "audio/ogg", "ogg"
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "audio/wav", "wav"


def _parse_override(overrides: dict[Any, Any], tok_idx: int) -> tuple[int | None, bool]:
    """Return (candidate_idx_override, split_override) for a token index."""
    raw = overrides.get(tok_idx)
    if raw is None:
        raw = overrides.get(str(tok_idx))
    if isinstance(raw, dict):
        c_idx = raw.get("candidate_idx")
        return (int(c_idx) if c_idx is not None else None), bool(raw.get("split", False))
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw, False
    return None, False


_INLINE_PINYIN_RE = re.compile(r"\[([a-zA-ZüÜ:\s]+[1-5]?)\]")


def _normalize_numbers_preserve_inline(text: str) -> str:
    """Normalize Arabic numbers to Chinese while preserving inline [pin1] annotations."""
    parts: list[str] = []
    pos = 0
    for m in _INLINE_PINYIN_RE.finditer(text):
        if m.start() > pos:
            parts.append(normalize_numbers_zh(text[pos : m.start()]))
        parts.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        parts.append(normalize_numbers_zh(text[pos:]))
    return "".join(parts)


def _normalize_pinyin_seq_for_phrase(seq: list[str]) -> tuple[str, str]:
    """Return (tonal_key, base_key) for a sequence of pinyin syllables."""
    raw_tones: list[str] = []
    bases: list[str] = []
    for raw in seq:
        pt, pb = normalize_tonal_pinyin(raw)
        raw_tones.append(pt)
        bases.append(pb)
    return normalize_phrase_tonal_key(raw_tones), "_".join(bases)


def _copy_index_dict(src: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    return {k: [dict(item) for item in v] for k, v in src.items()}


class HuoziSynthesizer:
    """Tonal movable-type Mandarin TTS synthesizer with pure-pinyin phrase matching."""

    def __init__(
        self,
        index_path: Path | str = DEFAULT_INDEX_PATH,
        phrase_index_path: Path | str = DEFAULT_PHRASE_INDEX_PATH,
        blacklist_path: Path | str = DEFAULT_BLACKLIST_PATH,
        approved_path: Path | str = DEFAULT_APPROVED_PATH,
        custom_trims_path: Path | str = DEFAULT_CUSTOM_TRIMS_PATH,
        base_dir: Path | str | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.index_path = Path(index_path)
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else None
        self.pack_dir = self.base_dir
        self.manifest: dict[str, Any] = dict(manifest) if manifest else {}
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.stats = data.get("stats", {})
        self._base_by_char_tone: dict[str, list[dict[str, Any]]] = data.get("by_char_tone", {})
        self._base_by_pinyin_tone: dict[str, list[dict[str, Any]]] = data.get("by_pinyin_tone", {})
        self._base_by_pinyin_base: dict[str, list[dict[str, Any]]] = data.get("by_pinyin_base", {})

        self.by_char_tone: dict[str, list[dict[str, Any]]] = self._base_by_char_tone
        self.by_pinyin_tone: dict[str, list[dict[str, Any]]] = self._base_by_pinyin_tone
        self.by_pinyin_base: dict[str, list[dict[str, Any]]] = self._base_by_pinyin_base

        self.phrase_index_path = Path(phrase_index_path)
        if self.phrase_index_path.exists():
            pdata = json.loads(self.phrase_index_path.read_text(encoding="utf-8"))
            self.phrase_stats = pdata.get("stats", {})
            self._base_phrase_by_tone: dict[str, list[dict[str, Any]]] = pdata.get("by_pinyin_tone", {})
            self._base_phrase_by_base: dict[str, list[dict[str, Any]]] = pdata.get("by_pinyin_base", {})
        else:
            self.phrase_stats = {}
            self._base_phrase_by_tone = {}
            self._base_phrase_by_base = {}

        self.phrase_by_tone: dict[str, list[dict[str, Any]]] = self._base_phrase_by_tone
        self.phrase_by_base: dict[str, list[dict[str, Any]]] = self._base_phrase_by_base

        self.blacklist_path = Path(blacklist_path)
        self.approved_path = Path(approved_path)
        self.custom_trims_path = Path(custom_trims_path)
        self.blacklisted_cids: set[str] = set()
        self.blacklisted_pids: set[str] = set()
        self.approved_cids: set[str] = set()
        self.approved_pids: set[str] = set()
        self.custom_trims: dict[str, dict[str, float]] = {}
        self.user_patch: dict[str, Any] = {}
        self._clip_catalog: dict[str, dict[str, Any]] = {}
        self._base_clip_catalog: dict[str, dict[str, Any]] = {}
        self.reload_feedback()
        self._wav_cache: dict[str, tuple[np.ndarray, int]] = {}
        self.splicer: SyllableSplicer | None = None
        self._build_base_catalog()

    def _get_splicer(self) -> SyllableSplicer:
        if self.splicer is None:
            self.splicer = SyllableSplicer(
                by_pinyin_base=self.by_pinyin_base,
                blacklist_cids=self.blacklisted_cids,
                approved_cids=self.approved_cids,
            )
        else:
            self.splicer.update_feedback(self.blacklisted_cids, self.approved_cids)
        return self.splicer

    def _build_base_catalog(self) -> None:
        cat: dict[str, dict[str, Any]] = {}
        for pool in self._base_by_pinyin_base.values():
            for item in pool:
                cid = item.get("candidate_id")
                if cid and cid not in cat:
                    cat[cid] = {
                        "id": cid,
                        "kind": "char",
                        "raw": item,
                    }
        for pool in self._base_phrase_by_base.values():
            for item in pool:
                pid = item.get("phrase_id")
                if pid and pid not in cat:
                    cat[pid] = {
                        "id": pid,
                        "kind": "phrase",
                        "raw": item,
                    }
        self._base_clip_catalog = cat
        self._clip_catalog = dict(cat)

    def apply_user_patch(self, patch: dict[str, Any] | None, patch_dir: Path | str | None = None) -> None:
        """Apply non-destructive user overlay patch in memory without mutating base indexes."""
        if not patch or (
            not patch.get("trims")
            and not patch.get("overrides")
            and not patch.get("custom_clips")
        ):
            self.by_char_tone = self._base_by_char_tone
            self.by_pinyin_tone = self._base_by_pinyin_tone
            self.by_pinyin_base = self._base_by_pinyin_base
            self.phrase_by_tone = self._base_phrase_by_tone
            self.phrase_by_base = self._base_phrase_by_base
            self._clip_catalog = dict(self._base_clip_catalog)
            self.user_patch = {}
            self.splicer = None
            return

        self.user_patch = dict(patch)
        trims: dict[str, dict[str, Any]] = dict(patch.get("trims") or {})
        overrides: dict[str, dict[str, Any]] = dict(patch.get("overrides") or {})
        custom_clips: list[dict[str, Any]] = list(patch.get("custom_clips") or [])
        pdir = Path(patch_dir).resolve() if patch_dir is not None else (self.base_dir / ".user_patch" if self.base_dir else None)

        by_char_tone: dict[str, list[dict[str, Any]]] = {}
        by_pinyin_tone: dict[str, list[dict[str, Any]]] = {}
        by_pinyin_base: dict[str, list[dict[str, Any]]] = {}
        phrase_by_tone: dict[str, list[dict[str, Any]]] = {}
        phrase_by_base: dict[str, list[dict[str, Any]]] = {}
        new_catalog: dict[str, dict[str, Any]] = {}

        # Rebuild char indexes from unique base clips
        for cid, entry in self._base_clip_catalog.items():
            if entry["kind"] != "char":
                continue
            orig = entry["raw"]
            ov = overrides.get(cid) or {}
            tr = trims.get(cid) or {}
            item = dict(orig)
            if "start_ms" in tr:
                item["start_ms"] = float(tr["start_ms"])
            if "end_ms" in tr:
                item["end_ms"] = float(tr["end_ms"])
            if "start_ms" in tr or "end_ms" in tr:
                item["custom_trimmed"] = True

            pt = orig.get("pinyin_tone", "")
            pb = orig.get("pinyin_base", "")
            if ov.get("pinyin_tone"):
                pt, pb = normalize_tonal_pinyin(str(ov["pinyin_tone"]))
                item["pinyin_tone"] = pt
                item["pinyin_base"] = pb
            boost = float(ov.get("weight_boost", 0.0) or 0.0)
            if boost != 0.0:
                base_rs = float(orig.get("rank_score", orig.get("expressiveness", 0.0)))
                item["rank_score"] = round(base_rs + boost, 4)
                item["score"] = round(float(orig.get("score", 0.0)) + boost * 100.0, 2)
                item["weight_boost"] = boost
            disabled = bool(ov.get("disabled", False))
            item["disabled"] = disabled

            new_catalog[cid] = {
                "id": cid,
                "kind": "char",
                "raw": item,
                "orig": orig,
                "is_custom": False,
                "is_modified": bool(tr or ov),
                "weight_boost": boost,
                "disabled": disabled,
            }
            if disabled:
                continue
            ch = item.get("char", "")
            if ch and pt:
                by_char_tone.setdefault(f"{ch}_{pt}", []).append(item)
            if pt:
                by_pinyin_tone.setdefault(pt, []).append(item)
            if pb:
                by_pinyin_base.setdefault(pb, []).append(item)

        # Rebuild phrase indexes from unique base clips
        for pid, entry in self._base_clip_catalog.items():
            if entry["kind"] != "phrase":
                continue
            orig = entry["raw"]
            ov = overrides.get(pid) or {}
            tr = trims.get(pid) or {}
            item = dict(orig)
            if "start_ms" in tr:
                item["start_ms"] = float(tr["start_ms"])
            if "end_ms" in tr:
                item["end_ms"] = float(tr["end_ms"])
            if "start_ms" in tr or "end_ms" in tr:
                item["custom_trimmed"] = True

            pt_key = orig.get("pinyin_tone", "")
            pb_key = orig.get("pinyin_base", "")
            if ov.get("pinyin_seq"):
                seq = [str(s) for s in ov["pinyin_seq"] if str(s).strip()]
                if seq:
                    pt_key, pb_key = _normalize_pinyin_seq_for_phrase(seq)
                    item["pinyin_tone"] = pt_key
                    item["pinyin_base"] = pb_key
                    item["length"] = len(seq)
            elif ov.get("pinyin_tone"):
                raw_parts = [s for s in re.split(r"[\s_]+", str(ov["pinyin_tone"])) if s]
                if raw_parts:
                    pt_key, pb_key = _normalize_pinyin_seq_for_phrase(raw_parts)
                    item["pinyin_tone"] = pt_key
                    item["pinyin_base"] = pb_key
                    item["length"] = len(raw_parts)

            boost = float(ov.get("weight_boost", 0.0) or 0.0)
            if boost != 0.0:
                base_rs = float(orig.get("rank_score", orig.get("expressiveness", 0.0)))
                item["rank_score"] = round(base_rs + boost, 4)
                item["score"] = round(float(orig.get("score", 0.0)) + boost * 100.0, 2)
                item["weight_boost"] = boost
            disabled = bool(ov.get("disabled", False))
            item["disabled"] = disabled

            new_catalog[pid] = {
                "id": pid,
                "kind": "phrase",
                "raw": item,
                "orig": orig,
                "is_custom": False,
                "is_modified": bool(tr or ov),
                "weight_boost": boost,
                "disabled": disabled,
            }
            if disabled:
                continue
            if pt_key:
                phrase_by_tone.setdefault(pt_key, []).append(item)
            if pb_key:
                phrase_by_base.setdefault(pb_key, []).append(item)

        # Inject custom clips
        for c in custom_clips:
            cid = str(c.get("id") or "")
            if not cid:
                continue
            rel = str(c.get("audio_rel") or "")
            wav_path = str((pdir / rel).resolve()) if (pdir is not None and rel) else rel
            seq = [str(s).strip() for s in (c.get("pinyin_seq") or []) if str(s).strip()]
            if not seq and c.get("pinyin_tone"):
                seq = [s for s in re.split(r"[\s_]+", str(c["pinyin_tone"])) if s]
            if not seq:
                continue
            kind = str(c.get("kind") or ("char" if len(seq) == 1 else "phrase"))
            start_ms = float(c.get("start_ms", 0.0))
            end_ms = float(c.get("end_ms", start_ms))
            boost = float(c.get("weight_boost", 0.25) or 0.0)
            disabled = bool(c.get("disabled", False))
            text = str(c.get("text") or "")

            if kind == "char":
                pt, pb = normalize_tonal_pinyin(seq[0])
                item = {
                    "candidate_id": cid,
                    "wav_path": wav_path,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": round(max(0.0, end_ms - start_ms), 2),
                    "score": round(100.0 + boost * 100.0, 2),
                    "expressiveness": 0.80,
                    "rank_score": round(0.80 + boost, 4),
                    "source_tag": "custom",
                    "char": text,
                    "pinyin_tone": pt,
                    "pinyin_base": pb,
                    "weight_boost": boost,
                    "disabled": disabled,
                    "is_custom": True,
                    "custom_trimmed": True,
                }
                new_catalog[cid] = {
                    "id": cid,
                    "kind": "char",
                    "raw": item,
                    "orig": item,
                    "is_custom": True,
                    "is_modified": True,
                    "weight_boost": boost,
                    "disabled": disabled,
                }
                if not disabled:
                    if text:
                        by_char_tone.setdefault(f"{text}_{pt}", []).append(item)
                    by_pinyin_tone.setdefault(pt, []).append(item)
                    by_pinyin_base.setdefault(pb, []).append(item)
            else:
                pt_key, pb_key = _normalize_pinyin_seq_for_phrase(seq)
                item = {
                    "phrase_id": cid,
                    "length": len(seq),
                    "wav_path": wav_path,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "last_fin_start_ms": max(start_ms, end_ms - 80.0),
                    "prev_end_ms": start_ms,
                    "next_start_ms": end_ms,
                    "source_zh": text,
                    "pinyin_tone": pt_key,
                    "pinyin_base": pb_key,
                    "expressiveness": 0.90,
                    "rank_score": round(0.90 + boost, 4),
                    "score": round(120.0 + boost * 100.0, 2),
                    "source_tag": "custom",
                    "weight_boost": boost,
                    "disabled": disabled,
                    "is_custom": True,
                    "custom_trimmed": True,
                }
                new_catalog[cid] = {
                    "id": cid,
                    "kind": "phrase",
                    "raw": item,
                    "orig": item,
                    "is_custom": True,
                    "is_modified": True,
                    "weight_boost": boost,
                    "disabled": disabled,
                }
                if not disabled:
                    phrase_by_tone.setdefault(pt_key, []).append(item)
                    phrase_by_base.setdefault(pb_key, []).append(item)

        self.by_char_tone = by_char_tone
        self.by_pinyin_tone = by_pinyin_tone
        self.by_pinyin_base = by_pinyin_base
        self.phrase_by_tone = phrase_by_tone
        self.phrase_by_base = phrase_by_base
        self._clip_catalog = new_catalog
        self.splicer = None

    def _format_catalog_item(self, entry: dict[str, Any]) -> dict[str, Any]:
        raw = entry["raw"]
        orig = entry.get("orig") or raw
        kind = entry["kind"]
        if kind == "char":
            text = str(raw.get("char") or "")
            pt = str(raw.get("pinyin_tone") or "")
            orig_pt = str(orig.get("pinyin_tone") or pt)
            p_seq = [pt] if pt else []
            orig_seq = [orig_pt] if orig_pt else []
        else:
            text = str(raw.get("source_zh") or "")
            pt = str(raw.get("pinyin_tone") or "")
            orig_pt = str(orig.get("pinyin_tone") or pt)
            p_seq = [s for s in pt.split("_") if s]
            orig_seq = [s for s in orig_pt.split("_") if s]
        start_ms = round(float(raw.get("start_ms", 0.0)), 2)
        end_ms = round(float(raw.get("end_ms", start_ms)), 2)
        orig_start_ms = round(float(orig.get("start_ms", start_ms)), 2)
        orig_end_ms = round(float(orig.get("end_ms", end_ms)), 2)
        return {
            "id": entry["id"],
            "kind": kind,
            "text": text,
            "pinyin_tone": pt,
            "pinyin_seq": p_seq,
            "orig_pinyin_tone": orig_pt,
            "orig_pinyin_seq": orig_seq,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "orig_start_ms": orig_start_ms,
            "orig_end_ms": orig_end_ms,
            "duration_ms": round(max(0.0, end_ms - start_ms), 2),
            "source_tag": str(raw.get("source_tag") or ""),
            "weight_boost": round(float(entry.get("weight_boost", raw.get("weight_boost", 0.0)) or 0.0), 4),
            "disabled": bool(entry.get("disabled", raw.get("disabled", False))),
            "is_custom": bool(entry.get("is_custom", raw.get("is_custom", False))),
            "is_modified": bool(entry.get("is_modified", False)),
        }

    def get_clip_entry(self, clip_id: str) -> dict[str, Any]:
        entry = self._clip_catalog.get(clip_id)
        if entry is None:
            raise KeyError(f"Clip not found: {clip_id}")
        return entry

    def get_clip_info(self, clip_id: str) -> dict[str, Any]:
        return self._format_catalog_item(self.get_clip_entry(clip_id))

    def list_clips(
        self,
        q: str = "",
        kind: str = "all",
        modified_only: bool = False,
        syllable: str = "",
        limit: int = 60,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        tokens = [t for t in (q or "").strip().lower().split() if t]
        syl_filter = (syllable or "").strip().lower()
        results: list[dict[str, Any]] = []
        for entry in self._clip_catalog.values():
            if kind in ("char", "phrase") and entry["kind"] != kind:
                continue
            is_mod = bool(entry.get("is_modified", False))
            if modified_only and not is_mod:
                continue
            raw = entry["raw"]
            pt = str(raw.get("pinyin_tone") or "").lower()
            pb = str(raw.get("pinyin_base") or "").lower()
            if syl_filter:
                if entry["kind"] == "char":
                    if syl_filter != pb and syl_filter != pt:
                        continue
                else:
                    parts_base = pb.split("_") if pb else []
                    parts_tone = pt.split("_") if pt else []
                    if syl_filter not in parts_base and syl_filter not in parts_tone:
                        continue
            if tokens:
                cid = entry["id"].lower()
                text = str(raw.get("char") if entry["kind"] == "char" else raw.get("source_zh") or "").lower()
                src_tag = str(raw.get("source_tag") or "").lower()
                wav_p = str(raw.get("wav_path") or "").lower()
                haystack = f"{cid} {text} {pt} {pb} {src_tag} {wav_p}"
                if not all((t in haystack or t.replace(" ", "_") in haystack) for t in tokens):
                    continue
            results.append(self._format_catalog_item(entry))
        results.sort(key=lambda x: (0 if x["is_custom"] else (1 if x["is_modified"] else 2), x["kind"], x["id"]))
        total = len(results)
        sliced = results[max(0, offset) : max(0, offset) + max(1, min(500, limit))]
        return total, sliced

    def list_clip_groups(self, kind: str = "all", group_by: str = "base") -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for entry in self._clip_catalog.values():
            if kind in ("char", "phrase") and entry["kind"] != kind:
                continue
            raw = entry["raw"]
            if group_by == "tone":
                raw_key = str(raw.get("pinyin_tone") or "").lower()
            else:
                raw_key = str(raw.get("pinyin_base") or "").lower()
            key = raw_key.split("_")[0] if entry["kind"] == "phrase" and "_" in raw_key else raw_key
            if not key:
                continue
            b = buckets.get(key)
            if b is None:
                letter = key[0].upper() if key[0].isalpha() else "#"
                b = {"key": key, "letter": letter, "total": 0, "modified": 0}
                buckets[key] = b
            b["total"] += 1
            if entry.get("is_modified", False):
                b["modified"] += 1
        return sorted(buckets.values(), key=lambda x: x["key"])

    def pick_random_clip(
        self,
        kind: str = "all",
        modified_only: bool = False,
        syllable: str = "",
        q: str = "",
        exclude_ids: set[str] | None = None,
    ) -> dict[str, Any] | None:
        _, all_items = self.list_clips(
            q=q, kind=kind, modified_only=modified_only, syllable=syllable, limit=500, offset=0
        )
        if not all_items:
            return None
        excl = exclude_ids or set()
        pool = [it for it in all_items if it["id"] not in excl] or all_items
        return random.choice(pool)

    @classmethod
    def from_voicepack(cls, pack_dir: Path | str) -> "HuoziSynthesizer":
        """Load a synthesizer from a standard voicepack directory (with optional .user_patch/)."""
        pdir = Path(pack_dir).resolve()
        index_path = pdir / "tonal_index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing tonal_index.json in voicepack: {pdir}")
        phrase_index_path = pdir / "phrase_index.json"
        manifest_path = pdir / "manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        synth = cls(
            index_path=index_path,
            phrase_index_path=phrase_index_path,
            blacklist_path=pdir / "blacklist.json",
            approved_path=pdir / "approved.json",
            custom_trims_path=pdir / "custom_trims.json",
            base_dir=pdir,
            manifest=manifest,
        )
        patch_dir = pdir / ".user_patch"
        patch_file = patch_dir / "patch.json"
        if patch_file.exists():
            try:
                patch_data = json.loads(patch_file.read_text(encoding="utf-8"))
                synth.apply_user_patch(patch_data, patch_dir=patch_dir)
            except Exception:
                pass
        return synth

    def reload_feedback(self) -> None:
        if self.blacklist_path.exists():
            bl = json.loads(self.blacklist_path.read_text(encoding="utf-8"))
            self.blacklisted_cids = set(bl.get("candidate_ids", []))
            self.blacklisted_pids = set(bl.get("phrase_ids", []))
        else:
            self.blacklisted_cids = set()
            self.blacklisted_pids = set()

        if self.approved_path.exists():
            ap = json.loads(self.approved_path.read_text(encoding="utf-8"))
            self.approved_cids = set(ap.get("candidate_ids", []))
            self.approved_pids = set(ap.get("phrase_ids", []))
        else:
            self.approved_cids = set()
            self.approved_pids = set()

        if self.custom_trims_path.exists():
            self.custom_trims = json.loads(self.custom_trims_path.read_text(encoding="utf-8"))
        else:
            self.custom_trims = {}

    def reload_blacklist(self) -> None:
        self.reload_feedback()

    def add_to_blacklist(self, item_id: str, is_phrase: bool = False) -> dict[str, Any]:
        self.reload_blacklist()
        if is_phrase:
            self.blacklisted_pids.add(item_id)
        else:
            self.blacklisted_cids.add(item_id)
        self.blacklist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "candidate_ids": sorted(self.blacklisted_cids),
            "phrase_ids": sorted(self.blacklisted_pids),
        }
        self.blacklist_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    def _resolve_audio_path(self, wav_path: str) -> str:
        p = Path(wav_path)
        if not p.is_absolute() and self.base_dir is not None:
            return str((self.base_dir / p).resolve())
        return wav_path

    def _load_wav(self, wav_path: str) -> tuple[np.ndarray, int]:
        resolved = self._resolve_audio_path(wav_path)
        if resolved not in self._wav_cache:
            audio, sr = sf.read(resolved, dtype="float32", always_2d=True)
            self._wav_cache[resolved] = (audio.mean(axis=1), sr)
        return self._wav_cache[resolved]

    def _slice_item_audio(self, item: dict[str, Any], is_phrase: bool = False) -> tuple[np.ndarray, int]:
        mono, sr = self._load_wav(item["wav_path"])
        if "start_ms" not in item or "end_ms" not in item:
            return _normalize_rms(mono), sr

        total_ms = len(mono) / sr * 1000.0
        item_id = item.get("phrase_id") if is_phrase else item.get("candidate_id")
        if item_id and item_id in self.custom_trims:
            slice_start_ms = max(0.0, float(self.custom_trims[item_id]["start_ms"]))
            slice_end_ms = min(total_ms, float(self.custom_trims[item_id]["end_ms"]))
        elif is_phrase:
            start_ms = float(item["start_ms"])
            end_ms = float(item["end_ms"])
            prev_end = float(item.get("prev_end_ms", 0.0))
            next_start = float(item.get("next_start_ms", total_ms))
            last_fin_start = float(item.get("last_fin_start_ms", max(start_ms, end_ms - 80.0)))
            left_bound = prev_end + 5.0 if prev_end > 0 else 0.0
            right_bound = next_start - 5.0 if next_start < total_ms else total_ms
            slice_start_ms = max(0.0, min(start_ms, max(start_ms - 25.0, left_bound)))
            raw_end_ms = min(total_ms, max(end_ms, min(end_ms + 25.0, right_bound)))
            slice_end_ms, _ = _trim_trailing_tail(
                mono,
                sr,
                slice_start_ms=slice_start_ms,
                slice_end_ms=raw_end_ms,
                fin_start_ms=last_fin_start,
                fin_end_ms=min(end_ms, raw_end_ms),
            )
        else:
            slice_start_ms = max(0.0, float(item["start_ms"]))
            slice_end_ms = min(total_ms, float(item["end_ms"]))

        s_idx = int(round(slice_start_ms / 1000.0 * sr))
        e_idx = int(round(slice_end_ms / 1000.0 * sr))
        if e_idx <= s_idx:
            return np.zeros(int(0.05 * sr), dtype=np.float32), sr
        norm_wav, _, _ = _normalize_slice(mono[s_idx:e_idx], sr)
        return norm_wav, sr

    def _slice_item_raw(self, item: dict[str, Any], is_phrase: bool = False) -> tuple[np.ndarray, int]:
        """Slice raw mono audio for DSP splicing without edge fade attenuation."""
        mono, sr = self._load_wav(item["wav_path"])
        if "start_ms" not in item or "end_ms" not in item:
            return mono.astype(np.float32, copy=False), sr
        total_ms = len(mono) / sr * 1000.0
        item_id = item.get("phrase_id") if is_phrase else item.get("candidate_id")
        if item_id and item_id in self.custom_trims:
            slice_start_ms = max(0.0, float(self.custom_trims[item_id]["start_ms"]))
            slice_end_ms = min(total_ms, float(self.custom_trims[item_id]["end_ms"]))
        else:
            slice_start_ms = max(0.0, float(item["start_ms"]))
            slice_end_ms = min(total_ms, float(item["end_ms"]))
        s_idx = int(round(slice_start_ms / 1000.0 * sr))
        e_idx = int(round(slice_end_ms / 1000.0 * sr))
        if e_idx <= s_idx:
            return np.zeros(int(0.05 * sr), dtype=np.float32), sr
        return mono[s_idx:e_idx].astype(np.float32, copy=False), sr

    def _pick_candidate_with_meta(
        self,
        pool: list[dict[str, Any]],
        rng: random.Random,
        randomize: bool,
        last_cid: str | None,
        style: str = "expressive",
        override_idx: int | None = None,
        is_phrase: bool = False,
    ) -> tuple[dict[str, Any], int, int]:
        app_set = self.approved_pids if is_phrase else self.approved_cids
        id_key = "phrase_id" if is_phrase else "candidate_id"
        if style == "expressive":
            ordered = sorted(
                pool,
                key=lambda x: (
                    1 if x.get(id_key) in app_set else 0,
                    x.get("rank_score", x.get("expressiveness", 0.0)),
                    x["score"],
                ),
                reverse=True,
            )[:5]
        else:
            ordered = sorted(
                pool,
                key=lambda x: (1 if x.get(id_key) in app_set else 0, x["score"]),
                reverse=True,
            )[:5]
        cand_count = len(ordered)
        if override_idx is not None:
            idx = override_idx % cand_count
            return ordered[idx], idx, cand_count
        if not randomize or cand_count == 1:
            return ordered[0], 0, cand_count
        eligible = ordered
        if is_phrase:
            app_choices = [c for c in ordered if c.get(id_key) in app_set]
            if app_choices:
                eligible = app_choices
            else:
                su_choices = [c for c in ordered if c.get("source_tag") in ("su_meme", "modal_particle")]
                if su_choices:
                    eligible = su_choices
        choices = [c for c in eligible if c.get(id_key) != last_cid] or eligible
        chosen = rng.choice(choices)
        chosen_id = chosen.get(id_key)
        idx = next((i for i, item in enumerate(ordered) if item.get(id_key) == chosen_id), 0)
        return chosen, idx, cand_count

    def _pick_candidate(
        self,
        pool: list[dict[str, Any]],
        rng: random.Random,
        randomize: bool,
        last_cid: str | None,
        style: str = "expressive",
        override_idx: int | None = None,
        is_phrase: bool = False,
    ) -> dict[str, Any]:
        chosen, _, _ = self._pick_candidate_with_meta(
            pool, rng, randomize, last_cid, style, override_idx, is_phrase=is_phrase
        )
        return chosen

    def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        gap_ms: float = 15.0,
        crossfade_ms: float = 12.0,
        prefer_char: bool = False,
        randomize: bool = True,
        seed: int | None = 42,
        style: str = "expressive",
        phrase_mode: str = "tonal",
        overrides: dict[int | str, int | dict[str, Any]] | None = None,
        fuzzy: bool = True,
        splice: bool = True,
    ) -> tuple[np.ndarray, int, list[dict[str, Any]], dict[str, Any]]:
        self.reload_blacklist()
        norm_text = _normalize_numbers_preserve_inline(text)
        rng = random.Random(seed)
        speed_scale = 1.0 / max(0.25, speed)
        ov_map: dict[Any, Any] = overrides or {}

        # Tokenize into speech runs (Chinese + English Phonics + inline [pin1]) and punctuation pauses
        # Speech item tuple: (display_char, py_tone, py_base, source_en, forced_single, forced_has_tone)
        tokens: list[tuple[str, Any]] = []
        run_items: list[tuple[str, str, str, str, bool, bool]] = []
        zh_buf: list[str] = []

        def _flush_zh() -> None:
            if not zh_buf:
                return
            zh_str = "".join(zh_buf)
            py_list = pypinyin_func(
                zh_str,
                style=Style.TONE3,
                neutral_tone_with_five=True,
                v_to_u=False,
                heteronym=False,
            )
            for ch_item, py_arr in zip(zh_str, py_list):
                pt, pb = normalize_tonal_pinyin(py_arr[0])
                run_items.append((ch_item, pt, pb, "", False, False))
            zh_buf.clear()

        i_txt = 0
        n_txt = len(norm_text)
        while i_txt < n_txt:
            ch = norm_text[i_txt]
            if ch == "[":
                m_pin = _INLINE_PINYIN_RE.match(norm_text, i_txt)
                if m_pin:
                    raw_pin = m_pin.group(1).strip()
                    has_tone = bool(re.search(r"[1-5]$", raw_pin))
                    pt, pb = normalize_tonal_pinyin(raw_pin)
                    if pb:
                        attached_char = ""
                        if zh_buf:
                            attached_char = zh_buf.pop()
                        _flush_zh()
                        display = attached_char if attached_char else (pt if has_tone else pb)
                        run_items.append((display, pt, pb, "", True, has_tone))
                        i_txt = m_pin.end()
                        continue
            if ch in ("/", "|"):
                _flush_zh()
                if run_items:
                    tokens.append(("speech", run_items))
                    run_items = []
                i_txt += 1
            elif "\u4e00" <= ch <= "\u9fff":
                zh_buf.append(ch)
                i_txt += 1
            elif ch.isascii() and ch.isalpha():
                _flush_zh()
                j_txt = i_txt
                while j_txt < n_txt and norm_text[j_txt].isascii() and norm_text[j_txt].isalpha():
                    j_txt += 1
                en_word = norm_text[i_txt:j_txt]
                for syl_tone in english_to_pinyin(en_word):
                    pt, pb = normalize_tonal_pinyin(syl_tone)
                    run_items.append((pt, pt, pb, en_word, False, False))
                i_txt = j_txt
            else:
                _flush_zh()
                if ch in _PUNCT_PAUSES_MS:
                    if run_items:
                        tokens.append(("speech", run_items))
                        run_items = []
                    tokens.append(("pause", ch))
                i_txt += 1
        _flush_zh()
        if run_items:
            tokens.append(("speech", run_items))

        trace: list[dict[str, Any]] = []
        segments: list[tuple[str, Any]] = []
        last_cid: str | None = None
        counts = {
            "phrase_tonal": 0,
            "phrase_toneless": 0,
            "exact_char": 0,
            "exact_tone": 0,
            "fallback_base": 0,
            "fallback_splice": 0,
            "fallback_fuzzy": 0,
            "missing": 0,
        }
        target_sr = 44100
        total_input_chars = 0
        hit_input_chars = 0

        for kind, val in tokens:
            if kind == "pause":
                segments.append(("silence", _PUNCT_PAUSES_MS[val] * speed_scale))
                continue

            speech_items: list[tuple[str, str, str, str, bool, bool]] = val
            n = len(speech_items)
            pos = 0

            while pos < n:
                tok_idx = len(trace)
                ov_idx, ov_split = _parse_override(ov_map, tok_idx)
                matched_phrase = False

                if phrase_mode in ("tonal", "toneless") and not ov_split and not speech_items[pos][4]:
                    for L in (4, 3, 2):
                        if pos + L > n:
                            continue
                        if any(speech_items[k][4] for k in range(pos, pos + L)):
                            continue
                        if phrase_mode == "tonal":
                            raw_tones = [speech_items[k][1] for k in range(pos, pos + L)]
                            key = normalize_phrase_tonal_key(raw_tones)
                            raw_pool = self.phrase_by_tone.get(key, [])
                            if not raw_pool:
                                exact_key = "_".join(raw_tones)
                                if exact_key != key:
                                    raw_pool = self.phrase_by_tone.get(exact_key, [])
                            match_tag = "phrase_tonal"
                        else:
                            key = "_".join(speech_items[k][2] for k in range(pos, pos + L))
                            raw_pool = self.phrase_by_base.get(key, [])
                            match_tag = "phrase_toneless"

                        pool = [p for p in raw_pool if p["phrase_id"] not in self.blacklisted_pids]
                        if not pool:
                            continue

                        chosen_p, cand_idx, cand_count = self._pick_candidate_with_meta(
                            pool, rng, randomize, last_cid, style, ov_idx, is_phrase=True
                        )
                        last_cid = chosen_p["phrase_id"]
                        norm_wav, sr = self._slice_item_audio(chosen_p, is_phrase=True)
                        target_sr = sr
                        segments.append(("audio", norm_wav))
                        counts[match_tag] += 1
                        total_input_chars += L
                        hit_input_chars += L
                        en_sources = [speech_items[k][3] for k in range(pos, pos + L) if speech_items[k][3]]
                        trace.append(
                            {
                                "token_idx": tok_idx,
                                "char": "".join(speech_items[k][0] for k in range(pos, pos + L)),
                                "pinyin_tone": key,
                                "match": match_tag,
                                "clip_id": chosen_p["phrase_id"],
                                "candidate_id": chosen_p["phrase_id"],
                                "source_zh": chosen_p.get("source_zh", ""),
                                "source_en": en_sources[0] if en_sources else "",
                                "start_ms": round(float(chosen_p.get("start_ms", 0.0)), 2),
                                "end_ms": round(float(chosen_p.get("end_ms", 0.0)), 2),
                                "duration_ms": round(len(norm_wav) / sr * 1000.0, 2),
                                "expressiveness": chosen_p.get("expressiveness", 0.0),
                                "pool_size": cand_count,
                                "candidate_count": cand_count,
                                "candidate_idx": cand_idx,
                                "is_phrase": True,
                            }
                        )
                        pos += L
                        matched_phrase = True
                        break

                if matched_phrase:
                    continue

                ch, py_tone, py_base, src_en, forced_single, forced_has_tone = speech_items[pos]
                total_input_chars += 1
                match_level = "missing"
                pool: list[dict[str, Any]] = []
                fuzzy_note = ""

                if py_base in MODAL_CHAR_RELAX_SYLS and not src_en and not forced_single:
                    p_modal = [
                        c
                        for c in self.by_pinyin_base.get(py_base, [])
                        if c["candidate_id"] not in self.blacklisted_cids
                        and (
                            c["candidate_id"] in self.approved_cids
                            or c.get("source_tag") in ("modal_particle", "su_meme")
                        )
                    ]
                    if p_modal:
                        pool = p_modal
                        if any(c.get("char") == ch and c.get("pinyin_tone") == py_tone for c in p_modal):
                            match_level = "exact_char"
                        elif any(c.get("pinyin_tone") == py_tone for c in p_modal):
                            match_level = "exact_tone"
                        else:
                            match_level = "fallback_base"

                if not pool and prefer_char and not src_en and (not forced_single or forced_has_tone):
                    p_char = [c for c in self.by_char_tone.get(f"{ch}_{py_tone}", []) if c["candidate_id"] not in self.blacklisted_cids]
                    if p_char:
                        pool = p_char
                        match_level = "exact_char"

                if not pool and (not forced_single or forced_has_tone):
                    p_tone = [c for c in self.by_pinyin_tone.get(py_tone, []) if c["candidate_id"] not in self.blacklisted_cids]
                    if p_tone:
                        pool = p_tone
                        match_level = "exact_tone"

                if not pool:
                    p_base = [c for c in self.by_pinyin_base.get(py_base, []) if c["candidate_id"] not in self.blacklisted_cids]
                    if p_base:
                        pool = p_base
                        match_level = "fallback_base"

                display_py = py_tone if (not forced_single or forced_has_tone) else py_base

                if not pool and splice:
                    want_tone = (
                        py_tone[-1]
                        if (not forced_single or forced_has_tone) and py_tone and py_tone[-1].isdigit()
                        else None
                    )
                    spliced = self._get_splicer().splice(
                        py_base=py_base,
                        load_clip_audio=lambda it: self._slice_item_raw(it, is_phrase=False),
                        target_tone=want_tone,
                        override_idx=ov_idx,
                    )
                    if spliced is not None:
                        sp_wav, sr, sp_meta = spliced
                        target_sr = sr
                        last_cid = sp_meta["init_clip_id"]
                        segments.append(("audio", sp_wav))
                        counts["fallback_splice"] += 1
                        hit_input_chars += 1
                        trace.append(
                            {
                                "token_idx": tok_idx,
                                "char": ch,
                                "pinyin_tone": display_py,
                                "match": "fallback_splice",
                                "clip_id": sp_meta["init_clip_id"],
                                "candidate_id": sp_meta["init_clip_id"],
                                "final_clip_id": sp_meta["final_clip_id"],
                                "splice_note": sp_meta["splice_note"],
                                "source_zh": sp_meta["splice_note"],
                                "source_en": src_en,
                                "start_ms": 0.0,
                                "end_ms": sp_meta["duration_ms"],
                                "duration_ms": sp_meta["duration_ms"],
                                "expressiveness": sp_meta["expressiveness"],
                                "pool_size": sp_meta["candidate_count"],
                                "candidate_count": sp_meta["candidate_count"],
                                "candidate_idx": sp_meta["candidate_idx"],
                                "is_phrase": False,
                                "fuzzy_note": "",
                                "forced": forced_single,
                            }
                        )
                        pos += 1
                        continue

                if not pool and fuzzy:
                    for alt_base in _fuzzy_base_candidates(py_base):
                        p_fuzzy = [
                            c
                            for c in self.by_pinyin_base.get(alt_base, [])
                            if c["candidate_id"] not in self.blacklisted_cids
                        ]
                        if p_fuzzy:
                            pool = p_fuzzy
                            match_level = "fallback_fuzzy"
                            fuzzy_note = f"{py_base}→{alt_base}"
                            break

                counts[match_level] += 1
                if not pool:
                    trace.append(
                        {
                            "token_idx": tok_idx,
                            "char": ch,
                            "pinyin_tone": display_py,
                            "match": "missing",
                            "clip_id": None,
                            "candidate_id": None,
                            "source_zh": "",
                            "source_en": src_en,
                            "start_ms": 0.0,
                            "end_ms": 0.0,
                            "duration_ms": 0.0,
                            "expressiveness": 0.0,
                            "pool_size": 0,
                            "candidate_count": 0,
                            "candidate_idx": 0,
                            "is_phrase": False,
                            "forced": forced_single,
                        }
                    )
                    pos += 1
                    continue

                chosen, cand_idx, cand_count = self._pick_candidate_with_meta(
                    pool, rng, randomize, last_cid, style, ov_idx, is_phrase=False
                )
                last_cid = chosen["candidate_id"]
                norm_wav, sr = self._slice_item_audio(chosen, is_phrase=False)
                target_sr = sr
                segments.append(("audio", norm_wav))
                hit_input_chars += 1
                trace.append(
                    {
                        "token_idx": tok_idx,
                        "char": ch,
                        "pinyin_tone": display_py,
                        "match": match_level,
                        "clip_id": chosen["candidate_id"],
                        "candidate_id": chosen["candidate_id"],
                        "source_zh": chosen.get("char", ""),
                        "source_en": src_en,
                        "start_ms": round(float(chosen.get("start_ms", 0.0)), 2),
                        "end_ms": round(float(chosen.get("end_ms", 0.0)), 2),
                        "duration_ms": round(len(norm_wav) / sr * 1000.0, 2),
                        "expressiveness": chosen.get("expressiveness", 0.0),
                        "pool_size": cand_count,
                        "candidate_count": cand_count,
                        "candidate_idx": cand_idx,
                        "is_phrase": False,
                        "fuzzy_note": fuzzy_note,
                        "forced": forced_single,
                    }
                )
                pos += 1

        # Assemble audio with gap_ms and crossfade_ms
        eff_gap_ms = max(0.0, gap_ms * speed_scale)
        cf_samples = int(round(max(0.0, crossfade_ms) / 1000.0 * target_sr))
        out_buf: np.ndarray | None = None
        pending_silence_ms = 0.0

        for seg_type, payload in segments:
            if seg_type == "silence":
                pending_silence_ms += float(payload)
                continue

            chunk: np.ndarray = payload
            if out_buf is None:
                out_buf = chunk.copy()
                pending_silence_ms = 0.0
                continue

            total_gap_ms = pending_silence_ms + eff_gap_ms
            pending_silence_ms = 0.0

            if total_gap_ms > 0.0 or cf_samples <= 1:
                gap_samples = int(round(total_gap_ms / 1000.0 * target_sr))
                out_buf = np.concatenate([out_buf, np.zeros(gap_samples, dtype=np.float32), chunk])
            else:
                ov = min(cf_samples, len(out_buf) // 2, len(chunk) // 2)
                if ov > 1:
                    t = np.linspace(0.0, np.pi / 2.0, ov, dtype=np.float32)
                    fade_out = np.cos(t)
                    fade_in = np.sin(t)
                    blended = out_buf[-ov:] * fade_out + chunk[:ov] * fade_in
                    out_buf = np.concatenate([out_buf[:-ov], blended, chunk[ov:]])
                else:
                    out_buf = np.concatenate([out_buf, chunk])

        if out_buf is None:
            out_buf = np.zeros(int(0.1 * target_sr), dtype=np.float32)

        out_buf = _normalize_rms(out_buf, target_rms_db=-16.0, peak_db=-1.0)
        expr_vals = [t["expressiveness"] for t in trace if t.get("candidate_id")]
        avg_expr = round(float(np.mean(expr_vals)) if expr_vals else 0.0, 4)
        summary = {
            "total_chars": total_input_chars,
            "hit_chars": hit_input_chars,
            "hit_rate_percent": round(hit_input_chars / max(1, total_input_chars) * 100.0, 2),
            "counts": counts,
            "duration_ms": round(len(out_buf) / target_sr * 1000.0, 2),
            "sample_rate": target_sr,
            "style": style,
            "phrase_mode": phrase_mode,
            "avg_expressiveness": avg_expr,
            "waveform": compute_waveform_envelope(out_buf, points=100),
        }
        return out_buf, target_sr, trace, summary

    def synthesize_to_bytes(
        self,
        text: str,
        audio_format: str = "WAV",
        **kwargs: Any,
    ) -> tuple[bytes, list[dict[str, Any]], dict[str, Any]]:
        audio, sr, trace, summary = self.synthesize(text, **kwargs)
        raw_bytes, _, _ = encode_audio_bytes(audio, sr, fmt=audio_format)
        return raw_bytes, trace, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Mandarin speech with ZiMin Huozi TTS.")
    parser.add_argument("text", nargs="?", default="", help="Chinese text to synthesize.")
    parser.add_argument("--file", type=Path, default=None, help="Optional input text file.")
    parser.add_argument("-o", "--out", type=Path, default=Path("output/huozi_out/out.wav"), help="Output WAV path.")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH, help="Path to tonal_index.json.")
    parser.add_argument("--phrase-index", type=Path, default=DEFAULT_PHRASE_INDEX_PATH, help="Path to phrase_index.json.")
    parser.add_argument("--blacklist", type=Path, default=DEFAULT_BLACKLIST_PATH, help="Path to blacklist.json.")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech pacing multiplier.")
    parser.add_argument("--gap-ms", type=float, default=15.0, help="Inter-character silence gap in ms.")
    parser.add_argument("--crossfade-ms", type=float, default=12.0, help="Crossfade overlap in ms when gap=0.")
    parser.add_argument("--prefer-char", action="store_true", default=True, help="Prefer exact character+tone match.")
    parser.add_argument("--no-prefer-char", dest="prefer_char", action="store_false", help="Disable char+tone preference.")
    parser.add_argument("--style", choices=["expressive", "balanced"], default="expressive", help="Selection style.")
    parser.add_argument("--phrase-mode", choices=["tonal", "toneless", "off"], default="tonal", help="Pure-pinyin phrase matching mode.")
    parser.add_argument("--no-random", action="store_true", help="Always pick Top-1 candidate instead of Top-5 rotation.")
    parser.add_argument("--no-splice", dest="splice", action="store_false", default=True, help="Disable pure-DSP initial+final syllable splicing.")
    parser.add_argument("--no-fuzzy", dest="fuzzy", action="store_false", default=True, help="Disable Shanghai-accent fuzzy fallback.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Top-5 rotation.")
    args = parser.parse_args()

    text = args.file.read_text(encoding="utf-8") if args.file else args.text
    if not text.strip():
        raise SystemExit("Error: provide text argument or --file.")

    synth = HuoziSynthesizer(args.index, args.phrase_index, args.blacklist)
    audio, sr, trace, summary = synth.synthesize(
        text=text,
        speed=args.speed,
        gap_ms=args.gap_ms,
        crossfade_ms=args.crossfade_ms,
        prefer_char=args.prefer_char,
        randomize=not args.no_random,
        seed=args.seed,
        style=args.style,
        phrase_mode=args.phrase_mode,
        fuzzy=args.fuzzy,
        splice=args.splice,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), audio, sr, subtype="PCM_16")

    print("=== 逐字/词组命中明细 ===")
    for item in trace:
        tag = item["match"]
        cid = item["candidate_id"] or "-"
        expr = item.get("expressiveness", 0.0)
        src_info = f" | 原声出处={item['source_zh']}" if item.get("is_phrase") else ""
        en_info = f" | EN={item['source_en']}" if item.get("source_en") else ""
        sp_info = f" | 拼装:{item['splice_note']}" if item.get("splice_note") else ""
        fz_info = f" | 模糊:{item['fuzzy_note']}" if item.get("fuzzy_note") else ""
        print(f"  {item['char']} ({item['pinyin_tone']}) -> [{tag}] {cid} ({item['duration_ms']}ms, expr={expr}){src_info}{en_info}{sp_info}{fz_info}")

    print(
        f"\nSaved: {args.out} | Style: {summary['style']} | PhraseMode: {summary['phrase_mode']} | "
        f"Duration: {summary['duration_ms']}ms | AvgExpr: {summary['avg_expressiveness']} | "
        f"Hit: {summary['hit_chars']}/{summary['total_chars']} ({summary['hit_rate_percent']}%) | "
        f"Breakdown: {summary['counts']}"
    )


if __name__ == "__main__":
    main()
