"""Pure-runtime helpers (stdlib + numpy only) with zero torch/aligner dependencies."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

DEFAULT_BLACKLIST_PATH = Path("output/huozi_bank/blacklist.json")
DEFAULT_APPROVED_PATH = Path("output/huozi_bank/approved.json")
DEFAULT_CUSTOM_TRIMS_PATH = Path("output/huozi_bank/custom_trims.json")

_TONE_STRIP_RE = re.compile(r"[1-5]")
_NON_ALPHA_RE = re.compile(r"[^a-z]")

MODAL_WILDCARD_SYLS = frozenset(
    {
        "a", "o", "e", "ei", "ao", "en",
        "ba", "la", "ma", "na", "ne", "ya", "wa", "yo",
        "le", "de", "men", "zhe", "hai", "he", "huo",
    }
)


def normalize_pinyin(raw: str) -> str:
    """Normalize pinyin to lowercase ASCII base without tone digits."""
    s = raw.strip().lower().replace("ü", "v").replace("u:", "v")
    s = _TONE_STRIP_RE.sub("", s)
    return _NON_ALPHA_RE.sub("", s)


def normalize_tonal_pinyin(raw: str) -> tuple[str, str]:
    """Return (pinyin_tone, pinyin_base), e.g. ('lv3', 'lv') or ('zi5', 'zi')."""
    s = raw.strip().lower().replace("ü", "v").replace("u:", "v")
    m = re.search(r"([1-5])$", s)
    tone = m.group(1) if m else "5"
    base = normalize_pinyin(s)
    return f"{base}{tone}", base


def normalize_phrase_tonal_key(py_tones: list[str]) -> str:
    """Normalize modal/light-tone syllables in a tonal phrase key to '<syl>*' wildcards."""
    out: list[str] = []
    for pt in py_tones:
        base = pt[:-1] if pt and pt[-1].isdigit() else pt
        out.append(f"{base}*" if base in MODAL_WILDCARD_SYLS else pt)
    return "_".join(out)


def _normalize_slice(
    samples: np.ndarray,
    sr: int,
    target_rms_db: float = -16.0,
    peak_limit_db: float = -1.0,
    fade_in_ms: float = 5.0,
    fade_out_ms: float = 12.0,
) -> tuple[np.ndarray, float, float]:
    """Apply asymmetric edge fades, RMS normalization, and peak limiting."""
    if len(samples) == 0:
        return samples, -96.0, -96.0

    out = samples.astype(np.float32, copy=True)
    out -= np.mean(out)

    fi_samples = min(int(fade_in_ms / 1000.0 * sr), len(out) // 4)
    if fi_samples > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi_samples, dtype=np.float32)))
        out[:fi_samples] *= ramp_in

    fo_samples = min(int(fade_out_ms / 1000.0 * sr), len(out) // 3)
    if fo_samples > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo_samples, dtype=np.float32)))
        out[-fo_samples:] *= ramp_out

    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = target_rms / max(rms, 1e-6)
    out *= gain

    peak_limit = 10.0 ** (peak_limit_db / 20.0)
    max_abs = float(np.max(np.abs(out)))
    if max_abs > peak_limit:
        out *= peak_limit / max_abs

    final_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(out * out) + 1e-12)))
    final_peak_db = 20.0 * np.log10(float(np.max(np.abs(out)) + 1e-12))
    return out, round(final_rms_db, 2), round(final_peak_db, 2)


def _trim_trailing_tail(
    mono: np.ndarray,
    sr: int,
    slice_start_ms: float,
    slice_end_ms: float,
    fin_start_ms: float,
    fin_end_ms: float,
    tail_db_below_core: float = 20.0,
    release_pad_ms: float = 15.0,
) -> tuple[float, float]:
    """Trim low-energy trailing tail using short-time RMS envelope; returns (new_slice_end_ms, new_fin_end_ms)."""
    s_idx = int(round(slice_start_ms / 1000.0 * sr))
    e_idx = int(round(slice_end_ms / 1000.0 * sr))
    fin_s_idx = max(s_idx, int(round(fin_start_ms / 1000.0 * sr)))
    fin_e_idx = min(e_idx, max(fin_s_idx + 1, int(round(fin_end_ms / 1000.0 * sr))))

    if e_idx - fin_s_idx < int(0.05 * sr):
        return slice_end_ms, min(fin_end_ms, slice_end_ms)

    win = max(1, int(0.010 * sr))
    hop = max(1, int(0.002 * sr))

    core_seg = mono[fin_s_idx:fin_e_idx]
    core_frames = [
        float(np.sqrt(np.mean(core_seg[p : p + win] ** 2) + 1e-12))
        for p in range(0, max(1, len(core_seg) - win + 1), hop)
    ]
    if not core_frames:
        return slice_end_ms, min(fin_end_ms, slice_end_ms)

    core_rms = float(np.percentile(core_frames, 80))
    thresh = core_rms * (10.0 ** (-tail_db_below_core / 20.0))

    scan_seg = mono[fin_s_idx:e_idx]
    last_active_offset = int(0.045 * sr)
    for p in range(0, max(1, len(scan_seg) - win + 1), hop):
        frame_rms = float(np.sqrt(np.mean(scan_seg[p : p + win] ** 2) + 1e-12))
        if frame_rms >= thresh:
            last_active_offset = p + win

    active_end_ms = (fin_s_idx + last_active_offset) / sr * 1000.0
    min_safe_end_ms = max(fin_start_ms + 45.0, min(fin_end_ms, slice_end_ms))
    trimmed_fin_end_ms = max(min_safe_end_ms, min(active_end_ms, slice_end_ms))
    new_slice_end_ms = min(slice_end_ms, trimmed_fin_end_ms + release_pad_ms)
    return new_slice_end_ms, trimmed_fin_end_ms
