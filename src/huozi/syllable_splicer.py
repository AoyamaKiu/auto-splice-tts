"""Pure-DSP Mandarin syllable splicer with four-hu (四呼) consistency.

Synthesizes missing Chinese syllables by combining an initial (声母) donor clip
and a final (韵母) donor clip from an existing movable-type voicepack using only
lightweight runtime dependencies (stdlib + numpy).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Initial consonant groups for physical duration priors (milliseconds)
_UNASP_STOPS = frozenset({"b", "d", "g"})
_ASP_STOPS = frozenset({"p", "t", "k"})
_STOPS = _UNASP_STOPS | _ASP_STOPS
_UNASP_AFFRIC = frozenset({"j", "z", "zh"})
_ASP_AFFRIC = frozenset({"q", "c", "ch"})
_AFFRICATES = _UNASP_AFFRIC | _ASP_AFFRIC
_FRICATIVES = frozenset({"f", "h", "s", "sh", "x"})
_FRIC_AFFRIC = _FRICATIVES | _AFFRICATES
_SONORANTS = frozenset({"m", "n", "l", "r"})
_UNVOICED_SUPPRESS = _FRICATIVES | _ASP_STOPS | _ASP_AFFRIC
_APICAL_INITIALS = frozenset({"z", "c", "s", "zh", "ch", "sh", "r"})

# Place-of-articulation groups for donor final carrier preference
_PLACE_GROUPS: dict[str, str] = {
    "b": "labial",
    "p": "labial",
    "m": "labial",
    "f": "labiodental",
    "d": "alveolar",
    "t": "alveolar",
    "n": "alveolar",
    "l": "alveolar",
    "g": "velar",
    "k": "velar",
    "h": "velar",
    "j": "palatal",
    "q": "palatal",
    "x": "palatal",
    "zh": "retroflex",
    "ch": "retroflex",
    "sh": "retroflex",
    "r": "retroflex",
    "z": "dental",
    "c": "dental",
    "s": "dental",
}

_SOFT_CARRIERS = frozenset({"m", "n", "l"})

# Canonical final mapping so j/q/x + u/ue/uan/un align with v/ve/van/vn
_JQX_FINAL_MAP: dict[str, str] = {
    "u": "v",
    "ue": "ve",
    "uan": "van",
    "un": "vn",
}

# Secondary final splits for rare compound finals absent from a voicepack
_SECONDARY_FINAL_SPLITS: dict[str, tuple[str, str]] = {
    "ueng": ("u", "eng"),
    "iong": ("i", "ong"),
    "ve": ("v", "e"),
    "van": ("v", "an"),
    "vn": ("v", "en"),
    "uai": ("u", "ai"),
    "ua": ("u", "a"),
    "uang": ("u", "ang"),
    "uan": ("u", "an"),
    "uo": ("u", "o"),
    "ui": ("u", "ei"),
    "un": ("u", "en"),
    "ia": ("i", "a"),
    "iao": ("i", "ao"),
    "ian": ("i", "an"),
    "iang": ("i", "ang"),
    "ie": ("i", "e"),
    "iu": ("i", "ou"),
    "io": ("i", "o"),
}

# Ideal donor clip duration bounds (ms)
_IDEAL_MIN_DUR_MS = 90.0
_IDEAL_MAX_DUR_MS = 450.0
_IDEAL_ZERO_INIT_MAX_DUR_MS = 900.0
_HARD_MIN_DUR_MS = 60.0
_MIN_RESID_FINAL_MS = 110.0
_MAX_ZERO_INIT_FINAL_MS = 215.0

# Crossfade & polishing parameters
_CROSSFADE_SMOOTH_MS = 15.0   # fricatives & sonorants (f/h/s/sh/x/m/n/l/r)
_CROSSFADE_CRISP_MS = 9.0     # stops & affricates (b/p/d/t/g/k/j/q/z/c/zh/ch)
_FADE_IN_MS = 4.0
_FADE_OUT_MS = 14.0
_FADE_OUT_TRIMMED_MS = 26.0


def _resolve_zh_syllables_path() -> Path:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "data" / "zh_syllables.json")
        candidates.append(Path(sys.executable).resolve().parent / "data" / "zh_syllables.json")
    candidates.append(Path(__file__).resolve().parents[2] / "data" / "zh_syllables.json")
    candidates.append(Path("data/zh_syllables.json"))
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate data/zh_syllables.json in any expected path: "
        + ", ".join(str(p) for p in candidates)
    )


def load_syllable_map(path: Path | str | None = None) -> dict[str, tuple[str, str]]:
    """Load data/zh_syllables.json and return syllable -> (initial, final) mapping."""
    json_path = Path(path) if path is not None else _resolve_zh_syllables_path()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    mapping: dict[str, tuple[str, str]] = {}
    for entry in data.get("syllables", []):
        syl = str(entry.get("syllable") or "").strip().lower()
        if not syl:
            continue
        ini = str(entry.get("initial") or "").strip().lower()
        fin = str(entry.get("final") or "").strip().lower()
        mapping[syl] = (ini, fin)
    return mapping


def _canonical_final(initial: str, final: str) -> str:
    """Normalize j/q/x palatal rounded finals to v/ve/van/vn for donor matching."""
    ini = initial.lower()
    fin = final.lower().replace("ü", "v")
    if ini in ("j", "q", "x") and fin in _JQX_FINAL_MAP:
        return _JQX_FINAL_MAP[fin]
    return fin


def _get_hu(initial: str, final: str) -> str:
    """Classify a Mandarin syllable into one of the four hu (四呼).

    Returns one of: 'open' (开口呼), 'i' (齐齿呼), 'u' (合口呼), 'v' (撮口呼).
    """
    ini = initial.lower()
    fin = final.lower().replace("ü", "v")
    if not fin:
        return "open"
    # Apical vowels: zi/ci/si/zhi/chi/shi/ri -> open
    if ini in _APICAL_INITIALS and fin == "i":
        return "open"
    # Rounded front vowels: v/ü or u/ue/uan/un after j/q/x/y
    if fin.startswith("v"):
        return "v"
    if ini in ("j", "q", "x", "y") and fin in ("u", "ue", "uan", "un"):
        return "v"
    if fin.startswith("i"):
        return "i"
    if fin.startswith("u"):
        return "u"
    return "open"


def _main_vowel_group(final: str) -> str:
    """Coarse main-vowel family for initial-donor proximity scoring."""
    fin = final.lower().replace("ü", "v")
    for v in ("a", "o", "e", "i", "u", "v"):
        if v in fin:
            return v
    return "e"


def _initial_prior_ms(initial: str) -> tuple[float, float]:
    """Return physical duration prior window (min_ms, max_ms) for an initial consonant."""
    ini = initial.lower()
    if not ini:
        return (0.0, 0.0)
    if ini in _UNASP_STOPS:
        return (18.0, 40.0)
    if ini in _ASP_STOPS:
        return (50.0, 95.0)
    if ini in _ASP_AFFRIC:
        return (65.0, 120.0)
    if ini in _UNASP_AFFRIC:
        return (45.0, 95.0)
    if ini in _FRICATIVES:
        return (55.0, 130.0)
    if ini in _SONORANTS:
        return (45.0, 105.0)
    return (35.0, 105.0)


def _crossfade_ms_for_initial(initial: str) -> float:
    """Adaptive seam crossfade duration: smoother for fricatives/sonorants, crisp for stops/affricates."""
    ini = initial.lower()
    if ini in _FRICATIVES or ini in _SONORANTS:
        return _CROSSFADE_SMOOTH_MS
    return _CROSSFADE_CRISP_MS


def _normalize_rms_peak(
    samples: np.ndarray,
    target_rms_db: float = -16.0,
    peak_limit_db: float = -1.0,
) -> np.ndarray:
    if len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    out = samples.astype(np.float32, copy=True)
    out -= np.mean(out)
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    out *= (10.0 ** (target_rms_db / 20.0)) / max(rms, 1e-6)
    peak_lim = 10.0 ** (peak_limit_db / 20.0)
    mx = float(np.max(np.abs(out)))
    if mx > peak_lim:
        out *= peak_lim / mx
    return out


def _apply_edge_fades(
    samples: np.ndarray,
    sr: int,
    fade_in_ms: float = _FADE_IN_MS,
    fade_out_ms: float = _FADE_OUT_MS,
) -> np.ndarray:
    if len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    out = samples.astype(np.float32, copy=True)
    fi = min(int(round(fade_in_ms / 1000.0 * sr)), len(out) // 4)
    if fi > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32)))
        out[:fi] *= ramp_in
    fo = min(int(round(fade_out_ms / 1000.0 * sr)), len(out) // 3)
    if fo > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32)))
        out[-fo:] *= ramp_out
    return out


def _resample_linear(mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Lightweight pure-numpy linear resampler used only if donor sample rates differ."""
    if src_sr == dst_sr or len(mono) <= 1:
        return mono.astype(np.float32, copy=False)
    new_len = max(1, int(round(len(mono) * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, len(mono), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    return np.interp(x_new, x_old, mono.astype(np.float64)).astype(np.float32)


def _detect_leading_silence_sample(
    mono: np.ndarray,
    sr: int,
    rel_thresh_db: float = -36.0,
    max_skip_ms: float = 40.0,
) -> int:
    """Locate end of true leading silence without trimming quiet unvoiced fricatives."""
    n = len(mono)
    if n < max(16, int(0.02 * sr)):
        return 0
    win = max(1, int(round(0.005 * sr)))
    hop = max(1, int(round(0.002 * sr)))
    max_skip = min(int(round(max_skip_ms / 1000.0 * sr)), n // 3)
    peak = float(np.max(np.abs(mono)) + 1e-12)
    thresh = peak * (10.0 ** (rel_thresh_db / 20.0))
    for p in range(0, max(1, max_skip - win + 1), hop):
        frame = mono[p : p + win]
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if rms >= thresh:
            return max(0, p - hop)
    return 0


def _compute_split_sample_dsp(mono: np.ndarray, sr: int, initial: str) -> int:
    """Estimate initial/final boundary sample index using pure-numpy FFT, RMS, and ZCR."""
    n = len(mono)
    if n <= 0:
        return 0
    if not initial:
        return _detect_leading_silence_sample(mono, sr, rel_thresh_db=-32.0, max_skip_ms=80.0)

    dur_ms = n / float(sr) * 1000.0
    if dur_ms < 45.0:
        return max(0, min(n - 1, int(round(0.30 * n))))

    win = max(32, int(round(0.010 * sr)))
    hop = max(8, int(round(0.0025 * sr)))
    if n <= win:
        return max(0, min(n - 1, int(round(0.35 * n))))

    onset_idx = _detect_leading_silence_sample(mono, sr, rel_thresh_db=-36.0, max_skip_ms=35.0)
    onset_ms = onset_idx / float(sr) * 1000.0

    lo_ms, hi_ms = _initial_prior_ms(initial)
    search_lo_ms = max(12.0, min(dur_ms * 0.65, onset_ms + lo_ms))
    search_hi_ms = min(dur_ms - 35.0, dur_ms * 0.72, onset_ms + hi_ms)
    if search_hi_ms <= search_lo_ms:
        # Fallback clamp when clip is shorter than prior window
        search_lo_ms = max(12.0, dur_ms * 0.16)
        search_hi_ms = max(search_lo_ms + 5.0, min(dur_ms - 30.0, dur_ms * 0.62))

    # Build framed matrix (num_frames, win)
    starts = np.arange(0, n - win + 1, hop, dtype=np.int64)
    n_frames = len(starts)
    if n_frames < 4:
        return max(0, min(n - 1, int(round(0.35 * n))))

    idx_grid = starts[:, None] + np.arange(win, dtype=np.int64)[None, :]
    frames = mono[idx_grid].astype(np.float32, copy=False)
    frames = frames - np.mean(frames, axis=1, keepdims=True)

    # 1. RMS envelope
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_max = float(np.max(rms))
    rms_norm = rms / max(rms_max, 1e-6)

    # 2. Zero-crossing rate (ZCR)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1).astype(np.float32)
    zcr_max = float(np.max(zcr))
    zcr_norm = zcr / max(zcr_max, 1e-6)

    # 3. Low-frequency (< 1200 Hz) FFT energy ratio
    window = np.hanning(win).astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    freqs = np.fft.rfftfreq(win, d=1.0 / float(sr))
    low_mask = freqs < 1200.0
    total_pow = np.sum(power, axis=1) + 1e-12
    low_pow = np.sum(power[:, low_mask], axis=1)
    low_ratio = np.clip(low_pow / total_pow, 0.0, 1.0)

    # Composite vowel-likeness curve in [0, 1]
    v_score = 0.48 * low_ratio + 0.36 * rms_norm + 0.16 * (1.0 - zcr_norm)

    # Frame center times in ms
    centers = starts + win * 0.5
    centers_ms = centers / float(sr) * 1000.0

    # Look for steepest consonant -> vowel transition step inside prior window
    valid_indices = np.where((centers_ms >= search_lo_ms) & (centers_ms <= search_hi_ms))[0]
    if len(valid_indices) == 0:
        mid_ms = 0.5 * (search_lo_ms + search_hi_ms)
        return max(0, min(n - 1, int(round(mid_ms / 1000.0 * sr))))

    # Prior center gently penalizes extreme edges
    prior_center_ms = 0.5 * (search_lo_ms + search_hi_ms)
    prior_half_span = max(10.0, 0.5 * (search_hi_ms - search_lo_ms))

    best_score = -1e9
    best_frame = int(valid_indices[0])
    ctx = 4  # ~10ms lookback/lookahead at 2.5ms hop

    for t in valid_indices:
        left_s = max(0, int(t) - ctx)
        right_e = min(n_frames, int(t) + ctx)
        left_v = float(np.mean(v_score[left_s : max(left_s + 1, int(t))]))
        right_v = float(np.mean(v_score[int(t) : max(int(t) + 1, right_e)]))
        step_v = right_v - left_v

        left_lr = float(np.mean(low_ratio[left_s : max(left_s + 1, int(t))]))
        right_lr = float(np.mean(low_ratio[int(t) : max(int(t) + 1, right_e)]))
        step_lr = right_lr - left_lr

        left_rms = float(np.mean(rms_norm[left_s : max(left_s + 1, int(t))]))
        right_rms = float(np.mean(rms_norm[int(t) : max(int(t) + 1, right_e)]))
        step_rms = right_rms - left_rms

        left_zcr = float(np.mean(zcr_norm[left_s : max(left_s + 1, int(t))]))
        right_zcr = float(np.mean(zcr_norm[int(t) : max(int(t) + 1, right_e)]))
        drop_zcr = left_zcr - right_zcr

        if initial in _STOPS:
            # Stops: burst -> voicing onset; emphasize RMS jump & low-freq onset
            comb = 0.45 * step_rms + 0.35 * step_lr + 0.15 * drop_zcr + 0.15 * right_v
        elif initial in _FRIC_AFFRIC:
            # Fricatives/affricates: noise -> vowel; emphasize ZCR drop & low-freq ratio rise
            comb = 0.40 * step_lr + 0.30 * drop_zcr + 0.30 * step_rms + 0.15 * step_v
        else:
            # Nasals/liquids: subtle spectral jump into vowel
            comb = 0.40 * step_rms + 0.35 * step_v + 0.25 * step_lr

        # Mild Gaussian-like pull toward prior center to stabilize ambiguous plateaus
        dist = (float(centers_ms[t]) - prior_center_ms) / prior_half_span
        comb -= 0.08 * (dist * dist)

        if comb > best_score:
            best_score = comb
            best_frame = int(t)

    split_idx = int(round(centers[best_frame]))
    min_idx = int(round(0.012 * sr))
    max_idx = max(min_idx + 1, n - int(round(0.035 * sr)))
    return max(min_idx, min(max_idx, split_idx))


def _cosine_crossfade(seg_a: np.ndarray, seg_b: np.ndarray, overlap_samples: int) -> np.ndarray:
    """Join two mono segments with equal-power cosine crossfade."""
    ov = min(overlap_samples, len(seg_a) // 2, len(seg_b) // 2)
    if ov <= 1:
        return np.concatenate([seg_a, seg_b]).astype(np.float32, copy=False)
    t = np.linspace(0.0, np.pi / 2.0, ov, dtype=np.float32)
    fade_out = np.cos(t)
    fade_in = np.sin(t)
    blended = seg_a[-ov:] * fade_out + seg_b[:ov] * fade_in
    return np.concatenate([seg_a[:-ov], blended, seg_b[ov:]]).astype(np.float32, copy=False)


class SyllableSplicer:
    """Four-hu consistent, pure-DSP initial+final syllable splicer with split caching."""

    def __init__(
        self,
        by_pinyin_base: dict[str, list[dict[str, Any]]] | None = None,
        syllables_path: Path | str | None = None,
        blacklist_cids: set[str] | None = None,
        approved_cids: set[str] | None = None,
    ) -> None:
        self.syllable_map: dict[str, tuple[str, str]] = load_syllable_map(syllables_path)
        self.by_pinyin_base: dict[str, list[dict[str, Any]]] = by_pinyin_base or {}
        self.blacklist_cids: set[str] = set(blacklist_cids or ())
        self.approved_cids: set[str] = set(approved_cids or ())
        self._split_cache: dict[tuple[Any, ...], int] = {}
        self._by_initial: dict[str, list[dict[str, Any]]] = {}
        self._by_final: dict[str, list[dict[str, Any]]] = {}
        if self.by_pinyin_base:
            self.rebuild_index(self.by_pinyin_base, self.blacklist_cids, self.approved_cids)

    def rebuild_index(
        self,
        by_pinyin_base: dict[str, list[dict[str, Any]]],
        blacklist_cids: set[str] | None = None,
        approved_cids: set[str] | None = None,
    ) -> None:
        """Index donor clips by initial and canonical final."""
        self.by_pinyin_base = by_pinyin_base
        if blacklist_cids is not None:
            self.blacklist_cids = set(blacklist_cids)
        if approved_cids is not None:
            self.approved_cids = set(approved_cids)

        by_init: dict[str, list[dict[str, Any]]] = {}
        by_fin: dict[str, list[dict[str, Any]]] = {}
        seen_ids: set[str] = set()

        for py_base, pool in by_pinyin_base.items():
            info = self.syllable_map.get(py_base)
            if info is None:
                continue
            ini, fin = info
            cfin = _canonical_final(ini, fin)
            hu = _get_hu(ini, fin)
            for item in pool:
                cid = item.get("candidate_id")
                if not cid or cid in seen_ids:
                    continue
                if item.get("disabled", False):
                    continue
                seen_ids.add(cid)
                start_ms = float(item.get("start_ms", 0.0))
                end_ms = float(item.get("end_ms", start_ms))
                dur_ms = float(item.get("duration_ms", max(0.0, end_ms - start_ms)))
                if end_ms > start_ms:
                    dur_ms = end_ms - start_ms
                if dur_ms < _HARD_MIN_DUR_MS:
                    continue
                fin_start_raw = item.get("fin_start_ms")
                init_off_ms: float | None = None
                if fin_start_raw is not None:
                    try:
                        rel_f = float(fin_start_raw) - start_ms
                        if 0.0 <= rel_f < dur_ms:
                            init_off_ms = rel_f
                    except (TypeError, ValueError):
                        init_off_ms = None
                if not ini:
                    est_resid_ms = max(0.0, dur_ms - (init_off_ms if (init_off_ms is not None and init_off_ms <= 0.35 * dur_ms) else 0.0))
                elif init_off_ms is not None and init_off_ms >= 15.0:
                    est_resid_ms = max(0.0, dur_ms - init_off_ms)
                else:
                    lo_p, hi_p = _initial_prior_ms(ini)
                    est_resid_ms = max(0.0, dur_ms - 0.5 * (lo_p + hi_p))
                tone_str = str(item.get("pinyin_tone") or "")
                tone_digit = tone_str[-1] if tone_str and tone_str[-1].isdigit() else "5"
                rec = {
                    "item": item,
                    "candidate_id": cid,
                    "syllable": py_base,
                    "pinyin_tone": tone_str or f"{py_base}{tone_digit}",
                    "tone": tone_digit,
                    "initial": ini,
                    "final": fin,
                    "canon_final": cfin,
                    "hu": hu,
                    "dur_ms": dur_ms,
                    "init_off_ms": init_off_ms,
                    "est_resid_ms": est_resid_ms,
                    "char": str(item.get("char") or ""),
                    "rank_score": float(item.get("rank_score", item.get("expressiveness", 0.0))),
                    "score": float(item.get("score", 0.0)),
                }
                by_init.setdefault(ini, []).append(rec)
                by_fin.setdefault(cfin, []).append(rec)

        self._by_initial = by_init
        self._by_final = by_fin

    def update_feedback(self, blacklist_cids: set[str], approved_cids: set[str]) -> None:
        self.blacklist_cids = set(blacklist_cids)
        self.approved_cids = set(approved_cids)

    def clear_split_cache(self) -> None:
        self._split_cache.clear()

    def detect_split_sample(
        self,
        mono: np.ndarray,
        sr: int,
        initial: str,
        candidate: dict[str, Any] | None = None,
    ) -> int:
        """Detect (and cache) the initial/final split sample index within a sliced clip."""
        n = len(mono)
        if n <= 0:
            return 0
        ini = (initial or "").lower()
        cid = candidate.get("candidate_id") if isinstance(candidate, dict) else None
        cache_key = (
            cid or id(mono),
            n,
            int(sr),
            ini,
            candidate.get("fin_start_ms") if isinstance(candidate, dict) else None,
            candidate.get("start_ms") if isinstance(candidate, dict) else None,
            candidate.get("end_ms") if isinstance(candidate, dict) else None,
        )
        if cid is not None and cache_key in self._split_cache:
            return self._split_cache[cache_key]

        split_idx: int | None = None
        if isinstance(candidate, dict) and candidate.get("fin_start_ms") is not None:
            try:
                start_ms = float(candidate.get("start_ms", 0.0))
                end_ms = float(candidate.get("end_ms", start_ms + n / float(sr) * 1000.0))
                fin_start_ms = float(candidate["fin_start_ms"])
                dur_ms = max(0.0, end_ms - start_ms)
                rel_ms = fin_start_ms - start_ms
                if not ini:
                    if 0.0 <= rel_ms <= 0.35 * dur_ms:
                        split_idx = int(round(rel_ms / 1000.0 * sr))
                elif dur_ms > 50.0 and 15.0 <= rel_ms <= min(dur_ms - 35.0, 0.72 * dur_ms):
                    lo_ms, hi_ms = _initial_prior_ms(ini)
                    # Unaspirated stops must stay tightly capped to avoid sounding aspirated
                    if ini in _UNASP_STOPS:
                        if lo_ms <= rel_ms <= hi_ms:
                            split_idx = int(round(rel_ms / 1000.0 * sr))
                    elif (0.65 * lo_ms) <= rel_ms <= (1.25 * hi_ms):
                        split_idx = int(round(rel_ms / 1000.0 * sr))
            except (TypeError, ValueError):
                split_idx = None

        if split_idx is None:
            split_idx = _compute_split_sample_dsp(mono, sr, ini)

        split_idx = max(0, min(max(0, n - 1), split_idx))
        if cid is not None:
            self._split_cache[cache_key] = split_idx
        return split_idx

    def _is_eligible(self, rec: dict[str, Any]) -> bool:
        return rec["candidate_id"] not in self.blacklist_cids

    def _rank_initial_donors(self, target_init: str, target_final: str, target_hu: str) -> list[dict[str, Any]]:
        pool = [r for r in self._by_initial.get(target_init, []) if self._is_eligible(r)]
        if not pool:
            return []
        target_vowel = _main_vowel_group(target_final)
        target_cfin = _canonical_final(target_init, target_final)
        lo_p, hi_p = _initial_prior_ms(target_init)

        def _score_key(r: dict[str, Any]) -> tuple[Any, ...]:
            in_ideal_dur = 1 if (_IDEAL_MIN_DUR_MS <= r["dur_ms"] <= _IDEAL_MAX_DUR_MS) else 0
            if r["hu"] == target_hu:
                hu_rank = 3
            elif _main_vowel_group(r["final"]) == target_vowel:
                hu_rank = 2
            else:
                hu_rank = 1
            # Prefer clips whose aligner initial offset already sits inside the target VOT/duration prior
            off = r.get("init_off_ms")
            if off is not None and lo_p <= off <= hi_p:
                vot_fit = 2
            elif off is not None and (0.75 * lo_p) <= off <= (1.15 * hi_p):
                vot_fit = 1
            else:
                vot_fit = 0
            same_cfin_bonus = 1 if r["canon_final"] == target_cfin else 0
            vowel_rank = 1 if _main_vowel_group(r["final"]) == target_vowel else 0
            approved = 1 if r["candidate_id"] in self.approved_cids else 0
            dur_penalty = -abs(r["dur_ms"] - 200.0) if in_ideal_dur else -r["dur_ms"]
            return (in_ideal_dur, hu_rank, vot_fit, vowel_rank, same_cfin_bonus, approved, r["rank_score"], r["score"], dur_penalty)

        pool.sort(key=_score_key, reverse=True)
        return pool

    def _rank_final_donors(
        self,
        target_init: str,
        target_cfin: str,
        target_tone: str | None = None,
    ) -> list[dict[str, Any]]:
        pool = [r for r in self._by_final.get(target_cfin, []) if self._is_eligible(r)]
        if not pool:
            return []
        target_place = _PLACE_GROUPS.get(target_init, "")
        want_tone = str(target_tone) if target_tone in ("1", "2", "3", "4", "5") else None

        def _carrier_rank(donor_init: str) -> int:
            if not donor_init:
                return 4  # Zero-initial is cleanest
            if donor_init == target_init:
                return 3
            if target_place and _PLACE_GROUPS.get(donor_init, "") == target_place:
                return 3
            if donor_init in _SOFT_CARRIERS:
                return 2
            if donor_init in _STOPS:
                return 1
            return 0

        def _score_key(r: dict[str, Any]) -> tuple[Any, ...]:
            max_dur = _IDEAL_ZERO_INIT_MAX_DUR_MS if not r["initial"] else _IDEAL_MAX_DUR_MS
            in_ideal_dur = 1 if (_IDEAL_MIN_DUR_MS <= r["dur_ms"] <= max_dur) else 0
            tone_match = 1 if (want_tone is not None and r["tone"] == want_tone) else 0
            resid = float(r.get("est_resid_ms", r["dur_ms"]))
            # Prefer full vowel residual (>= 110ms, ideal 130-240ms) to avoid swallowed/chopped finals
            if resid >= _MIN_RESID_FINAL_MS:
                resid_tier = 2
            elif resid >= 85.0:
                resid_tier = 1
            else:
                resid_tier = 0
            # Bonus for natural 130-240ms residual (penalize ultra-short tails gently)
            resid_sweet = 1 if (130.0 <= resid <= 240.0 or (not r["initial"] and resid >= 130.0)) else 0
            non_neutral = 1 if r["tone"] != "5" else 0
            carrier = _carrier_rank(r["initial"])
            approved = 1 if r["candidate_id"] in self.approved_cids else 0
            return (in_ideal_dur, tone_match, resid_tier, resid_sweet, non_neutral, carrier, approved, r["rank_score"], r["score"])

        pool.sort(key=_score_key, reverse=True)
        return pool

    def get_candidates(
        self,
        py_base: str,
        target_tone: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Build ranked Top-K splice plans for a target syllable base (and optional tone)."""
        info = self.syllable_map.get(py_base)
        if info is None:
            return []
        target_init, target_fin = info
        target_cfin = _canonical_final(target_init, target_fin)
        target_hu = _get_hu(target_init, target_fin)

        fin_donors = self._rank_final_donors(target_init, target_cfin, target_tone)
        secondary_parts: tuple[str, str] | None = None
        medial_donors: list[dict[str, Any]] = []
        rime_donors: list[dict[str, Any]] = []

        if not fin_donors and target_cfin in _SECONDARY_FINAL_SPLITS:
            med_fin, rime_fin = _SECONDARY_FINAL_SPLITS[target_cfin]
            medial_donors = self._rank_final_donors("", med_fin, target_tone=None)
            rime_donors = self._rank_final_donors("", rime_fin, target_tone)
            if medial_donors and rime_donors:
                secondary_parts = (med_fin, rime_fin)

        if not fin_donors and secondary_parts is None:
            return []

        plans: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, ...]] = set()

        def _append_plan(plan: dict[str, Any], key: tuple[str, ...]) -> None:
            if key not in seen_pairs and len(plans) < max(1, top_k):
                seen_pairs.add(key)
                plans.append(plan)

        # Case A: Zero-initial syllable (e.g. ou, eng, weng)
        if not target_init:
            if fin_donors:
                for fd in fin_donors[:top_k]:
                    note = f"∅+{fd['canon_final']}{fd['tone']}({fd['char'] or fd['syllable']})"
                    _append_plan(
                        {
                            "target_base": py_base,
                            "target_init": "",
                            "target_final": target_fin,
                            "target_cfin": target_cfin,
                            "hu": target_hu,
                            "init_rec": None,
                            "medial_rec": None,
                            "final_rec": fd,
                            "secondary_split": False,
                            "tone_matched": bool(target_tone and fd["tone"] == str(target_tone)),
                            "splice_note": note,
                        },
                        ("", fd["candidate_id"]),
                    )
            else:
                for md in medial_donors[:3]:
                    for rd in rime_donors[:3]:
                        note = (
                            f"{md['canon_final']}({md['char'] or md['syllable']})"
                            f"+{rd['canon_final']}{rd['tone']}({rd['char'] or rd['syllable']})"
                        )
                        _append_plan(
                            {
                                "target_base": py_base,
                                "target_init": "",
                                "target_final": target_fin,
                                "target_cfin": target_cfin,
                                "hu": target_hu,
                                "init_rec": None,
                                "medial_rec": md,
                                "final_rec": rd,
                                "secondary_split": True,
                                "tone_matched": bool(target_tone and rd["tone"] == str(target_tone)),
                                "splice_note": note,
                            },
                            ("", md["candidate_id"], rd["candidate_id"]),
                        )
            return plans

        # Case B: Initial + final (with optional secondary split for final)
        init_donors = self._rank_initial_donors(target_init, target_fin, target_hu)
        if not init_donors:
            return []

        if fin_donors:
            # Interleave diverse top initial x top final combinations
            i_lim = min(4, len(init_donors))
            f_lim = min(4, len(fin_donors))
            order: list[tuple[int, int]] = []
            for d in range(i_lim + f_lim - 1):
                for ii in range(i_lim):
                    fi = d - ii
                    if 0 <= fi < f_lim:
                        order.append((ii, fi))
            for ii, fi in order:
                id_rec = init_donors[ii]
                fd_rec = fin_donors[fi]
                note = (
                    f"{target_init}({id_rec['char'] or id_rec['syllable']})"
                    f"+{fd_rec['canon_final']}{fd_rec['tone']}({fd_rec['char'] or fd_rec['syllable']})"
                )
                _append_plan(
                    {
                        "target_base": py_base,
                        "target_init": target_init,
                        "target_final": target_fin,
                        "target_cfin": target_cfin,
                        "hu": target_hu,
                        "init_rec": id_rec,
                        "medial_rec": None,
                        "final_rec": fd_rec,
                        "secondary_split": False,
                        "tone_matched": bool(target_tone and fd_rec["tone"] == str(target_tone)),
                        "splice_note": note,
                    },
                    (id_rec["candidate_id"], fd_rec["candidate_id"]),
                )
                if len(plans) >= top_k:
                    break
        else:
            for id_rec in init_donors[:3]:
                for md_rec in medial_donors[:2]:
                    for rd_rec in rime_donors[:2]:
                        note = (
                            f"{target_init}({id_rec['char'] or id_rec['syllable']})"
                            f"+{md_rec['canon_final']}({md_rec['char'] or md_rec['syllable']})"
                            f"+{rd_rec['canon_final']}{rd_rec['tone']}({rd_rec['char'] or rd_rec['syllable']})"
                        )
                        _append_plan(
                            {
                                "target_base": py_base,
                                "target_init": target_init,
                                "target_final": target_fin,
                                "target_cfin": target_cfin,
                                "hu": target_hu,
                                "init_rec": id_rec,
                                "medial_rec": md_rec,
                                "final_rec": rd_rec,
                                "secondary_split": True,
                                "tone_matched": bool(target_tone and rd_rec["tone"] == str(target_tone)),
                                "splice_note": note,
                            },
                            (id_rec["candidate_id"], md_rec["candidate_id"], rd_rec["candidate_id"]),
                        )
                        if len(plans) >= top_k:
                            break
                    if len(plans) >= top_k:
                        break
                if len(plans) >= top_k:
                    break

        return plans

    def _extract_final_segment(
        self,
        rec: dict[str, Any],
        mono: np.ndarray,
        sr: int,
        overlap_samples: int,
        trim_tail: bool = False,
    ) -> tuple[np.ndarray, int, bool]:
        """Extract the final (韵母) segment from a donor clip, trimming overly long zero-initial vowels."""
        donor_init = rec["initial"]
        trimmed_long = False
        if not donor_init:
            split_idx = _detect_leading_silence_sample(mono, sr, rel_thresh_db=-34.0, max_skip_ms=80.0)
            seg = mono[split_idx:]
            max_zero = int(round(_MAX_ZERO_INIT_FINAL_MS / 1000.0 * sr))
            if not trim_tail and len(seg) > int(round(0.260 * sr)):
                seg = seg[:max_zero]
                trimmed_long = True
        else:
            split_idx = self.detect_split_sample(mono, sr, donor_init, rec["item"])
            seg = mono[max(0, split_idx - overlap_samples) :]

        min_len = max(overlap_samples + 16, int(round(0.055 * sr)))
        if len(seg) < min_len:
            seg = mono[max(0, len(mono) - min_len) :]

        if trim_tail:
            # For medial donors in secondary split, keep compact vowel glide (~55-85ms)
            max_med = int(round(0.085 * sr))
            if len(seg) > max_med:
                seg = seg[:max_med]
                trimmed_long = True

        seg = seg.astype(np.float32, copy=True)
        seg -= np.mean(seg)
        return seg, split_idx, trimmed_long

    def _balance_initial_to_final(
        self,
        init_seg: np.ndarray,
        final_seg: np.ndarray,
        target_init: str,
        sr: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Balance initial and final energy, suppressing unvoiced fricative/aspirated hiss."""
        fin_norm = _normalize_rms_peak(final_seg, target_rms_db=-16.0, peak_limit_db=-1.0)
        fin_rms = float(np.sqrt(np.mean(fin_norm * fin_norm) + 1e-12))

        init_out = init_seg.astype(np.float32, copy=True)
        init_out -= np.mean(init_out)
        init_rms = float(np.sqrt(np.mean(init_out * init_out) + 1e-12))

        if init_rms > 1e-6:
            if target_init in _UNVOICED_SUPPRESS:
                # Suppress f/h/s/sh/x/p/t/k/q/c/ch strictly to 0.30–0.45x of final RMS
                target_ratio = float(np.clip(init_rms / fin_rms, 0.30, 0.45))
                if init_rms / fin_rms > 0.45:
                    target_ratio = 0.38
                elif init_rms / fin_rms < 0.30:
                    target_ratio = 0.32
                init_out *= (fin_rms * target_ratio) / init_rms
            elif target_init in _SONORANTS:
                desired_rms = fin_rms * 0.66
                gain = float(np.clip(desired_rms / init_rms, 0.50, 1.60))
                init_out *= gain
            else:
                # Unaspirated stops/affricates (b/d/g/j/z/zh): crisp burst without overpowering vowel
                ratio = init_rms / fin_rms
                if ratio > 0.48:
                    init_out *= (fin_rms * 0.42) / init_rms
                elif ratio < 0.28:
                    init_out *= (fin_rms * 0.34) / init_rms

        peak_lim = 10.0 ** (-1.0 / 20.0)
        mx = float(np.max(np.abs(init_out)))
        if mx > peak_lim:
            init_out *= peak_lim / mx

        init_out -= np.mean(init_out)
        return init_out, fin_norm

    def splice(
        self,
        py_base: str,
        load_clip_audio: Callable[[dict[str, Any]], tuple[np.ndarray, int]],
        target_tone: str | None = None,
        override_idx: int | None = None,
        top_k: int = 5,
    ) -> tuple[np.ndarray, int, dict[str, Any]] | None:
        """Synthesize a missing syllable via four-hu DSP initial+final splicing.

        `load_clip_audio(item)` should return `(mono_float32, sample_rate)` for a donor item.
        Returns `(audio_np, sr, meta)` or `None` if no valid donor combination exists.
        """
        plans = self.get_candidates(py_base, target_tone=target_tone, top_k=top_k)
        if not plans:
            return None

        cand_count = len(plans)
        cand_idx = (int(override_idx) % cand_count) if override_idx is not None else 0
        plan = plans[cand_idx]

        init_rec: dict[str, Any] | None = plan["init_rec"]
        med_rec: dict[str, Any] | None = plan["medial_rec"]
        fin_rec: dict[str, Any] = plan["final_rec"]
        target_init: str = plan["target_init"]

        fin_raw, sr = load_clip_audio(fin_rec["item"])
        cf_ms = _crossfade_ms_for_initial(target_init)
        overlap_samples = max(2, int(round(cf_ms / 1000.0 * sr)))

        fin_seg, fin_split_idx, trimmed_long = self._extract_final_segment(
            fin_rec, fin_raw, sr, overlap_samples, trim_tail=False
        )

        # If secondary final split is active, prepend medial vowel glide with smooth crossfade
        if med_rec is not None:
            med_raw, med_sr = load_clip_audio(med_rec["item"])
            if med_sr != sr:
                med_raw = _resample_linear(med_raw, med_sr, sr)
            med_seg, _, _ = self._extract_final_segment(med_rec, med_raw, sr, overlap_samples, trim_tail=True)
            med_seg = _normalize_rms_peak(med_seg, target_rms_db=-17.0, peak_limit_db=-1.0)
            fin_norm_tmp = _normalize_rms_peak(fin_seg, target_rms_db=-16.0, peak_limit_db=-1.0)
            med_ov = max(2, int(round(_CROSSFADE_SMOOTH_MS / 1000.0 * sr)))
            fin_seg = _cosine_crossfade(med_seg, fin_norm_tmp, med_ov)

        init_split_idx = 0
        fade_in_ms = _FADE_IN_MS
        if init_rec is not None:
            init_raw, init_sr = load_clip_audio(init_rec["item"])
            if init_sr != sr:
                init_raw = _resample_linear(init_raw, init_sr, sr)
            init_raw = init_raw.astype(np.float32, copy=True)
            init_raw -= np.mean(init_raw)

            # Skip pure leading silence tight to burst onset (especially crucial for affricates & stops)
            if target_init in _AFFRICATES or target_init in _STOPS:
                lead = _detect_leading_silence_sample(init_raw, sr, rel_thresh_db=-34.0, max_skip_ms=30.0)
            else:
                lead = _detect_leading_silence_sample(init_raw, sr, rel_thresh_db=-38.0, max_skip_ms=25.0)
            if lead > 0 and len(init_raw) - lead > int(round(0.035 * sr)):
                init_raw = init_raw[lead:]
                # Adjust cached split relative to trimmed lead
                raw_split = self.detect_split_sample(init_raw, sr, target_init, None)
            else:
                raw_split = self.detect_split_sample(init_raw, sr, target_init, init_rec["item"])

            lo_p, hi_p = _initial_prior_ms(target_init)
            # Hard-enforce physical VOT/initial duration caps
            if target_init in _UNASP_STOPS:
                # Strictly 18–40ms including burst so b/d/g never morph into p/t/k
                min_s = int(round(lo_p / 1000.0 * sr))
                max_s = int(round(hi_p / 1000.0 * sr))
                init_split_idx = max(min_s, min(max_s, raw_split))
                init_end = min(len(init_raw), max_s)
            elif target_init in _ASP_AFFRIC:
                min_s = int(round(lo_p / 1000.0 * sr))
                max_s = int(round(hi_p / 1000.0 * sr))
                init_split_idx = max(min_s, min(max_s, raw_split))
                init_end = min(len(init_raw), init_split_idx + overlap_samples)
            else:
                init_split_idx = raw_split
                init_end = min(len(init_raw), init_split_idx + overlap_samples)

            min_init_len = max(overlap_samples + 8, int(round(0.020 * sr)))
            if init_end < min_init_len:
                init_end = min(len(init_raw), min_init_len)
            init_seg = init_raw[:init_end].astype(np.float32, copy=False)

            init_bal, fin_bal = self._balance_initial_to_final(init_seg, fin_seg, target_init, sr)
            init_bal -= np.mean(init_bal)
            fin_bal -= np.mean(fin_bal)
            out = _cosine_crossfade(init_bal, fin_bal, overlap_samples)
            init_clip_id = init_rec["candidate_id"]
            # Preserve affricate attack transient strictly: NO fade-in on q/c/ch/j/z/zh
            if target_init in _AFFRICATES:
                fade_in_ms = 0.0
            elif target_init in _STOPS:
                fade_in_ms = 1.0
        else:
            out = fin_seg.astype(np.float32, copy=True)
            init_clip_id = fin_rec["candidate_id"]

        fade_out_ms = _FADE_OUT_TRIMMED_MS if trimmed_long else _FADE_OUT_MS
        out = _apply_edge_fades(out, sr, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)
        out = _normalize_rms_peak(out, target_rms_db=-16.0, peak_limit_db=-1.0)

        meta: dict[str, Any] = {
            "splice_note": plan["splice_note"],
            "init_clip_id": init_clip_id,
            "final_clip_id": fin_rec["candidate_id"],
            "candidate_count": cand_count,
            "candidate_idx": cand_idx,
            "hu": plan["hu"],
            "tone_matched": plan["tone_matched"],
            "secondary_split": plan["secondary_split"],
            "init_split_ms": round(init_split_idx / float(sr) * 1000.0, 2),
            "final_split_ms": round(fin_split_idx / float(sr) * 1000.0, 2),
            "init_char": init_rec["char"] if init_rec else "",
            "final_char": fin_rec["char"],
            "duration_ms": round(len(out) / float(sr) * 1000.0, 2),
            "expressiveness": round(
                float(
                    0.5 * (init_rec["rank_score"] if init_rec else fin_rec["rank_score"])
                    + 0.5 * fin_rec["rank_score"]
                ),
                4,
            ),
        }
        return out, sr, meta


# ---------------------------------------------------------------------------
# 4-Slot Multi-Segment Splice Studio Helpers
# ---------------------------------------------------------------------------

_CACHED_SYLLABLE_MAP: dict[str, tuple[str, str]] | None = None

_FINAL_DECOMP_MAP: dict[str, tuple[str, str, str]] = {
    "a": ("", "a", ""),
    "ai": ("", "a", "i"),
    "an": ("", "a", "n"),
    "ang": ("", "a", "ng"),
    "ao": ("", "a", "o"),
    "e": ("", "e", ""),
    "ei": ("", "e", "i"),
    "en": ("", "e", "n"),
    "eng": ("", "e", "ng"),
    "er": ("", "e", "r"),
    "i": ("", "i", ""),
    "ia": ("i", "a", ""),
    "ian": ("i", "a", "n"),
    "iang": ("i", "a", "ng"),
    "iao": ("i", "a", "o"),
    "ie": ("i", "e", ""),
    "in": ("", "i", "n"),
    "ing": ("", "i", "ng"),
    "io": ("i", "o", ""),
    "iong": ("i", "o", "ng"),
    "iu": ("i", "o", "u"),
    "o": ("", "o", ""),
    "ong": ("", "o", "ng"),
    "ou": ("", "o", "u"),
    "u": ("", "u", ""),
    "ua": ("u", "a", ""),
    "uai": ("u", "a", "i"),
    "uan": ("u", "a", "n"),
    "uang": ("u", "a", "ng"),
    "ue": ("v", "e", ""),
    "ueng": ("u", "e", "ng"),
    "ui": ("u", "e", "i"),
    "un": ("u", "e", "n"),
    "uo": ("u", "o", ""),
    "v": ("", "v", ""),
    "van": ("v", "a", "n"),
    "ve": ("v", "e", ""),
    "vn": ("v", "e", "n"),
}


def _get_cached_syllable_map() -> dict[str, tuple[str, str]]:
    global _CACHED_SYLLABLE_MAP
    if _CACHED_SYLLABLE_MAP is None:
        _CACHED_SYLLABLE_MAP = load_syllable_map()
    return _CACHED_SYLLABLE_MAP


def decompose_syllable_parts(
    syllable: str,
    syllables_path: Path | str | None = None,
) -> dict[str, Any]:
    """Decompose a toneless Mandarin syllable into initial, medial, nucleus, coda."""
    raw = (syllable or "").strip().lower().replace("ü", "v").replace("u:", "v")
    raw = "".join(ch for ch in raw if ch.isalpha())
    smap = load_syllable_map(syllables_path) if syllables_path is not None else _get_cached_syllable_map()
    if raw in smap:
        ini, fin = smap[raw]
    else:
        ini, fin = "", raw
    cfin = _canonical_final(ini, fin)
    if cfin in _FINAL_DECOMP_MAP:
        medial, nucleus, coda = _FINAL_DECOMP_MAP[cfin]
    elif fin in _FINAL_DECOMP_MAP:
        medial, nucleus, coda = _FINAL_DECOMP_MAP[fin]
    else:
        medial, nucleus, coda = "", fin, ""
    return {
        "syllable": raw,
        "initial": ini,
        "medial": medial,
        "nucleus": nucleus,
        "coda": coda,
        "final": fin,
        "has_medial": bool(medial),
        "has_coda": bool(coda),
    }


def _compute_peaks_local(audio: np.ndarray, points: int = 180) -> list[float]:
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


def suggest_slot_window(
    mono: np.ndarray,
    sr: int,
    initial: str,
    slot_type: str,
    candidate: dict[str, Any] | None = None,
    pad_ms: float = 120.0,
) -> tuple[float, float, float, float]:
    """Compute (ctx_start_ms, ctx_end_ms, sel_start_ms, sel_end_ms) for inserting a clip into a slot."""
    total_ms = (len(mono) / float(sr) * 1000.0) if sr > 0 else 0.0
    if total_ms <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    has_bounds = (
        isinstance(candidate, dict)
        and candidate.get("start_ms") is not None
        and candidate.get("end_ms") is not None
    )
    if has_bounds:
        c_s = max(0.0, min(total_ms, float(candidate["start_ms"])))
        c_e = max(c_s, min(total_ms, float(candidate["end_ms"])))
        if c_e - c_s < 5.0:
            c_s, c_e = 0.0, total_ms
            ctx_s, ctx_e = 0.0, total_ms
        else:
            ctx_s = max(0.0, c_s - max(0.0, pad_ms))
            ctx_e = min(total_ms, c_e + max(0.0, pad_ms))
    else:
        c_s, c_e = 0.0, total_ms
        ctx_s, ctx_e = 0.0, total_ms

    dur_ms = max(1.0, c_e - c_s)
    ini = (initial or "").strip().lower()
    slot = (slot_type or "vowel").strip().lower()

    # Estimate split relative to clip [c_s, c_e]
    s_idx = max(0, min(len(mono), int(round(c_s / 1000.0 * sr))))
    e_idx = max(s_idx + 1, min(len(mono), int(round(c_e / 1000.0 * sr))))
    sub = mono[s_idx:e_idx]
    split_rel_ms: float
    if not ini:
        lead_idx = _detect_leading_silence_sample(sub, sr, rel_thresh_db=-34.0, max_skip_ms=80.0)
        split_rel_ms = lead_idx / float(sr) * 1000.0
    else:
        used_aligner = False
        if isinstance(candidate, dict) and candidate.get("fin_start_ms") is not None and has_bounds:
            try:
                rel_f = float(candidate["fin_start_ms"]) - c_s
                lo_p, hi_p = _initial_prior_ms(ini)
                if ini in _UNASP_STOPS and lo_p <= rel_f <= hi_p:
                    split_rel_ms = rel_f
                    used_aligner = True
                elif ini not in _UNASP_STOPS and 15.0 <= rel_f <= min(dur_ms - 30.0, 0.72 * dur_ms):
                    if (0.60 * lo_p) <= rel_f <= (1.25 * hi_p):
                        split_rel_ms = rel_f
                        used_aligner = True
            except (TypeError, ValueError):
                used_aligner = False
        if not used_aligner:
            split_idx = _compute_split_sample_dsp(sub, sr, ini)
            split_rel_ms = split_idx / float(sr) * 1000.0

    split_ms = max(c_s, min(c_e, c_s + split_rel_ms))

    if slot == "initial":
        if ini:
            lo_p, hi_p = _initial_prior_ms(ini)
            lead_sub = _detect_leading_silence_sample(
                sub,
                sr,
                rel_thresh_db=-34.0 if ini in (_AFFRICATES | _STOPS) else -38.0,
                max_skip_ms=28.0,
            )
            sel_s = c_s + (lead_sub / float(sr) * 1000.0 if (dur_ms - lead_sub / sr * 1000.0) > 35.0 else 0.0)
            if ini in _UNASP_STOPS:
                sel_e = min(c_e, max(sel_s + lo_p, min(sel_s + hi_p, split_ms + 4.0)))
            else:
                sel_e = min(c_e, max(sel_s + 28.0, split_ms + 8.0))
        else:
            sel_s = c_s
            sel_e = min(c_e, c_s + min(65.0, max(25.0, dur_ms * 0.40)))
    elif slot == "medial":
        if ini:
            sel_s = max(c_s, split_ms - 8.0)
            sel_e = min(c_e, max(sel_s + 45.0, split_ms + min(80.0, dur_ms * 0.35)))
        else:
            sel_s = c_s + min(dur_ms * 0.10, 20.0)
            sel_e = min(c_e, max(sel_s + 45.0, sel_s + min(85.0, dur_ms * 0.40)))
    elif slot == "coda":
        sel_s = max(c_s, c_e - max(45.0, dur_ms * 0.40))
        sel_e = c_e
    else:
        # 'vowel' / 'final'
        if not ini:
            sel_s = min(c_e - 30.0, split_ms) if dur_ms > 40.0 else c_s
            if dur_ms > 260.0:
                sel_e = min(c_e, sel_s + _MAX_ZERO_INIT_FINAL_MS)
            else:
                sel_e = c_e
        else:
            sel_s = max(c_s, split_ms - 6.0)
            sel_e = c_e

    sel_s = max(ctx_s, min(ctx_e, sel_s))
    sel_e = max(ctx_s, min(ctx_e, sel_e))
    if sel_e <= sel_s + 10.0:
        sel_s = max(ctx_s, min(ctx_e - 10.0, c_s))
        sel_e = min(ctx_e, max(sel_s + 10.0, c_e))
    return (round(ctx_s, 2), round(ctx_e, 2), round(sel_s, 2), round(sel_e, 2))


def splice_multi_segments(
    segment_specs: list[dict[str, Any]],
    loader_fn: Callable[[dict[str, Any]], tuple[np.ndarray, int]],
) -> tuple[np.ndarray, int]:
    """Splice 1..4 arbitrary user-trimmed segments with per-segment gain and cosine crossfade."""
    active_specs = [
        sp for sp in (segment_specs or [])
        if isinstance(sp, dict) and sp.get("enabled", True) and (sp.get("clip_id") or sp.get("wav_path"))
    ]
    if not active_specs:
        raise ValueError("至少需要启用一个有效的音节槽位片段。")
    if len(active_specs) > 4:
        active_specs = active_specs[:4]

    target_sr = 44100
    chunks: list[tuple[np.ndarray, float, str]] = []

    for idx, spec in enumerate(active_specs):
        mono, sr = loader_fn(spec)
        if sr <= 0 or len(mono) == 0:
            continue
        if idx == 0:
            target_sr = int(sr)
        elif int(sr) != target_sr:
            mono = _resample_linear(mono, int(sr), target_sr)

        total_ms = len(mono) / float(target_sr) * 1000.0
        s_ms = max(0.0, min(total_ms, float(spec.get("start_ms", 0.0))))
        e_ms = max(s_ms, min(total_ms, float(spec.get("end_ms", total_ms))))
        s_idx = max(0, min(len(mono), int(round(s_ms / 1000.0 * target_sr))))
        e_idx = max(s_idx, min(len(mono), int(round(e_ms / 1000.0 * target_sr))))
        if e_idx <= s_idx:
            continue

        seg = mono[s_idx:e_idx].astype(np.float32, copy=True)
        seg -= np.mean(seg)
        gain = float(np.clip(float(spec.get("gain", 1.0) or 1.0), 0.1, 2.0))
        seg *= gain
        cf_ms = float(np.clip(float(spec.get("crossfade_ms", 10.0) if spec.get("crossfade_ms") is not None else 10.0), 0.0, 30.0))
        slot = str(spec.get("slot") or "").strip().lower()
        chunks.append((seg, cf_ms, slot))

    if not chunks:
        raise ValueError("所选槽位区间均为空音频，请调整选区范围。")

    out = chunks[0][0]
    first_slot = chunks[0][2]
    for seg, cf_ms, _ in chunks[1:]:
        if cf_ms <= 0.2:
            out = np.concatenate([out, seg]).astype(np.float32, copy=False)
        else:
            ov = max(2, int(round(cf_ms / 1000.0 * target_sr)))
            out = _cosine_crossfade(out, seg, ov)

    fade_in_ms = 0.0 if first_slot == "initial" else 3.0
    out = _apply_edge_fades(out, target_sr, fade_in_ms=fade_in_ms, fade_out_ms=12.0)
    out = _normalize_rms_peak(out, target_rms_db=-16.0, peak_limit_db=-1.0)
    return out.astype(np.float32, copy=False), target_sr


def _empty_slot_dict(slot_name: str) -> dict[str, Any]:
    return {
        "slot": slot_name,
        "enabled": False,
        "clip_id": None,
        "text": "",
        "pinyin_tone": "",
        "ctx_start_ms": 0.0,
        "ctx_end_ms": 0.0,
        "start_ms": 0.0,
        "end_ms": 0.0,
        "gain": 1.0,
        "crossfade_ms": 10.0,
        "peaks": [],
    }


def recommend_slots_for_syllable(
    synth: Any,
    syllable: str,
    tone: str | int = "1",
    peaks_points: int = 180,
) -> dict[str, dict[str, Any]]:
    """Build default 4-slot recommendation dicts for a target syllable and tone."""
    slots: dict[str, dict[str, Any]] = {
        "initial": _empty_slot_dict("initial"),
        "medial": _empty_slot_dict("medial"),
        "vowel": _empty_slot_dict("vowel"),
        "coda": _empty_slot_dict("coda"),
    }
    clean_syl = (syllable or "").strip().lower().replace("ü", "v").replace("u:", "v")
    tone_str = str(tone).strip() if tone is not None else "1"
    if tone_str not in ("1", "2", "3", "4", "5"):
        tone_str = "1"

    splicer = synth._get_splicer()
    plans = splicer.get_candidates(clean_syl, target_tone=tone_str, top_k=3)
    if not plans:
        return slots
    plan = plans[0]
    target_init = plan["target_init"]
    cf_ms = _crossfade_ms_for_initial(target_init)

    def _fill(slot_name: str, rec: dict[str, Any], gain: float, slot_cf_ms: float) -> dict[str, Any]:
        raw = rec["item"]
        mono, sr = synth._load_wav(raw["wav_path"])
        ctx_s, ctx_e, sel_s, sel_e = suggest_slot_window(
            mono, sr, rec["initial"], slot_name, candidate=raw
        )
        cs_i = max(0, min(len(mono), int(round(ctx_s / 1000.0 * sr))))
        ce_i = max(cs_i + 1, min(len(mono), int(round(ctx_e / 1000.0 * sr))))
        peaks = _compute_peaks_local(mono[cs_i:ce_i], points=peaks_points)
        return {
            "slot": slot_name,
            "enabled": True,
            "clip_id": rec["candidate_id"],
            "text": rec["char"] or rec["syllable"],
            "pinyin_tone": rec["pinyin_tone"],
            "ctx_start_ms": ctx_s,
            "ctx_end_ms": ctx_e,
            "start_ms": sel_s,
            "end_ms": sel_e,
            "gain": round(float(gain), 2),
            "crossfade_ms": round(float(slot_cf_ms), 1),
            "peaks": peaks,
        }

    if plan.get("init_rec") is not None:
        init_gain = 0.72 if target_init in _UNVOICED_SUPPRESS else (1.0 if target_init in _SONORANTS else 0.85)
        slots["initial"] = _fill("initial", plan["init_rec"], gain=init_gain, slot_cf_ms=cf_ms)

    if plan.get("medial_rec") is not None:
        slots["medial"] = _fill("medial", plan["medial_rec"], gain=0.90, slot_cf_ms=_CROSSFADE_SMOOTH_MS)

    if plan.get("final_rec") is not None:
        slots["vowel"] = _fill("vowel", plan["final_rec"], gain=1.0, slot_cf_ms=cf_ms)

    return slots
