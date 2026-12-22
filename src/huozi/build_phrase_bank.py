"""Build a pure-pinyin 2-4 char continuous phrase index without pre-writing WAVs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pypinyin import Style, pinyin as pypinyin_func

from ..aligner.engine import ForcedAligner
from ..aligner.pinyin_utils import DEFAULT_SYLLABLES_PATH, SyllableTable, resolve_syllables
from ..aligner.slice_aligner import _load_manifest_map
from .build_tonal_bank import DEFAULT_REJECTED_IDS, _load_id_set, _resolve_ogg_or_wav, normalize_tonal_pinyin

MODAL_WILDCARD_SYLS = frozenset(
    {
        "a", "o", "e", "ei", "ao", "en",
        "ba", "la", "ma", "na", "ne", "ya", "wa", "yo",
        "le", "de", "men", "zhe", "hai", "he", "huo",
    }
)


def normalize_phrase_tonal_key(py_tones: list[str]) -> str:
    """Normalize modal/light-tone syllables in a tonal phrase key to '<syl>*' wildcards."""
    out: list[str] = []
    for pt in py_tones:
        base = pt[:-1] if pt and pt[-1].isdigit() else pt
        out.append(f"{base}*" if base in MODAL_WILDCARD_SYLS else pt)
    return "_".join(out)


def _phrase_expressiveness(
    mono: np.ndarray,
    sr: int,
    start_ms: float,
    end_ms: float,
    min_conf: float,
    length: int,
) -> float:
    s_idx = max(0, int(round(start_ms / 1000.0 * sr)))
    e_idx = min(len(mono), int(round(end_ms / 1000.0 * sr)))
    seg = mono[s_idx:e_idx]
    if len(seg) < int(0.06 * sr):
        return 0.0

    dur_ms = len(seg) / sr * 1000.0
    ideal_min = length * 130.0
    ideal_max = length * 340.0
    if ideal_min <= dur_ms <= ideal_max:
        dur_score = 1.0
    elif dur_ms < ideal_min:
        dur_score = max(0.2, dur_ms / max(1.0, ideal_min))
    else:
        dur_score = max(0.3, 1.0 - (dur_ms - ideal_max) / 600.0)

    win = max(1, int(0.020 * sr))
    hop = max(1, int(0.010 * sr))
    frames_rms = []
    f0_list = []
    min_lag = max(1, int(sr / 420.0))
    max_lag = min(win - 1, int(sr / 85.0))

    for p in range(0, len(seg) - win + 1, hop):
        fr = seg[p : p + win]
        rms = float(np.sqrt(np.mean(fr * fr) + 1e-12))
        frames_rms.append(rms)
        if rms > 0.02 and max_lag > min_lag:
            fr_zm = fr - np.mean(fr)
            ac = np.correlate(fr_zm, fr_zm, mode="full")[win - 1 :]
            if ac[0] > 1e-8:
                ac_norm = ac / ac[0]
                ac_seg = ac_norm[min_lag : max_lag + 1]
                best_idx = int(np.argmax(ac_seg))
                if ac_seg[best_idx] > 0.35:
                    f0_list.append(sr / float(min_lag + best_idx))

    if len(frames_rms) >= 2:
        p90 = float(np.percentile(frames_rms, 90))
        p25 = float(np.percentile(frames_rms, 25))
        dyn_score = min(1.0, np.log1p(p90 / max(p25, 1e-4)) / 2.2)
    else:
        dyn_score = 0.3

    if len(f0_list) >= 2:
        med_f0 = float(np.median(f0_list))
        f0_height = min(1.0, max(0.0, (med_f0 - 110.0) / 170.0))
        f0_span_st = 12.0 * float(np.log2(max(f0_list) / max(1.0, min(f0_list))))
        f0_score = 0.55 * f0_height + 0.45 * min(1.0, f0_span_st / 8.0)
    else:
        f0_score = 0.25

    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))
    bright_score = min(1.0, max(0.0, (centroid - 700.0) / 2200.0))

    conf_gate = min(1.0, max(0.4, min_conf))
    raw = conf_gate * (0.30 * f0_score + 0.25 * dyn_score + 0.25 * dur_score + 0.20 * bright_score)
    return round(float(min(1.0, max(0.0, raw))), 4)


def build_phrase_bank(
    annotations_dir: Path,
    manifest_path: Path,
    out_path: Path,
    syllables_path: Path = DEFAULT_SYLLABLES_PATH,
    min_quality: int = 3,
    min_confidence: float = 0.55,
    max_gap_ms: float = 60.0,
    top_k: int = 5,
    device: str | None = None,
) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    table = SyllableTable(syllables_path)
    manifest_map = _load_manifest_map(manifest_path)
    aligner = ForcedAligner(device=device)

    bank_dir = out_path.parent
    bl_pids = _load_id_set(bank_dir / "blacklist.json", "phrase_ids")
    app_pids = _load_id_set(bank_dir / "approved.json", "phrase_ids") - bl_pids
    trims_path = bank_dir / "custom_trims.json"
    custom_trims: dict[str, dict[str, float]] = (
        json.loads(trims_path.read_text(encoding="utf-8")) if trims_path.exists() else {}
    )

    by_pinyin_tone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pinyin_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_raw_phrases = 0
    su_meme_raw_phrases = 0
    mp_raw_phrases = 0

    for ann_file in sorted(annotations_dir.glob("*_annotations.json")):
        payload = json.loads(ann_file.read_text(encoding="utf-8"))
        annotations = payload.get("annotations", payload) if isinstance(payload, dict) else payload

        for ann in annotations:
            if not ann.get("usable", False) or int(ann.get("quality_rating", 0)) < min_quality:
                continue
            transcript = ann.get("transcript_zh", "").strip()
            if not transcript:
                continue

            wav_path = _resolve_ogg_or_wav(ann, manifest_map, repo_root)
            if wav_path is None or not wav_path.exists():
                continue

            chars = [ch for ch in transcript if "\u4e00" <= ch <= "\u9fff"]
            if len(chars) < 2:
                continue

            py_ctx = pypinyin_func(
                "".join(chars),
                style=Style.TONE3,
                neutral_tone_with_five=True,
                v_to_u=False,
                heteronym=False,
            )
            tones_ctx = [normalize_tonal_pinyin(p[0]) for p in py_ctx]

            items = resolve_syllables(transcript, ann.get("pinyin"), table)
            aligned = aligner.align_syllables(wav_path, items)
            if len(aligned) < 2:
                continue

            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            seg_dur_ms = len(mono) / sr * 1000.0
            seg_id = ann["segment_id"]
            quality = int(ann.get("quality_rating", 3))
            ann_tones = ann.get("pinyin_tone") or []
            is_su = seg_id.startswith("SU")
            is_mp = seg_id.startswith("MP")
            is_priority = is_su or is_mp
            source_tag = "su_meme" if is_su else ("modal_particle" if is_mp else Path(wav_path).parent.name)

            for L in (2, 3, 4):
                for i in range(0, len(aligned) - L + 1):
                    window = aligned[i : i + L]
                    # Must be contiguous character indices
                    if any(window[k].index != window[0].index + k for k in range(L)):
                        continue
                    # Confidence check
                    min_c = min(w.confidence for w in window)
                    if min_c < min_confidence:
                        continue
                    # Reject if any constituent slice was blacklisted
                    if any(f"{w.syllable}__{seg_id}_idx{w.index}" in DEFAULT_REJECTED_IDS for w in window):
                        continue
                    # Internal pause check
                    if any(window[k + 1].start_ms - window[k].end_ms > max_gap_ms for k in range(L - 1)):
                        continue

                    start_ms = window[0].start_ms
                    end_ms = window[-1].end_ms
                    if end_ms - start_ms < L * 50.0:
                        continue

                    prev_end_ms = aligned[i - 1].end_ms if i > 0 else 0.0
                    next_start_ms = aligned[i + L].start_ms if (i + L) < len(aligned) else seg_dur_ms

                    py_tones = []
                    py_bases = []
                    for w in window:
                        if 0 <= w.index < len(ann_tones):
                            tone_digit = normalize_tonal_pinyin(ann_tones[w.index])[0][-1]
                        else:
                            tone_digit = tones_ctx[w.index][0][-1] if 0 <= w.index < len(tones_ctx) else "5"
                        py_tones.append(f"{w.syllable}{tone_digit}")
                        py_bases.append(w.syllable)

                    phrase_id = f"phr_{L}_{seg_id}_idx{window[0].index}_{window[-1].index}"
                    if phrase_id in bl_pids:
                        continue
                    if phrase_id in custom_trims:
                        start_ms = max(0.0, float(custom_trims[phrase_id]["start_ms"]))
                        end_ms = min(seg_dur_ms, float(custom_trims[phrase_id]["end_ms"]))

                    expr = _phrase_expressiveness(mono, sr, start_ms, end_ms, min_c, L)
                    if phrase_id in app_pids:
                        expr = round(min(1.0, expr + 0.25), 4)
                    rank_score = round(expr + (0.35 if is_priority else 0.0), 4)
                    source_zh = "".join(w.char for w in window)
                    score = round(
                        quality * 15.0
                        + min_c * 15.0
                        + expr * 20.0
                        + (15.0 if is_priority else 0.0)
                        + (50.0 if phrase_id in app_pids else 0.0),
                        2,
                    )

                    entry = {
                        "phrase_id": phrase_id,
                        "length": L,
                        "wav_path": str(wav_path.resolve()),
                        "start_ms": round(start_ms, 2),
                        "end_ms": round(end_ms, 2),
                        "last_fin_start_ms": round(window[-1].final_start_ms, 2),
                        "prev_end_ms": round(prev_end_ms, 2),
                        "next_start_ms": round(next_start_ms, 2),
                        "source_zh": source_zh,
                        "pinyin_tone": normalize_phrase_tonal_key(py_tones),
                        "pinyin_base": "_".join(py_bases),
                        "expressiveness": expr,
                        "rank_score": rank_score,
                        "score": score,
                        "source_tag": source_tag,
                        "approved": phrase_id in app_pids,
                        "custom_trimmed": phrase_id in custom_trims,
                    }
                    by_pinyin_tone[entry["pinyin_tone"]].append(entry)
                    by_pinyin_base[entry["pinyin_base"]].append(entry)
                    total_raw_phrases += 1
                    if is_su:
                        su_meme_raw_phrases += 1
                    elif is_mp:
                        mp_raw_phrases += 1

    def _top_k(d: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
        return {
            k: sorted(
                v,
                key=lambda x: (1 if x.get("approved") else 0, x.get("rank_score", x["expressiveness"]), x["score"]),
                reverse=True,
            )[:top_k]
            for k, v in sorted(d.items())
        }

    tonal_dict = _top_k(by_pinyin_tone)
    base_dict = _top_k(by_pinyin_base)

    def _count_by_len(d: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
        counts = {"2": 0, "3": 0, "4": 0}
        for k in d:
            L = str(len(k.split("_")))
            if L in counts:
                counts[L] += 1
        return counts

    out_payload = {
        "stats": {
            "total_raw_phrases": total_raw_phrases,
            "su_meme_raw_phrases": su_meme_raw_phrases,
            "mp_raw_phrases": mp_raw_phrases,
            "su_meme_tonal_keys": sum(1 for v in tonal_dict.values() if any(x.get("source_tag") == "su_meme" for x in v)),
            "su_meme_toneless_keys": sum(1 for v in base_dict.values() if any(x.get("source_tag") == "su_meme" for x in v)),
            "mp_tonal_keys": sum(1 for v in tonal_dict.values() if any(x.get("source_tag") == "modal_particle" for x in v)),
            "mp_toneless_keys": sum(1 for v in base_dict.values() if any(x.get("source_tag") == "modal_particle" for x in v)),
            "unique_tonal_keys": len(tonal_dict),
            "unique_toneless_keys": len(base_dict),
            "tonal_by_length": _count_by_len(tonal_dict),
            "toneless_by_length": _count_by_len(base_dict),
            "top_k": top_k,
        },
        "by_pinyin_tone": tonal_dict,
        "by_pinyin_base": base_dict,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    st = out_payload["stats"]
    print(
        f"Phrase bank built -> {out_path}\n"
        f"  Raw continuous phrases: {st['total_raw_phrases']}\n"
        f"  Tonal keys: {st['unique_tonal_keys']} {st['tonal_by_length']}\n"
        f"  Toneless keys: {st['unique_toneless_keys']} {st['toneless_by_length']}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pure-pinyin 2-4 char continuous phrase bank.")
    parser.add_argument("--annotations-dir", type=Path, default=Path("work/annotations"))
    parser.add_argument("--manifest", type=Path, default=Path("work/segments_ogg_manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("output/huozi_bank/phrase_index.json"))
    parser.add_argument("--syllables", type=Path, default=DEFAULT_SYLLABLES_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.exists() else Path("work/segments_manifest.json")

    build_phrase_bank(
        annotations_dir=args.annotations_dir,
        manifest_path=manifest,
        out_path=args.out,
        syllables_path=args.syllables,
        top_k=args.top_k,
        device=args.device,
    )


if __name__ == "__main__":
    main()
