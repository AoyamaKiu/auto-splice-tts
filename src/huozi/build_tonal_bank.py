"""Build a 3-tier tonal index (char+tone, pinyin+tone, base pinyin) for dynamic OGG slicing."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from pypinyin import Style, pinyin as pypinyin_func

from ..aligner.engine import ForcedAligner
from ..aligner.pinyin_utils import DEFAULT_SYLLABLES_PATH, SyllableTable, normalize_pinyin, resolve_syllables
from ..aligner.slice_aligner import _load_manifest_map, _resolve_wav_path, _trim_silence_bounds, _trim_trailing_tail

DEFAULT_REJECTED_IDS = {
    "chang__EP9_seg0005_idx71",
    "deng__EP1_seg0010_idx31",
    "en__EP4_seg0006_idx0",
    "fang__EP8_seg0006_idx93",
    "mai__EP8_seg0005_idx61",
    "man__EP9_seg0001_idx24",
    "men__EP9_seg0015_idx5",
    "qu__EP3_seg0001_idx77",
    "shuai__EP6_seg0008_idx78",
    "za__EP1_seg0001_idx24",
}

DEFAULT_BLACKLIST_PATH = Path("output/huozi_bank/blacklist.json")
DEFAULT_APPROVED_PATH = Path("output/huozi_bank/approved.json")
DEFAULT_CUSTOM_TRIMS_PATH = Path("output/huozi_bank/custom_trims.json")
_LIGHT_FUNCTION_SYLS = {"men", "de", "le", "ba", "ne", "ma", "a", "ya", "wa", "na", "la", "zi"}


def normalize_tonal_pinyin(raw: str) -> tuple[str, str]:
    """Return (pinyin_tone, pinyin_base), e.g. ('lv3', 'lv') or ('zi5', 'zi')."""
    s = raw.strip().lower().replace("ü", "v").replace("u:", "v")
    m = re.search(r"([1-5])$", s)
    tone = m.group(1) if m else "5"
    base = normalize_pinyin(s)
    return f"{base}{tone}", base


def _compute_expressiveness_arr(
    seg: np.ndarray,
    sr: int,
    confidence: float,
    is_light: bool = False,
) -> float:
    """Compute acoustic expressiveness score in [0, 1] from an in-memory audio slice."""
    if len(seg) < int(0.04 * sr):
        return 0.0

    duration_ms = len(seg) / sr * 1000.0
    if is_light:
        if 80.0 <= duration_ms <= 185.0:
            dur_score = 1.0
        elif duration_ms < 80.0:
            dur_score = max(0.2, duration_ms / 80.0)
        else:
            dur_score = max(0.05, 1.0 - (duration_ms - 185.0) / 160.0)
    else:
        if 180.0 <= duration_ms <= 420.0:
            dur_score = 1.0
        elif duration_ms < 180.0:
            dur_score = max(0.0, (duration_ms - 60.0) / 120.0)
        else:
            dur_score = max(0.25, 1.0 - (duration_ms - 420.0) / 600.0)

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
    elif len(f0_list) == 1:
        f0_score = min(1.0, max(0.0, (f0_list[0] - 110.0) / 170.0)) * 0.6
    else:
        f0_score = 0.2

    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))
    bright_score = min(1.0, max(0.0, (centroid - 700.0) / 2200.0))

    conf_gate = min(1.0, max(0.25, confidence))
    raw_expr = conf_gate * (0.30 * f0_score + 0.25 * dyn_score + 0.25 * dur_score + 0.20 * bright_score)
    return round(float(min(1.0, max(0.0, raw_expr))), 4)


def _load_id_set(path: Path | None, key: str = "candidate_ids") -> set[str]:
    if not path or not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if key in data:
        return set(data[key])
    sels = data.get("selections", {})
    out: set[str] = set()
    if isinstance(sels, dict):
        for val in sels.values():
            if isinstance(val, str):
                out.add(val)
            elif isinstance(val, dict) and val.get("best"):
                out.add(val["best"])
    return out


def _resolve_ogg_or_wav(
    ann: dict[str, Any],
    manifest_map: dict[str, str],
    base_dir: Path,
) -> Path | None:
    seg_id = ann.get("segment_id", "")
    if seg_id in manifest_map:
        p = Path(manifest_map[seg_id])
        if p.is_absolute() and p.exists():
            return p
        rel = base_dir / p
        if rel.exists():
            return rel
    return _resolve_wav_path(ann, manifest_map, base_dir)


def build_tonal_bank(
    annotations_dir: Path,
    manifest_path: Path,
    out_path: Path,
    selections_path: Path | None = None,
    syllables_path: Path = DEFAULT_SYLLABLES_PATH,
    min_quality: int = 3,
    min_syllable_ms: float = 45.0,
    pad_before_ms: float = 25.0,
    pad_after_ms: float = 25.0,
    top_k: int = 8,
    device: str | None = None,
) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    table = SyllableTable(syllables_path)
    manifest_map = _load_manifest_map(manifest_path)
    aligner = ForcedAligner(device=device)

    bank_dir = out_path.parent
    bank_dir.mkdir(parents=True, exist_ok=True)
    bl_path = bank_dir / "blacklist.json"
    app_path = bank_dir / "approved.json"
    trims_path = bank_dir / "custom_trims.json"

    for p, default_obj in (
        (bl_path, {"candidate_ids": [], "phrase_ids": []}),
        (app_path, {"candidate_ids": [], "phrase_ids": []}),
        (trims_path, {}),
    ):
        if not p.exists():
            p.write_text(json.dumps(default_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    rejected_ids = set(DEFAULT_REJECTED_IDS) | _load_id_set(bl_path, "candidate_ids")
    boost_ids = (_load_id_set(selections_path) | _load_id_set(app_path, "candidate_ids")) - rejected_ids
    custom_trims: dict[str, dict[str, float]] = json.loads(trims_path.read_text(encoding="utf-8"))

    by_char_tone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pinyin_tone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_pinyin_base: dict[str, list[dict[str, Any]]] = defaultdict(list)

    excluded_count = 0
    indexed_count = 0
    unique_chars: set[str] = set()

    for ann_file in sorted(annotations_dir.glob("*_annotations.json")):
        payload = json.loads(ann_file.read_text(encoding="utf-8"))
        annotations = payload.get("annotations", payload) if isinstance(payload, dict) else payload

        for ann in annotations:
            if not ann.get("usable", False):
                continue
            quality = int(ann.get("quality_rating", 0))
            if quality < min_quality:
                continue
            transcript = ann.get("transcript_zh", "").strip()
            if not transcript:
                continue

            audio_path = _resolve_ogg_or_wav(ann, manifest_map, repo_root)
            if audio_path is None or not audio_path.exists():
                continue

            chars = [ch for ch in transcript if "\u4e00" <= ch <= "\u9fff"]
            if not chars:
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
            seg_id = ann["segment_id"]
            is_su = seg_id.startswith("SU")
            is_mp = seg_id.startswith("MP")
            is_priority = is_su or is_mp
            source_tag = "su_meme" if is_su else ("modal_particle" if is_mp else Path(audio_path).parent.name)
            ann_tones = ann.get("pinyin_tone") or []

            audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            total_ms = len(mono) / sr * 1000.0
            highlights = set(ann.get("highlight_indices", []))

            if is_mp and len(items) == 1 and items[0][1] is not None:
                ch, info = items[0]
                assert info is not None
                cid = f"{info.syllable}__{seg_id}_idx0"
                if cid in rejected_ids:
                    excluded_count += 1
                    continue
                if cid in custom_trims:
                    slice_start_ms = max(0.0, float(custom_trims[cid]["start_ms"]))
                    slice_end_ms = min(total_ms, float(custom_trims[cid]["end_ms"]))
                else:
                    slice_start_ms, slice_end_ms = _trim_silence_bounds(mono, sr)
                s_idx = int(round(slice_start_ms / 1000.0 * sr))
                e_idx = int(round(slice_end_ms / 1000.0 * sr))
                if e_idx <= s_idx:
                    continue
                dur_ms = round((e_idx - s_idx) / sr * 1000.0, 2)
                if ann_tones:
                    pinyin_tone, _ = normalize_tonal_pinyin(ann_tones[0])
                    tone_digit = pinyin_tone[-1]
                else:
                    tone_digit = tones_ctx[0][0][-1] if tones_ctx else "5"
                    pinyin_tone = f"{info.syllable}{tone_digit}"
                is_light = (tone_digit == "5") or (info.syllable in _LIGHT_FUNCTION_SYLS)
                is_hl = 0 in highlights
                conf = 0.99
                expr = _compute_expressiveness_arr(mono[s_idx:e_idx], sr, conf, is_light=is_light)
                if cid in boost_ids:
                    expr = round(min(1.0, expr + 0.25), 4)
                rank_score = round(expr + 0.10, 4)
                score = (
                    quality * 20.0
                    + (15.0 if is_hl else 0.0)
                    + conf * 15.0
                    + min(dur_ms, 250.0) / 250.0 * 10.0
                    + 10.0
                    + (50.0 if cid in boost_ids else 0.0)
                )
                fin_start = round(slice_start_ms + (min(dur_ms * 0.2, 40.0) if info.initial else 0.0), 2)
                entry = {
                    "candidate_id": cid,
                    "wav_path": str(audio_path.resolve()),
                    "start_ms": round(slice_start_ms, 2),
                    "end_ms": round(slice_end_ms, 2),
                    "fin_start_ms": fin_start,
                    "prev_end_ms": 0.0,
                    "next_start_ms": round(total_ms, 2),
                    "duration_ms": dur_ms,
                    "score": round(score, 2),
                    "expressiveness": expr,
                    "rank_score": rank_score,
                    "source_tag": source_tag,
                    "char": ch,
                    "pinyin_tone": pinyin_tone,
                    "pinyin_base": info.syllable,
                    "context_zh": transcript,
                    "is_highlight": is_hl,
                    "approved": cid in boost_ids,
                    "custom_trimmed": cid in custom_trims,
                }
                if ch:
                    unique_chars.add(ch)
                    by_char_tone[f"{ch}_{pinyin_tone}"].append(entry)
                by_pinyin_tone[pinyin_tone].append(entry)
                by_pinyin_base[info.syllable].append(entry)
                indexed_count += 1
                continue

            aligned = aligner.align_syllables(audio_path, items)
            if not aligned:
                continue

            for i, al in enumerate(aligned):
                if al.end_ms - al.start_ms < min_syllable_ms:
                    continue

                cid = f"{al.syllable}__{seg_id}_idx{al.index}"
                if cid in rejected_ids:
                    excluded_count += 1
                    continue

                left_bound = aligned[i - 1].end_ms + 5.0 if i > 0 else 0.0
                right_bound = aligned[i + 1].start_ms - 5.0 if i + 1 < len(aligned) else total_ms

                if cid in custom_trims:
                    slice_start_ms = max(0.0, float(custom_trims[cid]["start_ms"]))
                    slice_end_ms = min(total_ms, float(custom_trims[cid]["end_ms"]))
                else:
                    slice_start_ms = max(0.0, min(al.start_ms, max(al.start_ms - pad_before_ms, left_bound)))
                    raw_end_ms = min(total_ms, max(al.end_ms, min(al.end_ms + pad_after_ms, right_bound)))
                    slice_end_ms, _ = _trim_trailing_tail(
                        mono,
                        sr,
                        slice_start_ms=slice_start_ms,
                        slice_end_ms=raw_end_ms,
                        fin_start_ms=al.final_start_ms,
                        fin_end_ms=min(al.final_end_ms, raw_end_ms),
                    )

                s_idx = int(round(slice_start_ms / 1000.0 * sr))
                e_idx = int(round(slice_end_ms / 1000.0 * sr))
                if e_idx <= s_idx:
                    continue

                dur_ms = round((e_idx - s_idx) / sr * 1000.0, 2)
                if 0 <= al.index < len(ann_tones):
                    tone_digit = normalize_tonal_pinyin(ann_tones[al.index])[0][-1]
                else:
                    tone_digit = tones_ctx[al.index][0][-1] if 0 <= al.index < len(tones_ctx) else "5"
                pinyin_tone = f"{al.syllable}{tone_digit}"
                is_light = (tone_digit == "5") or (al.syllable in _LIGHT_FUNCTION_SYLS)
                is_hl = al.index in highlights

                expr = _compute_expressiveness_arr(mono[s_idx:e_idx], sr, al.confidence, is_light=is_light)
                if cid in boost_ids:
                    expr = round(min(1.0, expr + 0.25), 4)
                rank_score = round(expr + (0.10 if is_priority else 0.0), 4)

                score = (
                    quality * 20.0
                    + (15.0 if is_hl else 0.0)
                    + max(0.0, min(1.0, al.confidence)) * 15.0
                    + min(dur_ms, 250.0) / 250.0 * 10.0
                    + (10.0 if is_priority else 0.0)
                    + (50.0 if cid in boost_ids else 0.0)
                )

                ctx_s = max(0, al.index - 3)
                ctx_e = min(len(transcript), al.index + 4)

                entry = {
                    "candidate_id": cid,
                    "wav_path": str(audio_path.resolve()),
                    "start_ms": round(slice_start_ms, 2),
                    "end_ms": round(slice_end_ms, 2),
                    "fin_start_ms": round(al.final_start_ms, 2),
                    "prev_end_ms": round(left_bound, 2),
                    "next_start_ms": round(right_bound, 2),
                    "duration_ms": dur_ms,
                    "score": round(score, 2),
                    "expressiveness": expr,
                    "rank_score": rank_score,
                    "source_tag": source_tag,
                    "char": al.char,
                    "pinyin_tone": pinyin_tone,
                    "pinyin_base": al.syllable,
                    "context_zh": transcript[ctx_s:ctx_e],
                    "is_highlight": is_hl,
                    "approved": cid in boost_ids,
                    "custom_trimmed": cid in custom_trims,
                }

                if al.char:
                    unique_chars.add(al.char)
                    by_char_tone[f"{al.char}_{pinyin_tone}"].append(entry)
                by_pinyin_tone[pinyin_tone].append(entry)
                by_pinyin_base[al.syllable].append(entry)
                indexed_count += 1

    def _top_k_dict(d: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = {}
        for k, v in sorted(d.items()):
            by_score = sorted(v, key=lambda x: (1 if x.get("approved") else 0, x["score"]), reverse=True)[:top_k]
            by_expr = sorted(
                v,
                key=lambda x: (1 if x.get("approved") else 0, x.get("rank_score", x["expressiveness"]), x["score"]),
                reverse=True,
            )[:top_k]
            seen: dict[str, dict[str, Any]] = {}
            for item in by_expr + by_score:
                seen.setdefault(item["candidate_id"], item)
            result[k] = list(seen.values())[: max(top_k, 8)]
        return result

    out_payload = {
        "stats": {
            "total_candidates_indexed": indexed_count,
            "excluded_rejected_count": excluded_count,
            "unique_char_tones": len(by_char_tone),
            "unique_chars": len(unique_chars),
            "unique_pinyin_tones": len(by_pinyin_tone),
            "unique_pinyin_bases": len(by_pinyin_base),
            "top_k": top_k,
            "dynamic_slicing": True,
        },
        "by_char_tone": _top_k_dict(by_char_tone),
        "by_pinyin_tone": _top_k_dict(by_pinyin_tone),
        "by_pinyin_base": _top_k_dict(by_pinyin_base),
    }

    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    st = out_payload["stats"]
    print(
        f"Huozi tonal bank built (dynamic OGG) -> {out_path}\n"
        f"  Indexed: {st['total_candidates_indexed']} (excluded {st['excluded_rejected_count']})\n"
        f"  Unique char+tone: {st['unique_char_tones']} | Unique chars: {st['unique_chars']}\n"
        f"  Unique pinyin+tone: {st['unique_pinyin_tones']} | Unique base syllables: {st['unique_pinyin_bases']}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-tier tonal Huozi TTS index from OGG/WAV segments.")
    parser.add_argument("--annotations-dir", type=Path, default=Path("work/annotations"))
    parser.add_argument("--manifest", type=Path, default=Path("work/segments_ogg_manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("output/huozi_bank/tonal_index.json"))
    parser.add_argument("--selections", type=Path, default=Path("work/reselect_10/final_selections.json"))
    parser.add_argument("--syllables", type=Path, default=DEFAULT_SYLLABLES_PATH)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    manifest = args.manifest
    if not manifest.exists():
        manifest = Path("work/segments_manifest.json")

    build_tonal_bank(
        annotations_dir=args.annotations_dir,
        manifest_path=manifest,
        out_path=args.out,
        selections_path=args.selections,
        syllables_path=args.syllables,
        top_k=args.top_k,
        device=args.device,
    )


if __name__ == "__main__":
    main()
