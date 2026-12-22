"""Align Helium-annotated segments and slice candidate syllable WAVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .engine import ForcedAligner
from .pinyin_utils import DEFAULT_SYLLABLES_PATH, SyllableTable, resolve_syllables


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
    # Remove DC offset
    out -= np.mean(out)

    # Short cosine fade-in (5ms) to preserve consonant attack, smoother fade-out (12ms) to prevent tail clicks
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

    # Measure core vowel RMS in [fin_start, fin_end]
    core_seg = mono[fin_s_idx:fin_e_idx]
    core_frames = [
        float(np.sqrt(np.mean(core_seg[p : p + win] ** 2) + 1e-12))
        for p in range(0, max(1, len(core_seg) - win + 1), hop)
    ]
    if not core_frames:
        return slice_end_ms, min(fin_end_ms, slice_end_ms)

    core_rms = float(np.percentile(core_frames, 80))
    thresh = core_rms * (10.0 ** (-tail_db_below_core / 20.0))

    # Scan from fin_start to slice_end to find last active frame above threshold
    scan_seg = mono[fin_s_idx:e_idx]
    last_active_offset = int(0.045 * sr)
    for p in range(0, max(1, len(scan_seg) - win + 1), hop):
        frame_rms = float(np.sqrt(np.mean(scan_seg[p : p + win] ** 2) + 1e-12))
        if frame_rms >= thresh:
            last_active_offset = p + win

    active_end_ms = (fin_s_idx + last_active_offset) / sr * 1000.0
    min_safe_end_ms = max(fin_start_ms + 45.0, min(fin_end_ms, slice_end_ms))
    # Cap overly long trailing hum/decay beyond 380ms vowel if energy already decayed
    trimmed_fin_end_ms = max(min_safe_end_ms, min(active_end_ms, slice_end_ms))
    new_slice_end_ms = min(slice_end_ms, trimmed_fin_end_ms + release_pad_ms)
    return new_slice_end_ms, min(trimmed_fin_end_ms, new_slice_end_ms)


def _trim_silence_bounds(
    mono: np.ndarray,
    sr: int,
    db_below_peak: float = 40.0,
    pad_ms: float = 5.0,
) -> tuple[float, float]:
    """Trim only near-silent leading/trailing edges for hand-cut single-char clips."""
    total_ms = len(mono) / sr * 1000.0
    if len(mono) < int(0.02 * sr):
        return 0.0, total_ms
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        return 0.0, total_ms
    thresh = peak * (10.0 ** (-db_below_peak / 20.0))
    win = max(1, int(0.005 * sr))
    hop = max(1, int(0.001 * sr))
    first_idx = 0
    last_idx = len(mono)
    found_first = False
    for p in range(0, max(1, len(mono) - win + 1), hop):
        if float(np.max(np.abs(mono[p : p + win]))) >= thresh:
            if not found_first:
                first_idx = p
                found_first = True
            last_idx = p + win
    if not found_first:
        return 0.0, total_ms
    start_ms = max(0.0, first_idx / sr * 1000.0 - pad_ms)
    end_ms = min(total_ms, last_idx / sr * 1000.0 + pad_ms)
    if end_ms - start_ms < 25.0:
        return 0.0, total_ms
    return start_ms, end_ms


def _load_manifest_map(manifest_path: Path | None) -> dict[str, str]:
    if not manifest_path or not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = data.get("segments", data) if isinstance(data, dict) else data
    mapping: dict[str, str] = {}
    for item in items:
        seg_id = item.get("segment_id")
        wav_path = item.get("wav_path") or item.get("ogg_path")
        if seg_id and wav_path:
            mapping[seg_id] = wav_path
    return mapping


def _resolve_wav_path(
    ann: dict[str, Any],
    manifest_map: dict[str, str],
    base_dir: Path,
) -> Path | None:
    seg_id = ann.get("segment_id", "")
    candidates_raw = []
    if seg_id in manifest_map:
        candidates_raw.append(manifest_map[seg_id])
    if ann.get("wav_path"):
        candidates_raw.append(ann["wav_path"])
    for raw in candidates_raw:
        p = Path(raw)
        if p.is_absolute() and p.exists():
            return p
        rel = base_dir / p
        if rel.exists():
            return rel
        if p.exists():
            return p
    return None


def run_slice_aligner(
    annotation_paths: list[Path],
    out_dir: Path,
    manifest_path: Path | None = None,
    syllables_path: Path = DEFAULT_SYLLABLES_PATH,
    min_quality: int = 3,
    pad_before_ms: float = 25.0,
    pad_after_ms: float = 25.0,
    target_rms_db: float = -16.0,
    min_syllable_ms: float = 45.0,
    device: str | None = None,
    write_wav: bool = True,
    merge_existing: bool = False,
) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    table = SyllableTable(syllables_path)
    manifest_map = _load_manifest_map(manifest_path)
    aligner = ForcedAligner(device=device)

    out_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    skipped_segments = 0

    for ann_path in annotation_paths:
        payload = json.loads(ann_path.read_text(encoding="utf-8"))
        annotations = payload.get("annotations", payload) if isinstance(payload, dict) else payload

        for ann in annotations:
            if not ann.get("usable", False):
                skipped_segments += 1
                continue
            quality = int(ann.get("quality_rating", 0))
            if quality < min_quality:
                skipped_segments += 1
                continue

            transcript = ann.get("transcript_zh", "").strip()
            if not transcript:
                skipped_segments += 1
                continue

            wav_path = _resolve_wav_path(ann, manifest_map, repo_root)
            if wav_path is None or not wav_path.exists():
                print(f"[WARN] Missing WAV for segment {ann.get('segment_id')}, skipping.")
                skipped_segments += 1
                continue

            items = resolve_syllables(transcript, ann.get("pinyin"), table)
            seg_id = ann["segment_id"]
            is_mp_single = seg_id.startswith("MP") and len(items) == 1 and items[0][1] is not None
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            total_ms = len(mono) / sr * 1000.0
            highlights = set(ann.get("highlight_indices", []))
            ann_tones = ann.get("pinyin_tone") or []

            if is_mp_single:
                ch, info = items[0]
                assert info is not None
                s_ms, e_ms = _trim_silence_bounds(mono, sr)
                s_idx = int(round(s_ms / 1000.0 * sr))
                e_idx = int(round(e_ms / 1000.0 * sr))
                if e_idx > s_idx:
                    raw_slice = mono[s_idx:e_idx]
                    norm_slice, rms_db, peak_db = _normalize_slice(raw_slice, sr, target_rms_db=target_rms_db)
                    cand_id = f"{info.syllable}__{seg_id}_idx0"
                    if write_wav:
                        syl_dir = out_dir / info.syllable
                        syl_dir.mkdir(parents=True, exist_ok=True)
                        cand_wav = syl_dir / f"{cand_id}.wav"
                        sf.write(str(cand_wav), norm_slice, sr, subtype="PCM_16")
                        out_wav_str = str(cand_wav)
                    else:
                        out_wav_str = str(wav_path)
                    dur_ms = round(len(norm_slice) / sr * 1000.0, 2)
                    init_end = round(min(dur_ms * 0.2, 40.0), 2) if info.initial else 0.0
                    is_hl = 0 in highlights
                    conf = 0.99
                    score = quality * 20.0 + (15.0 if is_hl else 0.0) + conf * 15.0 + min(dur_ms, 250.0) / 250.0 * 10.0
                    cand_entry: dict[str, Any] = {
                        "candidate_id": cand_id,
                        "syllable": info.syllable,
                        "initial": info.initial,
                        "final": info.final,
                        "wav_path": out_wav_str,
                        "sample_rate": sr,
                        "duration_ms": dur_ms,
                        "source_segment_id": seg_id,
                        "char": ch,
                        "char_index": 0,
                        "context_zh": transcript,
                        "is_highlight": is_hl,
                        "quality_rating": quality,
                        "confidence": conf,
                        "initial_start_ms": 0.0,
                        "initial_end_ms": init_end,
                        "final_start_ms": init_end,
                        "final_end_ms": dur_ms,
                        "rms_db": rms_db,
                        "peak_db": peak_db,
                        "score": round(score, 2),
                        "source_tag": "modal_particle",
                    }
                    if ann_tones:
                        cand_entry["pinyin_tone"] = ann_tones[0]
                    candidates.append(cand_entry)
                continue

            aligned = aligner.align_syllables(wav_path, items)
            if not aligned:
                continue

            for i, al in enumerate(aligned):
                syl_dur = al.end_ms - al.start_ms
                if syl_dur < min_syllable_ms:
                    continue

                # Strictly cap left/right padding so we never bleed into adjacent syllables
                left_bound = aligned[i - 1].end_ms + 5.0 if i > 0 else 0.0
                right_bound = aligned[i + 1].start_ms - 5.0 if i + 1 < len(aligned) else total_ms

                slice_start_ms = max(0.0, min(al.start_ms, max(al.start_ms - pad_before_ms, left_bound)))
                raw_slice_end_ms = min(total_ms, max(al.end_ms, min(al.end_ms + pad_after_ms, right_bound)))

                # Trim low-energy trailing tail based on short-time RMS envelope
                slice_end_ms, trimmed_fin_end_ms = _trim_trailing_tail(
                    mono,
                    sr,
                    slice_start_ms=slice_start_ms,
                    slice_end_ms=raw_slice_end_ms,
                    fin_start_ms=al.final_start_ms,
                    fin_end_ms=min(al.final_end_ms, raw_slice_end_ms),
                )

                s_idx = int(round(slice_start_ms / 1000.0 * sr))
                e_idx = int(round(slice_end_ms / 1000.0 * sr))
                if e_idx <= s_idx:
                    continue

                raw_slice = mono[s_idx:e_idx]
                norm_slice, rms_db, peak_db = _normalize_slice(
                    raw_slice, sr, target_rms_db=target_rms_db
                )

                cand_id = f"{al.syllable}__{seg_id}_idx{al.index}"
                if write_wav:
                    syl_dir = out_dir / al.syllable
                    syl_dir.mkdir(parents=True, exist_ok=True)
                    cand_wav = syl_dir / f"{cand_id}.wav"
                    sf.write(str(cand_wav), norm_slice, sr, subtype="PCM_16")
                    out_wav_str = str(cand_wav)
                else:
                    out_wav_str = str(wav_path)

                # Relative boundaries inside candidate WAV
                rel_init_start = round(max(0.0, al.initial_start_ms - slice_start_ms), 2)
                rel_init_end = round(max(rel_init_start, al.initial_end_ms - slice_start_ms), 2)
                rel_fin_start = round(max(rel_init_end, al.final_start_ms - slice_start_ms), 2)
                rel_fin_end = round(max(rel_fin_start, trimmed_fin_end_ms - slice_start_ms), 2)
                fin_dur = max(0.0, rel_fin_end - rel_fin_start)
                is_hl = al.index in highlights

                ctx_s = max(0, al.index - 3)
                ctx_e = min(len(transcript), al.index + 4)
                context_zh = transcript[ctx_s:ctx_e]

                score = (
                    quality * 20.0
                    + (15.0 if is_hl else 0.0)
                    + max(0.0, min(1.0, al.confidence)) * 15.0
                    + min(fin_dur, 250.0) / 250.0 * 10.0
                )

                candidates.append(
                    {
                        "candidate_id": cand_id,
                        "syllable": al.syllable,
                        "initial": al.initial,
                        "final": al.final,
                        "wav_path": out_wav_str,
                        "sample_rate": sr,
                        "duration_ms": round(len(norm_slice) / sr * 1000.0, 2),
                        "source_segment_id": seg_id,
                        "char": al.char,
                        "char_index": al.index,
                        "context_zh": context_zh,
                        "is_highlight": is_hl,
                        "quality_rating": quality,
                        "confidence": al.confidence,
                        "initial_start_ms": rel_init_start,
                        "initial_end_ms": rel_init_end,
                        "final_start_ms": rel_fin_start,
                        "final_end_ms": rel_fin_end,
                        "rms_db": rms_db,
                        "peak_db": peak_db,
                        "score": round(score, 2),
                    }
                )

    index_path = out_dir / "candidates_index.json"
    if merge_existing and index_path.exists():
        old_payload = json.loads(index_path.read_text(encoding="utf-8"))
        old_cands = old_payload.get("candidates", [])
        new_seg_ids = {c["source_segment_id"] for c in candidates}
        kept_cands = [c for c in old_cands if c.get("source_segment_id") not in new_seg_ids]
        merged_candidates = kept_cands + candidates
        total_skipped = int(old_payload.get("skipped_segments", 0)) + skipped_segments
        print(
            f"Merged {len(candidates)} new candidates with {len(kept_cands)} existing -> {len(merged_candidates)} total."
        )
    else:
        merged_candidates = candidates
        total_skipped = skipped_segments

    index_payload = {
        "total_candidates": len(merged_candidates),
        "skipped_segments": total_skipped,
        "candidates": merged_candidates,
    }
    index_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done: {len(merged_candidates)} candidates written to {index_path} (skipped {total_skipped} segments).")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Align Helium annotations and slice syllable candidates.")
    parser.add_argument("--annotations", nargs="+", required=True, help="Helium annotation JSON file(s).")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional segments_manifest.json path.")
    parser.add_argument("--out-dir", type=Path, default=Path("work/candidates"), help="Output directory for candidate WAVs.")
    parser.add_argument("--syllables", type=Path, default=DEFAULT_SYLLABLES_PATH, help="Path to zh_syllables.json.")
    parser.add_argument("--min-quality", type=int, default=3, help="Minimum quality_rating (1-5) to process.")
    parser.add_argument("--pad-before-ms", type=float, default=25.0, help="Max lead-in padding in ms.")
    parser.add_argument("--pad-after-ms", type=float, default=25.0, help="Max lead-out padding in ms.")
    parser.add_argument("--target-rms-db", type=float, default=-16.0, help="Target RMS loudness in dBFS.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (cuda/cpu).")
    parser.add_argument("--no-write-wav", action="store_true", help="Do not write individual syllable WAV files.")
    parser.add_argument("--merge-existing", action="store_true", help="Merge into existing candidates_index.json.")
    args = parser.parse_args()

    run_slice_aligner(
        annotation_paths=[Path(p) for p in args.annotations],
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        syllables_path=args.syllables,
        min_quality=args.min_quality,
        pad_before_ms=args.pad_before_ms,
        pad_after_ms=args.pad_after_ms,
        target_rms_db=args.target_rms_db,
        device=args.device,
        write_wav=not args.no_write_wav,
        merge_existing=args.merge_existing,
    )


if __name__ == "__main__":
    main()
