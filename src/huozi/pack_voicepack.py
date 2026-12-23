"""Package a Huozi dev bank into a standard distributable voicepack (.huozi.zip)."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_BANK_DIR = Path("output/huozi_bank")
DEFAULT_OGG_ROOT = Path("work/segments_ogg")
DEFAULT_OUT_ROOT = Path("voicepacks")
DEFAULT_DIST_ROOT = Path("dist/voicepacks")

DEFAULT_PACK_ID = "zimin_v1"
DEFAULT_NAME = "籽岷 · 永恒生存语音包"
DEFAULT_VERSION = "1.0.0"
DEFAULT_AUTHOR = "Community"
DEFAULT_DESCRIPTION = (
    "基于籽岷永恒生存系列实况提取的活字印刷语音包，包含带调单音节、基础音节与常用连读词组切片。"
)
DEFAULT_SAMPLE_RATE = 44100


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _rel_ogg_path(raw_path: str, ogg_root: Path) -> tuple[Path, str]:
    """Resolve an audio path and return (source_file, 'segments_ogg/<sub...>/<file>')."""
    src = Path(raw_path)
    src_resolved = src.resolve()
    ogg_resolved = ogg_root.resolve()
    try:
        rel_under_ogg = src_resolved.relative_to(ogg_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Audio path is outside ogg_root ({ogg_root}): {raw_path}"
        ) from exc
    if not src_resolved.exists():
        raise FileNotFoundError(f"Referenced audio file does not exist: {src_resolved}")
    arc_rel = ("segments_ogg/" + rel_under_ogg.as_posix()).replace("//", "/")
    return src_resolved, arc_rel


def _apply_trim(item: dict[str, Any], trim: dict[str, Any], is_phrase: bool) -> bool:
    """Apply custom_trims entry (ms or sec) in-place. Returns True if modified."""
    start_ms = trim.get("start_ms")
    end_ms = trim.get("end_ms")
    if start_ms is None and "start_sec" in trim:
        start_ms = float(trim["start_sec"]) * 1000.0
    if end_ms is None and "end_sec" in trim:
        end_ms = float(trim["end_sec"]) * 1000.0
    if start_ms is None or end_ms is None:
        return False

    start_ms = round(float(start_ms), 2)
    end_ms = round(float(end_ms), 2)
    if end_ms <= start_ms:
        return False

    item["start_ms"] = start_ms
    item["end_ms"] = end_ms
    if not is_phrase and "duration_ms" in item:
        item["duration_ms"] = round(end_ms - start_ms, 2)
    item["custom_trimmed"] = True
    return True


def _process_tonal_index(
    tonal_raw: dict[str, Any],
    blacklist_cids: set[str],
    approved_cids: set[str],
    custom_trims: dict[str, dict[str, Any]],
    ogg_root: Path,
    referenced_files: dict[str, Path],
) -> tuple[dict[str, Any], dict[str, int]]:
    out: dict[str, Any] = {}
    unique_cids: set[str] = set()
    unique_chars: set[str] = set()
    filtered_count = 0
    trimmed_cids: set[str] = set()
    approved_present_cids: set[str] = set()

    for section in ("by_char_tone", "by_pinyin_tone", "by_pinyin_base"):
        raw_map = tonal_raw.get(section, {})
        new_map: dict[str, list[dict[str, Any]]] = {}
        for key, items in raw_map.items():
            kept: list[dict[str, Any]] = []
            for entry in items:
                cid = entry.get("candidate_id", "")
                if cid in blacklist_cids:
                    filtered_count += 1
                    continue
                item = copy.deepcopy(entry)
                if cid in custom_trims and _apply_trim(item, custom_trims[cid], is_phrase=False):
                    trimmed_cids.add(cid)
                if cid in approved_cids:
                    item["approved"] = True
                if item.get("approved"):
                    approved_present_cids.add(cid)

                src_path, rel_path = _rel_ogg_path(item["wav_path"], ogg_root)
                referenced_files.setdefault(rel_path, src_path)
                item["wav_path"] = rel_path

                unique_cids.add(cid)
                if item.get("char"):
                    unique_chars.add(item["char"])
                kept.append(item)
            if kept:
                new_map[key] = kept
        out[section] = new_map

    stats = copy.deepcopy(tonal_raw.get("stats", {}))
    stats["unique_char_tones"] = len(out["by_char_tone"])
    stats["unique_chars"] = len(unique_chars)
    stats["unique_pinyin_tones"] = len(out["by_pinyin_tone"])
    stats["unique_pinyin_bases"] = len(out["by_pinyin_base"])
    stats["exported_unique_candidates"] = len(unique_cids)
    out = {"stats": stats, **out}

    summary = {
        "unique_candidates": len(unique_cids),
        "char_tones": len(out["by_char_tone"]),
        "chars": len(unique_chars),
        "tonal_syllables": len(out["by_pinyin_tone"]),
        "base_syllables": len(out["by_pinyin_base"]),
        "filtered_entries": filtered_count,
        "trimmed_unique": len(trimmed_cids),
        "approved_unique": len(approved_present_cids),
    }
    return out, summary


def _process_phrase_index(
    phrase_raw: dict[str, Any],
    blacklist_pids: set[str],
    approved_pids: set[str],
    custom_trims: dict[str, dict[str, Any]],
    ogg_root: Path,
    referenced_files: dict[str, Path],
) -> tuple[dict[str, Any], dict[str, int]]:
    out: dict[str, Any] = {}
    unique_pids: set[str] = set()
    filtered_count = 0
    trimmed_pids: set[str] = set()
    approved_present_pids: set[str] = set()

    for section in ("by_pinyin_tone", "by_pinyin_base"):
        raw_map = phrase_raw.get(section, {})
        new_map: dict[str, list[dict[str, Any]]] = {}
        for key, items in raw_map.items():
            kept: list[dict[str, Any]] = []
            for entry in items:
                pid = entry.get("phrase_id", "")
                if pid in blacklist_pids:
                    filtered_count += 1
                    continue
                item = copy.deepcopy(entry)
                if pid in custom_trims and _apply_trim(item, custom_trims[pid], is_phrase=True):
                    trimmed_pids.add(pid)
                if pid in approved_pids:
                    item["approved"] = True
                if item.get("approved"):
                    approved_present_pids.add(pid)

                src_path, rel_path = _rel_ogg_path(item["wav_path"], ogg_root)
                referenced_files.setdefault(rel_path, src_path)
                item["wav_path"] = rel_path

                unique_pids.add(pid)
                kept.append(item)
            if kept:
                new_map[key] = kept
        out[section] = new_map

    stats = copy.deepcopy(phrase_raw.get("stats", {}))
    stats["unique_tonal_keys"] = len(out["by_pinyin_tone"])
    stats["unique_toneless_keys"] = len(out["by_pinyin_base"])
    stats["exported_unique_phrases"] = len(unique_pids)
    out = {"stats": stats, **out}

    summary = {
        "unique_phrases": len(unique_pids),
        "tonal_keys": len(out["by_pinyin_tone"]),
        "base_keys": len(out["by_pinyin_base"]),
        "filtered_entries": filtered_count,
        "trimmed_unique": len(trimmed_pids),
        "approved_unique": len(approved_present_pids),
    }
    return out, summary


def build_voicepack(
    *,
    bank_dir: Path,
    ogg_root: Path,
    out_dir: Path,
    zip_path: Path | None,
    pack_id: str,
    name: str,
    version: str,
    author: str,
    description: str,
    sample_rate: int,
) -> dict[str, Any]:
    tonal_raw = _load_json(bank_dir / "tonal_index.json")
    phrase_raw = _load_json(bank_dir / "phrase_index.json")
    if tonal_raw is None:
        raise FileNotFoundError(f"Missing tonal_index.json in {bank_dir}")
    if phrase_raw is None:
        raise FileNotFoundError(f"Missing phrase_index.json in {bank_dir}")

    blacklist = _load_json(bank_dir / "blacklist.json", default={}) or {}
    approved = _load_json(bank_dir / "approved.json", default={}) or {}
    custom_trims = _load_json(bank_dir / "custom_trims.json", default={}) or {}
    community_overrides = _load_json(bank_dir / "community_overrides.json", default={}) or {}

    blacklist_cids = set(blacklist.get("candidate_ids", []))
    blacklist_pids = set(blacklist.get("phrase_ids", []))
    approved_cids = set(approved.get("candidate_ids", []))
    approved_pids = set(approved.get("phrase_ids", []))

    referenced_files: dict[str, Path] = {}

    tonal_out, tonal_summary = _process_tonal_index(
        tonal_raw=tonal_raw,
        blacklist_cids=blacklist_cids,
        approved_cids=approved_cids,
        custom_trims=custom_trims,
        ogg_root=ogg_root,
        referenced_files=referenced_files,
    )
    phrase_out, phrase_summary = _process_phrase_index(
        phrase_raw=phrase_raw,
        blacklist_pids=blacklist_pids,
        approved_pids=approved_pids,
        custom_trims=custom_trims,
        ogg_root=ogg_root,
        referenced_files=referenced_files,
    )

    # Apply community_overrides.json weight_boost (best-effort)
    if isinstance(community_overrides, dict) and community_overrides:
        for section in ("by_char_tone", "by_pinyin_tone", "by_pinyin_base"):
            for items in tonal_out.get(section, {}).values():
                for item in items:
                    cid = item.get("candidate_id", "")
                    ov = community_overrides.get(cid)
                    if isinstance(ov, dict) and ov.get("weight_boost") is not None:
                        wb = float(ov["weight_boost"])
                        if abs(wb) > 1e-6:
                            item["expressiveness"] = round(float(item.get("expressiveness", 0.5)) + wb, 4)

    # Merge community_merge_*.json custom/spliced clips (latest wins by id)
    merged_custom_by_id: dict[str, dict[str, Any]] = {}
    for mf in sorted(bank_dir.glob("community_merge_*.json"), key=lambda p: p.stat().st_mtime):
        mdata = _load_json(mf, default={}) or {}
        for clip in mdata.get("custom_clips", []):
            cid = str(clip.get("id") or "").strip()
            if cid:
                merged_custom_by_id[cid] = clip

    injected_chars = 0
    injected_phrases = 0
    for cid, clip in merged_custom_by_id.items():
        if cid in blacklist_cids or cid in blacklist_pids:
            continue
        ogg_raw = clip.get("merged_ogg_path") or ""
        if not ogg_raw or not Path(ogg_raw).exists():
            continue
        src_path, rel_path = _rel_ogg_path(ogg_raw, ogg_root)
        referenced_files.setdefault(rel_path, src_path)

        kind = str(clip.get("kind") or "char")
        start_ms = round(float(clip.get("start_ms", 0.0)), 2)
        end_ms = round(float(clip.get("end_ms", 0.0)), 2)
        dur_ms = round(max(1.0, end_ms - start_ms), 2)
        wb = float(clip.get("weight_boost", 0.25))
        pseq = [str(x).strip().lower() for x in (clip.get("pinyin_seq") or []) if str(x).strip()]
        pt = str(clip.get("pinyin_tone") or (pseq[0] if pseq else "")).strip().lower()

        if kind == "char" and pt:
            pb = pt[:-1] if pt and pt[-1].isdigit() else pt
            ch = str(clip.get("text") or pt)
            entry = {
                "candidate_id": cid,
                "char": ch,
                "pinyin_tone": pt,
                "pinyin_base": pb,
                "wav_path": rel_path,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": dur_ms,
                "score": 0.95,
                "expressiveness": round(0.80 + wb, 4),
                "source_tag": "community_spliced" if cid.startswith("spliced_") else "community_custom",
                "approved": True,
            }
            tonal_out["by_pinyin_tone"].setdefault(pt, []).insert(0, entry)
            tonal_out["by_pinyin_base"].setdefault(pb, []).insert(0, entry)
            if len(ch) == 1 and "\u4e00" <= ch <= "\u9fff":
                tonal_out["by_char_tone"].setdefault(f"{ch}_{pt}", []).insert(0, entry)
            injected_chars += 1
        elif kind == "phrase" and len(pseq) >= 2:
            key_tone = "_".join(pseq)
            key_base = "_".join(p[:-1] if p and p[-1].isdigit() else p for p in pseq)
            entry = {
                "phrase_id": cid,
                "source_zh": str(clip.get("text") or ""),
                "pinyin_tone": key_tone,
                "pinyin_base": key_base,
                "wav_path": rel_path,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": dur_ms,
                "score": 0.95,
                "expressiveness": round(0.85 + wb, 4),
                "rank_score": round(1.15 + wb, 4),
                "source_tag": "community_custom",
                "approved": True,
            }
            phrase_out["by_pinyin_tone"].setdefault(key_tone, []).insert(0, entry)
            phrase_out["by_pinyin_base"].setdefault(key_base, []).insert(0, entry)
            injected_phrases += 1

    if injected_chars or injected_phrases:
        tonal_summary["unique_candidates"] += injected_chars
        tonal_summary["tonal_syllables"] = len(tonal_out["by_pinyin_tone"])
        tonal_summary["base_syllables"] = len(tonal_out["by_pinyin_base"])
        tonal_out["stats"]["unique_pinyin_tones"] = tonal_summary["tonal_syllables"]
        tonal_out["stats"]["unique_pinyin_bases"] = tonal_summary["base_syllables"]
        tonal_out["stats"]["exported_unique_candidates"] = tonal_summary["unique_candidates"]
        phrase_summary["unique_phrases"] += injected_phrases
        phrase_summary["tonal_keys"] = len(phrase_out["by_pinyin_tone"])
        phrase_summary["base_keys"] = len(phrase_out["by_pinyin_base"])
        phrase_out["stats"]["unique_tonal_keys"] = phrase_summary["tonal_keys"]
        phrase_out["stats"]["unique_toneless_keys"] = phrase_summary["base_keys"]
        phrase_out["stats"]["exported_unique_phrases"] = phrase_summary["unique_phrases"]

    total_slices = tonal_summary["unique_candidates"] + phrase_summary["unique_phrases"]
    effective_coverage_note = (
        f"单音节带调 {tonal_summary['tonal_syllables']} 种 / 基础音节 {tonal_summary['base_syllables']} 种"
        f"（覆盖汉字 {tonal_summary['chars']} 字），词组连读带调 {phrase_summary['tonal_keys']} 种 / "
        f"无调 {phrase_summary['base_keys']} 种，含沪普口音模糊音回退支持。"
    )

    manifest = {
        "id": pack_id,
        "name": name,
        "version": version,
        "author": author,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample_rate": sample_rate,
        "stats": {
            "total_slices": total_slices,
            "tonal_syllables": tonal_summary["tonal_syllables"],
            "base_syllables": tonal_summary["base_syllables"],
            "phrase_count": phrase_summary["unique_phrases"],
            "effective_coverage_note": effective_coverage_note,
        },
    }

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "tonal_index.json").write_text(
        json.dumps(tonal_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (out_dir / "phrase_index.json").write_text(
        json.dumps(phrase_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    copied_bytes = 0
    for rel_path, src_path in sorted(referenced_files.items()):
        dst = out_dir / Path(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst)
        copied_bytes += dst.stat().st_size

    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, mode="w") as zf:
            for json_name in ("manifest.json", "tonal_index.json", "phrase_index.json"):
                zf.write(
                    out_dir / json_name,
                    arcname=json_name,
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=6,
                )
            for rel_path in sorted(referenced_files.keys()):
                zf.write(
                    out_dir / Path(rel_path),
                    arcname=rel_path,
                    compress_type=zipfile.ZIP_STORED,
                )

    dir_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    zip_bytes = zip_path.stat().st_size if zip_path and zip_path.exists() else 0

    return {
        "out_dir": str(out_dir),
        "zip_path": str(zip_path) if zip_path else None,
        "ogg_count": len(referenced_files),
        "ogg_bytes": copied_bytes,
        "dir_bytes": dir_bytes,
        "zip_bytes": zip_bytes,
        "manifest": manifest,
        "tonal_summary": tonal_summary,
        "phrase_summary": phrase_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a Huozi voicepack.")
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK_DIR)
    parser.add_argument("--ogg-root", type=Path, default=DEFAULT_OGG_ROOT)
    parser.add_argument("--pack-id", default=DEFAULT_PACK_ID)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--author", default=DEFAULT_AUTHOR)
    parser.add_argument("--description", default=DEFAULT_DESCRIPTION)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--zip-path", type=Path, default=None)
    parser.add_argument("--skip-zip", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / args.pack_id)
    zip_path = None if args.skip_zip else (args.zip_path or (DEFAULT_DIST_ROOT / f"{args.pack_id}.huozi.zip"))

    result = build_voicepack(
        bank_dir=args.bank_dir,
        ogg_root=args.ogg_root,
        out_dir=out_dir,
        zip_path=zip_path,
        pack_id=args.pack_id,
        name=args.name,
        version=args.version,
        author=args.author,
        description=args.description,
        sample_rate=args.sample_rate,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
