"""CLI tool for maintainers to inspect and merge user .huozi-patch.zip files."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_BANK_DIR = Path("output/huozi_bank")
DEFAULT_OGG_ROOT = Path("work/segments_ogg")
DEFAULT_BACKUP_ROOT = Path("work/patch_backups")

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _sanitize_tag(raw: str) -> str:
    cleaned = _SAFE_TAG_RE.sub("_", raw.strip()).strip("_")
    return cleaned or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _validate_zip_member(name: str) -> PurePosixPath:
    """Validate a zip entry name against Zip Slip attacks."""
    if not name or "\x00" in name:
        raise ValueError(f"Unsafe zip entry name: {name!r}")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"Absolute path forbidden in zip: {name!r}")
    pure = PurePosixPath(normalized)
    if any(part == ".." for part in pure.parts):
        raise ValueError(f"Path traversal ('..') forbidden in zip: {name!r}")
    return pure


def _is_phrase_id(clip_id: str) -> bool:
    return clip_id.startswith("phr_")


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_patch_zip(zip_path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Read and validate patch.json and clips/*.ogg from a .huozi-patch.zip archive."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Patch zip not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        entries: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            pure = _validate_zip_member(info.filename)
            if info.is_dir():
                continue
            entries[pure.as_posix()] = info

        if "patch.json" not in entries:
            raise ValueError("Invalid patch archive: missing patch.json at ZIP root.")

        patch_data = json.loads(zf.read(entries["patch.json"]).decode("utf-8"))
        if not isinstance(patch_data, dict):
            raise ValueError("Invalid patch.json: root must be a JSON object.")

        clips_bytes: dict[str, bytes] = {}
        for arc_name, info in entries.items():
            if arc_name.startswith("clips/") and arc_name.lower().endswith(".ogg"):
                clips_bytes[arc_name] = zf.read(info)

    return patch_data, clips_bytes


def _summarize_patch(patch: dict[str, Any]) -> dict[str, Any]:
    trims = patch.get("trims") or {}
    overrides = patch.get("overrides") or {}
    custom_clips = patch.get("custom_clips") or []

    disabled_ids: list[str] = []
    edit_overrides: dict[str, dict[str, Any]] = {}
    for clip_id, ov in overrides.items():
        if not isinstance(ov, dict):
            continue
        if ov.get("disabled") is True:
            disabled_ids.append(clip_id)
        has_edit = any(
            k in ov and ov[k] is not None
            for k in ("pinyin_tone", "pinyin_seq", "weight_boost")
        )
        if has_edit:
            edit_overrides[clip_id] = ov

    return {
        "schema_version": patch.get("schema_version", 1),
        "base_pack_id": patch.get("base_pack_id", "unknown"),
        "updated_at": patch.get("updated_at", ""),
        "trims": trims,
        "edit_overrides": edit_overrides,
        "disabled_ids": sorted(set(disabled_ids)),
        "custom_clips": custom_clips,
    }


def _print_preview(summary: dict[str, Any], clips_bytes: dict[str, bytes], mode: str) -> None:
    print(f"=== 社区补丁预览 ({mode}) ===")
    print(f"schema_version : {summary['schema_version']}")
    print(f"base_pack_id   : {summary['base_pack_id']}")
    print(f"updated_at     : {summary['updated_at'] or '-'}")
    print(
        f"统计           : trims={len(summary['trims'])}, "
        f"overrides={len(summary['edit_overrides'])}, "
        f"disabled={len(summary['disabled_ids'])}, "
        f"custom_clips={len(summary['custom_clips'])}, "
        f"zip_ogg_files={len(clips_bytes)}"
    )

    if summary["trims"]:
        print("\n[裁切修改 trims]")
        print(f"  {'clip_id':<34} {'start_ms':>10} {'end_ms':>10} {'dur_ms':>10}")
        for cid, tr in sorted(summary["trims"].items()):
            s = float(tr.get("start_ms", 0.0))
            e = float(tr.get("end_ms", 0.0))
            print(f"  {cid:<34} {s:>10.2f} {e:>10.2f} {e - s:>10.2f}")

    if summary["edit_overrides"]:
        print("\n[拼音/权重覆盖 overrides]")
        print(f"  {'clip_id':<34} {'pinyin':<20} {'weight_boost':>12}")
        for cid, ov in sorted(summary["edit_overrides"].items()):
            py = ov.get("pinyin_tone") or (" ".join(ov.get("pinyin_seq") or [])) or "-"
            wb = ov.get("weight_boost")
            wb_str = f"{float(wb):+.2f}" if wb is not None else "-"
            print(f"  {cid:<34} {str(py):<20} {wb_str:>12}")

    if summary["disabled_ids"]:
        print("\n[禁用切片 disabled -> blacklist]")
        for cid in summary["disabled_ids"]:
            bucket = "phrase_ids" if _is_phrase_id(cid) else "candidate_ids"
            print(f"  - {cid} ({bucket})")

    if summary["custom_clips"]:
        print("\n[新增自定义语音 custom_clips]")
        print(f"  {'id':<26} {'kind':<7} {'text':<10} {'pinyin':<18} {'weight':>7} {'audio_rel'}")
        for clip in summary["custom_clips"]:
            cid = str(clip.get("id", ""))
            kind = str(clip.get("kind", "char"))
            text = str(clip.get("text", ""))
            py = clip.get("pinyin_tone") or " ".join(clip.get("pinyin_seq") or [])
            wb = f"{float(clip.get('weight_boost', 0.0)):+.2f}"
            rel = str(clip.get("audio_rel", ""))
            status = "OK" if rel in clips_bytes else "MISSING"
            print(f"  {cid:<26} {kind:<7} {text:<10} {str(py):<18} {wb:>7} {rel} [{status}]")


def apply_patch(
    summary: dict[str, Any],
    clips_bytes: dict[str, bytes],
    *,
    bank_dir: Path,
    ogg_root: Path,
    backup_root: Path,
    tag: str,
    zip_path: Path,
) -> dict[str, Any]:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_dir = backup_root / ts
    backup_dir.mkdir(parents=True, exist_ok=True)

    trims_path = bank_dir / "custom_trims.json"
    blacklist_path = bank_dir / "blacklist.json"
    overrides_path = bank_dir / "community_overrides.json"
    manifest_out_path = bank_dir / f"community_merge_{tag}.json"

    backed_up: list[str] = []
    for p in (trims_path, blacklist_path, overrides_path, manifest_out_path):
        if p.exists():
            shutil.copy2(p, backup_dir / p.name)
            backed_up.append(str(p))

    # 1. Merge trims -> custom_trims.json
    trims_db = _load_json(trims_path, default={})
    if not isinstance(trims_db, dict):
        trims_db = {}
    for cid, tr in summary["trims"].items():
        s = round(float(tr["start_ms"]), 2)
        e = round(float(tr["end_ms"]), 2)
        if e <= s:
            raise ValueError(f"Invalid trim range for {cid}: start_ms={s}, end_ms={e}")
        trims_db[cid] = {"start_ms": s, "end_ms": e}
    _save_json(trims_path, trims_db)

    # 2. Merge disabled -> blacklist.json
    bl_db = _load_json(blacklist_path, default={"candidate_ids": [], "phrase_ids": []})
    bl_c = set(bl_db.get("candidate_ids", []))
    bl_p = set(bl_db.get("phrase_ids", []))
    for cid in summary["disabled_ids"]:
        if _is_phrase_id(cid):
            bl_p.add(cid)
        else:
            bl_c.add(cid)
    bl_db["candidate_ids"] = sorted(bl_c)
    bl_db["phrase_ids"] = sorted(bl_p)
    _save_json(blacklist_path, bl_db)

    # 3. Merge pinyin/weight overrides -> community_overrides.json
    ov_db = _load_json(overrides_path, default={})
    if not isinstance(ov_db, dict):
        ov_db = {}
    for cid, ov in summary["edit_overrides"].items():
        entry = dict(ov_db.get(cid, {}))
        for k in ("pinyin_tone", "pinyin_seq", "weight_boost"):
            if k in ov and ov[k] is not None:
                entry[k] = ov[k]
        entry["source_patch_tag"] = tag
        entry["base_pack_id"] = summary["base_pack_id"]
        entry["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ov_db[cid] = entry
    _save_json(overrides_path, ov_db)

    # 4. Copy custom_clips audio -> work/segments_ogg/COMMUNITY_<tag>/
    community_dir = ogg_root / f"COMMUNITY_{tag}"
    merged_clips: list[dict[str, Any]] = []
    copied_ogg = 0
    for clip in summary["custom_clips"]:
        rel = str(clip.get("audio_rel", "")).replace("\\", "/")
        if not rel:
            continue
        _validate_zip_member(rel)
        if rel not in clips_bytes:
            raise FileNotFoundError(f"Custom clip audio missing in zip: {rel}")
        dst_name = PurePosixPath(rel).name
        community_dir.mkdir(parents=True, exist_ok=True)
        dst_path = community_dir / dst_name
        dst_path.write_bytes(clips_bytes[rel])
        copied_ogg += 1

        rec = dict(clip)
        rec["merged_ogg_path"] = str(dst_path.resolve())
        rec["community_tag"] = f"COMMUNITY_{tag}"
        merged_clips.append(rec)

    merge_manifest = {
        "schema_version": 1,
        "patch_zip": str(zip_path),
        "tag": tag,
        "base_pack_id": summary["base_pack_id"],
        "merged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backup_dir": str(backup_dir),
        "backed_up_files": backed_up,
        "counts": {
            "trims_merged": len(summary["trims"]),
            "overrides_merged": len(summary["edit_overrides"]),
            "disabled_merged": len(summary["disabled_ids"]),
            "custom_clips_copied": copied_ogg,
        },
        "custom_clips": merged_clips,
    }
    _save_json(manifest_out_path, merge_manifest)
    return merge_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect (default --dry-run) or merge (--apply) a .huozi-patch.zip into the dev bank."
    )
    parser.add_argument("patch_zip", type=Path, help="Path to .huozi-patch.zip")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Read-only preview (default).")
    mode_group.add_argument("--apply", action="store_true", help="Backup and merge patch into dev bank.")
    parser.add_argument("--tag", default=None, help="Tag for COMMUNITY_<tag> folder (default: derived from patch name).")
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK_DIR)
    parser.add_argument("--ogg-root", type=Path, default=DEFAULT_OGG_ROOT)
    parser.add_argument("--backup-root", type=Path, default=DEFAULT_BACKUP_ROOT)
    args = parser.parse_args()

    patch_data, clips_bytes = _read_patch_zip(args.patch_zip)
    summary = _summarize_patch(patch_data)

    tag = _sanitize_tag(args.tag or args.patch_zip.stem.replace(".huozi-patch", ""))
    mode_label = "apply" if args.apply else "dry-run"
    _print_preview(summary, clips_bytes, mode=mode_label)

    if args.apply:
        result = apply_patch(
            summary,
            clips_bytes,
            bank_dir=args.bank_dir,
            ogg_root=args.ogg_root,
            backup_root=args.backup_root,
            tag=tag,
            zip_path=args.patch_zip,
        )
        print("\n=== 合入完成 ===")
        print(json.dumps(result["counts"], ensure_ascii=False, indent=2))
        print(f"备份目录 : {result['backup_dir']}")
        print(f"合并清单 : {args.bank_dir / f'community_merge_{tag}.json'}")
    else:
        print("\n提示：当前为 --dry-run 只读预览，未修改任何文件。确认无误后可加 --apply 合入开发库。")


if __name__ == "__main__":
    main()
