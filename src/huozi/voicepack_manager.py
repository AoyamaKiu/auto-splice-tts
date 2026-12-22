"""Voicepack discovery, selection, and safe ZIP import manager."""

from __future__ import annotations

import io
import json
import re
import shutil
import sys
import tempfile
import threading
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from .synthesize import HuoziSynthesizer


def _resolve_project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


DEFAULT_PROJECT_ROOT = _resolve_project_root()
DEFAULT_VOICEPACKS_DIR = DEFAULT_PROJECT_ROOT / "voicepacks"
DEFAULT_DEV_BANK_DIR = DEFAULT_PROJECT_ROOT / "output" / "huozi_bank"

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_pack_id(raw_id: str, fallback: str = "imported_pack") -> str:
    cleaned = _SAFE_ID_RE.sub("_", (raw_id or "").strip()).strip("._-")
    if not cleaned:
        cleaned = _SAFE_ID_RE.sub("_", (fallback or "imported_pack").strip()).strip("._-")
    return cleaned or "imported_pack"


def _validate_zip_member_name(name: str) -> PurePosixPath:
    """Reject Zip Slip attempts (absolute paths, drive letters, '..' segments)."""
    if not name or "\x00" in name:
        raise ValueError(f"Invalid zip member name: {name!r}")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"Unsafe absolute path in zip: {name!r}")
    parts = normalized.split("/")
    if any(part == ".." for part in parts):
        raise ValueError(f"Path traversal detected in zip: {name!r}")
    return PurePosixPath(*[p for p in parts if p not in ("", ".")])


def _extract_stats(manifest: dict[str, Any], index_path: Path, phrase_index_path: Path) -> dict[str, Any]:
    stats = dict(manifest.get("stats") or {})
    if stats:
        return stats
    try:
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        idx_stats = idx_data.get("stats") or {}
        total_slices = (
            idx_stats.get("total_slices")
            or idx_stats.get("indexed_candidates")
            or sum(len(v) for v in (idx_data.get("by_pinyin_base") or {}).values())
        )
        tonal_syls = idx_stats.get("tonal_syllables") or len(idx_data.get("by_pinyin_tone") or {})
        base_syls = idx_stats.get("base_syllables") or len(idx_data.get("by_pinyin_base") or {})
    except Exception:
        total_slices = 0
        tonal_syls = 0
        base_syls = 0
    phrase_count = 0
    if phrase_index_path.exists():
        try:
            pdata = json.loads(phrase_index_path.read_text(encoding="utf-8"))
            pstats = pdata.get("stats") or {}
            phrase_count = (
                pstats.get("phrase_count")
                or pstats.get("total_phrases")
                or len(pdata.get("by_pinyin_tone") or {})
            )
        except Exception:
            phrase_count = 0
    return {
        "total_slices": int(total_slices),
        "tonal_syllables": int(tonal_syls),
        "base_syllables": int(base_syls),
        "phrase_count": int(phrase_count),
    }


def _public_pack_info(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": entry["id"],
        "name": entry["name"],
        "version": entry["version"],
        "description": entry["description"],
        "stats": entry["stats"],
        "is_dev": bool(entry["is_dev"]),
    }


class VoicepackManager:
    """Manages local voicepack directories, ZIP imports, and active synthesizer cache."""

    def __init__(
        self,
        voicepacks_dir: Path | str | None = None,
        dev_bank_dir: Path | str | None = None,
    ) -> None:
        self.voicepacks_dir = Path(voicepacks_dir).resolve() if voicepacks_dir else DEFAULT_VOICEPACKS_DIR.resolve()
        self.dev_bank_dir = Path(dev_bank_dir).resolve() if dev_bank_dir else DEFAULT_DEV_BANK_DIR.resolve()
        self._lock = threading.RLock()
        self._packs: dict[str, dict[str, Any]] = {}
        self._active_id: str | None = None
        self._synth_cache: dict[str, HuoziSynthesizer] = {}
        self.refresh()

    def refresh(self) -> list[dict[str, Any]]:
        with self._lock:
            found: dict[str, dict[str, Any]] = {}
            if self.voicepacks_dir.exists():
                for child in sorted(self.voicepacks_dir.iterdir(), key=lambda p: p.name.lower()):
                    if not child.is_dir():
                        continue
                    manifest_path = child / "manifest.json"
                    index_path = child / "tonal_index.json"
                    if not (manifest_path.exists() and index_path.exists()):
                        continue
                    try:
                        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    pack_id = _sanitize_pack_id(str(manifest.get("id") or child.name), fallback=child.name)
                    phrase_path = child / "phrase_index.json"
                    found[pack_id] = {
                        "id": pack_id,
                        "name": str(manifest.get("name") or pack_id),
                        "version": str(manifest.get("version") or "1.0.0"),
                        "description": str(manifest.get("description") or ""),
                        "stats": _extract_stats(manifest, index_path, phrase_path),
                        "is_dev": False,
                        "path": child.resolve(),
                    }

            if not found:
                dev_index = self.dev_bank_dir / "tonal_index.json"
                if dev_index.exists():
                    dev_phrase = self.dev_bank_dir / "phrase_index.json"
                    found["dev_local"] = {
                        "id": "dev_local",
                        "name": "籽岷 · 本地开发库",
                        "version": "dev",
                        "description": "来自 output/huozi_bank/ 的本地开发回退语音包",
                        "stats": _extract_stats({}, dev_index, dev_phrase),
                        "is_dev": True,
                        "path": self.dev_bank_dir,
                    }

            self._packs = found
            if self._active_id not in self._packs:
                self._active_id = next(iter(self._packs.keys()), None)
            # Evict stale synthesizers
            for pid in list(self._synth_cache.keys()):
                if pid not in self._packs:
                    self._synth_cache.pop(pid, None)
            return [_public_pack_info(p) for p in self._packs.values()]

    @property
    def active_id(self) -> str | None:
        with self._lock:
            return self._active_id

    def list_packs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [_public_pack_info(p) for p in self._packs.values()]

    def get_active_pack(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._active_id or self._active_id not in self._packs:
                return None
            return _public_pack_info(self._packs[self._active_id])

    def select_pack(self, pack_id: str) -> dict[str, Any]:
        with self._lock:
            if pack_id not in self._packs:
                self.refresh()
            if pack_id not in self._packs:
                raise KeyError(f"Voicepack not found: {pack_id}")
            self._active_id = pack_id
            return _public_pack_info(self._packs[pack_id])

    def get_active_pack_path(self) -> Path | None:
        with self._lock:
            if not self._active_id or self._active_id not in self._packs:
                return None
            return Path(self._packs[self._active_id]["path"]).resolve()

    def reload_active_patch(self, patch: dict[str, Any] | None = None) -> None:
        with self._lock:
            if not self._active_id or self._active_id not in self._packs:
                return
            pid = self._active_id
            synth = self._synth_cache.get(pid)
            if synth is None:
                return
            pdir = Path(self._packs[pid]["path"]).resolve() / ".user_patch"
            if patch is None:
                pfile = pdir / "patch.json"
                if pfile.exists():
                    patch = json.loads(pfile.read_text(encoding="utf-8"))
                else:
                    patch = {}
            synth.apply_user_patch(patch, patch_dir=pdir)

    def get_active_synthesizer(self) -> HuoziSynthesizer | None:
        with self._lock:
            if not self._active_id or self._active_id not in self._packs:
                return None
            pid = self._active_id
            if pid not in self._synth_cache:
                entry = self._packs[pid]
                self._synth_cache[pid] = HuoziSynthesizer.from_voicepack(entry["path"])
            return self._synth_cache[pid]

    def import_zip(self, zip_bytes: bytes, filename: str = "voicepack.zip") -> dict[str, Any]:
        """Safely validate and import a voicepack ZIP archive."""
        if not zip_bytes:
            raise ValueError("Empty zip payload.")
        stem_fallback = Path(filename or "voicepack.zip").stem
        if stem_fallback.lower().endswith(".huozi"):
            stem_fallback = stem_fallback[:-6]

        with tempfile.TemporaryDirectory(prefix="huozi_import_") as tmp_str:
            tmp_dir = Path(tmp_str).resolve()
            try:
                zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
            except zipfile.BadZipFile as exc:
                raise ValueError("Invalid ZIP archive.") from exc

            with zf:
                for info in zf.infolist():
                    rel = _validate_zip_member_name(info.filename)
                    if not rel.parts:
                        continue
                    dest = (tmp_dir / Path(*rel.parts)).resolve()
                    try:
                        dest.relative_to(tmp_dir)
                    except ValueError as exc:
                        raise ValueError(f"Unsafe zip extraction target: {info.filename!r}") from exc
                    if info.is_dir():
                        dest.mkdir(parents=True, exist_ok=True)
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst)

            # Support root-level manifest.json or single-level subdirectory containing manifest.json
            pack_root: Path | None = None
            if (tmp_dir / "manifest.json").exists() and (tmp_dir / "tonal_index.json").exists():
                pack_root = tmp_dir
            else:
                subdirs = [d for d in tmp_dir.iterdir() if d.is_dir() and not d.name.startswith("__MACOSX")]
                candidates = [
                    d for d in subdirs if (d / "manifest.json").exists() and (d / "tonal_index.json").exists()
                ]
                if len(candidates) == 1:
                    pack_root = candidates[0]

            if pack_root is None:
                raise ValueError("ZIP must contain manifest.json and tonal_index.json at root or in a single top-level folder.")

            try:
                manifest = json.loads((pack_root / "manifest.json").read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError("manifest.json is not valid UTF-8 JSON.") from exc

            raw_id = str(manifest.get("id") or pack_root.name or stem_fallback)
            pack_id = _sanitize_pack_id(raw_id, fallback=stem_fallback)

            with self._lock:
                self.voicepacks_dir.mkdir(parents=True, exist_ok=True)
                target_dir = (self.voicepacks_dir / pack_id).resolve()
                try:
                    target_dir.relative_to(self.voicepacks_dir.resolve())
                except ValueError as exc:
                    raise ValueError(f"Invalid target voicepack id: {pack_id!r}") from exc

                staging_dir = self.voicepacks_dir / f".staging_{pack_id}"
                if staging_dir.exists():
                    shutil.rmtree(staging_dir)
                shutil.copytree(pack_root, staging_dir)

                if target_dir.exists():
                    shutil.rmtree(target_dir)
                staging_dir.rename(target_dir)

                # Invalidate cache for replaced pack and refresh
                self._synth_cache.pop(pack_id, None)
                self.refresh()
                self._active_id = pack_id
                return _public_pack_info(self._packs[pack_id])
