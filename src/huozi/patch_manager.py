"""User overlay patch manager for non-destructive voicepack editing."""

from __future__ import annotations

import io
import json
import re
import shutil
import threading
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import soundfile as sf

PATCH_SCHEMA_VERSION = 1
TARGET_SAMPLE_RATE = 44100
MIN_WEIGHT_BOOST = -0.5
MAX_WEIGHT_BOOST = 0.5
MAX_UPLOAD_CACHE = 16


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clamp_weight_boost(val: float) -> float:
    return round(max(MIN_WEIGHT_BOOST, min(MAX_WEIGHT_BOOST, float(val))), 4)


def empty_patch(base_pack_id: str) -> dict[str, Any]:
    return {
        "schema_version": PATCH_SCHEMA_VERSION,
        "base_pack_id": base_pack_id,
        "updated_at": _now_iso(),
        "trims": {},
        "overrides": {},
        "custom_clips": [],
    }


def _validate_zip_member_name(name: str) -> PurePosixPath:
    if not name or "\x00" in name:
        raise ValueError(f"Invalid zip member name: {name!r}")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"Unsafe absolute path in zip: {name!r}")
    parts = normalized.split("/")
    if any(part == ".." for part in parts):
        raise ValueError(f"Path traversal detected in zip: {name!r}")
    return PurePosixPath(*[p for p in parts if p not in ("", ".")])


def _resample_linear(mono: np.ndarray, src_sr: int, dst_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    if src_sr == dst_sr or len(mono) == 0:
        return mono.astype(np.float32, copy=False)
    dst_len = max(1, int(round(len(mono) * (dst_sr / src_sr))))
    src_x = np.linspace(0.0, 1.0, len(mono), dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, dst_len, dtype=np.float64)
    return np.interp(dst_x, src_x, mono).astype(np.float32)


def decode_audio_to_44k_mono(raw_bytes: bytes, filename: str = "") -> tuple[np.ndarray, int]:
    """Decode WAV/OGG/FLAC/MP3 audio bytes into 44.1kHz mono float32 array."""
    if not raw_bytes:
        raise ValueError("上传的音频文件为空。")
    ext = Path(filename).suffix.lower() if filename else ""
    try:
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        fmt_hint = ext.lstrip(".").upper() if ext else "未知"
        raise ValueError(
            f"无法解码音频格式（{fmt_hint}）。当前运行环境支持 WAV、OGG、FLAC（及libsndfile编译支持的 MP3）。详情：{exc}"
        ) from exc
    mono = audio.mean(axis=1).astype(np.float32, copy=False)
    mono_44k = _resample_linear(mono, int(sr), TARGET_SAMPLE_RATE)
    return mono_44k, TARGET_SAMPLE_RATE


def compute_peaks(audio: np.ndarray, points: int = 240) -> list[float]:
    """Compute normalized 0.0~1.0 peak envelope with fixed number of bins."""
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


def slice_audio_wav_bytes(
    audio: np.ndarray,
    sr: int,
    start_ms: float | None = None,
    end_ms: float | None = None,
    fade_out: bool = True,
    fade_ms: float = 12.0,
) -> bytes:
    """Slice audio by ms and encode as 16-bit PCM WAV bytes."""
    total_ms = len(audio) / sr * 1000.0 if sr > 0 else 0.0
    s_ms = max(0.0, float(start_ms) if start_ms is not None else 0.0)
    e_ms = min(total_ms, float(end_ms) if end_ms is not None else total_ms)
    s_idx = max(0, min(len(audio), int(round(s_ms / 1000.0 * sr))))
    e_idx = max(s_idx, min(len(audio), int(round(e_ms / 1000.0 * sr))))
    chunk = audio[s_idx:e_idx].astype(np.float32, copy=True)
    if len(chunk) == 0:
        chunk = np.zeros(int(0.02 * sr), dtype=np.float32)
    elif fade_out and len(chunk) > 4:
        fade_len = min(len(chunk), max(2, int(round(fade_ms / 1000.0 * sr))))
        t = np.linspace(0.0, np.pi / 2.0, fade_len, dtype=np.float32)
        chunk[-fade_len:] *= np.cos(t)
    buf = io.BytesIO()
    sf.write(buf, chunk, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class UploadCache:
    """Bounded in-memory cache for uploaded custom audio clips pending trim/create."""

    def __init__(self, max_items: int = MAX_UPLOAD_CACHE) -> None:
        self._max_items = max_items
        self._lock = threading.RLock()
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def put(self, audio: np.ndarray, sr: int, filename: str) -> dict[str, Any]:
        upload_id = uuid.uuid4().hex[:16]
        duration_ms = round(len(audio) / sr * 1000.0, 2) if sr > 0 else 0.0
        peaks = compute_peaks(audio, points=240)
        entry = {
            "upload_id": upload_id,
            "filename": filename or "audio.wav",
            "audio": audio,
            "sample_rate": int(sr),
            "duration_ms": duration_ms,
            "peaks": peaks,
        }
        with self._lock:
            self._items[upload_id] = entry
            self._items.move_to_end(upload_id)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)
        return {
            "upload_id": upload_id,
            "filename": entry["filename"],
            "duration_ms": duration_ms,
            "sample_rate": int(sr),
            "peaks": peaks,
        }

    def get(self, upload_id: str) -> dict[str, Any]:
        with self._lock:
            item = self._items.get(upload_id)
            if item is None:
                raise KeyError(f"Upload not found or expired: {upload_id}")
            self._items.move_to_end(upload_id)
            return item


class PatchManager:
    """Manages per-voicepack .user_patch/ overlay files."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.uploads = UploadCache()

    @staticmethod
    def get_patch_dir(pack_path: Path) -> Path:
        return Path(pack_path).resolve() / ".user_patch"

    def _patch_json_path(self, pack_path: Path) -> Path:
        return self.get_patch_dir(pack_path) / "patch.json"

    def load_patch(self, pack_id: str, pack_path: Path) -> dict[str, Any]:
        with self._lock:
            pfile = self._patch_json_path(pack_path)
            if not pfile.exists():
                return empty_patch(pack_id)
            try:
                raw = json.loads(pfile.read_text(encoding="utf-8"))
            except Exception:
                return empty_patch(pack_id)
            patch = empty_patch(str(raw.get("base_pack_id") or pack_id))
            patch["schema_version"] = int(raw.get("schema_version") or PATCH_SCHEMA_VERSION)
            patch["updated_at"] = str(raw.get("updated_at") or _now_iso())
            patch["trims"] = dict(raw.get("trims") or {})
            patch["overrides"] = dict(raw.get("overrides") or {})
            patch["custom_clips"] = list(raw.get("custom_clips") or [])
            return patch

    def save_patch(self, pack_id: str, pack_path: Path, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            pdir = self.get_patch_dir(pack_path)
            pdir.mkdir(parents=True, exist_ok=True)
            patch["schema_version"] = PATCH_SCHEMA_VERSION
            patch["base_pack_id"] = pack_id
            patch["updated_at"] = _now_iso()
            pfile = pdir / "patch.json"
            pfile.write_text(json.dumps(patch, ensure_ascii=False, indent=2), encoding="utf-8")
            return patch

    def update_clip(
        self,
        pack_id: str,
        pack_path: Path,
        clip_id: str,
        *,
        start_ms: float | None = None,
        end_ms: float | None = None,
        pinyin_tone: str | None = None,
        pinyin_seq: list[str] | None = None,
        weight_boost: float | None = None,
        disabled: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            patch = self.load_patch(pack_id, pack_path)
            # Check if clip is a custom clip
            custom_match = next((c for c in patch["custom_clips"] if c.get("id") == clip_id), None)
            if custom_match is not None:
                if start_ms is not None:
                    custom_match["start_ms"] = round(max(0.0, float(start_ms)), 2)
                if end_ms is not None:
                    custom_match["end_ms"] = round(max(0.0, float(end_ms)), 2)
                if pinyin_seq is not None:
                    seq = [s.strip() for s in pinyin_seq if s and s.strip()]
                    if seq:
                        custom_match["pinyin_seq"] = seq
                        custom_match["pinyin_tone"] = seq[0] if len(seq) == 1 else "_".join(seq)
                        custom_match["kind"] = "char" if len(seq) == 1 else "phrase"
                elif pinyin_tone is not None and pinyin_tone.strip():
                    pt = pinyin_tone.strip()
                    custom_match["pinyin_tone"] = pt
                    custom_match["pinyin_seq"] = [p for p in re.split(r"[\s_]+", pt) if p]
                if weight_boost is not None:
                    custom_match["weight_boost"] = clamp_weight_boost(weight_boost)
                if disabled is not None:
                    custom_match["disabled"] = bool(disabled)
                return self.save_patch(pack_id, pack_path, patch)

            # Standard clip trim
            if start_ms is not None or end_ms is not None:
                cur_trim = dict(patch["trims"].get(clip_id) or {})
                if start_ms is not None:
                    cur_trim["start_ms"] = round(max(0.0, float(start_ms)), 2)
                if end_ms is not None:
                    cur_trim["end_ms"] = round(max(0.0, float(end_ms)), 2)
                if "start_ms" in cur_trim and "end_ms" in cur_trim and cur_trim["end_ms"] <= cur_trim["start_ms"]:
                    raise ValueError("end_ms 必须大于 start_ms。")
                patch["trims"][clip_id] = cur_trim

            # Standard clip override (pinyin / weight / disabled)
            if any(v is not None for v in (pinyin_tone, pinyin_seq, weight_boost, disabled)):
                cur_ov = dict(patch["overrides"].get(clip_id) or {})
                if pinyin_tone is not None and pinyin_tone.strip():
                    cur_ov["pinyin_tone"] = pinyin_tone.strip()
                if pinyin_seq is not None:
                    seq = [s.strip() for s in pinyin_seq if s and s.strip()]
                    if seq:
                        cur_ov["pinyin_seq"] = seq
                if weight_boost is not None:
                    cur_ov["weight_boost"] = clamp_weight_boost(weight_boost)
                if disabled is not None:
                    cur_ov["disabled"] = bool(disabled)
                patch["overrides"][clip_id] = cur_ov

            return self.save_patch(pack_id, pack_path, patch)

    def reset_clip(self, pack_id: str, pack_path: Path, clip_id: str) -> dict[str, Any]:
        with self._lock:
            if clip_id == "__all__":
                pdir = self.get_patch_dir(pack_path)
                if pdir.exists():
                    shutil.rmtree(pdir)
                return empty_patch(pack_id)

            patch = self.load_patch(pack_id, pack_path)
            patch["trims"].pop(clip_id, None)
            patch["overrides"].pop(clip_id, None)
            return self.save_patch(pack_id, pack_path, patch)

    def add_custom_clip(
        self,
        pack_id: str,
        pack_path: Path,
        audio_44k: np.ndarray,
        sr: int,
        text: str,
        pinyin_seq: list[str],
        start_ms: float = 0.0,
        end_ms: float | None = None,
        weight_boost: float = 0.25,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("显示字词不能为空。")
        seq = [s.strip() for s in pinyin_seq if s and s.strip()]
        if not seq:
            raise ValueError("拼音映射不能为空。")

        total_ms = len(audio_44k) / sr * 1000.0 if sr > 0 else 0.0
        s_ms = max(0.0, float(start_ms))
        e_ms = min(total_ms, float(end_ms) if end_ms is not None else total_ms)
        if e_ms <= s_ms:
            raise ValueError("end_ms 必须大于 start_ms。")

        s_idx = max(0, min(len(audio_44k), int(round(s_ms / 1000.0 * sr))))
        e_idx = max(s_idx + 1, min(len(audio_44k), int(round(e_ms / 1000.0 * sr))))
        cropped = audio_44k[s_idx:e_idx].astype(np.float32, copy=True)
        # Apply gentle 8ms fade edges to avoid clicks
        fade_len = min(len(cropped) // 4, int(round(0.008 * sr)))
        if fade_len > 2:
            t = np.linspace(0.0, np.pi / 2.0, fade_len, dtype=np.float32)
            cropped[:fade_len] *= np.sin(t)
            cropped[-fade_len:] *= np.cos(t)

        clip_id = f"custom_{uuid.uuid4().hex[:10]}"
        audio_rel = f"clips/{clip_id}.ogg"
        kind = "char" if len(seq) == 1 else "phrase"
        pinyin_tone = seq[0] if len(seq) == 1 else "_".join(seq)
        dur_ms = round(len(cropped) / sr * 1000.0, 2)

        with self._lock:
            pdir = self.get_patch_dir(pack_path)
            clips_dir = pdir / "clips"
            clips_dir.mkdir(parents=True, exist_ok=True)
            out_ogg = clips_dir / f"{clip_id}.ogg"
            sf.write(str(out_ogg), cropped, sr, format="OGG", subtype="VORBIS")

            patch = self.load_patch(pack_id, pack_path)
            entry = {
                "id": clip_id,
                "kind": kind,
                "text": clean_text,
                "pinyin_tone": pinyin_tone,
                "pinyin_seq": seq,
                "audio_rel": audio_rel,
                "start_ms": 0.0,
                "end_ms": dur_ms,
                "weight_boost": clamp_weight_boost(weight_boost),
                "disabled": False,
                "created_at": _now_iso(),
            }
            patch["custom_clips"].append(entry)
            self.save_patch(pack_id, pack_path, patch)
            return patch, entry

    def delete_custom_clip(self, pack_id: str, pack_path: Path, clip_id: str) -> dict[str, Any]:
        with self._lock:
            patch = self.load_patch(pack_id, pack_path)
            remaining: list[dict[str, Any]] = []
            removed: dict[str, Any] | None = None
            for entry in patch["custom_clips"]:
                if entry.get("id") == clip_id:
                    removed = entry
                else:
                    remaining.append(entry)
            if removed is None:
                raise KeyError(f"Custom clip not found: {clip_id}")
            patch["custom_clips"] = remaining
            audio_rel = removed.get("audio_rel")
            if audio_rel:
                pdir = self.get_patch_dir(pack_path)
                target = (pdir / audio_rel).resolve()
                try:
                    target.relative_to(pdir.resolve())
                    if target.exists():
                        target.unlink()
                except ValueError:
                    pass
            return self.save_patch(pack_id, pack_path, patch)

    def save_spliced_clip(
        self,
        pack_id: str,
        pack_path: Path,
        pinyin_tone: str,
        text: str,
        audio_mono_44k: np.ndarray,
        sr: int,
        recipe_segments: list[dict[str, Any]],
        weight_boost: float = 0.25,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Persist a multi-slot spliced syllable as a custom clip (replacing in-place by fixed ID)."""
        from .runtime_utils import normalize_tonal_pinyin

        pt, pb = normalize_tonal_pinyin(pinyin_tone)
        if not pb:
            raise ValueError(f"无效的带调拼音：{pinyin_tone!r}")
        clean_text = (text or "").strip() or pt
        clip_id = f"spliced_{pt}"
        audio_rel = f"clips/{clip_id}.ogg"

        mono = np.asarray(audio_mono_44k, dtype=np.float32)
        if mono.ndim > 1:
            mono = mono.mean(axis=1)
        if int(sr) != TARGET_SAMPLE_RATE and len(mono) > 0:
            mono = _resample_linear(mono, int(sr), TARGET_SAMPLE_RATE)
            out_sr = TARGET_SAMPLE_RATE
        else:
            out_sr = int(sr) if sr > 0 else TARGET_SAMPLE_RATE
        if len(mono) == 0:
            raise ValueError("拼装结果音频为空，无法保存。")

        dur_ms = round(len(mono) / float(out_sr) * 1000.0, 2)
        sanitized_recipe: list[dict[str, Any]] = []
        for seg in recipe_segments or []:
            if not isinstance(seg, dict) or not seg.get("clip_id"):
                continue
            sanitized_recipe.append(
                {
                    "slot": str(seg.get("slot") or "").strip().lower(),
                    "clip_id": str(seg["clip_id"]),
                    "start_ms": round(max(0.0, float(seg.get("start_ms", 0.0))), 2),
                    "end_ms": round(max(0.0, float(seg.get("end_ms", 0.0))), 2),
                    "gain": round(max(0.1, min(2.0, float(seg.get("gain", 1.0)))), 3),
                    "crossfade_ms": round(max(0.0, min(30.0, float(seg.get("crossfade_ms", 10.0)))), 2),
                    "text": str(seg.get("text") or ""),
                    "pinyin_tone": str(seg.get("pinyin_tone") or ""),
                }
            )

        with self._lock:
            pdir = self.get_patch_dir(pack_path)
            clips_dir = pdir / "clips"
            clips_dir.mkdir(parents=True, exist_ok=True)
            out_ogg = clips_dir / f"{clip_id}.ogg"
            sf.write(str(out_ogg), mono, out_sr, format="OGG", subtype="VORBIS")

            patch = self.load_patch(pack_id, pack_path)
            entry: dict[str, Any] = {
                "id": clip_id,
                "kind": "char",
                "text": clean_text,
                "pinyin_tone": pt,
                "pinyin_seq": [pt],
                "audio_rel": audio_rel,
                "start_ms": 0.0,
                "end_ms": dur_ms,
                "weight_boost": clamp_weight_boost(weight_boost),
                "disabled": False,
                "is_spliced": True,
                "splice_recipe": sanitized_recipe,
                "created_at": _now_iso(),
            }
            existing_idx = next(
                (i for i, c in enumerate(patch["custom_clips"]) if c.get("id") == clip_id),
                None,
            )
            if existing_idx is not None:
                patch["custom_clips"][existing_idx] = entry
            else:
                patch["custom_clips"].append(entry)
            self.save_patch(pack_id, pack_path, patch)
            return patch, entry

    def get_spliced_recipes(self, pack_path: Path) -> dict[str, dict[str, Any]]:
        """Return {pinyin_tone: clip_record} for all saved multi-slot spliced clips."""
        pfile = self._patch_json_path(pack_path)
        if not pfile.exists():
            return {}
        try:
            raw = json.loads(pfile.read_text(encoding="utf-8"))
        except Exception:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for entry in raw.get("custom_clips") or []:
            if not isinstance(entry, dict):
                continue
            cid = str(entry.get("id") or "")
            if cid.startswith("spliced_") or entry.get("splice_recipe"):
                pt = str(entry.get("pinyin_tone") or "").strip().lower()
                if pt:
                    out[pt] = entry
        return out

    def get_summary(self, pack_id: str, pack_path: Path) -> dict[str, Any]:
        patch = self.load_patch(pack_id, pack_path)
        trims = patch.get("trims") or {}
        overrides = patch.get("overrides") or {}
        custom_clips = patch.get("custom_clips") or []
        disabled_count = sum(1 for v in overrides.values() if isinstance(v, dict) and v.get("disabled"))
        non_disabled_overrides = sum(
            1
            for v in overrides.values()
            if isinstance(v, dict)
            and any(k in v for k in ("pinyin_tone", "pinyin_seq", "weight_boost"))
        )
        total_ids = set(trims.keys()) | set(overrides.keys()) | {c.get("id") for c in custom_clips if c.get("id")}
        return {
            "ok": True,
            "base_pack_id": pack_id,
            "counts": {
                "trims": len(trims),
                "overrides": non_disabled_overrides,
                "disabled": disabled_count,
                "custom_clips": len(custom_clips),
                "total_modified": len(total_ids),
            },
            "custom_clips": custom_clips,
        }

    def export_patch_zip(self, pack_id: str, pack_path: Path) -> tuple[bytes, str]:
        patch = self.load_patch(pack_id, pack_path)
        pdir = self.get_patch_dir(pack_path)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "patch.json",
                json.dumps(patch, ensure_ascii=False, indent=2).encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            for clip in patch.get("custom_clips") or []:
                rel = str(clip.get("audio_rel") or "")
                if not rel:
                    continue
                src = (pdir / rel).resolve()
                try:
                    src.relative_to(pdir.resolve())
                except ValueError:
                    continue
                if src.exists():
                    zf.write(str(src), arcname=rel.replace("\\", "/"), compress_type=zipfile.ZIP_STORED)
        filename = f"{pack_id}_patch.huozi-patch.zip"
        return buf.getvalue(), filename

    def import_patch_zip(self, pack_id: str, pack_path: Path, zip_bytes: bytes) -> dict[str, Any]:
        if not zip_bytes:
            raise ValueError("补丁包文件为空。")
        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise ValueError("无效的 ZIP 补丁包。") from exc

        with self._lock:
            pdir = self.get_patch_dir(pack_path)
            clips_dir = pdir / "clips"
            pdir.mkdir(parents=True, exist_ok=True)
            clips_dir.mkdir(parents=True, exist_ok=True)

            incoming_patch: dict[str, Any] | None = None
            extracted_files: dict[str, bytes] = {}
            with zf:
                for info in zf.infolist():
                    rel = _validate_zip_member_name(info.filename)
                    if not rel.parts or info.is_dir():
                        continue
                    rel_str = rel.as_posix()
                    if rel_str == "patch.json":
                        incoming_patch = json.loads(zf.read(info).decode("utf-8"))
                    elif rel_str.startswith("clips/"):
                        extracted_files[rel_str] = zf.read(info)

            if incoming_patch is None:
                raise ValueError("补丁包中缺少 patch.json。")

            for rel_str, data in extracted_files.items():
                dest = (pdir / rel_str).resolve()
                try:
                    dest.relative_to(pdir.resolve())
                except ValueError as exc:
                    raise ValueError(f"Unsafe clip path: {rel_str!r}") from exc
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)

            merged = self.load_patch(pack_id, pack_path)
            for cid, trim in (incoming_patch.get("trims") or {}).items():
                if isinstance(trim, dict):
                    merged["trims"][str(cid)] = dict(trim)
            for cid, ov in (incoming_patch.get("overrides") or {}).items():
                if isinstance(ov, dict):
                    cur = dict(merged["overrides"].get(str(cid)) or {})
                    cur.update(ov)
                    merged["overrides"][str(cid)] = cur

            existing_by_id = {c.get("id"): idx for idx, c in enumerate(merged["custom_clips"])}
            for clip in incoming_patch.get("custom_clips") or []:
                if not isinstance(clip, dict) or not clip.get("id"):
                    continue
                cid = str(clip["id"])
                if cid in existing_by_id:
                    merged["custom_clips"][existing_by_id[cid]] = dict(clip)
                else:
                    merged["custom_clips"].append(dict(clip))
                    existing_by_id[cid] = len(merged["custom_clips"]) - 1

            self.save_patch(pack_id, pack_path, merged)
            return self.get_summary(pack_id, pack_path)
