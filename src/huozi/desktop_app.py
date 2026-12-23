"""Huozi TTS desktop entry point (PyWebView + local REST API & static server)."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import webbrowser
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pypinyin import Style, pinyin as pypinyin_func

from .runtime_utils import normalize_tonal_pinyin
from .patch_manager import (
    PatchManager,
    compute_peaks,
    decode_audio_to_44k_mono,
    slice_audio_wav_bytes,
)
from .syllable_splicer import (
    decompose_syllable_parts,
    load_syllable_map,
    recommend_slots_for_syllable,
    splice_multi_segments,
    suggest_slot_window,
)
from .synthesize import compute_waveform_envelope, encode_audio_bytes
from .voicepack_manager import DEFAULT_VOICEPACKS_DIR, VoicepackManager

APP_VERSION = "1.2.0"


def _resolve_default_ui_dir() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand = Path(meipass) / "src" / "huozi" / "ui"
            if cand.exists():
                return cand
        return Path(sys.executable).resolve().parent / "src" / "huozi" / "ui"
    return Path(__file__).resolve().parent / "ui"


DEFAULT_UI_DIR = _resolve_default_ui_dir()


def _build_openapi_spec(port: int) -> dict[str, Any]:
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "auto-splice-tts Local API",
            "version": APP_VERSION,
            "description": "Local REST API for auto-splice-tts movable-type Mandarin synthesis, voicepack management, and non-destructive user patch editing.",
        },
        "servers": [{"url": f"http://127.0.0.1:{port}"}],
        "paths": {
            "/api/health": {"get": {"summary": "Health check and active voicepack status", "responses": {"200": {"description": "OK"}}}},
            "/api/openapi.json": {"get": {"summary": "OpenAPI 3.0 specification", "responses": {"200": {"description": "OpenAPI JSON"}}}},
            "/api/voicepacks": {"get": {"summary": "List available voicepacks", "responses": {"200": {"description": "Voicepack list"}}}},
            "/api/voicepacks/select": {"post": {"summary": "Select active voicepack", "responses": {"200": {"description": "Selected voicepack"}}}},
            "/api/voicepacks/import": {"post": {"summary": "Import a voicepack ZIP archive", "responses": {"200": {"description": "Imported voicepack"}}}},
            "/api/synthesize": {
                "post": {
                    "summary": "Synthesize speech (JSON with base64 audio, 100-point waveform, token trace incl. clip_id)",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["text"],
                                    "properties": {
                                        "text": {"type": "string"},
                                        "speed": {"type": "number", "default": 1.0},
                                        "gap_ms": {"type": "number", "default": 15.0},
                                        "crossfade_ms": {"type": "number", "default": 12.0},
                                        "phrase_mode": {"type": "string", "enum": ["tonal", "toneless", "off"], "default": "tonal"},
                                        "style": {"type": "string", "enum": ["expressive", "balanced"], "default": "expressive"},
                                        "prefer_char": {"type": "boolean", "default": False},
                                        "randomize": {"type": "boolean", "default": True},
                                        "splice": {"type": "boolean", "default": True, "description": "Enable four-hu pure-DSP initial+final syllable splicing before fuzzy fallback."},
                                        "fuzzy": {"type": "boolean", "default": True},
                                        "overrides": {"type": "object"},
                                        "format": {"type": "string", "enum": ["wav", "ogg"], "default": "wav"},
                                        "seed": {"type": "integer", "nullable": True, "default": 42},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Synthesis JSON response"}},
                }
            },
            "/api/synthesize/raw": {
                "post": {
                    "summary": "Synthesize speech and return raw audio/wav or audio/ogg bytes (supports splice=true/false)",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["text"],
                                    "properties": {
                                        "text": {"type": "string"},
                                        "speed": {"type": "number", "default": 1.0},
                                        "gap_ms": {"type": "number", "default": 15.0},
                                        "crossfade_ms": {"type": "number", "default": 12.0},
                                        "phrase_mode": {"type": "string", "enum": ["tonal", "toneless", "off"], "default": "tonal"},
                                        "style": {"type": "string", "enum": ["expressive", "balanced"], "default": "expressive"},
                                        "prefer_char": {"type": "boolean", "default": False},
                                        "randomize": {"type": "boolean", "default": True},
                                        "splice": {"type": "boolean", "default": True, "description": "Enable four-hu pure-DSP initial+final syllable splicing before fuzzy fallback."},
                                        "fuzzy": {"type": "boolean", "default": True},
                                        "overrides": {"type": "object"},
                                        "format": {"type": "string", "enum": ["wav", "ogg"], "default": "wav"},
                                        "seed": {"type": "integer", "nullable": True, "default": 42},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Binary audio stream with X-Duration-Sec header"}},
                }
            },
            "/api/clips": {"get": {"summary": "Search/filter clips in active voicepack", "responses": {"200": {"description": "Clip list"}}}},
            "/api/clips/{clip_id}": {"get": {"summary": "Get single clip metadata", "responses": {"200": {"description": "Clip metadata"}}}},
            "/api/clips/{clip_id}/waveform": {"get": {"summary": "Get 240-point waveform envelope around a clip", "responses": {"200": {"description": "Waveform peaks"}}}},
            "/api/clips/{clip_id}/audio": {"get": {"summary": "Stream sliced clip WAV preview", "responses": {"200": {"description": "audio/wav"}}}},
            "/api/patch/clip": {"post": {"summary": "Update trim, pinyin, weight_boost, or disabled flag for a clip", "responses": {"200": {"description": "Updated clip item"}}}},
            "/api/patch/reset": {"post": {"summary": "Reset patch for one clip or '__all__'", "responses": {"200": {"description": "Reset OK"}}}},
            "/api/pinyin/preview": {"post": {"summary": "Convert text to tonal pinyin sequence", "responses": {"200": {"description": "Pinyin preview"}}}},
            "/api/patch/custom/upload": {"post": {"summary": "Upload custom audio (WAV/OGG/FLAC/MP3) for trimming", "responses": {"200": {"description": "Upload info + 240 peaks"}}}},
            "/api/patch/custom/upload/{upload_id}/audio": {"get": {"summary": "Stream WAV preview of uploaded custom audio", "responses": {"200": {"description": "audio/wav"}}}},
            "/api/patch/custom/create": {"post": {"summary": "Trim uploaded audio and register as custom clip in patch", "responses": {"200": {"description": "Created custom clip item"}}}},
            "/api/patch/custom/delete": {"post": {"summary": "Delete a custom clip from patch", "responses": {"200": {"description": "Delete OK"}}}},
            "/api/patch/summary": {"get": {"summary": "Get current patch change counts and custom clips", "responses": {"200": {"description": "Patch summary"}}}},
            "/api/patch/export": {"get": {"summary": "Export current user patch as .huozi-patch.zip", "responses": {"200": {"description": "Binary ZIP"}}}},
            "/api/patch/import": {"post": {"summary": "Import and merge a .huozi-patch.zip archive", "responses": {"200": {"description": "Merged patch summary"}}}},
            "/api/splice/syllables": {
                "get": {
                    "summary": "List 412 standard Mandarin syllables with structural decomposition and coverage status",
                    "parameters": [
                        {"name": "filter", "in": "query", "schema": {"type": "string", "enum": ["missing", "all", "saved"], "default": "missing"}},
                        {"name": "q", "in": "query", "schema": {"type": "string", "default": ""}},
                    ],
                    "responses": {"200": {"description": "Syllable index and summary"}},
                }
            },
            "/api/splice/recommend": {
                "get": {
                    "summary": "Get 4-slot default recommendation or saved splice recipe for a syllable and tone",
                    "parameters": [
                        {"name": "syllable", "in": "query", "required": True, "schema": {"type": "string"}},
                        {"name": "tone", "in": "query", "schema": {"type": "string", "default": "1"}},
                        {"name": "force_auto", "in": "query", "schema": {"type": "integer", "enum": [0, 1], "default": 0}},
                    ],
                    "responses": {"200": {"description": "4-slot waveform metadata"}},
                }
            },
            "/api/splice/slot_info": {
                "get": {
                    "summary": "Compute slot context window, suggested trim selection, and 180-point peaks for a clip",
                    "parameters": [
                        {"name": "clip_id", "in": "query", "required": True, "schema": {"type": "string"}},
                        {"name": "slot", "in": "query", "schema": {"type": "string", "enum": ["initial", "medial", "vowel", "coda"], "default": "vowel"}},
                    ],
                    "responses": {"200": {"description": "Slot info"}},
                }
            },
            "/api/splice/preview": {
                "post": {
                    "summary": "Render 1-4 trimmed slot segments into preview WAV",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["segments"],
                                    "properties": {
                                        "pinyin_tone": {"type": "string"},
                                        "segments": {"type": "array", "items": {"type": "object"}},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Preview WAV base64 and waveform"}},
                }
            },
            "/api/splice/save": {
                "post": {
                    "summary": "Render and persist 1-4 slot segments into .user_patch/clips/spliced_<pinyin_tone>.ogg",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["pinyin_tone", "segments"],
                                    "properties": {
                                        "pinyin_tone": {"type": "string"},
                                        "text": {"type": "string"},
                                        "weight_boost": {"type": "number", "default": 0.25},
                                        "segments": {"type": "array", "items": {"type": "object"}},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Saved custom clip item and patch summary"}},
                }
            },
        },
    }


def _parse_multipart_file(content_type: str, body: bytes) -> tuple[bytes, str]:
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_bytes + body)
    if not msg.is_multipart():
        raise ValueError("Expected multipart/form-data payload.")
    for part in msg.iter_parts():
        disp = part.get("Content-Disposition", "")
        if "form-data" not in disp:
            continue
        name = part.get_param("name", header="Content-Disposition")
        if name == "file":
            filename = part.get_filename() or "upload.bin"
            payload = part.get_payload(decode=True)
            if payload is None:
                raw_text = part.get_payload()
                payload = raw_text.encode("latin-1") if isinstance(raw_text, str) else b""
            return payload, filename
    raise ValueError("Missing 'file' field in multipart/form-data payload.")


class HuoziHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        manager: VoicepackManager,
        patch_manager: PatchManager,
        ui_dir: Path,
    ) -> None:
        super().__init__(server_address, handler_class)
        self.manager = manager
        self.patch_manager = patch_manager
        self.ui_dir = ui_dir.resolve()
        self.bound_port = int(self.server_address[1])


class HuoziRequestHandler(BaseHTTPRequestHandler):
    server: HuoziHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _set_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename")
        self.send_header("Access-Control-Expose-Headers", "X-Duration-Sec, Content-Disposition")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._set_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_binary(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self._set_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        length_str = self.headers.get("Content-Length", "0").strip()
        length = int(length_str) if length_str.isdigit() else 0
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> dict[str, Any]:
        body = self._read_body()
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _read_upload_payload(self, default_name: str = "upload.bin") -> tuple[bytes, str]:
        ctype = self.headers.get("Content-Type", "")
        raw_body = self._read_body()
        if "multipart/form-data" in ctype.lower():
            return _parse_multipart_file(ctype, raw_body)
        raw_fn = self.headers.get("X-Filename", default_name)
        return raw_body, urllib.parse.unquote(raw_fn)

    def _require_active(self) -> tuple[str, Path, Any]:
        pack_id = self.server.manager.active_id
        pack_path = self.server.manager.get_active_pack_path()
        synth = self.server.manager.get_active_synthesizer()
        if not pack_id or pack_path is None or synth is None:
            raise LookupError("No voicepack loaded.")
        return pack_id, pack_path, synth

    def _run_synthesis(self, params: dict[str, Any]) -> tuple[bytes, str, str, float, list[float], list[dict[str, Any]], dict[str, Any]]:
        text = str(params.get("text") or "")
        if not text.strip():
            raise ValueError("Field 'text' cannot be empty.")
        _, _, synth = self._require_active()

        speed = float(params.get("speed", 1.0))
        gap_ms = float(params.get("gap_ms", 15.0))
        crossfade_ms = float(params.get("crossfade_ms", 12.0))
        phrase_mode = str(params.get("phrase_mode", "tonal"))
        style = str(params.get("style", "expressive"))
        prefer_char = bool(params.get("prefer_char", False))
        randomize = bool(params.get("randomize", True))
        splice = bool(params.get("splice", True))
        fuzzy = bool(params.get("fuzzy", True))
        overrides = params.get("overrides") if isinstance(params.get("overrides"), dict) else None
        seed_raw = params.get("seed", 42)
        seed = int(seed_raw) if seed_raw is not None else None
        req_format = str(params.get("format", "wav"))

        audio, sr, trace, summary = synth.synthesize(
            text=text,
            speed=speed,
            gap_ms=gap_ms,
            crossfade_ms=crossfade_ms,
            prefer_char=prefer_char,
            randomize=randomize,
            seed=seed,
            style=style,
            phrase_mode=phrase_mode,
            overrides=overrides,
            fuzzy=fuzzy,
            splice=splice,
        )
        audio_bytes, mime, norm_fmt = encode_audio_bytes(audio, sr, fmt=req_format)
        waveform = list(summary.get("waveform") or [])
        duration_sec = round(float(summary.get("duration_ms", 0.0)) / 1000.0, 4)
        stats = {k: v for k, v in summary.items() if k != "waveform"}
        return audio_bytes, mime, norm_fmt, duration_sec, waveform, trace, stats

    def _build_slot_payload(
        self,
        synth: Any,
        clip_id: str,
        slot_name: str,
        override_spec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = synth.get_clip_entry(clip_id)
        raw = entry["raw"]
        mono, sr = synth._load_wav(raw["wav_path"])
        total_ms = (len(mono) / float(sr) * 1000.0) if sr > 0 else 0.0
        pt_raw = str(raw.get("pinyin_tone") or "")
        pb_raw = str(raw.get("pinyin_base") or "")
        init_guess = ""
        if pb_raw:
            init_guess = decompose_syllable_parts(pb_raw)["initial"]
        ctx_s, ctx_e, sel_s, sel_e = suggest_slot_window(mono, sr, init_guess, slot_name, candidate=raw)
        gain = 1.0
        crossfade_ms = 10.0
        if override_spec:
            if override_spec.get("start_ms") is not None:
                sel_s = round(max(0.0, min(total_ms, float(override_spec["start_ms"]))), 2)
            if override_spec.get("end_ms") is not None:
                sel_e = round(max(sel_s, min(total_ms, float(override_spec["end_ms"]))), 2)
            ctx_s = round(max(0.0, min(ctx_s, sel_s - 60.0)), 2)
            ctx_e = round(min(total_ms, max(ctx_e, sel_e + 60.0)), 2)
            if override_spec.get("gain") is not None:
                gain = round(max(0.1, min(2.0, float(override_spec["gain"]))), 3)
            if override_spec.get("crossfade_ms") is not None:
                crossfade_ms = round(max(0.0, min(30.0, float(override_spec["crossfade_ms"]))), 2)
        cs_i = max(0, min(len(mono), int(round(ctx_s / 1000.0 * sr))))
        ce_i = max(cs_i + 1, min(len(mono), int(round(ctx_e / 1000.0 * sr))))
        peaks = compute_peaks(mono[cs_i:ce_i], points=180)
        text = str(raw.get("char") if entry["kind"] == "char" else raw.get("source_zh") or "")
        return {
            "slot": slot_name,
            "enabled": True,
            "clip_id": clip_id,
            "text": text,
            "pinyin_tone": pt_raw,
            "ctx_start_ms": ctx_s,
            "ctx_end_ms": ctx_e,
            "start_ms": sel_s,
            "end_ms": sel_e,
            "gain": gain,
            "crossfade_ms": crossfade_ms,
            "peaks": peaks,
        }

    def _render_splice_segments(self, synth: Any, segments: list[dict[str, Any]]) -> tuple[Any, int]:
        def _loader(spec: dict[str, Any]) -> tuple[Any, int]:
            cid = str(spec.get("clip_id") or "").strip()
            if not cid:
                raise ValueError("槽位片段缺少 clip_id。")
            entry = synth.get_clip_entry(cid)
            return synth._load_wav(entry["raw"]["wav_path"])

        return splice_multi_segments(segments, _loader)

    def _serve_static(self, req_path: str) -> None:
        rel_str = urllib.parse.unquote(req_path).lstrip("/")
        if not rel_str:
            rel_str = "index.html"
        ui_dir = self.server.ui_dir
        target = (ui_dir / rel_str).resolve()
        try:
            target.relative_to(ui_dir)
        except ValueError:
            self._send_json(403, {"ok": False, "error": "Forbidden"})
            return

        if not target.exists() or target.is_dir():
            fallback = ui_dir / "index.html"
            if rel_str == "index.html" or not target.exists():
                if fallback.exists() and rel_str in ("", "index.html"):
                    target = fallback
                else:
                    self._send_json(404, {"ok": False, "error": f"Static file not found: {rel_str}"})
                    return

        content = target.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(target))
        if not mime_type:
            mime_type = "application/octet-stream"
        if mime_type.startswith("text/") or mime_type in ("application/javascript", "application/json"):
            mime_type = f"{mime_type}; charset=utf-8"

        self._send_binary(200, content, mime_type)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        def _qs_str(key: str, default: str = "") -> str:
            vals = qs.get(key)
            return vals[0] if vals else default

        def _qs_float(key: str, default: float | None = None) -> float | None:
            raw = _qs_str(key, "")
            if not raw:
                return default
            return float(raw)

        def _qs_int(key: str, default: int = 0) -> int:
            raw = _qs_str(key, "")
            if not raw:
                return default
            return int(raw)

        try:
            if path == "/api/health":
                packs = self.server.manager.list_packs()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "version": APP_VERSION,
                        "port": self.server.bound_port,
                        "active_pack_id": self.server.manager.active_id,
                        "pack_count": len(packs),
                    },
                )
                return

            if path == "/api/openapi.json":
                self._send_json(200, _build_openapi_spec(self.server.bound_port))
                return

            if path == "/api/voicepacks":
                packs = self.server.manager.list_packs()
                self._send_json(200, {"active_id": self.server.manager.active_id, "packs": packs})
                return

            if path == "/api/clips":
                _, _, synth = self._require_active()
                q = _qs_str("q", "")
                kind = _qs_str("kind", "all")
                modified_only = _qs_str("modified_only", "0") in ("1", "true", "True")
                syllable = _qs_str("syllable", "")
                limit = _qs_int("limit", 60)
                offset = _qs_int("offset", 0)
                total, items = synth.list_clips(
                    q=q, kind=kind, modified_only=modified_only, syllable=syllable, limit=limit, offset=offset
                )
                self._send_json(200, {"ok": True, "total": total, "items": items})
                return

            if path == "/api/clips/groups":
                _, _, synth = self._require_active()
                kind = _qs_str("kind", "all")
                group_by = _qs_str("group_by", "base")
                groups = synth.list_clip_groups(kind=kind, group_by=group_by)
                self._send_json(200, {"ok": True, "groups": groups})
                return

            if path == "/api/clips/random":
                _, _, synth = self._require_active()
                q = _qs_str("q", "")
                kind = _qs_str("kind", "all")
                modified_only = _qs_str("modified_only", "0") in ("1", "true", "True")
                syllable = _qs_str("syllable", "")
                excl_raw = _qs_str("exclude", "")
                excl = {x.strip() for x in excl_raw.split(",") if x.strip()}
                item = synth.pick_random_clip(
                    kind=kind, modified_only=modified_only, syllable=syllable, q=q, exclude_ids=excl
                )
                self._send_json(200, {"ok": True, "item": item})
                return

            if path == "/api/patch/summary":
                pack_id, pack_path, _ = self._require_active()
                summary = self.server.patch_manager.get_summary(pack_id, pack_path)
                self._send_json(200, summary)
                return

            if path == "/api/splice/syllables":
                _, pack_path, synth = self._require_active()
                flt = _qs_str("filter", "missing").strip().lower()
                q = _qs_str("q", "").strip().lower()
                smap = load_syllable_map()
                recipes = self.server.patch_manager.get_spliced_recipes(pack_path)
                saved_by_base: dict[str, list[str]] = {}
                for pt_key in sorted(recipes.keys()):
                    _, pb_key = normalize_tonal_pinyin(pt_key)
                    if pb_key:
                        saved_by_base.setdefault(pb_key, []).append(pt_key)

                all_items: list[dict[str, Any]] = []
                total_cnt = 0
                missing_cnt = 0
                saved_cnt = 0
                for syl in sorted(smap.keys()):
                    total_cnt += 1
                    native_pool = [
                        c for c in synth.by_pinyin_base.get(syl, [])
                        if c.get("candidate_id") not in synth.blacklisted_cids
                        and not c.get("is_spliced")
                        and not str(c.get("candidate_id") or "").startswith("spliced_")
                    ]
                    native_count = len(native_pool)
                    is_missing = native_count == 0
                    saved_tones = saved_by_base.get(syl, [])
                    if is_missing:
                        missing_cnt += 1
                    if saved_tones:
                        saved_cnt += 1
                    if flt == "missing" and not is_missing:
                        continue
                    if flt == "saved" and not saved_tones:
                        continue
                    parts = decompose_syllable_parts(syl)
                    if q:
                        hay = f"{syl} {parts['initial']} {parts['medial']} {parts['nucleus']} {parts['coda']} {parts['final']} {' '.join(saved_tones)}"
                        if not all(tok in hay for tok in q.split()):
                            continue
                    all_items.append(
                        {
                            **parts,
                            "missing": is_missing,
                            "native_count": native_count,
                            "saved_tones": saved_tones,
                        }
                    )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "items": all_items,
                        "summary": {"total": total_cnt, "missing": missing_cnt, "saved": saved_cnt},
                    },
                )
                return

            if path == "/api/splice/recommend":
                _, pack_path, synth = self._require_active()
                raw_syl = _qs_str("syllable", "").strip()
                if not raw_syl:
                    raise ValueError("Missing 'syllable' query parameter.")
                tone_str = _qs_str("tone", "1").strip()
                if tone_str not in ("1", "2", "3", "4", "5"):
                    tone_str = "1"
                force_auto = _qs_str("force_auto", "0") in ("1", "true", "True")
                pt, pb = normalize_tonal_pinyin(f"{raw_syl}{tone_str}" if not raw_syl[-1].isdigit() else raw_syl)
                parts = decompose_syllable_parts(pb)
                recipes = self.server.patch_manager.get_spliced_recipes(pack_path)
                saved_entry = recipes.get(pt)
                has_saved = bool(saved_entry and saved_entry.get("splice_recipe"))
                if has_saved and not force_auto:
                    slots: dict[str, dict[str, Any]] = {
                        sn: {
                            "slot": sn,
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
                        for sn in ("initial", "medial", "vowel", "coda")
                    }
                    for seg in saved_entry.get("splice_recipe") or []:
                        sn = str(seg.get("slot") or "").strip().lower()
                        cid = str(seg.get("clip_id") or "").strip()
                        if sn not in slots or not cid:
                            continue
                        try:
                            slots[sn] = self._build_slot_payload(synth, cid, sn, override_spec=seg)
                        except KeyError:
                            continue
                else:
                    slots = recommend_slots_for_syllable(synth, pb, tone=pt[-1] if pt and pt[-1].isdigit() else "1")
                    has_saved = False if force_auto else has_saved
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "pinyin_tone": pt,
                        "parts": parts,
                        "has_saved_recipe": has_saved,
                        "slots": slots,
                    },
                )
                return

            if path == "/api/splice/slot_info":
                _, _, synth = self._require_active()
                clip_id = _qs_str("clip_id", "").strip()
                if not clip_id:
                    raise ValueError("Missing 'clip_id' query parameter.")
                slot_name = _qs_str("slot", "vowel").strip().lower()
                if slot_name not in ("initial", "medial", "vowel", "coda"):
                    raise ValueError(f"Invalid slot: {slot_name!r}")
                payload = self._build_slot_payload(synth, clip_id, slot_name)
                self._send_json(200, {"ok": True, **payload})
                return

            if path == "/api/patch/export":
                pack_id, pack_path, _ = self._require_active()
                zip_bytes, filename = self.server.patch_manager.export_patch_zip(pack_id, pack_path)
                self._send_binary(
                    200,
                    zip_bytes,
                    "application/zip",
                    extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'},
                )
                return

            m_upload_audio = re.match(r"^/api/patch/custom/upload/([^/]+)/audio$", path)
            if m_upload_audio:
                upload_id = urllib.parse.unquote(m_upload_audio.group(1))
                entry = self.server.patch_manager.uploads.get(upload_id)
                start_ms = _qs_float("start_ms", 0.0)
                end_ms = _qs_float("end_ms", entry["duration_ms"])
                wav_bytes = slice_audio_wav_bytes(
                    entry["audio"],
                    entry["sample_rate"],
                    start_ms=start_ms,
                    end_ms=end_ms,
                    fade_out=True,
                )
                self._send_binary(200, wav_bytes, "audio/wav")
                return

            m_clip_wave = re.match(r"^/api/clips/([^/]+)/waveform$", path)
            if m_clip_wave:
                clip_id = urllib.parse.unquote(m_clip_wave.group(1))
                pad_ms = max(0.0, float(_qs_float("pad_ms", 150.0) or 150.0))
                _, _, synth = self._require_active()
                entry = synth.get_clip_entry(clip_id)
                raw = entry["raw"]
                mono, sr = synth._load_wav(raw["wav_path"])
                total_ms = len(mono) / sr * 1000.0 if sr > 0 else 0.0
                sel_start_ms = round(max(0.0, float(raw.get("start_ms", 0.0))), 2)
                sel_end_ms = round(min(total_ms, float(raw.get("end_ms", total_ms))), 2)
                ctx_start_ms = round(max(0.0, sel_start_ms - pad_ms), 2)
                ctx_end_ms = round(min(total_ms, sel_end_ms + pad_ms), 2)
                s_idx = max(0, min(len(mono), int(round(ctx_start_ms / 1000.0 * sr))))
                e_idx = max(s_idx + 1, min(len(mono), int(round(ctx_end_ms / 1000.0 * sr))))
                peaks = compute_peaks(mono[s_idx:e_idx], points=240)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "clip_id": clip_id,
                        "ctx_start_ms": ctx_start_ms,
                        "ctx_end_ms": ctx_end_ms,
                        "sel_start_ms": sel_start_ms,
                        "sel_end_ms": sel_end_ms,
                        "sample_rate": int(sr),
                        "peaks": peaks,
                    },
                )
                return

            m_clip_audio = re.match(r"^/api/clips/([^/]+)/audio$", path)
            if m_clip_audio:
                clip_id = urllib.parse.unquote(m_clip_audio.group(1))
                _, _, synth = self._require_active()
                entry = synth.get_clip_entry(clip_id)
                raw = entry["raw"]
                mono, sr = synth._load_wav(raw["wav_path"])
                total_ms = len(mono) / sr * 1000.0 if sr > 0 else 0.0
                start_ms = _qs_float("start_ms", float(raw.get("start_ms", 0.0)))
                end_ms = _qs_float("end_ms", float(raw.get("end_ms", total_ms)))
                fade_out = _qs_str("fade_out", "1") not in ("0", "false", "False")
                wav_bytes = slice_audio_wav_bytes(mono, sr, start_ms=start_ms, end_ms=end_ms, fade_out=fade_out, fade_ms=12.0)
                self._send_binary(200, wav_bytes, "audio/wav")
                return

            m_clip_get = re.match(r"^/api/clips/([^/]+)$", path)
            if m_clip_get:
                clip_id = urllib.parse.unquote(m_clip_get.group(1))
                _, _, synth = self._require_active()
                item = synth.get_clip_info(clip_id)
                self._send_json(200, {"ok": True, "item": item})
                return

            if path.startswith("/api/"):
                self._send_json(404, {"ok": False, "error": f"Unknown API endpoint: {path}"})
                return

            self._serve_static(path)
        except KeyError as exc:
            self._send_json(404, {"ok": False, "error": str(exc)})
        except LookupError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/voicepacks/select":
                body = self._read_json()
                pack_id = str(body.get("id") or "").strip()
                if not pack_id:
                    self._send_json(400, {"ok": False, "error": "Missing 'id' field."})
                    return
                pack = self.server.manager.select_pack(pack_id)
                self._send_json(200, {"ok": True, "active_id": self.server.manager.active_id, "pack": pack})
                return

            if path == "/api/voicepacks/import":
                zip_bytes, filename = self._read_upload_payload("voicepack.zip")
                pack = self.server.manager.import_zip(zip_bytes, filename=filename)
                self._send_json(200, {"ok": True, "pack": pack, "active_id": self.server.manager.active_id})
                return

            if path == "/api/synthesize":
                params = self._read_json()
                audio_bytes, mime, norm_fmt, duration_sec, waveform, trace, stats = self._run_synthesis(params)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
                        "mime": mime,
                        "format": norm_fmt,
                        "duration_sec": duration_sec,
                        "waveform": waveform,
                        "tokens": trace,
                        "stats": stats,
                    },
                )
                return

            if path == "/api/synthesize/raw":
                params = self._read_json()
                audio_bytes, mime, _, duration_sec, _, _, _ = self._run_synthesis(params)
                self._send_binary(
                    200,
                    audio_bytes,
                    mime,
                    extra_headers={"X-Duration-Sec": f"{duration_sec:.4f}"},
                )
                return

            if path == "/api/pinyin/preview":
                body = self._read_json()
                text = str(body.get("text") or "").strip()
                if not text:
                    self._send_json(200, {"ok": True, "pinyin_seq": [], "pinyin_str": ""})
                    return
                py_raw = pypinyin_func(
                    text,
                    style=Style.TONE3,
                    neutral_tone_with_five=True,
                    v_to_u=False,
                    heteronym=False,
                )
                seq: list[str] = []
                for arr in py_raw:
                    pt, pb = normalize_tonal_pinyin(arr[0])
                    if pb:
                        seq.append(pt)
                self._send_json(200, {"ok": True, "pinyin_seq": seq, "pinyin_str": " ".join(seq)})
                return

            if path == "/api/patch/clip":
                body = self._read_json()
                clip_id = str(body.get("clip_id") or "").strip()
                if not clip_id:
                    raise ValueError("Missing 'clip_id' field.")
                pack_id, pack_path, synth = self._require_active()
                # Verify clip exists
                synth.get_clip_entry(clip_id)

                p_seq = body.get("pinyin_seq")
                if isinstance(p_seq, str):
                    p_seq = [s for s in re.split(r"[\s_]+", p_seq.strip()) if s]
                elif isinstance(p_seq, list):
                    p_seq = [str(s).strip() for s in p_seq if str(s).strip()]
                else:
                    p_seq = None

                patch = self.server.patch_manager.update_clip(
                    pack_id,
                    pack_path,
                    clip_id,
                    start_ms=body.get("start_ms"),
                    end_ms=body.get("end_ms"),
                    pinyin_tone=body.get("pinyin_tone"),
                    pinyin_seq=p_seq,
                    weight_boost=body.get("weight_boost"),
                    disabled=body.get("disabled"),
                )
                self.server.manager.reload_active_patch(patch)
                item = synth.get_clip_info(clip_id)
                self._send_json(200, {"ok": True, "item": item})
                return

            if path == "/api/patch/reset":
                body = self._read_json()
                clip_id = str(body.get("clip_id") or "").strip()
                if not clip_id:
                    raise ValueError("Missing 'clip_id' field.")
                pack_id, pack_path, _ = self._require_active()
                patch = self.server.patch_manager.reset_clip(pack_id, pack_path, clip_id)
                self.server.manager.reload_active_patch(patch)
                self._send_json(200, {"ok": True})
                return

            if path == "/api/patch/custom/upload":
                raw_bytes, filename = self._read_upload_payload("audio.wav")
                audio_44k, sr = decode_audio_to_44k_mono(raw_bytes, filename=filename)
                meta = self.server.patch_manager.uploads.put(audio_44k, sr, filename=filename)
                self._send_json(200, {"ok": True, **meta})
                return

            if path == "/api/patch/custom/create":
                body = self._read_json()
                upload_id = str(body.get("upload_id") or "").strip()
                if not upload_id:
                    raise ValueError("Missing 'upload_id' field.")
                upload = self.server.patch_manager.uploads.get(upload_id)
                text = str(body.get("text") or "").strip()
                raw_seq = body.get("pinyin_seq")
                if not raw_seq and body.get("pinyin_str"):
                    raw_seq = str(body.get("pinyin_str"))
                if isinstance(raw_seq, str):
                    p_seq = [s for s in re.split(r"[\s_]+", raw_seq.strip()) if s]
                elif isinstance(raw_seq, list):
                    p_seq = [str(s).strip() for s in raw_seq if str(s).strip()]
                else:
                    p_seq = []
                start_ms = float(body.get("start_ms", 0.0))
                end_ms = float(body.get("end_ms", upload["duration_ms"]))
                weight_boost = float(body.get("weight_boost", 0.25))

                pack_id, pack_path, synth = self._require_active()
                patch, created = self.server.patch_manager.add_custom_clip(
                    pack_id,
                    pack_path,
                    upload["audio"],
                    upload["sample_rate"],
                    text=text,
                    pinyin_seq=p_seq,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    weight_boost=weight_boost,
                )
                self.server.manager.reload_active_patch(patch)
                item = synth.get_clip_info(created["id"])
                self._send_json(200, {"ok": True, "item": item})
                return

            if path == "/api/patch/custom/delete":
                body = self._read_json()
                clip_id = str(body.get("clip_id") or "").strip()
                if not clip_id:
                    raise ValueError("Missing 'clip_id' field.")
                pack_id, pack_path, _ = self._require_active()
                patch = self.server.patch_manager.delete_custom_clip(pack_id, pack_path, clip_id)
                self.server.manager.reload_active_patch(patch)
                self._send_json(200, {"ok": True})
                return

            if path == "/api/patch/import":
                zip_bytes, _ = self._read_upload_payload("patch.huozi-patch.zip")
                pack_id, pack_path, _ = self._require_active()
                summary = self.server.patch_manager.import_patch_zip(pack_id, pack_path, zip_bytes)
                self.server.manager.reload_active_patch()
                self._send_json(200, {"ok": True, "summary": summary})
                return

            if path == "/api/splice/preview":
                body = self._read_json()
                segments = body.get("segments")
                if not isinstance(segments, list) or not segments:
                    raise ValueError("Field 'segments' must be a non-empty array.")
                _, _, synth = self._require_active()
                audio, sr = self._render_splice_segments(synth, segments)
                wav_bytes, mime, _ = encode_audio_bytes(audio, sr, fmt="WAV")
                dur_ms = round(len(audio) / float(sr) * 1000.0, 2) if sr > 0 else 0.0
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                        "mime": mime,
                        "duration_ms": dur_ms,
                        "waveform": compute_waveform_envelope(audio, points=100),
                    },
                )
                return

            if path == "/api/splice/save":
                body = self._read_json()
                raw_pt = str(body.get("pinyin_tone") or "").strip()
                if not raw_pt:
                    raise ValueError("Missing 'pinyin_tone' field.")
                pt, pb = normalize_tonal_pinyin(raw_pt)
                if not pb:
                    raise ValueError(f"Invalid pinyin_tone: {raw_pt!r}")
                segments = body.get("segments")
                if not isinstance(segments, list) or not segments:
                    raise ValueError("Field 'segments' must be a non-empty array.")
                text = str(body.get("text") or "").strip() or pt
                weight_boost = float(body.get("weight_boost", 0.25))

                pack_id, pack_path, synth = self._require_active()
                # Enrich recipe metadata with display text/pinyin_tone for seamless restore
                enriched_recipe: list[dict[str, Any]] = []
                for seg in segments:
                    if not isinstance(seg, dict) or not seg.get("enabled", True):
                        continue
                    cid = str(seg.get("clip_id") or "").strip()
                    if not cid:
                        continue
                    entry = synth.get_clip_entry(cid)
                    raw = entry["raw"]
                    enriched_recipe.append(
                        {
                            "slot": str(seg.get("slot") or "").strip().lower(),
                            "clip_id": cid,
                            "start_ms": float(seg.get("start_ms", raw.get("start_ms", 0.0))),
                            "end_ms": float(seg.get("end_ms", raw.get("end_ms", 0.0))),
                            "gain": float(seg.get("gain", 1.0)),
                            "crossfade_ms": float(seg.get("crossfade_ms", 10.0)),
                            "text": str(raw.get("char") if entry["kind"] == "char" else raw.get("source_zh") or ""),
                            "pinyin_tone": str(raw.get("pinyin_tone") or ""),
                        }
                    )
                if not enriched_recipe:
                    raise ValueError("至少需要一个启用的有效槽位片段。")

                audio, sr = self._render_splice_segments(synth, enriched_recipe)
                patch, created = self.server.patch_manager.save_spliced_clip(
                    pack_id=pack_id,
                    pack_path=pack_path,
                    pinyin_tone=pt,
                    text=text,
                    audio_mono_44k=audio,
                    sr=sr,
                    recipe_segments=enriched_recipe,
                    weight_boost=weight_boost,
                )
                self.server.manager.reload_active_patch(patch)
                item = synth.get_clip_info(created["id"])
                summary = self.server.patch_manager.get_summary(pack_id, pack_path)
                self._send_json(200, {"ok": True, "item": item, "summary": summary})
                return

            self._send_json(404, {"ok": False, "error": f"Unknown API endpoint: {path}"})
        except KeyError as exc:
            self._send_json(404, {"ok": False, "error": str(exc)})
        except LookupError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except json.JSONDecodeError as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})


def _bind_server(
    host: str,
    start_port: int,
    strict_port: bool,
    manager: VoicepackManager,
    patch_manager: PatchManager,
    ui_dir: Path,
    max_tries: int = 50,
) -> HuoziHTTPServer:
    tries = 1 if strict_port else max_tries
    last_err: OSError | None = None
    for offset in range(tries):
        port = start_port + offset
        try:
            return HuoziHTTPServer(
                (host, port),
                HuoziRequestHandler,
                manager=manager,
                patch_manager=patch_manager,
                ui_dir=ui_dir,
            )
        except OSError as exc:
            last_err = exc
            if strict_port or exc.errno not in (48, 98, 10048) and not isinstance(exc, socket.error):
                raise
    raise RuntimeError(f"Could not bind HTTP server starting at {host}:{start_port}: {last_err}")


class DesktopJsApi:
    """Native file-save bridge exposed to PyWebView frontend via window.pywebview.api."""

    def __init__(self, manager: VoicepackManager, patch_manager: PatchManager) -> None:
        self._manager = manager
        self._patch_manager = patch_manager
        self._window: Any = None
        if getattr(sys, "frozen", False):
            default_out = Path(sys.executable).resolve().parent
        else:
            cand_out = Path(__file__).resolve().parents[2] / "output" / "huozi_out"
            default_out = cand_out if cand_out.exists() else Path.cwd()
        self._last_dir: Path = default_out

    def attach_window(self, window: Any) -> None:
        self._window = window

    @staticmethod
    def _save_dialog_type() -> Any:
        try:
            import webview

            if hasattr(webview, "FileDialog") and hasattr(webview.FileDialog, "SAVE"):
                return webview.FileDialog.SAVE
            return getattr(webview, "SAVE_DIALOG", 30)
        except Exception:
            return 30

    @staticmethod
    def _unwrap_dialog_path(result: Any) -> Path | None:
        if not result:
            return None
        if isinstance(result, (list, tuple)):
            first = result[0] if result else None
            return Path(str(first)) if first else None
        return Path(str(result))

    @staticmethod
    def _sanitize_file_types(file_types: tuple[str, ...]) -> tuple[str, ...]:
        try:
            from webview.util import parse_file_type

            valid: list[str] = []
            for ft in file_types:
                try:
                    parse_file_type(ft)
                    valid.append(ft)
                except Exception:
                    continue
            return tuple(valid) if valid else ("All files (*.*)",)
        except Exception:
            return file_types or ("All files (*.*)",)

    def _prompt_save_path(self, default_filename: str, file_types: tuple[str, ...]) -> Path | None:
        if self._window is None:
            raise RuntimeError("Desktop window is not attached.")
        dialog_type = self._save_dialog_type()
        initial_dir = str(self._last_dir if self._last_dir.exists() else Path.cwd())
        safe_types = self._sanitize_file_types(file_types)
        selected = self._window.create_file_dialog(
            dialog_type,
            directory=initial_dir,
            save_filename=default_filename,
            file_types=safe_types,
        )
        target = self._unwrap_dialog_path(selected)
        if target is not None:
            self._last_dir = target.parent
        return target

    def save_base64_file(
        self,
        default_filename: str,
        content_base64: str,
        file_types: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            ft = tuple(file_types) if file_types else ("All files (*.*)",)
            target = self._prompt_save_path(default_filename, ft)
            if target is None:
                return {"ok": False, "cancelled": True}
            data = base64.b64decode(content_base64)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return {"ok": True, "path": str(target), "size": len(data)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def export_patch_dialog(self) -> dict[str, Any]:
        try:
            pack_id = self._manager.active_id
            pack_path = self._manager.get_active_pack_path()
            if not pack_id or pack_path is None:
                return {"ok": False, "error": "当前未加载任何语音包。"}
            data, default_filename = self._patch_manager.export_patch_zip(pack_id, pack_path)
            target = self._prompt_save_path(
                default_filename,
                ("Huozi Patch ZIP (*.zip)", "All files (*.*)"),
            )
            if target is None:
                return {"ok": False, "cancelled": True}
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return {"ok": True, "path": str(target), "size": len(data)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def _unblock_windows_zone_identifiers() -> None:
    """Remove :Zone.Identifier ADS on bundled .NET/WebView2 binaries (Windows best-effort)."""
    if not sys.platform.startswith("win") or not getattr(sys, "frozen", False):
        return
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    roots.append(Path(sys.executable).resolve().parent)
    target_exts = {".dll", ".pyd", ".exe"}
    for root in roots:
        for sub in ("pythonnet", "clr_loader", "webview"):
            sub_dir = root / sub
            if not sub_dir.is_dir():
                continue
            try:
                for fpath in sub_dir.rglob("*"):
                    if fpath.is_file() and fpath.suffix.lower() in target_exts:
                        ads = f"{fpath}:Zone.Identifier"
                        if os.path.exists(ads):
                            os.remove(ads)
            except OSError:
                pass


def _find_chromium_app_browser() -> str | None:
    """Locate Edge or Chrome executable for standalone --app window fallback."""
    for cmd_name in ("msedge", "msedge.exe", "chrome", "chrome.exe"):
        found = shutil.which(cmd_name)
        if found:
            return found
    env_dirs = [
        os.environ.get("PROGRAMFILES(X86)", ""),
        os.environ.get("PROGRAMFILES", ""),
        os.environ.get("LOCALAPPDATA", ""),
    ]
    rel_paths = (
        Path("Microsoft") / "Edge" / "Application" / "msedge.exe",
        Path("Google") / "Chrome" / "Application" / "chrome.exe",
    )
    for base in env_dirs:
        if not base:
            continue
        for rel in rel_paths:
            cand = Path(base) / rel
            if cand.is_file():
                return str(cand)
    return None


def _launch_browser_app_fallback(url: str, server_thread: threading.Thread) -> None:
    """Fallback to Edge/Chrome --app standalone window, or default system browser."""
    browser_exe = _find_chromium_app_browser()
    if browser_exe:
        profile_dir = Path(tempfile.gettempdir()) / "auto_splice_tts_app_profile"
        try:
            profile_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(
                [
                    browser_exe,
                    f"--app={url}",
                    "--window-size=1060,760",
                    f"--user-data-dir={profile_dir}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"auto-splice-tts opened via standalone browser app: {browser_exe}", flush=True)
            proc.wait()
            return
        except Exception as exc:
            print(f"Standalone browser app fallback failed ({exc}), opening default browser...", file=sys.stderr, flush=True)
    webbrowser.open(url)
    try:
        server_thread.join()
    except KeyboardInterrupt:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Huozi TTS Desktop App & Local REST API.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument("--strict-port", action="store_true", help="Fail instead of auto-incrementing when port is busy.")
    parser.add_argument("--headless", "--no-window", dest="headless", action="store_true", help="Run HTTP API only without opening a GUI window.")
    parser.add_argument("--browser", action="store_true", help="Open UI in system default browser instead of PyWebView.")
    parser.add_argument("--voicepacks-dir", type=Path, default=DEFAULT_VOICEPACKS_DIR, help="Directory containing voicepacks.")
    parser.add_argument("--ui-dir", type=Path, default=DEFAULT_UI_DIR, help="Static UI directory.")
    args = parser.parse_args()

    manager = VoicepackManager(voicepacks_dir=args.voicepacks_dir)
    patch_manager = PatchManager()
    server = _bind_server(args.host, args.port, args.strict_port, manager, patch_manager, args.ui_dir)
    url = f"http://{args.host}:{server.bound_port}/"

    if args.headless:
        print(f"auto-splice-tts API listening on {url} (active_pack={manager.active_id}, packs={len(manager.list_packs())})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(f"auto-splice-tts running at {url} (active_pack={manager.active_id}, packs={len(manager.list_packs())})", flush=True)

    if args.browser:
        webbrowser.open(url)
        try:
            server_thread.join()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
        return

    try:
        _unblock_windows_zone_identifiers()
        pywebview_failed = False
        try:
            import webview

            try:
                webview.settings["ALLOW_DOWNLOADS"] = True
            except Exception:
                pass

            js_api = DesktopJsApi(manager=manager, patch_manager=patch_manager)
            window = webview.create_window(
                "auto-splice-tts · 自动切片活字印刷 TTS",
                url,
                width=1060,
                height=760,
                min_size=(800, 600),
                js_api=js_api,
            )
            js_api.attach_window(window)
            try:
                webview.start()
            except Exception as start_exc:
                # pywebview's winforms->coreclr fallback can fail because pythonnet caches _RUNTIME=NetFx
                print(
                    f"PyWebView start failed ({start_exc}); resetting pythonnet runtime cache and falling back...",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    import pythonnet

                    if hasattr(pythonnet, "_RUNTIME"):
                        pythonnet._RUNTIME = None
                except Exception:
                    pass
                pywebview_failed = True
        except Exception as exc:
            print(
                f"PyWebView unavailable ({exc}); falling back to standalone browser window...",
                file=sys.stderr,
                flush=True,
            )
            pywebview_failed = True

        if pywebview_failed:
            _launch_browser_app_fallback(url, server_thread)
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
