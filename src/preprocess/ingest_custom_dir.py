"""Ingest a custom MP4 directory, deduplicate by SHA-1, isolate vocals via UVR5, segment, and compress to OGG/Vorbis."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_vocals import (
    DEFAULT_BRIDGE_PYTHON,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_NAME,
    convert_to_mono_44k16,
    detect_execution_provider,
)
from segment_audio import (
    compute_rms_db,
    find_speech_regions,
    frame_energy_db,
    pack_regions_to_segments,
    read_wav_mono16,
    write_wav_mono16,
)

_env_source_dir = os.environ.get("HUOZI_SOURCE_DIR")
DEFAULT_SOURCE_DIR: Path | None = Path(_env_source_dir) if _env_source_dir else None
DEFAULT_WORK_DIR = REPO_ROOT / "work"
DEFAULT_OUTPUT_SUBDIR = "SU"
DEFAULT_MANIFEST_NAME = "su_segments_manifest.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ingest_custom_dir")


def _ensure_bridge_venv() -> None:
    """Re-execute under reaper-uvr-bridge .venv if audio_separator is unavailable."""
    try:
        import audio_separator  # noqa: F401
        return
    except ImportError:
        if (
            DEFAULT_BRIDGE_PYTHON is not None
            and DEFAULT_BRIDGE_PYTHON.exists()
            and Path(sys.executable).resolve() != DEFAULT_BRIDGE_PYTHON.resolve()
        ):
            logger.info("当前 Python 缺少 audio_separator，切换至 %s", DEFAULT_BRIDGE_PYTHON)
            cmd = [str(DEFAULT_BRIDGE_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]
            raise SystemExit(subprocess.call(cmd))
        raise


def sha1_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-1 hex digest of a file."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def discover_unique_mp4s(source_dir: Path) -> tuple[int, list[tuple[Path, str]]]:
    """Recursively scan source_dir for .mp4 files and deduplicate by SHA-1."""
    if not source_dir.exists():
        raise FileNotFoundError(f"素材目录不存在: {source_dir}")

    all_mp4s = sorted(
        (p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4"),
        key=lambda p: str(p.relative_to(source_dir)).lower(),
    )

    seen_hashes: dict[str, Path] = {}
    unique_items: list[tuple[Path, str]] = []
    for mp4_path in all_mp4s:
        digest = sha1_file(mp4_path)
        if digest in seen_hashes:
            logger.info(
                "发现重复 MP4 (SHA-1=%s): %s (已保留 %s)",
                digest[:10],
                mp4_path.relative_to(source_dir),
                seen_hashes[digest].relative_to(source_dir),
            )
            continue
        seen_hashes[digest] = mp4_path
        unique_items.append((mp4_path, digest))

    return len(all_mp4s), unique_items


def extract_mono_wav(mp4_path: Path, wav_path: Path) -> None:
    """Extract first audio stream from MP4 to 44.1kHz mono 16-bit PCM WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(mp4_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "1",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def compress_wav_to_ogg(src_wav: Path, dst_ogg: Path, quality: float = 4.0) -> None:
    """Compress 44.1kHz mono WAV to OGG/Vorbis."""
    dst_ogg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_wav),
        "-ar",
        "44100",
        "-ac",
        "1",
        "-c:a",
        "libvorbis",
        "-q:a",
        str(quality),
        str(dst_ogg),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def compute_segments_for_vocals(
    samples: Any,
    sr: int,
    silence_db: float = -42.0,
    min_silence_ms: int = 300,
    pad_ms: int = 150,
    short_threshold_ms: int = 28000,
    min_seg_ms: int = 10000,
    max_seg_ms: int = 25000,
) -> list[tuple[int, int]]:
    """Trim silence for <=28s clips or split >28s clips into 10-25s segments."""
    total_ms = int(round(len(samples) * 1000.0 / sr))
    if total_ms <= 0:
        return []

    hop_ms = 10.0
    db, _ = frame_energy_db(samples, sr, frame_ms=20.0, hop_ms=hop_ms)

    if total_ms <= short_threshold_ms:
        regions = find_speech_regions(
            db=db,
            hop_ms=hop_ms,
            silence_db=silence_db,
            min_silence_ms=min_silence_ms,
            min_speech_ms=200,
        )
        if not regions:
            active_idx = [i for i, val in enumerate(db) if val >= silence_db]
            if not active_idx:
                return []
            start_ms = max(0, int(round(active_idx[0] * hop_ms)) - pad_ms)
            end_ms = min(total_ms, int(round((active_idx[-1] + 1) * hop_ms)) + pad_ms)
            return [(start_ms, end_ms)]
        start_ms = max(0, regions[0][0] - pad_ms)
        end_ms = min(total_ms, regions[-1][1] + pad_ms)
        return [(start_ms, end_ms)]

    regions = find_speech_regions(
        db=db,
        hop_ms=hop_ms,
        silence_db=silence_db,
        min_silence_ms=min_silence_ms,
        min_speech_ms=400,
    )
    return pack_regions_to_segments(
        regions=regions,
        db=db,
        hop_ms=hop_ms,
        total_ms=total_ms,
        min_seg_ms=min_seg_ms,
        max_seg_ms=max_seg_ms,
        pad_ms=pad_ms,
    )


def verify_ogg_file(ogg_path: Path) -> tuple[int, int, int]:
    """Verify OGG file is readable via soundfile.read and return (samplerate, channels, frames)."""
    data, sr = sf.read(str(ogg_path), dtype="float32")
    info = sf.info(str(ogg_path))
    if sr != 44100 or info.channels != 1:
        raise ValueError(f"OGG 规格异常 ({sr}Hz, {info.channels}ch): {ogg_path}")
    if len(data) == 0:
        raise ValueError(f"OGG 音频帧为空: {ogg_path}")
    return sr, info.channels, len(data)


def run_ingest(
    source_dir: Path,
    work_dir: Path,
    model_dir: Path,
    model_name: str,
    quality: float = 4.0,
    min_rms_db: float = -45.0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute full deduplication, UVR5 extraction, segmentation, OGG compression, and verification."""
    _ensure_bridge_venv()
    from audio_separator.separator import Separator

    t_start = time.perf_counter()
    scanned_count, unique_items = discover_unique_mp4s(source_dir)
    logger.info(
        "扫描完成: 共发现 %d 个 .mp4 文件，SHA-1 去重后剩 %d 个唯一视频",
        scanned_count,
        len(unique_items),
    )

    ogg_dir = work_dir / "segments_ogg" / DEFAULT_OUTPUT_SUBDIR
    ogg_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for old_ogg in ogg_dir.glob("*.ogg"):
            old_ogg.unlink()

    provider = detect_execution_provider()
    logger.info("初始化 UVR5 Separator (model=%s, dir=%s, provider=%s)", model_name, model_dir, provider)
    separator = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(model_dir),
        output_dir=str(work_dir),
        output_format="WAV",
        output_single_stem="Vocals",
    )
    separator.load_model(model_filename=model_name)

    segments: list[dict[str, Any]] = []
    seg_counter = 0
    skipped_silent_videos: list[str] = []

    for idx, (mp4_path, digest) in enumerate(unique_items, start=1):
        t_vid = time.perf_counter()
        rel_name = str(mp4_path.relative_to(source_dir))
        with tempfile.TemporaryDirectory(prefix=f"_su_{idx:03d}_", dir=str(work_dir)) as tmp_dir:
            tmp_dir_p = Path(tmp_dir)
            raw_wav = tmp_dir_p / "raw.wav"
            extract_mono_wav(mp4_path, raw_wav)

            if getattr(separator, "model_instance", None) is not None:
                separator.model_instance.output_dir = str(tmp_dir_p)
            separator.output_dir = str(tmp_dir_p)

            outputs = separator.separate(str(raw_wav))
            if not outputs:
                raise RuntimeError(f"UVR5 分离未返回输出文件: {mp4_path}")
            sep_out = Path(outputs[0])
            if not sep_out.is_absolute():
                sep_out = tmp_dir_p / sep_out
            if not sep_out.exists():
                raise FileNotFoundError(f"UVR5 输出文件不存在: {sep_out}")

            vocals_wav = tmp_dir_p / "vocals_mono.wav"
            convert_to_mono_44k16(sep_out, vocals_wav)

            samples, sr = read_wav_mono16(vocals_wav)
            raw_segments = compute_segments_for_vocals(samples, sr)

            vid_segs = 0
            for start_ms, end_ms in raw_segments:
                s_idx = max(0, int(round(start_ms * sr / 1000.0)))
                e_idx = min(len(samples), int(round(end_ms * sr / 1000.0)))
                chunk = samples[s_idx:e_idx]
                dur_ms = int(round((e_idx - s_idx) * 1000.0 / sr))
                rms_db = compute_rms_db(chunk)

                if dur_ms < 300 or rms_db < min_rms_db:
                    continue

                seg_counter += 1
                vid_segs += 1
                seg_id = f"SU{seg_counter:04d}"
                seg_wav = tmp_dir_p / f"{seg_id}.wav"
                dst_ogg = ogg_dir / f"{seg_id}.ogg"

                write_wav_mono16(seg_wav, chunk, sr)
                compress_wav_to_ogg(seg_wav, dst_ogg, quality=quality)
                _, _, frames = verify_ogg_file(dst_ogg)
                ogg_dur_ms = int(round(frames * 1000.0 / 44100))

                segments.append(
                    {
                        "segment_id": seg_id,
                        "ogg_path": str(dst_ogg),
                        "source_filename": mp4_path.name,
                        "source_relpath": rel_name,
                        "source_sha1": digest,
                        "duration_ms": ogg_dur_ms,
                        "rms_db": round(rms_db, 2),
                        "source_tag": "su_meme",
                    }
                )

            if vid_segs == 0:
                skipped_silent_videos.append(rel_name)

        logger.info(
            "[%d/%d] %s -> %d 段 (耗时 %.2fs)",
            idx,
            len(unique_items),
            rel_name,
            vid_segs,
            time.perf_counter() - t_vid,
        )

    # Final full pass verification on all generated OGGs
    for entry in segments:
        verify_ogg_file(Path(entry["ogg_path"]))

    total_duration_ms = sum(int(s["duration_ms"]) for s in segments)
    total_ogg_bytes = sum(Path(s["ogg_path"]).stat().st_size for s in segments)

    manifest = {
        "source_dir": str(source_dir),
        "source_tag": "su_meme",
        "model": model_name,
        "provider": provider,
        "codec": "vorbis",
        "ffmpeg_codec": "libvorbis",
        "quality": quality,
        "sample_rate": 44100,
        "channels": 1,
        "scanned_mp4_count": scanned_count,
        "unique_mp4_count": len(unique_items),
        "duplicate_mp4_count": scanned_count - len(unique_items),
        "skipped_silent_videos": skipped_silent_videos,
        "total_segments": len(segments),
        "total_duration_ms": total_duration_ms,
        "total_duration_sec": round(total_duration_ms / 1000.0, 3),
        "total_ogg_bytes": total_ogg_bytes,
        "total_ogg_mb": round(total_ogg_bytes / (1024 * 1024), 3),
        "segments": segments,
    }

    manifest_path = work_dir / DEFAULT_MANIFEST_NAME
    tmp_manifest = manifest_path.with_suffix(".tmp")
    tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    elapsed = time.perf_counter() - t_start
    logger.info(
        "全部完成: 扫描 %d -> 去重 %d -> %d 个 OGG 分段 | 总时长 %.2fs | 总体积 %.3f MB | 耗时 %.2fs | 清单: %s",
        scanned_count,
        len(unique_items),
        len(segments),
        total_duration_ms / 1000.0,
        total_ogg_bytes / (1024 * 1024),
        elapsed,
        manifest_path,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="预处理自定义 MP4 目录为 44.1kHz OGG/Vorbis 干声分段")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        required=DEFAULT_SOURCE_DIR is None,
        help="自定义 MP4 根目录（或设置环境变量 HUOZI_SOURCE_DIR）",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="工作目录")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="UVR5 模型目录")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="UVR5 模型文件名")
    parser.add_argument("--quality", type=float, default=4.0, help="libvorbis -q:a 质量 (默认 4.0)")
    parser.add_argument("--min-rms-db", type=float, default=-45.0, help="最小有效分段 RMS dBFS 阈值")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 SU OGG 文件")
    args = parser.parse_args()

    run_ingest(
        source_dir=args.source_dir,
        work_dir=args.work_dir,
        model_dir=args.model_dir,
        model_name=args.model,
        quality=args.quality,
        min_rms_db=args.min_rms_db,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
