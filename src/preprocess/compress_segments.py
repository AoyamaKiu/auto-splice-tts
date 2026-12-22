"""Batch-compress segmented 44.1kHz mono WAVs to OGG/Vorbis (44.1kHz, q=4) and verify seek/duration."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = REPO_ROOT / "work"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("compress_segments")


def compress_one(
    seg: dict[str, Any],
    ogg_root: Path,
    quality: float = 4.0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compress a single segment WAV to OGG/Vorbis and verify duration/readability."""
    ep = int(seg["ep"])
    seg_id = str(seg["segment_id"])
    src_wav = Path(seg["wav_path"])
    if not src_wav.exists():
        raise FileNotFoundError(f"源 WAV 不存在: {src_wav}")

    dst_ogg = ogg_root / f"EP{ep}" / f"{seg_id}.ogg"
    dst_ogg.parent.mkdir(parents=True, exist_ok=True)

    if overwrite or not dst_ogg.exists():
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src_wav),
            "-c:a",
            "libvorbis",
            "-q:a",
            str(quality),
            str(dst_ogg),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    info = sf.info(str(dst_ogg))
    if info.samplerate != 44100 or info.channels != 1:
        raise ValueError(f"OGG 采样率/声道异常 ({info.samplerate}Hz, {info.channels}ch): {dst_ogg}")

    ogg_dur_ms = info.frames * 1000.0 / info.samplerate
    wav_dur_ms = float(seg["duration_ms"])
    dur_diff_ms = abs(ogg_dur_ms - wav_dur_ms)
    if dur_diff_ms >= 15.0:
        raise ValueError(f"OGG 时长误差过大 ({dur_diff_ms:.2f}ms): {dst_ogg}")

    # Quick random-seek readability check
    probe_frames = min(4410, info.frames)
    start_frame = max(0, (info.frames // 2) - (probe_frames // 2))
    chunk, _ = sf.read(str(dst_ogg), start=start_frame, frames=probe_frames, dtype="float32")
    if len(chunk) == 0:
        raise ValueError(f"OGG 随机读取失败: {dst_ogg}")

    wav_bytes = src_wav.stat().st_size
    ogg_bytes = dst_ogg.stat().st_size
    out_entry = dict(seg)
    out_entry["wav_path"] = str(dst_ogg)
    out_entry["source_wav_path"] = str(src_wav)
    out_entry["ogg_duration_ms"] = round(ogg_dur_ms, 2)
    out_entry["duration_diff_ms"] = round(dur_diff_ms, 3)
    out_entry["wav_bytes"] = wav_bytes
    out_entry["ogg_bytes"] = ogg_bytes
    return out_entry


def run_compression(
    work_dir: Path,
    quality: float = 4.0,
    workers: int = 8,
    overwrite: bool = False,
) -> dict[str, Any]:
    src_manifest_path = work_dir / "segments_manifest.json"
    if not src_manifest_path.exists():
        raise FileNotFoundError(f"未找到分段清单: {src_manifest_path}")

    src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    segments: list[dict[str, Any]] = src_manifest["segments"]
    ogg_root = work_dir / "segments_ogg"
    ogg_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(compress_one, seg, ogg_root, quality, overwrite) for seg in segments]
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda s: (int(s["ep"]), int(s["start_ms"])))
    elapsed = time.perf_counter() - t0

    total_wav_bytes = sum(int(s["wav_bytes"]) for s in results)
    total_ogg_bytes = sum(int(s["ogg_bytes"]) for s in results)
    max_diff_ms = max(float(s["duration_diff_ms"]) for s in results)

    ep_summary: dict[str, dict[str, Any]] = {}
    for seg in results:
        ep_key = str(seg["ep"])
        info = ep_summary.setdefault(
            ep_key,
            {"ep": int(seg["ep"]), "segment_count": 0, "total_segment_ms": 0, "wav_bytes": 0, "ogg_bytes": 0},
        )
        info["segment_count"] += 1
        info["total_segment_ms"] += int(seg["duration_ms"])
        info["wav_bytes"] += int(seg["wav_bytes"])
        info["ogg_bytes"] += int(seg["ogg_bytes"])

    out_manifest = {
        "codec": "vorbis",
        "ffmpeg_codec": "libvorbis",
        "quality": quality,
        "sample_rate": 44100,
        "channels": 1,
        "total_segments": len(results),
        "total_wav_bytes": total_wav_bytes,
        "total_ogg_bytes": total_ogg_bytes,
        "compression_ratio": round(total_wav_bytes / max(total_ogg_bytes, 1), 2),
        "max_duration_diff_ms": round(max_diff_ms, 3),
        "episodes_summary": ep_summary,
        "segments": results,
    }

    out_path = work_dir / "segments_ogg_manifest.json"
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(out_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)

    logger.info(
        "OGG 压缩与校验完成: %d 段 | %.2f MB -> %.2f MB (%.2fx) | 最大时长误差 %.3fms | 耗时 %.2fs",
        len(results),
        total_wav_bytes / (1024 * 1024),
        total_ogg_bytes / (1024 * 1024),
        out_manifest["compression_ratio"],
        max_diff_ms,
        elapsed,
    )
    return out_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="将 work/segments 批量压缩为 44.1kHz OGG/Vorbis 并校验")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--quality", type=float, default=4.0, help="libvorbis -q:a 质量 (默认 4.0)")
    parser.add_argument("--workers", type=int, default=8, help="并发压缩线程数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 OGG 文件")
    args = parser.parse_args()

    run_compression(
        work_dir=args.work_dir,
        quality=args.quality,
        workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
