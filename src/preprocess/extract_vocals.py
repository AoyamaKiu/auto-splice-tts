"""Extract audio from source MP4s and isolate clean vocals using UVR5 (audio-separator).

Optionally reuses an external UVR bridge environment configured via the
`UVR_BRIDGE_DIR` environment variable. If invoked from a Python environment
without `audio_separator`, it automatically re-launches itself with that
bridge's `.venv` Python interpreter when available.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_env_source_dir = os.environ.get("HUOZI_SOURCE_DIR")
DEFAULT_SOURCE_DIR: Path | None = Path(_env_source_dir) if _env_source_dir else None
_env_bridge_dir = os.environ.get("UVR_BRIDGE_DIR")
DEFAULT_BRIDGE_DIR: Path | None = Path(_env_bridge_dir) if _env_bridge_dir else None
DEFAULT_BRIDGE_PYTHON: Path | None = (
    DEFAULT_BRIDGE_DIR / ".venv" / "Scripts" / "python.exe" if DEFAULT_BRIDGE_DIR else None
)
_env_model_dir = os.environ.get("UVR_MODEL_DIR")
DEFAULT_MODEL_DIR = (
    Path(_env_model_dir)
    if _env_model_dir
    else (DEFAULT_BRIDGE_DIR / "models" if DEFAULT_BRIDGE_DIR else REPO_ROOT / "models")
)
DEFAULT_MODEL_NAME = "UVR-MDX-NET-Inst_HQ_3.onnx"
DEFAULT_WORK_DIR = REPO_ROOT / "work"

EP_PREFIX_RE = re.compile(r"^(\d+)\.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("extract_vocals")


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


def parse_episodes_spec(spec: str) -> list[int]:
    """Parse episode selection string like '1-5' or '1,3-5,8' into sorted unique ints."""
    result: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start_n, end_n = int(start_s.strip()), int(end_s.strip())
            if end_n < start_n:
                raise ValueError(f"无效的区间: {part}")
            result.update(range(start_n, end_n + 1))
        else:
            result.add(int(part))
    if not result:
        raise ValueError(f"未解析到有效集数: {spec}")
    return sorted(result)


def discover_source_videos(source_dir: Path) -> dict[int, Path]:
    """Discover .mp4 files sorted naturally by leading integer prefix."""
    if not source_dir.exists():
        raise FileNotFoundError(f"素材目录不存在: {source_dir}")
    entries: list[tuple[int, Path]] = []
    for item in source_dir.iterdir():
        if not item.is_file() or item.suffix.lower() != ".mp4":
            continue
        match = EP_PREFIX_RE.match(item.name)
        if not match:
            continue
        entries.append((int(match.group(1)), item))
    entries.sort(key=lambda pair: pair[0])
    return dict(entries)


def probe_duration_sec(media_path: Path) -> float:
    """Return media duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def extract_audio_wav(mp4_path: Path, wav_path: Path) -> None:
    """Extract first audio stream from MP4 to 44.1kHz stereo 16-bit PCM WAV."""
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
        "2",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def convert_to_mono_44k16(src_wav: Path, dst_wav: Path) -> None:
    """Convert separated vocal track to 44.1kHz mono 16-bit PCM WAV."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_wav),
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "1",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def detect_execution_provider() -> str:
    """Detect whether CUDAExecutionProvider is actually usable in onnxruntime."""
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            # Verify CUDA DLLs can actually be loaded (e.g. cublas64_13.dll).
            import ctypes

            for dll_name in ("cublas64_13.dll", "cublas64_12.dll"):
                try:
                    ctypes.WinDLL(dll_name)
                    return f"CUDAExecutionProvider ({dll_name})"
                except OSError:
                    continue
        return "CPUExecutionProvider"
    except Exception as exc:  # pragma: no cover
        return f"unknown ({exc})"


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"model": DEFAULT_MODEL_NAME, "episodes": {}}


def save_manifest(manifest_path: Path, data: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def run_extraction(
    source_dir: Path,
    work_dir: Path,
    episodes: list[int],
    model_dir: Path,
    model_name: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    _ensure_bridge_venv()
    from audio_separator.separator import Separator

    videos = discover_source_videos(source_dir)
    vocals_dir = work_dir / "vocals"
    vocals_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "vocals_manifest.json"
    manifest = load_manifest(manifest_path)
    manifest["model"] = model_name
    manifest["provider"] = detect_execution_provider()

    missing_eps = [ep for ep in episodes if ep not in videos]
    if missing_eps:
        logger.warning("以下集数在素材目录中不存在，将跳过: %s", missing_eps)

    target_eps = [ep for ep in episodes if ep in videos]
    if not target_eps:
        raise RuntimeError(f"没有可处理的视频，请求集数: {episodes}")

    model_dir.mkdir(parents=True, exist_ok=True)
    separator: Separator | None = None

    for ep in target_eps:
        mp4_path = videos[ep]
        out_wav = vocals_dir / f"EP{ep}_vocals.wav"
        if out_wav.exists() and not overwrite:
            dur = probe_duration_sec(out_wav)
            logger.info("EP%d 已存在干声文件，跳过: %s (%.2fs)", ep, out_wav, dur)
            manifest["episodes"][str(ep)] = {
                "ep": ep,
                "source_mp4": str(mp4_path),
                "vocals_wav": str(out_wav),
                "duration_sec": round(dur, 3),
                "status": "skipped_existing",
            }
            save_manifest(manifest_path, manifest)
            continue

        if separator is None:
            logger.info("初始化 UVR5 Separator (model=%s, dir=%s, provider=%s)", model_name, model_dir, manifest["provider"])
            separator = Separator(
                log_level=logging.INFO,
                model_file_dir=str(model_dir),
                output_dir=str(vocals_dir),
                output_format="WAV",
                output_single_stem="Vocals",
            )
            separator.load_model(model_filename=model_name)

        t0 = time.perf_counter()
        logger.info("开始处理 EP%d: %s", ep, mp4_path.name)
        with tempfile.TemporaryDirectory(prefix=f"_ep{ep}_", dir=str(work_dir)) as tmp_dir:
            tmp_dir_p = Path(tmp_dir)
            raw_audio = tmp_dir_p / f"EP{ep}_raw.wav"
            extract_audio_wav(mp4_path, raw_audio)
            raw_dur = probe_duration_sec(raw_audio)
            logger.info("EP%d 原始音轨提取完成 (%.2fs)，执行 UVR5 人声分离...", ep, raw_dur)

            if getattr(separator, "model_instance", None) is not None:
                separator.model_instance.output_dir = str(tmp_dir_p)
            separator.output_dir = str(tmp_dir_p)

            outputs = separator.separate(str(raw_audio))
            if not outputs:
                raise RuntimeError(f"EP{ep} UVR5 分离未返回任何输出文件")
            sep_out = Path(outputs[0])
            if not sep_out.is_absolute():
                sep_out = tmp_dir_p / sep_out
            if not sep_out.exists():
                raise FileNotFoundError(f"EP{ep} UVR5 输出文件不存在: {sep_out}")

            convert_to_mono_44k16(sep_out, out_wav)

        elapsed = time.perf_counter() - t0
        out_dur = probe_duration_sec(out_wav)
        logger.info("EP%d 完成: %s (时长 %.2fs, 耗时 %.2fs)", ep, out_wav, out_dur, elapsed)
        manifest["episodes"][str(ep)] = {
            "ep": ep,
            "source_mp4": str(mp4_path),
            "vocals_wav": str(out_wav),
            "duration_sec": round(out_dur, 3),
            "elapsed_sec": round(elapsed, 2),
            "provider": manifest["provider"],
            "status": "completed",
        }
        save_manifest(manifest_path, manifest)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="从切片 MP4 提取并分离 44.1kHz 单声道 16-bit 干声 WAV")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--episodes", help="集数范围，例如 1-5 或 6-10 或 1,3-6")
    group.add_argument("--first", type=int, help="按自然序号取前 N 个实际存在的视频")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        required=DEFAULT_SOURCE_DIR is None,
        help="原始 MP4 目录（或设置环境变量 HUOZI_SOURCE_DIR）",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="工作输出目录")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="UVR5 模型目录")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="UVR5 模型文件名")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的干声 WAV")
    args = parser.parse_args()

    if args.first is not None:
        videos = discover_source_videos(args.source_dir)
        episodes = list(videos.keys())[: args.first]
    else:
        episodes = parse_episodes_spec(args.episodes)
    run_extraction(
        source_dir=args.source_dir,
        work_dir=args.work_dir,
        episodes=episodes,
        model_dir=args.model_dir,
        model_name=args.model,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
