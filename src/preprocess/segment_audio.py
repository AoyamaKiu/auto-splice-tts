"""Segment 44.1kHz mono 16-bit vocal WAVs into 10-25s speech chunks for multimodal review."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import wave
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = REPO_ROOT / "work"
EP_WAV_RE = re.compile(r"^EP(\d+)_vocals\.wav$", re.IGNORECASE)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("segment_audio")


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


def read_wav_mono16(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read 16-bit mono PCM WAV into float32 array in [-1, 1] and sample rate."""
    with wave.open(str(wav_path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise ValueError(f"仅支持 16-bit PCM WAV，当前 sampwidth={sampwidth}: {wav_path}")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nchannels > 1:
        samples = samples.reshape(-1, nchannels).mean(axis=1)
    return samples, framerate


def write_wav_mono16(wav_path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write float32 samples in [-1, 1] to 16-bit mono PCM WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def compute_rms_db(samples: np.ndarray) -> float:
    """Compute RMS level in dBFS."""
    if len(samples) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return float(20.0 * np.log10(max(rms, 1e-9)))


def frame_energy_db(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> tuple[np.ndarray, int]:
    """Compute per-frame RMS dBFS and hop size in samples."""
    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, int(sample_rate * hop_ms / 1000.0))
    if len(samples) < frame_len:
        return np.array([compute_rms_db(samples)], dtype=np.float32), hop_len

    num_frames = 1 + (len(samples) - frame_len) // hop_len
    strides = (samples.strides[0] * hop_len, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        samples,
        shape=(num_frames, frame_len),
        strides=strides,
    )
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-9))
    return db.astype(np.float32), hop_len


def find_speech_regions(
    db: np.ndarray,
    hop_ms: float,
    silence_db: float,
    min_silence_ms: int,
    min_speech_ms: int,
) -> list[tuple[int, int]]:
    """Return merged speech intervals in milliseconds [(start_ms, end_ms), ...]."""
    active = db >= silence_db
    min_sil_frames = max(1, int(round(min_silence_ms / hop_ms)))

    # Fill short silence gaps inside speech
    n = len(active)
    filled = active.copy()
    i = 0
    while i < n:
        if not filled[i]:
            j = i
            while j < n and not filled[j]:
                j += 1
            if i > 0 and j < n and (j - i) < min_sil_frames:
                filled[i:j] = True
            i = j
        else:
            i += 1

    regions: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if filled[i]:
            j = i
            while j < n and filled[j]:
                j += 1
            start_ms = int(round(i * hop_ms))
            end_ms = int(round(j * hop_ms))
            if end_ms - start_ms >= min_speech_ms:
                regions.append((start_ms, end_ms))
            i = j
        else:
            i += 1
    return regions


def split_long_region(
    start_ms: int,
    end_ms: int,
    db: np.ndarray,
    hop_ms: float,
    min_seg_ms: int,
    max_seg_ms: int,
) -> list[tuple[int, int]]:
    """Split an overly long continuous speech region at lowest-energy frames."""
    chunks: list[tuple[int, int]] = []
    cur = start_ms
    while end_ms - cur > max_seg_ms:
        search_start = cur + min_seg_ms
        search_end = min(end_ms - 2000, cur + max_seg_ms)
        if search_end <= search_start:
            split_ms = cur + max_seg_ms
        else:
            f_start = max(0, int(search_start / hop_ms))
            f_end = min(len(db), int(search_end / hop_ms))
            if f_end <= f_start:
                split_ms = cur + max_seg_ms
            else:
                min_idx = f_start + int(np.argmin(db[f_start:f_end]))
                split_ms = int(round(min_idx * hop_ms))
        chunks.append((cur, split_ms))
        cur = split_ms
    if end_ms > cur:
        chunks.append((cur, end_ms))
    return chunks


def pack_regions_to_segments(
    regions: list[tuple[int, int]],
    db: np.ndarray,
    hop_ms: float,
    total_ms: int,
    min_seg_ms: int = 10000,
    max_seg_ms: int = 25000,
    pad_ms: int = 150,
) -> list[tuple[int, int]]:
    """Group speech regions into 10-25s segments with ~150ms edge padding."""
    # First break any single region > max_seg_ms
    atomic: list[tuple[int, int]] = []
    for s, e in regions:
        if e - s > max_seg_ms:
            atomic.extend(split_long_region(s, e, db, hop_ms, min_seg_ms, max_seg_ms))
        else:
            atomic.append((s, e))

    if not atomic:
        return []

    grouped: list[tuple[int, int]] = []
    cur_start, cur_end = atomic[0]
    for s, e in atomic[1:]:
        if (e - cur_start) <= max_seg_ms:
            cur_end = e
        else:
            grouped.append((cur_start, cur_end))
            cur_start, cur_end = s, e
    grouped.append((cur_start, cur_end))

    # Apply ~150ms margin while keeping segments within bounds
    padded: list[tuple[int, int]] = []
    for idx, (s, e) in enumerate(grouped):
        ps = max(0, s - pad_ms)
        pe = min(total_ms, e + pad_ms)
        if idx > 0 and ps < padded[-1][1]:
            mid = (grouped[idx - 1][1] + s) // 2
            ps = max(ps, mid)
        if pe - ps > max_seg_ms + 2 * pad_ms:
            pe = ps + max_seg_ms
        padded.append((ps, pe))
    return padded


def segment_episode(
    ep: int,
    vocals_wav: Path,
    segments_dir: Path,
    silence_db: float = -42.0,
    min_silence_ms: int = 300,
    min_speech_ms: int = 400,
    min_seg_sec: float = 10.0,
    max_seg_sec: float = 25.0,
    pad_ms: int = 150,
    min_rms_db: float = -42.0,
) -> list[dict[str, Any]]:
    """Segment one episode vocal WAV and return manifest entries."""
    samples, sr = read_wav_mono16(vocals_wav)
    total_ms = int(round(len(samples) * 1000.0 / sr))
    hop_ms = 10.0
    db, _ = frame_energy_db(samples, sr, frame_ms=20.0, hop_ms=hop_ms)

    regions = find_speech_regions(
        db=db,
        hop_ms=hop_ms,
        silence_db=silence_db,
        min_silence_ms=min_silence_ms,
        min_speech_ms=min_speech_ms,
    )
    raw_segments = pack_regions_to_segments(
        regions=regions,
        db=db,
        hop_ms=hop_ms,
        total_ms=total_ms,
        min_seg_ms=int(min_seg_sec * 1000),
        max_seg_ms=int(max_seg_sec * 1000),
        pad_ms=pad_ms,
    )

    ep_dir = segments_dir / f"EP{ep}"
    if ep_dir.exists():
        for old_file in ep_dir.glob("*.wav"):
            old_file.unlink()
    ep_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    seg_idx = 0
    for start_ms, end_ms in raw_segments:
        s_idx = max(0, int(round(start_ms * sr / 1000.0)))
        e_idx = min(len(samples), int(round(end_ms * sr / 1000.0)))
        chunk = samples[s_idx:e_idx]
        dur_ms = int(round((e_idx - s_idx) * 1000.0 / sr))
        rms_db = compute_rms_db(chunk)

        if dur_ms < 1000 or rms_db < min_rms_db:
            continue

        seg_idx += 1
        seg_id = f"EP{ep}_seg{seg_idx:04d}"
        out_wav = ep_dir / f"{seg_id}.wav"
        write_wav_mono16(out_wav, chunk, sr)
        entries.append(
            {
                "segment_id": seg_id,
                "ep": ep,
                "wav_path": str(out_wav),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": dur_ms,
                "rms_db": round(rms_db, 2),
            }
        )

    logger.info("EP%d 分段完成: %d 个有效片段 (总时长 %.2fs)", ep, len(entries), total_ms / 1000.0)
    return entries


def discover_vocals(vocals_dir: Path) -> dict[int, Path]:
    """Find EP{n}_vocals.wav sorted naturally by integer EP number."""
    found: list[tuple[int, Path]] = []
    if not vocals_dir.exists():
        return {}
    for item in vocals_dir.iterdir():
        if not item.is_file():
            continue
        m = EP_WAV_RE.match(item.name)
        if m:
            found.append((int(m.group(1)), item))
    found.sort(key=lambda pair: pair[0])
    return dict(found)


def update_manifest(manifest_path: Path, updated_eps: set[int], new_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge new episode segments into existing segments_manifest.json."""
    existing_segments: list[dict[str, Any]] = []
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_segments = [
            seg for seg in old.get("segments", []) if int(seg["ep"]) not in updated_eps
        ]

    merged = existing_segments + new_entries
    merged.sort(key=lambda s: (int(s["ep"]), int(s["start_ms"])))

    ep_summary: dict[str, dict[str, Any]] = {}
    for seg in merged:
        ep_key = str(seg["ep"])
        info = ep_summary.setdefault(ep_key, {"ep": int(seg["ep"]), "segment_count": 0, "total_segment_ms": 0})
        info["segment_count"] += 1
        info["total_segment_ms"] += int(seg["duration_ms"])

    payload = {
        "sample_rate": 44100,
        "channels": 1,
        "bit_depth": 16,
        "total_segments": len(merged),
        "episodes_summary": ep_summary,
        "segments": merged,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="将 44.1kHz 单声道干声按静音切分为 10-25s 短句片段")
    parser.add_argument("--episodes", default="", help="集数范围，例如 1-5；留空则处理 work/vocals 下全部干声")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="工作目录")
    parser.add_argument("--silence-db", type=float, default=-42.0, help="静音判定阈值 (dBFS)")
    parser.add_argument("--min-silence-ms", type=int, default=300, help="停顿最小静音时长 (ms)")
    parser.add_argument("--min-seg-sec", type=float, default=10.0, help="目标分段最小时长 (s)")
    parser.add_argument("--max-seg-sec", type=float, default=25.0, help="目标分段最大时长 (s)")
    parser.add_argument("--pad-ms", type=int, default=150, help="分段前后保留边缘时长 (ms)")
    args = parser.parse_args()

    vocals_map = discover_vocals(args.work_dir / "vocals")
    if not vocals_map:
        raise FileNotFoundError(f"未在 {args.work_dir / 'vocals'} 找到 EP*_vocals.wav")

    if args.episodes.strip():
        target_eps = [ep for ep in parse_episodes_spec(args.episodes) if ep in vocals_map]
    else:
        target_eps = sorted(vocals_map.keys())

    if not target_eps:
        raise RuntimeError(f"未匹配到可分段的干声文件，请求集数: {args.episodes}")

    segments_dir = args.work_dir / "segments"
    all_new: list[dict[str, Any]] = []
    for ep in target_eps:
        entries = segment_episode(
            ep=ep,
            vocals_wav=vocals_map[ep],
            segments_dir=segments_dir,
            silence_db=args.silence_db,
            min_silence_ms=args.min_silence_ms,
            min_seg_sec=args.min_seg_sec,
            max_seg_sec=args.max_seg_sec,
            pad_ms=args.pad_ms,
        )
        all_new.extend(entries)

    manifest_path = args.work_dir / "segments_manifest.json"
    update_manifest(manifest_path, set(target_eps), all_new)
    logger.info("已更新 manifest: %s (本次 %d 段)", manifest_path, len(all_new))


if __name__ == "__main__":
    main()
