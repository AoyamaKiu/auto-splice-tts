"""Millisecond-level Mandarin forced alignment using torchaudio MMS_FA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

# Ensure torch hub cache uses a writable project-local directory on Windows
os.environ.setdefault(
    "TORCH_HOME",
    str(Path(__file__).resolve().parents[2] / ".cache" / "torch"),
)

from .pinyin_utils import SyllableInfo


@dataclass
class AlignedSyllable:
    index: int
    char: str
    syllable: str
    initial: str
    final: str
    start_ms: float
    end_ms: float
    initial_start_ms: float
    initial_end_ms: float
    final_start_ms: float
    final_end_ms: float
    confidence: float


def _load_mono_16k(wav_path: Path | str, target_sr: int) -> tuple[torch.Tensor, float]:
    """Load audio via soundfile and resample to target_sr mono float32 tensor [1, T]."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    duration_ms = len(mono) / sr * 1000.0
    waveform = torch.from_numpy(mono).unsqueeze(0)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform, duration_ms


def _refine_cv_boundary(
    mono_16k: np.ndarray,
    sr: int,
    ctc_boundary_ms: float,
    search_radius_ms: float = 25.0,
) -> float:
    """Refine consonant-vowel boundary using low-frequency (<1.5kHz) energy rise."""
    half_win = int(0.005 * sr)
    start_sample = max(0, int((ctc_boundary_ms - search_radius_ms) / 1000.0 * sr))
    end_sample = min(len(mono_16k), int((ctc_boundary_ms + search_radius_ms) / 1000.0 * sr))
    if end_sample - start_sample < half_win * 4:
        return ctc_boundary_ms

    segment = mono_16k[start_sample:end_sample]
    # Short-time RMS envelope (5ms step)
    step = max(1, int(0.002 * sr))
    energies = []
    positions = []
    for pos in range(half_win, len(segment) - half_win, step):
        frame = segment[pos - half_win : pos + half_win]
        energies.append(float(np.sqrt(np.mean(frame * frame) + 1e-12)))
        positions.append(start_sample + pos)

    if len(energies) < 4:
        return ctc_boundary_ms

    env = np.array(energies)
    # Find steepest positive gradient in energy envelope
    grad = np.diff(env)
    peak_idx = int(np.argmax(grad))
    refined_sample = positions[peak_idx + 1]
    refined_ms = refined_sample / sr * 1000.0
    return refined_ms


class ForcedAligner:
    """GPU-accelerated Mandarin forced aligner built on torchaudio MMS_FA."""

    def __init__(self, device: str | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.bundle = torchaudio.pipelines.MMS_FA
        self.sample_rate: int = self.bundle.sample_rate
        self.model = self.bundle.get_model(with_star=False).to(self.device)
        self.model.eval()
        self.tokenizer = self.bundle.get_tokenizer()
        self.aligner = self.bundle.get_aligner()

    def align_syllables(
        self,
        wav_path: Path | str,
        items: list[tuple[str, SyllableInfo | None]],
        refine_cv: bool = True,
    ) -> list[AlignedSyllable]:
        """Align a sequence of (char, SyllableInfo) against wav_path."""
        valid_indices = [i for i, (_, info) in enumerate(items) if info is not None]
        if not valid_indices:
            return []

        valid_items = [(i, items[i][0], items[i][1]) for i in valid_indices]
        transcript = [info.alignment_tokens for _, _, info in valid_items]

        waveform, duration_ms = _load_mono_16k(wav_path, self.sample_rate)
        mono_np = waveform.squeeze(0).numpy()

        with torch.inference_mode():
            emission, _ = self.model(waveform.to(self.device))
            emission_cpu = emission[0].cpu()

        tokens = self.tokenizer(transcript)
        token_spans = self.aligner(emission_cpu, tokens)

        num_frames = emission_cpu.size(0)
        frame_ms = duration_ms / max(1, num_frames)

        results: list[AlignedSyllable] = []
        for (orig_idx, ch, info), spans in zip(valid_items, token_spans):
            if not spans:
                continue
            start_ms = spans[0].start * frame_ms
            end_ms = spans[-1].end * frame_ms
            confidence = float(np.mean([s.score for s in spans]))

            if info.initial_len > 0 and len(spans) > info.initial_len:
                init_start = start_ms
                raw_init_end = spans[info.initial_len - 1].end * frame_ms
                raw_fin_start = spans[info.initial_len].start * frame_ms
                cv_ms = 0.5 * (raw_init_end + raw_fin_start)
                if refine_cv:
                    cv_ms = _refine_cv_boundary(mono_np, self.sample_rate, cv_ms)
                    cv_ms = max(start_ms + 10.0, min(end_ms - 15.0, cv_ms))
                init_end = cv_ms
                fin_start = cv_ms
                fin_end = end_ms
            else:
                init_start = start_ms
                init_end = start_ms
                fin_start = start_ms
                fin_end = end_ms

            results.append(
                AlignedSyllable(
                    index=orig_idx,
                    char=ch,
                    syllable=info.syllable,
                    initial=info.initial,
                    final=info.final,
                    start_ms=round(start_ms, 2),
                    end_ms=round(end_ms, 2),
                    initial_start_ms=round(init_start, 2),
                    initial_end_ms=round(init_end, 2),
                    final_start_ms=round(fin_start, 2),
                    final_end_ms=round(fin_end, 2),
                    confidence=round(confidence, 4),
                )
            )
        return results
