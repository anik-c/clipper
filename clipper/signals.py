"""Audio excitement signal: where the video gets loud relative to its own baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .media import SAMPLE_RATE

HOP = 0.5  # seconds per envelope frame


def open_pcm(path: Path) -> np.ndarray:
    """Memory-map the PCM file so multi-hour audio never has to fit in RAM."""
    if Path(path).stat().st_size < 2:
        return np.zeros(0, dtype=np.int16)
    return np.memmap(path, dtype=np.int16, mode="r")


def loudness_db(pcm: np.ndarray) -> np.ndarray:
    """RMS level in dB for every HOP seconds of audio."""
    hop = int(SAMPLE_RATE * HOP)
    frames = len(pcm) // hop
    out = np.empty(frames, dtype=np.float32)
    batch = 2000  # frames per read, ~16 MB
    for i in range(0, frames, batch):
        j = min(frames, i + batch)
        block = np.asarray(pcm[i * hop:j * hop], dtype=np.float32).reshape(j - i, hop) / 32768.0
        out[i:j] = 10 * np.log10(np.mean(block * block, axis=1) + 1e-10)
    return out


def _smooth(x: np.ndarray, frames: int) -> np.ndarray:
    if frames <= 1 or len(x) == 0:
        return x
    # Pad with the edge values: zero padding would read as "loud" on a dB scale.
    pad = frames // 2
    padded = np.pad(x, (pad, frames - 1 - pad), mode="edge")
    return np.convolve(padded, np.ones(frames) / frames, mode="valid")


def excitement(db: np.ndarray) -> np.ndarray:
    """0..1 per envelope frame.

    Mixes how loud a moment is against the whole video with how sharply it rises above
    the preceding ten seconds, so both sustained hype and sudden reactions register.
    """
    if len(db) == 0:
        return np.zeros(0, dtype=np.float32)
    level = _smooth(db, 3)
    active = level[level > -55]  # ignore digital silence when finding the baseline
    if len(active) < 4:
        return np.zeros(len(db), dtype=np.float32)
    median = np.median(active)
    spread = max(float(np.percentile(active, 90) - median), 3.0)
    loud = np.clip((level - median) / spread, 0, 1.5) / 1.5

    window = int(10 / HOP)
    padded = np.concatenate([np.full(window, level[0]), level])
    csum = np.cumsum(padded)
    before = (csum[window:] - csum[:-window]) / window  # mean of the previous 10 s
    burst = np.clip((level - before) / 12.0, 0, 1)

    return (0.6 * loud + 0.4 * burst).astype(np.float32)


def quietest_time(db: np.ndarray, around: float, radius: float) -> float:
    """Time of the quietest envelope frame within `radius` seconds of `around`."""
    lo = max(0, int((around - radius) / HOP))
    hi = min(len(db), int((around + radius) / HOP))
    if hi <= lo:
        return around
    return (lo + int(np.argmin(db[lo:hi])) + 0.5) * HOP
