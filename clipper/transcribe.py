"""Speech-to-text with word timestamps (faster-whisper, CPU friendly)."""

from __future__ import annotations

import os
import re
import time
from typing import Callable

import numpy as np

from .media import SAMPLE_RATE
from .models import Segment, Word
from .signals import quietest_time

_ABBREVIATION = re.compile(r"(?:[A-Za-z]|Mr|Mrs|Ms|Dr|St|vs|etc|\d+)\.")
CHUNK_SECONDS = 600
DOWNLOAD_ATTEMPTS = 4  # transcribe in ~10 minute pieces to bound memory


def _chunk_bounds(total: float, db: np.ndarray) -> list[tuple[float, float]]:
    """Split [0, total] into chunks, cutting at quiet moments so words are not sliced."""
    cuts = [0.0]
    while total - cuts[-1] > CHUNK_SECONDS * 1.5:
        cuts.append(quietest_time(db, cuts[-1] + CHUNK_SECONDS, 15))
    cuts.append(total)
    return list(zip(cuts[:-1], cuts[1:]))


def load_model(model_size: str):
    """Whisper on the GPU when CUDA is there, else int8 on the CPU. A model downloaded once is
    loaded offline, so a flaky network never stops a run."""
    from faster_whisper import WhisperModel

    try:
        import ctranslate2
        cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001 - any CUDA probing failure means CPU
        cuda = False
    kwargs = ({"device": "cuda", "compute_type": "float16"} if cuda else
              {"device": "cpu", "compute_type": "int8", "cpu_threads": max(1, (os.cpu_count() or 4) - 1)})
    try:
        return WhisperModel(model_size, local_files_only=True, **kwargs)
    except Exception:  # noqa: BLE001 - not downloaded yet (or a CUDA load problem): fetch it
        pass
    # Models are hundreds of MB; a dropped connection is common. The hub resumes partial
    # downloads, so a few retries usually finish the job.
    last_error: Exception | None = None
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            return WhisperModel(model_size, **kwargs)
        except (OSError, ConnectionError) as err:  # SSL / timeout / HTTP errors are OSError subclasses
            last_error = err
            time.sleep(2 * (attempt + 1))
        except Exception as err:  # noqa: BLE001 - hub errors that are not OSError
            if "ssl" not in str(err).lower() and "connect" not in str(err).lower() and "timed out" not in str(err).lower():
                raise
            last_error = err
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(
        f"Could not download the '{model_size}' speech model ({last_error}). Check the internet "
        f"connection and try again, or pick a model that is already downloaded."
    ) from last_error


def transcribe(
    pcm: np.ndarray,
    db: np.ndarray,
    model_size: str = "base",
    language: str | None = None,
    progress: Callable[[float], None] = lambda f: None,
) -> tuple[list[Segment], str | None]:
    total = len(pcm) / SAMPLE_RATE
    if total < 0.5:
        return [], language

    model = load_model(model_size)
    segments: list[Segment] = []
    for start, end in _chunk_bounds(total, db):
        audio = np.asarray(pcm[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)], dtype=np.float32) / 32768.0
        result, info = model.transcribe(
            audio,
            language=language,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        if language is None and info.language_probability >= 0.5:
            language = info.language  # detect once, then keep it stable across chunks
        for seg in result:
            words = [Word(round(start + w.start, 2), round(start + w.end, 2), w.word.strip())
                     for w in (seg.words or []) if w.word.strip()]
            text = seg.text.strip()
            if text:
                segments.append(Segment(round(start + seg.start, 2), round(start + seg.end, 2), text, words))
            progress(min(1.0, (start + seg.end) / total))
        progress(end / total)
    return to_sentences(segments), language


def to_sentences(segments: list[Segment]) -> list[Segment]:
    """Regroup words into sentences.

    Whisper's own segments break wherever its 30 s window or a pause falls, often
    mid-sentence. Clips start and end on these units, so they need to be whole thoughts.
    """
    out: list[Segment] = []
    current: list[Word] = []

    def flush() -> None:
        if current:
            out.append(Segment(current[0].start, current[-1].end, " ".join(w.text for w in current), list(current)))
            current.clear()

    for seg in segments:
        if not seg.words:  # no word timing: keep the phrase as it is
            flush()
            out.append(seg)
            continue
        for word in seg.words:
            if current and (word.start - current[-1].end > 0.8 or word.end - current[0].start > 15):
                flush()
            current.append(word)
            if word.text.endswith((".", "!", "?", "…")) and not _ABBREVIATION.fullmatch(word.text):
                flush()
    flush()
    return out
