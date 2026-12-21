"""The listening test for another voice model (Qwen3-TTS): what is read, and how readings are put together.

Shared by balaur.qwen_lyra (Lyra on OmniVoice, in the training image) and balaur.qwen_test (Qwen3-TTS, in its own
image), so every voice reads exactly the same paragraphs.

Texts: the Anne of Green Gables scene from the voices test (public domain), each paragraph read whole, and the first
passages of passages-private.txt (the user's own book, never in the repo) or, without it, of passages.txt.
"""

import os
import re

import numpy as np

PARAGRAPH_S = 0.8          # silence between two paragraphs of a passage
MAX_PASSAGES = 3           # book passages read besides the scene
QUIET_DB = -45.0           # trim: frames below this at a paragraph's edges are silence
FRAME_S = 0.02
MARGIN_S = 0.05

# a word, for words per minute. Example: "Matthew's" "couldn't" "Green"
WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*")


def scene_paragraphs() -> list:
    """The voices test's scene as plain paragraphs (who speaks is not used: one voice reads everything)."""
    from balaur.voices_test import SCENE

    return [" ".join(text for _speaker, text in paragraph) for paragraph in SCENE]


def book_passages(work: str, here: str, count: int = MAX_PASSAGES) -> list:
    """The first `count` passages: the user's private ones if they are there, else the public test passages."""
    from balaur.judge import passages

    private = os.path.join(work, "passages-private.txt")
    found = passages([private]) if os.path.exists(private) else passages([os.path.join(here, "passages.txt")])
    return found[:count]


def readings(work: str, here: str) -> list:
    """(file name, paragraphs) for each file of a voice's reading: the scene, then one file per book passage."""
    return [("scene", scene_paragraphs())] + [(f"passage-{i}", [p]) for i, p in enumerate(book_passages(work, here), 1)]


def trim(audio: np.ndarray, rate: int) -> np.ndarray:
    """A paragraph's audio without the silence at its edges (a little margin kept)."""
    size = max(1, int(rate * FRAME_S))
    frames = len(audio) // size
    if frames == 0:
        return audio
    level = 20 * np.log10(np.sqrt((audio[: frames * size].reshape(frames, size) ** 2).mean(axis=1)) + 1e-9)
    loud = np.flatnonzero(level > QUIET_DB)
    if len(loud) == 0:
        return audio
    margin = int(rate * MARGIN_S)
    return audio[max(0, loud[0] * size - margin): min(len(audio), (loud[-1] + 1) * size + margin)]


def join(paragraphs: list, rate: int) -> np.ndarray:
    """Paragraphs one after another with a paragraph's pause between them."""
    gap = np.zeros(int(rate * PARAGRAPH_S), dtype=np.float32)
    parts = [p for a in paragraphs for p in (np.asarray(a, dtype=np.float32), gap)]
    return np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)


def words_per_minute(texts: list, seconds: float) -> float:
    words = sum(len(WORD.findall(t)) for t in texts)
    return round(words / seconds * 60, 1) if seconds > 0 else 0.0


def summary_line(name: str, texts: list, audio: np.ndarray, rate: int) -> str:
    seconds = len(audio) / rate
    return f"{name}: {seconds:.1f} s, {words_per_minute(texts, seconds)} words per minute"
