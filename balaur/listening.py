"""The listening test for another voice model (Qwen3-TTS): what is read, and how readings are put together.

Shared by balaur.qwen_lyra (Lyra on OmniVoice, in the training image) and balaur.qwen_test (Qwen3-TTS, in its own
image), so every voice reads exactly the same paragraphs.

Texts: the Anne of Green Gables scene from the voices test (public domain), each paragraph read whole, and the first
passages of passages-private.txt (the user's own book, never in the repo) or, without it, of passages.txt.
"""

import os
import re
import subprocess

import numpy as np

PARAGRAPH_S = 0.8          # silence between two paragraphs of a passage
MAX_PASSAGES = 3           # book passages read besides the scene
QUIET_DB = -45.0           # trim: frames below this at a paragraph's edges are silence
FRAME_S = 0.02
MARGIN_S = 0.05
# The end of a take tapers to silence instead of being cut (the user, 2026-12-26: every sample ended in a click - cut
# while her trailing breath was still at -44 dB): the tail is kept until it falls below TAIL_DB (TAIL_MAX_S at most),
# then faded out over FADE_OUT_S; the start fades in over FADE_IN_S
TAIL_DB = -60.0
TAIL_MAX_S = 0.3
FADE_OUT_S = 0.08
FADE_IN_S = 0.01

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
    last = loud[-1]
    tail = last + 1
    while tail < frames and tail - last <= TAIL_MAX_S / FRAME_S and level[tail] > TAIL_DB:
        tail += 1
    out = audio[max(0, loud[0] * size - margin): min(len(audio), tail * size + margin)]
    return tapered(out, rate)


def tapered(audio: np.ndarray, rate: int) -> np.ndarray:
    """The audio fading in over FADE_IN_S and out over FADE_OUT_S (cosine), so it neither starts nor stops with a
    click."""
    out = np.array(audio, dtype=np.float32, copy=True)
    for seconds, tail in ((FADE_IN_S, False), (FADE_OUT_S, True)):
        n = min(len(out) // 2, int(rate * seconds))
        if n < 2:
            continue
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))).astype(np.float32)
        if tail:
            out[-n:] *= ramp[::-1]
        else:
            out[:n] *= ramp
    return out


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


# Her low notes turned down under the clearer part of her voice: the velvet-10b design had "some form of humming
# undertone as she speaks", following her pitch (the user, 2026-12-27; version B of two chosen): below 90 Hz cut,
# 6 dB less around 170 Hz (her pitch range), 2.5 dB more clarity at 3.5 kHz. ffmpeg's filters
DEHUM_FILTER = "highpass=f=90,equalizer=f=170:t=q:w=1.2:g=-6,equalizer=f=3500:t=q:w=1:g=2.5"


def dehummed(audio: np.ndarray, rate: int) -> np.ndarray:
    """The audio through DEHUM_FILTER; unchanged when ffmpeg fails."""
    raw = np.ascontiguousarray(audio, dtype=np.float32).tobytes()
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    try:
        out = subprocess.run(["ffmpeg", "-v", "error", *fmt, "-i", "pipe:0", "-af", DEHUM_FILTER, *fmt, "pipe:1"],
                             input=raw, capture_output=True, timeout=120, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return np.asarray(audio, dtype=np.float32)
    got = np.frombuffer(out, dtype=np.float32)
    return got.copy() if len(got) == len(audio) else np.asarray(audio, dtype=np.float32)


def harmonics_to_noise(audio: np.ndarray, rate: int) -> float:
    """Median harmonics-to-noise ratio in dB of the voiced 40 ms frames (pitch 70-400 Hz, autocorrelation); 0 when
    none. Lower is breathier (air in the voice), higher buzzier (a drone): lantern-2 5.8, the droning 10b-long 7.1."""
    size, hop = int(rate * 0.04), int(rate * 0.02)
    lo, hi = rate // 400, rate // 70
    vals = []
    for start in range(0, len(audio) - size, hop):
        x = np.asarray(audio[start:start + size], dtype=np.float64)
        if np.sqrt((x ** 2).mean()) < 0.01:
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, "full")[size - 1:]
        ac = ac / (ac[0] + 1e-9)
        r = ac[lo + int(np.argmax(ac[lo:hi]))]
        if r > 0.3:
            vals.append(10 * np.log10(r / (1 - r + 1e-6)))
    return float(np.median(vals)) if vals else 0.0
