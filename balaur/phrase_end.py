"""How a reading ends its phrases: rising ("more is coming") or falling (a resting, breathing pause). For every pause
of at least PAUSE_S, the pitch of the last END_S before it is compared with the phrase's own middle pitch.

    python -m balaur.phrase_end /work/qwen-test/6-styletts-long-step-00500-sultry-velvet/passage-1.wav [more.wav …]

The user heard the trained StyleTTS readers lift at the end of phrases where the base model paused to breathe
(2026-12-23); this puts a number on it, so each listening checkpoint can be compared: rises per phrase end and the
median change in semitones (above 0 lifts, below 0 falls).
"""

import argparse
import sys

import numpy as np

HOP_S = 0.01
PAUSE_S = 0.1
END_S = 0.3
QUIET_DB = 25       # below the loud frames by this much is a pause (35 missed f12's pauses over her room tone)
RISE_ST = 1.0       # a phrase end at least this many semitones above the phrase's middle counts as a lift


def pitch(audio: np.ndarray, rate: int, lo: float = 70, hi: float = 500) -> np.ndarray:
    """Pitch per HOP_S frame by autocorrelation (NaN where unvoiced or quiet)."""
    win, hop = int(rate * 0.04), int(rate * HOP_S)
    out = []
    for s in range(0, max(len(audio) - win, 0), hop):
        x = audio[s:s + win] - audio[s:s + win].mean()
        if np.sqrt((x ** 2).mean()) < 0.03:
            out.append(np.nan)
            continue
        c = np.correlate(x, x, "full")[win - 1:]
        lmin, lmax = int(rate / hi), int(rate / lo)
        k = int(np.argmax(c[lmin:lmax])) + lmin
        out.append(rate / k if c[k] > 0.45 * c[0] else np.nan)
    return np.array(out)


def pauses(audio: np.ndarray, rate: int) -> list:
    """(start, end) frame of every pause of at least PAUSE_S between speech."""
    hop = int(rate * HOP_S)
    n = len(audio) // hop
    db = 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    quiet = db < np.percentile(db, 95) - QUIET_DB
    found, i = [], 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if i > 0 and j < n and (j - i) * HOP_S >= PAUSE_S:
                found.append((i, j))
            i = j
        else:
            i += 1
    return found


def phrase_ends(audio: np.ndarray, rate: int) -> list:
    """Semitones from each phrase's middle pitch to its last END_S, for every phrase that ends in a pause."""
    audio = audio / (np.abs(audio).max() + 1e-9)
    f0 = pitch(audio, rate)
    end_frames = int(END_S / HOP_S)
    out, start = [], 0
    for p0, p1 in pauses(audio, rate):
        phrase, tail = f0[start:p0], f0[max(start, p0 - end_frames):p0]
        if np.isfinite(phrase).sum() > 10 and np.isfinite(tail).sum() > 3:
            out.append(float(12 * np.log2(np.nanmedian(tail) / np.nanmedian(phrase))))
        start = p1
    return out


def report(path: str) -> str:
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    ends = phrase_ends(audio, rate)
    if not ends:
        return f"{path}: no phrase ends found"
    rises = sum(e >= RISE_ST for e in ends)
    return (f"{path}: {len(ends)} phrase ends, {rises} lift ({100 * rises / len(ends):.0f} %), "
            f"median {np.median(ends):+.1f} semitones")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="+")
    for path in ap.parse_args().wav:
        print(report(path), flush=True)


if __name__ == "__main__":
    sys.exit(main())
