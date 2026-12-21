"""Round 3's training mix: book dialogue read with moderate pitch, and plain narration, on top of round 2's step
1500. Step 1500 reads with the flow the user wants but jumps up to an octave on some lines ("I suppose I could
take you home" in passage 7); readers who voice characters with a lift of a few semitones and come back down are
the example to learn from. Every line's pitch rise (balaur.prosody.pitch_rise, as the judge measures it) is
measured once and kept in pitch.tsv, so a rerun only measures new lines.

    python -m balaur.round3 --round1 /work/data --dialogue /work/dialogue --out /work/data3
"""

import argparse
import csv
import os
import random
from typing import Optional

from balaur.fetch_selection import write_manifests

RATE = 16000              # pitch and alignment at 16 kHz: pyin is about 4x faster than at 24 kHz
PITCH_HZ = (80.0, 500.0)
PITCH_FRAME = 1024
PITCH_HOP = 160           # 10 ms
NARRATION_LINES = 3000    # round-1 narration measured and offered (a seeded sample of the 15,453)
SEED = 3


def measure(wav_path: str, text: str) -> Optional[float]:
    """Pitch rise of one line in semitones (None when it cannot be aligned or has no voiced frames)."""
    import librosa
    import numpy as np

    from balaur.align import align
    from balaur.prosody import pitch_rise

    wav, _ = librosa.load(wav_path, sr=RATE, mono=True)
    words = align(wav, RATE, text)
    if not words:
        return None
    hz, _, _ = librosa.pyin(np.asarray(wav, dtype="float32"), fmin=PITCH_HZ[0], fmax=PITCH_HZ[1], sr=RATE,
                            frame_length=PITCH_FRAME, hop_length=PITCH_HOP)
    return pitch_rise([i * PITCH_HOP / RATE for i in range(len(hz))], [float(f) for f in hz], words)

DIALOGUE_MAX = 5.0        # a character voiced a few semitones up, then back; the overshoots (up to 12.8) stay out
NARRATION_MAX = 4.0
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))  # lines measured side by side (pyin ~0.3 s per line per core)
CACHE_FIELDS = ("id", "kind", "rise")
PROGRESS_EVERY = 100


def _lines(folder: str) -> dict:
    wav_dir = os.path.join(folder, "wav")
    if not os.path.isdir(wav_dir):
        return {}
    stems = sorted(n[:-len(".wav")] for n in os.listdir(wav_dir) if n.endswith(".wav"))
    return {s: os.path.join(wav_dir, f"{s}.wav") for s in stems if os.path.exists(os.path.join(wav_dir, f"{s}.txt"))}


def _read_cache(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as fh:
        return {r["id"]: (r["kind"], float(r["rise"]) if r["rise"] else None)
                for r in csv.DictReader(fh, delimiter="\t")}


LINE_LIMIT_S = 120        # one line longer than this is skipped (unmeasured lines are left out of the mix)
STALL_S = 300             # no line finished for this long: the workers are restarted on what is left
MAX_RESTARTS = 3


class _LineTooLong(Exception):
    pass


def _too_long(*_) -> None:
    raise _LineTooLong()


def _measure_item(item: tuple) -> tuple:
    import signal

    uid, kind, path = item
    signal.signal(signal.SIGALRM, _too_long)
    signal.alarm(LINE_LIMIT_S)
    try:
        with open(path[:-len(".wav")] + ".txt") as fh:
            return uid, kind, measure(path, fh.read().strip())
    except _LineTooLong:
        return uid, kind, None
    finally:
        signal.alarm(0)


def _one_thread() -> None:
    """Each worker on one core: four workers each using every core fight over them (measured ~4x slower)."""
    import torch

    torch.set_num_threads(1)


# Set before the workers start (they inherit them): the maths libraries' thread pools on one core each (on the PC,
# 7 workers x every core = 309 threads at 800 % CPU, crawling), and no graphics card - seven workers sharing it
# under Docker Desktop stopped at line 900 with nothing moving; alignment on the processor is fast enough.
WORKER_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
              "CUDA_VISIBLE_DEVICES": ""}


def _pooled(todo: list):
    """Results as lines finish (any order); a stall restarts the workers on the lines not yet back."""
    import multiprocessing

    saved = {k: os.environ.get(k) for k in WORKER_ENV}
    os.environ.update(WORKER_ENV)
    left = {item[0]: item for item in todo}
    try:
        for attempt in range(MAX_RESTARTS + 1):
            pool = multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_one_thread)
            results = pool.imap_unordered(_measure_item, list(left.values()))
            try:
                while left:
                    uid, kind, rise = results.next(timeout=STALL_S)
                    left.pop(uid, None)
                    yield uid, kind, rise
                pool.close()
                return
            except multiprocessing.TimeoutError:
                print(f"No line finished for {STALL_S} s - restarting the workers on {len(left)} lines", flush=True)
            finally:
                pool.terminate()
        print(f"Still stuck after {MAX_RESTARTS} restarts: {len(left)} lines left out", flush=True)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _measured_here(todo: list, measure_line):
    for uid, kind, path in todo:
        with open(path[:-len(".wav")] + ".txt") as fh:
            yield uid, kind, measure_line(path, fh.read().strip())


def rises(dialogue: str, narration: str, cache: str, narration_lines: int = NARRATION_LINES,
          measure_line=None) -> dict:
    """{id: (kind, rise)} for every dialogue line and a seeded sample of narration lines; measured lines are
    appended to the cache as they come, so a stopped run goes on where it was."""
    talk, plain = _lines(dialogue), _lines(narration)
    sample = sorted(random.Random(SEED).sample(sorted(plain), min(narration_lines, len(plain))))
    wanted = [(u, "dialogue", talk[u]) for u in talk] + [(u, "narration", plain[u]) for u in sample]
    known = _read_cache(cache)
    todo = [w for w in wanted if w[0] not in known]
    if todo:
        print(f"Measuring the pitch of {len(todo)} lines", flush=True)
        fresh = _measured_here(todo, measure_line) if measure_line else _pooled(todo)
        new_file = not os.path.exists(cache)
        with open(cache, "a", newline="") as fh:
            out = csv.writer(fh, delimiter="\t")
            if new_file:
                out.writerow(CACHE_FIELDS)
            for n, (u, k, r) in enumerate(fresh, 1):
                out.writerow((u, k, "" if r is None else r))
                fh.flush()
                if n % PROGRESS_EVERY == 0:
                    print(f"  {n} of {len(todo)}", flush=True)
        known = _read_cache(cache)
    return {u: known[u] for u, _, _ in wanted}


def pick(rows: dict) -> list:
    limit = {"dialogue": DIALOGUE_MAX, "narration": NARRATION_MAX}
    return sorted(u for u, (kind, rise) in rows.items() if rise is not None and rise <= limit[kind])


def mix(round1: str, dialogue: str, out: str, dev_share: float = 0.02) -> tuple:
    os.makedirs(out, exist_ok=True)
    rows = rises(dialogue, round1, os.path.join(out, "pitch.tsv"))
    kept = set(pick(rows))
    paths = {**_lines(round1), **_lines(dialogue)}
    items = [(u, paths[u], 1) for u in sorted(kept)]
    talk = sum(1 for u in kept if rows[u][0] == "dialogue")
    print(f"Round 3 mix: {talk} of {sum(1 for k, _ in rows.values() if k == 'dialogue')} book dialogue lines "
          f"(pitch rise up to {DIALOGUE_MAX}), {len(kept) - talk} of {sum(1 for k, _ in rows.values() if k == 'narration')}"
          f" narration lines (up to {NARRATION_MAX})", flush=True)
    return write_manifests(items, out, dev_share)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round1", default="/work/data")
    ap.add_argument("--dialogue", default="/work/dialogue")
    ap.add_argument("--out", default="/work/data3")
    args = ap.parse_args()
    train, dev = mix(args.round1, args.dialogue, args.out)
    print(f"Manifests: {train}, {dev}")


if __name__ == "__main__":
    main()
