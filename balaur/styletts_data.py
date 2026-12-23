"""Training lists for StyleTTS 2 from the sellable data only: round 1's LibriTTS-R readers (/work/data), round 2's
book dialogue lines from LibriTTS-R (/work/dialogue) and the fantasy reading from Libriheavy/LibriVox
(/work/fantasy). Expresso (/work/expresso) is never read – it is non-commercial.

    python -m balaur.styletts_data --work /work --out /work/styletts/data

Writes train_list.txt and val_list.txt in StyleTTS 2's format (wav path|phonemes|speaker id) and phonemes.tsv, a
cache so a rerun only phonemizes new lines. Speaker ids are LibriVox reader numbers in both corpora, so a reader who
is in both is one speaker.
"""

import argparse
import csv
import os
import re

# The folders under /work that may be trained on, and why each is allowed
SOURCES = {
    "data": "round 1 – LibriTTS-R, CC BY 4.0",
    "dialogue": "round 2 book dialogue – LibriTTS-R, CC BY 4.0",
    "fantasy": "fantasy – Libriheavy labels Apache-2.0, LibriVox audio public domain",
}
MIN_SECONDS = float(os.environ.get("BALAUR_STYLETTS_MIN_SECONDS", "1"))
# Longer lines cost more card memory per step; lower it (BALAUR_STYLETTS_MAX_SECONDS) if the trial runs out
MAX_SECONDS = float(os.environ.get("BALAUR_STYLETTS_MAX_SECONDS", "20"))
MAX_TOKENS = 400          # PL-BERT reads at most 512 symbols with room for the start/end marks
# 0: every line that fits; else that many, spread evenly over the sorted lines (all readers and sources keep a share)
MAX_LINES = int(os.environ.get("BALAUR_STYLETTS_MAX_LINES", "0"))
VAL_EVERY = 100           # every 100th line (sorted) is held out
VAL_MAX = 100             # StyleTTS 2 checks every validation line each epoch
PHONEMIZE_BATCH = 500
# A line's reader: LibriTTS-R ids start with it (4236_8927_000004_000003), Libriheavy's safe names carry it second
# (medium__3483__niels_klim…). regex101: https://regex101.com/?regex=%5E%28%3F%3A%28%5Cd%2B%29_%7C%5Ba-z%5D%2B__%28%5Cd%2B%29__%29&testString=medium__3483__niels_klim_01&flavor=python
SPEAKER = re.compile(r"^(?:(\d+)_|[a-z]+__(\d+)__)")


def speaker_of(name: str) -> str:
    """The LibriVox reader of a line, or '' when its name shows none."""
    m = SPEAKER.match(name)
    return (m.group(1) or m.group(2)) if m else ""


def lines_in(work: str) -> list:
    """(name, wav path, text) for every line of the allowed folders that has its words beside it."""
    found = []
    for source in SOURCES:
        wav_dir = os.path.join(work, source, "wav")
        if not os.path.isdir(wav_dir):
            print(f"{source}: not there yet – skipped", flush=True)
            continue
        for name in sorted(os.listdir(wav_dir)):
            stem, ext = os.path.splitext(name)
            txt = os.path.join(wav_dir, stem + ".txt")
            if ext == ".wav" and os.path.exists(txt):
                with open(txt, encoding="utf-8") as fh:
                    found.append((stem, os.path.join(wav_dir, name), fh.read().strip()))
    return found


def keep(seconds: float, token_count: int, speaker: str) -> bool:
    return MIN_SECONDS <= seconds <= MAX_SECONDS and 0 < token_count <= MAX_TOKENS and speaker != ""


def thin(rows: list, count: int = 0) -> list:
    """count rows spread evenly over the sorted rows (all of them for 0 or when there are not more)."""
    rows = sorted(rows)
    if not count or len(rows) <= count:
        return rows
    return [rows[i * len(rows) // count] for i in range(count)]


def split(rows: list) -> tuple:
    """(train, val): every VAL_EVERY-th row by name goes to val, at most VAL_MAX of them."""
    rows = sorted(rows)
    val = [r for i, r in enumerate(rows) if i % VAL_EVERY == 0][:VAL_MAX]
    held = set(val)
    return [r for r in rows if r not in held], val


def _cache(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r[0]: r[1] for r in csv.reader(fh, delimiter="\t") if len(r) == 2}


def build(work: str, out: str) -> tuple:
    import soundfile as sf

    from balaur import styletts

    os.makedirs(out, exist_ok=True)
    cache_path = os.path.join(out, "phonemes.tsv")
    cache = _cache(cache_path)
    lines = lines_in(work)
    todo = [(n, t) for n, _, t in lines if n not in cache]
    print(f"{len(lines)} lines, {len(todo)} to phonemize", flush=True)
    with open(cache_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        for start in range(0, len(todo), PHONEMIZE_BATCH):
            for name, text in todo[start:start + PHONEMIZE_BATCH]:
                cache[name] = styletts.phonemes(text)
                w.writerow([name, cache[name]])
            fh.flush()
            print(f"phonemized {min(start + PHONEMIZE_BATCH, len(todo))} of {len(todo)}", flush=True)
    rows, dropped = [], 0
    for name, wav, _ in lines:
        ps, speaker = cache[name], speaker_of(name)
        if keep(sf.info(wav).duration, len(styletts.tokens(ps)), speaker):
            rows.append(f"{wav}|{ps}|{speaker}")
        else:
            dropped += 1
    kept = len(rows)
    rows = thin(rows, MAX_LINES)
    if len(rows) < kept:
        print(f"{len(rows)} of the {kept} fitting lines kept (BALAUR_STYLETTS_MAX_LINES)", flush=True)
    train, val = split(rows)
    for fname, part in (("train_list.txt", train), ("val_list.txt", val)):
        with open(os.path.join(out, fname), "w", encoding="utf-8") as fh:
            fh.write("\n".join(part) + "\n")
    speakers = len({r.rsplit("|", 1)[1] for r in rows})
    print(f"StyleTTS 2 lists: {len(train)} train, {len(val)} val, {speakers} readers, {dropped} lines left out "
          f"(length or no reader)", flush=True)
    return os.path.join(out, "train_list.txt"), os.path.join(out, "val_list.txt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="/work")
    ap.add_argument("--out", default="/work/styletts/data")
    args = ap.parse_args()
    build(args.work, args.out)


if __name__ == "__main__":
    main()
