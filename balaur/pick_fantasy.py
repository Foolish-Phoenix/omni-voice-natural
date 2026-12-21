"""Balaur – fantasy reading for the next round, chosen for pauses and cadence, above all around quotes.

Source: Libriheavy (k2-fsa; labels Apache-2.0) as re-encoded from LibriVox's best recordings by mythicinfinity –
LibriVox readings are public domain, so a model trained on it may be sold. Lines keep their punctuation and quotes.

1. scan: the text columns of every medium file (no audio), with each line's file and row group.
2. books: the fantasy books (balaur/selection/fantasy_books.tsv, picked by hand by title and author from LibriVox's
   catalogue – its genres file Oz under adventure) and ghost/gothic stories as a smaller "dark" group.
3. measure: for each reader with enough quoted fantasy, one row group's audio: up to 12 quoted lines and 4 narration
   lines forced-aligned (wav2vec2, as round 1): pace, the gap between words inside a phrase, pauses at quote tags and
   commas, how even the pauses are, and pitch rise.
4. choose: readers at 140–185 wpm ranked by tight phrases, natural quote and comma pauses and even pauses; their lines
   quotes first, at most 30 min each, dark fantasy at most a fifth, about 30 h, each gender at least 40 %.
   Writes balaur/selection/fantasy.tsv (ids, file, row group – no text or audio).

  python -m balaur.pick_fantasy scan --work <scratch>
  python -m balaur.pick_fantasy measure --work <scratch>
  python -m balaur.pick_fantasy choose --work <scratch>
  python -m balaur.pick_fantasy fetch --work /work/fantasy   (on the PC: only the chosen lines' row groups, as WAV +
                                                             punctuated text, plus train/dev manifests)
"""
import argparse
import csv
import io
import json
import os
import re
from statistics import median, pstdev
from typing import Optional

DATASET = "mythicinfinity/libriheavy"
CONFIG = "medium"
BOOKS_TSV = os.path.join(os.path.dirname(__file__), "selection", "fantasy_books.tsv")
OUT_TSV = os.path.join(os.path.dirname(__file__), "selection", "fantasy.tsv")

OPEN = "\"\u201c\u2018'"
CLOSE = "\"\u201d\u2019'"
# a quote closing after , ? ! ; or a dash, a short tag without quote marks, then a quote opening on a word
SPLIT = re.compile(rf"[,?!;\u2014-][{CLOSE}]\s+[^\"\u201c\u201d\u2018\u2019]{{2,60}}?[,;.:]?\s+[{OPEN}]\w")
# a quote ending a spoken part, then a lowercase tag word ("he asked", "said the King")
TAGGED = re.compile(rf"[,?!\u2014-][{CLOSE}]\s+[a-z]")
# a tag first: "Then the King said, “You are rude.”"
LEAD = re.compile(rf"[a-z][,:]\s+[{OPEN}]\w")
# a quote opening on a word at the start of the line or after a space ("Go away." / ‘Go away.’)
QUOTE = re.compile(rf"(?:^|\s)[{OPEN}][A-Za-z]")
PHRASE_MARK = re.compile(r"[,;:\u2014]")
DIGIT = re.compile(r"\d")
MIN_NARRATION_WORDS = 12
KIND_ORDER = ("split", "tagged", "lead", "quote", "narration")

WPM_RANGE = (140.0, 185.0)
MIN_LINES, MIN_TAGS = 6, 3
TAG_TARGET_S, COMMA_TARGET_S = 0.25, 0.32
RISE_WEIGHT = 0.5
CAP_SECONDS = 30 * 60.0
TARGET_SECONDS = 30 * 3600.0
DARK_SHARE = 0.2
MIN_GENDER_SHARE = 0.4
LINE_SECONDS = (2.0, 20.0)
MALE_MAX_HZ, FEMALE_MIN_HZ = 150.0, 180.0


def line_kind(text: str) -> Optional[str]:
    """split, tagged, lead, quote, narration (a long line with phrase marks), or None (short, or digits)."""
    if DIGIT.search(text):
        return None
    for kind, pattern in (("split", SPLIT), ("tagged", TAGGED), ("lead", LEAD), ("quote", QUOTE)):
        if pattern.search(text):
            return kind
    if PHRASE_MARK.search(text) and len(text.split()) >= MIN_NARRATION_WORDS:
        return "narration"
    return None


from balaur.fetch_selection import safe_name as safe_id  # noqa: E402 – one rule for file names, shared with the fetch


def _z(values: list) -> list:
    mean = sum(values) / len(values)
    spread = pstdev(values) or 1.0
    return [(v - mean) / spread for v in values]


def score_readers(stats: dict) -> list:
    """stats: reader -> measures. Readers at a normal pace with enough lines and tags, best first: [(reader, score)]."""
    ok = {r: s for r, s in stats.items() if WPM_RANGE[0] <= s["wpm"] <= WPM_RANGE[1]
          and s["lines"] >= MIN_LINES and s["tags"] >= MIN_TAGS}
    if not ok:
        return []
    names = sorted(ok)

    def column(fn):
        raw = [fn(ok[r]) for r in names]
        known = [v for v in raw if v is not None]
        fill = median(known) if known else 0.0
        return _z([fill if v is None else v for v in raw])

    parts = [
        column(lambda s: s["inphrase_p90"]),
        column(lambda s: None if s["tag"] is None else abs(s["tag"] - TAG_TARGET_S)),
        column(lambda s: None if s["comma"] is None else abs(s["comma"] - COMMA_TARGET_S)),
        column(lambda s: s["spread"]),
        [RISE_WEIGHT * z for z in column(lambda s: s["rise"])],
    ]
    scores = [sum(p[i] for p in parts) for i in range(len(names))]
    return sorted(zip(names, scores), key=lambda x: x[1])


def choose_lines(lines: list, readers: list, cap_seconds: float = CAP_SECONDS, dark_share: float = DARK_SHARE,
                 target_seconds: float = float("inf")) -> list:
    """lines: (id, reader, kind, seconds, group, …). Each reader in order, quotes first, up to cap_seconds; a dark line
    only while dark lines stay within dark_share of all chosen; stops at target_seconds."""
    by_reader = {}
    for line in lines:
        by_reader.setdefault(line[1], []).append(line)
    out, total, dark = [], 0.0, 0.0
    for reader in readers:
        used = 0.0
        for line in sorted(by_reader.get(reader, []), key=lambda l: KIND_ORDER.index(l[2])):
            seconds, group = line[3], line[4]
            if used + seconds > cap_seconds or total >= target_seconds:
                continue
            if group == "dark" and dark + seconds > dark_share * (total + seconds):
                continue
            out.append(line)
            used += seconds
            total += seconds
            dark += seconds if group == "dark" else 0.0
    return out


def gender_of(pitch_hz: Optional[float]) -> str:
    if pitch_hz is None:
        return "?"
    return "m" if pitch_hz <= MALE_MAX_HZ else "f" if pitch_hz >= FEMALE_MIN_HZ else "?"


def balanced_readers(ranked: list, stats: dict, lines: list, cap_seconds: float = CAP_SECONDS,
                     target_seconds: float = TARGET_SECONDS, min_share: float = MIN_GENDER_SHARE) -> list:
    """The best readers, men and women taken in turn when one falls under min_share of the hours, until the target."""
    seconds = {}
    for line in lines:
        seconds[line[1]] = seconds.get(line[1], 0.0) + line[3]
    queues = {g: [r for r, _ in ranked if gender_of(stats[r].get("pitch")) == g] for g in ("m", "f")}
    hours = {"m": 0.0, "f": 0.0}
    chosen = []
    while sum(hours.values()) < target_seconds and (queues["m"] or queues["f"]):
        total = sum(hours.values()) or 1.0
        short = [g for g in ("m", "f") if queues[g] and hours[g] / total < min_share]
        pick = short[0] if short else min((g for g in ("m", "f") if queues[g]),
                                           key=lambda g: [r for r, _ in ranked].index(queues[g][0]))
        reader = queues[pick].pop(0)
        chosen.append(reader)
        hours[pick] += min(cap_seconds, seconds.get(reader, 0.0))
    return chosen


# ------------------------------------------------------------------------------- cloud steps (need the network)

def _books() -> dict:
    with open(BOOKS_TSV, newline="") as fh:
        return {row["librivox_book_id"]: row["group"] for row in csv.DictReader(fh, delimiter="\t")}


def _lines(work: str) -> list:
    """(id, reader, kind, seconds, group, file, row group, text) of fantasy/dark lines worth training on."""
    csv.field_size_limit(1 << 30)
    groups = _books()
    out = []
    with open(os.path.join(work, f"{CONFIG}.tsv"), newline="") as fh:
        for uid, reader, seconds, book, text, path, g in csv.reader(fh, delimiter="\t"):
            group = groups.get(book)
            kind = line_kind(text) if group else None
            s = float(seconds)
            if kind and LINE_SECONDS[0] <= s <= LINE_SECONDS[1]:
                out.append((uid, reader, kind, s, group, path, int(g), text))
    return out


def _measure_reader(lines: list, read_group) -> Optional[dict]:
    import numpy as np
    import soundfile as sf
    from balaur.align import align
    from balaur.pick_readers import _pitch
    import librosa
    from balaur.prosody import inphrase_gaps, pace_wpm, pause_spread, pitch_rise, tag_pauses, COMMA_CLASS, _pause_after
    from balaur.round3 import PITCH_FRAME, PITCH_HOP, PITCH_HZ, RATE

    def rise_of(wav, words):
        hz, _, _ = librosa.pyin(wav, fmin=PITCH_HZ[0], fmax=PITCH_HZ[1], sr=RATE, frame_length=PITCH_FRAME, hop_length=PITCH_HOP)
        return pitch_rise([i * PITCH_HOP / RATE for i in range(len(hz))], [float(f) for f in hz], words)

    quoted = [l for l in lines if l[2] != "narration"]
    best = max({(l[5], l[6]) for l in quoted}, key=lambda fg: sum(1 for l in quoted if (l[5], l[6]) == fg))
    here = [l for l in lines if (l[5], l[6]) == best]
    sample = sorted([l for l in here if l[2] != "narration"], key=lambda l: KIND_ORDER.index(l[2]))[:12] + \
        [l for l in here if l[2] == "narration"][:4]
    audio = read_group(*best, {l[0] for l in sample})
    m = {"wpm": [], "gaps": [], "tags": [], "commas": [], "spread": [], "rise": [], "pitch": []}
    for line in sample:
        if line[0] not in audio:
            continue
        wav, rate = sf.read(io.BytesIO(audio[line[0]]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = np.asarray(librosa.resample(wav, orig_sr=rate, target_sr=RATE), dtype="float32")
        rate = RATE
        words = align(wav, rate, line[7])
        if not words:
            continue
        for key, value in (("wpm", pace_wpm(words)), ("spread", pause_spread(words)), ("pitch", _pitch(wav, rate)),
                           ("rise", rise_of(wav, words))):
            if value is not None:
                m[key].append(value)
        m["gaps"] += inphrase_gaps(words)
        m["tags"] += tag_pauses(words)
        m["commas"] += [_pause_after(words, i) for i in range(len(words) - 1) if COMMA_CLASS.search(words[i].text)]
    if not m["wpm"]:
        return None
    med = lambda v: median(v) if v else None
    return {"wpm": median(m["wpm"]), "inphrase_p90": float(np.percentile(m["gaps"], 90)) if m["gaps"] else 1.0,
            "tag": med(m["tags"]), "comma": med(m["commas"]), "spread": med(m["spread"]), "rise": med(m["rise"]),
            "pitch": med(m["pitch"]), "lines": len(m["wpm"]), "tags": len(m["tags"])}


def _group_reader():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()

    def read(path: str, g: int, ids: set) -> dict:
        with fs.open(f"datasets/{DATASET}/default/{path}", block_size=1 << 22) as fh:
            rows = pq.ParquetFile(fh).read_row_group(g, columns=["id", "audio"]).to_pylist()
        return {r["id"]: r["audio"]["bytes"] for r in rows if r["id"] in ids}

    return read


def measure(work: str, min_quoted_hours: float = 0.3) -> None:
    lines = _lines(work)
    by_reader = {}
    for line in lines:
        by_reader.setdefault(line[1], []).append(line)
    quoted = {r: sum(l[3] for l in ls if l[2] != "narration") / 3600 for r, ls in by_reader.items()}
    readers = sorted(r for r, h in quoted.items() if h >= min_quoted_hours)
    progress = os.path.join(work, "fantasy-measures.jsonl")
    done = set()
    if os.path.exists(progress):
        with open(progress) as fh:
            done = {json.loads(l)["reader"] for l in fh}
    read = _group_reader()
    print(f"{len(readers)} readers with {min_quoted_hours} h of quoted fantasy, {len(done)} measured", flush=True)
    with open(progress, "a") as out:
        for n, reader in enumerate(r for r in readers if r not in done):
            try:
                m = _measure_reader(by_reader[reader], read)
            except Exception as e:  # noqa: BLE001 – one reader's failure is logged, not fatal
                print(f"{reader}: {type(e).__name__} {e}", flush=True)
                m = None
            out.write(json.dumps({"reader": reader, "measures": m}) + "\n")
            out.flush()
            print(f"{n + 1}: {reader} {m}", flush=True)


def choose(work: str) -> None:
    lines = _lines(work)
    with open(os.path.join(work, "fantasy-measures.jsonl")) as fh:
        stats = {d["reader"]: d["measures"] for d in map(json.loads, fh) if d["measures"]}
    ranked = score_readers(stats)
    readers = balanced_readers(ranked, stats, lines)
    chosen = choose_lines(lines, readers, target_seconds=TARGET_SECONDS)
    with open(OUT_TSV, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["id", "speaker_id", "kind", "group", "seconds", "parquet_file", "row_group"])
        for uid, reader, kind, seconds, group, path, g, _ in chosen:
            w.writerow([uid, reader, kind, group, f"{seconds:.2f}", f"default/{path}", g])
    hours = lambda f: sum(c[3] for c in chosen if f(c)) / 3600
    print(f"{len(readers)} readers, {len(chosen)} lines, {hours(lambda c: True):.1f} h: "
          f"quotes {hours(lambda c: c[2] != 'narration'):.1f} h, dark {hours(lambda c: c[4] == 'dark'):.1f} h, "
          f"men {hours(lambda c: gender_of(stats[c[1]].get('pitch')) == 'm'):.1f} h")


SCAN_COLUMNS = ["id", "speaker_id", "audio_duration", "librivox_book_id", "text_original"]
SCAN_THREADS = 6


def scan(work: str) -> None:
    """Every medium line's text, length, reader and book with its file and row group (no audio) – resumable."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{DATASET}/default/{CONFIG}/**/*.parquet"))
    out, done_file = os.path.join(work, f"{CONFIG}.tsv"), os.path.join(work, f"{CONFIG}.tsv.done")
    done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()

    def one(path: str) -> tuple:
        f, rows = pq.ParquetFile(fs.open(path, block_size=1 << 20)), []
        for g in range(f.num_row_groups):
            for r in f.read_row_group(g, columns=SCAN_COLUMNS).to_pylist():
                text = r["text_original"].replace("\t", " ").replace("\n", " ")
                rows.append((r["id"], r["speaker_id"], round(r["audio_duration"], 2), r["librivox_book_id"], text,
                             path.split("default/")[1], g))
        return path, rows

    os.makedirs(work, exist_ok=True)
    todo = [p for p in files if p not in done]
    print(f"{len(files)} files, {len(todo)} to scan", flush=True)
    with open(out, "a", newline="") as o, open(done_file, "a") as d, ThreadPoolExecutor(SCAN_THREADS) as ex:
        w = csv.writer(o, delimiter="\t")
        for path, rows in ex.map(one, todo):
            w.writerows(rows)
            o.flush()
            d.write(path + "\n")
            d.flush()


def fetch(work: str, selection: str = OUT_TSV) -> tuple:
    """On the PC: the chosen lines as 24 kHz WAV with their punctuated text, and train/dev manifests."""
    from balaur.fetch_selection import fetch_rows, write_manifests

    names = fetch_rows(selection, work, dataset=DATASET, text_column="text_original")
    wav = os.path.join(work, "wav")
    train, dev = write_manifests([(n, os.path.join(wav, n + ".wav"), 1) for n in names], work)
    print(f"Fantasy: {len(names)} lines on disk; manifests {train}, {dev}")
    return train, dev


STEPS = {"scan": scan, "measure": measure, "choose": choose, "fetch": fetch}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=sorted(STEPS))
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    STEPS[args.step](args.work)


if __name__ == "__main__":
    main()
