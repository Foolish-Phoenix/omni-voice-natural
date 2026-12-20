"""Balaur – book dialogue lines for Lyra's second round: a narrator moving between characters.

Finds LibriTTS-R lines where a quote is split by a speech tag ("Well," said Matthew, "I suppose…") or followed by
one ("What?" he added), from readers who were measured relaxed in round 1 (lighter half of small words, normal pace).
Reads only the text columns of each shard; seconds per line come from round 1's measuring run (progress.jsonl).
Writes balaur/selection/dialogue.tsv with each line's row group, so the PC fetches only those pieces.

  python -m balaur.pick_dialogue --progress <scratch>/pick/progress.jsonl
"""
import argparse
import json
import os
import re
from statistics import median
from typing import Optional

from balaur.pick_readers import DATASET, SPLITS

OPEN = "\"\u201c"
CLOSE = "\"\u201d"
# closing quote after , ? ! ; or a dash, a short tag (no quote marks), then an opening quote
SPLIT = re.compile(rf"[,?!;\u2014-][{CLOSE}]\s+[^{OPEN}{CLOSE}]{{2,60}}?[,;.]?\s+[{OPEN}]")
# a quote that ends a spoken part, then a lowercase tag word ("he added", "said Anne")
TAGGED = re.compile(rf"[,?!\u2014-][{CLOSE}]\s+[a-z]")
CAP_SECONDS = 15 * 60.0
WPM_RANGE = (140.0, 185.0)


def dialogue_kind(text: str) -> Optional[str]:
    """'split', 'tagged' or None."""
    if SPLIT.search(text):
        return "split"
    if TAGGED.search(text):
        return "tagged"
    return None


def relaxed_readers(stats: dict, wpm_range: tuple = WPM_RANGE) -> set:
    """stats: speaker -> (small-word share, wpm). The lighter half of the readers at a normal pace."""
    paced = {s: share for s, (share, wpm) in stats.items() if wpm_range[0] <= wpm <= wpm_range[1]}
    if not paced:
        return set()
    cut = median(paced.values())
    return {s for s, share in paced.items() if share <= cut}


def choose_lines(lines: list, readers: set, cap_seconds: float = CAP_SECONDS) -> list:
    """lines: (id, speaker, kind, seconds). Split quotes first, then tagged ones, up to cap_seconds per reader."""
    used, out = {}, []
    for kind in ("split", "tagged"):
        for line in lines:
            uid, speaker, k, seconds = line[:4]
            if k != kind or speaker not in readers or used.get(speaker, 0.0) + seconds > cap_seconds:
                continue
            used[speaker] = used.get(speaker, 0.0) + seconds
            out.append(line)
    return out


def _round1(progress: str) -> tuple:
    """(speaker -> (share, wpm), utterance id -> seconds) from round 1's measuring run."""
    measures, seconds = {}, {}
    with open(progress) as fh:
        for done in map(json.loads, fh):
            for sid, e in done["speakers"].items():
                measures.setdefault(sid, []).extend(e["measures"])
                seconds.update({u: s for u, s in e["utts"]})
    stats = {sid: (median(m["share"] for m in ms), median(m["wpm"] for m in ms)) for sid, ms in measures.items() if ms}
    return stats, seconds


def _scan(fs, path: str) -> list:
    """(id, speaker, kind, row group) for every dialogue line in one shard, text columns only."""
    import pyarrow.parquet as pq

    out = []
    f = pq.ParquetFile(fs.open(path))
    for g in range(f.num_row_groups):
        for row in f.read_row_group(g, columns=["id", "speaker_id", "text_normalized"]).to_pylist():
            kind = dialogue_kind(row["text_normalized"])
            if kind:
                out.append((row["id"], str(row["speaker_id"]), kind, g))
    return out


def main() -> None:
    from huggingface_hub import HfFileSystem

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--progress", required=True)
    ap.add_argument("--out", default="balaur/selection/dialogue.tsv")
    args = ap.parse_args()

    stats, seconds = _round1(args.progress)
    readers = relaxed_readers(stats)
    fs = HfFileSystem()
    shards = sorted(p for p in fs.glob(f"datasets/{DATASET}/data/*/*.parquet") if any(f"/{s}/" in p for s in SPLITS))
    found = []
    for path in shards:
        name = path.split(f"datasets/{DATASET}/", 1)[1]
        hits = [(u, s, k, seconds.get(u, 0.0), name, g) for u, s, k, g in _scan(fs, path)]
        found.extend(h for h in hits if h[3] > 0)
        print(f"{name}: {len(hits)} dialogue lines", flush=True)
    chosen = choose_lines(found, readers)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("id\tspeaker_id\tkind\tseconds\tparquet_file\trow_group\n")
        for uid, sid, kind, secs, name, g in chosen:
            fh.write(f"{uid}\t{sid}\t{kind}\t{secs:.2f}\t{name}\t{g}\n")
    hours = sum(c[3] for c in chosen) / 3600
    splits = sum(c[2] == "split" for c in chosen)
    print(f"{len(chosen)} lines ({splits} split quotes) from {len({c[1] for c in chosen})} of {len(readers)} relaxed "
          f"readers, {hours:.1f} h")


if __name__ == "__main__":
    main()
