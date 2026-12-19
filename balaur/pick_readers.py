"""Pick LibriTTS-R readers whose narration is relaxed: light small words, short gaps inside a phrase,
a normal pace. Runs without a GPU; writes the chosen utterance ids (no audio) to balaur/selection/.

    python -m balaur.pick_readers --per-reader 10 --out balaur/selection --work /some/scratch
"""

import argparse
import io
import json
import os
from statistics import median, pstdev
from typing import NamedTuple

DATASET = "mythicinfinity/libritts_r"
SPLITS = ("train.clean.100", "train.clean.360")
MIN_MEASURED = 5
MIN_WORDS = 6
MALE_BELOW_HZ = 165.0
SECONDS_PER_HOUR = 3600.0


class ReaderStats(NamedTuple):
    speaker_id: str
    share: float
    gap: float
    wpm: float
    pitch_hz: float
    hours: float
    n_measured: int


def gender_of(pitch_hz: float) -> str:
    return "m" if pitch_hz < MALE_BELOW_HZ else "f"


def _z(values: list) -> list:
    mean = sum(values) / len(values)
    spread = pstdev(values)
    return [(v - mean) / spread if spread > 0 else 0.0 for v in values]


def select_readers(stats: list, target_hours: float = 25.0, cap_hours: float = 0.5,
                   wpm_range: tuple = (140.0, 185.0), min_gender_share: float = 0.4) -> list:
    """Readers in the order taken; each counts at most cap_hours toward target_hours."""
    usable = [s for s in stats if wpm_range[0] <= s.wpm <= wpm_range[1] and s.n_measured >= MIN_MEASURED]
    if not usable:
        return []
    scores = [a + b for a, b in zip(_z([s.share for s in usable]), _z([s.gap for s in usable]))]
    ranked = [s for _, s in sorted(zip(scores, usable), key=lambda p: (p[0], p[1].speaker_id))]
    taken, hours = [], {"f": 0.0, "m": 0.0}
    while ranked and sum(hours.values()) < target_hours:
        total = sum(hours.values())
        short = [g for g in hours if total > 0 and hours[g] / total < min_gender_share]
        wanted = [s for s in ranked if short and gender_of(s.pitch_hz) == short[0]]
        pick = wanted[0] if wanted else ranked[0]
        ranked.remove(pick)
        taken.append(pick.speaker_id)
        hours[gender_of(pick.pitch_hz)] += min(pick.hours, cap_hours)
    return taken


# ---------------------------------------------------------------- measuring (needs audio, run once)

def _measure(wav, rate: int, text: str):
    from balaur.align import align
    from balaur.prosody import pace_wpm, phrase_gap, sentence_ends, small_word_share

    words = align(wav, rate, text)
    if not words:
        return None
    m = {
        "share": small_word_share(words),
        "gap": phrase_gap(words, sentence_ends(" ".join(w.text for w in words))),
        "wpm": pace_wpm(words),
        "pitch": _pitch(wav, rate),
    }
    return m if None not in m.values() else None


def _pitch(wav, rate: int):
    import torch
    import torchaudio.functional as F

    f0 = F.detect_pitch_frequency(torch.from_numpy(wav).float(), rate)
    voiced = f0[(f0 > 60) & (f0 < 400)]
    return float(voiced.median()) if voiced.numel() else None


def _shard_files() -> list:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(DATASET, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".parquet") and any(f"/{s}/" in f for s in SPLITS))


def _scan_shard(path: str, name: str, per_reader: int, measured: dict) -> dict:
    """Per speaker in one shard: utterance (id, seconds) list and measures, up to per_reader in total."""
    import pyarrow.parquet as pq
    import soundfile as sf

    out = {}
    f = pq.ParquetFile(path)
    for g in range(f.num_row_groups):
        for row in f.read_row_group(g, columns=["id", "speaker_id", "audio", "text_normalized"]).to_pylist():
            sid = row["speaker_id"]
            entry = out.setdefault(sid, {"utts": [], "measures": []})
            data = row["audio"]["bytes"]
            seconds = sf.info(io.BytesIO(data)).duration
            entry["utts"].append([row["id"], round(seconds, 2)])
            done = measured.get(sid, 0) + len(entry["measures"])
            if done < per_reader and len(row["text_normalized"].split()) >= MIN_WORDS:
                wav, rate = sf.read(io.BytesIO(data), dtype="float32")
                m = _measure(wav, rate, row["text_normalized"])
                if m:
                    entry["measures"].append(m)
    return {"shard": name, "speakers": out}


def _collect(work: str, per_reader: int) -> list:
    from huggingface_hub import hf_hub_download

    progress = os.path.join(work, "progress.jsonl")
    done = []
    if os.path.exists(progress):
        with open(progress) as fh:
            done = [json.loads(line) for line in fh if line.strip()]
    seen = {d["shard"] for d in done}
    for name in _shard_files():
        if name in seen:
            continue
        measured = {}
        for d in done:
            for sid, e in d["speakers"].items():
                measured[sid] = measured.get(sid, 0) + len(e["measures"])
        path = hf_hub_download(DATASET, name, repo_type="dataset", local_dir=os.path.join(work, "cache"))
        result = _scan_shard(path, name, per_reader, measured)
        os.remove(path)
        with open(progress, "a") as fh:
            fh.write(json.dumps(result) + "\n")
        done.append(result)
        print(f"{name}: {len(result['speakers'])} readers", flush=True)
    return done


def _readers(done: list) -> tuple:
    """ReaderStats per speaker plus each speaker's utterances as (id, seconds, shard)."""
    utts, measures = {}, {}
    for d in done:
        for sid, e in d["speakers"].items():
            utts.setdefault(sid, []).extend((u, s, d["shard"]) for u, s in e["utts"])
            measures.setdefault(sid, []).extend(e["measures"])
    stats = [
        ReaderStats(sid, median(m["share"] for m in ms), median(m["gap"] for m in ms), median(m["wpm"] for m in ms),
                    median(m["pitch"] for m in ms), sum(s for _, s, _ in utts[sid]) / SECONDS_PER_HOUR, len(ms))
        for sid, ms in measures.items() if ms
    ]
    return stats, utts


def write_selection(stats: list, utts: dict, chosen: list, out: str, cap_hours: float = 0.5) -> None:
    os.makedirs(out, exist_ok=True)
    by_id = {s.speaker_id: s for s in stats}
    with open(os.path.join(out, "readers.tsv"), "w") as fh:
        fh.write("speaker_id\tshare\tgap\twpm\tpitch_hz\tgender\thours\n")
        for sid in chosen:
            s = by_id[sid]
            used = min(s.hours, cap_hours)
            fh.write(f"{sid}\t{s.share:.3f}\t{s.gap:.3f}\t{s.wpm:.1f}\t{s.pitch_hz:.0f}\t{gender_of(s.pitch_hz)}\t{used:.2f}\n")
    with open(os.path.join(out, "utterances.tsv"), "w") as fh:
        fh.write("id\tspeaker_id\tsplit\tparquet_file\n")
        for sid in chosen:
            left = cap_hours * SECONDS_PER_HOUR
            for uid, seconds, shard in utts[sid]:
                if left <= 0:
                    break
                left -= seconds
                fh.write(f"{uid}\t{sid}\t{shard.split('/')[1]}\t{shard}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-reader", type=int, default=10)
    ap.add_argument("--target-hours", type=float, default=25.0)
    ap.add_argument("--cap-hours", type=float, default=0.5)
    ap.add_argument("--out", default="balaur/selection")
    ap.add_argument("--work", required=True, help="scratch folder: shard downloads and progress.jsonl (resumable)")
    args = ap.parse_args()
    stats, utts = _readers(_collect(args.work, args.per_reader))
    chosen = select_readers(stats, args.target_hours, args.cap_hours)
    write_selection(stats, utts, chosen, args.out, args.cap_hours)
    print(f"{len(chosen)} of {len(stats)} readers chosen")


if __name__ == "__main__":
    main()
