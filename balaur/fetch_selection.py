"""Download only the chosen LibriTTS-R utterances and write OmniVoice's training manifests.

    python -m balaur.fetch_selection --selection balaur/selection/utterances.tsv --out /work/data

Each shard is downloaded once, its chosen utterances are written as WAV (with the text beside
them), and the shard is deleted. A rerun skips utterances already written, so a stopped
download picks up where it left off.
"""

import argparse
import csv
import io
import json
import os
from typing import Callable, Optional

DATASET = "mythicinfinity/libritts_r"
LANGUAGE = "en"
PART = ".part"


def _hub_reader(cache: str) -> Callable:
    def read_shard(name: str) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(DATASET, name, repo_type="dataset", local_dir=cache)

    return read_shard


def _wanted(utterances_tsv: str) -> dict:
    """parquet_file -> set of ids"""
    shards = {}
    with open(utterances_tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            shards.setdefault(row["parquet_file"], set()).add(row["id"])
    return shards


TRAIN_RATE = 24000  # LibriTTS-R's rate; Libriheavy's Opus lines (48 kHz) are brought down to it


def safe_name(uid: str) -> str:
    """A line id usable as a file name (Libriheavy's ids are paths)."""
    return uid.replace("/", "__")


def _write(wav_dir: str, uid: str, audio: bytes, text: str) -> None:
    import soundfile as sf

    samples, rate = sf.read(io.BytesIO(audio), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != TRAIN_RATE:
        import librosa

        samples, rate = librosa.resample(samples, orig_sr=rate, target_sr=TRAIN_RATE), TRAIN_RATE
    final = os.path.join(wav_dir, f"{uid}.wav")
    part = final + PART
    sf.write(part, samples, rate, format="WAV", subtype="PCM_16")
    with open(os.path.join(wav_dir, f"{uid}.txt"), "w") as fh:
        fh.write(text)
    os.replace(part, final)


def _done(wav_dir: str, uid: str) -> bool:
    return all(os.path.exists(os.path.join(wav_dir, f"{uid}{ext}")) for ext in (".wav", ".txt"))


def fetch(utterances_tsv: str, out_dir: str, dev_share: float = 0.02, read_shard: Optional[Callable] = None) -> tuple:
    import pyarrow.parquet as pq

    wav_dir = os.path.join(out_dir, "wav")
    cache = os.path.join(out_dir, "cache")
    os.makedirs(wav_dir, exist_ok=True)
    for name in os.listdir(wav_dir):
        if name.endswith(PART):
            os.remove(os.path.join(wav_dir, name))
    reader = read_shard or _hub_reader(cache)
    shards = _wanted(utterances_tsv)
    for shard, ids in sorted(shards.items()):
        missing = {uid for uid in ids if not _done(wav_dir, uid)}
        if not missing:
            continue
        path = reader(shard)
        f = pq.ParquetFile(path)
        for g in range(f.num_row_groups):
            for row in f.read_row_group(g, columns=["id", "audio", "text_normalized"]).to_pylist():
                if row["id"] in missing:
                    _write(wav_dir, row["id"], row["audio"]["bytes"], row["text_normalized"])
        if os.path.abspath(path).startswith(os.path.abspath(cache) + os.sep):
            os.remove(path)
        print(f"{shard}: {len(missing)} utterances", flush=True)

    every = max(1, round(1 / dev_share))
    ids = sorted(uid for s in shards.values() for uid in s if _done(wav_dir, uid))
    train_path, dev_path = os.path.join(out_dir, "train.jsonl"), os.path.join(out_dir, "dev.jsonl")
    with open(train_path, "w") as train, open(dev_path, "w") as dev:
        for i, uid in enumerate(ids):
            with open(os.path.join(wav_dir, f"{uid}.txt")) as fh:
                text = fh.read()
            line = {"id": uid, "audio_path": os.path.join(wav_dir, f"{uid}.wav"), "text": text, "language_id": LANGUAGE}
            (dev if i % every == 0 else train).write(json.dumps(line) + "\n")
    return train_path, dev_path


def _hub_opener(dataset: str) -> Callable:
    def open_file(name: str):
        from huggingface_hub import HfFileSystem

        return HfFileSystem().open(f"datasets/{dataset}/{name}", "rb")

    return open_file


def fetch_rows(rows_tsv: str, out_dir: str, open_file: Optional[Callable] = None, dataset: str = DATASET,
               text_column: str = "text_normalized") -> list:
    """Fetch the lines a selection with a row_group column lists, reading only those row groups (not whole shards).
    Each line is saved under its safe name (ids that are paths get "__" for "/"). Returns the names on disk."""
    import pyarrow.parquet as pq

    wav_dir = os.path.join(out_dir, "wav")
    os.makedirs(wav_dir, exist_ok=True)
    wanted = {}
    with open(rows_tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            wanted.setdefault(row["parquet_file"], {}).setdefault(int(row["row_group"]), set()).add(row["id"])
    opener = open_file or _hub_opener(dataset)
    for shard, groups in sorted(wanted.items()):
        missing = {g: {u for u in ids if not _done(wav_dir, safe_name(u))} for g, ids in groups.items()}
        missing = {g: ids for g, ids in missing.items() if ids}
        if not missing:
            continue
        with opener(shard) as fh:
            f = pq.ParquetFile(fh)
            for g, ids in sorted(missing.items()):
                for row in f.read_row_group(g, columns=["id", "audio", text_column]).to_pylist():
                    if row["id"] in ids:
                        _write(wav_dir, safe_name(row["id"]), row["audio"]["bytes"], row[text_column])
        print(f"{shard}: {sum(map(len, missing.values()))} lines", flush=True)
    names = {safe_name(u) for groups in wanted.values() for ids in groups.values() for u in ids}
    return sorted(n for n in names if _done(wav_dir, n))


def write_manifests(items: list, out_dir: str, dev_share: float = 0.02) -> tuple:
    """items: (id, wav path, times in train). Text comes from the .txt beside each wav. Every 1/dev_share-th id
    (sorted) goes to dev once; the rest to train, repeated as asked."""
    os.makedirs(out_dir, exist_ok=True)
    every = max(1, round(1 / dev_share))
    train_path, dev_path = os.path.join(out_dir, "train.jsonl"), os.path.join(out_dir, "dev.jsonl")
    with open(train_path, "w") as train, open(dev_path, "w") as dev:
        for i, (uid, wav, times) in enumerate(sorted(items)):
            with open(wav[:-len(".wav")] + ".txt") as fh:
                text = fh.read()
            # a repeat gets its own id: the token extractor keys its shards by id
            copies = 1 if i % every == 0 else times
            lines = "".join(json.dumps({"id": uid if k == 0 else f"{uid}-r{k}", "audio_path": wav, "text": text,
                                        "language_id": LANGUAGE}) + "\n" for k in range(copies))
            (dev if i % every == 0 else train).write(lines)
    return train_path, dev_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", default="balaur/selection/utterances.tsv")
    ap.add_argument("--out", default="/work/data")
    args = ap.parse_args()
    train, dev = fetch(args.selection, args.out)
    print(f"Manifests: {train}, {dev}")


if __name__ == "__main__":
    main()
