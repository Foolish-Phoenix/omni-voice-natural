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


def _write(wav_dir: str, uid: str, audio: bytes, text: str) -> None:
    import soundfile as sf

    samples, rate = sf.read(io.BytesIO(audio), dtype="float32")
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", default="balaur/selection/utterances.tsv")
    ap.add_argument("--out", default="/work/data")
    args = ap.parse_args()
    train, dev = fetch(args.selection, args.out)
    print(f"Manifests: {train}, {dev}")


if __name__ == "__main__":
    main()
