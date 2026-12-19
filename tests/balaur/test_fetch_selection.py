"""Fetching the chosen LibriTTS-R utterances into a training manifest (Balaur fork)."""

import io
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from balaur.fetch_selection import fetch

RATE = 24000


def _flac(seconds: float) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(RATE * seconds), dtype=np.float32), RATE, format="FLAC")
    return buf.getvalue()


@pytest.fixture
def selection(tmp_path):
    shards = {}
    for shard, ids in {"data/s/a.parquet": ["u1", "u2", "u3"], "data/s/b.parquet": ["u4", "u5"]}.items():
        path = tmp_path / "hub" / os.path.basename(shard)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table({
            "id": ids,
            "audio": [{"bytes": _flac(0.5), "path": f"{i}.wav"} for i in ids],
            "text_normalized": [f"Text of {i}." for i in ids],
        })
        pq.write_table(table, path)
        shards[shard] = str(path)
    tsv = tmp_path / "utterances.tsv"
    rows = ["id\tspeaker_id\tsplit\tparquet_file"] + [
        f"{i}\t1\ts\t{shard}" for shard, ids in [("data/s/a.parquet", ["u1", "u3"]), ("data/s/b.parquet", ["u4", "u5"])]
        for i in ids
    ]
    tsv.write_text("\n".join(rows) + "\n")
    reads = []

    def read_shard(name):
        reads.append(name)
        return shards[name]

    return tsv, tmp_path / "out", read_shard, reads


def _ids(path):
    return [json.loads(line)["id"] for line in open(path)]


def test_writes_manifest(selection):
    tsv, out, read_shard, _ = selection
    train, dev = fetch(str(tsv), str(out), dev_share=0.5, read_shard=read_shard)
    lines = [json.loads(line) for line in open(train)] + [json.loads(line) for line in open(dev)]
    assert sorted(line["id"] for line in lines) == ["u1", "u3", "u4", "u5"]
    first = next(line for line in lines if line["id"] == "u3")
    assert first["text"] == "Text of u3."
    assert first["language_id"] == "en"
    assert sf.info(first["audio_path"]).samplerate == RATE


def test_resume_skips_done(selection):
    tsv, out, read_shard, reads = selection
    fetch(str(tsv), str(out), read_shard=read_shard)
    reads.clear()
    fetch(str(tsv), str(out), read_shard=read_shard)
    assert reads == []


def test_part_file_not_in_manifest(selection):
    tsv, out, read_shard, _ = selection
    (out / "wav").mkdir(parents=True)
    (out / "wav" / "u4.wav.part").write_bytes(b"half")
    train, dev = fetch(str(tsv), str(out), read_shard=read_shard)
    assert not (out / "wav" / "u4.wav.part").exists()
    assert "u4" in _ids(train) + _ids(dev)
    assert all(not json.loads(line)["audio_path"].endswith(".part") for line in open(train))


def test_dev_split_stable(selection):
    tsv, out, read_shard, _ = selection
    _, dev1 = fetch(str(tsv), str(out), dev_share=0.5, read_shard=read_shard)
    first = _ids(dev1)
    _, dev2 = fetch(str(tsv), str(out), dev_share=0.5, read_shard=read_shard)
    assert _ids(dev2) == first == ["u1", "u4"]
