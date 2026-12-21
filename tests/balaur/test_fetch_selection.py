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


def _shard_with_groups(path, groups):
    """A parquet file with one row group per list of ids."""
    writer = None
    for ids in groups:
        table = pa.table({
            "id": ids,
            "audio": [{"bytes": _flac(0.5), "path": f"{i}.wav"} for i in ids],
            "text_normalized": [f'"Hi," said {i}, "there."' for i in ids],
        })
        writer = writer or pq.ParquetWriter(path, table.schema)
        writer.write_table(table)
    writer.close()


def test_fetch_rows_reads_only_the_listed_row_groups(tmp_path):
    from balaur.fetch_selection import fetch_rows

    shard = tmp_path / "x.parquet"
    _shard_with_groups(shard, [["d1", "d2"], ["d3"], ["d4"]])
    tsv = tmp_path / "dialogue.tsv"
    tsv.write_text("id\tspeaker_id\tkind\tseconds\tparquet_file\trow_group\n"
                   "d1\t1\tsplit\t0.5\tdata/s/x.parquet\t0\nd4\t1\ttagged\t0.5\tdata/s/x.parquet\t2\n")
    opened = []

    def open_file(name):
        opened.append(name)
        return open(shard, "rb")

    ids = fetch_rows(str(tsv), str(tmp_path / "out"), open_file=open_file)
    assert sorted(ids) == ["d1", "d4"]
    assert opened == ["data/s/x.parquet"]
    assert (tmp_path / "out" / "wav" / "d4.txt").read_text() == '"Hi," said d4, "there."'
    assert not (tmp_path / "out" / "wav" / "d3.wav").exists()
    opened.clear()
    assert sorted(fetch_rows(str(tsv), str(tmp_path / "out"), open_file=open_file)) == ["d1", "d4"]
    assert opened == []


def test_write_manifests_mixes_sources_and_repeats(tmp_path):
    from balaur.fetch_selection import write_manifests

    items = []
    for i in range(6):
        wav = tmp_path / f"u{i}.wav"
        sf.write(wav, np.zeros(100, dtype=np.float32), RATE)
        (tmp_path / f"u{i}.txt").write_text(f"t{i}")
        items.append((f"u{i}", str(wav), 2 if i == 1 else 1))
    train, dev = write_manifests(items, str(tmp_path / "m"), dev_share=0.5)
    train_ids = [json.loads(l)["id"] for l in open(train)]
    dev_ids = [json.loads(l)["id"] for l in open(dev)]
    assert dev_ids == ["u0", "u2", "u4"]
    assert train_ids == ["u1", "u1-r1", "u3", "u5"]
    assert json.loads(open(dev).readline())["text"].startswith("t")


def test_fetch_rows_from_another_dataset_keeps_punctuated_text_and_makes_safe_file_names(tmp_path):
    from balaur.fetch_selection import fetch_rows

    shard = tmp_path / "m.parquet"
    uid = "medium/100/oz_librivox/oz_01_12"
    table = pa.table({"id": [uid, "medium/100/oz_librivox/oz_01_13"],
                      "audio": [{"bytes": _flac(0.5), "path": "a.opus"}, {"bytes": _flac(0.5), "path": "b.opus"}],
                      "text_original": ['"Why, so I am!" said the King.', "Then he left."]})
    pq.write_table(table, shard)
    tsv = tmp_path / "fantasy.tsv"
    tsv.write_text(f"id\tspeaker_id\tkind\tgroup\tseconds\tparquet_file\trow_group\n{uid}\t100\ttagged\tfantasy\t0.5\tdefault/medium/m.parquet\t0\n")
    opened = []

    def open_file(name):
        opened.append(name)
        return open(shard, "rb")

    ids = fetch_rows(str(tsv), str(tmp_path / "out"), open_file=open_file, text_column="text_original")
    assert ids == ["medium__100__oz_librivox__oz_01_12"]
    assert opened == ["default/medium/m.parquet"]
    wav = tmp_path / "out" / "wav"
    assert (wav / "medium__100__oz_librivox__oz_01_12.txt").read_text() == '"Why, so I am!" said the King.'
    assert sorted(p.name for p in wav.iterdir()) == ["medium__100__oz_librivox__oz_01_12.txt", "medium__100__oz_librivox__oz_01_12.wav"]
