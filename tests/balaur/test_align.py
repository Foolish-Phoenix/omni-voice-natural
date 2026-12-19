"""Forced word alignment (Balaur fork)."""

import io
import os

import numpy as np
import pytest

from balaur.align import align, alignable_words


def test_alignable_words():
    assert alignable_words("Mr. Smith's 3 dogs—ran!") == ["mr", "smith's", "dogs", "ran"]


def test_align_none_without_words():
    assert align(np.zeros(16000, dtype=np.float32), 16000, "123 —") is None


@pytest.mark.skipif(os.environ.get("BALAUR_ALIGN_TEST") != "1", reason="downloads the aligner and a LibriTTS-R shard")
def test_align_real():
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("mythicinfinity/libritts_r", "data/dev.clean/dev.clean-00000-of-00004.parquet",
                           repo_type="dataset")
    row = pq.ParquetFile(path).read_row_group(0, columns=["audio", "text_normalized"]).slice(0, 1).to_pylist()[0]
    wav, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    words = align(wav, rate, row["text_normalized"])
    assert words is not None
    assert len(words) == len(alignable_words(row["text_normalized"]))
    assert all(a.start < b.start for a, b in zip(words, words[1:]))
    assert all(w.end > w.start for w in words)


def test_word_edges_follow_the_sound():
    from balaur.align import word_edges

    quiet, loud = -60.0, -20.0
    frames = [quiet] * 30
    frames[8:16] = [loud] * 8      # first word sounds from frame 8 to 15
    frames[18:25] = [loud] * 7     # second word from 18 to 24
    # CTC puts each word's letters on single frames inside its sound
    assert word_edges([(10, 12), (20, 21)], frames, quiet_db=-45.0) == [(8, 16), (18, 25)]


def test_word_edges_meet_halfway_when_words_run_together():
    from balaur.align import word_edges

    frames = [-60.0] * 5 + [-20.0] * 20 + [-60.0] * 5
    assert word_edges([(8, 9), (20, 21)], frames, quiet_db=-45.0) == [(5, 15), (15, 25)]


def test_word_edges_never_shrink_below_the_letters():
    from balaur.align import word_edges

    assert word_edges([(3, 5)], [-60.0] * 10, quiet_db=-45.0) == [(3, 5)]


@pytest.mark.skipif(os.environ.get("BALAUR_ALIGN_TEST") != "1", reason="downloads the aligner and a LibriTTS-R shard")
def test_small_words_are_not_all_one_frame():
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("mythicinfinity/libritts_r", "data/dev.clean/dev.clean-00000-of-00004.parquet",
                           repo_type="dataset")
    rows = pq.ParquetFile(path).read_row_group(0, columns=["audio", "text_normalized"]).slice(0, 25).to_pylist()
    lengths = []
    for row in rows:
        wav, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        lengths += [w.end - w.start for w in align(wav, rate, row["text_normalized"]) or []
                    if w.text.lower().strip(".,;:!?\"'") in ("of", "as", "is", "the", "to", "and")]
    assert len(lengths) > 20
    assert sum(1 for x in lengths if x <= 0.045) / len(lengths) < 0.3
    assert len({round(x, 2) for x in lengths}) > 8
