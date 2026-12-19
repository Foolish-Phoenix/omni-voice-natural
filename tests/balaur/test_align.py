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
