"""Round 2's training mix (Balaur fork)."""

import json

from balaur.round2 import mix


def _piece(folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.wav").write_bytes(b"RIFF")
    (folder / f"{stem}.txt").write_text(stem)


def test_mix_takes_all_three_sources_and_lyra_twice(tmp_path):
    _piece(tmp_path / "data" / "wav", "19_198_000001_000000")
    _piece(tmp_path / "data" / "wav", "lonely")  # a .wav with no text is skipped
    (tmp_path / "data" / "wav" / "lonely.txt").unlink()
    _piece(tmp_path / "dialogue" / "wav", "1034_121119_000012_000003")
    _piece(tmp_path / "expresso" / "wav", "ex01-ex02_default_001_c0_0_5")  # channel 0 = ex01
    _piece(tmp_path / "expresso" / "wav", "ex01-ex02_default_001_c1_0_5")  # channel 1 = ex02, Lyra's voice
    train, dev = mix(str(tmp_path / "data"), str(tmp_path / "dialogue"), str(tmp_path / "expresso"),
                     str(tmp_path / "out"), dev_share=0.0001)
    ids = [json.loads(line)["id"] for line in open(train)] + [json.loads(line)["id"] for line in open(dev)]
    assert sorted(ids) == sorted(["19_198_000001_000000", "1034_121119_000012_000003",
                                  "ex01-ex02_default_001_c0_0_5", "ex01-ex02_default_001_c1_0_5",
                                  "ex01-ex02_default_001_c1_0_5-r1"])
