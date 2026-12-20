"""Round 3's mix: lines kept by measured pitch rise (Balaur fork)."""

import os

from balaur.round3 import DIALOGUE_MAX, NARRATION_MAX, pick, rises


def _lines(root, kind, n):
    wav = root / kind / "wav"
    wav.mkdir(parents=True)
    for i in range(n):
        (wav / f"{kind}{i}.wav").write_bytes(b"x")
        (wav / f"{kind}{i}.txt").write_text(f"line {i}")
    return str(root / kind)


def test_pick_keeps_moderate_dialogue_and_calm_narration():
    rows = {"d-calm": ("dialogue", 0.5), "d-lift": ("dialogue", 4.9), "d-jump": ("dialogue", 9.4),
            "n-calm": ("narration", 3.9), "n-jump": ("narration", 6.0), "d-none": ("dialogue", None)}
    assert sorted(pick(rows)) == ["d-calm", "d-lift", "n-calm"]
    assert DIALOGUE_MAX == 5.0 and NARRATION_MAX == 4.0


def test_rises_are_measured_once_and_kept(tmp_path):
    dialogue = _lines(tmp_path, "dialogue", 3)
    narration = _lines(tmp_path, "narration", 5)
    cache = str(tmp_path / "pitch.tsv")
    calls = []

    def fake(path, text):
        calls.append(path)
        return 7.0 if path.endswith("dialogue1.wav") else 1.0

    first = rises(dialogue, narration, cache, narration_lines=2, measure_line=fake)
    assert len(calls) == 5 and len(first) == 5          # 3 dialogue + a sample of 2 narration lines
    assert first["dialogue1"] == ("dialogue", 7.0)
    again = rises(dialogue, narration, cache, narration_lines=2, measure_line=fake)
    assert again == first and len(calls) == 5           # nothing measured twice, the same sample


def test_a_stopped_measuring_run_keeps_what_it_measured(tmp_path):
    dialogue = _lines(tmp_path, "dialogue", 4)
    cache = str(tmp_path / "pitch.tsv")

    def breaks(path, text):
        if path.endswith("dialogue2.wav"):
            raise RuntimeError("stopped")
        return 1.0

    try:
        rises(dialogue, str(tmp_path / "none"), cache, measure_line=breaks)
    except RuntimeError:
        pass
    calls = []
    rows = rises(dialogue, str(tmp_path / "none"), cache, measure_line=lambda p, t: calls.append(p) or 2.0)
    assert len(rows) == 4 and len(calls) == 2           # dialogue0 and dialogue1 were kept
