"""Ranking checkpoints for Lyra (Balaur fork)."""

import os

from balaur.judge import Result, rank

BASE = Result("base", share=0.80, gap=0.10, wpm=158.0, wer=0.03, similarity=0.70)


def ckpt(name, **kw):
    values = dict(share=0.60, gap=0.08, wpm=160.0, wer=0.03, similarity=0.70)
    values.update(kw)
    return Result(name, **values)


def test_gates_out_fast():
    assert rank(BASE, [ckpt("fast", wpm=190.0, share=0.3)]) == []


def test_keeps_pace_close_to_base_outside_window():
    slow_base = BASE._replace(wpm=145.0)
    assert [r.name for r in rank(slow_base, [ckpt("near", wpm=148.0)])] == ["near"]


def test_gates_out_garbled():
    assert rank(BASE, [ckpt("garbled", wer=0.08, share=0.3)]) == []


def test_gates_out_voice_drift():
    assert rank(BASE, [ckpt("drift", similarity=0.64, share=0.3)]) == []


def test_orders_by_lighter_words():
    ranked = rank(BASE, [ckpt("mid", share=0.65), ckpt("light", share=0.55), ckpt("heavy", share=0.75)])
    assert [r.name for r in ranked] == ["light", "mid", "heavy"]


def test_gaps_count_too():
    ranked = rank(BASE, [ckpt("gappy", share=0.60, gap=0.12), ckpt("tight", share=0.60, gap=0.06)])
    assert [r.name for r in ranked] == ["tight", "gappy"]


def test_top_three():
    ranked = rank(BASE, [ckpt(f"c{i}", share=0.5 + i / 100) for i in range(6)])
    assert [r.name for r in ranked] == ["c0", "c1", "c2"]


def test_none_pass_returns_empty():
    assert rank(BASE, [ckpt("a", wer=0.2), ckpt("b", wpm=100.0)]) == []


def test_word_errors():
    from balaur.judge import word_errors

    assert word_errors("I heard the splashing of the water.", "I heard the splashing of water") == (1, 7)
    assert word_errors("Mr. Bennet replied", "mister bennet replied") == (1, 3)


def test_passages_skip_notes(tmp_path):
    from balaur.judge import passages

    f = tmp_path / "p.txt"
    f.write_text("# note\nFirst line\ncontinues.\n\n# another\nSecond.\n")
    assert passages([str(f), str(tmp_path / "missing.txt")]) == ["First line continues.", "Second."]


def test_shipped_passages_load():
    import os

    from balaur.judge import passages

    shipped = passages([os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "passages.txt")])
    assert len(shipped) == 8


def test_zero_base_gap_does_not_crash():
    base = BASE._replace(gap=0.0)
    assert [r.name for r in rank(base, [ckpt("a", gap=0.0, share=0.6), ckpt("b", gap=0.0, share=0.5)])] == ["b", "a"]


def test_finished_readings_are_not_read_again(tmp_path):
    from balaur.judge import needs_reading

    (tmp_path / "step-500").mkdir()
    for i in (1, 2):
        (tmp_path / "step-500" / f"{i}.wav").write_bytes(b"x")
    assert needs_reading(str(tmp_path), "step-500", 2) is False
    assert needs_reading(str(tmp_path), "step-500", 3) is True
    assert needs_reading(str(tmp_path), "step-1000", 2) is True


def test_reading_runs_without_gradients(monkeypatch):
    """The reference clip was decoded with gradients on and .numpy() refused it (first judge run)."""
    import torch

    from balaur import judge

    seen = []
    monkeypatch.setattr(judge, "_read_and_measure", lambda: seen.append(torch.is_inference_mode_enabled()))
    judge.main()
    assert seen == [True]


def test_whisper_gets_audio_not_a_path(tmp_path):
    """faster-whisper's own file reader breaks on the image's PyAV (metadata_errors); it gets samples instead."""
    import numpy as np
    import soundfile as sf

    from balaur.judge import _whisper_input

    path = str(tmp_path / "a.wav")
    sf.write(path, np.zeros(24000 * 2, dtype=np.float32), 24000)
    audio = _whisper_input(path)
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32 and audio.ndim == 1
    assert abs(len(audio) - 32000) <= 1


def test_even_pauses_and_steady_consonants_rank_higher():
    base = BASE._replace(pause_spread=0.20, burst_spread=6.0)
    ranked = rank(base, [ckpt("uneven", pause_spread=0.20, burst_spread=6.0),
                         ckpt("even", pause_spread=0.08, burst_spread=3.0)])
    assert [r.name for r in ranked] == ["even", "uneven"]


def test_round_one_results_still_load():
    old = {"name": "step-500", "share": 0.7, "gap": 0.03, "wpm": 182.0, "wer": 0.0, "similarity": 0.83}
    r = Result(**old)
    assert r.pause_spread is None and r.split_pause is None and r.burst_spread is None
    assert rank(BASE, [ckpt("new"), r._replace(wpm=160.0)])  # a missing measure does not crash the ranking


def test_report_shows_the_new_measures(tmp_path):
    from balaur.judge import _report

    base = BASE._replace(pause_spread=0.2, split_pause=0.31, burst_spread=6.0)
    top = [ckpt("step-500", pause_spread=0.1, split_pause=0.25, burst_spread=4.0)]
    _report(base, top, top, str(tmp_path / "report.md"))
    text = (tmp_path / "report.md").read_text()
    assert "pause spread" in text and "0.310" in text and "4.0" in text


def test_blends_are_judged_after_the_steps(tmp_path):
    from balaur.judge import _checkpoints

    for d in ("checkpoint-500", "checkpoint-1000", "blend-1000-1500", "blend-x"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "adapter_config.json").write_text("{}")
    assert [n for n, _ in _checkpoints(str(tmp_path))] == ["step-500", "step-1000", "blend-1000-1500"]


def test_weighted_blends_are_named_by_the_first_ones_share(tmp_path):
    from balaur.judge import _checkpoints

    for d in ("checkpoint-1500", "blend-1000-1500", "blend-1000-1500-25"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "adapter_config.json").write_text("{}")
    assert [n for n, _ in _checkpoints(str(tmp_path))] == ["step-1500", "blend-1000-1500", "blend-1000-1500-25"]


def test_blends_of_blends_are_judged_in_the_order_they_were_made(tmp_path):
    from balaur.judge import _checkpoints

    for n, d in enumerate(("blend-1250-b1000-1500-10-15", "blend-1000-1500-10", "blend-1000-1500-10.part")):
        (tmp_path / d).mkdir()
        (tmp_path / d / "adapter_config.json").write_text("{}")
        os.utime(tmp_path / d / "adapter_config.json", (1000 - n * 100, 1000 - n * 100))
    assert [n for n, _ in _checkpoints(str(tmp_path))] == ["blend-1000-1500-10", "blend-1250-b1000-1500-10-15"]


def test_guidance_test_reads_one_checkpoint_three_more_ways():
    from balaur.judge import GUIDANCE, SEED, variants

    got = variants("step-1500", "/r/checkpoint-1500", [1.0, 1.25])
    assert [(v.name, v.adapter, v.guidance) for v in got] == [
        ("step-1500-g1.0", "/r/checkpoint-1500", 1.0),
        ("step-1500-g1.25", "/r/checkpoint-1500", 1.25),
        ("step-1500-draw2", "/r/checkpoint-1500", GUIDANCE)]
    assert got[0].seed == SEED and got[2].seed != SEED


def test_report_shows_pitch_rise(tmp_path):
    from balaur.judge import _report

    base = BASE._replace(pitch_rise=4.0)
    _report(base, [ckpt("step-1500", pitch_rise=9.5)], [], str(tmp_path / "r.md"))
    text = (tmp_path / "r.md").read_text()
    assert "pitch rise" in text and "9.5" in text


def test_a_steadier_pitch_ranks_higher():
    base = BASE._replace(pitch_rise=6.0)
    ranked = rank(base, [ckpt("jumpy", pitch_rise=6.1), ckpt("steady", pitch_rise=3.0)])
    assert [r.name for r in ranked] == ["steady", "jumpy"]
