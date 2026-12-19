"""Picking relaxed LibriTTS-R readers (Balaur fork)."""

from balaur.pick_readers import ReaderStats, gender_of, select_readers


def reader(sid, share=0.6, gap=0.1, wpm=160.0, pitch=200.0, hours=1.0, n=10):
    return ReaderStats(sid, share, gap, wpm, pitch, hours, n)


def test_drops_fast_and_slow():
    chosen = select_readers([reader("fast", wpm=200.0), reader("slow", wpm=120.0), reader("ok")], target_hours=10)
    assert chosen == ["ok"]


def test_drops_readers_measured_too_little():
    assert select_readers([reader("few", n=3), reader("ok")], target_hours=10) == ["ok"]


def test_prefers_light_small_words():
    chosen = select_readers([reader("heavy", share=0.9), reader("light", share=0.4), reader("mid", share=0.6)],
                            target_hours=0.5)
    assert chosen == ["light"]


def test_cap_limits_one_reader():
    stats = [reader(f"r{i:03}", share=0.5 + i / 1000, hours=10.0) for i in range(100)]
    assert len(select_readers(stats, target_hours=25.0)) == 50


def test_gender_balance():
    women = [reader(f"f{i:02}", share=0.4 + i / 1000, pitch=210.0) for i in range(60)]
    men = [reader(f"m{i:02}", share=0.7 + i / 1000, pitch=110.0) for i in range(60)]
    chosen = select_readers(women + men, target_hours=25.0)
    hours = {g: sum(0.5 for sid in chosen if sid.startswith(g)) for g in "fm"}
    assert sum(hours.values()) >= 25.0
    assert min(hours.values()) / sum(hours.values()) >= 0.4


def test_runs_out_gracefully():
    stats = [reader(f"r{i}") for i in range(5)]
    assert sorted(select_readers(stats, target_hours=25.0)) == [f"r{i}" for i in range(5)]


def test_gender_by_pitch():
    assert gender_of(110.0) == "m"
    assert gender_of(210.0) == "f"
