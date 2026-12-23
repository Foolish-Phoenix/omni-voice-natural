import numpy as np

from balaur import qwen_server as qs

RATE = qs.RATE


def tone(seconds, amp=0.3, hz=180):
    t = np.arange(int(RATE * seconds)) / RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_quotes_tags_and_long_pieces_become_units():
    got = qs.units('She smiled. "Stay," he murmured. "Just until the rain stops."')
    assert got == [("She smiled.", qs.PIECE_GAP_S), ('"Stay," he murmured. "Just until the rain stops."', 0.0)]
    long = " ".join(["This is one quite ordinary sentence of the story."] * 8)
    parts = qs.units(long, limit=120)
    assert len(parts) > 1 and all(len(p) <= 120 for p, _ in parts)
    assert [g for _, g in parts][:-1] == [qs.SENTENCE_GAP_S] * (len(parts) - 1) and parts[-1][1] == 0.0
    assert qs.units("   ") == []


def test_long_pauses_are_shortened_short_ones_kept():
    audio = np.concatenate([tone(1), np.zeros(int(RATE * 1.2), np.float32), tone(1),
                            np.zeros(int(RATE * 0.3), np.float32), tone(1)])
    out = qs.cap_pauses(audio)
    assert abs((len(audio) - len(out)) / RATE - (1.2 - qs.MAX_PAUSE_S)) < 0.05


def test_a_shouted_or_stumbling_take_is_at_fault():
    text = "one two three four five six seven eight nine ten eleven twelve"
    calm = tone(4)
    voice_db = qs.loudness(calm)
    assert qs.fault(text, calm, voice_db) == 0
    assert qs.fault(text, tone(4, amp=0.95), voice_db) > 0          # about 10 dB louder: shouted
    gap = np.concatenate([tone(2), np.zeros(int(RATE * 2.5), np.float32), tone(2)])
    assert qs.fault(text, gap, voice_db) > 0                         # a 2.5 s stumble
    assert qs.fault(text, tone(12), voice_db) > 0                    # 60 wpm: far too slow


def test_the_narrator_stands_in_for_lyra():
    assert qs.wanted("lyra-ov") == qs.NARRATOR
    assert qs.wanted("bank-f12") == "bank-f12"


def test_pieces_are_read_together_and_only_faulty_ones_again():
    calls = []

    class Fake:
        def generate_voice_clone(self, text, language, voice_clone_prompt):
            calls.append(list(text))
            # the second piece is shouted the first time only
            loud = [0.95 if (t == "two" and len(calls) == 1) else 0.3 for t in text]
            return [tone(2, amp=a) for a in loud], RATE

    qs.state["model"] = Fake()
    out = qs.read_pieces(["one", "two", "three"], ["prompt"], qs.loudness(tone(2)))
    assert calls == [["one", "two", "three"], ["two"]]
    assert len(out) == 3
    qs.state["model"] = None


def test_one_by_one_when_asked():
    calls = []

    class Fake:
        def generate_voice_clone(self, text, language, voice_clone_prompt):
            calls.append(list(text))
            return [tone(2) for _ in text], RATE

    qs.state["model"], before = Fake(), qs.BATCH
    qs.BATCH = 1
    qs.read_pieces(["one", "two", "three"], ["prompt"], qs.loudness(tone(2)))
    assert calls == [["one"], ["two"], ["three"]]
    qs.BATCH, qs.state["model"] = before, None


def test_words_she_says_wrong_are_respelled():
    assert qs.said("Agatha smiled at agatha's cat.") == "Aggatha smiled at aggatha's cat."
    assert qs.said("Close the door, then she would close it again.") == "Cloze the door, then she would cloze it again."
    assert qs.said("She was so close to him, close enough, and came close behind.") == \
        "She was so clohss to him, clohss enough, and came clohss behind."
    assert qs.said("He tried to close the gap.") == "He tried to cloze the gap."
    assert qs.said("He stood close by. Close, now.") == "He stood clohss by. Clohss, now."


def test_a_shortened_pause_dips_to_silence_at_its_cut():
    rate = qs.RATE
    t = np.arange(int(rate * 3)) / rate
    voice = (t < 0.75) | (t > 2.25)
    audio = np.where(voice, 0.5 * np.sin(2 * np.pi * 220 * t), 0.002 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)
    out = qs.cap_pauses(audio, rate, 0.3)
    assert len(out) < len(audio) - rate
    quiet = out[int(0.8 * rate):int(0.95 * rate)]
    assert np.abs(np.diff(quiet)).max() < 0.004
