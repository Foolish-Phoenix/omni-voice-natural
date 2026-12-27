import numpy as np

from balaur import qwen_server as qs
from balaur import velvet_compare as vc

PAGE = ("Agatha shut the door.\n\n\u201cStay,\u201d she said softly. He did not move, and the room\nwent quiet.\r\n\r\n"
        "  \n\nThe end.")


def test_page_splits_into_paragraphs():
    assert vc.paragraphs(PAGE) == ["Agatha shut the door.",
                                   "\u201cStay,\u201d she said softly. He did not move, and the room went quiet.",
                                   "The end."]


def test_each_way_cuts_the_text_differently_and_reads_it():
    calls = []

    class Fake:
        def generate_voice_clone(self, text, language, voice_clone_prompt, **sampling):
            calls.append(list(text))
            # a reader's pace: 0.4 s a word
            waves = []
            for line in text:
                t = np.arange(int(qs.RATE * 0.4 * len(line.split()))) / qs.RATE
                waves.append(0.3 * np.sin(2 * np.pi * 200 * t))
            return waves, qs.RATE

    qs.state["model"] = Fake()
    qs.sample_measures[qs.NARRATOR] = {"pitch": 0.0, "spread": 0.0, "wpm": 1000.0, "loud": 0.0}
    page = vc.paragraphs(PAGE)
    whole = vc.read_way("2-lean", page, ["prompt"], qs.loudness(np.full(qs.RATE, 0.3)))
    assert calls == [["Aggatha shut the door."],
                     ["\u201cStay,\u201d she said softly. He did not move, and the room went quiet."], ["The end."]]
    # 4 + 13 + 2 words at 0.4 s, her endings and two paragraph pauses
    assert abs(len(whole) / qs.RATE - (19 * 0.4 + 2 * vc.PARAGRAPH_S)) < 0.8
    assert len(vc.plan("3-quotes", page[1])) == 2
    assert vc.plan("1-now", page[1]) == qs.units(page[1])
    qs.sample_measures.pop(qs.NARRATOR, None)
    qs.state["model"] = None


def test_the_built_in_page_has_what_a_page_needs():
    page = vc.paragraphs(vc.DEFAULT_PAGE)
    assert len(page) == 5
    text = " ".join(page)
    assert "\u201c" in text and "\u2026" in text and "?" in text and "Agatha" in text and "Close the door" in text
    assert "honey, two apples, and a candle" in text


def test_a_page_copied_from_a_pdf_is_split_into_its_paragraphs():
    # lines broken at the page width; a wrapped line that ends a sentence ("...my favorite.") stays in its paragraph
    pdf = (
        "Tonight, they weren\u2019t just absent of anguish, but also their armor and\n"
        "uniforms. Instead, they donned loose shirts and buckskin breeches. Still, I\n"
        "the kingdom. They were still armed to the teeth.\n"
        "As was I.\n"
        "Hidden beneath the folds of the cloak and the thin gown I wore underneath,\n"
        "wasn\u2019t the only weapon I\u2019d acquired or the deadliest, but it was my favorite.\n"
        "The handle was fashioned from the bones of a long-extinct wolven\u2014a\n"
        "creature that had been neither man nor beast but both\u2014and the blade made\n"
        "of bloodstone honed to fatal sharpness.\n"
        "\u201cAnd you know what that means,\u201d Airrick went on. \u201cThey must be\n"
        "near. An attack will\u2014\u201d\n"
        "\u201cNot sure this is the right conversation to be having,\u201d an older guard\n"
        "direction. \u201cYou\u2019re in the presence of a lady.\u201d\n"
        "A lady?\n")
    got = vc.paragraphs(pdf)
    assert [p[:16] for p in got] == ["Tonight, they we", "As was I.", "Hidden beneath t",
                                     "\u201cAnd you know wh", "\u201cNot sure this i", "A lady?"]
    assert "my favorite. The handle" in got[2]


def test_the_finished_copy_has_a_faint_decay_and_a_room_tone_under_its_silence():
    rate = 24000
    audio = np.zeros(rate, dtype=np.float32)
    audio[: rate // 2] = 0.3
    out = vc.finished(audio, rate)
    tail = out[rate // 2 + 10: rate // 2 + int(0.026 * rate) - 10]
    assert np.abs(tail).mean() > 0.005                       # the word trails off instead of stopping dead
    quiet = out[int(0.8 * rate):]
    rms = 20 * np.log10(np.sqrt(np.mean(quiet ** 2)))
    assert -75 < rms < -62                                    # a hush, not silence and not static


def test_two_pages_copied_from_a_pdf_with_a_blank_line_between_are_split_into_their_paragraphs():
    line = "word " * 15
    page = (f"{line}\n{line}\nShe left.\n\u201cWait,\u201d he said.\n{line}\nThe end.\n\n"
            f"{line}\n{line}\nAnd then.\nA new start here.")
    got = vc.paragraphs(page)
    assert len(got) == 4                     # the pages' break, and each short sentence end before a new one
    assert got[0].endswith("She left.") and got[1].startswith("\u201cWait") and got[1].endswith("The end.")
    assert got[2].endswith("And then.") and got[3] == "A new start here."


def test_her_original_sample_is_registered_for_the_reading_and_its_judge(tmp_path):
    import soundfile as sf

    class Fake:
        def create_voice_clone_prompt(self, ref_audio, ref_text):
            return ["prompt from " + ref_text]

    assert vc.original_voice(str(tmp_path)) is None
    sf.write(str(tmp_path / "voice.wav"), np.full(24000, 0.1, dtype=np.float32), 24000)
    (tmp_path / "voice.txt").write_text("Her own words.\n")
    qs.state["model"] = Fake()
    items, _ = vc.original_voice(str(tmp_path))
    assert items == ["prompt from Her own words."] and qs.samples[vc.ORIGINAL][1] == "Her own words."
    qs.voices.pop(vc.ORIGINAL), qs.samples.pop(vc.ORIGINAL)
    qs.state["model"] = None


def test_her_milder_designs_are_read_like_her_original():
    for way, (name, text) in vc.MILDER.items():
        assert way in vc.WAYS and way in vc.LEAN_WAYS
        assert vc.WARMTH[way] == vc.WARMTH["9-original-sample"]
        assert "sultry" not in text and "romance" not in text and name.startswith("velvet-")


def test_a_take_can_be_her_sample_for_the_page(tmp_path):
    import soundfile as sf

    class Model:
        def create_voice_clone_prompt(self, ref_audio, ref_text):
            return ("prompt", ref_text)

    qs.state["model"] = Model()
    sf.write(str(tmp_path / "f22-4.wav"), np.full(24000, 0.2, dtype=np.float32), 24000)
    (tmp_path / "f22-4.txt").write_text("She said it twice.\n")
    found = vc.sample_voice(str(tmp_path / "f22-4.wav"), str(tmp_path / "f22-4.txt"), "12-f22-4-sample")
    assert found[0] == ("prompt", "She said it twice.") and qs.samples["12-f22-4-sample"][1] == "She said it twice."
    assert vc.sample_voice(str(tmp_path / "none.wav"), str(tmp_path / "none.txt"), "x") is None


def test_the_10b_candidates_keep_its_tone_and_read_a_long_sentence():
    assert len(vc.LONG_LINE.split()) >= 40
    for name, (text, seed, line) in vc.DESIGNS.items():
        assert "faintest hint of allure" in text and line == vc.LONG_LINE and isinstance(seed, int)
    assert len({(t, s) for t, s, _ in vc.DESIGNS.values()}) == len(vc.DESIGNS)


def test_a_pure_drone_measures_buzzier_than_a_noisy_voice():
    rate = 24000
    t = np.arange(rate) / rate
    drone = (0.2 * np.sin(2 * np.pi * 170 * t)).astype(np.float32)
    noisy = drone + (0.15 * np.random.default_rng(3).standard_normal(rate)).astype(np.float32)
    assert vc.buzz(drone, rate) > vc.BUZZY_DB > vc.buzz(noisy, rate)
