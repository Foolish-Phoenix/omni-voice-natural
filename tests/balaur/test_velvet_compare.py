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
        def generate_voice_clone(self, text, language, voice_clone_prompt):
            calls.append(list(text))
            t = np.arange(qs.RATE) / qs.RATE
            return [0.3 * np.sin(2 * np.pi * 200 * t) for _ in text], qs.RATE

    qs.state["model"] = Fake()
    page = vc.paragraphs(PAGE)
    whole = vc.read_way("2-paragraphs", page, ["prompt"], qs.loudness(np.full(qs.RATE, 0.3)))
    assert calls == [["Aggatha shut the door."],
                     ["\u201cStay,\u201d she said softly. He did not move, and the room went quiet."], ["The end."]]
    # three one-second readings and two paragraph pauses
    assert abs(len(whole) / qs.RATE - (3 + 2 * vc.PARAGRAPH_S)) < 0.3
    assert len(vc.plan("3-quotes", page[1])) == 2
    assert vc.plan("1-now", page[1]) == qs.units(page[1])
    qs.state["model"] = None
