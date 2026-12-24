from balaur import velvet_samples as vs


def test_passages_are_about_a_full_samples_length():
    assert set(vs.PASSAGES) == {"lantern", "hearth", "shore"}
    for text in vs.PASSAGES.values():
        words = len(text.split())
        assert 58 <= words <= 68          # about 22 s at her 165 wpm
    # lantern-2's own opening and ending kept, a quiet line of dialogue, a question
    assert vs.PASSAGES["lantern"].startswith("The lantern had nearly burned out.")
    assert "\u201cYou should sleep,\u201d he said softly." in vs.PASSAGES["hearth"]
    assert "?" in vs.PASSAGES["shore"]
