"""Narrator candidates: designed voices only (no real person), each in its own folder."""

from balaur import narrator


def test_candidates_are_sultry_women_in_fixed_folders(tmp_path):
    found = narrator.candidates(str(tmp_path))
    names = [name for name, _, _ in found]
    assert names == sorted(names) and len(names) == 8 and all(n.startswith("sultry-") for n in names)
    assert all(folder == str(tmp_path / name) for name, folder, _ in found)
    assert all("woman" in text for _, _, text in found)


def test_descriptions_name_no_real_person():
    # A designed voice must come from a description alone: no narrator, actor or reader by name
    for text in narrator.CANDIDATES.values():
        assert not any(word in text.lower() for word in ("sounds like", "voice of"))


def test_no_candidate_is_asked_to_be_breathy():
    # The user found the first round too breathy (2026-12-22)
    # (breaths only as quiet ones in a clean recording), and none at a slow pace
    for text in narrator.CANDIDATES.values():
        assert "breathy" not in text and "whisper" not in text and "barely audible breaths" in text
        assert "slow" not in text and "unhurried" not in text and "natural" in text


def test_quotes_and_narration_are_read_apart():
    # a short tag stays with its quote, so the quote is said the way the tag says
    assert narrator.pieces("She smiled. \u201cCome in,\u201d she said, \u201cquickly.\u201d") == \
        ["She smiled.", "\u201cCome in,\u201d she said, \u201cquickly.\u201d"]
    # and the same speaker going on after the tag is said the same way
    assert narrator.pieces('"Stay," he murmured. "Just until the rain stops."') == \
        ['"Stay," he murmured. "Just until the rain stops."']
    assert narrator.pieces('She leaned in and whispered: "Now."') == ['She leaned in and whispered: "Now."']
    # longer narration between quotes is read on its own, in the narrator's tone
    assert narrator.pieces('"Is it?" She stepped closer, close enough to feel the heat coming off him. "Yes."') == \
        ['"Is it?"', "She stepped closer, close enough to feel the heat coming off him.", '"Yes."']
    assert narrator.pieces("No quotes at all.") == ["No quotes at all."]


def test_candidates_read_the_romance_texts_with_dialogue():
    names = [name for name, _ in narrator.READINGS]
    assert names == ["romance-passage", "romance-scene"]
    scene = dict(narrator.READINGS)["romance-scene"]
    # the scene has quotes with narration between them, so the quote splitting is heard
    assert any(len(narrator.pieces(p)) > 1 for p in scene)
