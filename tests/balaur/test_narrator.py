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
    assert not any("breath" in text or "whisper" in text for text in narrator.CANDIDATES.values())
