"""Narrator candidates: designed voices only (no real person), each in its own folder."""

from balaur import narrator


def test_candidates_are_sultry_women_in_fixed_folders(tmp_path):
    found = narrator.candidates(str(tmp_path))
    assert [name for name, _, _ in found] == ["sultry-honey", "sultry-smoky", "sultry-velvet"]
    assert all(folder == str(tmp_path / name) for name, folder, _ in found)
    assert all("woman" in text and "American" in text for _, _, text in found)


def test_descriptions_name_no_real_person():
    # A designed voice must come from a description alone: no narrator, actor or reader by name
    for text in narrator.CANDIDATES.values():
        assert not any(word in text.lower() for word in ("like ", "sounds like", "voice of"))
