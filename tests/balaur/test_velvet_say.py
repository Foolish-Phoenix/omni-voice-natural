from balaur import velvet_say as vs


def test_each_sense_tries_the_word_as_written_and_four_spellings_in_its_sentence():
    for template, spellings in vs.WORDS.values():
        assert spellings[0] == "close" and len(set(spellings)) == 5
    assert vs.sentence(vs.WORDS["shut"][0], "kloze").startswith("Kloze the door") and "and kloze the" in \
        vs.sentence(vs.WORDS["shut"][0], "kloze")
