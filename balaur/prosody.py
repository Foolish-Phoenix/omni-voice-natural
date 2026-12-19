"""How words are timed in narration: small-word share, phrase gaps and pace.

Used both to pick relaxed LibriTTS-R readers and to judge trained checkpoints, so the
two always measure the same thing.
"""

import re
from statistics import median
from typing import NamedTuple, Optional


class Word(NamedTuple):
    text: str
    start: float
    end: float


FUNCTION_WORDS = frozenset(
    "the a an of to as is in on and at for it that was with his her he she i you but or be by from had have "
    "not are were this my me we they them so if then than into would could there their been has do did just "
    "up out all no".split()
)

SECONDS_PER_MINUTE = 60.0
MIN_WORDS_FOR_PACE = 3
MIN_GROUP_WORDS = 2
MIN_GAPS = 2

# Runs of vowels ("eau" in "beautiful" is one), y counted as a vowel ("rhythm")
VOWEL_GROUP = re.compile(r"[aeiouy]+")
# A silent final e ("rose") but not "-le" ("table") or a word that is only "e"-sounds ("the")
SILENT_E = re.compile(r"[^aeiouy]e$")
NOT_LETTERS = re.compile(r"[^a-z']")
# Punctuation that closes a sentence or clause, possibly followed by closing quotes or brackets
SENTENCE_END = re.compile(r"[.!?;:]['\"”’)\]]*$")


def plain(word: str) -> str:
    return NOT_LETTERS.sub("", word.lower())


def syllables(word: str) -> int:
    w = plain(word).replace("'", "")
    count = len(VOWEL_GROUP.findall(w))
    if count > 1 and SILENT_E.search(w) and not w.endswith("le"):
        count -= 1
    return max(count, 1)


def _per_syllable(words: list) -> list:
    return [(w.end - w.start) / syllables(w.text) for w in words if w.end > w.start]


def small_word_share(words: list) -> Optional[float]:
    """Seconds per syllable of small words compared with the other words (lower = lighter)."""
    # one-letter words ("a", "I") are left out: their length says little and their share differs with the text
    small = _per_syllable([w for w in words if plain(w.text) in FUNCTION_WORDS and len(plain(w.text)) > 1])
    other = _per_syllable([w for w in words if plain(w.text) and plain(w.text) not in FUNCTION_WORDS])
    if len(small) < MIN_GROUP_WORDS or len(other) < MIN_GROUP_WORDS:
        return None
    return median(small) / median(other)


def phrase_gap(words: list, sentence_ends: set) -> Optional[float]:
    """Average silence between neighbouring words inside a sentence (most joins are 0 in connected speech)."""
    gaps = [max(0.0, words[i + 1].start - words[i].end) for i in range(len(words) - 1) if i not in sentence_ends]
    return sum(gaps) / len(gaps) if len(gaps) >= MIN_GAPS else None


def pace_wpm(words: list) -> Optional[float]:
    if len(words) < MIN_WORDS_FOR_PACE:
        return None
    span = words[-1].end - words[0].start
    return len(words) / span * SECONDS_PER_MINUTE if span > 0 else None


def sentence_ends(text: str) -> set:
    """Indexes of the words (split on whitespace) after which a sentence or clause ends."""
    return {i for i, w in enumerate(text.split()) if SENTENCE_END.search(w)}
