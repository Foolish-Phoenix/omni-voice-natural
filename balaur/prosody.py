"""How words are timed in narration: small-word share, phrase gaps and pace.

Used both to pick relaxed LibriTTS-R readers and to judge trained checkpoints, so the
two always measure the same thing.
"""

import math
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


# Pause evenness: the same kind of punctuation should get about the same pause.
# Colons, semicolons, dashes and list commas count as commas; . ! ? close a sentence.
COMMA_CLASS = re.compile(r"[,;:\u2014\u2013-]['\"\u201d\u2019)\]]*$")
STOP_CLASS = re.compile(r"[.!?]['\"\u201d\u2019)\]]*$")
# A quote that breaks off to be continued after a speech tag: '"Well,"' / '"No!"' / '"But\u2014"'
QUOTE_BREAK = re.compile(r"[,!?\u2014-][\"\u201d]$")
QUOTE_OPEN = re.compile(r"^[\"\u201c]")
MAX_TAG_WORDS = 8
# Words that end in a k, t or p sound: "book", "it", "make", "stop", "back"
FINAL_STOP = re.compile(r"(?:[ktp]|ck|[ktp]e)$")
BURST_BAND = (2500.0, 8000.0)
BURST_WINDOW_S = 0.06
FRAME_S = 0.01
DB_FLOOR = 1e-10
# A release this far under the word's level counts as none at all: how silent a swallowed stop is says nothing
NO_RELEASE_DB = -30.0


def _pause_after(words: list, i: int) -> float:
    return max(0.0, words[i + 1].start - words[i].end)


def pause_spread(words: list) -> Optional[float]:
    """Mean spread (standard deviation, seconds) of pauses after commas and after sentence ends."""
    from statistics import pstdev

    spreads = []
    for kind in (COMMA_CLASS, STOP_CLASS):
        pauses = [_pause_after(words, i) for i in range(len(words) - 1) if kind.search(words[i].text)]
        if len(pauses) >= MIN_GAPS:
            spreads.append(pstdev(pauses))
    return sum(spreads) / len(spreads) if spreads else None


def split_pause(words: list) -> Optional[float]:
    """Average pause around speech tags that split a quote ('"Well," said Matthew, "I suppose."')."""
    pauses = []
    for i in range(len(words) - 1):
        if not QUOTE_BREAK.search(words[i].text) or QUOTE_OPEN.search(words[i + 1].text):
            continue
        reopen = next((j for j in range(i + 1, min(len(words), i + 2 + MAX_TAG_WORDS))
                       if QUOTE_OPEN.search(words[j].text)), None)
        if reopen is not None:
            pauses += [_pause_after(words, i), _pause_after(words, reopen - 1)]
    return sum(pauses) / len(pauses) if pauses else None


def _db(x) -> float:
    import numpy as np

    return float(10 * np.log10(np.mean(np.square(x)) + DB_FLOOR))


def final_stop_bursts(wav, rate: int, words: list) -> list:
    """(word, dB) for each word ending in k/t/p: the loudest high-band frame around its end, relative
    to the word's median level. A crisp release is well above a swallowed one."""
    import numpy as np

    frame = int(FRAME_S * rate)
    out = []
    for w in words:
        if not FINAL_STOP.search(plain(w.text)):
            continue
        a, b = int(w.start * rate), int(w.end * rate)
        lo, hi = max(0, int((w.end - BURST_WINDOW_S) * rate)), min(len(wav), int((w.end + BURST_WINDOW_S) * rate))
        if b - a < frame * MIN_GAPS or hi - lo < frame:
            continue
        spec = np.fft.rfft(wav[lo:hi])
        freqs = np.fft.rfftfreq(hi - lo, 1 / rate)
        spec[(freqs < BURST_BAND[0]) | (freqs > BURST_BAND[1])] = 0
        band = np.fft.irfft(spec, hi - lo)
        peak = max(_db(band[k:k + frame]) for k in range(0, len(band) - frame + 1, frame))
        level = median(_db(wav[k:k + frame]) for k in range(a, b - frame + 1, frame))
        out.append((w.text, max(peak - level, NO_RELEASE_DB)))
    return out


def burst_spread(bursts: list) -> Optional[float]:
    """How unevenly final consonants are released (dB standard deviation; lower = steadier)."""
    from statistics import pstdev

    return pstdev([d for _, d in bursts]) if len(bursts) >= MIN_GAPS else None


# Pitch rise: how far the highest phrase sits above the reader's usual pitch, in semitones. A phrase ends at a pause
# of PHRASE_PAUSE_S or more, or at a full stop. Step 1500 of round 2 sang "I suppose I could take you home" about
# an octave above Lyra's usual ~230 Hz before dropping on "with me"; that is the jump this measures.
PHRASE_PAUSE_S = 0.15
SEMITONES_PER_OCTAVE = 12.0
REFERENCE_HZ = 100.0


def _semitones(hz: float) -> float:
    return SEMITONES_PER_OCTAVE * math.log2(hz / REFERENCE_HZ)


def _phrases(words: list) -> list:
    groups, current = [], []
    for i, w in enumerate(words):
        current.append(w)
        last = i == len(words) - 1
        if last or STOP_CLASS.search(w.text) or words[i + 1].start - w.end >= PHRASE_PAUSE_S:
            groups.append(current)
            current = []
    return groups


def pitch_rise(times: list, hz: list, words: list) -> Optional[float]:
    """times/hz: pitch frames (NaN when unvoiced). None without voiced frames inside the words."""
    voiced = [(t, _semitones(f)) for t, f in zip(times, hz) if not math.isnan(f) and f > 0]

    def inside(group: list) -> list:
        return [s for t, s in voiced if group[0].start <= t < group[-1].end]

    usual = inside(words) if words else []
    if not usual:
        return None
    levels = [median(v) for v in map(inside, _phrases(words)) if v]
    return max(0.0, max(levels) - median(usual))


# --------------------------------------------------------- phrases and quote tags (the fantasy round)

# A word ending in punctuation: a pause after it belongs to the punctuation, not to the phrase
ENDS_IN_PUNCTUATION = re.compile(r"[,.;:!?\u2014\u2013\-\"\u201d\u2019')\]]$")
# A word that opens a quote or a bracket
OPENS = re.compile(r"^[\"\u201c\u2018'(\[]")
# A quote closing after , ! ? or a dash: "Why, so I am!" | ‘What?’
QUOTE_CLOSES = re.compile(r"[,!?\u2014\-][\"\u201d\u2019']$")


def inphrase_gaps(words: list) -> list:
    """Every silence between two words of a phrase: no punctuation after the first, no quote opening the second."""
    return [_pause_after(words, i) for i in range(len(words) - 1)
            if not ENDS_IN_PUNCTUATION.search(words[i].text) and not OPENS.search(words[i + 1].text)]


def tag_pauses(words: list) -> list:
    """The pauses where a quote meets its speech tag: after the quote closes ("…am!" | said), and before a split quote
    opens again (said the King, | "but…")."""
    pauses = []
    for i in range(len(words) - 1):
        if QUOTE_CLOSES.search(words[i].text) and not OPENS.search(words[i + 1].text):
            pauses.append(_pause_after(words, i))
            reopen = next((j for j in range(i + 2, min(len(words), i + 2 + MAX_TAG_WORDS)) if OPENS.search(words[j].text)), None)
            if reopen is not None:
                pauses.append(_pause_after(words, reopen - 1))
    return pauses
