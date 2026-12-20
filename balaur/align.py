"""Forced word alignment: wav2vec2-base-960h (English letters, trained on LibriSpeech, from Hugging Face)
with torchaudio's CTC forced_align.

Whisper's word times are off by a few tenths of a second, too coarse for small words, so
word edges come from forced alignment against the known text instead.
"""

import re
import warnings
from typing import Optional

import numpy as np

from balaur.prosody import Word

# Words are split on whitespace and dashes ("dogs—ran" is two words)
WORD_SPLIT = re.compile(r"[\s\u2014\u2013-]+")
# The model knows only a–z and the apostrophe
NOT_ALIGNABLE = re.compile(r"[^a-z']")

_bundle = {}


def _clean(token: str) -> str:
    return NOT_ALIGNABLE.sub("", token.lower()).strip("'")


def _tokens(text: str) -> list:
    """(original token, alignable word) pairs, tokens with nothing alignable left out."""
    pairs = [(t, _clean(t)) for t in WORD_SPLIT.split(text) if t]
    return [(t, c) for t, c in pairs if c]


def alignable_words(text: str) -> list:
    return [c for _, c in _tokens(text)]


ALIGN_MODEL = "facebook/wav2vec2-base-960h"
# CTC puts each letter on a spike about one frame (20 ms) wide, so word edges from the letters alone make every
# small word one or two frames long. Each word is widened to the sound around its letters: while a frame is louder
# than the utterance's loud frames minus QUIET_BELOW_LOUD_DB, never past halfway to the next word's letters.
LOUD_PERCENTILE = 90
QUIET_BELOW_LOUD_DB = 35.0
SILENCE_FLOOR_DB = -70.0
MODEL_RATE = 16000


def _load():
    if not _bundle:
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = Wav2Vec2Processor.from_pretrained(ALIGN_MODEL)
        _bundle.update(
            device=device,
            model=Wav2Vec2ForCTC.from_pretrained(ALIGN_MODEL).to(device).eval(),
            vocab=processor.tokenizer.get_vocab(),
            blank=processor.tokenizer.pad_token_id,
        )
    return _bundle


def word_edges(spans: list, frame_db: list, quiet_db: float) -> list:
    """Per word (first letter frame, end frame) → (start, end) frames widened to the sound around the letters."""
    edges = []
    n = len(frame_db)
    for i, (start, end) in enumerate(spans):
        left = 0 if i == 0 else (spans[i - 1][1] + start + 1) // 2
        right = n if i == len(spans) - 1 else (end + spans[i + 1][0] + 1) // 2
        while start > left and frame_db[start - 1] > quiet_db:
            start -= 1
        while end < right and frame_db[end] > quiet_db:
            end += 1
        edges.append((start, end))
    return edges


def _frame_db(audio, frames: int) -> list:
    import torch

    hop = audio.size(0) / frames
    bounds = [(int(i * hop), max(int((i + 1) * hop), int(i * hop) + 1)) for i in range(frames)]
    rms = [float(torch.sqrt(torch.mean(audio[a:b] ** 2) + 1e-12)) for a, b in bounds]
    return [20 * np.log10(max(r, 1e-6)) for r in rms]


def align(wav: np.ndarray, sample_rate: int, text: str) -> Optional[list]:
    """Word edges in seconds; each Word keeps its original token (with punctuation)."""
    pairs = _tokens(text)
    if not pairs:
        return None
    try:
        import torch
        import torchaudio.functional as F

        b = _load()
        audio = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        if audio.dim() > 1:
            audio = audio.mean(dim=-1)
        if sample_rate != MODEL_RATE:
            audio = F.resample(audio, sample_rate, MODEL_RATE)
        raw = audio
        audio = (audio - audio.mean()) / (audio.std() + 1e-7)
        with torch.inference_mode():
            logits = b["model"](audio.unsqueeze(0).to(b["device"])).logits
        emission = torch.log_softmax(logits.float(), dim=-1).cpu()
        letters = [[b["vocab"][ch] for ch in c.upper()] for _, c in pairs]
        targets = torch.tensor([[t for word in letters for t in word]], dtype=torch.int32)
        with warnings.catch_warnings():  # torchaudio 2.8 warns on every call that forced_align moves in 2.9
            warnings.simplefilter("ignore", UserWarning)
            labels, scores = F.forced_align(emission, targets, blank=b["blank"])
        spans = F.merge_tokens(labels[0], scores[0].exp(), blank=b["blank"])
        if len(spans) != targets.size(1):
            return None
        seconds_per_frame = audio.size(0) / emission.size(1) / MODEL_RATE
        letters_at, i = [], 0
        for word in letters:
            letters_at.append((spans[i].start, spans[i + len(word) - 1].end))
            i += len(word)
        frame_db = _frame_db(raw, emission.size(1))
        quiet_db = max(float(np.percentile(frame_db, LOUD_PERCENTILE)) - QUIET_BELOW_LOUD_DB, SILENCE_FLOOR_DB)
        words = [Word(token, a * seconds_per_frame, b * seconds_per_frame)
                 for (token, _), (a, b) in zip(pairs, word_edges(letters_at, frame_db, quiet_db))]
        return words
    except Exception:  # noqa: BLE001 – an utterance that cannot be aligned is skipped, never fatal
        return None
