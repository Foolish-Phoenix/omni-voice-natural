"""Forced word alignment: wav2vec2-base-960h (English letters, trained on LibriSpeech, from Hugging Face)
with torchaudio's CTC forced_align.

Whisper's word times are off by a few tenths of a second, too coarse for small words, so
word edges come from forced alignment against the known text instead.
"""

import re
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
        audio = (audio - audio.mean()) / (audio.std() + 1e-7)
        with torch.inference_mode():
            logits = b["model"](audio.unsqueeze(0).to(b["device"])).logits
        emission = torch.log_softmax(logits.float(), dim=-1).cpu()
        letters = [[b["vocab"][ch] for ch in c.upper()] for _, c in pairs]
        targets = torch.tensor([[t for word in letters for t in word]], dtype=torch.int32)
        labels, scores = F.forced_align(emission, targets, blank=b["blank"])
        spans = F.merge_tokens(labels[0], scores[0].exp(), blank=b["blank"])
        if len(spans) != targets.size(1):
            return None
        seconds_per_frame = audio.size(0) / emission.size(1) / MODEL_RATE
        words, i = [], 0
        for (token, _), word in zip(pairs, letters):
            first, last = spans[i], spans[i + len(word) - 1]
            words.append(Word(token, first.start * seconds_per_frame, last.end * seconds_per_frame))
            i += len(word)
        return words
    except Exception:  # noqa: BLE001 – an utterance that cannot be aligned is skipped, never fatal
        return None
