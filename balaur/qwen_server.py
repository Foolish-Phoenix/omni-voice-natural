"""Balaur's book reader on Qwen3-TTS (the PC's card, its own image balaur/qwen.Dockerfile): velvet reads the books.

It answers the requests the Balaur server sends to OmniVoice (RayBanClaude's omnivoice/server.py) on the same port,
so the server needs only BOOK_OMNIVOICE_MODEL=qwen-velvet in its .env:
  GET  /health            → {"status": "ready" | "loading" | "failed"}
  GET  /voices            → {"voices": [{"name": ...}], "count": n}   (503 while the model loads)
  POST /voices            multipart: voice_name, voice_file (WAV), ref_text – kept as a voice
  POST /v1/audio/speech   JSON: {"input": text, "voice": name, ...} → WAV (24 kHz, 16-bit)
  GET  /voicebank         → the voice bank's readers for a book's cast (each is the voice "bank-<id>")

Every request is read the way the user's listening chose (2026-12-23): Qwen's Base model copies the voice's sample
(velvet: designed by Qwen VoiceDesign – no real person, Apache-2.0 model, so sellable); quotes and the narration
around them are read as separate pieces, a short speech tag stays with its quote; each piece is checked (pace, a gap
over MAX_GAP_S, much louder than the voice's sample = shouted) and read again up to TAKES times – all pieces of a
request in one pass on the card, the ones at fault together again; pauses inside a
piece longer than MAX_PAUSE_S are shortened to it. The Balaur server then checks the words with Whisper itself.

The narrator's voice: the server asks for Lyra's voice name ("lyra-ov"); QWEN_STAND_IN maps it to QWEN_NARRATOR.
A voice is a folder /data/voices/<name>/ with voice.wav and voice.txt (its words); clips in extra/ (more of the same
voice, any words) steady it: their speaker embeddings are averaged with the sample's.

    uvicorn balaur.qwen_server:app --host 0.0.0.0 --port 4124
"""

import io
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import deque

import numpy as np

from balaur import listening, phrase_end
from balaur.narrator import pieces

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
LANGUAGE = "English"
LORA_LANGUAGE = "Auto"      # the LoRA was trained with no language tag (Qwen's fine-tuning layout)
RATE = 24000
DATA = os.environ.get("QWEN_DATA", "/data")
VOICES_DIR = os.path.join(DATA, "voices")
BANK_DIR = os.environ.get("QWEN_BANK", "/bank")
BANK_PREFIX = "bank-"
BANK_FIELDS = ("id", "gender", "describe", "notes")
MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "qwen-velvet")
NARRATOR = os.environ.get("QWEN_NARRATOR", "velvet")
# Voice names the Balaur server uses for its narrator (Lyra's) – read as NARRATOR
STAND_IN = {n.strip() for n in os.environ.get("QWEN_STAND_IN", "lyra-ov").split(",") if n.strip()}

TAKES = 3                 # readings of a piece at most, the cleanest kept
# Pieces read together in one pass on the card; 1 reads them one by one (QWEN_BATCH=1, if a joint pass sounds worse)
BATCH = max(1, int(os.environ.get("QWEN_BATCH", "8")))
MAX_PIECE_CHARS = 260     # a longer piece is split at sentence ends (Qwen drifts on very long ones)
MIN_WPM, MAX_WPM = 100, 240
MAX_GAP_S = 1.5           # a silence this long inside a piece: a stumble, read again
MAX_PAUSE_S = 0.5         # pauses longer than this are shortened to it (the user: too long at the start)
SHOUT_DB = 6.0            # louder than the voice's sample by this much: shouted, read again
PIECE_GAP_S = 0.12        # between a quote and its narration
SENTENCE_GAP_S = 0.3      # between two parts of a split piece
MAX_INPUT_CHARS = 3000
# How a request is read ("flow" and "flow-altered": see FLOW_SENTENCES). "lean" (default, 2026-12-23): like the test passages the user liked - each request in one go
# (only past LEAN_MAX_CHARS split at sentence ends), quotes left in their paragraph, one take unless it is plainly broken,
# only overlong pauses shortened. "pieces": the earlier way (quotes apart, sentences split, three takes, pauses capped).
MODE = os.environ.get("QWEN_MODE", "lean").strip().lower()
LEAN_MAX_CHARS = 700      # about 45 s; the server sends a paragraph (or up to its chunk size) at a time
LEAN_GAP_S = 0.35         # between two parts of an overlong request, at a sentence end
LEAN_TAKES = 3            # more readings only for a broken, rushed or flat take
# Judged against her own sample (the user, 2026-12-24: robotic and monotone where 2-lean rushed to 192-205 wpm against
# lantern-2's 168, went flat, or spaced its pauses evenly): a take more than LEAN_PACE_SHARE faster than the sample, or
# with less than LEAN_SPREAD_SHARE of its pitch movement, or with metronome-even pauses, is read again; the nearest wins
LEAN_PACE_SHARE = 1.10
LEAN_SPREAD_SHARE = 0.75
LEAN_EVEN_PAUSES_SD = 0.12   # pause lengths varying less than this (seconds) over LEAN_EVEN_MIN pauses: a metronome
LEAN_EVEN_MIN = 5
# A take breathier than her sample - its harmonics-to-noise ratio more than this many dB below the sample's - is read
# again (the user, 2026-12-28: velvet-10b-flow-42 got "really breathy" in places toward the end; it must stay as
# breathy as at the start). The breathy stretches measured 5.5 against her 6.5
LEAN_BREATH_DROP_DB = 0.7
LEAN_FLAT_SHARE = 1.3        # more flat long words a minute than this share of her sample's: read again
# The best take still rushed: slowed (pitch kept) to LEAN_PACE_TARGET of the sample's pace, by LEAN_SLOWEST at most
LEAN_PACE_TARGET = 1.05
LEAN_SLOWEST = 0.90
LEAN_MIN_WPM, LEAN_MAX_WPM = 70, 300   # plainly broken: far too slow (stalled) or far too fast (skipped words)
LEAN_MAX_GAP_S = 2.0      # a silence this long inside a reading: a stall
LEAN_MAX_PAUSE_S = 1.2    # only pauses longer than this are shortened
EDGE_END_S = 0.15         # silence kept after the last word, so she ends the way she ends
EDGE_FADE_IN_S, EDGE_FADE_OUT_S = 0.01, 0.03
# "flow" (the user's idea, 2026-12-23): two sentences at a time, each read with her sample plus the two sentences just
# read as context (so she carries on in the same tone instead of starting fresh); a running judge keeps each part's
# pitch, spread, pace and loudness within FLOW_Z standard deviations of the recent ones (a part outside is read again);
# pauses longer than her own recent ones are shortened. Her sample stays the anchor (its voice, always in the prompt).
FLOW_SENTENCES = 2        # sentences read at a time
FLOW_MAX_CHARS = 400      # ...at most
FLOW_HISTORY = 8          # recent parts the judge compares against
FLOW_MIN_HISTORY = 3      # the judge waits for this many
FLOW_Z = 2.0              # a measure this many standard deviations off the recent ones is a swing
FLOW_TAKES = 2
# "flow-altered" (the user, 2026-12-24): as flow, but the first part of a page (no context yet) is always read
# FLOW_FIRST_TAKES times: the take nearest her sample's measures is kept, and all of them start the judge (its
# baseline: their average)
FLOW_FIRST_TAKES = 2
FLOW_FLOORS = {"pitch": 0.7, "spread": 0.5, "wpm": 12.0, "loud": 1.5}  # smallest spread counted (semitones, wpm, dB)
FLOW_CONTEXT_GAP_S = 0.3  # silence between her sample and the context in the prompt
FLOW_PAUSE_SPREAD = 2.0   # a pause longer than her recent mean + this many standard deviations is shortened
FLOW_MIN_PAUSE_CAP_S = 0.5
FLOW_GAP_S = (0.3, 0.6)   # the gap between two parts: her recent sentence pauses, within these bounds
FLOW_RESET_S = 600        # a request this long after the last one starts afresh (another chapter or book)
# Every phrase that ends in a pause (and the reading's end) fades lightly over its last moment, so a word never ends
# abruptly ("teeth." at 0:18 of the comparison - the user, 2026-12-23)
PAUSE_FADE_S = 0.07       # how long the fade into a pause takes
PAUSE_FADE_FLOOR = 0.25   # the level it fades to at the pause's start (the pause itself is quiet already)
MAX_CLIP_BYTES = 10_000_000
MAX_REF_TEXT_CHARS = 600
MAX_BANK_TEXT = 200
HOP_S = 0.01
CUT_FADE_S = 0.01         # fade in after each cut of a pause
# A shortened pause keeps mostly its start (her voice trailing off) and fades that out slowly: she "abruptly stops
# instead of slowing to an end" at commas (the user, 2026-12-23)
KEEP_TAIL_SHARE = 0.7
TAIL_FADE_S = 0.12
# Voice names: lower-case letters, digits, dash and underscore – "velvet", "lyra-ov", "bank-f12"; not "Velvet", "../x", ""
VOICE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
BANK_ID = re.compile(r"^[mf]\d{2}$")   # "m07", "f12" – not "x7" or "../a"
# A sentence end and the space after it: "end. Next" → split before "Next"
# regex101: https://regex101.com/?regex=%28%3F%3C%3D%5B.%21%3F%E2%80%A6%5D%29%5Cs%2B%7C%28%3F%3C%3D%5B.%21%3F%E2%80%A6%5D%5B%E2%80%9D%22%27%29%5D%29%5Cs%2B&testString=He%20left.%20She%20stayed%21%E2%80%9D%20Then%20quiet.&flavor=python
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][”\"')])\s+")
WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*")

log = logging.getLogger("qwen-reader")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# --- pure helpers (tested without the model) ---------------------------------------------------------------------

def units(text: str, limit: int = MAX_PIECE_CHARS) -> list:
    """(piece, gap after it in seconds) for a request's text: quotes and narration apart (short tags kept with their
    quote), long pieces split at sentence ends; the last gap is 0."""
    out = []
    for piece in pieces(" ".join(text.split())):
        parts, current = [], ""
        for sentence in SENTENCE_END.split(piece):
            if current and len(current) + 1 + len(sentence) > limit:
                parts.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            parts.append(current)
        out += [(p, SENTENCE_GAP_S) for p in parts[:-1]] + [(parts[-1], PIECE_GAP_S)]
    return [(p, gap) for p, gap in out[:-1]] + [(out[-1][0], 0.0)] if out else []


def lean_units(text: str, limit: int = LEAN_MAX_CHARS) -> list:
    """(part, gap after it) for a request read lean: all of it in one go, or past `limit` split at sentence ends."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return [(text, 0.0)] if text else []
    parts, current = [], ""
    for sentence in SENTENCE_END.split(text):
        if current and len(current) + 1 + len(sentence) > limit:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return [(p, LEAN_GAP_S) for p in parts[:-1]] + [(parts[-1], 0.0)]


def soft_edges(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    """The reading without the silence at its edges, keeping EDGE_END_S after her last word, faded in and out."""
    db = frame_db(audio, rate)
    hop = int(rate * HOP_S)
    loud = np.flatnonzero(db > listening.QUIET_DB)
    if len(loud) == 0:
        return audio
    start = max(0, loud[0] * hop - int(rate * listening.MARGIN_S))
    end = min(len(audio), (loud[-1] + 1) * hop + int(rate * EDGE_END_S))
    out = np.array(audio[start:end], dtype=np.float32)
    n_in, n_out = min(int(rate * EDGE_FADE_IN_S), len(out) // 2), min(int(rate * EDGE_FADE_OUT_S), len(out) // 2)
    if n_in:
        out[:n_in] *= np.linspace(0, 1, n_in, endpoint=False)
    if n_out:
        out[-n_out:] *= np.linspace(1, 0, n_out, endpoint=False)
    return out


def frame_db(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    hop = int(rate * HOP_S)
    n = len(audio) // hop
    if n == 0:
        return np.zeros(0)
    return 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)


def loudness(audio: np.ndarray, rate: int = RATE) -> float:
    """Median level of the voiced frames (dB): how loud the voice speaks, pauses left out."""
    db = frame_db(audio, rate)
    if len(db) == 0:
        return -120.0
    voiced = db[db > np.percentile(db, 95) - 25]
    return float(np.median(voiced))


# A click in a pause (the user, 2026-12-24: a crackle in the pause after "favorite"): Qwen sometimes leaves a burst that
# jumps CLICK_JUMP_DB or more out of the silence in one CLICK_FRAME_S frame, spiky (peak over CLICK_CREST times its
# RMS), quieter than CLICK_LOUDEST_DB, and gone again within CLICK_GONE_S. A word that starts with a hard consonant
# jumps the same way but is followed by speech (louder than CLICK_SPEECH_DB) within CLICK_SPEECH_S, so it stays; so does
# a breath (no spike, a slow swell)
CLICK_FRAME_S = 0.01
CLICK_BEFORE_S = 0.05
CLICK_JUMP_DB = 15.0
CLICK_LOUDEST_DB = -35.0
CLICK_CREST = 4.0
CLICK_GONE_S = 0.04
CLICK_SPEECH_DB = -30.0
CLICK_SPEECH_S = 0.15
CLICK_EDGE_S = 0.003
# A crackle in a pause (the user: 1:11 of 7-lean-warmer, Qwen's lead-in before a paragraph's first word): a run of
# spiky frames quieter than CRACKLE_PAUSE_DB. Spiky: CRACKLE_WIN frames whose peaks average CRACKLE_CREST times their
# RMS - a breath swells smoothly (about 2.8), the crackle measured 4-5. Brought down to CRACKLE_FLOOR_DB
CRACKLE_PAUSE_DB = -45.0
CRACKLE_WIN = 5
CRACKLE_CREST = 3.6
CRACKLE_FLOOR_DB = -75.0


def quiet_clicks(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    """The audio with each click in a pause brought down to the silence around it."""
    hop = max(1, int(CLICK_FRAME_S * rate))
    n = len(audio) // hop
    if n < 3:
        return audio
    frames = audio[:n * hop].reshape(n, hop)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    crest = np.abs(frames).max(axis=1) / rms
    before = int(round(CLICK_BEFORE_S / CLICK_FRAME_S))
    gone = int(round(CLICK_GONE_S / CLICK_FRAME_S))
    speech = int(round(CLICK_SPEECH_S / CLICK_FRAME_S))
    out = audio.copy()
    edge = max(1, int(CLICK_EDGE_S * rate))
    i = before
    while i < n - 1:
        floor = float(np.median(db[i - before:i]))
        if (db[i] - floor >= CLICK_JUMP_DB and db[i] < CLICK_LOUDEST_DB and crest[i] >= CLICK_CREST
                and (db[i + 1:i + 1 + gone] < floor + 12).any() and not (db[i + 1:i + 1 + speech] > CLICK_SPEECH_DB).any()):
            end = i + 1
            while end < min(n, i + 1 + gone) and db[end] >= floor + 6:
                end += 1
            low = 10 ** ((floor - float(db[i:end].max())) / 20)
            start, stop = max(0, i * hop - edge), min(len(out), end * hop + edge)    # fades just outside the click
            gain = np.full(stop - start, low, dtype=np.float32)
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge))).astype(np.float32)
            head, tail = i * hop - start, stop - end * hop
            gain[:head] = 1 + (low - 1) * ramp[:head]
            gain[len(gain) - tail:] = 1 + (low - 1) * ramp[::-1][edge - tail:]
            out[start:stop] *= gain
            i = end
        else:
            i += 1
    return quiet_crackle(out, rate)


def quiet_crackle(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    """The audio with crackly stretches of its pauses brought down to a hush (breaths kept)."""
    hop = max(1, int(CLICK_FRAME_S * rate))
    n = len(audio) // hop
    if n < CRACKLE_WIN:
        return audio
    frames = audio[:n * hop].reshape(n, hop).astype(np.float64)
    rms = np.sqrt((frames ** 2).mean(axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    crest = np.abs(frames).max(axis=1) / rms
    spiky = np.zeros(n, dtype=bool)
    for i in range(n - CRACKLE_WIN + 1):
        win = slice(i, i + CRACKLE_WIN)
        quiet = db[win] < CRACKLE_PAUSE_DB
        loud_enough = db[win] > CRACKLE_FLOOR_DB
        if quiet.all() and loud_enough.any() and crest[win].mean() >= CRACKLE_CREST:
            spiky[win] = True
    if not spiky.any():
        return audio
    gain = np.ones(n * hop, dtype=np.float32)
    for i in np.flatnonzero(spiky):
        gain[i * hop:(i + 1) * hop] = min(1.0, 10 ** ((CRACKLE_FLOOR_DB - db[i]) / 20))
    edge = max(1, int(CLICK_EDGE_S * rate))
    smooth = np.convolve(gain, np.ones(edge, dtype=np.float32) / edge, mode="same")    # no step at the edges
    out = audio.copy()
    out[:n * hop] *= smooth
    return out


def cap_pauses(audio: np.ndarray, rate: int = RATE, longest: float = MAX_PAUSE_S) -> np.ndarray:
    """The audio with every inside pause longer than `longest` cut down to it (the middle of the pause goes)."""
    hop = int(rate * HOP_S)
    keep = int(rate * longest)
    fade, tail_fade = int(rate * CUT_FADE_S), int(rate * TAIL_FADE_S)
    out, last = [], 0
    for start, end in phrase_end.pauses(audio / (np.abs(audio).max() + 1e-9), rate):
        a, b = start * hop, end * hop
        if b - a > keep:
            tail = int(keep * KEEP_TAIL_SHARE)
            out.append(audio[last:a + tail].copy())
            last = b - (keep - tail)
    out.append(audio[last:].copy())
    # each cut dips to silence on both sides: a cut through a breath scratched (the user, 2026-12-23)
    for k, part in enumerate(out):
        n = min(fade, len(part) // 2)
        if n and k > 0:
            part[:n] *= np.linspace(0, 1, n, endpoint=False)
        m = min(tail_fade, len(part) // 2)
        if m and k < len(out) - 1:
            part[-m:] *= np.linspace(1, 0, m, endpoint=False)
    return np.concatenate(out)


def fault(text: str, audio: np.ndarray, voice_db: float, rate: int = RATE) -> float:
    """0 for a clean take; else how far it is off: pace out of range, a long gap, shouted."""
    seconds = len(audio) / rate
    if seconds <= 0:
        return 100.0
    words = len(WORD.findall(text))
    wpm = words / seconds * 60
    off = max(0.0, MIN_WPM - wpm, wpm - MAX_WPM) / 20 if words >= 4 else 0.0
    gaps = [(e - s) * HOP_S for s, e in phrase_end.pauses(audio / (np.abs(audio).max() + 1e-9), rate)]
    off += max(0.0, max(gaps, default=0.0) - MAX_GAP_S)
    off += max(0.0, loudness(audio, rate) - voice_db - SHOUT_DB) / 3
    return off


def fade_into_pauses(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    """The reading with each phrase's last PAUSE_FADE_S faded down to PAUSE_FADE_FLOOR where a pause (or the end)
    follows, and the pause's own start eased from there to its level: her words trail off instead of stopping."""
    if len(audio) == 0:
        return audio
    out = np.array(audio, dtype=np.float32)
    hop = int(rate * HOP_S)
    n = int(rate * PAUSE_FADE_S)
    db = frame_db(out, rate)
    loud = np.flatnonzero(db > listening.QUIET_DB)
    ends = [start * hop for start, _ in phrase_end.pauses(out / (np.abs(out).max() + 1e-9), rate)]
    if len(loud):
        ends.append(min(len(out), (loud[-1] + 1) * hop))
    curve = PAUSE_FADE_FLOOR + (1 - PAUSE_FADE_FLOOR) * 0.5 * (1 + np.cos(np.linspace(0, np.pi, n)))
    for end in ends:
        a = max(0, end - n)
        out[a:end] *= curve[n - (end - a):]
        b = min(len(out), end + n)
        out[end:b] *= np.linspace(PAUSE_FADE_FLOOR, 1, n)[:b - end] if b > end else 1
    return out


def lean_fault(text: str, audio: np.ndarray, voice_db: float, rate: int = RATE) -> float:
    """0 unless the take is plainly broken: stalled or rushed far past a reader's pace, a long silence, shouted."""
    seconds = len(audio) / rate
    if seconds <= 0:
        return 100.0
    words = len(WORD.findall(text))
    wpm = words / seconds * 60
    off = max(0.0, LEAN_MIN_WPM - wpm, wpm - LEAN_MAX_WPM) / 20 if words >= 6 else 0.0
    gaps = [(e - s) * HOP_S for s, e in phrase_end.pauses(audio / (np.abs(audio).max() + 1e-9), rate)]
    off += max(0.0, max(gaps, default=0.0) - LEAN_MAX_GAP_S)
    off += max(0.0, loudness(audio, rate) - voice_db - SHOUT_DB) / 3
    return off


def wav_bytes(audio: np.ndarray, rate: int = RATE) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


def bank_voices(bank_dir: str = BANK_DIR) -> list:
    """The bank's readers whose clip is there, with only what the cast needs."""
    try:
        with open(os.path.join(bank_dir, "voicebank.json"), encoding="utf-8-sig") as fh:   # PowerShell 5 writes a BOM
            voices = json.load(fh).get("voices", [])
    except (OSError, ValueError, AttributeError):
        return []
    found = []
    for v in voices if isinstance(voices, list) else []:
        vid = v.get("id") if isinstance(v, dict) else None
        if isinstance(vid, str) and BANK_ID.match(vid) and os.path.exists(os.path.join(bank_dir, "clips", f"{vid}.wav")):
            found.append({k: str(v.get(k, ""))[:MAX_BANK_TEXT] for k in BANK_FIELDS})
    return found


def bank_speaker(bank_dir: str = BANK_DIR) -> str:
    """The saved voice whose identity every bank voice keeps ("speaker" in voicebank.json: velvet doing the voices -
    the bank's clips give each character's manner, her speaker embedding who is speaking); "" for a bank of readers."""
    try:
        with open(os.path.join(bank_dir, "voicebank.json"), encoding="utf-8-sig") as fh:   # PowerShell 5 writes a BOM
            speaker = json.load(fh).get("speaker", "")
    except (OSError, ValueError, AttributeError):
        return ""
    return speaker if isinstance(speaker, str) and VOICE_NAME.match(speaker) else ""


def bank_own(cid: str, bank_dir: str = BANK_DIR) -> bool:
    """Whether the user picked this bank voice's own designed voice ("own": true) rather than velvet doing it."""
    try:
        with open(os.path.join(bank_dir, "voicebank.json"), encoding="utf-8-sig") as fh:   # PowerShell 5 writes a BOM
            voices = json.load(fh).get("voices", [])
    except (OSError, ValueError, AttributeError):
        return False
    return any(isinstance(v, dict) and v.get("id") == cid and v.get("own") is True for v in voices)


def voice_files(name: str) -> tuple:
    """(clip, its words, extra clips) of a voice, or None: a saved voice, or a bank reader (bank-<id>)."""
    if name.startswith(BANK_PREFIX) and BANK_ID.match(name[len(BANK_PREFIX):]):
        base = os.path.join(BANK_DIR, "clips", name[len(BANK_PREFIX):])
        clip, words, extra = base + ".wav", base + ".txt", []
    else:
        folder = os.path.join(VOICES_DIR, name)
        clip, words = os.path.join(folder, "voice.wav"), os.path.join(folder, "voice.txt")
        extra_dir = os.path.join(folder, "extra")
        extra = sorted(os.path.join(extra_dir, f) for f in os.listdir(extra_dir) if f.endswith(".wav")) \
            if os.path.isdir(extra_dir) else []
    if not (os.path.exists(clip) and os.path.exists(words)):
        return None
    with open(words, encoding="utf-8") as fh:
        return clip, fh.read().strip(), extra


def saved_voices() -> list:
    os.makedirs(VOICES_DIR, exist_ok=True)
    return sorted(n for n in os.listdir(VOICES_DIR) if VOICE_NAME.match(n) and voice_files(n))


def wanted(name: str) -> str:
    """The voice that reads a request for `name` (the narrator's stand-in names → the narrator)."""
    return NARRATOR if name in STAND_IN else name


# --- the model ---------------------------------------------------------------------------------------------------

state = {"model": None, "status": "loading", "lora": False}
# velvet's LoRA (balaur/velvet_train.py, installed by -Stage velvet-train-pick): her narration is read with it, from
# her speaker embedding alone as it was trained; every other voice (the cast) with it switched off
LORA_DIR = os.path.join(DATA, "velvet-lora")
lora_items: set = set()     # id() of the prompt items that read with the LoRA on
# id() of the prompt items whose readings go through listening.dehummed: a voice whose folder has a file named DEHUM
# (velvet-pick -Dehum writes it; the user, 2026-12-27)
dehum_items: set = set()
DEHUM = "dehum"
voices: dict = {}           # name → (prompt items, the sample's loudness)
gpu = threading.Lock()      # one reading at a time on the card


def load_model() -> None:
    try:
        import torch
        from qwen_tts import Qwen3TTSModel

        device = os.environ.get("QWEN_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        state["model"] = Qwen3TTSModel.from_pretrained(BASE, device_map=device, dtype=dtype)
        state["lora"] = load_lora(state["model"].model.talker)
        state["status"] = "ready"
        log.info("Qwen3-TTS ready on %s; the narrator is %s", device, NARRATOR)
    except Exception:  # noqa: BLE001 – logged here, clients only see "failed"
        log.exception("Qwen3-TTS failed to load")
        state["status"] = "failed"


def load_lora(talker, folder: str = LORA_DIR) -> bool:
    """velvet's LoRA put into the talker when one is installed; False (and the plain model) otherwise."""
    weights, meta_file = os.path.join(folder, "adapter.safetensors"), os.path.join(folder, "adapter.json")
    if not (os.path.exists(weights) and os.path.exists(meta_file)):
        return False
    try:
        from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
        from safetensors.torch import load_file

        with open(meta_file, encoding="utf-8") as fh:
            meta = json.load(fh)
        inject_adapter_in_model(LoraConfig(r=meta["rank"], lora_alpha=meta["alpha"], target_modules=meta["targets"],
                                           bias="none"), talker)
        set_peft_model_state_dict(talker, load_file(weights))
        talker.to(next(p for p in talker.parameters()).dtype)
        log.info("velvet's LoRA loaded from %s", folder)
        return True
    except Exception:  # noqa: BLE001 – the reader still reads, without it
        log.exception("velvet's LoRA could not be loaded - reading without it")
        return False


def use_lora(on: bool) -> None:
    """Switches the LoRA layers on or off (no-op without them)."""
    if not state.get("lora"):
        return
    for module in state["model"].model.talker.modules():
        if hasattr(module, "enable_adapters") and hasattr(module, "lora_A"):
            module.enable_adapters(on)


def voice(name: str):
    """(prompt items, sample loudness) of a voice, made once: the sample for the copy, its speaker embedding
    averaged with the extra clips' (Baseten's finding: one clip is a noisy estimate of a voice)."""
    if name in voices:
        return voices[name]
    found = voice_files(name)
    if not found:
        return None
    import soundfile as sf
    import torch

    clip, words, extra = found
    model = state["model"]
    if state.get("lora") and name == NARRATOR:
        # read as her LoRA was trained: from her speaker embedding alone, no recording to copy
        items = model.create_voice_clone_prompt(ref_audio=clip, x_vector_only_mode=True)
        lora_items.add(id(items))
    else:
        # her sample tapered at its ends: lantern-2 itself was cut off mid-breath with a click (the user, 2026-12-26),
        # and Qwen copies what it hears
        import soundfile as sf

        raw, raw_rate = sf.read(clip, dtype="float32")
        raw = raw if raw.ndim == 1 else raw.mean(axis=1)
        items = model.create_voice_clone_prompt(ref_audio=(listening.tapered(raw, raw_rate), raw_rate), ref_text=words)
    if os.path.exists(os.path.join(os.path.dirname(clip), DEHUM)):
        dehum_items.add(id(items))
        log.info("Voice %s: her low undertone turned down", name)
    if extra:
        more = model.create_voice_clone_prompt(ref_audio=extra, x_vector_only_mode=True)
        embeddings = torch.stack([items[0].ref_spk_embedding] + [m.ref_spk_embedding.to(items[0].ref_spk_embedding)
                                                                 for m in more])
        items[0].ref_spk_embedding = embeddings.mean(dim=0)
        log.info("Voice %s: speaker embedding averaged over %d clips", name, len(extra) + 1)
    speaker = bank_speaker() if name.startswith(BANK_PREFIX) and not bank_own(name[len(BANK_PREFIX):]) else ""
    if speaker and speaker != name and voice(speaker) is not None:
        items[0].ref_spk_embedding = voice(speaker)[0][0].ref_spk_embedding.to(items[0].ref_spk_embedding)
        log.info("Voice %s: read as %s doing the voice", name, speaker)
    audio, rate = sf.read(clip, dtype="float32")
    voices[name] = (items, loudness(audio if audio.ndim == 1 else audio.mean(axis=1), rate))
    return voices[name]


# Qwen's sampling settings for each reading (temperature: the model's default is 0.9; higher lets her vary more, the
# user heard sentence-final words such as "favorite" and "sharpness" said flat, and chose 1.2 over 1.05 - 7-lean-warmer,
# 2026-12-24). QWEN_TEMPERATURE sets another
TEMPERATURE = 1.2
SAMPLING = {"temperature": float(os.environ.get("QWEN_TEMPERATURE") or TEMPERATURE)}
# The cast's voices read steadier, at Qwen's own default: at 1.2 each quote came out a different person (the user,
# 2026-12-28, chapter 21 of Trailer Park Elves - "harsh and drastic changes to each character voice")
CAST_TEMPERATURE = 0.9


def liveliness(text: str, audio: np.ndarray, ref: dict, rate: int = RATE) -> float:
    """0 when a take moves like her sample; else how rushed, flat (overall or in its long words) or metronome-even."""
    m = measures(text, audio, rate)
    off = max(0.0, m["wpm"] / max(ref["wpm"], 1.0) - LEAN_PACE_SHARE) * 10
    if ref["spread"] >= 0.5:    # her sample's pitch was measured
        off += max(0.0, LEAN_SPREAD_SHARE - m["spread"] / ref["spread"]) * 5
    if ref.get("flat"):
        off += max(0.0, m["flat"] / ref["flat"] - LEAN_FLAT_SHARE) * 3
    if ref.get("breath"):
        off += max(0.0, ref["breath"] - LEAN_BREATH_DROP_DB - m["breath"]) * 3
    gaps = [(e - s) * HOP_S for s, e in phrase_end.pauses(audio / (np.abs(audio).max() + 1e-9), rate)]
    if len(gaps) >= LEAN_EVEN_MIN:
        off += max(0.0, LEAN_EVEN_PAUSES_SD - float(np.std(gaps))) * 10
    return off


def slowed(text: str, audio: np.ndarray, ref: dict, rate: int = RATE) -> np.ndarray:
    """A take still faster than LEAN_PACE_TARGET of her sample's pace, slowed to it (pitch kept), LEAN_SLOWEST at most."""
    seconds = len(audio) / rate
    wpm = len(WORD.findall(text)) / max(seconds, 1e-6) * 60
    tempo = max(LEAN_SLOWEST, ref["wpm"] * LEAN_PACE_TARGET / wpm) if wpm > 0 else 1.0
    if tempo >= 0.995:
        return audio
    return stretch(audio, rate, tempo)


def stretch(audio: np.ndarray, rate: int, tempo: float) -> np.ndarray:
    """The audio at `tempo` speed, pitch kept (ffmpeg's atempo); unchanged when ffmpeg fails."""
    raw = np.ascontiguousarray(audio, dtype=np.float32).tobytes()
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    try:
        out = subprocess.run(["ffmpeg", "-v", "error", *fmt, "-i", "pipe:0", "-af", f"atempo={tempo:.3f}", *fmt,
                              "pipe:1"], input=raw, capture_output=True, timeout=120, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        log.warning("Slowing a take failed - kept as read")
        return audio
    got = np.frombuffer(out, dtype=np.float32)
    return got.copy() if len(got) else audio


def read_pieces(texts: list, items: list, voice_db: float, lean: bool = False, ref: dict = None,
                sampling: dict = None) -> list:
    """Each piece read in one pass on the card together (much faster than one by one); the pieces at fault are read
    again together, up to TAKES passes; the cleanest take of each is kept, its long pauses shortened. `lean`: only
    plainly broken takes are read again (LEAN_TAKES), only overlong pauses shortened, her endings kept."""
    takes, judge = (LEAN_TAKES, lean_fault) if lean else (TAKES, fault)
    best = [None] * len(texts)
    faults = [None] * len(texts)
    todo = list(range(len(texts)))
    for take in range(takes):
        if not todo:
            break
        wavs, rate = [], RATE
        for start in range(0, len(todo), BATCH):
            batch = [texts[i] for i in todo[start:start + BATCH]]
            lora = id(items) in lora_items
            use_lora(lora)
            got, rate = state["model"].generate_voice_clone(text=batch, language=LORA_LANGUAGE if lora else LANGUAGE,
                                                            voice_clone_prompt=items * len(batch),
                                                            **(SAMPLING if sampling is None else sampling))
            wavs += list(got)
        again = []
        for i, wav in zip(todo, wavs):
            raw = np.asarray(wav, dtype=np.float32).squeeze()
            audio = fade_into_pauses(soft_edges(raw, rate) if lean else listening.trim(raw, rate), rate)
            off = judge(texts[i], audio, voice_db, rate)
            if lean and ref is not None:
                off += liveliness(texts[i], audio, ref, rate)
            if faults[i] is None or off < faults[i]:
                best[i], faults[i] = audio, off
            if off > 0:
                again.append(i)
        if again and take + 1 < takes:
            log.info("Pass %d: %d of %d pieces read again (%s)", take + 1, len(again), len(texts),
                     ", ".join(f"{texts[i][:24]!r} {faults[i]:.1f}" for i in again[:3]))
        todo = again
    if lean and ref is not None:
        best = [slowed(t, a, ref) for t, a in zip(texts, best)]
    best = [quiet_clicks(a) for a in best]
    if id(items) in dehum_items:
        best = [listening.dehummed(a, RATE) for a in best]
    return [cap_pauses(a, longest=LEAN_MAX_PAUSE_S) if lean else cap_pauses(a) for a in best]


# Words Qwen says wrong, spelled the way they sound (the user, 2026-12-23: "Agatha" and "close"). More can go in
# /data/say.json without a new build: {"Agatha": "Aggatha"} (whole words, case kept for the first letter).
# "confidante" came out with its final e said (the user, 2026-12-28); it sounds just like "confidant"
SAY = {"Agatha": "Aggatha", "confidante": "confidant", "confidantes": "confidants"}
SAY_FILE = os.path.join(DATA, "say.json")
# "close" the verb (shut) sounds "cloze"; the adjective (near) "cloase" (she said "clos", like "clause" - the user,
# 2026-12-23; "clohss" still did, "cloase" picked by ear from velvet-say, 2026-12-24):
# "close the door", "to close", "would close",
# but "close to her", "so close", "came close behind" (example: "Close the door")
CLOSE_VERB = re.compile(
    r"\b(?:(?<=\bto )|(?<=\bwill )|(?<=\bwould )|(?<=\bcould )|(?<=\bshould )|(?<=\bcan )|(?<=\bmust )"
    r"|(?<=\bmight )|(?<=\bdid )|(?<=\bdidn't )|(?<=\bdon't )|(?<=\bplease ))(close)\b(?! (?:to|by|enough)\b)"
    r"|\b(close)(?= (?:the|a|an|his|her|its|their|my|your|our|it|them|him|me|us|this|that|these|those|both|one's)\b)",
    re.IGNORECASE)

CLOSE_NEAR = re.compile(r"\bclose\b", re.IGNORECASE)  # what is left once the verb is "cloze" (example: "so close")


# A word cut off by a dash at a quote's end is said trailing off, not stressed like a name (the user, 2026-12-26:
# "An attack will—" said "Will" as if a name)
# e.g. 'An attack will—”' -> 'An attack will…”'
# regex101: https://regex101.com/?regex=%28%5Cw%29%5Cs%2A%5B%E2%80%94%E2%80%93%5D%2B%28%3F%3D%5B%E2%80%9D%22%5D%29&testString=An%20attack%20will%E2%80%94%E2%80%9D&flavor=python
CUT_OFF = re.compile(r'(\w)\s*[—–]+(?=[”"])')


def said(text: str) -> str:
    """The text with words Qwen says wrong respelled (SAY and /data/say.json), "close" the verb as "cloze" and the
    adjective as "cloase"."""
    words = dict(SAY)
    try:
        with open(SAY_FILE, encoding="utf-8") as fh:
            words.update({str(k): str(v) for k, v in json.load(fh).items()})
    except (OSError, ValueError, AttributeError):
        pass
    for word, sound in words.items():
        text = re.sub(rf"\b{re.escape(word)}\b", lambda m, s=sound: s[0].upper() + s[1:] if m.group(0)[0].isupper()
                      else s[0].lower() + s[1:], text, flags=re.IGNORECASE)

    def verb(m):
        word = m.group(1) or m.group(2)
        return word[:-2] + ("ZE" if word.isupper() else "ze")
    text = CLOSE_VERB.sub(verb, text)
    text = CUT_OFF.sub(r"\1…", text)
    return CLOSE_NEAR.sub(lambda m: "CLOASE" if m.group(0).isupper() else m.group(0)[0] + "loase", text)


class Flow:
    """What the flow reader remembers of one voice between requests: the last part read (context for the next), the
    judge's recent measures and her recent pauses."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.tail = None            # (audio, text) of the last part read
        self.before = None          # the tail before the last request (a repeated request reads from there)
        self.last_text = None
        self.history = deque(maxlen=FLOW_HISTORY)
        self.pauses = deque(maxlen=60)
        self.when = 0.0


flows: dict = {}             # voice name -> Flow
samples: dict = {}           # voice name -> (sample audio at RATE, its words)


def flow_units(text: str) -> list:
    """A request's text in parts of FLOW_SENTENCES sentences (FLOW_MAX_CHARS at most)."""
    parts, current, count = [], "", 0
    for sentence in SENTENCE_END.split(" ".join(text.split())):
        if not sentence:
            continue
        if current and (count >= FLOW_SENTENCES or len(current) + 1 + len(sentence) > FLOW_MAX_CHARS):
            parts.append(current)
            current, count = "", 0
        current = f"{current} {sentence}".strip()
        count += 1
    return parts + ([current] if current else [])


# A long word said flat (the user, 2026-12-24: "favorite" and "sharpness" with no inflection; longer words need more
# chance of it): a voiced stretch of FLAT_MIN_S or more whose pitch stays within FLAT_SPAN_ST, in FLAT_WIN_S windows.
# Her sample take has about 9 a minute, the robotic 2-lean takes 14-17
FLAT_WIN_S = 0.05
FLAT_MIN_S = 0.45
FLAT_SPAN_ST = 2.0
FLAT_JUMP_ST = 4.0      # a window this far from both neighbours is the pitch tracker slipping an octave: smoothed over


def flat_stretches(audio: np.ndarray, rate: int = RATE) -> int:
    """How many long voiced stretches keep a flat pitch."""
    f0 = phrase_end.pitch(audio / (np.abs(audio).max() + 1e-9), rate)
    st = 12 * np.log2(f0 / 100.0)
    win = max(1, int(round(FLAT_WIN_S / HOP_S)))
    m = []
    for i in range(0, len(st) - win + 1, win):
        v = st[i:i + win]
        v = v[np.isfinite(v)]
        m.append(float(np.median(v)) if len(v) * 2 > win else np.nan)
    m = np.array(m)
    for i in range(1, len(m) - 1):
        a, b = m[i - 1], m[i + 1]
        if np.isfinite(a) and np.isfinite(b) and (not np.isfinite(m[i]) or
                                                   (abs(m[i] - a) > FLAT_JUMP_ST and abs(m[i] - b) > FLAT_JUMP_ST)):
            m[i] = (a + b) / 2      # an octave slip, or one unvoiced window inside a word
    need = int(round(FLAT_MIN_S / FLAT_WIN_S))
    count, i = 0, 0
    while i < len(m):
        j = i
        while j < len(m) and np.isfinite(m[j]) and np.max(m[i:j + 1]) - np.min(m[i:j + 1]) < FLAT_SPAN_ST:
            j += 1
        if j - i >= need:
            count += 1
            i = j
        else:
            i += 1
    return count


def measures(text: str, audio: np.ndarray, rate: int = RATE) -> dict:
    """A part's median pitch and spread (semitones), pace (wpm), loudness (dB) and flat long words a minute."""
    f0 = phrase_end.pitch(audio / (np.abs(audio).max() + 1e-9), rate)
    st = 12 * np.log2(f0[np.isfinite(f0)] / 100.0)
    seconds = max(len(audio) / rate, 1e-6)
    return {"pitch": float(np.median(st)) if len(st) else 0.0, "spread": float(np.std(st)) if len(st) else 0.0,
            "wpm": len(WORD.findall(text)) / seconds * 60, "loud": loudness(audio, rate),
            "flat": flat_stretches(audio, rate) / seconds * 60, "breath": listening.harmonics_to_noise(audio, rate)}


def deviation(m: dict, history) -> float:
    """How far past FLOW_Z standard deviations a part's measures are from the recent ones (0: within)."""
    if len(history) < FLOW_MIN_HISTORY:
        return 0.0
    off = 0.0
    for key, floor in FLOW_FLOORS.items():
        values = np.array([h[key] for h in history])
        z = abs(m[key] - values.mean()) / max(values.std(), floor)
        off += max(0.0, z - FLOW_Z)
    return off


def distance(m: dict, ref: dict) -> float:
    """How far a part's measures are from `ref`'s, each in units of its FLOW_FLOORS."""
    return sum(abs(m[k] - ref[k]) / floor for k, floor in FLOW_FLOORS.items())


sample_measures: dict = {}   # voice name -> her sample's measures


def sample_measure(name: str) -> dict:
    if name not in sample_measures:
        audio, words = sample_of(name)
        sample_measures[name] = measures(words, audio)
    return sample_measures[name]


def sample_of(name: str) -> tuple:
    """(her sample at RATE, its words), loaded once."""
    if name not in samples:
        import soundfile as sf

        clip, words, _ = voice_files(name)
        audio, rate = sf.read(clip, dtype="float32")
        audio = audio if audio.ndim == 1 else audio.mean(axis=1)
        if rate != RATE:
            audio = np.interp(np.arange(0, len(audio), rate / RATE), np.arange(len(audio)), audio).astype(np.float32)
        samples[name] = (audio, words)
    return samples[name]


def flow_prompt(name: str, items: list, tail) -> list:
    """Her prompt with the last part read added as context (her sample first, its voice kept); hers alone at first."""
    if tail is None:
        return items
    sample, words = sample_of(name)
    audio, text = tail
    ref = np.concatenate([sample, np.zeros(int(RATE * FLOW_CONTEXT_GAP_S), dtype=np.float32), audio])
    prompt = state["model"].create_voice_clone_prompt(ref_audio=(ref, RATE), ref_text=f"{words} {text}")
    prompt[0].ref_spk_embedding = items[0].ref_spk_embedding
    return prompt


def read_flow(text: str, name: str, altered: bool = False) -> np.ndarray:
    """A request read the flow way (see FLOW_SENTENCES); remembers where it got to for the next request. `altered`:
    flow-altered (the first part read FLOW_FIRST_TAKES times)."""
    items, voice_db = voice(name)
    flow = flows.setdefault(name, Flow())
    now = time.time()
    if now - flow.when > FLOW_RESET_S:
        flow.reset()
    if text == flow.last_text:      # the server asks again (a word was missing): read from the same place
        flow.tail = flow.before
    flow.before, flow.last_text = flow.tail, text
    parts = []
    for chunk in flow_units(said(text)):
        prompt = flow_prompt(name, items, flow.tail)
        first = altered and flow.tail is None and not flow.history
        takes = []
        for take in range(FLOW_FIRST_TAKES if first else FLOW_TAKES):
            wavs, rate = state["model"].generate_voice_clone(text=[chunk], language=LANGUAGE, voice_clone_prompt=prompt)
            audio = fade_into_pauses(soft_edges(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate), rate)
            m = measures(chunk, audio, rate)
            off = lean_fault(chunk, audio, voice_db, rate) + deviation(m, flow.history)
            takes.append((off, audio, m))
            if off == 0 and not first:
                break
            if not first:
                log.info("Flow: %r read again (%.1f off)", chunk[:24], off)
        if first:
            # a broken take always loses; else the one nearest her sample; both start the judge
            ref = sample_measure(name)
            _, audio, m = min(takes, key=lambda t: (t[0] > 0, t[0], distance(t[2], ref)))
            flow.history.extend(t[2] for t in takes if t[2] is not m)
        else:
            _, audio, m = min(takes, key=lambda t: t[0])
        recent = np.array(flow.pauses)
        longest = LEAN_MAX_PAUSE_S if len(recent) < 10 else float(np.clip(
            recent.mean() + FLOW_PAUSE_SPREAD * recent.std(), FLOW_MIN_PAUSE_CAP_S, LEAN_MAX_PAUSE_S))
        audio = cap_pauses(audio, longest=longest)
        flow.pauses.extend((e - s) * HOP_S for s, e in phrase_end.pauses(audio / (np.abs(audio).max() + 1e-9), RATE))
        flow.history.append(m)
        flow.tail = (audio, chunk)
        if parts:
            gap = float(np.clip(np.median(recent), *FLOW_GAP_S)) if len(recent) else FLOW_GAP_S[0]
            parts.append(np.zeros(int(RATE * gap), dtype=np.float32))
        parts.append(audio)
    flow.when = time.time()
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def read(text: str, name: str) -> np.ndarray:
    if MODE in ("flow", "flow-altered"):
        return read_flow(text, name, altered=MODE == "flow-altered")
    items, voice_db = voice(name)
    lean = MODE != "pieces"
    plan = lean_units(said(text)) if lean else units(said(text))
    cast = name.startswith(BANK_PREFIX)
    audios = read_pieces([p for p, _ in plan], items, voice_db, lean=lean, ref=sample_measure(name) if lean else None,
                         sampling={**SAMPLING, "temperature": CAST_TEMPERATURE} if cast else None)
    parts = []
    for audio, (_, gap) in zip(audios, plan):
        parts.append(audio)
        if gap:
            parts.append(np.zeros(int(RATE * gap), dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


# --- the web side --------------------------------------------------------------------------------------------------

def make_app():
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import JSONResponse, Response
    from pydantic import BaseModel

    def error(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.on_event("startup")
    def start_loading() -> None:
        threading.Thread(target=load_model, daemon=True).start()

    @api.get("/health")
    def health():
        return {"status": state["status"]}

    @api.get("/voices")
    def list_voices():
        if state["status"] != "ready":
            return error(503, "The voice model is not ready yet")
        names = sorted(set(saved_voices()) | (STAND_IN if voice_files(NARRATOR) else set()))
        return {"voices": [{"name": n} for n in names], "count": len(names)}

    @api.get("/voicebank")
    def voicebank():
        return {"voices": bank_voices(), "speaker": bank_speaker()}

    @api.post("/voices")
    async def add_voice(voice_name: str = Form(...), voice_file: UploadFile = File(...), ref_text: str = Form("")):
        if not VOICE_NAME.match(voice_name) or voice_name.startswith(BANK_PREFIX):
            return error(400, "Invalid voice name")
        text = ref_text.strip()
        if not text or len(text) > MAX_REF_TEXT_CHARS:
            return error(400, "ref_text must say what the clip says")
        data = await voice_file.read(MAX_CLIP_BYTES + 1)
        if not data or len(data) > MAX_CLIP_BYTES:
            return error(400, "The clip is empty or too large")
        folder = os.path.join(VOICES_DIR, voice_name)
        os.makedirs(folder, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".wav", delete=False) as fh:
            fh.write(data)
        os.replace(fh.name, os.path.join(folder, "voice.wav"))
        with open(os.path.join(folder, "voice.txt"), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        voices.pop(voice_name, None)
        samples.pop(voice_name, None)
        sample_measures.pop(voice_name, None)
        flows.pop(voice_name, None)
        log.info("Voice %s saved%s", voice_name, f" (read as {NARRATOR})" if voice_name in STAND_IN else "")
        return {"name": voice_name}

    class Speech(BaseModel):
        input: str
        voice: str
        speed: float | None = None      # not used: Qwen reads at the voice's own pace
        guidance: float | None = None   # OmniVoice's settings, not used here
        denoise: bool | None = None

    @api.post("/v1/audio/speech")
    def speech(req: Speech):
        if state["status"] != "ready":
            return error(503, "The voice model is not ready yet")
        text = req.input.strip()
        if not text or len(text) > MAX_INPUT_CHARS:
            return error(400, "input must be 1–3000 characters")
        name = wanted(req.voice)
        if not VOICE_NAME.match(name) or not voice_files(name):
            return error(404, "Unknown voice")
        try:
            import torch

            with gpu, torch.inference_mode():
                audio = read(text, name)
        except Exception:  # noqa: BLE001
            log.exception("Reading failed")
            return error(500, "Generation failed")
        # "denoise" tells the Balaur server this reader is current; model= is what BOOK_OMNIVOICE_MODEL must say
        return Response(wav_bytes(audio), media_type="audio/wav",
                        headers={"X-Balaur-OmniVoice": f"denoise,model={MODEL_NAME}"})

    return api


try:
    app = make_app()
except ImportError:     # the tests run without the web parts
    app = None
