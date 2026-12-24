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
import tempfile
import threading

import numpy as np

from balaur import listening, phrase_end
from balaur.narrator import pieces

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
LANGUAGE = "English"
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
# How a request is read. "lean" (default, 2026-12-23): like the test passages the user liked - each request in one go
# (only past LEAN_MAX_CHARS split at sentence ends), quotes left in their paragraph, one take unless it is plainly broken,
# only overlong pauses shortened. "pieces": the earlier way (quotes apart, sentences split, three takes, pauses capped).
MODE = os.environ.get("QWEN_MODE", "lean").strip().lower()
LEAN_MAX_CHARS = 700      # about 45 s; the server sends a paragraph (or up to its chunk size) at a time
LEAN_GAP_S = 0.35         # between two parts of an overlong request, at a sentence end
LEAN_TAKES = 2            # a second reading only for a broken take
LEAN_MIN_WPM, LEAN_MAX_WPM = 70, 300   # plainly broken: far too slow (stalled) or far too fast (skipped words)
LEAN_MAX_GAP_S = 2.0      # a silence this long inside a reading: a stall
LEAN_MAX_PAUSE_S = 1.2    # only pauses longer than this are shortened
EDGE_END_S = 0.15         # silence kept after the last word, so she ends the way she ends
EDGE_FADE_IN_S, EDGE_FADE_OUT_S = 0.01, 0.03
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
        with open(os.path.join(bank_dir, "voicebank.json"), encoding="utf-8") as fh:
            voices = json.load(fh).get("voices", [])
    except (OSError, ValueError, AttributeError):
        return []
    found = []
    for v in voices if isinstance(voices, list) else []:
        vid = v.get("id") if isinstance(v, dict) else None
        if isinstance(vid, str) and BANK_ID.match(vid) and os.path.exists(os.path.join(bank_dir, "clips", f"{vid}.wav")):
            found.append({k: str(v.get(k, ""))[:MAX_BANK_TEXT] for k in BANK_FIELDS})
    return found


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

state = {"model": None, "status": "loading"}
voices: dict = {}           # name → (prompt items, the sample's loudness)
gpu = threading.Lock()      # one reading at a time on the card


def load_model() -> None:
    try:
        import torch
        from qwen_tts import Qwen3TTSModel

        device = os.environ.get("QWEN_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        state["model"] = Qwen3TTSModel.from_pretrained(BASE, device_map=device, dtype=dtype)
        state["status"] = "ready"
        log.info("Qwen3-TTS ready on %s; the narrator is %s", device, NARRATOR)
    except Exception:  # noqa: BLE001 – logged here, clients only see "failed"
        log.exception("Qwen3-TTS failed to load")
        state["status"] = "failed"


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
    items = model.create_voice_clone_prompt(ref_audio=clip, ref_text=words)
    if extra:
        more = model.create_voice_clone_prompt(ref_audio=extra, x_vector_only_mode=True)
        embeddings = torch.stack([items[0].ref_spk_embedding] + [m.ref_spk_embedding.to(items[0].ref_spk_embedding)
                                                                 for m in more])
        items[0].ref_spk_embedding = embeddings.mean(dim=0)
        log.info("Voice %s: speaker embedding averaged over %d clips", name, len(extra) + 1)
    audio, rate = sf.read(clip, dtype="float32")
    voices[name] = (items, loudness(audio if audio.ndim == 1 else audio.mean(axis=1), rate))
    return voices[name]


def read_pieces(texts: list, items: list, voice_db: float, lean: bool = False) -> list:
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
            got, rate = state["model"].generate_voice_clone(text=batch, language=LANGUAGE,
                                                            voice_clone_prompt=items * len(batch))
            wavs += list(got)
        again = []
        for i, wav in zip(todo, wavs):
            raw = np.asarray(wav, dtype=np.float32).squeeze()
            audio = fade_into_pauses(soft_edges(raw, rate) if lean else listening.trim(raw, rate), rate)
            off = judge(texts[i], audio, voice_db, rate)
            if faults[i] is None or off < faults[i]:
                best[i], faults[i] = audio, off
            if off > 0:
                again.append(i)
        if again and take + 1 < takes:
            log.info("Pass %d: %d of %d pieces read again (%s)", take + 1, len(again), len(texts),
                     ", ".join(f"{texts[i][:24]!r} {faults[i]:.1f}" for i in again[:3]))
        todo = again
    return [cap_pauses(a, longest=LEAN_MAX_PAUSE_S) if lean else cap_pauses(a) for a in best]


# Words Qwen says wrong, spelled the way they sound (the user, 2026-12-23: "Agatha" and "close"). More can go in
# /data/say.json without a new build: {"Agatha": "Aggatha"} (whole words, case kept for the first letter).
SAY = {"Agatha": "Aggatha"}
SAY_FILE = os.path.join(DATA, "say.json")
# "close" the verb (shut) sounds "cloze"; the adjective (near) "clohss" (she said "clos", like "clause" - the user,
# 2026-12-23): "close the door", "to close", "would close",
# but "close to her", "so close", "came close behind" (example: "Close the door")
CLOSE_VERB = re.compile(
    r"\b(?:(?<=\bto )|(?<=\bwill )|(?<=\bwould )|(?<=\bcould )|(?<=\bshould )|(?<=\bcan )|(?<=\bmust )"
    r"|(?<=\bmight )|(?<=\bdid )|(?<=\bdidn't )|(?<=\bdon't )|(?<=\bplease ))(close)\b(?! (?:to|by|enough)\b)"
    r"|\b(close)(?= (?:the|a|an|his|her|its|their|my|your|our|it|them|him|me|us|this|that|these|those|both|one's)\b)",
    re.IGNORECASE)

CLOSE_NEAR = re.compile(r"\bclose\b", re.IGNORECASE)  # what is left once the verb is "cloze" (example: "so close")


def said(text: str) -> str:
    """The text with words Qwen says wrong respelled (SAY and /data/say.json), "close" the verb as "cloze" and the
    adjective as "clohss"."""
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
    return CLOSE_NEAR.sub(lambda m: "CLOHSS" if m.group(0).isupper() else m.group(0)[0] + "lohss", text)


def read(text: str, name: str) -> np.ndarray:
    items, voice_db = voice(name)
    lean = MODE != "pieces"
    plan = lean_units(said(text)) if lean else units(said(text))
    audios = read_pieces([p for p, _ in plan], items, voice_db, lean=lean)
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
        return {"voices": bank_voices()}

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
