"""A real book page read by velvet three ways, to pick by ear how she should read the books (the user, 2026-12-23: the
chapters sound much worse than the passages she read in one go the day before).

    python -m balaur.velvet_compare --text /work/compare-page.txt --out /work/velvet-compare

The page is a text file the user pastes from a book (paragraphs apart by a blank line; never committed); without one,
DEFAULT_PAGE (written for this) is read. The voice is
the reader's own (/data/voices/velvet with its extra/ clips, /data/say.json), so each way differs only in how the text
is cut up:

  1-now.wav          as the reader did it until 2026-12-23 (QWEN_MODE=pieces): quotes apart from narration, long stretches split at sentence ends,
                     up to TAKES takes of each piece (the cleanest by pace, gaps and loudness), pauses capped
  2-lean.wav         the lean reader (the reader's default since 2026-12-23): each paragraph in one go, quotes and
                     all, like the passages of the day before; a second take only for a plainly broken one, only
                     pauses over LEAN_MAX_PAUSE_S shortened, her endings kept
  3-quotes.wav       each paragraph with only its quotes apart (short tags kept with them), one take, nothing cut
  4-flow.wav         the flow reader (QWEN_MODE=flow): two sentences at a time, each with the two before it as context,
                     a running judge against swings in pitch, pace and loudness, pauses kept to her own recent ones

  5-flow-altered.wav as flow, but the first two sentences read twice: the take nearest her sample kept, both
                     starting the judge (QWEN_MODE=flow-altered)

A way whose file is already there is not read again (delete the file to have it read anew); the summary covers all.
  summary.txt        length, pace, the longest pause and the phrase-end fall of each

Paragraphs are joined with PARAGRAPH_S of silence, as the server does. The server's own trims (Whisper's word times)
are not applied here.
"""

import argparse
import os
import re

import numpy as np

from balaur import listening, phrase_end
from balaur import qwen_server as qs
from balaur.narrator import pieces

# Read when the user has pasted no page (written for this, no one else's text): narration, dialogue with tags, a list,
# a trailing-off, a question, and the words she said wrong (Agatha, close)
DEFAULT_PAGE = """Agatha found the letter on the kitchen table, tucked beneath a jar of honey, two apples, and a candle that had
burned down to nothing. She read it once, slowly, and then again.

\u201cYou\u2019re up early,\u201d Marcus said from the doorway. He was still in his coat, and snow had gathered on his
shoulders. \u201cCouldn\u2019t sleep either?\u201d

She didn\u2019t answer at first. She folded the letter along its creases and held it close to her chest. \u201cIt\u2019s
from my sister,\u201d she said at last. \u201cShe\u2019s coming home. After all this time\u2026 she\u2019s finally
coming home.\u201d

Marcus crossed the room and sat beside her. For a long moment neither of them spoke. Outside, the wind pushed against the
shutters, and somewhere down the lane a dog barked twice and then went quiet.

\u201cThen we\u2019d better get the house ready,\u201d he said, and smiled. \u201cClose the door behind you, would you? The
cold gets in everywhere.\u201d"""
PARAGRAPH_S = 0.5   # the server's pause between paragraphs (BOOK_PARAGRAPH_PAUSE_S)
SEED = 2468
WAYS = ("1-now", "2-lean", "3-quotes", "4-flow", "5-flow-altered", "6-lean-warm", "7-lean-warmer", "8-velvet-now",
        "9-original-sample", "10-mellow-sample", "11-warm-sample", "10b-faint-allure-sample", "10c-storyteller-sample")
# The lean reader with Qwen's sampling warmer than its default 0.9, so sentence-final words vary more
WARMTH = {"6-lean-warm": 1.05, "7-lean-warmer": 1.2, "8-velvet-now": 1.2, "9-original-sample": 1.2,
          "10-mellow-sample": 1.2, "11-warm-sample": 1.2, "10b-faint-allure-sample": 1.2,
          "10c-storyteller-sample": 1.2}
# 8-velvet-now: the reader as installed on 2026-12-24 (lean at 1.2, flat long words read again, clicks and crackle
# hushed) on the page as it is now (the user added a second page), finished like the books
LEAN_WAYS = ("2-lean", "6-lean-warm", "7-lean-warmer", "8-velvet-now", "9-original-sample", "10-mellow-sample",
             "11-warm-sample", "10b-faint-allure-sample", "10c-storyteller-sample")
# 9-original-sample: as 8, but copied from her original design sample (narrators/sultry-velvet), the one the passages
# the user liked were read from (the user, 2026-12-24: 8 still robotic; lantern-2 is a copy of her)
ORIGINAL = "velvet-original"
# The readings from other samples (MILDER and the --sample takes) go in a folder of their own (the user, 2026-12-26)
SAMPLES_DIR = "samples"
# 10 and 11: as 9, from her design turned down (the user, 2026-12-26: 9 is good, "a tad too sexy, sultry turned up a
# bit high"): the same seed and line, her description with less allure - 10 a notch down, 11 plain warm. Each is
# designed once into narrators/<name> (her original's folder's neighbour) and kept
MILDER = {
    "10-mellow-sample": ("velvet-mellow",
                         "A woman in her thirties with a low, velvety, warm voice and a neutral American accent, "
                         "reading a novel aloud at a natural audiobook pace with a quiet hint of allure; a full, rich, "
                         "resonant tone, clear and smooth, a clean studio recording with soft, barely audible breaths "
                         "between phrases, never theatrical."),
    "11-warm-sample": ("velvet-warm",
                       "A woman in her thirties with a low, velvety, warm voice and a neutral American accent, "
                       "reading a novel aloud at a natural audiobook pace, relaxed and engaged; a full, rich, resonant "
                       "tone, clear and smooth, a clean studio recording with soft, barely audible breaths between "
                       "phrases, not seductive, never theatrical."),
    # Between 10 and 11 (the user, 2026-12-27: 10 is the best, "a tad too sensual"; 11 without allure went robotic):
    # 10b the allure down to its faintest, 10c the allure swapped for a storyteller's pull, so she keeps her life
    "10b-faint-allure-sample": ("velvet-faint-allure",
                                "A woman in her thirties with a low, velvety, warm voice and a neutral American "
                                "accent, reading a novel aloud at a natural audiobook pace, warm and expressive with "
                                "only the faintest hint of allure; a full, rich, resonant tone, clear and smooth, a "
                                "clean studio recording with soft, barely audible breaths between phrases, never "
                                "theatrical."),
    "10c-storyteller-sample": ("velvet-storyteller",
                               "A woman in her thirties with a low, velvety, warm voice and a neutral American "
                               "accent, reading a novel aloud at a natural audiobook pace as a captivating "
                               "storyteller, expressive and engaged, drawing the listener into the story; a full, "
                               "rich, resonant tone, clear and smooth, a clean studio recording with soft, barely "
                               "audible breaths between phrases, never theatrical."),
}
# The finished copies (<way>-finished.wav) get what the server would add: a faint decay so words don't stop dead (the
# user chose reflections within 26 ms; 97 ms was heard as a room), and a faint room tone so pauses aren't digital silence
FINISH_TAPS = ((0.009, 0.10), (0.017, 0.06), (0.026, 0.035))
FINISH_GAIN = 0.95
ROOM_TONE_DB = -68.0        # RMS of the room tone (the user heard about -60 dB as static, -80 as silence)
ROOM_TONE_HZ = 500.0        # a dark hush: white noise through a one-pole low-pass at this frequency
ROOM_SEED = 1357


# A line that ends a paragraph in text copied from a PDF (no blank lines, lines broken at the page width): it ends a
# sentence or a quote, and the next line starts a new one (a capital or an opening quote)
ENDS_PARAGRAPH = re.compile(r"[.!?\u2026:\u201d\"\u2019)\u2014]$")
STARTS_PARAGRAPH = re.compile(r"^[\u201c\"\u2018(A-Z0-9]")
# ...and is shorter than a full line: a wrapped line that happens to end a sentence runs to the page width
SHORT_LINE = 0.85   # of the page's usual (median) line length


def paragraphs(text: str) -> list:
    """The page's paragraphs. Blocks apart by a blank line are paragraphs, or pages copied from a PDF (the user,
    2026-12-24: two pages with a blank line between): within each block a paragraph ends where a line ends a sentence
    or quote, is shorter than the pages' usual line, and the next starts a new one."""
    text = text.replace("\r\n", "\n")
    blocks = [[l.strip() for l in b.split("\n") if l.strip()] for b in text.split("\n\n") if b.strip()]
    lines = [l for b in blocks for l in b]
    full = float(np.median([len(l) for l in lines])) if lines else 0.0
    out = []
    for block in blocks:
        current = []
        for line in block:
            if (current and ENDS_PARAGRAPH.search(current[-1]) and STARTS_PARAGRAPH.match(line)
                    and len(current[-1]) < SHORT_LINE * full):
                out.append(" ".join(current))
                current = []
            current.append(line)
        if current:
            out.append(" ".join(current))
    return [" ".join(p.split()) for p in out]


def finished(audio: np.ndarray, rate: int) -> np.ndarray:
    """The audio as the server would finish it: the faint decay and the room tone."""
    out = audio.astype(np.float64).copy()
    for delay, gain in FINISH_TAPS:
        n = int(round(delay * rate))
        out[n:] += gain * audio[:-n]
    out *= FINISH_GAIN
    noise = np.random.default_rng(ROOM_SEED).standard_normal(len(out))
    a = np.exp(-2 * np.pi * ROOM_TONE_HZ / rate)
    hush = np.empty_like(noise)
    level = 0.0
    for i, v in enumerate(noise):       # one-pole low-pass
        level = a * level + (1 - a) * v
        hush[i] = level
    hush *= 10 ** (ROOM_TONE_DB / 20) / (np.sqrt(np.mean(hush ** 2)) + 1e-12)
    return (out + hush).astype(np.float32)


def plan(way: str, paragraph: str) -> list:
    """(text, gap after it) for one paragraph read `way`."""
    if way in LEAN_WAYS:
        return qs.lean_units(paragraph)
    if way == "3-quotes":
        parts = pieces(paragraph)
        return [(p, qs.PIECE_GAP_S if i + 1 < len(parts) else 0.0) for i, p in enumerate(parts)]
    return qs.units(paragraph)


def once(texts: list, items: list) -> list:
    """Each text read once, nothing cut but the silence at its edges."""
    wavs, rate = qs.state["model"].generate_voice_clone(text=texts, language=qs.LANGUAGE,
                                                        voice_clone_prompt=items * len(texts))
    return [listening.trim(np.asarray(w, dtype=np.float32).squeeze(), rate) for w in wavs]


def read_way(way: str, page: list, items: list, voice_db: float, name: str = qs.NARRATOR) -> np.ndarray:
    parts = []
    if way in ("4-flow", "5-flow-altered"):
        qs.flows.pop(name, None)    # the page from its start
        for n, paragraph in enumerate(page):
            parts.append(qs.read_flow(paragraph, name, altered=way == "5-flow-altered"))
            if n + 1 < len(page):
                parts.append(np.zeros(int(qs.RATE * PARAGRAPH_S), dtype=np.float32))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    for n, paragraph in enumerate(page):
        steps = plan(way, qs.said(paragraph))
        texts = [t for t, _ in steps]
        if way == "3-quotes":
            audios = once(texts, items)
        else:
            lean = way in LEAN_WAYS
            audios = qs.read_pieces(texts, items, voice_db, lean=lean, ref=qs.sample_measure(name) if lean else None)
        for audio, (_, gap) in zip(audios, steps):
            parts.append(audio)
            if gap:
                parts.append(np.zeros(int(qs.RATE * gap), dtype=np.float32))
        if n + 1 < len(page):
            parts.append(np.zeros(int(qs.RATE * PARAGRAPH_S), dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def summary(name: str, text: str, audio: np.ndarray, rate: int) -> str:
    ends = phrase_end.phrase_ends(audio, rate)
    gaps = [(e - s) * phrase_end.HOP_S for s, e in phrase_end.pauses(audio / (np.abs(audio).max() + 1e-9), rate)]
    seconds = len(audio) / rate
    words = len(listening.WORD.findall(text))
    fall = f"{np.median(ends):+.1f}" if ends else "n/a"
    return (f"{name}: {seconds:.1f} s, {words / seconds * 60:.0f} wpm, longest pause {max(gaps, default=0):.2f} s, "
            f"phrase ends {fall} semitones")


def design_milder(root: str, device: str = "cuda:0") -> None:
    """Her milder designs (MILDER) made into root/<name> if missing, before the reader loads (one model on the card)."""
    import soundfile as sf
    import torch

    from balaur.narrator import REFERENCE_LINE
    from balaur.qwen_test import DESIGN, LANGUAGE, SEED as DESIGN_SEED, _load, _release

    todo = [(name, text) for name, text in MILDER.values() if not os.path.exists(os.path.join(root, name, "voice.wav"))]
    if not todo:
        return
    model = _load(DESIGN, device)
    with torch.inference_mode():
        for name, text in todo:
            folder = os.path.join(root, name)
            os.makedirs(folder, exist_ok=True)
            torch.manual_seed(DESIGN_SEED)
            wavs, rate = model.generate_voice_design(text=REFERENCE_LINE, instruct=text, language=LANGUAGE)
            sf.write(os.path.join(folder, "voice.wav"),
                     listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate), rate)
            for file, words in (("voice.txt", REFERENCE_LINE), ("description.txt", text)):
                with open(os.path.join(folder, file), "w", encoding="utf-8") as fh:
                    fh.write(words + "\n")
            print(f"Designed: {name}", flush=True)
    del model
    _release()


# Candidates in 10b's tone (the user, 2026-12-27: 10b slightly better, its pace fine, "just a tad robotic in the long
# sentences"): her 10b description asking for intonation that moves through long sentences, and a longer line with a
# long, flowing sentence in it - the sample is all Qwen copies, and a 10 s single sentence shows it no long melody.
# Designed as clips only (--designs-only, minutes), listened to, and the chosen one read with -Samples <name>
LONG_LINE = ("The rain had finally eased by the time they reached the old stone bridge, and for a long moment neither "
             "of them spoke, listening instead to the river running high and fast beneath them. Then she laughed, "
             "softly, and the sound surprised them both.")
TONE_10B = ("A woman in her thirties with a low, velvety, warm voice and a neutral American accent, reading a novel "
            "aloud at a natural audiobook pace, warm and expressive with only the faintest hint of allure{extra}; a "
            "full, rich, resonant tone, clear and smooth, a clean studio recording with soft, barely audible breaths "
            "between phrases, never theatrical.")
FLOWING = ", her intonation rising and falling naturally through long sentences, every phrase shaped"
# name: (description, design seed, line)
DESIGNS = {
    "velvet-10b-long": (TONE_10B.format(extra=""), 1234, LONG_LINE),
    "velvet-10b-flow": (TONE_10B.format(extra=FLOWING), 1234, LONG_LINE),
    "velvet-10b-flow-7": (TONE_10B.format(extra=FLOWING), 7, LONG_LINE),
    "velvet-10b-flow-42": (TONE_10B.format(extra=FLOWING), 42, LONG_LINE),
    "velvet-10b-flow-99": (TONE_10B.format(extra=FLOWING), 99, LONG_LINE),
    # velvet-10b-long's tone was liked, but it hums - "a drone under her at the same pitch" (the user, 2026-12-27),
    # measured as the most buzzy of her voices (BUZZ_NOTE), and the reader copies it: the same description, other seeds
    "velvet-10b-long-7": (TONE_10B.format(extra=""), 7, LONG_LINE),
    "velvet-10b-long-42": (TONE_10B.format(extra=""), 42, LONG_LINE),
    "velvet-10b-long-99": (TONE_10B.format(extra=""), 99, LONG_LINE),
    "velvet-10b-long-2024": (TONE_10B.format(extra=""), 2024, LONG_LINE),
}
# Each batch of design clips in a folder of its own under samples/designs (the user, 2026-12-27)
GROUPS = {name: "2-10b-long-seeds" if name.startswith("velvet-10b-long-") else "1-10b-long-and-flow" for name in DESIGNS}


# How buzzy a voice is: the median harmonics-to-noise ratio of its voiced frames (autocorrelation). velvet-10b-long,
# heard as droning, measured 7.1 dB; lantern-2 and 10b's reading 5.8, 10-mellow 6.2. Above BUZZY_DB is flagged
BUZZY_DB = 6.6
BUZZ_NOTE = "buzz (lantern-2 5.8, the droning 10b-long 7.1)"


def buzz(audio: np.ndarray, rate: int) -> float:
    """Median harmonics-to-noise ratio in dB of the voiced 40 ms frames (pitch 70-400 Hz); 0 when none."""
    size, hop = int(rate * 0.04), int(rate * 0.02)
    lo, hi = rate // 400, rate // 70
    vals = []
    for start in range(0, len(audio) - size, hop):
        x = audio[start:start + size].astype(np.float64)
        if np.sqrt((x ** 2).mean()) < 0.01:
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, "full")[size - 1:]
        ac = ac / (ac[0] + 1e-9)
        r = ac[lo + int(np.argmax(ac[lo:hi]))]
        if r > 0.3:
            vals.append(10 * np.log10(r / (1 - r + 1e-6)))
    return float(np.median(vals)) if vals else 0.0
DESIGNS_DIR = os.path.join("samples", "designs")


def design_clips(root: str, listen: str, device: str = "cuda:0") -> list:
    """DESIGNS made into root/<name> if missing and copied to listen/<group>/<name>.wav (.txt beside, for -Samples); a
    line per clip: its length, pace and buzz."""
    import shutil

    import soundfile as sf
    import torch

    from balaur.qwen_test import DESIGN, LANGUAGE, _load, _release

    todo = [n for n in DESIGNS if not os.path.exists(os.path.join(root, n, "voice.wav"))]
    if todo:
        model = _load(DESIGN, device)
        with torch.inference_mode():
            for name in todo:
                text, seed, line = DESIGNS[name]
                folder = os.path.join(root, name)
                os.makedirs(folder, exist_ok=True)
                torch.manual_seed(seed)
                wavs, rate = model.generate_voice_design(text=line, instruct=text, language=LANGUAGE)
                sf.write(os.path.join(folder, "voice.wav"),
                         listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate), rate)
                for file, words in (("voice.txt", line), ("description.txt", text)):
                    with open(os.path.join(folder, file), "w", encoding="utf-8") as fh:
                        fh.write(words + "\n")
                print(f"Designed: {name}", flush=True)
        del model
        _release()
    lines = []
    for name, (_, _, line) in DESIGNS.items():
        group = os.path.join(listen, GROUPS[name])
        os.makedirs(group, exist_ok=True)
        for src, dst in (("voice.wav", name + ".wav"), ("voice.txt", name + ".txt")):
            shutil.copyfile(os.path.join(root, name, src), os.path.join(group, dst))
        audio, rate = sf.read(os.path.join(group, name + ".wav"), dtype="float32")
        audio = audio if audio.ndim == 1 else audio.mean(axis=1)
        seconds, hum = len(audio) / rate, buzz(audio, rate)
        lines.append(f"{name}: {seconds:.1f} s, {len(line.split()) / seconds * 60:.0f} wpm, {BUZZ_NOTE} {hum:.1f}"
                     + (" - BUZZY" if hum > BUZZY_DB else ""))
    return lines


def original_voice(folder: str, name: str = ORIGINAL):
    """(prompt items, loudness) of a design sample (her original by default), registered as name for the judge; None
    if missing."""
    return sample_voice(os.path.join(folder, "voice.wav"), os.path.join(folder, "voice.txt"), name)


def sample_voice(clip: str, words: str, name: str, dehum: bool = False, tempo: float = 1.0):
    """(prompt items, loudness) of any sample clip with its words beside it, registered as name; None if missing.
    `dehum`: the clip through listening.dehummed first, as velvet-pick -Dehum installs it."""
    import soundfile as sf

    if not (os.path.exists(clip) and os.path.exists(words)):
        return None
    with open(words, encoding="utf-8-sig") as fh:
        said = fh.read().strip()
    audio, rate = sf.read(clip, dtype="float32")
    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
    if dehum:
        audio = listening.dehummed(audio, rate)
    if abs(tempo - 1.0) > 0.005:
        audio = qs.stretch(audio, rate, tempo)     # she follows her sample's pace
    items = qs.state["model"].create_voice_clone_prompt(ref_audio=(listening.tapered(audio, rate), rate), ref_text=said)
    qs.voices[name] = (items, qs.loudness(audio, rate))
    if rate != qs.RATE:
        audio = np.interp(np.arange(0, len(audio), rate / qs.RATE), np.arange(len(audio)), audio).astype(np.float32)
    qs.samples[name] = (audio, said)
    return qs.voices[name]


def main() -> None:
    import soundfile as sf
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="/work/compare-page.txt")
    ap.add_argument("--out", default="/work/velvet-compare")
    ap.add_argument("--voice", default=qs.NARRATOR)
    ap.add_argument("--original", default="/work/narrators/sultry-velvet", help="her original design sample's folder")
    ap.add_argument("--sample", action="append", default=[],
                    help="a take to read the page from as well (path without .wav, its .txt beside it), e.g. a cast "
                         "take the user liked (2026-12-26: f22-4, m21-3...); again for more; their ways are "
                         "12-<name>-sample, 13-..., in the order given")
    ap.add_argument("--dehum", action="store_true",
                    help="the --sample takes read as velvet-pick -Dehum would have her: from the sample through "
                         "listening.dehummed (their ways end in -dehum-sample). Only the sample: filtering the reading "
                         "too cut her twice - lows 12 dB down, her body gone (the user, 2026-12-27: \"the midtones are "
                         "missing\")")
    ap.add_argument("--tempo", type=float, default=1.0,
                    help="the --sample takes' samples at this speed first, pitch kept (0.95: 5%% slower - she reads "
                         "at her sample's pace; the user, 2026-12-27: 10b-long's 169 wpm a little fast, 150 slow); "
                         "their ways end in -t95")
    ap.add_argument("--designs-only", action="store_true",
                    help="only design the DESIGNS clips (into samples/designs) for listening, then stop")
    args = ap.parse_args()
    if args.designs_only:
        lines = design_clips(os.path.dirname(args.original.rstrip("/")), os.path.join(args.out, DESIGNS_DIR))
        print("\n".join(lines), flush=True)
        print(f"Done - listen to the clips in {os.path.join(args.out, DESIGNS_DIR)}", flush=True)
        return
    try:
        with open(args.text, encoding="utf-8-sig") as fh:
            text = fh.read()
    except OSError:
        text = ""
    if not text.strip():
        print(f"{args.text} is empty - reading the built-in page", flush=True)
        text = DEFAULT_PAGE
    page = paragraphs(text)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, SAMPLES_DIR), exist_ok=True)
    tag = ("-dehum" if args.dehum else "") + (f"-t{round(args.tempo * 100)}" if abs(args.tempo - 1) > 0.005 else "")
    extras = {f"{12 + i}-{os.path.basename(path)}{tag}-sample": path for i, path in enumerate(args.sample)}

    def place(way: str) -> str:
        """The folder a way's files go in."""
        return os.path.join(args.out, SAMPLES_DIR) if way in MILDER or way in extras else args.out

    def made(way: str) -> str:
        """Where the way's reading already is - its own folder or any folder the user moved it to inside the
        compare folder (2026-12-26: the older ones went to "Early Samples") - else where it is to go."""
        own = os.path.join(place(way), way + ".wav")
        if os.path.exists(own):
            return own
        for root, _, files in os.walk(args.out):
            if way + ".wav" in files:
                return os.path.join(root, way + ".wav")
        return own

    if not all(os.path.exists(made(way)) for way in MILDER):
        design_milder(os.path.dirname(args.original.rstrip("/")))
    qs.load_model()
    found = qs.voice(args.voice)
    if found is None:
        raise SystemExit(f"No voice {args.voice} in {qs.VOICES_DIR}")
    items, voice_db = found
    lines = []
    with torch.inference_mode():
        for way in WAYS + tuple(extras):
            file = made(way)
            if os.path.exists(file):
                audio, _ = sf.read(file, dtype="float32")
                print(f"{way}: already there, not read again", flush=True)
            else:
                torch.manual_seed(SEED)
                warmth = WARMTH["9-original-sample"] if way in extras else WARMTH.get(way)
                qs.SAMPLING = {"temperature": warmth} if warmth else {}
                if way == "9-original-sample":
                    found = original_voice(args.original)
                    if found is None:
                        print(f"{way}: no sample in {args.original} - left out", flush=True)
                        continue
                    audio = read_way(way, page, *found, ORIGINAL)
                elif way in extras:
                    found = sample_voice(extras[way] + ".wav", extras[way] + ".txt", way, dehum=args.dehum,
                                         tempo=args.tempo)
                    if found is None:
                        print(f"{way}: no {extras[way]}.wav with its .txt - left out", flush=True)
                        continue
                    audio = read_way("9-original-sample", page, *found, way)   # read as 9 is
                elif way in MILDER:
                    name = MILDER[way][0]
                    found = original_voice(os.path.join(os.path.dirname(args.original.rstrip("/")), name), name)
                    if found is None:
                        print(f"{way}: no {name} design - left out", flush=True)
                        continue
                    audio = read_way(way, page, *found, name)
                else:
                    audio = read_way(way, page, items, voice_db, args.voice)
                qs.SAMPLING = {}
                sf.write(file, audio, qs.RATE)
            if way in LEAN_WAYS or way in extras:
                done = file[: -len(".wav")] + "-finished.wav"
                if not os.path.exists(done):
                    sf.write(done, finished(audio, qs.RATE), qs.RATE)
            lines.append(summary(way, text, audio, qs.RATE))
            print(lines[-1], flush=True)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done - listen to {', '.join(w + '.wav' for w in WAYS + tuple(extras))} in {args.out}", flush=True)


if __name__ == "__main__":
    main()
