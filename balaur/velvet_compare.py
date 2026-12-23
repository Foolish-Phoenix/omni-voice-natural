"""A real book page read by velvet three ways, to pick by ear how she should read the books (the user, 2026-12-23: the
chapters sound much worse than the passages she read in one go the day before).

    python -m balaur.velvet_compare --text /work/compare-page.txt --out /work/velvet-compare

The page is a text file the user pastes from a book (paragraphs apart by a blank line; never committed). The voice is
the reader's own (/data/voices/velvet with its extra/ clips, /data/say.json), so each way differs only in how the text
is cut up:

  1-now.wav          as the reader did it until 2026-12-23 (QWEN_MODE=pieces): quotes apart from narration, long stretches split at sentence ends,
                     up to TAKES takes of each piece (the cleanest by pace, gaps and loudness), pauses capped
  2-lean.wav         the lean reader (the reader's default since 2026-12-23): each paragraph in one go, quotes and
                     all, like the passages of the day before; a second take only for a plainly broken one, only
                     pauses over LEAN_MAX_PAUSE_S shortened, her endings kept
  3-quotes.wav       each paragraph with only its quotes apart (short tags kept with them), one take, nothing cut
  summary.txt        length, pace, the longest pause and the phrase-end fall of each

Paragraphs are joined with PARAGRAPH_S of silence, as the server does. The server's own trims (Whisper's word times)
are not applied here.
"""

import argparse
import os

import numpy as np

from balaur import listening, phrase_end
from balaur import qwen_server as qs
from balaur.narrator import pieces

PARAGRAPH_S = 0.5   # the server's pause between paragraphs (BOOK_PARAGRAPH_PAUSE_S)
SEED = 2468
WAYS = ("1-now", "2-lean", "3-quotes")


def paragraphs(text: str) -> list:
    """The page's paragraphs: apart by a blank line, each one's lines joined."""
    return [" ".join(p.split()) for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]


def plan(way: str, paragraph: str) -> list:
    """(text, gap after it) for one paragraph read `way`."""
    if way == "2-lean":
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


def read_way(way: str, page: list, items: list, voice_db: float) -> np.ndarray:
    parts = []
    for n, paragraph in enumerate(page):
        steps = plan(way, qs.said(paragraph))
        texts = [t for t, _ in steps]
        if way == "3-quotes":
            audios = once(texts, items)
        else:
            audios = qs.read_pieces(texts, items, voice_db, lean=way == "2-lean")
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


def main() -> None:
    import soundfile as sf
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="/work/compare-page.txt")
    ap.add_argument("--out", default="/work/velvet-compare")
    ap.add_argument("--voice", default=qs.NARRATOR)
    args = ap.parse_args()
    with open(args.text, encoding="utf-8-sig") as fh:
        text = fh.read()
    page = paragraphs(text)
    if not page:
        raise SystemExit(f"{args.text} is empty - paste a page of the book into it")
    os.makedirs(args.out, exist_ok=True)
    qs.load_model()
    found = qs.voice(args.voice)
    if found is None:
        raise SystemExit(f"No voice {args.voice} in {qs.VOICES_DIR}")
    items, voice_db = found
    lines = []
    with torch.inference_mode():
        for way in WAYS:
            torch.manual_seed(SEED)
            audio = read_way(way, page, items, voice_db)
            sf.write(os.path.join(args.out, way + ".wav"), audio, qs.RATE)
            lines.append(summary(way, text, audio, qs.RATE))
            print(lines[-1], flush=True)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done - listen to {', '.join(w + '.wav' for w in WAYS)} in {args.out}", flush=True)


if __name__ == "__main__":
    main()
