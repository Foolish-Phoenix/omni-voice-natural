"""velvet's training data for her LoRA (the user, 2026-12-26: her narration is still robotic; fine-tune Qwen). Qwen's
own fine-tuning teaches one voice from that voice's recordings; velvet exists only as Qwen's output, so her data is
her own best readings: the reader (lean, temperature 1.2, retakes for rushed, flat or clicky takes) reads many varied
public-domain lines, and only the liveliest clean takes are kept.

    python -m balaur.velvet_data --out /work/velvet-data

Lines come from the LibriTTS-R and fantasy sets on the PC (/work/data, /work/fantasy: public-domain book text; their
audio, other readers, is never used). Never Expresso (CC BY-NC).

  wav/<n>.wav             each line as velvet read it (24 kHz)
  candidates.jsonl        every line read: its text, length and score (lower = livelier, closer to her sample)
  train_raw.jsonl         the kept lines in Qwen's format: audio, text, ref_audio (her sample, the same for every line)
  train.jsonl             the same with the audio's codes (what the training reads)
Run again to resume: lines already read are kept.
"""

import argparse
import json
import os
import random
import re

import numpy as np

from balaur import qwen_server as qs

LINES = 700             # lines read; about 3 hours on the 3060 Ti, resumable
KEEP_SHARE = 0.7        # of the lines read cleanly, the livelier share is kept (about 45-60 minutes of her)
MIN_WORDS, MAX_WORDS = 12, 45
BATCH = 4
SEED = 1357
SOURCES = ("/work/data/train.jsonl", "/work/fantasy/train.jsonl")
# Held out of the training (the passages the checkpoints read for the user's ears): these words are never read here
HELD_OUT = ("lantern had nearly burned", "found her by the fire", "tide was coming in")
# A line fit to read: it starts with a capital or an opening quote and ends a sentence, no digits or brackets
# (example: "The rain had stopped by the time they reached the river." - regex101:
# https://regex101.com/?regex=%5E%5B%E2%80%9C%22A-Z%5D%5B%5E0-9%5C%5B%5C%5D%7B%7D%3C%3E_%2A%23%5D%2A%5B.%21%3F%E2%80%9D%22%5D%24&testString=The%20rain%20had%20stopped%20by%20the%20time%20they%20reached%20the%20river.&flavor=python)
READABLE = re.compile(r"^[\u201c\"A-Z][^0-9\[\]{}<>_*#]*[.!?\u201d\"]$")


def readable(text: str) -> bool:
    words = len(text.split())
    low = text.lower()
    return (MIN_WORDS <= words <= MAX_WORDS and bool(READABLE.match(text))
            and not any(h in low for h in HELD_OUT))


def pick_lines(paths, count: int = LINES, seed: int = SEED) -> list:
    """Up to `count` different readable lines from the sets' jsonl files ("text"), in a fixed random order."""
    seen, lines = set(), []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                for raw in fh:
                    try:
                        text = " ".join(str(json.loads(raw).get("text", "")).split())
                    except ValueError:
                        continue
                    if readable(text) and text.lower() not in seen:
                        seen.add(text.lower())
                        lines.append(text)
        except OSError:
            continue
    random.Random(seed).shuffle(lines)
    return lines[:count]


def score(text: str, audio: np.ndarray, ref: dict, rate: int = qs.RATE) -> float:
    """How far a reading is from her at her best: the reader's own judge (rushed, flat, metronome pauses) plus flat
    long words and too little pitch movement; lower is better."""
    from balaur.velvet_cast import flatness

    return qs.liveliness(text, audio, ref, rate) + max(0.0, flatness(audio, rate))


def keep(candidates: list, share: float = KEEP_SHARE) -> list:
    """The livelier `share` of the clean readings (a reading whose judge found a fault is never kept)."""
    clean = sorted((c for c in candidates if c["fault"] == 0), key=lambda c: c["score"])
    return clean[:max(1, int(len(clean) * share))] if clean else []


def main() -> None:
    import soundfile as sf
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/work/velvet-data")
    ap.add_argument("--voice", default=qs.NARRATOR)
    ap.add_argument("--lines", type=int, default=LINES)
    args = ap.parse_args()
    wav_dir = os.path.join(args.out, "wav")
    os.makedirs(wav_dir, exist_ok=True)
    lines = pick_lines(SOURCES, args.lines)
    if not lines:
        raise SystemExit(f"No lines found in {', '.join(SOURCES)}")
    qs.load_model()
    found = qs.voice(args.voice)
    if found is None:
        raise SystemExit(f"No voice {args.voice} in {qs.VOICES_DIR}")
    items, voice_db = found
    ref = qs.sample_measure(args.voice)
    sample = qs.voice_files(args.voice)[0]
    cand_path = os.path.join(args.out, "candidates.jsonl")
    done = {}
    if os.path.exists(cand_path):
        with open(cand_path, encoding="utf-8") as fh:
            for raw in fh:
                c = json.loads(raw)
                done[c["n"]] = c
    with torch.inference_mode(), open(cand_path, "a", encoding="utf-8") as out:
        todo = [n for n in range(len(lines)) if n not in done]
        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            torch.manual_seed(SEED + batch[0])
            audios = qs.read_pieces([qs.said(lines[n]) for n in batch], items, voice_db, lean=True, ref=ref)
            for n, audio in zip(batch, audios):
                file = os.path.join(wav_dir, f"{n:04d}.wav")
                sf.write(file, audio, qs.RATE)
                fault = qs.judge(lines[n], audio, voice_db, qs.RATE) + qs.liveliness(lines[n], audio, ref, qs.RATE)
                c = {"n": n, "text": lines[n], "audio": file, "seconds": round(len(audio) / qs.RATE, 2),
                     "fault": round(float(fault), 3), "score": round(score(lines[n], audio, ref), 3)}
                done[n] = c
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
                out.flush()
            print(f"{len(done)} of {len(lines)} lines read", flush=True)
    kept = keep(list(done.values()))
    minutes = sum(c["seconds"] for c in kept) / 60
    with open(os.path.join(args.out, "train_raw.jsonl"), "w", encoding="utf-8") as fh:
        for c in kept:
            fh.write(json.dumps({"audio": c["audio"], "text": c["text"], "ref_audio": sample}, ensure_ascii=False) + "\n")
    print(f"Kept {len(kept)} of {len(done)} lines ({minutes:.0f} minutes) - encoding them for the training", flush=True)
    qs.state["model"] = None
    from balaur.qwen_test import _release

    _release()
    from qwen_tts import Qwen3TTSTokenizer

    tokenizer = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map="cuda:0")
    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as fh:
        for start in range(0, len(kept), 16):
            part = kept[start:start + 16]
            codes = tokenizer.encode([c["audio"] for c in part]).audio_codes
            for c, code in zip(part, codes):
                fh.write(json.dumps({"audio": c["audio"], "text": c["text"], "ref_audio": sample,
                                     "audio_codes": code.cpu().tolist()}, ensure_ascii=False) + "\n")
    print(f"Done - {len(kept)} lines of velvet ({minutes:.0f} minutes) in {args.out}\\train.jsonl", flush=True)


if __name__ == "__main__":
    main()
