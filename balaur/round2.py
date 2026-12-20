"""Round 2's training mix: round 1's relaxed LibriTTS-R readers, LibriTTS-R book lines where a speech tag
splits a quote, and Expresso's improvised dialogues (Lyra's own speaker, ex02, twice over).

    python -m balaur.round2 --dialogue-rows balaur/selection/dialogue.tsv --out /work/data2

Expects /work/data/wav (round 1) and /work/expresso/wav (python -m balaur.expresso) to be there.
"""

import argparse
import os

from balaur.expresso import manifest_items
from balaur.fetch_selection import fetch_rows, write_manifests

LYRA = "ex02"
LYRA_TIMES = 2


def _pieces(folder: str) -> list:
    wav_dir = os.path.join(folder, "wav")
    if not os.path.isdir(wav_dir):
        return []
    stems = sorted(n[:-len(".wav")] for n in os.listdir(wav_dir) if n.endswith(".wav"))
    return [(s, os.path.join(wav_dir, f"{s}.wav"), 1) for s in stems
            if os.path.exists(os.path.join(wav_dir, f"{s}.txt"))]


def mix(round1: str, dialogue: str, expresso: str, out: str, dev_share: float = 0.02) -> tuple:
    items = _pieces(round1) + _pieces(dialogue) + manifest_items(expresso, lyra=LYRA, lyra_times=LYRA_TIMES)
    print(f"Round 2 mix: {len(_pieces(round1))} round-1 lines, {len(_pieces(dialogue))} book dialogue lines, "
          f"{len(items) - len(_pieces(round1)) - len(_pieces(dialogue))} Expresso pieces", flush=True)
    return write_manifests(items, out, dev_share)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dialogue-rows", default="balaur/selection/dialogue.tsv")
    ap.add_argument("--round1", default="/work/data")
    ap.add_argument("--dialogue", default="/work/dialogue")
    ap.add_argument("--expresso", default="/work/expresso")
    ap.add_argument("--out", default="/work/data2")
    args = ap.parse_args()
    fetch_rows(args.dialogue_rows, args.dialogue)
    train, dev = mix(args.round1, args.dialogue, args.expresso, args.out)
    print(f"Manifests: {train}, {dev}")


if __name__ == "__main__":
    main()
