"""Blend two LoRA checkpoints of one run into a single adapter that sits between them.

Each checkpoint changes a layer by scaling * B @ A. The blend keeps both changes exactly, weighted, by stacking
their ranks: B' = [sqrt(w sA) B1, sqrt((1-w) sB) B2], A' = [sqrt(w sA) A1; sqrt((1-w) sB) A2], with a scaling of 1
(lora_alpha = r'). Then B' @ A' = w sA B1 A1 + (1-w) sB B2 A2. Fully trained layers (modules_to_save: the audio
embeddings and heads) are averaged with the same weights.

  python -m balaur.blend --a /work/exp/lyra2/checkpoint-1000 --b /work/exp/lyra2/checkpoint-1500 \\
      --out /work/exp/lyra2/blend-1000-1500
"""

import argparse
import json
import math
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
SAME = ("target_modules", "use_rslora", "peft_type")  # what both checkpoints must share


def _read(path: str):
    with open(os.path.join(path, CONFIG)) as fh:
        config = json.load(fh)
    return config, load_file(os.path.join(path, WEIGHTS))


def blend(a: str, b: str, out: str, weight: float = 0.5) -> str:
    (ca, ta), (cb, tb) = _read(a), _read(b)
    if any(ca.get(k) != cb.get(k) for k in SAME) or ca.get("use_rslora") or set(ta) != set(tb):
        raise ValueError("the two checkpoints are not from the same kind of run")
    fa = math.sqrt(weight * ca["lora_alpha"] / ca["r"])
    fb = math.sqrt((1 - weight) * cb["lora_alpha"] / cb["r"])
    mixed = {}
    for key in ta:
        if ".lora_A." in key:
            mixed[key] = torch.cat([fa * ta[key], fb * tb[key]], dim=0)
        elif ".lora_B." in key:
            mixed[key] = torch.cat([fa * ta[key], fb * tb[key]], dim=1)
        else:
            mixed[key] = weight * ta[key] + (1 - weight) * tb[key]
    rank = ca["r"] + cb["r"]
    config = dict(ca, r=rank, lora_alpha=rank)
    config.pop("rank_pattern", None)
    config.pop("alpha_pattern", None)
    tmp = out + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    save_file({k: v.contiguous() for k, v in mixed.items()}, os.path.join(tmp, WEIGHTS))
    with open(os.path.join(tmp, CONFIG), "w") as fh:
        json.dump(config, fh, indent=2)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weight", type=float, default=0.5, help="share of --a (0.5 = halfway)")
    args = ap.parse_args()
    print(f"Blended into {blend(args.a, args.b, args.out, args.weight)}")


if __name__ == "__main__":
    main()
