"""Blending two LoRA checkpoints into one adapter that sits exactly between them (Balaur fork)."""

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from balaur.blend import blend

KEY = "base_model.model.llm.layers.0.self_attn.q_proj"
HEAD = "base_model.model.audio_heads.weight"


def _adapter(path, seed, r=2, alpha=4, rslora=False):
    g = torch.Generator().manual_seed(seed)
    os.makedirs(path)
    save_file({f"{KEY}.lora_A.weight": torch.randn(r, 5, generator=g),
               f"{KEY}.lora_B.weight": torch.randn(3, r, generator=g),
               HEAD: torch.randn(4, 3, generator=g)}, os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as fh:
        json.dump({"r": r, "lora_alpha": alpha, "use_rslora": rslora, "target_modules": ["q_proj"],
                   "peft_type": "LORA"}, fh)
    return path


def _delta(path):
    t = load_file(os.path.join(path, "adapter_model.safetensors"))
    c = json.load(open(os.path.join(path, "adapter_config.json")))
    return c["lora_alpha"] / c["r"] * t[f"{KEY}.lora_B.weight"] @ t[f"{KEY}.lora_A.weight"], t[HEAD]


def test_the_blend_is_the_average_of_both_changes(tmp_path):
    a, b = _adapter(str(tmp_path / "a"), 1), _adapter(str(tmp_path / "b"), 2)
    out = blend(a, b, str(tmp_path / "ab"))
    (da, ha), (db, hb), (dab, hab) = _delta(a), _delta(b), _delta(out)
    assert torch.allclose(dab, (da + db) / 2, atol=1e-5)
    assert torch.allclose(hab, (ha + hb) / 2)
    assert json.load(open(os.path.join(out, "adapter_config.json")))["r"] == 4


def test_a_weight_leans_toward_the_first(tmp_path):
    a, b = _adapter(str(tmp_path / "a"), 1), _adapter(str(tmp_path / "b"), 2)
    out = blend(a, b, str(tmp_path / "ab"), weight=0.75)
    (da, _), (db, _), (dab, _) = _delta(a), _delta(b), _delta(out)
    assert torch.allclose(dab, 0.75 * da + 0.25 * db, atol=1e-5)


def test_refuses_checkpoints_of_different_shapes(tmp_path):
    a = _adapter(str(tmp_path / "a"), 1)
    b = _adapter(str(tmp_path / "b"), 2, rslora=True)
    with pytest.raises(ValueError):
        blend(a, b, str(tmp_path / "ab"))


def test_a_blend_can_be_blended_again(tmp_path):
    a, b, c = (_adapter(str(tmp_path / n), s) for n, s in (("a", 1), ("b", 2), ("c", 3)))
    ab = blend(a, b, str(tmp_path / "ab"), weight=0.10)
    out = blend(c, ab, str(tmp_path / "cab"), weight=0.15)
    (da, ha), (db, hb), (dc, hc), (d, h) = _delta(a), _delta(b), _delta(c), _delta(out)
    assert torch.allclose(d, 0.15 * dc + 0.85 * (0.10 * da + 0.90 * db), atol=1e-5)
    assert torch.allclose(h, 0.15 * hc + 0.85 * (0.10 * ha + 0.90 * hb), atol=1e-6)
