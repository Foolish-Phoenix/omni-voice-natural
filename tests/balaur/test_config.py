"""The Lyra LoRA training config fits one 8 GB card (Balaur fork)."""

import json
import os

from omnivoice.training.config import TrainingConfig

CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "config")


def test_config_loads():
    cfg = TrainingConfig.from_json(os.path.join(CONFIG, "train_config_lyra_lora.json"))
    assert cfg.use_lora is True
    assert cfg.batch_tokens * cfg.gradient_accumulation_steps == 8192
    assert cfg.save_steps == 500
    assert cfg.mixed_precision == "bf16"
    assert cfg.attn_implementation == "sdpa"
    assert cfg.init_from_checkpoint == "k2-fsa/OmniVoice"


def test_data_config_points_at_work():
    with open(os.path.join(CONFIG, "data_config_lyra.json")) as fh:
        data = json.load(fh)
    assert data["train"][0]["manifest_path"] == ["/work/data/tokens/train/data.lst"]
    assert data["dev"][0]["manifest_path"] == ["/work/data/tokens/dev/data.lst"]
