"""train.sh resumes only from a fully saved checkpoint (Balaur fork)."""

import os
import subprocess

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "balaur", "train.sh")


def latest(folder: str) -> str:
    cmd = f'source <(sed -n "/^latest()/,/^}}/p" "{SCRIPT}"); latest "{folder}"'
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()


def _checkpoint(root, step, complete=True):
    d = root / f"checkpoint-{step}"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"x")
    if complete:
        (d / "optimizer.bin").write_bytes(b"x")


def test_latest_skips_half_written(tmp_path):
    _checkpoint(tmp_path, 500)
    _checkpoint(tmp_path, 1000)
    _checkpoint(tmp_path, 1500, complete=False)
    assert latest(str(tmp_path)) == str(tmp_path / "checkpoint-1000")


def test_latest_orders_by_step(tmp_path):
    _checkpoint(tmp_path, 500)
    _checkpoint(tmp_path, 3000)
    assert latest(str(tmp_path)) == str(tmp_path / "checkpoint-3000")


def test_latest_empty(tmp_path):
    assert latest(str(tmp_path)) == ""


def test_hub_kernels_are_off():
    """transformers kernelizes on model.eval(); kernels-community/rotary is refused as untrusted."""
    with open(SCRIPT) as fh:
        text = fh.read()
    assert "export USE_HUB_KERNELS=NO" in text
    assert text.index("export USE_HUB_KERNELS=NO") < text.index('case "${1:-help}"')
