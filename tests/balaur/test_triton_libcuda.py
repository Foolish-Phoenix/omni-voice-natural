"""Triton finds libcuda.so under Docker Desktop (Balaur fork)."""

import os

from balaur.triton_libcuda import point_triton_at_libcuda


def test_libcuda_env_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_LIBCUDA_PATH", "/somewhere")
    assert point_triton_at_libcuda(search=[str(tmp_path)], link_dir=str(tmp_path / "link")) == "/somewhere"
    assert os.environ["TRITON_LIBCUDA_PATH"] == "/somewhere"


def test_libcuda_symlink(monkeypatch, tmp_path):
    monkeypatch.delenv("TRITON_LIBCUDA_PATH", raising=False)
    wsl = tmp_path / "wsl"
    wsl.mkdir()
    (wsl / "libcuda.so.1").write_bytes(b"")
    link_dir = tmp_path / "link"
    found = point_triton_at_libcuda(search=[str(wsl)], link_dir=str(link_dir))
    assert found == str(link_dir)
    assert os.readlink(link_dir / "libcuda.so") == str(wsl / "libcuda.so.1")
    assert os.environ["TRITON_LIBCUDA_PATH"] == str(link_dir)


def test_libcuda_folder_with_unversioned(monkeypatch, tmp_path):
    monkeypatch.delenv("TRITON_LIBCUDA_PATH", raising=False)
    (tmp_path / "libcuda.so").write_bytes(b"")
    assert point_triton_at_libcuda(search=[str(tmp_path)], link_dir=str(tmp_path / "link")) == str(tmp_path)
