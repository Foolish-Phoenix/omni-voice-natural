"""Point Triton at libcuda.so under Docker Desktop on Windows.

Triton links a small helper with "-lcuda" the first time a fused GPU kernel runs. Under Docker
Desktop (WSL) the driver sits in /usr/lib/wsl, and the folder Triton picks holds only
"libcuda.so.1", so the link fails. Same fix as the Balaur OmniVoice server.

    export TRITON_LIBCUDA_PATH="$(python -m balaur.triton_libcuda)"
"""

import glob
import os
from typing import Optional

SEARCH = ["/usr/lib/wsl/lib", "/usr/lib/wsl/drivers/*", "/usr/lib/x86_64-linux-gnu"]
LINK_DIR = "/tmp/balaur-libcuda"
ENV = "TRITON_LIBCUDA_PATH"


def point_triton_at_libcuda(search: Optional[list] = None, link_dir: str = LINK_DIR) -> Optional[str]:
    """Sets TRITON_LIBCUDA_PATH (unless already set) and returns the folder, or None without a driver."""
    if os.environ.get(ENV):
        return os.environ[ENV]
    folders = [f for pattern in (search or SEARCH) for f in sorted(glob.glob(pattern))]
    ready = [f for f in folders if os.path.exists(os.path.join(f, "libcuda.so"))]
    if ready:
        os.environ[ENV] = ready[0]
        return ready[0]
    found = [lib for f in folders for lib in sorted(glob.glob(os.path.join(f, "libcuda.so.1*")))]
    if not found:
        return None
    os.makedirs(link_dir, exist_ok=True)
    link = os.path.join(link_dir, "libcuda.so")
    if not os.path.lexists(link):
        os.symlink(found[0], link)
    os.environ[ENV] = link_dir
    return link_dir


if __name__ == "__main__":
    print(point_triton_at_libcuda() or "")
