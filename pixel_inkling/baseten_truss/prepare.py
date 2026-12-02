"""Stage the minimal pixel_inkling runtime modules into baseten_truss/packages/ before `truss push`.

Usage:
    python pixel_inkling/baseten_truss/prepare.py
    truss push pixel_inkling/baseten_truss --publish
"""

from __future__ import annotations

import shutil
from pathlib import Path

TRUSS_DIR = Path(__file__).resolve().parent
PKG_SRC = TRUSS_DIR.parent
PKG_DST = TRUSS_DIR / "packages" / "pixel_inkling"
FILES = ("__init__.py", "codec.py", "prompts.py", "verifier.py")


def stage_truss_package() -> Path:
    if PKG_DST.exists():
        shutil.rmtree(PKG_DST)
    PKG_DST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(PKG_SRC / name, PKG_DST / name)
    return PKG_DST


if __name__ == "__main__":
    dst = stage_truss_package()
    print(f"Staged {len(FILES)} modules into {dst}")
