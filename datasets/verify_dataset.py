"""Verify RGB-IR dataset directory structure and paired filenames.

Usage:
    python datasets/verify_dataset.py --root ./data/llvip --splits train test
"""

from __future__ import annotations

import argparse
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_stems(folder: Path) -> set[str]:
    if not folder.is_dir():
        return set()
    return {p.stem for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS}


def verify_dataset(root: Path, splits: list[str]) -> int:
    if not root.exists():
        print(f"[ERROR] Dataset root not found: {root}")
        print("Please download the official dataset first (see datasets/README.md).")
        return 1

    all_ok = True
    for split in splits:
        vis_dir = root / "images" / "visible" / split
        ir_dir = root / "images" / "infrared" / split
        lbl_dir = root / "labels" / split

        vis_stems = list_stems(vis_dir)
        ir_stems = list_stems(ir_dir)
        lbl_stems = {p.stem for p in lbl_dir.iterdir() if p.suffix == ".txt"} if lbl_dir.is_dir() else set()

        paired = vis_stems & ir_stems
        only_vis = vis_stems - ir_stems
        only_ir = ir_stems - vis_stems

        print(f"[{split}] visible={len(vis_stems)} infrared={len(ir_stems)} paired={len(paired)} labels={len(lbl_stems)}")
        if not vis_dir.is_dir() or not ir_dir.is_dir():
            print(f"  [WARN] Missing expected directory: {vis_dir} or {ir_dir}")
            all_ok = False
        if only_vis or only_ir:
            print(f"  [WARN] Unpaired stems -> only_visible={len(only_vis)}, only_infrared={len(only_ir)}")
            all_ok = False

    return 0 if all_ok else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify paired RGB-IR dataset layout.")
    parser.add_argument("--root", type=Path, required=True, help="Path to local dataset root.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Splits to check.")
    args = parser.parse_args()
    return verify_dataset(args.root, args.splits)


if __name__ == "__main__":
    raise SystemExit(main())
