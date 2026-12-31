"""Lightweight inference demo wrapper for released DCMG-Net checkpoints.

Usage:
    python src/infer_demo.py \
        --weights weights/dcmg_net_llvip_best.pt \
        --source path/to/image_or_dir \
        --imgsz 640 \
        --conf 0.25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def check_weights_finite(weights_path: Path) -> None:
    """Quick integrity check ensuring checkpoint tensors are finite."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = None
    if isinstance(ckpt, dict):
        model_obj = ckpt.get("model") or ckpt.get("ema")
        if hasattr(model_obj, "state_dict"):
            state = model_obj.state_dict()
        elif isinstance(model_obj, dict):
            state = model_obj
    if state is None:
        print(f"[INFO] Loaded checkpoint object from {weights_path}")
        return

    non_finite = []
    for name, tensor in state.items():
        if torch.is_tensor(tensor) and tensor.is_floating_point():
            if not torch.isfinite(tensor).all():
                non_finite.append(name)
    if non_finite:
        raise RuntimeError(f"Checkpoint contains non-finite tensors: {non_finite[:5]}")
    print(f"[OK] Checkpoint integrity verified ({len(state)} state entries, all finite).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DCMG-Net checkpoint inference demo.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to released .pt checkpoint.")
    parser.add_argument("--source", type=str, default=None, help="Image file or folder for inference.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check-only", action="store_true", help="Only verify checkpoint integrity.")
    args = parser.parse_args()

    if not args.weights.is_file():
        print(f"[ERROR] Checkpoint not found: {args.weights}")
        return 1

    check_weights_finite(args.weights)
    if args.check_only:
        return 0

    if not args.source:
        print("[INFO] No --source provided. Pass --source <image_or_dir> to run inference.")
        return 0

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
    )
    print(f"[OK] Inference finished on {len(results)} item(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
