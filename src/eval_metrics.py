"""Utility to print the published DCMG-Net benchmark comparison table."""

from __future__ import annotations

RESULTS = [
    ("LLVIP", "Pure RGB Baseline", 0.8985, 0.5231),
    ("LLVIP", "Pure IR Baseline", 0.9571, 0.6467),
    ("LLVIP", "Naive Halfway Fusion", 0.9402, 0.6042),
    ("LLVIP", "DCMG-Net (Ours)", 0.9502, 0.6300),
    ("DroneVehicle", "Pure RGB Baseline", 0.6839, 0.4444),
    ("DroneVehicle", "Pure IR Baseline", 0.7813, 0.5501),
    ("DroneVehicle", "Naive Halfway Fusion", 0.6633, 0.4596),
    ("DroneVehicle", "DCMG-Net (Ours)", 0.7617, 0.5475),
]


def main() -> None:
    header = f"{'Dataset':<14} | {'Method':<22} | {'mAP@50':>8} | {'mAP@50-95':>10}"
    print(header)
    print("-" * len(header))
    for dataset, method, map50, map50_95 in RESULTS:
        print(f"{dataset:<14} | {method:<22} | {map50 * 100:>7.2f}% | {map50_95 * 100:>9.2f}%")


if __name__ == "__main__":
    main()
