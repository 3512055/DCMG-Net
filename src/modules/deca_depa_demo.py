"""Reference PyTorch implementation of DCMG-Net's core gating concepts.

Note on Release Scope:
    This module provides clean, standalone reference implementations of the
    Dual-Enhanced Channel Attention (DECA), Dual-Enhanced Pixel Attention (DEPA),
    and FP16-safe spatial reduction / parameter-free identity shortcut concepts
    described in the published paper:

        Guo et al. (2026), "DCMG-Net: Dual-Branch Cross-Modal Gated Network with
        Numerically Stable Optimization for Robust Visible-Infrared Object
        Detection", IJRSI, 13(10), 1321-1337.
        DOI: 10.51244/IJRSI.2026.1310000102

    Internal end-to-end training recipes, hyperparameter schedules, and private
    experimental scripts are intentionally excluded from this public release.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FP16SafeChannelPool(nn.Module):
    """Overflow-resistant global channel reduction executed in Float32."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_fp32 = x.float()
        avg_out = x_fp32.mean(dim=(2, 3), keepdim=True)
        max_out = x_fp32.amax(dim=(2, 3), keepdim=True)
        return avg_out, max_out


class DECAGate(nn.Module):
    """Dual-Enhanced Channel Attention (DECA) reference module.

    Adaptively weights channels using Float32-accumulated average and max
    descriptors to suppress low-SNR feature channels under asymmetric
    day/night degradation.
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = FP16SafeChannelPool()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_desc, max_desc = self.pool(x)
        # Cast descriptor back to input dtype after safe FP32 reduction.
        attn = self.mlp(avg_desc.to(x.dtype)) + self.mlp(max_desc.to(x.dtype))
        return x * self.gate(attn)


class DEPAGate(nn.Module):
    """Dual-Enhanced Pixel Attention (DEPA) reference module.

    Refines spatial alignment between visible textures and high-contrast
    infrared contours using Float32-safe spatial statistics and a multi-scale
    convolutional head.
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        avg_map = x_fp32.mean(dim=1, keepdim=True)
        max_map = x_fp32.amax(dim=1, keepdim=True)
        spatial_desc = torch.cat([avg_map, max_map], dim=1).to(x.dtype)
        return x * self.gate(self.conv(spatial_desc))


class DCMGFusionNode(nn.Module):
    """Cascaded DECA -> DEPA fusion node with parameter-free identity shortcut.

    The residual identity branch preserves a positive variance floor during
    cold-start optimization and guards against BatchNorm variance collapse
    under mixed-precision (FP16) training.
    """

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7) -> None:
        super().__init__()
        self.deca = DECAGate(channels=channels, reduction=reduction)
        self.depa = DEPAGate(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.deca(x)
        y = self.depa(y)
        # Parameter-free identity residual shortcut for variance stability.
        return x + y


def _self_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    node = DCMGFusionNode(channels=64).to(device).eval()
    dummy = torch.randn(2, 64, 40, 40, device=device)
    with torch.no_grad():
        out_fp32 = node(dummy)
        assert out_fp32.shape == dummy.shape
        assert torch.isfinite(out_fp32).all(), "Non-finite output in FP32 test!"

        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                out_fp16 = node(dummy.half())
            assert out_fp16.shape == dummy.shape
            assert torch.isfinite(out_fp16).all(), "Non-finite output in FP16 test!"
    print(
        f"[OK] DCMGFusionNode self-test passed on {device} | "
        f"input_shape={tuple(dummy.shape)} | output_shape={tuple(out_fp32.shape)}"
    )


if __name__ == "__main__":
    _self_test()
