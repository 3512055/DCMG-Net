<div align="center">

# DCMG-Net

**Dual-Branch Cross-Modal Gated Network with Numerically Stable Optimization for Robust Visible-Infrared Object Detection**

[![Paper](https://img.shields.io/badge/IJRSI-Vol.13%20Issue%2010-blue.svg)](https://rsisinternational.org/journals/ijrsi/article.php?id=20050)
[![DOI](https://img.shields.io/badge/DOI-10.51244%2FIJRSI.2026.1310000102-green.svg)](https://doi.org/10.51244/IJRSI.2026.1310000102)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-Available%20on%20Request-orange.svg)](#collaboration--access-to-full-reproduction-artifacts)

*Jianqiang Guo\*¹, Ziyi Chen¹, Junjie Liu¹, Kun Xu², Longxuan Guo³*  
¹ College of Information Engineering, Zhejiang Ocean University  
² College of Naval Architecture and Maritime Affairs, Zhejiang Ocean University  
³ College of Petrochemical Engineering and Environment, Zhejiang Ocean University  
\* Corresponding author: `2023210706231@zjou.edu.cn`

</div>

---

## Overview

**DCMG-Net** addresses two fundamental challenges in all-weather visible–infrared (RGB–IR) multimodal object detection:

1. **Cross-Modal Negative Transfer**: Under asymmetric sensor degradation (e.g., low-light darkness, glare, or thermal blur), naive halfway feature concatenation injects high-variance noise from the degraded modality into the healthy branch. DCMG-Net deploys cascaded **Dual-Enhanced Channel Attention (DECA)** and **Dual-Enhanced Pixel Attention (DEPA)** gating nodes to adaptively down-weight low-SNR channels while preserving high-contrast infrared geometry.
2. **Mixed-Precision (FP16) Numerical Instability**: Deep multimodal fusion layers can suffer arithmetic overflow (`NaN`) and BatchNorm cold-start variance collapse. DCMG-Net integrates **Float32-safe spatial reduction** with a **parameter-free identity residual shortcut** to maintain a positive variance floor.

<p align="center">
  <img src="assets/dcmg_net_architecture.png" alt="DCMG-Net Architecture" width="92%">
</p>

---

## Public Release Scope & Isolation Policy

This repository is a **clean, scoped research release** accompanying our published paper. Open-sourcing inference artifacts does **not** expose internal research manuscripts or private training pipelines.

| Included in This Release | Available Only Upon Request (Private) |
| :--- | :--- |
| Core reference modules (`DECA`, `DEPA`, FP16-safe pooling) | Final pretrained `.pt` checkpoints (`LLVIP` & `DroneVehicle`) |
| Dataset download guide, original citations, & pairing validator | Full dual-branch model definition & training pipeline |
| Sanitized YAML configs (relative paths only) & inference wrapper | Hyperparameter schedules, ablation configs & training logs |
| Benchmark result summary table & architecture figures | Intermediate resume states, unpublished variants & manuscripts |

> **中文说明**：本仓库为论文配套的**隔离式开源展示版**，仅公开核心门控模块参考实现、推理校验入口、结果汇总表与官方数据集引用指南；**最终 `.pt` 权重模型、完整双分支网络训练工程及关键复现步骤文件不直接公开**，如有合作或学术核验需求，请通过页面最下方的邮箱联系获取。**第三方数据集（LLVIP、DroneVehicle）均仅提供原始官方地址与论文引用，不直接二次打包上传。**

---

## Benchmark Results

| Dataset | Method | mAP@50 | mAP@50-95 | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **LLVIP** | Pure RGB Baseline | 89.85% | 52.31% | Single-modality |
| **LLVIP** | Pure IR Baseline | 95.71% | 64.67% | Single-modality |
| **LLVIP** | Naive Halfway Fusion | 94.02% | 60.42% | Concatenation baseline |
| **LLVIP** | **DCMG-Net (Ours)** | **95.02%** | **63.00%** | Weights on request |
| **DroneVehicle** | Pure RGB Baseline | 68.39% | 44.44% | Single-modality |
| **DroneVehicle** | Pure IR Baseline | 78.13% | 55.01% | Single-modality |
| **DroneVehicle** | Naive Halfway Fusion | 66.33% | 45.96% | Concatenation baseline |
| **DroneVehicle** | **DCMG-Net (Ours)** | **76.17%** | **54.75%** | Weights on request (+9.84% vs Naive) |

<p align="center">
  <img src="assets/qualitative_detection_comparison.png" alt="Qualitative Detection Comparison" width="92%">
</p>

---

## Repository Structure

```text
DCMG-Net/
├── assets/                     # Clean paper architecture & qualitative figures
├── configs/                    # Sanitized dataset YAML configs (relative paths)
│   ├── llvip_dual.yaml
│   └── dronevehicle_dual.yaml
├── datasets/                   # Official dataset links, BibTeX & pairing verifier
│   ├── README.md
│   ├── verify_dataset.py
│   └── sample_demo/README.md
├── src/                        # Partial reference code & inference utilities
│   ├── modules/deca_depa_demo.py
│   ├── infer_demo.py
│   └── eval_metrics.py
├── weights/                    # Access policy for final .pt checkpoints (on request)
│   └── README.md
├── CITATION.cff                # GitHub citation metadata
├── THIRD_PARTY_NOTICES.md      # Attribution for datasets & external libraries
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Environment Setup
```bash
git clone https://github.com/3512055/DCMG-Net.git
cd DCMG-Net
pip install -r requirements.txt
```

### 2. Verify Core Reference Module (`DECA` / `DEPA` / FP16 Safety)
```bash
python src/modules/deca_depa_demo.py
```

### 3. Verify & Run Inference (after obtaining `.pt` weights via email)
```bash
python src/infer_demo.py --weights weights/dcmg_net_llvip_best.pt --check-only
python src/infer_demo.py \
  --weights weights/dcmg_net_llvip_best.pt \
  --source path/to/your_image.jpg \
  --imgsz 640 \
  --conf 0.25
```

### 4. Print Benchmark Summary Table
```bash
python src/eval_metrics.py
```

---

## Benchmark Datasets & Proper Attribution

We do **not** redistribute any third-party datasets. Please download them from the original official repositories and cite the corresponding papers:

| Dataset | Official Source | Citation |
| :--- | :--- | :--- |
| **LLVIP** | [bupt-ai-cz/LLVIP](https://github.com/bupt-ai-cz/LLVIP) ([Project Page](https://bupt-ai-cz.github.io/LLVIP/)) | Jia et al., *ICCVW 2021* ([DOI](https://doi.org/10.1109/ICCVW54120.2021.00389)) |
| **DroneVehicle** | [VisDrone/DroneVehicle](https://github.com/VisDrone/DroneVehicle) ([UA-CMDet](https://github.com/SunYM2020/UA-CMDet)) | Sun et al., *IEEE TCSVT 2022* ([DOI](https://doi.org/10.1109/TCSVT.2022.3168279)) |

Full BibTeX entries and directory verification commands are provided in [`datasets/README.md`](datasets/README.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## Related Engineering Ecosystem

- [`dcmg-inference-service`](https://github.com/3512055/dcmg-inference-service): FastAPI inference scaffold with NaN/Inf circuit-breaker guardrails.
- [`dcmg-mcp-vision-agent`](https://github.com/3512055/dcmg-mcp-vision-agent): Deterministic RGB–IR detection MCP Server (FastMCP).
- [`dcmg-multimodal-studio`](https://github.com/3512055/dcmg-multimodal-studio): Interactive visible–infrared comparison studio (FastAPI + React/Vite).
- [`dcmg-qa-benchmark-suite`](https://github.com/3512055/dcmg-qa-benchmark-suite): Evaluation suite & FP16 numerical stability fuzzing tests.

---

## Citation

If you find DCMG-Net useful in your research, please cite:

```bibtex
@article{guo2026dcmgnet,
  title={DCMG-Net: Dual-Branch Cross-Modal Gated Network with Numerically Stable Optimization for Robust Visible-Infrared Object Detection},
  author={Guo, Jianqiang and Chen, Ziyi and Liu, Junjie and Xu, Kun and Guo, Longxuan},
  journal={International Journal of Research and Scientific Innovation (IJRSI)},
  volume={13},
  number={10},
  pages={1321--1337},
  year={2026},
  doi={10.51244/IJRSI.2026.1310000102},
  url={https://rsisinternational.org/journals/ijrsi/article.php?id=20050}
}
```

---

## Collaboration & Access to Full Reproduction Artifacts

This public repository intentionally keeps the **key end-to-end reproduction artifacts private** so that the complete research implementation is not directly redistributed without communication. If you are a **research collaborator, reviewer, or student** who needs any of the following materials for **legitimate academic research or verification**:

- Final trained **`.pt` weight checkpoints** (`dcmg_net_llvip_best.pt` and `dcmg_net_dronevehicle_best.pt`)
- Complete **dual-branch network definition & YAML configuration**
- **Key training pipeline details, hyperparameter recipes, and ablation scripts**

Please reach out via email:

- **Contact Email**: `274871786@qq.com`
- **Suggested Subject**: `[DCMG-Net Request] <Your Name / Affiliation>`
- **Please briefly include**: your name, institution/team, intended usage (academic verification / reproduction / collaboration), and which specific files you need.

> **合作与复现材料获取说明**：本仓库已对关键实验步骤和最终 `.pt` 模型权重做了保护隔离，外部人员无法仅靠公开仓库直接完整复现全部实验。如需获取**最终 `.pt` 权重模型、完整双分支网络结构定义或关键训练复现文件**，请发送邮件至 **`274871786@qq.com`**（注明姓名、单位/学校及研究用途），我会在核实后视情况提供。
