# Third-Party Notices & Dataset Attribution

This repository strictly separates original research release artifacts from third-party datasets and open-source frameworks. **No third-party benchmark datasets or copyrighted images are redistributed in this repository.**

---

## 1. Benchmark Datasets (External Download Only)

### LLVIP (Visible-Infrared Paired Dataset for Low-Light Vision)
- **Authors**: Xinyu Jia, Chuang Zhu, Minzhen Li, Wenqi Tang, Wenli Zhou
- **Official Repository**: https://github.com/bupt-ai-cz/LLVIP
- **Project Page**: https://bupt-ai-cz.github.io/LLVIP/
- **Venue**: IEEE/CVF ICCV Workshops, 2021
- **DOI**: https://doi.org/10.1109/ICCVW54120.2021.00389
- **Usage in DCMG-Net**: Used solely for benchmarking and evaluation under the original authors' terms. Users must download LLVIP directly from the official source.

### DroneVehicle (Drone-Based RGB-Infrared Vehicle Detection Dataset)
- **Authors**: Yiming Sun, Bing Cao, Pengfei Zhu, Qinghua Hu
- **Official Repository**: https://github.com/VisDrone/DroneVehicle
- **Associated Framework (UA-CMDet)**: https://github.com/SunYM2020/UA-CMDet
- **Venue**: IEEE Transactions on Circuits and Systems for Video Technology (TCSVT), Vol. 32, No. 10, 2022
- **DOI**: https://doi.org/10.1109/TCSVT.2022.3168279
- **Usage in DCMG-Net**: Used solely for aerial multimodal vehicle detection benchmarking and evaluation under the original authors' terms. Users must download DroneVehicle directly from the official source.

---

## 2. Open-Source Frameworks & Pretrained Backbones

### Ultralytics YOLO
- **Official Repository**: https://github.com/ultralytics/ultralytics
- **License**: AGPL-3.0 / Enterprise (refer to the official repository for current terms)
- **Note**: Our inference wrapper (`src/infer_demo.py`) calls the installed `ultralytics` package directly without redistributing Ultralytics source code.

### PyTorch
- **Official Website**: https://pytorch.org/
- **License**: BSD-3-Clause

---

## 3. Responsible Reuse
If you use any dataset listed above, **you must cite the original dataset papers** in addition to our paper (`CITATION.cff`).
