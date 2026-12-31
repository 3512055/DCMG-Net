# Benchmark Datasets Guide & Original Attribution

> **Important**: To respect copyright and academic integrity, **this repository does NOT redistribute any third-party dataset images or annotations**. Please download the original benchmark datasets directly from their official sources and cite the original authors.

---

## 1. LLVIP (Visible-Infrared Paired Dataset for Low-Light Vision)

- **Official GitHub**: https://github.com/bupt-ai-cz/LLVIP
- **Project Page**: https://bupt-ai-cz.github.io/LLVIP/
- **Paper**: *LLVIP: A visible-infrared paired dataset for low-light vision*, ICCVW 2021
- **DOI**: https://doi.org/10.1109/ICCVW54120.2021.00389

```bibtex
@inproceedings{jia2021llvip,
  title={LLVIP: A visible-infrared paired dataset for low-light vision},
  author={Jia, Xinyu and Zhu, Chuang and Li, Minzhen and Tang, Wenqi and Zhou, Wenli},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW)},
  pages={3489--3497},
  year={2021},
  doi={10.1109/ICCVW54120.2021.00389}
}
```

### Expected Directory Layout
```text
data/llvip/
├── images/
│   ├── visible/
│   │   ├── train/
│   │   └── test/
│   └── infrared/
│       ├── train/
│       └── test/
└── labels/
    ├── train/
    └── test/
```

---

## 2. DroneVehicle (Drone-Based RGB-Infrared Vehicle Detection Dataset)

- **Official GitHub**: https://github.com/VisDrone/DroneVehicle
- **Associated Framework (UA-CMDet)**: https://github.com/SunYM2020/UA-CMDet
- **Paper**: *Drone-based RGB-Infrared Cross-Modality Vehicle Detection via Uncertainty-Aware Learning*, IEEE TCSVT 2022
- **DOI**: https://doi.org/10.1109/TCSVT.2022.3168279

```bibtex
@article{sun2022dronevehicle,
  title={Drone-based RGB-Infrared Cross-Modality Vehicle Detection via Uncertainty-Aware Learning},
  author={Sun, Yiming and Cao, Bing and Zhu, Pengfei and Hu, Qinghua},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  volume={32},
  number={10},
  pages={6700--6713},
  year={2022},
  doi={10.1109/TCSVT.2022.3168279}
}
```

### Expected Directory Layout
```text
data/dronevehicle/
├── images/
│   ├── visible/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── infrared/
│       ├── train/
│       ├── val/
│       └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

---

## 3. Verifying Your Local Dataset Pairing

After downloading and organizing either dataset under `./data/`, run our standalone pairing checker:

```bash
python datasets/verify_dataset.py --root ./data/llvip --splits train test
python datasets/verify_dataset.py --root ./data/dronevehicle --splits train val test
```
