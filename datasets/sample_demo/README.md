# Sample Demo Directory

No third-party dataset images are bundled here. To test inference with your own authorized image pair, place aligned visible and infrared images in this directory (e.g., `demo_rgb.jpg` and `demo_ir.jpg`) and run:

```bash
python src/infer_demo.py --weights weights/dcmg_net_llvip_best.pt --source datasets/sample_demo/demo_rgb.jpg
```
