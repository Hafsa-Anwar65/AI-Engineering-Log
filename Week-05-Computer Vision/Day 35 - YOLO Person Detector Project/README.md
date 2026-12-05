# 🧍 YOLO Person Detector · Week 5 Project

Fine-tunes **YOLO11n** into a one-class **person detector**, then evaluates it properly: mAP, per-image error analysis, CPU speed and ONNX export. This is the exact pipeline my EscortBot will run on its own camera frames; here it runs on the public **COCO128** sample so anyone can reproduce it. Part of my [AI Engineering Log](../../README.md).

![Results](./results.png)

## 📊 Results (17 validation images, 46 people)

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|:-:|:-:|:-:|:-:|
| Pretrained YOLO11n, person class only | **0.815** | 0.670 | **0.729** | **0.483** |
| My first fine-tune (default settings, 20 epochs) | 0.268 | 0.438 | 0.321 | 0.126 |
| **Fine-tuned, backbone frozen, LR 0.001, 40 epochs** | 0.689 | **0.674** | 0.669 | 0.359 |

| @ conf 0.25, IoU 0.5 | Found (TP) | Missed (FN) | Ghost boxes (FP) |
|---|:-:|:-:|:-:|
| Pretrained | 27 | 19 | **7** |
| Fine-tuned | **28** | **18** | 14 |

**Speed on CPU (416 px):** about 32 FPS in PyTorch and 34 FPS in ONNX Runtime · `best.pt` 5.5 MB · 2.6M parameters · training took 5.2 min on CPU.

## 🔍 What I learned

1. **My first fine-tune destroyed the model.** With the default settings (every layer training, AdamW at LR 0.002) on only 69 images, mAP50 dropped from 0.73 to **0.32**: the updates wiped out what the pretrained network knew. **Freezing the backbone** (first 10 layers) and **halving the LR** to 0.001 fixed most of it (0.67).
2. **The pretrained model still wins here, and that's expected.** COCO128 images come from COCO's *training* set, which YOLO11n was trained on, with ~64,000 images of people. So its score is optimistic (it has seen these photos: leakage, Week 3) and 69 images can't beat that.
3. **Fine-tuning pays off when my images are different** from COCO: a robot's low camera angle, Gazebo renders, a bank branch's lighting. That's where the same script goes next.
4. **Crowds are the hard part.** The worst images are group scenes: 6 of 12 people missed in one photo, 4 of 11 in another. Small, overlapping people are where detectors fail first.

## 🧠 How it works

1. **Data:** downloads COCO128 (or uses `--data` = my own folder), keeps only `person` boxes, keeps ~30% of people-free images as negatives
2. **Split:** 80/20 train/val with a fixed seed → `data.yaml`
3. **Baseline:** pretrained YOLO11n, validated with `classes=[0]` (person only)
4. **Fine-tune:** 1-class YOLO11n, AdamW, LR 0.001, backbone frozen, early-stopping patience 15
5. **Error analysis:** my own IoU matching (Day 32) per image → TP, FP, FN, hardest images
6. **Deploy check:** FPS on CPU, model size, ONNX export (Day 34)

## 🧩 Week 5 concepts used

| Day | Concept | Where |
|:-:|---|---|
| 29 | YOLO labels, train/val split, data.yaml | `build_person_dataset()` |
| 31 | Pretrained model, freezing layers | `freeze=10`, small LR |
| 32 | IoU, mAP50, mAP50-95, TP/FP/FN | `iou()`, `match()`, validation |
| 33 | Augmentation | Ultralytics' built-in mosaic, flips, HSV jitter |
| 34 | Error analysis, FPS, ONNX | `per_image_errors()`, `fps()`, `export` |

## ▶️ Run it

```bash
pip install ultralytics onnx onnxruntime pytest
python person_detector.py                    # COCO128, ~5 min on a laptop CPU
python person_detector.py --device 0         # on a GPU (Colab)
python person_detector.py --data path/to/my_frames --person-class 0
python -m pytest -v                          # 4 offline tests
```

`--data` expects the usual YOLO layout: `images/` and `labels/` with matching file names.

## 📁 Files

| File | What it is |
|---|---|
| `person_detector.py` | Data prep, baseline, fine-tuning, error analysis, speed, ONNX, plots |
| `test_person_detector.py` | 4 fast tests (no download, no training) |
| `results.png` · `results.json` | Metrics, curves and error counts from my run |
| `data/` · `runs/` · `*.pt` · `*.onnx` | Downloaded data, training runs and weights (all git-ignored) |

> 🔒 My EscortBot camera frames are **not** in this repo: they can contain people's faces. They stay private and only the numbers get posted.

Dataset: [COCO128](https://github.com/ultralytics/assets/releases), a 128-image sample of [COCO](https://cocodataset.org) (CC BY 4.0). Model: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
