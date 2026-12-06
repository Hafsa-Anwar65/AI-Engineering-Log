# 📝 Week 5 · Computer Vision & Object Detection

> My notes, in my own words. One section per day.

**Days this week:**
[Day 29](#-day-29--week-4-review--dataset-split) ·
[Day 30](#-day-30--convolutions-pooling--feature-maps) ·
[Day 31](#-day-31--pretrained-cnns--transfer-learning) ·
[Day 32](#-day-32--object-detection-iou-nms-map--yolo) ·
[Day 33](#-day-33--data-augmentation--the-sim-to-real-gap) ·
[Day 34](#-day-34--error-analysis-speed--onnx) ·
[Day 35](#-day-35--week-5-project-yolo-person-detector) ·
[Day 36](#-day-36--week-5-review--linkedin-post-1)

**Helper:** [`shapes.py`](./shapes.py) makes my synthetic shapes dataset (10 shapes, random size/position/angle + noise). No download, no real people, used on Days 31, 33 and 34.

---

## 📅 Day 29 · Week 4 Review + Dataset Split

**Date:** Nov 29, 2026
**Code:** [`Day 29 - Week 4 Review and Dataset Split.py`](./Day%2029%20-%20Week%204%20Review%20and%20Dataset%20Split.py)

### 1. Week 4 From Memory

```python
opt.zero_grad()            # 1. clear old gradients
loss = loss_fn(model(X), y) # 2-3. forward + loss
loss.backward()            # 4. backprop
opt.step()                 # 5. update
```

30 full-batch steps on digits → **88.9%** held-out accuracy. ✅ I can still write it without looking.

### 2. YOLO Label Format

One `.txt` per image, one line per object:

```text
class  x_center  y_center  width  height      <- all divided by image size, so 0..1
0      0.203125  0.312500  0.093750 0.416667  <- a person at x 100-160, y 50-250 in 640x480
```

| Format | Numbers | Used by |
|---|---|---|
| xyxy | x1, y1, x2, y2 (pixels) | IoU maths, drawing |
| xywh | x1, y1, w, h (pixels) | COCO json |
| cxcywh normalised | centre + size, 0..1 | YOLO `.txt` |

An **empty** label file = an image with nobody in it. Still useful: it teaches the model when *not* to fire.

### 3. Check Labels Before Training

My checker found the one broken label I planted (`width 1.4` → values must be 0..1). Bad labels silently teach the model wrong things, so check first.

### 4. Train/Val Split

```text
images/train  labels/train      48 images
images/val    labels/val        12 images     overlap: 0
data.yaml  ->  path, train, val, names: {0: person}
```

> ⚠️ Frames from the same video are near-copies. Split by **recording session**, not by frame, or validation is leaking (Week 3 lesson).

---

## 📅 Day 30 · Convolutions, Pooling & Feature Maps

**Date:** Nov 30, 2026
**Code:** [`Day 30 - Convolutions Pooling and Feature Maps.py`](./Day%2030%20-%20Convolutions%20Pooling%20and%20Feature%20Maps.py)

### 1. A Convolution

Slide a small filter (kernel) over the image; each output = sum of (patch × kernel).

```text
image: dark | bright        vertical-edge filter      output
0 0 0 9 9 9                 -1 0 1                    0 27 27 0
0 0 0 9 9 9                 -1 0 1                    0 27 27 0
...                         -1 0 1                    big = edge found
```

My NumPy version gave **exactly** PyTorch's `F.conv2d` answer ✅ (PyTorch doesn't flip the kernel, it's really cross-correlation).

### 2. Output Size

**out = (W − K + 2P) / S + 1**

| W | K | P | S | out |
|:-:|:-:|:-:|:-:|:-:|
| 8 | 3 | 0 | 1 | 6 |
| 8 | 3 | 1 | 1 | 8 (same size) |
| 32 | 3 | 1 | 2 | 16 (halved) |
| 224 | 7 | 3 | 2 | 112 (ResNet's first layer) |

### 3. Pooling

2x2 max-pool keeps the strongest value in each window: map gets 4x smaller and small shifts stop mattering.

### 4. Why CNNs Work

| | Weights |
|---|--:|
| Dense layer: 224x224 RGB → 64 units | 9,633,856 |
| Conv layer: 64 filters of 3x3x3 | **1,792** |

- **Weight sharing:** the same small filter is reused everywhere
- **Local patterns:** edges → corners → parts → objects, layer by layer

| On digits | Params | Test acc | Digits shifted 1 px right |
|---|--:|:-:|:-:|
| MLP | 9,610 | 0.981 | 0.469 |
| **CNN** | **6,090** | **0.987** | **0.619** |

Fewer weights, better accuracy, and it copes better with a shifted image (still not perfect: pooling only helps a little).

![Feature maps](./day30_feature_maps.png)

Top: hand-made edge and blur filters. Bottom: 8 filters the CNN **learned by itself** and what each one lights up on a "1". Feature map 6 is all dark: that filter never fires for this image (a "dead" ReLU for this input).

---

## 📅 Day 31 · Pretrained CNNs & Transfer Learning

**Date:** Dec 1, 2026
**Code:** [`Day 31 - Pretrained CNNs and Transfer Learning.py`](./Day%2031%20-%20Pretrained%20CNNs%20and%20Transfer%20Learning.py)

### 1. Reusing a Pretrained Model

```python
resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)  # learned on ImageNet
resnet.fc = nn.Linear(resnet.fc.in_features, 3)                    # new head for MY classes
```

EfficientNet is the same idea; its head is `model.classifier[1]`.

### 2. Three Strategies

| Strategy | What trains | ResNet18 weights trained |
|---|---|--:|
| **Feature extraction** | Only the new head (backbone frozen) | 1,539 (0.0%) |
| **Partial fine-tuning** | Last block + head | 8,395,267 (75.1%) |
| **Full fine-tuning** | Everything, with a small LR | 11,178,051 (100%) |

```python
for p in model.parameters():
    p.requires_grad = False       # freeze
for p in model.fc.parameters():
    p.requires_grad = True        # only the head learns
optimizer = Adam([p for p in model.parameters() if p.requires_grad])
```

### 3. My Experiment

Pretrain a CNN on 3,000 images of 5 shapes, then reuse it for **5 new shapes** (diamond, star, ring, hbar, vbar) with very few examples.

![Transfer learning](./day31_transfer.png)

| Examples per new shape | From scratch | Feature extraction | Fine-tuning |
|:-:|:-:|:-:|:-:|
| 2 | 0.652 | **0.889** | 0.796 |
| 5 | 0.907 | **0.934** | 0.844 |
| 10 | 0.920 | **0.957** | 0.943 |
| 25 | 0.976 | 0.974 | **0.982** |
| 100 | **1.000** | 0.981 | 0.997 |

| Situation | Best choice |
|---|---|
| Tiny dataset | **Feature extraction**: few weights to learn, can't overfit much |
| Medium dataset | **Fine-tuning** with a small LR |
| Lots of data | Scratch catches up; frozen features become the limit |

> 💡 With 2 examples per class, reused features gave **+24 points** over training from scratch. That's why my robot will start from a pretrained YOLO, not from zero.

---

## 📅 Day 32 · Object Detection: IoU, NMS, mAP & YOLO

**Date:** Dec 2, 2026
**Code:** [`Day 32 - Object Detection IoU NMS mAP and YOLO.py`](./Day%2032%20-%20Object%20Detection%20IoU%20NMS%20mAP%20and%20YOLO.py)

**Classification** = what is in the image. **Detection** = what + where (a box per object).

### 1. IoU (Intersection over Union)

**IoU = overlap area / union area**

| Prediction vs truth | IoU |
|---|:-:|
| Perfect | 1.000 |
| Shifted 20 px | 0.667 |
| Covers half the person | 0.500 |
| No overlap | 0.000 |

My IoU = `torchvision.ops.box_iou` ✅. IoU ≥ 0.5 usually counts as a correct detection.

### 2. NMS (Non-Maximum Suppression)

A detector fires many boxes on one person. NMS: take the highest score, delete boxes overlapping it by IoU ≥ 0.5, repeat.

6 raw boxes → kept `[0, 3, 5]`, same as `torchvision.ops.nms` ✅

> ⚠️ Box 5 (score 0.40) was kept: it didn't overlap the others enough. NMS removes **duplicates**; the **confidence threshold** removes weak boxes. You need both.

### 3. Precision, Recall, AP, mAP

| Term | Meaning |
|---|---|
| **TP** | Box matches a real person (IoU ≥ 0.5), each person only once |
| **FP** | Box with no person, or a duplicate |
| **FN** | Person with no box |
| **AP** | Area under the precision-recall curve (sort boxes by confidence, walk down) |
| **mAP50** | Mean AP over classes at IoU 0.5 |
| **mAP50-95** | Average over IoU 0.50, 0.55 ... 0.95: rewards **tight** boxes |

My toy example: **AP@0.5 = 0.800**, **AP@0.5:0.95 = 0.570**: found 4 of 5 people, but some boxes were loose.

![Detection](./day32_detection.png)

### 4. YOLO

**You Only Look Once:** one CNN pass predicts all boxes + classes at once, so it's fast enough for a robot.

Pretrained **YOLO11n** (2.6M params, 80 COCO classes) on the Ultralytics sample bus photo: **4 people + 1 bus** in **87 ms on CPU**. Class 0 = `person`, the one EscortBot cares about.

---

## 📅 Day 33 · Data Augmentation & the Sim-to-Real Gap

**Date:** Dec 3, 2026
**Code:** [`Day 33 - Data Augmentation and Sim-to-Real Gap.py`](./Day%2033%20-%20Data%20Augmentation%20and%20Sim-to-Real%20Gap.py)

### 1. The Problem

My first robot frames come from **Gazebo** (clean, perfect light). The real camera adds noise, blur and bad lighting. I copied that with shapes:

| | What it is |
|---|---|
| **sim** | Clean shapes: what I train on (only 20 per class) |
| **real** | Same shapes + blur + dim/washed-out contrast + sensor noise |

### 2. Augmentation

Make new, slightly different training images every epoch:

```python
train_aug = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    v2.ColorJitter(brightness=0.5, contrast=0.6),
    v2.RandomApply([v2.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.5),
    AddNoise(0.25),
])
```

Rules:
- Augment **training data only**, never validation/test
- The augmented image must keep its label (flip a "b" and it becomes a "d")

### 3. Results

![Augmentation](./day33_augmentation.png)

| 20 sim images/class | Sim test | Real test | Gap |
|---|:-:|:-:|:-:|
| No augmentation | **0.850** | 0.178 | 0.672 |
| With augmentation | 0.679 | **0.395** | **0.284** |

| Sim images/class | No aug (real test) | Aug (real test) |
|:-:|:-:|:-:|
| 5 | 0.184 | 0.412 |
| 20 | 0.178 | 0.395 |
| 100 | 0.177 | **0.638** |

> 💡 **More sim data alone did nothing** for the real camera (stuck at ~18%, close to guessing with 10 classes). Augmentation more than doubled it, and grew with more data. The cost: lower sim accuracy, because training got harder (it needs more epochs).

The real fix for EscortBot: augment **and** label some real camera frames.

---

## 📅 Day 34 · Error Analysis, Speed & ONNX

**Date:** Dec 4, 2026
**Code:** [`Day 34 - Error Analysis Speed and ONNX Export.py`](./Day%2034%20-%20Error%20Analysis%20Speed%20and%20ONNX%20Export.py)

### 1. Error Analysis

Small CNN on 10 shapes: **93.7%** test accuracy. Per class:

| Worst classes | Accuracy | Mostly confused with |
|---|:-:|---|
| triangle | 0.71 | square (28 times) |
| square | 0.79 | circle (20 times) |

Most confident mistake: **88% sure** a square was a circle. Looking at the images: small, noisy squares really do look round at 28x28. That's a **pattern**, not bad labels, so the fix is more resolution or more examples of small shapes.

![Error analysis](./day34_error_analysis.png)

| Step | Question |
|---|---|
| Confusion matrix | Which classes get mixed up? |
| Per-class accuracy | Is one class dragging the average down? |
| Confident mistakes | Wrong labels? Hard cases? A pattern? |

### 2. Speed

| Model | Params | Size | Test acc | FPS (batch 1, CPU) |
|---|--:|--:|:-:|--:|
| **Small CNN** | 23,946 | 0.10 MB | **0.937** | ~5,500 |
| Big CNN | 372,234 | 1.49 MB | 0.847 | ~1,250 |
| Small CNN in **ONNX Runtime** | 23,946 | 0.10 MB | same | **~29,000** |

- **Bigger is not always better:** 15x the parameters, 4x slower and *worse* with the same 20 epochs
- A robot camera sends **one frame at a time**, so batch-1 latency matters, not batch-32 throughput
- Size on disk ≈ params × 4 bytes (float32)

### 3. ONNX

```python
torch.onnx.export(model, example_input, "model.onnx",
                  input_names=["image"], output_names=["logits"],
                  dynamic_axes={"image": {0: "batch"}})
session = onnxruntime.InferenceSession("model.onnx")
session.run(None, {"image": batch.numpy()})
```

- One file with the graph + weights, runs **without PyTorch** (ONNX Runtime, OpenCV, TensorRT, phones)
- Max difference vs PyTorch: **1.5e-05**, same predictions ✅
- About **5x faster** here for a tiny model on CPU

---

## 📅 Day 35 · Week 5 Project: YOLO Person Detector

**Date:** Dec 5, 2026
**Code:** [`Day 35 - YOLO Person Detector Project/`](./Day%2035%20-%20YOLO%20Person%20Detector%20Project/)

### 1. The Pipeline

```text
dataset -> keep only 'person' -> train/val split (seed) -> data.yaml
       -> baseline: pretrained YOLO11n (person only)
       -> fine-tune 1-class YOLO11n -> mAP + per-image errors -> FPS + ONNX
```

Run on COCO128 (public, 128 images): **69 train / 17 val images**, 46 people in val.

```python
model = YOLO("yolo11n.pt")
model.train(data="data.yaml", epochs=40, imgsz=416, freeze=10, lr0=0.001,
            optimizer="AdamW", patience=15)
```

### 2. Results

![Day 35 results](./Day%2035%20-%20YOLO%20Person%20Detector%20Project/results.png)

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|:-:|:-:|:-:|:-:|
| Pretrained, person only | **0.815** | 0.670 | **0.729** | **0.483** |
| First fine-tune (defaults) | 0.268 | 0.438 | 0.321 | 0.126 |
| **Fine-tuned, frozen backbone** | 0.689 | **0.674** | 0.669 | 0.359 |

~32 FPS on CPU at 416 px (34 FPS in ONNX Runtime), 5.5 MB, 5.2 min to train on CPU.

### 3. What Went Wrong, and Why

| Problem | Why | Fix |
|---|---|---|
| First fine-tune: mAP50 0.73 → **0.32** | All 2.6M weights updated on 69 images = forgot what it knew | `freeze=10` (backbone) + LR 0.001 |
| Pretrained still beats my fine-tune | COCO128 is from COCO's **train** set: YOLO11n has already seen these photos (leakage!) and ~64k images of people | Nothing to fix: the real test is my **own** frames |
| Missed people in crowds | Small, overlapping people (6 of 12 missed in one photo) | Higher `imgsz`, more crowd examples |
| More ghost boxes (7 → 14) | Fewer, noisier examples of "not a person" | More negative images, tune the confidence threshold |

> 💡 **Fine-tuning is not automatically better.** It helps when my images look different from what the model was trained on (robot height, Gazebo, bank lighting). On data the model already knows, a careful baseline is hard to beat, so **always measure the baseline first**.

### 4. Next for EscortBot

Same script, my own frames: `python person_detector.py --data <my frames>`. The frames stay private (they show people); only the numbers get posted.

### 🛠️ What I Built This Week

| Day | Built |
|---|---|
| 29 | YOLO label converter + checker, seeded train/val split, `data.yaml` |
| 30 | Convolution from scratch (= PyTorch), output-size formula, CNN vs MLP, feature maps |
| 31 | Feature extraction vs fine-tuning vs scratch: +24 points with 2 examples per class |
| 32 | IoU, NMS and AP from scratch (all match torchvision), pretrained YOLO11n |
| 33 | Augmentation pipeline; sim-to-real gap 0.67 → 0.28 |
| 34 | Error analysis, CPU FPS, model size, ONNX export (5x faster) |
| 35 | 🛠️ YOLO person detector: fine-tuning, mAP, per-image errors, ONNX, 4 tests |

---

## 📅 Day 36 · Week 5 Review + LinkedIn Post #1

**Date:** Dec 6, 2026
**Code:** [`Day 36 - Week 5 Review.py`](./Day%2036%20-%20Week%205%20Review.py)

### 1. From Memory: 6/6 ✅

Rewrote without looking, each checked against PyTorch/torchvision: conv output size, conv2d, YOLO label → pixel box, IoU, NMS, freezing a backbone.

### 2. Interview Answers

| Question | My answer |
|---|---|
| Why CNNs for images? | Weight sharing + local filters: far fewer weights, same edge filter works anywhere |
| Feature extraction or fine-tuning? | Tiny data → freeze backbone, train head. More data → fine-tune all, small LR |
| What is mAP50-95? | AP averaged over IoU 0.50 to 0.95: rewards tight boxes |
| NMS vs confidence threshold? | NMS removes duplicates; threshold removes weak boxes. Need both |
| Sim-to-real gap? | Augment + label some real frames. More sim data alone did nothing |

### 3. Week 5 Scoreboard

| Day | Experiment | Result |
|:-:|---|---|
| 30 | CNN vs MLP on digits | 0.987 vs 0.981, with 6,090 vs 9,610 weights |
| 31 | Transfer, 2 examples per class | Feature extraction 0.889 vs scratch 0.652 |
| 33 | Sim-to-real gap, 20 images/class | 0.672 → 0.284 with augmentation |
| 34 | Small CNN in ONNX Runtime | ~5x faster, same predictions |
| 35 | YOLO11n person detector | mAP50 0.669 (pretrained 0.729), 32 FPS on CPU |

### 4. LinkedIn Post #1

> 5 weeks into my AI Engineering Log, and this week I trained my first object detector. 👁️
>
> The plan was simple: fine-tune YOLO11n to detect people, the first thing my robot EscortBot needs to see.
>
> My first attempt made the model WORSE. mAP50 dropped from 0.73 to 0.32. Training every layer on just 69 images wiped out what the pretrained network already knew. Freezing the backbone and lowering the learning rate brought it back to 0.67.
>
> And the pretrained model still won. Why? Those test photos come from COCO, the same dataset YOLO was trained on. It had already seen them.
>
> What else I learned this week:
> 🔹 Reusing a pretrained CNN beat training from scratch by 24 points with only 2 examples per class
> 🔹 Training only on clean "simulation" images gave 18% on noisy "camera" images. Augmentation more than doubled it
> 🔹 A model 15x bigger was 4x slower AND less accurate
> 🔹 Exporting to ONNX made inference ~5x faster with the same predictions
> 🔹 I wrote IoU, NMS and mAP from scratch and checked them against torchvision
>
> Biggest lesson: fine-tuning is not automatically better. Measure the baseline first.
>
> Next week: ROS 2, so this detector can run on the robot.
>
> Code + notes: github.com/Hafsa-Anwar65/AI-Engineering-Log
>
> #AIEngineering #ComputerVision #YOLO #PyTorch #Robotics #LearningInPublic

📸 Attach: `Day 35 - YOLO Person Detector Project/results.png`

---
