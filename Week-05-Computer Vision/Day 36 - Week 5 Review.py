"""
Day 36 · Week 5 review: computer vision from memory + my results in one place

1. Rewrite the key Week 5 functions without looking, and check them
2. Five quick questions I should be able to answer in an interview
3. Week 5 scoreboard, read from my project's results.json
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.ops import box_iou, nms

HERE = Path(__file__).parent
passed = 0


def check(name, ok):
    global passed
    passed += bool(ok)
    print(f"  {'✅' if ok else '❌'} {name}")


# ------------------------------------------------------------
# 1. From memory
# ------------------------------------------------------------
print("=== 1. Week 5 from memory ===")


def conv_out(w, k, p, s):                        # Day 30
    return (w - k + 2 * p) // s + 1


def conv2d(img, ker):                            # Day 30
    kh, kw = ker.shape
    return np.array([[np.sum(img[i:i + kh, j:j + kw] * ker)
                      for j in range(img.shape[1] - kw + 1)]
                     for i in range(img.shape[0] - kh + 1)])


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):    # Day 29
    return [(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h]


def iou(a, b):                                   # Day 32
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def my_nms(boxes, scores, thr=0.5):              # Day 32
    order, keep = sorted(range(len(boxes)), key=lambda i: -scores[i]), []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) < thr]
    return keep


x = nn.Conv2d(3, 8, 7, stride=2, padding=3)(torch.zeros(1, 3, 224, 224))
check("conv output size formula = PyTorch", conv_out(224, 7, 3, 2) == x.shape[-1])

img, ker = np.random.rand(6, 6), np.random.rand(3, 3)
ref = torch.nn.functional.conv2d(torch.tensor(img)[None, None], torch.tensor(ker)[None, None])[0, 0]
check("conv2d by hand = PyTorch", np.allclose(conv2d(img, ker), ref.numpy()))

check("YOLO label -> pixel box", yolo_to_xyxy(0.5, 0.5, 0.25, 0.5, 640, 480) == [240, 120, 400, 360])

a, b = [0, 0, 10, 10], [5, 5, 15, 15]
check("IoU = torchvision", abs(iou(a, b) - box_iou(torch.tensor([a]).float(), torch.tensor([b]).float()).item()) < 1e-6)

boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [21, 19, 31, 29]]
scores = [0.9, 0.8, 0.7, 0.95]
check("NMS = torchvision", my_nms(boxes, scores) == nms(torch.tensor(boxes).float(), torch.tensor(scores), 0.5).tolist())

frozen = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 26 * 26, 5))
for p in frozen[0].parameters():
    p.requires_grad = False
trainable = sum(p.numel() for p in frozen.parameters() if p.requires_grad)
check("freezing leaves only the head trainable (Day 31)", trainable == 8 * 26 * 26 * 5 + 5)
print(f"Score: {passed}/6")

# ------------------------------------------------------------
# 2. Interview questions
# ------------------------------------------------------------
print("\n=== 2. Can I answer these? ===")
QA = [
    ("Why do CNNs beat MLPs on images?",
     "Weight sharing + local filters: far fewer weights, and the same edge filter works anywhere in the image."),
    ("Feature extraction or fine-tuning?",
     "Tiny dataset -> freeze the backbone, train the head. More data -> fine-tune everything with a small LR."),
    ("What is mAP50-95?",
     "AP averaged over IoU thresholds 0.50 to 0.95, so it rewards tight boxes, not just roughly-right ones."),
    ("NMS vs confidence threshold?",
     "NMS removes duplicate boxes on the same object; the threshold removes weak boxes. You need both."),
    ("How do you close the sim-to-real gap?",
     "Augment (noise, blur, lighting, geometry) and label some real frames. More sim data alone did nothing for me."),
]
for q, a in QA:
    print(f"Q: {q}\n   {a}")

# ------------------------------------------------------------
# 3. Week 5 scoreboard
# ------------------------------------------------------------
print("\n=== 3. Week 5 scoreboard ===")
rows = [
    ("Day 30", "CNN vs MLP on digits", "0.987 vs 0.981 test acc, 6,090 vs 9,610 weights"),
    ("Day 31", "Transfer, 2 examples per class", "feature extraction 0.889 vs scratch 0.652"),
    ("Day 33", "Sim-to-real gap (20 imgs/class)", "0.672 -> 0.284 with augmentation"),
    ("Day 34", "Small CNN in ONNX Runtime", "~5x faster than PyTorch, same predictions"),
]
results = HERE / "Day 35 - YOLO Person Detector Project" / "results.json"
if results.exists():
    r = json.loads(results.read_text())
    rows.append(("Day 35", "YOLO11n person detector",
                 f"mAP50 {r['finetuned']['mAP50']:.3f} (pretrained {r['baseline']['mAP50']:.3f}), "
                 f"{r['fps']['PyTorch']:.0f} FPS on CPU"))
for day, what, result in rows:
    print(f"  {day} | {what:32s} | {result}")
