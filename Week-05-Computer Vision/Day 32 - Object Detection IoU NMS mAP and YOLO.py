"""
Day 32 · Object detection: boxes, IoU, NMS, mAP; the YOLO family

1. Box formats and converting between them
2. IoU from scratch (checked against torchvision)
3. NMS from scratch (checked against torchvision)
4. Precision, recall, AP and mAP from scratch
5. Running a pretrained YOLO and reading its output
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.ops import box_iou, nms

HERE = Path(__file__).parent

# ------------------------------------------------------------
# 1. Box formats
# ------------------------------------------------------------
print("=== 1. Box formats ===")
# xyxy : x1, y1, x2, y2          (corners, pixels)     <- what I compute IoU with
# xywh : x1, y1, width, height    (COCO json)
# cxcywh normalised 0..1          (YOLO .txt labels, Day 29)


def xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def yolo_to_xyxy(b, img_w, img_h):
    cx, cy, w, h = b
    return [(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h]


print("COCO [100, 50, 60, 200]      -> xyxy", xywh_to_xyxy([100, 50, 60, 200]))
print("YOLO [0.2, 0.3, 0.1, 0.4] in 640x480 -> xyxy", [round(v, 1) for v in yolo_to_xyxy([0.2, 0.3, 0.1, 0.4], 640, 480)])

# ------------------------------------------------------------
# 2. IoU = overlap area / union area
# ------------------------------------------------------------
print("\n=== 2. IoU ===")


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


truth = [100, 100, 200, 300]
for name, guess in [("perfect", [100, 100, 200, 300]), ("shifted 20px", [120, 100, 220, 300]),
                    ("half the person", [100, 100, 200, 200]), ("no overlap", [300, 100, 400, 300])]:
    mine = iou(truth, guess)
    ref = box_iou(torch.tensor([truth], dtype=torch.float), torch.tensor([guess], dtype=torch.float)).item()
    print(f"{name:16s} IoU {mine:.3f} (torchvision {ref:.3f})")
print("Rule of thumb: IoU >= 0.5 counts as a correct detection (mAP50)")

# ------------------------------------------------------------
# 3. Non-maximum suppression
# ------------------------------------------------------------
print("\n=== 3. NMS ===")
# A detector fires many overlapping boxes for one person. NMS keeps the best
# box and deletes the ones that overlap it too much, then repeats.
boxes = [[100, 100, 200, 300], [105, 95, 205, 305], [98, 110, 195, 290],   # person A
         [300, 120, 380, 300], [310, 115, 385, 310],                       # person B
         [150, 120, 330, 280]]                                             # a bad box in between
scores = [0.92, 0.85, 0.70, 0.88, 0.60, 0.40]


def my_nms(boxes, scores, iou_threshold=0.5):
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) < iou_threshold]
    return keep


mine = my_nms(boxes, scores)
ref = nms(torch.tensor(boxes, dtype=torch.float), torch.tensor(scores), 0.5).tolist()
print(f"{len(boxes)} raw boxes -> kept {mine} (torchvision {ref})")

# ------------------------------------------------------------
# 4. Precision, recall, AP, mAP
# ------------------------------------------------------------
print("\n=== 4. AP from scratch ===")


def average_precision(preds, gts, iou_threshold=0.5):
    """preds: list of (image_id, score, box). gts: dict image_id -> list of boxes.

    Sort predictions by confidence; each one is a TP if it matches a not-yet-
    matched ground truth with IoU >= threshold, else an FP. AP = area under
    the precision-recall curve (all-point interpolation, like COCO/VOC).
    """
    n_gt = sum(len(v) for v in gts.values())
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for img, _, box in sorted(preds, key=lambda p: p[1], reverse=True):
        ious = [iou(box, g) for g in gts.get(img, [])]
        j = int(np.argmax(ious)) if ious else -1
        if j >= 0 and ious[j] >= iou_threshold and not used[img][j]:
            used[img][j] = True
            tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp)
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = cum_tp / n_gt
    precision = cum_tp / (cum_tp + cum_fp)
    # make precision never go up as recall goes down, then sum the area
    r = np.concatenate([[0], recall, [1]])
    p = np.concatenate([[1], precision, [0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1])), recall, precision


gts = {"img1": [[100, 100, 200, 300], [300, 120, 380, 300]],
       "img2": [[50, 60, 120, 250]],
       "img3": [[200, 80, 260, 260], [400, 90, 470, 280]]}
preds = [("img1", 0.95, [102, 98, 198, 305]), ("img1", 0.90, [305, 125, 382, 296]),
         ("img1", 0.30, [150, 120, 330, 280]),                        # false positive
         ("img2", 0.80, [60, 80, 125, 245]),
         ("img3", 0.70, [205, 85, 255, 262]),
         ("img3", 0.45, [430, 90, 500, 280]),                         # too far off (IoU < 0.5)
         ("img3", 0.20, [10, 10, 60, 60])]                            # false positive

ap50, rec, prec = average_precision(preds, gts, 0.5)
print(f"AP@0.5 = {ap50:.3f}   (5 people, found 4 with IoU >= 0.5)")
aps = [average_precision(preds, gts, t)[0] for t in np.arange(0.5, 0.96, 0.05)]
print(f"AP@0.5:0.95 = {np.mean(aps):.3f}  (average over IoU 0.50, 0.55 ... 0.95: rewards tight boxes)")
print("mAP = the mean of AP over all classes. With one class (person), mAP = AP.")

# ------------------------------------------------------------
# 5. A pretrained YOLO
# ------------------------------------------------------------
print("\n=== 5. Pretrained YOLO ===")
# YOLO = "You Only Look Once": one CNN pass predicts boxes + classes for the
# whole image at once (fast, good for robots). Ultralytics YOLO11n = the
# nano version: ~2.6M parameters, trained on COCO's 80 classes.
try:
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS

    model = YOLO("yolo11n.pt")                          # downloads ~5 MB the first time
    result = model(ASSETS / "bus.jpg", conf=0.25, verbose=False)[0]
    print(f"Image {result.orig_shape[1]}x{result.orig_shape[0]}, {len(result.boxes)} detections, "
          f"{result.speed['inference']:.0f} ms inference on CPU")
    for box, c, s in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        print(f"  {result.names[int(c)]:8s} {s:.2f}  [{', '.join(f'{v:.0f}' for v in box)}]")
    people = int((result.boxes.cls == 0).sum())
    print(f"People found: {people}. Class 0 in COCO is 'person', the one my robot cares about.")
except Exception as err:
    print("Install ultralytics to run this part: pip install ultralytics |", type(err).__name__, err)

# ------------------------------------------------------------
# Plot: IoU examples, NMS before/after, PR curve
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
ax = axes[0]
for k, (guess, colour) in enumerate([([120, 100, 220, 300], "#E4572E"), ([100, 100, 200, 200], "#F7B32B")]):
    off = k * 280
    ax.add_patch(patches.Rectangle((truth[0] + off, truth[1]), 100, 200, fill=False, lw=2, color="#0F766E"))
    ax.add_patch(patches.Rectangle((guess[0] + off, guess[1]), guess[2] - guess[0], guess[3] - guess[1],
                                   fill=False, lw=2, ls="--", color=colour))
    ax.text(110 + off, 330, f"IoU {iou(truth, guess):.2f}", fontsize=11)
ax.set_xlim(60, 560); ax.set_ylim(350, 60); ax.set_title("IoU: truth (solid) vs prediction (dashed)")
ax.set_aspect("equal")

ax = axes[1]
for i, b in enumerate(boxes):
    kept = i in mine
    ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   lw=2.5 if kept else 1, ls="-" if kept else ":",
                                   color="#0F766E" if kept else "#999999"))
    ax.text(b[0], b[1] - 4, f"{scores[i]:.2f}", fontsize=8, color="#0F766E" if kept else "#777777")
ax.set_xlim(80, 400); ax.set_ylim(330, 80); ax.set_aspect("equal")
ax.set_title("NMS: kept (solid) vs removed (dotted)")

ax = axes[2]
ax.step(np.concatenate([[0], rec]), np.concatenate([[1], prec]), where="post", color="#0F766E")
ax.fill_between(np.concatenate([[0], rec]), np.concatenate([[1], prec]), step="post", alpha=0.15, color="#0F766E")
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
ax.set_title(f"Precision-recall curve · AP@0.5 = {ap50:.2f}")
fig.tight_layout()
fig.savefig(HERE / "day32_detection.png", dpi=110)
print("\nSaved day32_detection.png")
