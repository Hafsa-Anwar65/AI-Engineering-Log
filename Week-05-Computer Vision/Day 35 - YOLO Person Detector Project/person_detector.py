"""
Day 35 · Week 5 Project: fine-tune a small YOLO to detect people

Pipeline (the same one my EscortBot will use on its own camera frames):
  1. Get a labelled dataset (default: COCO128 from Ultralytics, 128 images)
  2. Keep only the 'person' class, split train/val with a fixed seed
  3. Baseline: the pretrained YOLO11n, person class only
  4. Fine-tune YOLO11n as a 1-class person detector (backbone frozen, small LR)
  5. Evaluate: precision, recall, mAP50, mAP50-95
  6. Error analysis per image: missed people (FN) and ghost boxes (FP)
  7. Speed: FPS on my laptop CPU, model size, ONNX export

    python person_detector.py                    # COCO128, 40 epochs, backbone frozen
    python person_detector.py --epochs 50        # longer
    python person_detector.py --data D:/frames   # my own frames: images/ + labels/ (YOLO format)

Everything it downloads or creates goes into data/ and runs/ (both git-ignored).
"""
import argparse
import csv
import json
import random
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
RUNS = HERE / "runs"
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
PERSON = 0          # 'person' is class 0 in COCO


# ------------------------------------------------------------
# Data
# ------------------------------------------------------------
def download_coco128(dest: Path = DATA) -> Path:
    """Download + unzip COCO128 once. Returns the folder with images/ and labels/."""
    root = dest / "coco128"
    if not (root / "images").exists():
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = dest / "coco128.zip"
        print("Downloading COCO128 (~7 MB)...")
        urllib.request.urlretrieve(COCO128_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
        zip_path.unlink()
    return root


def person_lines(label_text: str, person_class: int = PERSON) -> list[str]:
    """Keep only person boxes and give them class 0 in a 1-class dataset."""
    out = []
    for row in label_text.splitlines():
        parts = row.split()
        if len(parts) == 5 and int(parts[0]) == person_class:
            out.append("0 " + " ".join(parts[1:]))
    return out


def find_pairs(root: Path) -> list[tuple[Path, Path | None]]:
    """(image, label) pairs from root/images/** and root/labels/** (YOLO layout)."""
    pairs = []
    for img in sorted((root / "images").rglob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        rel = img.relative_to(root / "images").with_suffix(".txt")
        lbl = root / "labels" / rel
        pairs.append((img, lbl if lbl.exists() else None))
    return pairs


def build_person_dataset(src_root: Path, out: Path, val_fraction=0.2, seed=42,
                         keep_negatives=0.3, person_class: int = PERSON) -> dict:
    """Write a 1-class YOLO dataset to `out` and return counts.

    Images without people are kept as negatives (a share of them), so the model
    also learns when NOT to fire.
    """
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(seed)
    items = []
    for img, lbl in find_pairs(src_root):
        lines = person_lines(lbl.read_text(), person_class) if lbl else []
        if lines or rng.random() < keep_negatives:
            items.append((img, lines))
    rng.shuffle(items)                                     # fixed seed = same split every run
    n_val = max(1, round(len(items) * val_fraction))
    counts = {}
    for split, chunk in (("val", items[:n_val]), ("train", items[n_val:])):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for img, lines in chunk:
            shutil.copy(img, out / "images" / split / img.name)
            (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines))
        counts[split] = {"images": len(chunk), "people": sum(len(l) for _, l in chunk),
                         "empty": sum(1 for _, l in chunk if not l)}
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    return counts


# ------------------------------------------------------------
# Error analysis helpers (Day 32 IoU + greedy matching)
# ------------------------------------------------------------
def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds: list, gts: list, iou_threshold=0.5) -> tuple[int, int, int]:
    """preds: [(score, box)], gts: [box] in xyxy pixels -> (TP, FP, FN)."""
    used = [False] * len(gts)
    tp = 0
    for _, box in sorted(preds, key=lambda p: p[0], reverse=True):
        best, j = 0.0, -1
        for k, g in enumerate(gts):
            if not used[k]:
                v = iou(box, g)
                if v > best:
                    best, j = v, k
        if best >= iou_threshold:
            used[j] = True
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def yolo_to_xyxy(line: str, w: int, h: int):
    _, cx, cy, bw, bh = map(float, line.split())
    return [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


def per_image_errors(model, dataset: Path, person_class: int, conf=0.25) -> list[dict]:
    rows = []
    for img in sorted((dataset / "images" / "val").glob("*")):
        r = model.predict(img, conf=conf, classes=[person_class], verbose=False)[0]
        h, w = r.orig_shape
        lbl = (dataset / "labels" / "val" / (img.stem + ".txt")).read_text().splitlines()
        gts = [yolo_to_xyxy(l, w, h) for l in lbl if l.strip()]
        preds = list(zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()))
        tp, fp, fn = match(preds, gts)
        rows.append({"image": img.name, "people": len(gts), "tp": tp, "fp": fp, "fn": fn})
    return rows


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def metrics_dict(m) -> dict:
    b = m.box
    return {"precision": float(b.mp), "recall": float(b.mr), "mAP50": float(b.map50), "mAP50-95": float(b.map)}


def fps(model, images: list[Path], imgsz: int, runs: int = 3) -> float:
    model.predict(images[0], imgsz=imgsz, verbose=False)          # warm-up
    t0 = time.perf_counter()
    for _ in range(runs):
        for img in images:
            model.predict(img, imgsz=imgsz, verbose=False)
    return runs * len(images) / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="my own dataset root with images/ and labels/ (YOLO format)")
    ap.add_argument("--person-class", type=int, default=PERSON, help="class id of person in --data labels")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--freeze", type=int, default=10, help="freeze the first N layers (10 = the backbone)")
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--device", default=None, help="'cpu', '0' for GPU; default = auto")
    args = ap.parse_args()

    from ultralytics import YOLO

    src = args.data if args.data else download_coco128()
    dataset = DATA / "person_dataset"
    counts = build_person_dataset(src, dataset, person_class=args.person_class)
    print("Dataset:", json.dumps(counts))
    yaml = dataset / "data.yaml"
    val_kw = dict(data=str(yaml), imgsz=args.imgsz, batch=8, plots=False, verbose=False,
                  project=str(RUNS), exist_ok=True)

    # 1. Baseline: pretrained YOLO11n, only its 'person' predictions
    base = YOLO("yolo11n.pt")
    base_m = metrics_dict(base.val(**val_kw, classes=[0], name="baseline"))
    print("Baseline (pretrained, person only):", {k: round(v, 3) for k, v in base_m.items()})

    # 2. Fine-tune as a 1-class person detector
    model = YOLO("yolo11n.pt")
    t0 = time.time()
    model.train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=8, seed=0, workers=0,
                plots=False, project=str(RUNS), name="finetune", exist_ok=True, verbose=False,
                device=args.device, patience=15, freeze=args.freeze, lr0=args.lr0,
                optimizer="AdamW", warmup_epochs=1)
    train_minutes = (time.time() - t0) / 60
    best = YOLO(RUNS / "finetune" / "weights" / "best.pt")
    tuned_m = metrics_dict(best.val(**val_kw, name="finetuned"))
    print(f"Fine-tuned ({train_minutes:.1f} min):", {k: round(v, 3) for k, v in tuned_m.items()})

    # 3. Error analysis
    rows_base = per_image_errors(base, dataset, person_class=0)
    rows_tuned = per_image_errors(best, dataset, person_class=0)
    tot = lambda rows, k: sum(r[k] for r in rows)
    for name, rows in (("baseline", rows_base), ("fine-tuned", rows_tuned)):
        print(f"{name:10s} @conf 0.25: TP {tot(rows, 'tp')} · FP {tot(rows, 'fp')} · FN {tot(rows, 'fn')}"
              f" of {tot(rows, 'people')} people")
    worst = sorted(rows_tuned, key=lambda r: r["fn"] + r["fp"], reverse=True)[:5]
    print("Hardest val images:", ", ".join(f"{r['image']} (missed {r['fn']}/{r['people']}, ghost {r['fp']})"
                                           for r in worst))

    # 4. Speed + size + ONNX
    val_images = sorted((dataset / "images" / "val").glob("*"))[:10]
    speed = {"PyTorch": fps(best, val_images, args.imgsz)}
    pt_mb = (RUNS / "finetune" / "weights" / "best.pt").stat().st_size / 1e6
    onnx_path = Path(best.export(format="onnx", imgsz=args.imgsz, verbose=False))
    speed["ONNX"] = fps(YOLO(onnx_path, task="detect"), val_images, args.imgsz)
    print(f"Size: best.pt {pt_mb:.1f} MB · best.onnx {onnx_path.stat().st_size / 1e6:.1f} MB")
    print(f"CPU speed at {args.imgsz}px: " + " · ".join(f"{k} {v:.1f} FPS" for k, v in speed.items()))

    summary = {"dataset": counts, "epochs": args.epochs, "imgsz": args.imgsz,
               "freeze": args.freeze, "lr0": args.lr0,
               "train_minutes": round(train_minutes, 1), "baseline": base_m, "finetuned": tuned_m,
               "errors": {"baseline": {k: tot(rows_base, k) for k in ("people", "tp", "fp", "fn")},
                          "finetuned": {k: tot(rows_tuned, k) for k in ("people", "tp", "fp", "fn")}},
               "hardest": worst, "fps": speed, "size_mb": {"pt": pt_mb, "onnx": onnx_path.stat().st_size / 1e6}}
    (HERE / "results.json").write_text(json.dumps(summary, indent=2))
    plot(summary, RUNS / "finetune" / "results.csv")
    return summary


def plot(summary: dict, results_csv: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    keys = ["precision", "recall", "mAP50", "mAP50-95"]
    x = range(len(keys))
    for off, (name, colour) in zip((-0.2, 0.2), (("baseline", "#999999"), ("finetuned", "#0F766E"))):
        vals = [summary[name][k] for k in keys]
        ax.bar([i + off for i in x], vals, 0.4, label="pretrained (person only)" if name == "baseline"
               else "fine-tuned 1-class", color=colour)
        for i, v in zip(x, vals):
            ax.text(i + off, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels(keys); ax.set_ylim(0, 1.05)
    ax.set_title("Validation metrics"); ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    rows = list(csv.DictReader(results_csv.open()))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    ep = [int(float(r["epoch"])) for r in rows]
    ax.plot(ep, [float(r["train/box_loss"]) for r in rows], label="train box loss", color="#0F766E")
    ax.plot(ep, [float(r["val/box_loss"]) for r in rows], label="val box loss", color="#E4572E")
    ax2 = ax.twinx()
    ax2.plot(ep, [float(r["metrics/mAP50(B)"]) for r in rows], "--", label="val mAP50", color="#444444")
    ax2.set_ylim(0, 1); ax2.set_ylabel("mAP50")
    ax.set_xlabel("epoch"); ax.set_ylabel("box loss"); ax.set_title("Fine-tuning curves")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)

    ax = axes[2]
    e = summary["errors"]
    cats = ["tp", "fn", "fp"]
    labels = ["found (TP)", "missed (FN)", "ghost boxes (FP)"]
    for off, (name, colour) in zip((-0.2, 0.2), (("baseline", "#999999"), ("finetuned", "#0F766E"))):
        vals = [e[name][c] for c in cats]
        ax.bar([i + off for i in range(3)], vals, 0.4, color=colour,
               label="pretrained" if name == "baseline" else "fine-tuned")
        for i, v in enumerate(vals):
            ax.text(i + off, v + 0.5, str(v), ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_title(f"Per-box errors @ conf 0.25, IoU 0.5 ({e['finetuned']['people']} people in val)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "results.png", dpi=120)
    print("Saved results.png and results.json")


if __name__ == "__main__":
    main()
