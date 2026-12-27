"""Train and evaluate on Kaggle. Outputs land in /kaggle/working.

Run order: download HERIDAL, split full photos, tile, train the tiled model and
a no-tiling baseline, pick the threshold on validation, report on test.
"""
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

from sar.data import build_datasets, open_photo, read_heridal
from sar.metrics import evaluate, match, pick_threshold
from sar.tiling import predict_full, predict_tiled

SMOKE = os.environ.get("SMOKE") == "1"
URL = "https://zenodo.org/api/records/5662351/files/heridal_keras_retinanet_voc.zip/content"
TMP = Path(os.environ.get("TMP_DIR", "/kaggle/tmp"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
INPUT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
ZIP = Path(os.environ.get("HERIDAL_ZIP", TMP / "heridal.zip"))
THRESHOLDS = [0.05, 0.1, 0.25, 0.5]


def train(name, yaml, epochs, hours):
    model = YOLO("yolo11s.pt")  # COCO pretrained, then fine-tuned on one class
    model.train(data=str(yaml), epochs=epochs, time=hours, patience=15, imgsz=640,
                batch=16, seed=42, flipud=0.5, degrees=10, scale=0.5,
                project=str(TMP / "runs"), name=name, exist_ok=True, plots=True)
    run = TMP / "runs" / name
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    for f in run.glob("*"):
        if f.suffix in (".png", ".jpg", ".csv", ".yaml"):
            shutil.copy(f, dest / f.name)
    shutil.copy(run / "weights" / "best.pt", dest / "best.pt")
    pr = next(run.glob("*PR_curve.png"), None)
    if pr:
        shutil.copy(pr, dest / "PR_curve.png")
    return YOLO(dest / "best.pt")


def run_split(model, z, photos, names, predict):
    records, start = [], time.time()
    for name in names:
        boxes, scores = predict(model, open_photo(z, name), conf=0.01)
        records.append((boxes, scores, photos[name]))
    return records, (time.time() - start) / max(len(names), 1)


def save_errors(z, names, records, thr):
    """Crops of up to 10 missed people and 10 false alarms from the test set."""
    missed, false = [], []
    for name, (boxes, scores, gt) in zip(names, records):
        keep = scores >= thr
        tp, found = match(boxes[keep], scores[keep], gt)
        missed += [(name, b, 0.0) for b, ok in zip(gt, found) if not ok]
        false += [(name, b, float(s)) for b, s, ok in zip(boxes[keep], scores[keep], tp) if not ok]
    picks = {"missed": random.Random(0).sample(missed, min(10, len(missed))),
             "false_alarms": sorted(false, key=lambda x: -x[2])[:10]}
    index = {}
    for kind, items in picks.items():
        (OUT / kind).mkdir(exist_ok=True)
        index[kind] = []
        for i, (name, box, score) in enumerate(items, 1):
            x0, y0, x1, y1 = [float(v) for v in box]
            left, top = int((x0 + x1) / 2) - 80, int((y0 + y1) / 2) - 80
            crop = open_photo(z, name).crop((left, top, left + 160, top + 160)).resize((480, 480))
            ImageDraw.Draw(crop).rectangle(
                [(x0 - left) * 3, (y0 - top) * 3, (x1 - left) * 3, (y1 - top) * 3],
                outline="red", width=2)
            crop.save(OUT / kind / f"{i:02d}.jpg")
            index[kind].append({"file": f"{kind}/{i:02d}.jpg", "photo": name,
                                "width_px": round(x1 - x0), "height_px": round(y1 - y0),
                                "score": round(score, 3)})
    (OUT / "errors.json").write_text(json.dumps(index, indent=2))


def save_predictions(z, names, records, thr):
    """val_predictions.jpg: test photos with predicted boxes."""
    sheet = Image.new("RGB", (1600, 1200))
    ranked = sorted(zip(names, records), key=lambda x: -len(x[1][2]))[:4]
    (OUT / "samples").mkdir(exist_ok=True)
    for i, (name, (boxes, scores, _)) in enumerate(ranked):
        image = open_photo(z, name)
        image.save(OUT / "samples" / f"{name}.jpg", quality=92)  # for the demo
        draw = ImageDraw.Draw(image)
        for box, s in zip(boxes, scores):
            if s >= thr:
                draw.rectangle(box.tolist(), outline="red", width=10)
        sheet.paste(image.resize((800, 600)), ((i % 2) * 800, (i // 2) * 600))
    sheet.save(OUT / "val_predictions.jpg", quality=90)


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not ZIP.exists():
        subprocess.run(["wget", "-q", "--tries=5", "-O", str(ZIP), URL], check=True)

    z, photos = read_heridal(ZIP, limit=60 if SMOKE else None)
    yamls, parts = build_datasets(z, photos, INPUT, TMP / "data")
    (OUT / "splits.json").write_text(json.dumps(parts, indent=1))
    counts = {p: {"photos": len(v), "people": sum(len(photos[n]) for n in v)} for p, v in parts.items()}
    counts["train_images"] = {k: len(list((TMP / "data" / k / "images" / "train").glob("*.jpg")))
                              for k in yamls}
    counts["sard_images"] = len(list((TMP / "data" / "tiled" / "images" / "train").glob("sard_*.jpg")))
    print(counts, flush=True)
    if not counts["sard_images"]:
        raise SystemExit(f"SARD not found under {INPUT}")

    tiled = train("tiled", yamls["tiled"], 1 if SMOKE else 60, float(os.environ.get("TILED_HOURS", 5.0)))
    baseline = train("baseline", yamls["full"], 1 if SMOKE else 60, float(os.environ.get("BASELINE_HOURS", 2.0)))

    methods = {
        "tiled_model_tiled_inference": (tiled, predict_tiled),
        "tiled_model_full_image": (tiled, predict_full),
        "baseline_model_full_image": (baseline, predict_full),
    }
    report = {"counts": counts, "methods": {}}
    for label, (model, predict) in methods.items():
        val, _ = run_split(model, z, photos, parts["val"], predict)
        sweep = evaluate(val, [i / 100 for i in range(1, 91)])["table"]
        thr = pick_threshold(sweep)  # chosen on validation only
        test, seconds = run_split(model, z, photos, parts["test"], predict)
        report["methods"][label] = {
            "chosen_threshold": thr,
            "val": evaluate(val, sorted({*THRESHOLDS, thr})),
            "test": evaluate(test, sorted({*THRESHOLDS, thr})),
            "gpu_seconds_per_photo": seconds,
        }
        (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
        print(label, json.dumps(report["methods"][label]["test"]), flush=True)
        if label == "tiled_model_tiled_inference":
            save_errors(z, parts["test"], test, thr)
            save_predictions(z, parts["test"], test, thr)


if __name__ == "__main__":
    main()
