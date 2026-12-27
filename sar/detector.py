"""One object that the app and API share: load weights once, detect, crop."""
import os
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

from .tiling import predict_full, predict_tiled

WEIGHTS = os.environ.get("WEIGHTS", str(Path(__file__).resolve().parents[1] / "weights" / "best.pt"))
MAX_PIXELS = 40_000_000  # refuse images that would exhaust a free CPU instance
_model = None


def get_model():
    global _model
    if _model is None:
        if not Path(WEIGHTS).exists():
            raise FileNotFoundError(f"model weights not found at {WEIGHTS}")
        _model = YOLO(WEIGHTS)
    return _model


def prepare(image):
    if image.width * image.height > MAX_PIXELS:
        raise ValueError(f"image is larger than {MAX_PIXELS // 1_000_000} megapixels")
    return ImageOps.exif_transpose(image).convert("RGB")


def detect(image, conf, tiled=True):
    """Return (detections sorted by confidence, seconds)."""
    start = time.time()
    predict = predict_tiled if tiled else predict_full
    boxes, scores = predict(get_model(), image, conf=conf)
    found = [{"box": [round(float(v), 1) for v in b], "confidence": round(float(s), 4)}
             for b, s in zip(boxes, scores)]
    return sorted(found, key=lambda d: -d["confidence"]), time.time() - start


def draw(image, detections):
    out = image.copy()
    pen = ImageDraw.Draw(out)
    width = max(2, image.width // 500)
    for i, d in enumerate(detections, 1):
        x0, y0, x1, y1 = d["box"]
        pen.rectangle([x0, y0, x1, y1], outline="red", width=width)
        pen.text((x0, max(y0 - 26, 0)), f"#{i} {d['confidence']:.2f}", fill="yellow",
                 font_size=max(14, image.width // 150))
    return out


def crops(image, detections, size=320):
    """Zoomed square crop around every detection, with some surroundings."""
    out = []
    for i, d in enumerate(detections, 1):
        x0, y0, x1, y1 = d["box"]
        half = max(x1 - x0, y1 - y0, 40) * 1.5
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        crop = image.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
        out.append((crop.resize((size, size), Image.BICUBIC), f"#{i}  conf {d['confidence']:.2f}"))
    return out
