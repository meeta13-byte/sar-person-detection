"""Build YOLO datasets from the HERIDAL zip (full photos) and the SARD tiles."""
import io
import random
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

from .splits import split
from .tiling import tile_boxes

ROOT = "heridal_keras_retinanet_voc"
MIN_VISIBLE = 0.4  # keep a cut box only if this much of the person is in the tile


def read_heridal(zip_path, limit=None):
    """Return (zipfile, {photo name: [person boxes]}) for every annotated photo."""
    z = zipfile.ZipFile(zip_path)
    images = {Path(n).stem for n in z.namelist() if n.startswith(f"{ROOT}/JPEGImages/")}
    photos = {}
    for n in sorted(z.namelist()):
        if not (n.startswith(f"{ROOT}/Annotations/") and n.endswith(".xml")):
            continue
        name = Path(n).stem
        if name not in images:
            continue
        xml = ET.fromstring(z.read(n))
        photos[name] = [[float(o.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax")]
                        for o in xml.findall("object")]
    if limit:
        photos = dict(random.Random(0).sample(sorted(photos.items()), limit))
    return z, photos


def open_photo(z, name):
    data = z.read(f"{ROOT}/JPEGImages/{name}.jpg")
    return Image.open(io.BytesIO(data)).convert("RGB")


def clip_to_tile(boxes, tile):
    x0, y0, x1, y1 = tile
    out = []
    for bx0, by0, bx1, by1 in boxes:
        cx0, cy0, cx1, cy1 = max(bx0, x0), max(by0, y0), min(bx1, x1), min(by1, y1)
        visible = max(cx1 - cx0, 0) * max(cy1 - cy0, 0)
        if visible >= MIN_VISIBLE * (bx1 - bx0) * (by1 - by0):
            out.append([cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0])
    return out


def clip_any(boxes, tile):
    """True if any sliver of a person is inside the tile (not a safe negative)."""
    x0, y0, x1, y1 = tile
    return any(min(b[2], x1) > max(b[0], x0) and min(b[3], y1) > max(b[1], y0) for b in boxes)


def _save(out, part, name, image, boxes):
    w, h = image.size
    images, labels = out / "images" / part, out / "labels" / part
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    image.save(images / f"{name}.jpg", quality=92)
    (labels / f"{name}.txt").write_text("".join(
        f"0 {(a + c) / 2 / w:.6f} {(b + d) / 2 / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}\n"
        for a, b, c, d in boxes))


def build_datasets(z, photos, sard_root, work):
    """Write tiled and full-image (baseline) datasets. Returns ({kind: yaml}, splits)."""
    work = Path(work)
    parts = split(list(photos))
    tiled, full = work / "tiled", work / "full"
    rng = random.Random(42)

    for part in ("train", "val"):
        for name in parts[part]:
            image = open_photo(z, name)
            positives, negatives = [], []
            for tile in tile_boxes(*image.size):
                boxes = clip_to_tile(photos[name], tile)
                if boxes:
                    positives.append((tile, boxes))
                elif not clip_any(photos[name], tile):
                    negatives.append((tile, []))
            # a few empty tiles teach the model what rocks and bushes look like
            chosen = positives + rng.sample(negatives, min(len(negatives), max(len(positives), 2)))
            for tile, boxes in chosen:
                _save(tiled, part, f"{name}_{tile[0]}_{tile[1]}", image.crop(tile), boxes)

            scale = 640 / max(image.size)
            small = image.resize((round(image.width * scale), round(image.height * scale)))
            _save(full, part, name, small, [[v * scale for v in b] for b in photos[name]])

    # SARD goes into training only, so validation and test stay HERIDAL full photos
    for label in Path(sard_root).rglob("labels/*.txt"):
        src = label.parent.parent / "images" / f"{label.stem}.jpg"
        if not src.exists():
            continue
        # the export stretched 640x360 crops of 1920x1080 frames to 640x640
        image = Image.open(src).convert("RGB").resize((640, 360))
        for ds in (tiled, full):
            (ds / "images" / "train").mkdir(parents=True, exist_ok=True)
            (ds / "labels" / "train").mkdir(parents=True, exist_ok=True)
            image.save(ds / "images" / "train" / f"sard_{label.stem}.jpg", quality=92)
            (ds / "labels" / "train" / f"sard_{label.stem}.txt").write_text(label.read_text())

    yamls = {}
    for kind, ds in (("tiled", tiled), ("full", full)):
        yamls[kind] = ds / "data.yaml"
        yamls[kind].write_text(f"path: {ds}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    return yamls, parts
