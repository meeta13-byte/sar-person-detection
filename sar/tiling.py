"""Tiled inference: run the detector on native-resolution crops, then merge.

A 4000x3000 photo shrunk to 640 px turns a 30 px person into about 5 px.
Cutting the photo into overlapping 640 px tiles keeps every person at full size.
"""
import numpy as np

TILE = 640
OVERLAP = 0.2  # 128 px, larger than a person, so each one is whole in some tile


def _starts(length, tile, step):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)  # last tile sits flush with the edge
    return starts


def tile_boxes(width, height, tile=TILE, overlap=OVERLAP):
    """Return (x0, y0, x1, y1) crops covering the whole image."""
    step = int(tile * (1 - overlap))
    return [(x, y, min(x + tile, width), min(y + tile, height))
            for y in _starts(height, tile, step)
            for x in _starts(width, tile, step)]


def merge(boxes, scores, iou_thr=0.5, ios_thr=0.6):
    """Greedy NMS that also drops fragments of a person cut by a tile edge.

    A fragment can have low IoU with the full box, so intersection over the
    smaller box (IoS) is checked as well.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        wh = np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2])
        inter = wh.clip(0).prod(axis=1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        ios = inter / (np.minimum(areas[i], areas[rest]) + 1e-9)
        order = rest[(iou <= iou_thr) & (ios <= ios_thr)]
    return boxes[keep], scores[keep]


def predict_tiled(model, image, conf=0.05, batch=8, tile=TILE, overlap=OVERLAP, **kwargs):
    """Detect people in a PIL image. Returns (boxes_xyxy, scores) in photo pixels."""
    crops = tile_boxes(image.width, image.height, tile, overlap)
    boxes, scores = [], []
    for i in range(0, len(crops), batch):
        chunk = crops[i:i + batch]
        results = model.predict([image.crop(c) for c in chunk], conf=conf,
                                imgsz=tile, verbose=False, **kwargs)
        for (x, y, _, _), r in zip(chunk, results):
            boxes.extend(r.boxes.xyxy.cpu().numpy() + [x, y, x, y])
            scores.extend(r.boxes.conf.cpu().numpy())
    return merge(boxes, scores)


def predict_full(model, image, conf=0.05, imgsz=640, **kwargs):
    """Baseline without tiling: the whole photo is resized to `imgsz`."""
    r = model.predict(image, conf=conf, imgsz=imgsz, verbose=False, **kwargs)[0]
    return r.boxes.xyxy.cpu().numpy().astype(float), r.boxes.conf.cpu().numpy().astype(float)
