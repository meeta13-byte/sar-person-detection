"""Full-photo detection metrics at IoU 0.5."""
import numpy as np


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    wh = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    inter = wh.clip(0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(pred_boxes, scores, gt_boxes, iou_thr=0.5):
    """Greedy matching, best score first. Returns (is_tp per pred, is_found per gt)."""
    tp = np.zeros(len(scores), bool)
    found = np.zeros(len(gt_boxes), bool)
    if len(scores) and len(gt_boxes):
        ious = iou_matrix(pred_boxes, gt_boxes)
        for i in np.argsort(scores)[::-1]:
            free = np.where(~found, ious[i], 0)
            j = free.argmax()
            if free[j] >= iou_thr:
                tp[i], found[j] = True, True
    return tp, found


def evaluate(records, thresholds):
    """records: list of (pred_boxes, scores, gt_boxes), one per photo."""
    scores, tps, total = [], [], 0
    for boxes, s, gt in records:
        tp, _ = match(boxes, s, gt)
        scores.extend(s)
        tps.extend(tp)
        total += len(gt)
    scores, tps = np.asarray(scores, float), np.asarray(tps, bool)

    order = scores.argsort()[::-1]
    cum = tps[order].cumsum()
    recall = cum / max(total, 1)
    precision = cum / np.arange(1, len(cum) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap50 = float(np.sum(np.diff(np.concatenate([[0], recall])) * envelope))

    table = []
    for t in thresholds:
        keep = scores >= t
        hit, n = int(tps[keep].sum()), int(keep.sum())
        p, r = hit / max(n, 1), hit / max(total, 1)
        table.append({"threshold": round(float(t), 3), "precision": p, "recall": r,
                      "f2": 5 * p * r / max(4 * p + r, 1e-9),
                      "found": hit, "missed": total - hit, "false_alarms": n - hit})
    return {"map50": ap50, "people": total, "photos": len(records), "table": table}


def pick_threshold(table, target_recall=0.85):
    """Recall first: highest threshold that still reaches the target, else best F2."""
    good = [row for row in table if row["recall"] >= target_recall]
    if good:
        return max(good, key=lambda r: r["threshold"])["threshold"]
    return max(table, key=lambda r: r["f2"])["threshold"]
