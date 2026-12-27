import numpy as np

from sar.metrics import evaluate, pick_threshold
from sar.splits import group_of, split
from sar.tiling import merge, tile_boxes


def test_tiles_cover_every_pixel_with_overlap():
    seen = np.zeros((3000, 4000), bool)
    for x0, y0, x1, y1 in tile_boxes(4000, 3000):
        assert x1 - x0 == 640 and y1 - y0 == 640
        seen[y0:y1, x0:x1] = True
    assert seen.all()


def test_small_image_is_one_tile():
    assert tile_boxes(500, 300) == [(0, 0, 500, 300)]


def test_merge_removes_duplicates_and_edge_fragments():
    boxes = [[0, 0, 40, 60], [2, 1, 41, 60], [0, 0, 40, 25], [200, 200, 230, 250]]
    kept, scores = merge(boxes, [0.9, 0.8, 0.7, 0.6])
    assert len(kept) == 2
    assert list(scores) == [0.9, 0.6]


def test_metrics_count_found_missed_and_false_alarms():
    gt = [[0, 0, 10, 10], [50, 50, 60, 60]]
    records = [(np.array([[0, 0, 10, 10], [100, 100, 110, 110]]), np.array([0.9, 0.3]), gt)]
    row = evaluate(records, [0.1])["table"][0]
    assert (row["found"], row["missed"], row["false_alarms"]) == (1, 1, 1)
    assert evaluate(records, [0.1])["map50"] == 0.5


def test_threshold_prefers_high_recall():
    table = [{"threshold": 0.1, "recall": 0.9, "f2": 0.5}, {"threshold": 0.5, "recall": 0.6, "f2": 0.9}]
    assert pick_threshold(table) == 0.1


def test_split_keeps_blocks_together():
    names = [f"train_{p}_{i:04d}" for p in ("BLA", "MED", "VRD") for i in range(300)]
    parts = split(names)
    groups = [{group_of(n) for n in v} for v in parts.values()]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
    assert sum(map(len, parts.values())) == len(names)
    assert abs(len(parts["train"]) / len(names) - 0.7) < 0.05
    assert abs(len(parts["test"]) / len(names) - 0.1) < 0.05
