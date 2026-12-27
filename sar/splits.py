"""Leak-free 70/20/10 split of HERIDAL full photos."""
import random
import re

BLOCK = 10  # consecutive frames of one flight often overlap, so keep them together


def group_of(name):
    """'train_BLA_0123' -> ('BLA', 12)."""
    m = re.match(r"(?:train_|test_)?([A-Za-z]+)_?(\d+)", name)
    return (m.group(1), int(m.group(2)) // BLOCK) if m else (name, 0)


def split(names, seed=42, ratios=(0.7, 0.2, 0.1)):
    """Assign whole blocks to train/val/test. Returns {split: [names]}."""
    groups = {}
    for n in sorted(names):
        groups.setdefault(group_of(n), []).append(n)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    out = {"train": [], "val": [], "test": []}
    targets = dict(zip(out, (r * len(names) for r in ratios)))
    for k in keys:
        # fill whichever split is furthest below its share
        name = max(out, key=lambda s: (targets[s] - len(out[s])) / targets[s])
        out[name].extend(groups[k])
    return out
