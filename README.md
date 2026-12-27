---
title: Search and Rescue Person Detector
sdk: docker
app_port: 7860
---

# Search and rescue person detection

Finds people in large drone photos with a YOLO11s model fine-tuned on one class, `person`.

**Status:** code complete, model not yet trained. No results are reported here until
they come from a real run on the test set.

## Small object method
A person can be 30 px wide in a 4000 px photo, which is about 5 px after resizing to 640.
The photo is instead cut into 640 px tiles at full resolution with 20% overlap. Each tile
is searched and the boxes are merged with NMS that also removes fragments cut by tile edges
(`sar/tiling.py`). The comparison is run three ways: tiled model with tiling, the same
model on the resized photo, and a baseline trained and run on resized photos.

## Datasets
| Dataset | Use | Licence |
|---|---|---|
| [HERIDAL](https://zenodo.org/records/5662351) | train, validation, test (70/20/10) | CC BY 3.0 |
| SARD, [Kaggle tiled copy](https://www.kaggle.com/datasets/nikolasgegenava/sard-search-and-rescue) | training only, for more poses | listed as MIT by the uploader; original is on IEEE DataPort |

HERIDAL is split before tiling, in blocks of 10 consecutive frames, because neighbouring
frames overlap. SARD never enters validation or test.

## Setup
```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```

## Train (Kaggle, T4)
Needs the Kaggle CLI signed in and a phone-verified account (for GPU and internet).
```bash
python3 train/push_kaggle.py <kaggle-username> --smoke   # 1 epoch check
python3 train/push_kaggle.py <kaggle-username>           # full run
```

## Run the app
Put the trained weights at `weights/best.pt`, then `.venv/bin/python app.py`.

```bash
curl -F file=@photo.jpg "http://localhost:7860/predict?conf=0.25"
```
