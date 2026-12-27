<div align="center">

<img src="docs/logo.svg" alt="SAR Person Detection logo" width="80" />

# SAR PERSON DETECTION

Finds missing people in large drone photos of forests, hills and fields, where a person may be only 20 to 40 pixels in a 4000 pixel wide picture. It favours recall: missing a person is worse than a false alarm.

[![YOLO11s](https://img.shields.io/badge/YOLO11s-Detector-111f68)](https://docs.ultralytics.com/models/yolo11/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/Gradio-App-f97316?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)](https://www.python.org/)

</div>

> It helps a rescue team search photos. A photo with no detection does not mean nobody is there.

**Status:** the code is written and tested, but the model is **not trained yet**. There are no results and no live link so far.

## FEATURES

### SMALL PERSON DETECTION

- YOLO11s, starting from COCO weights and fine-tuned on one class, `person`
- Each photo is cut into 640 px tiles at full resolution with 20% overlap
- Boxes from all tiles are merged, including fragments of a person cut by a tile edge
- A baseline without tiling is trained for comparison

### RESCUE TEAM APP

- Upload a large drone photo and see boxes with confidence
- Count of people found and the time the search took
- Zoomed crop of every detection
- Threshold slider that updates the boxes without searching again
- `/predict` API returning boxes, confidence and count as JSON

### HONEST EVALUATION

- HERIDAL is split 70/20/10 before tiling, in blocks of 10 consecutive frames
- The threshold is chosen on validation and reported on test
- Scores are measured on full photos, not on tiles
- Missed people and false alarms are saved as crops for review

## RESULTS

Not measured yet. This table is filled only from a real run on the test photos.

| Method | mAP50 | Precision | Recall |
| --- | --- | --- | --- |
| Tiled model, tiled detection | pending | pending | pending |
| Tiled model, resized photo | pending | pending | pending |
| Baseline model, resized photo | pending | pending | pending |

Recall and precision at several thresholds, the error analysis and the time per photo will be added after training.

## ARCHITECTURE

```text
drone photo (about 4000 x 3000)
   │  cut into overlapping 640 px tiles
   ▼
YOLO11s (weights/best.pt)  ──►  person boxes on each tile
   ▼
merge (NMS + overlap of smaller box)  ──►  one box per person
   ▼
FastAPI /predict   and   Gradio app (boxes, count, zoomed crops)
```

A 30 px person in a 4000 px photo shrinks to about 5 px when the whole photo is resized to 640. Tiling keeps the original size.

## GETTING STARTED

### 1. Install (macOS or Linux)

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```

### 2. Train on Kaggle (T4 GPU)

Needs the Kaggle CLI signed in and a phone-verified account.

```bash
python3 train/push_kaggle.py <kaggle-username> --smoke   # short 1-epoch check
python3 train/push_kaggle.py <kaggle-username>           # full run
```

Or train on Google Colab: [open the notebook](https://colab.research.google.com/github/meeta13-byte/sar-person-detection/blob/main/train/colab.ipynb), choose a T4 GPU and run all cells. Training is capped at shorter times there.

### 3. Run the app

Put the trained weights at `weights/best.pt`, then:

```bash
.venv/bin/python app.py      # http://localhost:7860
```

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Image in; boxes, confidence and count out |
| `GET /docs` | Interactive API documentation |

```bash
curl -F file=@photo.jpg "http://localhost:7860/predict?conf=0.25"
```

`conf` sets the threshold and `tiled=false` turns tiling off. Files are limited to 25 MB and 40 megapixels.

## PROJECT STRUCTURE

| Path | Purpose |
| --- | --- |
| `app.py` | Gradio app and FastAPI service |
| `sar/` | Tiling, detection, dataset building, split and metrics |
| `train/` | Kaggle training job and the script that starts it |
| `tests/` | Automated tests |
| `Dockerfile` | Container for deployment |

## LIMITATIONS

- **Not trained yet.** Nothing here says how well it finds people.
- **Daylight colour photos only.** No thermal or night data is used.
- **Docker** image has not been built or run.

## FUTURE SCOPE

- Drone video with tracking, counting each person once
- Ranking a set of photos so the likeliest are checked first
- ONNX export for faster CPU search
- Thermal photos and marking people who are lying down

## CREDITS

- [HERIDAL](https://zenodo.org/records/5662351), CC BY 3.0: training, validation and test
- SARD, [tiled Kaggle copy](https://www.kaggle.com/datasets/nikolasgegenava/sard-search-and-rescue), listed as MIT by the uploader (original on IEEE DataPort): training only
