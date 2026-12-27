"""Gradio app and FastAPI /predict endpoint, served from one process.

    python app.py            # http://localhost:7860
"""
import io

import gradio as gr
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from sar import detector

FLOOR = 0.05  # detect once at this confidence; the slider only filters
DEFAULT = 0.25
MAX_BYTES = 25 * 1024 * 1024

api = FastAPI(title="Search and rescue person detector")


@api.post("/predict")
def predict(file: UploadFile = File(...), conf: float = Query(DEFAULT, ge=0.01, le=0.99),
            tiled: bool = True):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file is larger than 25 MB")
    try:
        image = detector.prepare(Image.open(io.BytesIO(data)))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        raise HTTPException(400, "not a readable image")
    except ValueError as e:
        raise HTTPException(413, str(e))
    found, seconds = detector.detect(image, conf, tiled)
    return {"count": len(found), "detections": found, "width": image.width,
            "height": image.height, "seconds": round(seconds, 2)}


def show(state, conf):
    """Redraw from stored detections, so moving the slider is instant."""
    if not state:
        return None, "Upload a photo and press Search.", []
    image, found, seconds = state
    kept = [d for d in found if d["confidence"] >= conf]
    text = f"## People found: {len(kept)}\nSearch took {seconds:.1f} s"
    return detector.draw(image, kept), text, detector.crops(image, kept)


def search(path, conf, tiled):
    if not path:
        raise gr.Error("Upload a photo first.")
    try:
        image = detector.prepare(Image.open(path))
    except (ValueError, OSError) as e:
        raise gr.Error(str(e))
    found, seconds = detector.detect(image, FLOOR, tiled)
    state = (image, found, seconds)
    return (state, *show(state, conf))


with gr.Blocks(title="Search and Rescue Person Detector") as ui:
    gr.Markdown("# Find missing people in drone photos\nUpload a large aerial photo. "
                "Lower the threshold to miss fewer people at the cost of more false alarms.")
    state = gr.State()
    with gr.Row():
        photo = gr.Image(type="filepath", label="Drone photo")
        with gr.Column():
            conf = gr.Slider(FLOOR, 0.95, DEFAULT, step=0.01, label="Confidence threshold")
            tiled = gr.Checkbox(True, label="Tiled detection (finds small people)")
            button = gr.Button("Search", variant="primary")
            count = gr.Markdown()
    result = gr.Image(label="Detections")
    zoom = gr.Gallery(label="Zoomed view of every detection", columns=6, height="auto")
    button.click(search, [photo, conf, tiled], [state, result, count, zoom])
    conf.release(show, [state, conf], [result, count, zoom])

app = gr.mount_gradio_app(api, ui, path="")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
