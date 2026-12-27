import io

from fastapi.testclient import TestClient
from PIL import Image

import app
from sar import detector

client = TestClient(app.app)


def png(size=(800, 600)):
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, "PNG")
    return buf.getvalue()


def test_predict_returns_boxes_and_count(monkeypatch):
    fake = [{"box": [1, 2, 30, 40], "confidence": 0.9}]
    monkeypatch.setattr(detector, "detect", lambda image, conf, tiled: (fake, 0.1))
    r = client.post("/predict", files={"file": ("a.png", png(), "image/png")})
    assert r.status_code == 200
    assert r.json()["count"] == 1 and r.json()["detections"] == fake


def test_predict_rejects_non_images():
    r = client.post("/predict", files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_predict_rejects_bad_threshold():
    r = client.post("/predict?conf=2", files={"file": ("a.png", png(), "image/png")})
    assert r.status_code == 422


def test_crops_and_drawing_work_at_the_photo_edge():
    image = Image.new("RGB", (100, 100))
    found = [{"box": [0, 0, 20, 30], "confidence": 0.5}]
    assert detector.crops(image, found)[0][0].size == (320, 320)
    assert detector.draw(image, found).size == image.size
