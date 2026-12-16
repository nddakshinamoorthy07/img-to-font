import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from backend.limits import validate_upload, UploadError
from backend.app import app
from tests.conftest import to_bytes

client = TestClient(app)


def post(data, name="a.png"):
    return client.post("/api/analyze", files={"image": (name, data)})


def test_rejects_text_renamed_png():
    r = post(b"hello")
    assert r.status_code == 415 and r.json()["error"] == "not_an_image"


def test_rejects_over_10mb():
    r = post(b"\x89PNG" + b"0" * (10 * 1024 * 1024 + 1))
    assert r.status_code == 413 and r.json()["error"] == "too_large"


def test_downscales_large_image():
    img = validate_upload(to_bytes(Image.new("RGB", (4000, 3000), "white")))
    assert max(img.shape[:2]) == 1600 and img.shape[2] == 3


def test_accepts_transparent_png_and_grayscale_jpg():
    rgba = validate_upload(to_bytes(Image.new("RGBA", (100, 50), (0, 0, 0, 0))))
    gray = validate_upload(to_bytes(Image.new("L", (100, 50), 128), "JPEG"))
    assert rgba.shape[2] == 3 and gray.shape[2] == 3
    assert rgba.mean() > 250  # transparent composited over white


def test_upload_error_has_code():
    with pytest.raises(UploadError) as e:
        validate_upload(b"nope")
    assert e.value.code == "not_an_image"
