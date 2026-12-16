import cv2
import numpy as np

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 1600


class UploadError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def validate_upload(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise UploadError("too_large")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise UploadError("not_an_image")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)
