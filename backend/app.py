import os

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from backend.limits import UploadError, validate_upload

app = FastAPI()
STATUS = {"too_large": 413, "not_an_image": 415}


@app.post("/api/analyze")
async def analyze_route(image: UploadFile = File(...)):
    try:
        img = validate_upload(await image.read())
    except UploadError as e:
        return JSONResponse({"error": e.code}, status_code=STATUS.get(e.code, 422))
    return {}
