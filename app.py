"""FastAPI service: English text -> ASL stick-figure video on S3.

    POST /translate  {"text": "My dog is very cute."}
    -> {"s3_uri": "s3://sage-text-to-asl/videos/2026/12/01/<id>.mp4",
        "url": "https://...", "gloss": "X-MY DOG BE VERY CUTE .", ...}

    GET  /health     liveness / readiness check for the ECS / ALB health check

Configuration (environment variables)
-------------------------------------
    S3_BUCKET       bucket to upload to                 (default sage-text-to-asl)
    S3_PREFIX       key prefix                          (default videos)
    AWS_REGION      bucket region                       (default us-west-2)
    URL_MODE        "presigned" or "public"             (default presigned)
                    public returns a plain https URL; the bucket must allow public reads
    URL_EXPIRES     presigned URL lifetime in seconds   (default 86400)
    MODEL_DIR       T5 model folder                     (default t5/models/t5-aslg)
    CATALOG_DIR     pose catalog folder                 (default data/poses)
    PRELOAD_MODEL   load T5 at startup, "0" to skip     (default 1)

AWS credentials come from the usual boto3 chain; on ECS that is the task role,
which needs s3:PutObject (and s3:GetObject for presigned URLs) on the bucket.

Run locally:  uvicorn app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import boto3
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import text_to_video as t2v

log = logging.getLogger("text-to-sign")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

S3_BUCKET = os.environ.get("S3_BUCKET", "sage-text-to-asl")
S3_PREFIX = os.environ.get("S3_PREFIX", "videos").strip("/")
AWS_REGION = os.environ.get("AWS_REGION", "us-west-2")
URL_MODE = os.environ.get("URL_MODE", "public")
URL_EXPIRES = int(os.environ.get("URL_EXPIRES", "86400"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", t2v.MODEL_DIR))
CATALOG_DIR = Path(os.environ.get("CATALOG_DIR", t2v.DEFAULT_OUT))
PRELOAD_MODEL = os.environ.get("PRELOAD_MODEL", "1") != "0"

_t5_lock = threading.Lock()   # one generate() at a time on the shared model
_s3 = None


def s3():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3", region_name=AWS_REGION)
    return _s3


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    t2v.get_catalog(CATALOG_DIR)
    if PRELOAD_MODEL:
        t2v.text_to_gloss("Hello.", model_dir=MODEL_DIR)  # loads the model and warms it up
    log.info("ready in %.1fs (bucket=%s, url_mode=%s)", time.time() - t, S3_BUCKET, URL_MODE)
    yield


app = FastAPI(title="text-to-sign", version="0.1.0", lifespan=lifespan)


class TranslateRequest(BaseModel):
    text: str | None = Field(None, max_length=500, examples=["My dog is very cute."])
    gloss: str | None = Field(None, max_length=500,
                              description="ASL gloss to render directly, skipping T5")
    speed: float = Field(1.0, ge=0.25, le=4.0, description=">1 signs faster")
    fingerspell: bool = Field(True, description="fingerspell words missing from the catalog")
    include_keypoints: bool = Field(False, description="also upload the keypoints as JSON")


class Segment(BaseModel):
    label: str
    start: int
    end: int


class TranslateResponse(BaseModel):
    id: str
    bucket: str
    key: str
    s3_uri: str
    url: str
    keypoints_key: str | None = None
    keypoints_url: str | None = None
    text: str | None
    gloss: str
    segments: list[Segment]
    skipped: list[str]
    fps: int
    n_frames: int
    duration_s: float
    elapsed_s: float


def _url(key: str) -> str:
    if URL_MODE == "public":
        region = s3().meta.region_name
        return f"https://{S3_BUCKET}.s3.{region}.amazonaws.com/{key}"
    return s3().generate_presigned_url("get_object", Params={"Bucket": S3_BUCKET, "Key": key},
                                       ExpiresIn=URL_EXPIRES)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": t2v._T5 is not None, "bucket": S3_BUCKET}


@app.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    # sync endpoint: FastAPI runs it in a worker thread, so the event loop stays free
    text = (req.text or "").strip() or None
    gloss = (req.gloss or "").strip() or None
    if not text and not gloss:
        raise HTTPException(422, "provide 'text' or 'gloss'")

    t0 = time.time()
    if gloss is None:
        with _t5_lock:
            gloss = t2v.text_to_gloss(text, model_dir=MODEL_DIR)

    vid = uuid.uuid4().hex
    base = f"{S3_PREFIX}/{datetime.now(timezone.utc):%Y/%m/%d}/{vid}"
    with tempfile.TemporaryDirectory() as tmp:
        mp4, js = Path(tmp) / "out.mp4", Path(tmp) / "out.json"
        try:
            r = t2v.text_to_video(text, mp4, gloss=gloss, catalog_dir=CATALOG_DIR,
                                  speed=req.speed, fingerspell=req.fingerspell,
                                  json_path=js if req.include_keypoints else None)
        except ValueError as e:  # nothing in the gloss could be signed
            raise HTTPException(422, str(e))

        key = f"{base}.mp4"
        s3().upload_file(str(mp4), S3_BUCKET, key,
                         ExtraArgs={"ContentType": "video/mp4"})
        kp_key = None
        if req.include_keypoints:
            kp_key = f"{base}.json"
            s3().upload_file(str(js), S3_BUCKET, kp_key,
                             ExtraArgs={"ContentType": "application/json"})

    elapsed = round(time.time() - t0, 2)
    log.info("%s %r -> %r (%d frames, %.2fs)", vid, text, gloss, r["n_frames"], elapsed)
    return TranslateResponse(
        id=vid, bucket=S3_BUCKET, key=key, s3_uri=f"s3://{S3_BUCKET}/{key}", url=_url(key),
        keypoints_key=kp_key, keypoints_url=_url(kp_key) if kp_key else None,
        text=text, gloss=gloss, segments=r["segments"], skipped=r["skipped"],
        fps=r["fps"], n_frames=r["n_frames"], duration_s=r["duration_s"], elapsed_s=elapsed)
