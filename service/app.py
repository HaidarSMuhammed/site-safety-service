"""HTTP service: POST /check, /health, /version, /metrics.

The image is sent as the raw request body (not as a form), so it stays in memory and is never written to disk."""
import json
import logging
import os
import sys
import threading
import time
from collections import deque

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.concurrency import run_in_threadpool

from sitesafety import drift
from sitesafety.detector import Detector
from sitesafety.pipeline import FORMATS, MAX_BYTES, BadInput, check, read_image
from sitesafety.release import open_release

log = logging.getLogger("sitesafety")


class Metrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        self.requests = Counter("sitesafety_requests", "Requests to /check", ["status"], registry=r)
        self.latency = Histogram("sitesafety_latency_seconds", "Time to answer /check", registry=r,
                                 buckets=(.05, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, 5, 10))
        self.detections = Histogram("sitesafety_detections", "Detections per image", registry=r,
                                    buckets=(0, 1, 2, 4, 8, 16, 32, 64))
        self.confidence = Histogram("sitesafety_confidence", "Mean detection confidence per image", registry=r,
                                    buckets=(.4, .5, .6, .7, .8, .9, 1))
        self.verdicts = Counter("sitesafety_verdicts", "Workers by verdict", ["verdict"], registry=r)
        self.drift_alarm = Gauge("sitesafety_drift_alarm", "1 if the last window differs from the reference",
                                 registry=r)
        self.drift_effect = Gauge("sitesafety_drift_effect", "Cliff's delta of the last window", ["signal"],
                                  registry=r)
        for verdict in ("ok", "missing", "unclear"):
            self.verdicts.labels(verdict)


def create_app(model_dir, window=50, every=10, max_bytes=MAX_BYTES):
    model, info, reference = open_release(model_dir)
    detector = Detector(model)
    metrics, recent, lock, seen = Metrics(), deque(maxlen=window), threading.Lock(), [0]
    app = FastAPI(title="Site safety check", version=str(info["version"] or "unreleased"))

    def monitor(row):
        if reference is None:
            return
        with lock:
            recent.append(row)
            seen[0] += 1
            if len(recent) < window or seen[0] % every:
                return
            rows = list(recent)
        found = drift.compare(reference, rows)
        metrics.drift_alarm.set(found["alarm"])
        for name, value in found["signals"].items():
            metrics.drift_effect.labels(name).set(value["effect"])

    def work(data):
        body, row = check(detector, read_image(data), info["threshold"])
        monitor(row)
        return body, row

    async def read_body(request):
        kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if kind not in FORMATS:
            raise BadInput(415, f"Content-Type must be one of {', '.join(FORMATS)}")
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > max_bytes:
            raise BadInput(413, f"body is larger than {max_bytes} bytes")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > max_bytes:
                raise BadInput(413, f"body is larger than {max_bytes} bytes")
        return bytes(data)

    @app.post("/check", openapi_extra={"requestBody": {"required": True, "content": {
            kind: {"schema": {"type": "string", "format": "binary"}} for kind in FORMATS}}})
    async def check_image(request: Request):
        start, status, row, size = time.perf_counter(), 500, {}, 0
        try:
            data = await read_body(request)
            size = len(data)
            body, row = await run_in_threadpool(work, data)
            status = 200
        except BadInput as e:
            status = e.status
            raise HTTPException(e.status, str(e)) from e
        finally:
            seconds = time.perf_counter() - start
            metrics.requests.labels(str(status)).inc()
            metrics.latency.observe(seconds)
            log.info(json.dumps({"event": "check", "status": status, "ms": round(1000 * seconds, 1),
                                 "bytes": size, **row}))
        metrics.detections.observe(row["detections"])
        if row["confidence"] is not None:
            metrics.confidence.observe(row["confidence"])
        for worker in body["workers"]:
            metrics.verdicts.labels(worker["verdict"]).inc()
        return {**body, "model": info["sha256"][:12]}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/version")
    def version():
        keys = ("version", "sha256", "threshold", "metrics", "images", "test_set")
        return {"backend": detector.backend, **{k: info.get(k) for k in keys}}

    @app.get("/metrics")
    def prometheus():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def from_env():
    """uvicorn service.app:from_env --factory"""
    handlers = [logging.StreamHandler(sys.stdout)]
    if os.environ.get("LOG_FILE"):
        handlers.append(logging.FileHandler(os.environ["LOG_FILE"]))
    for handler in handlers:
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    return create_app(os.environ.get("MODEL_DIR", "deploy/champion"), int(os.environ.get("DRIFT_WINDOW", "50")))
