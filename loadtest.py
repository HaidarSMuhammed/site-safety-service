"""Requests per second and latency of a running service for 1, 2, 4 and 8 concurrent clients."""
import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle, islice
from pathlib import Path

import numpy as np
from PIL import Image


def post(url, image):
    """(seconds, succeeded)"""
    data, kind = image
    request = urllib.request.Request(url + "/check", data, {"Content-Type": kind})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as r:
            r.read()
            good = r.status == 200
    except (urllib.error.URLError, OSError):
        good = False
    return time.perf_counter() - start, good


def level(url, images, clients, requests):
    start = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        done = list(pool.map(lambda image: post(url, image), islice(cycle(images), requests)))
    wall = time.perf_counter() - start
    times = [1000 * s for s, good in done if good]
    return {"clients": clients, "requests": requests, "errors": requests - len(times),
            "requests_per_second": len(times) / wall,
            "p50_ms": float(np.percentile(times, 50)) if times else None,
            "p95_ms": float(np.percentile(times, 95)) if times else None}


def load_images(folder, count=16):
    paths = sorted(Path(folder).glob("*.jpg"))[:count]
    if paths:
        return [(p.read_bytes(), "image/jpeg") for p in paths], str(folder)
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)).save(buffer, "JPEG")
    return [(buffer.getvalue(), "image/jpeg")], "generated noise image"


def wait(url, process, seconds=120):
    for _ in range(seconds):
        if process.poll() is not None:
            sys.exit("the service stopped during start-up")
        try:
            urllib.request.urlopen(url + "/health", timeout=1).close()
            return
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    sys.exit("the service did not become healthy")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--spawn", metavar="MODEL_DIR", help="start the service for the test and stop it afterwards")
    ap.add_argument("--images", default="data/construction-ppe/images/val")
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--limit", type=int, default=80, help="requests per level")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    images, source = load_images(a.images)
    process = None
    if a.spawn:
        port = a.url.rsplit(":", 1)[1]
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "service.app:from_env", "--factory", "--host", "127.0.0.1",
             "--port", port, "--no-access-log"],
            env={**os.environ, "MODEL_DIR": a.spawn}, stdout=subprocess.DEVNULL)
    try:
        if process:
            wait(a.url, process)
        post(a.url, images[0])
        levels = []
        for clients in a.clients:
            levels.append(level(a.url, images, clients, a.limit))
            print(levels[-1], flush=True)
    finally:
        if process:
            process.terminate()
            process.wait(30)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "loadtest.json").write_text(json.dumps(
        {"images": source, "cores": os.cpu_count(), "note": "client and service shared one machine" if a.spawn
         else "external service", "levels": levels}, indent=1))
    if any(v["errors"] for v in levels):
        sys.exit("some requests failed")


if __name__ == "__main__":
    main()
