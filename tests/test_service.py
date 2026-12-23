"""The HTTP layer, with the tiny model behind it."""
import io

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")
pytest.importorskip("torch")
try:
    import httpx2  # noqa: F401
except ImportError:
    pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from service.app import create_app  # noqa: E402
from sitesafety.release import write_json  # noqa: E402
from sitesafety.signals import SIGNALS  # noqa: E402
from sitesafety.tiny import save  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = save(tmp_path_factory.mktemp("tiny"))
    write_json(folder / "drift_reference.json", [dict.fromkeys(SIGNALS, 0.5) for _ in range(20)])
    return TestClient(create_app(folder, window=5, every=1, max_bytes=100_000))


def png():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buffer, "PNG")
    return buffer.getvalue()


def post(client, data, kind="image/png"):
    return client.post("/check", content=data, headers={"Content-Type": kind})


def test_check_health_version_metrics(client):
    for _ in range(5):
        r = post(client, png())
        assert r.status_code == 200 and r.json()["width"] == 64 and r.json()["workers"] == []
    assert client.get("/health").json() == {"status": "ok"}
    assert len(client.get("/version").json()["sha256"]) == 64
    text = client.get("/metrics").text
    assert 'sitesafety_requests_total{status="200"} 5.0' in text and "sitesafety_drift_alarm 1.0" in text


@pytest.mark.parametrize("data, kind, status", [
    (b"x", "text/plain", 415), (b"not an image", "image/png", 415), (b"", "image/png", 400),
    (b"0" * 100_001, "image/png", 413)])
def test_errors(client, data, kind, status):
    r = post(client, data, kind)
    assert r.status_code == status and r.json()["detail"]
