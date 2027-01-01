"""Logic that needs only NumPy, SciPy and Pillow."""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sitesafety import degrade, drift, gate, parity
from sitesafety.compliance import workers
from sitesafety.data import fingerprint, read_truth, splits
from sitesafety.decode import decode
from sitesafety.evaluate import alarm_counts
from sitesafety.pipeline import BadInput, check, read_image
from sitesafety.release import open_release, read_json, sha256, write_json
from sitesafety.signals import image_signals

RULES = read_json(Path(__file__).parents[1] / "gate.json")


def encoded(fmt="PNG", size=(64, 48)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (90, 120, 30)).save(buffer, fmt)
    return buffer.getvalue()


def detections(boxes, scores, labels):
    return {"boxes": np.array(boxes, np.float32).reshape(-1, 4), "scores": np.array(scores, np.float32),
            "labels": np.array(labels, int)}


def test_gear_goes_to_the_worker_who_wears_it():
    boxes = np.array([[0, 0, 10, 30], [20, 0, 30, 30], [3, 0, 7, 4], [23, 0, 27, 4], [2, 8, 8, 18]], float)
    a, b = workers(boxes, np.ones(5), ["person", "person", "helmet", "no_helmet", "vest"])
    assert a.state == "ok" and b.gear == {"helmet": False, "vest": None} and b.state == "missing"


def test_decode_returns_pixel_corners():
    logits = np.full((2, 3), -9.0)
    logits[1, 2] = 9
    r = decode(logits, np.array([[0.5, 0.5, 1, 1], [0.5, 0.25, 0.2, 0.5]]), (100, 200), threshold=0.5)
    assert r["labels"].tolist() == [2]
    np.testing.assert_allclose(r["boxes"][0], [80, 0, 120, 50], atol=1e-4)


def test_data_split_truth_and_fingerprint(tmp_path):
    for part, n in (("train", 5), ("val", 2)):
        for kind in ("images", "labels"):
            (tmp_path / kind / part).mkdir(parents=True)
        for i in range(n):
            (tmp_path / "images" / part / f"{part}{i}.jpg").write_bytes(encoded("JPEG"))
    (tmp_path / "labels/val/val0.txt").write_text("5 0.5 0.5 0.5 0.5\n")
    parts = splits(tmp_path, dev=2)
    assert [len(parts[k]) for k in ("train", "dev", "test")] == [3, 2, 2]
    classes, boxes = read_truth(parts["test"][0], 100, 200)
    assert classes.tolist() == [5] and boxes[0].tolist() == [25, 50, 75, 150]
    before = fingerprint(parts["test"])
    (tmp_path / "labels/val/val0.txt").write_text("6 0.5 0.5 0.5 0.5\n")
    assert fingerprint(parts["test"]) != before


def test_alarm_counts_on_a_perfect_and_an_empty_detector():
    truth = {"boxes": np.array([[0, 0, 10, 30], [3, 0, 7, 4]], np.float32), "labels": np.array([5, 6])}
    perfect = detections(truth["boxes"], [0.9, 0.9], truth["labels"])
    assert alarm_counts([(perfect, truth)], 0.4)["helmet"]["recall"] == 1
    assert alarm_counts([(detections([], [], []), truth)], 0.4)["helmet"] == {
        "tp": 0, "fp": 0, "fn": 1, "precision": 0, "recall": 0}


def test_parity_accepts_noise_and_reports_real_differences():
    a = detections([[0, 0, 10, 10], [20, 20, 40, 40]], [0.9, 0.401], [5, 0])
    close = detections([[0.2, 0, 10, 10]], [0.899], [5])       # the second one sits on the threshold
    assert parity.compare(a, close, 0.4)["problems"] == []
    assert parity.compare(a, detections([[5, 0, 15, 10]], [0.9], [5]), 0.4)["problems"]
    assert parity.compare(a, detections([[0, 0, 10, 10]], [0.7], [5]), 0.4)["problems"]


def release(images=200, **changes):
    metrics = {"helmet_recall": 0.8, "vest_recall": 0.8, "helmet_precision": 0.8, "vest_precision": 0.8,
               "map50": 0.8, "latency_p95_ms": 100, **changes}
    return {"metrics": metrics, "images": images, "test_set": "x"}


def test_gate():
    assert gate.check(release(), None, RULES) == []
    assert gate.check(release(helmet_recall=0.79), release(), RULES) == []
    assert "helmet_recall dropped" in gate.check(release(helmet_recall=0.75), release(), RULES)[0]
    assert gate.check(release(latency_p95_ms=9999), None, RULES)
    assert gate.check(release(images=20), None, RULES)
    assert gate.check(release(), {**release(), "test_set": "y"}, RULES)


def test_holm():
    np.testing.assert_allclose(drift.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def rows(rng, n, brightness):
    return [{"brightness": rng.normal(brightness, 0.05), "contrast": rng.normal(0.2, 0.02), "sharpness": rng.normal(),
             "detections": int(rng.poisson(5)), "confidence": None if i % 9 == 0 else rng.uniform(0.4, 1)}
            for i in range(n)]


def test_drift_finds_a_darker_window_and_stays_quiet_otherwise():
    rng = np.random.default_rng(1)
    reference = rows(rng, 200, 0.5)
    assert not drift.compare(reference, rows(rng, 50, 0.5))["alarm"]
    dark = drift.compare(reference, rows(rng, 50, 0.3))
    assert dark["alarm"] and dark["signals"]["brightness"]["effect"] < -0.9


def test_degradations_move_the_signals_they_should():
    pixels = np.random.default_rng(0).integers(60, 200, (640, 640, 3), np.uint8)
    base = image_signals(pixels)
    after = {k: image_signals(degrade.apply(pixels, k, 3)) for k in degrade.KINDS}
    assert after["dusk"]["brightness"] < base["brightness"] and after["fog"]["contrast"] < base["contrast"]
    assert after["blur"]["sharpness"] < base["sharpness"] > after["low_resolution"]["sharpness"]
    flat = np.full((640, 640, 3), 128, np.uint8)
    assert image_signals(degrade.apply(flat, "noise", 3))["sharpness"] > image_signals(flat)["sharpness"]


@pytest.mark.parametrize("data, status", [(b"", 400), (b"not an image", 415), (encoded("GIF"), 415),
                                          (encoded("PNG")[:60], 400)])
def test_bad_uploads(data, status):
    with pytest.raises(BadInput) as e:
        read_image(data)
    assert e.value.status == status


def test_too_many_pixels():
    with pytest.raises(BadInput) as e:
        read_image(encoded(), max_pixels=100)
    assert e.value.status == 413


def test_check_reports_workers_and_numbers():
    def fake(pixels, size, threshold=0.0):
        return detections([[0, 0, 20, 40], [5, 0, 15, 8]], [0.9, 0.8], [5, 6])

    body, row = check(fake, read_image(encoded()), 0.4)
    assert (body["width"], body["height"]) == (64, 48)
    assert body["workers"][0]["verdict"] == "missing" and row["detections"] == 2


def test_release_folder_rejects_a_changed_model(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"model")
    assert open_release(tmp_path)[1]["threshold"] == 0.4
    write_json(tmp_path / "release.json", {"sha256": sha256(tmp_path / "model.onnx"), "threshold": 0.5})
    assert open_release(tmp_path)[1]["threshold"] == 0.5
    (tmp_path / "model.onnx").write_bytes(b"other")
    with pytest.raises(ValueError):
        open_release(tmp_path)


def test_alarm_rates_need_a_reference_from_the_same_source():
    from monitor import alarm_rates

    rng = np.random.default_rng(1)

    def rows(shift, n=150):
        return [dict(zip(("brightness", "contrast", "sharpness", "detections", "confidence"), v))
                for v in rng.normal(shift, 1, (n, 5))]

    clean, changed, other_source = rows(0), rows(2), rows(2)
    assert alarm_rates(clean, clean, 40, 40)["alarm_rate"] <= 0.1
    assert alarm_rates(clean, changed, 40, 40)["alarm_rate"] == 1
    assert alarm_rates(clean, clean, 40, 40, reference=other_source)["alarm_rate"] == 1
    assert alarm_rates(clean, changed, 40, 40, share=0.0) == alarm_rates(clean, clean, 40, 40)


def test_an_interrupted_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    write_json(path, ["first"])

    def killed(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr("sitesafety.release.os.replace", killed)
    with pytest.raises(KeyboardInterrupt):
        write_json(path, ["first", "second"])
    assert read_json(path) == ["first"]
