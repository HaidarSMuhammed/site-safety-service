"""Gate, alias, rollback and deploy against a real MLflow SQLite store in a temporary folder."""
import pytest

pytest.importorskip("mlflow")

from sitesafety.registry import Registry  # noqa: E402
from sitesafety.release import open_release, read_json, sha256, write_json  # noqa: E402

RULES = {"min_test_images": 1, "floors": {}, "max_drop": {"helmet_recall": 0.02}, "max_latency_p95_ms": 1000}


def register(registry, tmp_path, name, recall):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "model.onnx").write_bytes(name.encode())
    write_json(folder / "release.json", {
        "sha256": sha256(folder / "model.onnx"), "threshold": 0.4, "images": 3, "test_set": "x",
        "metrics": {"helmet_recall": recall, "latency_p95_ms": 10.0}})
    return registry.register(folder, {"source": name})


def test_promote_reject_rollback_deploy(tmp_path):
    registry = Registry(tmp_path / "home", tmp_path / "events.json")
    first = register(registry, tmp_path, "a", 0.8)
    assert registry.promote(first, RULES) == (True, [])
    worse = register(registry, tmp_path, "b", 0.5)
    passed, reasons = registry.promote(worse, RULES)
    assert not passed and "helmet_recall" in reasons[0] and str(registry.champion()) == first
    with pytest.raises(ValueError):
        registry.rollback()
    better = register(registry, tmp_path, "c", 0.9)
    assert registry.promote(better, RULES)[0] and registry.rollback() == first
    assert registry.deploy(tmp_path / "deploy") == first
    assert open_release(tmp_path / "deploy")[1]["version"] == first
    assert [v.get("gate") for v in registry.status()] == ["passed", "rejected", "passed"]
    assert [e["action"] for e in read_json(tmp_path / "events.json")].count("promote") == 3
