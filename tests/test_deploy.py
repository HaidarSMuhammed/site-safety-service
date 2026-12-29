"""Deployment without MLflow: a plain function stands in for the registry download."""
import pytest

from sitesafety.deploy import install
from sitesafety.release import open_release, sha256, write_json


def release(folder, content):
    """A release folder whose 'model' is a few bytes; returns its hash."""
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(content)
    digest = sha256(folder / "model.onnx")
    write_json(folder / "release.json", {"sha256": digest, "threshold": 0.4})
    return digest


def deploy(target, version, content):
    install(lambda _, folder: release(folder, content), version, sha256_of(content), target)


def sha256_of(content):
    import hashlib
    return hashlib.sha256(content).hexdigest()


def live(target):
    return open_release(target)[1]["version"]


def test_a_damaged_download_leaves_the_live_version_alone(tmp_path):
    target = tmp_path / "deploy"
    deploy(target, "1", b"one")

    def truncated(_, folder):
        release(folder, b"two")
        (folder / "model.onnx").write_bytes(b"tw")

    with pytest.raises(ValueError, match="does not match"):
        install(truncated, "2", sha256_of(b"two"), target)
    assert live(target) == "1"


def test_a_release_the_registry_does_not_know_is_refused(tmp_path):
    target = tmp_path / "deploy"
    deploy(target, "1", b"one")
    with pytest.raises(ValueError, match="registry expects"):
        install(lambda _, folder: release(folder, b"swapped"), "2", sha256_of(b"two"), target)
    assert live(target) == "1"
