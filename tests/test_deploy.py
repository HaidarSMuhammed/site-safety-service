"""Deployment without MLflow: a plain function stands in for the registry download."""
import hashlib
import subprocess
import sys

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


def test_versions_are_kept_and_an_earlier_one_comes_back_without_the_registry(tmp_path):
    target = tmp_path / "deploy"
    deploy(target, "1", b"one")
    deploy(target, "2", b"two")
    assert live(target) == "2"

    def unreachable(*_):
        raise AssertionError("version 1 is still on disk, nothing should be fetched")

    install(unreachable, "1", sha256_of(b"one"), target)
    assert live(target) == "1"
    assert sorted(p.name for p in (target / "versions").iterdir()) == ["1", "2"]


def test_a_stored_version_that_was_damaged_is_fetched_again(tmp_path):
    target = tmp_path / "deploy"
    deploy(target, "1", b"one")
    deploy(target, "2", b"two")
    (target / "versions" / "1" / "model.onnx").write_bytes(b"damaged")
    deploy(target, "1", b"one")
    assert live(target) == "1"


# Runs in its own process, which ends on the spot at the chosen step: no exception, no cleanup code.
KILLED = """
import os, sys
from pathlib import Path
from sitesafety import deploy, release

step, target, digest = sys.argv[1:]

def fetch(version, folder):
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"tw" if step == "download" else b"two")
    if step == "download":
        os._exit(9)
    release.write_json(folder / "release.json", {"sha256": digest, "threshold": 0.4})
    if step == "check":
        deploy.verify = lambda *_: os._exit(9)

if step == "move":
    Path.rename = lambda *_: os._exit(9)
if step == "pointer":
    replace = os.replace
    os.replace = lambda a, b: os._exit(9) if Path(b).name == "current" else replace(a, b)
deploy.install(fetch, "2", digest, target)
"""


@pytest.mark.parametrize("step", ["download", "check", "move", "pointer"])
def test_a_killed_deployment_leaves_the_old_version_live(tmp_path, step):
    target = tmp_path / "deploy"
    deploy(target, "1", b"one")
    done = subprocess.run([sys.executable, "-c", KILLED, step, str(target), sha256_of(b"two")])
    assert done.returncode == 9, "the process was meant to die at this step"
    assert live(target) == "1"
    deploy(target, "2", b"two")   # and the next attempt is not blocked by what was left behind
    assert live(target) == "2"
    assert not (target / "versions" / ".staging").exists()
