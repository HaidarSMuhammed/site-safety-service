"""Put a released model where the service reads it."""
import shutil
from pathlib import Path

from .release import open_release, read_json, write_json


def verify(folder, sha256):
    """Raise unless folder holds a model with this hash and a release.json that names the same one."""
    recorded = read_json(Path(folder) / "release.json", {}).get("sha256")
    if recorded != sha256:
        raise ValueError(f"release.json in {folder} names model {recorded}, the registry expects {sha256}")
    open_release(folder)   # compares the model file itself with release.json


def install(fetch, version, sha256, target):
    """fetch(version, folder) copies a release. It is checked before the live folder is touched."""
    target = Path(target)
    fresh = target.with_name(target.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    fetch(version, fresh)
    verify(fresh, sha256)
    write_json(fresh / "release.json", {**read_json(fresh / "release.json"), "version": str(version)})
    shutil.rmtree(target, ignore_errors=True)
    fresh.rename(target)
