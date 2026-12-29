"""Put a released model where the service reads it."""
import shutil
from pathlib import Path

from .release import CURRENT, open_release, read_json, write_json, write_text


def verify(folder, sha256):
    """Raise unless folder holds a model with this hash and a release.json that names the same one."""
    recorded = read_json(Path(folder) / "release.json", {}).get("sha256")
    if recorded != sha256:
        raise ValueError(f"release.json in {folder} names model {recorded}, the registry expects {sha256}")
    open_release(folder)   # compares the model file itself with release.json


def intact(folder, sha256):
    try:
        verify(folder, sha256)
    except (OSError, ValueError):
        return False
    return True


def install(fetch, version, sha256, target):
    """Make version the live release. fetch(version, folder) copies it from the registry.

    target/versions/<version>/   one folder per version, kept after the next deployment
    target/current               names the live version

    The live version changes only when `current` is replaced, which is a single step for the file system.
    Whatever stops the process before that, the service still finds the previous version."""
    target = Path(target)
    folder = target / "versions" / str(version)
    if not intact(folder, sha256):
        fresh = target / "versions" / ".staging"
        shutil.rmtree(fresh, ignore_errors=True)   # left behind by an interrupted deployment
        fetch(version, fresh)
        verify(fresh, sha256)
        write_json(fresh / "release.json", {**read_json(fresh / "release.json"), "version": str(version)})
        shutil.rmtree(folder, ignore_errors=True)
        fresh.rename(folder)
    write_text(target / CURRENT, str(version))
