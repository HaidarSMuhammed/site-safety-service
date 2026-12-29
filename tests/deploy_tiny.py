"""For CI: python tests/deploy_tiny.py MODEL_FOLDER VERSION TARGET deploys a tiny model without a registry."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sitesafety.deploy import install  # noqa: E402
from sitesafety.release import sha256, write_json  # noqa: E402

model, version, target = sys.argv[1:]
digest = sha256(Path(model) / "model.onnx")


def fetch(_, folder):
    shutil.copytree(model, folder)
    write_json(folder / "release.json", {"sha256": digest, "threshold": 0.4})


install(fetch, version, digest, target)
print("version", version, "is live in", target)
