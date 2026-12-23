"""MLflow model registry: register an evaluated release, promote it through the gate, roll back, deploy."""
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import gate
from .release import read_json, write_json

NAME, ALIAS = "site-safety", "champion"


class Registry:
    def __init__(self, home=".", events="results/registry.json"):
        from mlflow import MlflowClient
        self.home, self.events = Path(home).resolve(), Path(events)
        self.home.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{(self.home / 'mlflow.db').as_posix()}"
        self.client = MlflowClient(tracking_uri=uri, registry_uri=uri)

    def _log(self, action, **details):
        rows = read_json(self.events, [])
        rows.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "action": action, **details})
        write_json(self.events, rows)

    def champion(self):
        """Version number of the champion, or None."""
        from mlflow.exceptions import MlflowException
        try:
            return self.client.get_model_version_by_alias(NAME, ALIAS).version
        except MlflowException:
            return None

    def register(self, folder, params):
        """folder holds model.onnx or weights, release.json and drift_reference.json."""
        release = read_json(Path(folder) / "release.json")
        experiment = self.client.get_experiment_by_name(NAME)
        key = experiment.experiment_id if experiment else self.client.create_experiment(
            NAME, artifact_location=(self.home / "mlruns").as_uri())
        run = self.client.create_run(key)
        run_id = run.info.run_id
        for k, v in params.items():
            self.client.log_param(run_id, k, v)
        for k, v in release["metrics"].items():
            self.client.log_metric(run_id, k, v)
        self.client.set_tag(run_id, "sha256", release["sha256"])
        self.client.log_artifacts(run_id, str(folder), "release")
        self.client.set_terminated(run_id)
        if not self.client.search_registered_models(f"name='{NAME}'"):
            self.client.create_registered_model(NAME)
        version = self.client.create_model_version(NAME, f"{run.info.artifact_uri}/release", run_id,
                                                   tags={"sha256": release["sha256"], "gate": "pending"}).version
        self._log("register", version=str(version), sha256=release["sha256"], metrics=release["metrics"],
                  images=release["images"], threshold=release["threshold"])
        return str(version)

    def fetch(self, version, target):
        """Copy a version's release folder to target."""
        run_id = self.client.get_model_version(NAME, str(version)).run_id
        with tempfile.TemporaryDirectory() as tmp:
            source = self.client.download_artifacts(run_id, "release", tmp)
            shutil.copytree(source, target, dirs_exist_ok=True)
        return Path(target)

    def _release(self, version):
        with tempfile.TemporaryDirectory() as tmp:
            return read_json(self.fetch(version, tmp) / "release.json")

    def promote(self, version, rules):
        version, current = str(version), self.champion()
        current = None if current is None else str(current)
        if version == current:
            raise ValueError(f"version {version} is already the champion")
        reasons = gate.check(self._release(version), current and self._release(current), rules)
        passed = not reasons
        self.client.set_model_version_tag(NAME, version, "gate", "passed" if passed else "rejected")
        self.client.set_model_version_tag(NAME, version, "gate_reason", "; ".join(reasons)[:5000] or "all rules met")
        if passed:
            self.client.set_model_version_tag(NAME, version, "replaced", current or "none")
            self.client.set_registered_model_alias(NAME, ALIAS, version)
        self._log("promote", version=version, against=current, passed=passed, reasons=reasons, rules=rules)
        return passed, reasons

    def rollback(self):
        """Give the alias back to the version the current champion replaced."""
        current = self.champion()
        if current is None:
            raise ValueError("there is no champion")
        previous = self.client.get_model_version(NAME, str(current)).tags.get("replaced")
        if previous in (None, "none"):
            raise ValueError(f"version {current} replaced nothing, there is no earlier champion")
        self.client.set_registered_model_alias(NAME, ALIAS, previous)
        self._log("rollback", version=previous, against=str(current))
        return previous

    def deploy(self, target="deploy/champion"):
        """Write the champion to the folder the service mounts. Restart the service to load it."""
        version = self.champion()
        if version is None:
            raise ValueError("there is no champion to deploy")
        target = Path(target)
        fresh = target.with_name(target.name + ".new")
        shutil.rmtree(fresh, ignore_errors=True)
        self.fetch(version, fresh)
        write_json(fresh / "release.json", {**read_json(fresh / "release.json"), "version": str(version)})
        shutil.rmtree(target, ignore_errors=True)
        fresh.rename(target)
        self._log("deploy", version=str(version))
        return str(version)

    def status(self):
        versions = self.client.search_model_versions(f"name='{NAME}'")
        champion = str(self.champion())
        return [{"version": str(v.version), "champion": str(v.version) == champion,
                 **self.client.get_model_version(NAME, str(v.version)).tags}
                for v in sorted(versions, key=lambda v: int(v.version))]
