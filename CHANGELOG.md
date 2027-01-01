# Changelog

## 2026-12-30

### Fixed
- **A deployment that stopped halfway left the service without a model.** The live folder was deleted before the new one took its place. Versions now have their own folders and a pointer file switches between them in one step.
- **A damaged model file was deployed without an error** and was noticed only at the next start of the service. It is now compared with the hash in the registry before anything changes.
- **An interrupted write could destroy the record of release decisions.** JSON files are now replaced in one step.

### Changed
- The model folder of the service is `deploy/` instead of `deploy/champion/`. Run `make deploy` once after updating. A plain folder with a `model.onnx` still works as `MODEL_DIR`.
- CI deploys two versions to the container and checks that a restart loads the second.
