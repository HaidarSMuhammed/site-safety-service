# Every step is one command. Recipes use tabs.
PY ?= python
MODEL_DIR ?= deploy/champion

.PHONY: install test lint quick export release deploy rollback status monitor drift-check serve load visuals up down image

install:
	$(PY) -m pip install -r requirements.txt
test:
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -q -rs -p no:cacheprovider
lint:
	$(PY) -m ruff check --no-cache .
export:
	$(PY) export.py
release:
	$(PY) registry.py evaluate --model results/export/fp32/model.onnx --promote
	test ! -f results/export/int8_dynamic/model.onnx || $(PY) registry.py evaluate --model results/export/int8_dynamic/model.onnx --promote
	test ! -f results/export/int8_static/model.onnx || $(PY) registry.py evaluate --model results/export/int8_static/model.onnx --promote
	$(PY) registry.py evaluate --model results/export/fp32/model.onnx --threshold 0.7 --promote
deploy:
	$(PY) registry.py deploy
rollback:
	$(PY) registry.py rollback
	$(PY) registry.py deploy
status:
	$(PY) registry.py status
monitor:
	$(PY) monitor.py evaluate --model-dir $(MODEL_DIR)
drift-check:
	$(PY) monitor.py check --model-dir $(MODEL_DIR) --log service.log
serve:
	MODEL_DIR=$(MODEL_DIR) LOG_FILE=service.log $(PY) -m uvicorn service.app:from_env --factory --no-access-log
visuals:
	$(PY) visualise.py
load:
	$(PY) loadtest.py --spawn $(MODEL_DIR)
quick:
	$(PY) export.py --limit 20 --out results/quick
	$(PY) registry.py --home quick --out results/quick --rules gate.quick.json evaluate --model results/quick/export/fp32/model.onnx --limit 20 --promote
	$(PY) registry.py --home quick --out results/quick deploy --target quick/champion
	$(PY) monitor.py evaluate --model-dir quick/champion --out results/quick --limit 20 --trials 100
	$(PY) loadtest.py --spawn quick/champion --out results/quick --limit 16
image:
	docker build -t site-safety .
up:
	docker compose up --build -d
down:
	docker compose down
