PY ?= python
export PYTHONPATH := src

.PHONY: help install lint format test cov dev up down train-prep train-translator train-qe eval gate-calib clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-18s %s\n", $$1, $$2}'

install: ## full env incl. torch (use CPU index locally)
	pip install -r requirements.txt

lint:
	ruff check src tests

format:
	ruff format src tests

test: ## fast behavior suite (torch-dependent tests self-skip)
	$(PY) -m pytest -q

cov: ## coverage lives here, not in pytest addopts
	$(PY) -m coverage run --source=src/indic_mt -m pytest -q
	$(PY) -m coverage report -m
	$(PY) -m coverage html

dev: ## run API locally without docker (in-memory review queue)
	REDIS_URL= uvicorn indic_mt.api.main:app --reload --port 8000

up:
	docker compose up --build -d

down:
	docker compose down -v

train-prep: ## build per-direction jsonl + fragmentation report
	$(PY) -m indic_mt.data.prepare

train-translator: ## LoRA fine-tune one direction, e.g. PAIR=hi-en (run on Kaggle)
	$(PY) -m indic_mt.models.train_translator --pair $(PAIR)

train-qe: ## train MuRIL QE heads on pseudo + human labels
	$(PY) -m indic_mt.models.train_quality --labels data/derived/qe_train.jsonl

eval: ## full metric sweep -> metrics/<run_id>.json
	$(PY) -m indic_mt.eval.run_eval --test-set data/gold/test.jsonl

gate-calib: ## threshold selection + temperature scaling on gold set
	$(PY) -m indic_mt.eval.calibrate --gold data/gold/human.jsonl

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ dist build *.egg-info .coverage htmlcov
