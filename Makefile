# Usage: make <target>. Run inside the venv (make venv, then source .venv/bin/activate).
PY     = python
PSQL   = docker compose exec -T db psql -U postgres -d vec -v ON_ERROR_STOP=1
ARGS  ?=

.PHONY: venv up down data index test queries oracle features labels train calibrate adaptive results phase all

venv:
	python -m venv .venv
	.venv/bin/pip install -r requirements.txt
	@echo "now run: source .venv/bin/activate"

up:
	docker compose up -d
	@echo "waiting for Postgres..."
	@until docker compose exec -T db pg_isready -U postgres -d vec >/dev/null 2>&1; do sleep 1; done
	@echo "ready"

down:
	docker compose down

data:
	$(PY) -m data.make_data $(ARGS)

# indexes after the load, then every SQL function
index:
	@for f in db/01_index.sql db/02_helpers.sql db/03_probe_trace.sql db/05_adaptive_search.sql; do \
		echo "applying $$f"; $(PSQL) < $$f || exit 1; done

test:
	$(PY) -m pytest -q tests

queries:
	$(PY) -m data.make_queries

oracle:
	$(PY) -m harness.oracle $(ARGS)

features:
	$(PY) -m estimator.features

labels:
	$(PY) -m estimator.labels

train:
	$(PY) -m estimator.train

calibrate:
	$(PY) -m estimator.calibrate

adaptive:
	$(PY) -m harness.run_adaptive --variant quantile $(ARGS)

results:
	$(PY) -m eval.results

phase:
	$(PY) -m eval.phase_map

# full pipeline after `make up`
all: data index test queries oracle features labels train calibrate adaptive results phase
