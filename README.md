# Vector DUO

Adaptive, I/O-aware filtered vector search on PostgreSQL + pgvector (HNSW).
CS 594 project, final presentation 2 December 2026.

A small model looks at the first 50 results of a query, predicts a page budget and a row cap,
and a PL/pgSQL function runs the HNSW cursor in batches. It stops when it has enough valid
rows, or closes the cursor and switches to a pre-filter exact scan when the page budget is
blown. Everything is compared with an Oracle that picks the best path per query.

Read `docs/PROJECT.md` for the idea and `docs/SPEC.md` for the exact interfaces.

## Roles

- Estimator (Pranay): `estimator/`, `eval/results.py`
- Planner (Aryan): `db/`, `harness/`, `data/`, `eval/phase_map.py`

## Dependencies

- Python 3.x, Docker, PostgreSQL 16 with pgvector 0.8+
- Python packages: see `requirements.txt` (pandas, numpy, lightgbm, psycopg2, pytest, ...)
- Real-data mode also needs PyTorch and the `vinid/plip` model (downloaded once and cached
  locally on first use)

## Data

The table is semi-synthetic: real PLIP embeddings of unique PathVQA images, scaled up to
about 100k rows with jittered copies, with synthetic cluster-based `age_bucket` values used
as the filter column. The NDC baseline used for comparison is a proxy (rows fetched from the
cursor), since pgvector does not report distance computation counts directly. If the PLIP
model's output dimension differs from 512, update `data.dim` in `config.yaml` and
`vector(512)` in `db/00_schema.sql` to match.

## Quickstart (Manjaro + Docker)

```
sudo systemctl start docker          # once per boot
make venv
source .venv/bin/activate
make up                              # Postgres 16 + pgvector in Docker
```

Smoke test with fake data (about a minute, no PLIP needed):

```
make data ARGS="--source fake --n-table 20000"
make index
make test                            # expect 7 passed
```

Real data run (needs the PLIP download, a few GB for torch plus the model, CPU is fine):

```
make data                            # source: plip in config.yaml, scales up to about 100k rows
make index
make test
make queries
make oracle                          # slowest step, run it in tmux
make features labels train
make calibrate adaptive results phase
```

Outputs land in `data/artifacts/`: `results.csv`, `phase_map.csv`, `phase_map_<path>.png`.

If the real data load replaces a fake one, `make data` recreates the table. Run `make index`
again afterwards.

## Layout

```
config.yaml            all settings (selectivities, k, margins, model params)
docker-compose.yml     Postgres 16 + pgvector
common.py              config, connection, page-counted query runner, recall
db/                    schema, indexes, helpers, probe/trace, prefilter, adaptive function
data/                  embeddings, scale-up, clusters, age buckets, query selection
harness/               oracle.py (all paths + traces), run_adaptive.py (our method)
estimator/             features, labels, training, offline simulator, margin calibration
eval/                  results.py (regret, violation), phase_map.py
tests/                 SQL smoke tests
docs/                  PROJECT.md, SPEC.md
```
