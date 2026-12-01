#!/usr/bin/env bash
# =============================================================================
#  FVS Engine — One-Click Runner
#  Usage: bash run_all.sh [--synthetic] [--queries N] [--k K]
#
#  Runs all 4 phases in sequence. Use --synthetic to generate fake data
#  instead of loading real PathVQA (useful for dry-run before data arrives).
# =============================================================================

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
SYNTHETIC=false
ROWS=50000
QUERIES=600   # full workload: 450 single-tag + 150 conjunction entries
K=10
BUDGET_MODEL=""

# ── Parse args ────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --synthetic)    SYNTHETIC=true;        shift ;;
    --rows)         ROWS="$2";             shift 2 ;;
    --queries)      QUERIES="$2";          shift 2 ;;
    --k)            K="$2";               shift 2 ;;
    --budget-model) BUDGET_MODEL="$2";    shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Environment: .env, project venv, keg-only Homebrew psql ──────────────────
if [ -f .env ]; then set -a; source .env; set +a; fi
if [ -x .venv/bin/python3 ]; then export PATH="$SCRIPT_DIR/.venv/bin:$PATH"; fi
for pgbin in /opt/homebrew/opt/postgresql@18/bin /opt/homebrew/opt/postgresql@16/bin; do
  if [ -d "$pgbin" ]; then export PATH="$PATH:$pgbin"; break; fi
done

echo ""
echo "╔═══════════════════════════════════════════════╗"
echo "║  FVS Execution Engine — Full Run              ║"
echo "╚═══════════════════════════════════════════════╝"
echo "  Synthetic : $SYNTHETIC"
echo "  Queries   : $QUERIES"
echo "  K         : $K"
echo ""

# ── Check Python deps ─────────────────────────────────────────────────────────
echo "▶ Checking Python dependencies..."
python3 -c "import psycopg2, pandas, numpy, matplotlib, seaborn, tqdm, tabulate, colorama" \
  || { echo "❌  Run: pip install -r requirements.txt"; exit 1; }
echo "  ✓ All dependencies present."

# ── Deploy schema (idempotent — IF NOT EXISTS throughout) ─────────────────────
echo ""
echo "▶ Phase 0: Deploying schema + PL/pgSQL function..."
python3 -c "import config; print(f\"  DB: {config.DB_CONFIG['user']}@{config.DB_CONFIG['host']}:{config.DB_CONFIG['port']}/{config.DB_CONFIG['dbname']}\")"

PSQL_CMD="psql -U ${PG_USER:-postgres} -d ${PG_DB:-pathvqa} -v ON_ERROR_STOP=1"
if command -v psql &>/dev/null; then
  $PSQL_CMD -f sql/schema.sql
  $PSQL_CMD -f sql/fvs_engine_function.sql
  echo "  ✓ Schema deployed."
else
  echo "  ⚠  psql not found. Schema deployment skipped."
  echo "     Run manually: psql -U postgres -d pathvqa -f sql/schema.sql"
fi

# ── Phase 1A: Load data ───────────────────────────────────────────────────────
echo ""
echo "▶ Phase 1A: Loading data..."
if [ "$SYNTHETIC" = true ]; then
  python3 phase1_oracle/load_dataset.py --synthetic --rows "$ROWS" --replace
else
  if [ -z "${PATHVQA_DIR:-}" ]; then
    echo "  ⚠  PATHVQA_DIR not set. Falling back to synthetic data."
    echo "     Set PATHVQA_DIR=/path/to/pathvqa/ to use real data."
    python3 phase1_oracle/load_dataset.py --synthetic --rows "$ROWS" --replace
  else
    python3 phase1_oracle/load_dataset.py --replace --data-dir "$PATHVQA_DIR" --model clip
  fi
fi

# ── Phase 1A': Filtered workload (label interference) ─────────────────────────
echo ""
echo "▶ Phase 1A': Generating filtered workload (selectivity × correlation)..."
python3 phase1_oracle/generate_workload.py

# ── Phase 1B: Oracle baseline ─────────────────────────────────────────────────
echo ""
echo "▶ Phase 1B: Oracle baseline (planner modes × filtered workload, $QUERIES queries)..."
python3 phase1_oracle/oracle_baseline.py \
  --queries "$QUERIES" \
  --k "$K"

echo ""
echo "▶ Phase 1C: Planner regret deep-dive plots..."
python3 phase1_oracle/planner_regret_viz.py

# ── Phase 2: Cursor sandbox ───────────────────────────────────────────────────
echo ""
echo "▶ Phase 2: Cursor sandbox (hardcoded budget test)..."
python3 phase2_plpgsql/cursor_sandbox.py \
  --queries 20 \
  --budget 500 \
  --batch 2

# ── Phase 3: FVS engine variants ─────────────────────────────────────────────
echo ""
echo "▶ Phase 3: FVS engine variants (live bailout + hot-swap)..."
P3="python3 phase3_bailout/fvs_engine.py --queries $QUERIES --k $K"
$P3 --budget-source fixed --budget 3000
$P3 --budget-source fixed --budget 3000 --no-scan-guard
$P3 --budget-source planner-estimate            # no-ML budget: PostgreSQL's own cost estimate
$P3 --budget-source oracle-budget               # upper bound: perfect budget
$P3 --budget-source oracle-budget --no-scan-guard
$P3 --budget-source oracle-route                # upper bound: perfect routing

# Pranay's model, or the plumbing mock if none was given
if [ -z "$BUDGET_MODEL" ]; then
  echo "  → No --budget-model provided. Generating mock GBDT model..."
  # Import as a module (not `python3 phase3_bailout/budget_bridge.py`): run as a
  # script, pickle records the class as __main__.MockBudgetModel and
  # fvs_engine.py can't unpickle it, silently falling back to the default budget.
  python3 -c "from phase3_bailout.budget_bridge import create_mock_model_pkl; create_mock_model_pkl()"
  $P3 --budget-model data/gbdt_budget_mock.pkl --variant mock_model
else
  $P3 --budget-model "$BUDGET_MODEL" --variant model
fi

# ── Phase 4: Benchmark + plots ────────────────────────────────────────────────
echo ""
echo "▶ Phase 4: Fair latency timing (interleaved, 5 reps per query)..."
python3 phase4_benchmark/timing_harness.py --queries "$QUERIES" --reps 5

echo ""
echo "▶ Phase 4: Generating benchmark plots..."
python3 phase4_benchmark/run_benchmark.py --plots-only

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "╔═══════════════════════════════════════════════╗"
echo "║  ✓ All phases complete!                       ║"
echo "╚═══════════════════════════════════════════════╝"
echo ""
echo "  Results:"
echo "    results/phase1_oracle_baseline.csv"
echo "    results/phase2_cursor_sandbox.csv"
echo "    results/phase3_<variant>.csv  (one per engine variant)"
echo "    results/phase4_summary.csv, results/phase4_by_cell.csv"
echo "    results/plots/fig1_pages_by_cell.png  (+ 4 more)"
echo ""
echo "  To regenerate plots only:"
echo "    python3 phase4_benchmark/run_benchmark.py --plots-only"
echo ""

