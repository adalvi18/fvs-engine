-- =============================================================================
-- FVS Engine — PostgreSQL Schema Setup
-- Run this ONCE against your pathvqa database.
--
--   psql -U postgres -d pathvqa -f sql/schema.sql
-- =============================================================================

-- ── 0. Extensions ─────────────────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS vector;          -- pgvector
CREATE EXTENSION IF NOT EXISTS pg_buffercache;  -- live buffer-pool telemetry

-- ── 1. Main Data Table ────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pathvqa (
    id          SERIAL PRIMARY KEY,
    image_id    TEXT        NOT NULL,
    question    TEXT        NOT NULL,
    answer      TEXT        NOT NULL,
    category    TEXT        NOT NULL,   -- e.g. "yes/no", "open-ended"
    split       TEXT        NOT NULL,   -- "train", "val", "test"
    embedding   vector(512) NOT NULL,  -- CLIP / BLIP feature vector
    inserted_at TIMESTAMPTZ DEFAULT NOW()
);

-- ── 2. Supporting Indexes ─────────────────────────────────────────────────────
-- B-tree on category for label-interference injection queries
CREATE INDEX IF NOT EXISTS pathvqa_category_idx ON pathvqa (category);
CREATE INDEX IF NOT EXISTS pathvqa_split_idx    ON pathvqa (split);

-- ── 3. HNSW Vector Index ──────────────────────────────────────────────────────
-- Drop first if you need to recreate with different params
-- DROP INDEX IF EXISTS pathvqa_hnsw_idx;
CREATE INDEX IF NOT EXISTS pathvqa_hnsw_idx
    ON pathvqa
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Set runtime search width (session-level in queries, or globally here)
-- ALTER INDEX pathvqa_hnsw_idx SET (ef_search = 40);

-- ── 4. Query Telemetry Log Table ──────────────────────────────────────────────
-- Stores every benchmark run result for reproducibility
CREATE TABLE IF NOT EXISTS fvs_query_log (
    run_id          SERIAL PRIMARY KEY,
    query_id        INT,
    phase           TEXT,          -- 'oracle', 'fvs_engine'
    mode            TEXT,          -- 'normal', 'force_index', 'force_seqscan', 'fvs'
    k               INT,
    latency_ms      FLOAT,
    pages_read      INT,
    rows_fetched    INT,
    bailed_out      BOOLEAN,
    bail_page       INT,           -- page count at bailout (NULL if no bailout)
    recall_at_k     FLOAT,
    ran_at          TIMESTAMPTZ DEFAULT NOW()
);

-- ── 5. Negative-Correlation Injection Helper ──────────────────────────────────
-- Adds a synthetic metadata column to intentionally mislead the HNSW index
-- (Used in Phase 1 Oracle to generate "Planner Regret" data)
ALTER TABLE pathvqa
    ADD COLUMN IF NOT EXISTS anti_label TEXT;

-- Populate anti_label with the OPPOSITE category to force label interference
UPDATE pathvqa
SET anti_label = CASE
    WHEN category = 'yes/no'      THEN 'open-ended'
    WHEN category = 'open-ended'  THEN 'yes/no'
    ELSE 'unknown'
END
WHERE anti_label IS NULL;

-- ── 5b. Filtered workload (label interference, per query) ────────────────────
-- fvs_tags holds the workload tags a row satisfies. A filtered query is
--     WHERE fvs_tags @> ARRAY[<tag>] ORDER BY embedding <=> q LIMIT k
-- Tags are generated per (query, selectivity, correlation) by
-- phase1_oracle/generate_workload.py; fvs_workload describes each tag.
ALTER TABLE pathvqa
    ADD COLUMN IF NOT EXISTS fvs_tags INT[] NOT NULL DEFAULT '{}';

-- GIN index lets the planner pre-filter (bitmap scan on matching rows only)
CREATE INDEX IF NOT EXISTS pathvqa_fvs_tags_idx ON pathvqa USING gin (fvs_tags);

CREATE TABLE IF NOT EXISTS fvs_workload (
    tag          SERIAL PRIMARY KEY,
    query_id     INT         NOT NULL,   -- which query vector (0..n-1)
    query_vec    vector(512) NOT NULL,
    selectivity  FLOAT       NOT NULL,   -- target fraction of rows matching
    correlation  TEXT        NOT NULL,   -- 'positive' | 'none' | 'negative'
    n_matching   INT         NOT NULL,   -- actual matching row count
    created_at   TIMESTAMPTZ DEFAULT NOW()
);

-- Entry kinds:
--   'single'      — filter_tags = {tag}: one tag, the planner estimates its
--                   selectivity well from the GIN statistics.
--   'conjunction' — filter_tags = {a, b}: two broad tags (~30% of rows each)
--                   whose overlap is exactly the matching set (1%). The
--                   planner assumes independence (30% x 30% = 9%) and so
--                   misjudges the filter: the hard-to-estimate workload.
-- A row matches an entry iff  fvs_tags @> filter_tags.
ALTER TABLE fvs_workload ADD COLUMN IF NOT EXISTS kind        TEXT  NOT NULL DEFAULT 'single';
ALTER TABLE fvs_workload ADD COLUMN IF NOT EXISTS filter_tags INT[];

-- ── 6. pg_buffercache view shortcut ──────────────────────────────────────────
-- Convenience view: pages belonging to the pathvqa table in the buffer pool
CREATE OR REPLACE VIEW pathvqa_buffer_snapshot AS
SELECT
    bc.bufferid,
    bc.relblocknumber  AS block_num,
    bc.isdirty,
    bc.usagecount,
    bc.pinning_backends
FROM pg_buffercache bc
JOIN pg_class       pc  ON bc.relfilenode = pc.relfilenode
WHERE pc.relname = 'pathvqa';

-- ── DONE ──────────────────────────────────────────────────────────────────────
\echo '✓ Schema ready. Extensions: vector, pg_buffercache. Table: pathvqa. Index: pathvqa_hnsw_idx'

