-- =============================================================================
-- FVS Engine — PL/pgSQL Core Function (Phase 2 + 3)
-- Deploy with:  psql -U postgres -d pathvqa -f sql/fvs_engine_function.sql
-- =============================================================================

-- ── Helper: pages read by THIS backend for a table (+ its indexes + TOAST) ───
-- Reads the backend's own per-transaction relation I/O counters
-- (pg_stat_get_xact_blocks_fetched / _hit). These are incremented on every
-- buffer request for the relation, are visible immediately (no flush needed)
-- and count only this session's work, so other backends can't pollute them.
--
--   p_physical_only = FALSE  → logical page reads (shared-buffer hits + misses).
--                              Deterministic for a given plan, independent of
--                              cache warmth. This is the unit of the I/O budget.
--   p_physical_only = TRUE   → only misses (pages requested from the OS / disk).
--
-- Always take a BEFORE/AFTER delta within one transaction; absolute values
-- are meaningless (pending counters can span earlier unflushed transactions).
-- Requires track_counts = on (the default).
--
-- The old version of this function counted pg_buffercache pages with
-- pinning_backends > 0, which measures pins at one instant (≈0 between
-- fetches, and includes other sessions), not pages read.
DROP FUNCTION IF EXISTS fvs_pages_read_by_backend();
CREATE OR REPLACE FUNCTION fvs_pages_read_by_backend(
    p_relname       TEXT    DEFAULT 'pathvqa',
    p_physical_only BOOLEAN DEFAULT FALSE
)
RETURNS INT
LANGUAGE sql
VOLATILE
AS $$
    WITH base AS (
        SELECT c.oid, c.reltoastrelid
        FROM pg_class c
        WHERE c.oid = to_regclass(p_relname)
    ),
    rels AS (
        SELECT oid FROM base                                    -- heap
        UNION ALL
        SELECT i.indexrelid FROM pg_index i
        JOIN base b ON i.indrelid = b.oid                       -- its indexes (HNSW, btrees)
        UNION ALL
        SELECT reltoastrelid FROM base WHERE reltoastrelid <> 0 -- TOAST heap (512-d vectors may be toasted)
        UNION ALL
        SELECT i.indexrelid FROM pg_index i
        JOIN base b ON i.indrelid = b.reltoastrelid
        WHERE b.reltoastrelid <> 0                              -- TOAST index
    )
    SELECT COALESCE(SUM(
               pg_stat_get_xact_blocks_fetched(oid)
             - CASE WHEN p_physical_only THEN pg_stat_get_xact_blocks_hit(oid) ELSE 0 END
           ), 0)::INT
    FROM rels;
$$;

-- ── Helper: the relations whose reads count toward the budget ───────────────
-- Same set as fvs_pages_read_by_backend(): heap, its indexes, TOAST heap and
-- TOAST index. Resolved ONCE per query so the per-row guard below doesn't
-- repeat catalog lookups for every candidate tuple.
CREATE OR REPLACE FUNCTION fvs_budget_rel_oids(p_relname TEXT DEFAULT 'pathvqa')
RETURNS OID[]
LANGUAGE sql
STABLE
AS $$
    WITH base AS (
        SELECT c.oid, c.reltoastrelid FROM pg_class c
        WHERE c.oid = to_regclass(p_relname)
    )
    SELECT array_agg(oid) FROM (
        SELECT oid FROM base
        UNION ALL
        SELECT i.indexrelid FROM pg_index i JOIN base b ON i.indrelid = b.oid
        UNION ALL
        SELECT reltoastrelid FROM base WHERE reltoastrelid <> 0
        UNION ALL
        SELECT i.indexrelid FROM pg_index i JOIN base b ON i.indrelid = b.reltoastrelid
        WHERE b.reltoastrelid <> 0
    ) r;
$$;

-- ── In-scan budget guard (raises FVS01 when the budget is exceeded) ──────────
-- WHY THIS EXISTS: fvs_search() checks the budget between FETCHes, but
-- pgvector cannot return a row until one passes the filter. With a
-- negatively correlated filter the graph search can read 20K+ pages inside
-- a SINGLE FETCH, long before control returns to the PL/pgSQL loop.
--
-- PostgreSQL evaluates a scan's WHERE clause on EVERY tuple the index
-- produces, including the ones that fail the filter. Putting this guard in
-- the cursor's WHERE clause therefore runs a budget check per candidate
-- tuple, inside the index scan. COST 0.0001 makes the planner evaluate it
-- BEFORE the (costlier) filter predicate, so it runs even on rows the filter
-- rejects. When the budget is exceeded it raises SQLSTATE FVS01, which aborts
-- the scan; fvs_search() catches it and hot-swaps to the fallback.
--
-- Residual overshoot: pgvector reads part of the graph (the initial
-- ef_search descent) before it yields the first candidate, so the guard
-- first fires a few hundred pages past the budget.
CREATE OR REPLACE FUNCTION fvs_scan_guard(p_oids OID[], p_start BIGINT, p_budget INT)
RETURNS BOOLEAN
LANGUAGE plpgsql
VOLATILE
COST 0.0001
AS $$
DECLARE
    v_pages BIGINT;
BEGIN
    SELECT COALESCE(SUM(pg_stat_get_xact_blocks_fetched(o)), 0)
      INTO v_pages FROM unnest(p_oids) o;
    IF v_pages - p_start > p_budget THEN
        RAISE EXCEPTION 'fvs_search: I/O budget of % pages exceeded inside the index scan', p_budget
            USING ERRCODE = 'FVS01';
    END IF;
    RETURN TRUE;
END;
$$;

-- ── Helper: count table-specific buffer pages in pool ─────────────────────────
-- Cache-residency diagnostic only (how much of the table is cached). NOT a
-- measure of pages read by a query — don't use it for budgets or I/O metrics.
CREATE OR REPLACE FUNCTION fvs_table_pages_in_buffer(p_relname TEXT)
RETURNS INT
LANGUAGE sql
STABLE
AS $$
    SELECT COUNT(*)::INT
    FROM pg_buffercache bc
    JOIN pg_class pc ON bc.relfilenode = pc.relfilenode
    WHERE pc.relname = p_relname;
$$;

-- Older signatures (pre-filter-support). Dropped so calls aren't ambiguous.
DROP FUNCTION IF EXISTS fvs_search(vector, INT, INT, INT);
DROP FUNCTION IF EXISTS fvs_cursor_plan(vector);
DROP FUNCTION IF EXISTS fvs_cursor_sql();
DROP FUNCTION IF EXISTS fvs_cursor_sql(BOOLEAN);
DROP FUNCTION IF EXISTS fvs_search(vector, INT, INT, INT, INT);

-- ── Helper: the exact SQL the HNSW cursor runs ───────────────────────────────
-- Parameters of the returned SQL:
--   $1 = query vector, $2 = filter tag (INT; ignored when not p_filtered),
--   $3 = budget relation OIDs, $4 = page counter at start, $5 = budget
--        ($3–$5 only used when p_guarded).
-- Callers always pass all five via USING (types come from the USING list,
-- so variants that don't reference some of them are fine).
-- Single source of truth shared by fvs_search() and fvs_cursor_plan().
CREATE OR REPLACE FUNCTION fvs_cursor_sql(p_filtered BOOLEAN DEFAULT FALSE,
                                          p_guarded  BOOLEAN DEFAULT FALSE)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
AS $$
    SELECT $q$
        SELECT
            pv.id,
            pv.image_id,
            pv.question,
            pv.answer,
            pv.category,
            (pv.embedding <=> $1)::FLOAT AS distance
        FROM pathvqa pv
        WHERE TRUE $q$
    || CASE WHEN p_guarded  THEN ' AND fvs_scan_guard($3, $4, $5) ' ELSE '' END
    || CASE WHEN p_filtered THEN ' AND pv.fvs_tags @> ARRAY[$2::INT] ' ELSE '' END
    || ' ORDER BY pv.embedding <=> $1 ';
$$;

-- ── Helper: EXPLAIN the cursor query under the same planner settings ─────────
-- Use this to verify the cursor really walks the HNSW index:
--   SELECT * FROM fvs_cursor_plan('[...]'::vector);              -- unfiltered
--   SELECT * FROM fvs_cursor_plan('[...]'::vector, 17);          -- workload tag 17
--   SELECT * FROM fvs_cursor_plan('[...]'::vector, 17, TRUE);    -- + in-scan guard
-- Expect "Index Scan using pathvqa_hnsw_idx on pathvqa pv"; with the guard,
-- the Filter line should list fvs_scan_guard(...) FIRST.
-- Runs inside the caller's transaction; SET LOCAL lasts until it ends.
DROP FUNCTION IF EXISTS fvs_cursor_plan(vector, INT);
CREATE OR REPLACE FUNCTION fvs_cursor_plan(p_query_vec  vector,
                                           p_filter_tag INT     DEFAULT NULL,
                                           p_guarded    BOOLEAN DEFAULT FALSE)
RETURNS SETOF TEXT
LANGUAGE plpgsql
AS $$
DECLARE
    v_line TEXT;
BEGIN
    SET LOCAL enable_seqscan    = OFF;
    SET LOCAL enable_indexscan  = ON;
    SET LOCAL enable_bitmapscan = OFF;
    FOR v_line IN EXECUTE 'EXPLAIN ' || fvs_cursor_sql(p_filter_tag IS NOT NULL, p_guarded)
        USING p_query_vec, p_filter_tag, fvs_budget_rel_oids('pathvqa'), 0::BIGINT, 2147483647
    LOOP
        RETURN NEXT v_line;
    END LOOP;
END;
$$;

-- =============================================================================
-- MAIN FUNCTION: fvs_search
-- =============================================================================
-- Parameters:
--   p_query_vec   VECTOR   — the query embedding (matches column dimensionality)
--   p_k           INT      — how many results to return (LIMIT K)
--   p_io_budget   INT      — max logical 8KB page reads (heap + indexes + TOAST)
--                            the HNSW phase may spend before bailing out.
--                            <= 0 = skip HNSW and run the fallback directly
--                            (the "route" half of Probe & Route).
--   p_batch_size  INT      — rows fetched between budget checkpoints. Must be
--                            < p_k, otherwise the only checkpoint happens after
--                            all K rows are already in hand and the bailout can
--                            never fire. Values >= p_k are clamped (see below).
--   p_filter_tag  INT      — optional workload filter: only rows with
--                            fvs_tags @> ARRAY[p_filter_tag] qualify (NULL =
--                            unfiltered). See phase1_oracle/generate_workload.py.
--   p_scan_guard  BOOLEAN  — TRUE (default): also enforce the budget INSIDE
--                            the index scan via fvs_scan_guard(). FALSE: only
--                            between-batch checkpoints (ablation baseline).
--
-- HNSW session settings (hnsw.ef_search, hnsw.iterative_scan,
-- hnsw.max_scan_tuples) are taken from the CALLER's session — set them before
-- calling (utils/workload.py::apply_hnsw_settings). With a selective filter,
-- hnsw.iterative_scan must be on, or the index only ever yields ~ef_search
-- candidates and the cursor runs dry.
--
-- Algorithm:
--   1. Open a cursor over the HNSW index (cosine ORDER BY, optional filter,
--      optional in-scan guard). The query has no LIMIT, so without help the
--      planner would pick seqscan + sort (or a bitmap scan on the tag index);
--      we force the HNSW path with SET LOCAL enable_seqscan / bitmapscan = OFF.
--   2. OUTER LOOP: repeats until p_k rows collected OR budget exceeded.
--      INNER LOOP: FETCH one row at a time, collect up to v_batch_size rows,
--                  emit each via RETURN NEXT.
--      After each inner loop: read this backend's page counters. If pages
--      read since the start >= p_io_budget → CLOSE cursor and bail out
--      (reroute = 'budget_between_batches').
--   2b. IN-SCAN KILL SWITCH: a single FETCH can run thousands of index steps
--      while pgvector hunts for a row that passes the filter. The guard in
--      the cursor's WHERE clause checks the budget on every candidate tuple
--      and raises FVS01; the EXCEPTION handler below catches it and bails out
--      (reroute = 'budget_in_scan'). The cursor lives inside that
--      BEGIN...EXCEPTION block, so the abort closes it; rows already emitted
--      and all PL/pgSQL variables survive.
--   3. If the cursor bailed out OR ran dry (iterative scan hit
--      hnsw.max_scan_tuples; reroute = 'exhausted') with < p_k rows: hot-swap
--      to the fallback for the remaining rows, EXCLUDING ids already emitted
--      (no duplicates). The fallback disables only index scans, so the planner
--      picks the cheapest exact plan: a sequential scan, or (filtered queries)
--      a bitmap pre-filter on the fvs_tags GIN index that reads only matching
--      rows. Rows are labelled with the plan that actually ran:
--      source = 'seqscan' or 'prefilter'.
--
-- Both queries run via EXECUTE so they are planned at call time under the
-- SET LOCAL settings above. Static PL/pgSQL queries go through the plan
-- cache, which does not replan when planner GUCs change.
--
-- Returns one row per result:
--   rank            INT     — 1-based result rank
--   id              INT     — pathvqa row id
--   image_id        TEXT
--   question        TEXT
--   answer          TEXT
--   category        TEXT
--   distance        FLOAT   — cosine distance to query vector
--   source          TEXT    — 'hnsw', 'seqscan' or 'prefilter'
--   pages_at_fetch  INT     — logical pages read by this call (HNSW phase
--                             AND any fallback) when the row was emitted
--   reroute         TEXT    — on FALLBACK rows: why the fallback ran —
--                             'skip_hnsw' | 'budget_in_scan' |
--                             'budget_between_batches' | 'exhausted'.
--                             NULL on HNSW rows (they are
--                             streamed out before the outcome is known).
--                             No fallback rows ⇒ the query never rerouted.
-- =============================================================================
CREATE OR REPLACE FUNCTION fvs_search(
    p_query_vec   vector,
    p_k           INT     DEFAULT 10,
    p_io_budget   INT     DEFAULT 300,
    p_batch_size  INT     DEFAULT 50,
    p_filter_tag  INT     DEFAULT NULL,
    p_scan_guard  BOOLEAN DEFAULT TRUE
)
RETURNS TABLE (
    rank            INT,
    id              INT,
    image_id        TEXT,
    question        TEXT,
    answer          TEXT,
    category        TEXT,
    distance        FLOAT,
    source          TEXT,
    pages_at_fetch  INT,
    reroute         TEXT
)
LANGUAGE plpgsql
AS $$
DECLARE
    -- Cursor
    v_cursor            REFCURSOR;
    v_rec               RECORD;

    -- Row accounting
    v_fetched_total     INT     := 0;
    v_rank              INT     := 1;
    v_remaining         INT;
    v_batch_i           INT;        -- rows fetched in current inner batch
    v_batch_size        INT;        -- effective batch size (clamped)
    v_seen_ids          INT[]   := '{}';  -- ids emitted by the HNSW phase

    -- I/O telemetry
    v_oids              OID[];      -- relations counted toward the budget
    v_pages_start       INT;        -- backend page counter at function entry
    v_pages_cumulative  INT     := 0;

    -- Control flags
    v_bailed_out        BOOLEAN := FALSE;
    v_cursor_done       BOOLEAN := FALSE;
    v_reroute           TEXT    := 'none';

    -- Fallback
    v_fb_sql            TEXT;
    v_fb_source         TEXT    := 'seqscan';
    v_line              TEXT;
    v_seqscan_rec       RECORD;
BEGIN

    -- ── EFFECTIVE BATCH SIZE ─────────────────────────────────────────────────
    -- The between-batch check only runs BETWEEN batches. If one batch can hold
    -- all K rows, the cursor finishes before the first check. Clamp so there
    -- are ~5 checkpoints per query.
    v_batch_size := GREATEST(COALESCE(p_batch_size, 1), 1);
    IF v_batch_size >= p_k AND p_k > 1 THEN
        v_batch_size := GREATEST(1, p_k / 5);
        RAISE NOTICE 'fvs_search: p_batch_size=% >= p_k=%; clamped to % so the budget can be checked mid-flight',
            p_batch_size, p_k, v_batch_size;
    END IF;

    v_oids        := fvs_budget_rel_oids('pathvqa');
    v_pages_start := fvs_pages_read_by_backend();

    -- ── ROUTE: skip HNSW entirely? ──────────────────────────────────────────
    -- A budget <= 0 means the budget model / probe predicts the index will
    -- thrash: don't pay even the initial graph descent, go straight to the
    -- fallback (reroute = 'skip_hnsw').
    IF COALESCE(p_io_budget, 1) <= 0 THEN
        v_bailed_out := TRUE;
        v_reroute    := 'skip_hnsw';
    ELSE
        -- No LIMIT: we stream via FETCH. Without LIMIT the planner prefers
        -- seqscan + sort, so force the index.
        SET LOCAL enable_seqscan    = OFF;
        SET LOCAL enable_indexscan  = ON;
        SET LOCAL enable_bitmapscan = OFF;

        -- ── HNSW PHASE (sub-transaction so the in-scan guard can abort it) ───────
        BEGIN
            OPEN v_cursor FOR EXECUTE fvs_cursor_sql(p_filter_tag IS NOT NULL, COALESCE(p_scan_guard, FALSE))
                USING p_query_vec, p_filter_tag, v_oids, v_pages_start::BIGINT, p_io_budget;

            -- ── OUTER LOOP: repeats per batch ────────────────────────────────────
            WHILE v_fetched_total < p_k
                  AND NOT v_bailed_out
                  AND NOT v_cursor_done
            LOOP
                v_batch_i := 0;

                -- ── INNER LOOP: fetch one row at a time, up to v_batch_size ──────
                WHILE v_batch_i < v_batch_size
                      AND v_fetched_total < p_k
                LOOP
                    FETCH NEXT FROM v_cursor INTO v_rec;   -- may raise FVS01 (guard)

                    IF NOT FOUND THEN
                        -- Cursor exhausted (iterative scan hit hnsw.max_scan_tuples)
                        v_cursor_done := TRUE;
                        CLOSE v_cursor;
                        EXIT;
                    END IF;

                    -- ── EMIT ROW ─────────────────────────────────────────────────
                    rank           := v_rank;
                    id             := v_rec.id;
                    image_id       := v_rec.image_id;
                    question       := v_rec.question;
                    answer         := v_rec.answer;
                    category       := v_rec.category;
                    distance       := v_rec.distance;
                    source         := 'hnsw';
                    pages_at_fetch := GREATEST(fvs_pages_read_by_backend() - v_pages_start, 0);
                    reroute        := NULL;   -- outcome not known yet
                    RETURN NEXT;

                    v_seen_ids      := array_append(v_seen_ids, v_rec.id);
                    v_fetched_total := v_fetched_total + 1;
                    v_rank          := v_rank + 1;
                    v_batch_i       := v_batch_i + 1;
                END LOOP;

                -- ── BETWEEN-BATCH KILL SWITCH ────────────────────────────────────
                v_pages_cumulative := GREATEST(fvs_pages_read_by_backend() - v_pages_start, 0);
                IF v_pages_cumulative >= p_io_budget AND NOT v_cursor_done
                   AND v_fetched_total < p_k THEN
                    v_bailed_out := TRUE;
                    v_reroute    := 'budget_between_batches';
                    CLOSE v_cursor;
                    EXIT;
                END IF;
            END LOOP;

            -- Close cursor if still open (normal p_k-satisfied exit)
            IF NOT v_bailed_out AND NOT v_cursor_done THEN
                CLOSE v_cursor;
            END IF;

        EXCEPTION WHEN SQLSTATE 'FVS01' THEN
            -- ── IN-SCAN KILL SWITCH fired inside FETCH ───────────────────────────
            -- The sub-transaction rollback has already closed the cursor and
            -- undone the SET LOCALs above; rows emitted so far are kept.
            v_bailed_out := TRUE;
            v_reroute    := 'budget_in_scan';
        END;
    END IF;

    IF v_cursor_done AND v_fetched_total < p_k THEN
        v_reroute := 'exhausted';
    END IF;

    -- ── FALLBACK: HOT-SWAP TO THE CHEAPEST EXACT PLAN ───────────────────────
    -- State continuity: v_rank carries over from the HNSW phase, and
    -- v_seen_ids excludes rows already emitted, so the fallback returns the
    -- next-nearest rows instead of re-returning the top ones.
    IF (v_bailed_out OR v_cursor_done) AND v_fetched_total < p_k THEN
        v_remaining := p_k - v_fetched_total;

        -- No HNSW. Disable index scans; the planner picks seqscan or a GIN
        -- bitmap pre-filter. SET LOCAL lasts until the caller's transaction
        -- ends, not when this function returns.
        SET LOCAL enable_seqscan    = ON;
        SET LOCAL enable_indexscan  = OFF;
        SET LOCAL enable_bitmapscan = ON;

        v_fb_sql := $q$
            SELECT
                pv.id,
                pv.image_id,
                pv.question,
                pv.answer,
                pv.category,
                (pv.embedding <=> $1)::FLOAT AS distance
            FROM pathvqa pv
            WHERE pv.id <> ALL ($2)
        $q$
        -- Tag inlined as a literal (it is an INT, so no injection risk) so the
        -- planner can cost the GIN pre-filter against the seqscan.
        || CASE WHEN p_filter_tag IS NULL THEN ''
                ELSE format(' AND pv.fvs_tags @> ARRAY[%s]::INT[] ', p_filter_tag) END
        || ' ORDER BY pv.embedding <=> $1 LIMIT $3 ';

        -- Label rows with the plan the planner actually chose (planning only;
        -- EXPLAIN without ANALYZE reads no table pages).
        FOR v_line IN EXECUTE 'EXPLAIN ' || v_fb_sql USING p_query_vec, v_seen_ids, v_remaining LOOP
            IF v_line LIKE '%Bitmap Heap Scan%' THEN
                v_fb_source := 'prefilter';
            END IF;
        END LOOP;

        FOR v_seqscan_rec IN EXECUTE v_fb_sql USING p_query_vec, v_seen_ids, v_remaining
        LOOP
            rank           := v_rank;
            id             := v_seqscan_rec.id;
            image_id       := v_seqscan_rec.image_id;
            question       := v_seqscan_rec.question;
            answer         := v_seqscan_rec.answer;
            category       := v_seqscan_rec.category;
            distance       := v_seqscan_rec.distance;
            source         := v_fb_source;
            -- Includes the fallback scan's own reads, so total I/O is honest
            pages_at_fetch := GREATEST(fvs_pages_read_by_backend() - v_pages_start, 0);
            reroute        := v_reroute;
            RETURN NEXT;
            v_rank := v_rank + 1;
        END LOOP;
    END IF;

END;
$$;

-- ── GRANT EXECUTE ─────────────────────────────────────────────────────────────
-- Uncomment and replace 'your_app_user' before production deployment:
-- GRANT EXECUTE ON FUNCTION fvs_search(vector, INT, INT, INT, INT, BOOLEAN) TO your_app_user;

\echo '✓ fvs_search() deployed — cursor loop + between-batch & in-scan kill switches + fallback.'
\echo '✓ fvs_scan_guard() / fvs_budget_rel_oids() deployed (in-scan budget guard).'
\echo '✓ fvs_pages_read_by_backend() deployed (backend xact I/O counters).'
\echo '✓ fvs_table_pages_in_buffer() deployed (cache-residency diagnostic).'
\echo '✓ fvs_cursor_sql() / fvs_cursor_plan() deployed (plan verification).'
