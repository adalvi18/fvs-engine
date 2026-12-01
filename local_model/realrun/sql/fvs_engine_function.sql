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

-- ── Fast page counter over a resolved OID list ──────────────────────────────
-- Same counters as fvs_pages_read_by_backend(), without its catalog joins:
-- resolve the OIDs once per query (fvs_budget_rel_oids), then call this per
-- row. ~1 µs instead of ~30 µs.
CREATE OR REPLACE FUNCTION fvs_pages_for(p_oids OID[])
RETURNS BIGINT
LANGUAGE plpgsql
VOLATILE
AS $$
DECLARE
    o OID;
    n BIGINT := 0;
BEGIN
    FOREACH o IN ARRAY p_oids LOOP
        n := n + pg_stat_get_xact_blocks_fetched(o);
    END LOOP;
    RETURN n;
END;
$$;

-- ── Helper: the 4 relations an HNSW index scan reads ─────────────────────────
-- {heap, HNSW index, TOAST heap, TOAST index}; 0 where absent (counter = 0).
CREATE OR REPLACE FUNCTION fvs_scan_rel_oids(p_relname   TEXT DEFAULT 'pathvqa',
                                             p_indexname TEXT DEFAULT 'pathvqa_hnsw_idx')
RETURNS OID[]
LANGUAGE sql
STABLE
AS $$
    SELECT ARRAY[
        c.oid,
        COALESCE(to_regclass(p_indexname)::OID, 0),
        c.reltoastrelid,
        COALESCE((SELECT i.indexrelid FROM pg_index i
                  WHERE c.reltoastrelid <> 0 AND i.indrelid = c.reltoastrelid LIMIT 1), 0)
    ]::OID[]
    FROM pg_class c WHERE c.oid = to_regclass(p_relname);
$$;

-- ── In-scan budget guard ─────────────────────────────────────────────────────
-- WHY THIS EXISTS: fvs_search() checks the budget between FETCHes, but
-- pgvector cannot return a row until one passes the filter. With a
-- negatively correlated filter the graph search can read 20K+ pages inside
-- a SINGLE FETCH, long before control returns to the PL/pgSQL loop.
--
-- PostgreSQL evaluates a scan's WHERE clause on EVERY tuple the index
-- produces, including the ones the filter rejects. fvs_guard_filter() IS the
-- cursor's whole WHERE clause: it first checks the page budget, then applies
-- the tag filter. Folding both into one expression guarantees the budget
-- check runs first on every candidate tuple, whatever order the planner
-- would give separate predicates.
--
-- It is a single-SELECT SQL function with no FROM, so the planner INLINES it
-- into the scan: per tuple that costs four built-in counter reads and an
-- array test, with no function-call or SPI overhead. (An earlier PL/pgSQL
-- version ran a query per tuple, adding ~8 ms to scans that visit thousands
-- of tuples.) Over budget, it calls fvs_budget_exceeded(), which raises
-- SQLSTATE FVS01; fvs_search() catches that and hot-swaps.
--
-- Residual overshoot: pgvector reads part of the graph (the initial
-- ef_search descent) before it yields the first candidate, so the guard
-- first fires a few hundred pages past the budget.
DROP FUNCTION IF EXISTS fvs_scan_guard(OID[], BIGINT, INT);

CREATE OR REPLACE FUNCTION fvs_budget_exceeded(p_budget INT)
RETURNS BOOLEAN
LANGUAGE plpgsql
VOLATILE
AS $$
BEGIN
    RAISE EXCEPTION 'fvs_search: I/O budget of % pages exceeded inside the index scan', p_budget
        USING ERRCODE = 'FVS01';
END;
$$;

-- p_scan = fvs_scan_rel_oids(); p_start = sum of their counters at cursor
-- open; p_filter = tags a row must ALL contain (NULL = unfiltered).
CREATE OR REPLACE FUNCTION fvs_guard_filter(p_scan   OID[],
                                            p_start  BIGINT,
                                            p_budget INT,
                                            p_tags   INT[],
                                            p_filter INT[])
RETURNS BOOLEAN
LANGUAGE sql
VOLATILE
AS $$
    SELECT CASE
        WHEN pg_stat_get_xact_blocks_fetched(p_scan[1])
           + pg_stat_get_xact_blocks_fetched(p_scan[2])
           + pg_stat_get_xact_blocks_fetched(p_scan[3])
           + pg_stat_get_xact_blocks_fetched(p_scan[4])
           - p_start > p_budget
        THEN fvs_budget_exceeded(p_budget)
        ELSE (p_filter IS NULL OR p_tags @> p_filter)
    END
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
DROP FUNCTION IF EXISTS fvs_search(vector, INT, INT, INT, INT, BOOLEAN);   -- single-tag filter
DROP FUNCTION IF EXISTS fvs_guard_filter(OID[], BIGINT, INT, INT[], INT);

-- ── Helper: the exact SQL the HNSW cursor runs ───────────────────────────────
-- Parameters of the returned SQL:
--   $1 = query vector, $2 = filter tags (INT[]: a row must contain ALL of
--        them; NULL = unfiltered),
--   $3 = fvs_scan_rel_oids(), $4 = their page counters at start, $5 = budget
--        ($3–$5 only used when p_guarded; the guarded WHERE also applies
--        the tag filter, see fvs_guard_filter()).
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
    || CASE WHEN p_guarded
            THEN ' AND fvs_guard_filter($3, $4, $5, pv.fvs_tags, $2::INT[]) '
            WHEN p_filtered
            THEN ' AND pv.fvs_tags @> $2::INT[] '
            ELSE '' END
    || ' ORDER BY pv.embedding <=> $1 ';
$$;

-- ── Helper: EXPLAIN the cursor query under the same planner settings ─────────
-- Use this to verify the cursor really walks the HNSW index:
--   SELECT * FROM fvs_cursor_plan('[...]'::vector);              -- unfiltered
--   SELECT * FROM fvs_cursor_plan('[...]'::vector, 17);          -- workload tag 17
--   SELECT * FROM fvs_cursor_plan('[...]'::vector, 17, TRUE);    -- + in-scan guard
-- Expect "Index Scan using pathvqa_hnsw_idx on pathvqa pv"; with the guard,
-- the Filter line is one inlined CASE: the pg_stat_get_xact_blocks_fetched
-- budget test first, the fvs_tags test in its ELSE branch.
-- Runs inside the caller's transaction; SET LOCAL lasts until it ends.
DROP FUNCTION IF EXISTS fvs_cursor_plan(vector, INT);
DROP FUNCTION IF EXISTS fvs_cursor_plan(vector, INT, BOOLEAN);
CREATE OR REPLACE FUNCTION fvs_cursor_plan(p_query_vec  vector,
                                           p_filter     INT[]   DEFAULT NULL,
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
    FOR v_line IN EXECUTE 'EXPLAIN ' || fvs_cursor_sql(p_filter IS NOT NULL, p_guarded)
        USING p_query_vec, p_filter, fvs_scan_rel_oids(), 0::BIGINT, 2147483647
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
--   p_filter      INT[]    — optional workload filter: only rows with
--                            fvs_tags @> p_filter (ALL listed tags) qualify (NULL =
--                            unfiltered). See phase1_oracle/generate_workload.py.
--   p_scan_guard  BOOLEAN  — TRUE (default): also enforce the budget INSIDE
--                            the index scan via fvs_guard_filter(). FALSE: only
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
    p_filter      INT[]   DEFAULT NULL,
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
    v_scan_oids         OID[];      -- the 4 an HNSW scan reads (in-scan guard)
    v_other_idx         OID[];      -- every other index (GIN tags, btrees)
    v_other_before      BIGINT;     -- their counters before the fallback
    v_pages_start       BIGINT;     -- backend page counter at function entry
    v_pages_cumulative  INT     := 0;

    -- Control flags
    v_bailed_out        BOOLEAN := FALSE;
    v_cursor_done       BOOLEAN := FALSE;
    v_reroute           TEXT    := 'none';

    -- Fallback
    v_fb_sql            TEXT;
    v_fb_source         TEXT;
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
    v_scan_oids   := fvs_scan_rel_oids('pathvqa', 'pathvqa_hnsw_idx');
    SELECT COALESCE(array_agg(o), '{}') INTO v_other_idx
      FROM unnest(v_oids) o WHERE o <> ALL (v_scan_oids);
    v_pages_start := fvs_pages_for(v_oids);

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
            OPEN v_cursor FOR EXECUTE fvs_cursor_sql(p_filter IS NOT NULL, COALESCE(p_scan_guard, FALSE))
                USING p_query_vec, p_filter, v_scan_oids, fvs_pages_for(v_scan_oids), p_io_budget;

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
                    pages_at_fetch := GREATEST(fvs_pages_for(v_oids) - v_pages_start, 0)::INT;
                    reroute        := NULL;   -- outcome not known yet
                    RETURN NEXT;

                    v_seen_ids      := array_append(v_seen_ids, v_rec.id);
                    v_fetched_total := v_fetched_total + 1;
                    v_rank          := v_rank + 1;
                    v_batch_i       := v_batch_i + 1;
                END LOOP;

                -- ── BETWEEN-BATCH KILL SWITCH ────────────────────────────────────
                v_pages_cumulative := GREATEST(fvs_pages_for(v_oids) - v_pages_start, 0)::INT;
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
        -- Tags inlined as a quoted literal (%L) so the planner can cost the
        -- GIN pre-filter against the seqscan from real statistics.
        || CASE WHEN p_filter IS NULL THEN ''
                ELSE format(' AND pv.fvs_tags @> %L::INT[] ', p_filter) END
        || ' ORDER BY pv.embedding <=> $1 LIMIT $3 ';

        -- Label rows with the plan that actually ran, read from the page
        -- counters (no second planning pass): if any non-HNSW index (the GIN
        -- tag index) was read, it was the bitmap pre-filter. Both plans sort
        -- before returning the first row, so the scan is complete by then.
        v_other_before := fvs_pages_for(v_other_idx);

        FOR v_seqscan_rec IN EXECUTE v_fb_sql USING p_query_vec, v_seen_ids, v_remaining
        LOOP
            rank           := v_rank;
            id             := v_seqscan_rec.id;
            image_id       := v_seqscan_rec.image_id;
            question       := v_seqscan_rec.question;
            answer         := v_seqscan_rec.answer;
            category       := v_seqscan_rec.category;
            distance       := v_seqscan_rec.distance;
            IF v_fb_source IS NULL THEN
                v_fb_source := CASE WHEN fvs_pages_for(v_other_idx) > v_other_before
                                    THEN 'prefilter' ELSE 'seqscan' END;
            END IF;
            source         := v_fb_source;
            -- Includes the fallback scan's own reads, so total I/O is honest
            pages_at_fetch := GREATEST(fvs_pages_for(v_oids) - v_pages_start, 0)::INT;
            reroute        := v_reroute;
            RETURN NEXT;
            v_rank := v_rank + 1;
        END LOOP;
    END IF;

END;
$$;

-- ── GRANT EXECUTE ─────────────────────────────────────────────────────────────
-- Uncomment and replace 'your_app_user' before production deployment:
-- GRANT EXECUTE ON FUNCTION fvs_search(vector, INT, INT, INT, INT[], BOOLEAN) TO your_app_user;

\echo '✓ fvs_search() deployed — cursor loop + between-batch & in-scan kill switches + fallback.'
\echo '✓ fvs_guard_filter() / fvs_pages_for() / fvs_scan_rel_oids() deployed (in-scan budget guard).'
\echo '✓ fvs_pages_read_by_backend() deployed (backend xact I/O counters).'
\echo '✓ fvs_table_pages_in_buffer() deployed (cache-residency diagnostic).'
\echo '✓ fvs_cursor_sql() / fvs_cursor_plan() deployed (plan verification).'
