-- 03_probe_trace.sql
-- Two functions used by the Estimator side:
--
--   probe(q, filter_max, n)          first n neighbors from the HNSW cursor, with a
--                                    valid flag. Python turns this into features.
--   trace_search(q, k, filter_max,   runs the HNSW cursor to completion (no bailout)
--                batch_size, max_rows) and returns ONE ROW PER BATCH. This is the
--                                    training data for both heads.
--
-- probe() reads the HNSW index through an UNFILTERED cursor (ORDER BY distance, no
-- WHERE) and applies the filter in the loop on purpose: its whole job is to expose
-- the raw mix of valid/invalid neighbors (valid_ratio, gap, first_valid_rank, ...)
-- as features, which an in-scan filter would hide. Do not change this to a WHERE
-- clause -- it would silently break every probe feature that depends on seeing
-- rejected candidates.
--
-- trace_search() instead pushes `age_bucket < filter_max` into the cursor's WHERE
-- clause via guard_filter() (see db/02_helpers.sql), matching adaptive_vector_search()
-- (train/serve must see the same mechanism, CLAUDE.md rule 2). Every fetched row is
-- therefore already valid, so rows_fetched and valid_found are now always equal --
-- that is expected, not a bug (see docs/SPEC.md for the labels/features this feeds).
-- hnsw.iterative_scan lets the index keep returning rows past ef_search.
--
-- Stats side channel: after a call, `SELECT current_setting('vduo.pages')` (same
-- transaction) gives pages accessed by that call.

CREATE OR REPLACE FUNCTION probe(q vector, filter_max int, n int DEFAULT 50)
RETURNS TABLE (rank int, item_id int, distance float8, valid boolean)
LANGUAGE plpgsql AS $$
DECLARE
    cur refcursor;
    r   record;
    i   int := 0;
    p0  bigint := pages_accessed();
    old_seq  text := current_setting('enable_seqscan');
    old_sort text := current_setting('enable_sort');
BEGIN
    PERFORM set_search_params();

    -- Force the HNSW index scan. Without a LIMIT the planner prefers a sequential scan
    -- plus a full sort, which would do ALL the work on the first FETCH and make the
    -- batch loop (and the bailout) pointless. The plan is fixed when the cursor is
    -- opened, so the settings can be restored right after OPEN.
    PERFORM set_config('enable_seqscan', 'off', true);
    PERFORM set_config('enable_sort',    'off', true);
    OPEN cur FOR
        SELECT t.id, t.age_bucket, (t.embedding <-> q)::float8 AS d
        FROM items t
        ORDER BY t.embedding <-> q;
    PERFORM set_config('enable_seqscan', old_seq,  true);
    PERFORM set_config('enable_sort',    old_sort, true);

    LOOP
        EXIT WHEN i >= n;
        FETCH cur INTO r;
        EXIT WHEN NOT FOUND;
        i := i + 1;
        rank     := i;
        item_id  := r.id;
        distance := r.d;
        valid    := r.age_bucket < filter_max;
        RETURN NEXT;
    END LOOP;

    CLOSE cur;
    PERFORM set_config('vduo.pages', (pages_accessed() - p0)::text, true);
END;
$$;


CREATE OR REPLACE FUNCTION trace_search(
    q          vector,
    k          int,
    filter_max int,
    batch_size int DEFAULT 50,
    max_rows   int DEFAULT 20000
)
RETURNS TABLE (
    batch_no     int,
    rows_fetched int,
    valid_found  int,
    pages        bigint,     -- cumulative pages accessed since the call started
    elapsed_ms   float8,     -- cumulative wall time since the call started
    topk_ids     int[],      -- best k VALID ids so far, closest first
    topk_dists   float8[]
)
LANGUAGE plpgsql AS $$
DECLARE
    cur       refcursor;
    r         record;
    ids       int[]    := '{}';
    ds        float8[] := '{}';
    n_rows    int := 0;
    n_valid   int := 0;
    b         int := 0;
    j         int;
    exhausted boolean := false;
    p0        bigint := pages_accessed();
    t0        timestamptz := clock_timestamp();
    old_seq   text := current_setting('enable_seqscan');
    old_sort  text := current_setting('enable_sort');
    v_heap    oid := to_regclass('items')::oid;
    v_hnsw    oid := to_regclass('items_hnsw')::oid;
BEGIN
    PERFORM set_search_params();

    -- Force the HNSW index scan. Without a LIMIT the planner prefers a sequential scan
    -- plus a full sort, which would do ALL the work on the first FETCH and make the
    -- batch loop (and the bailout) pointless. The plan is fixed when the cursor is
    -- opened, so the settings can be restored right after OPEN.
    PERFORM set_config('enable_seqscan', 'off', true);
    PERFORM set_config('enable_sort',    'off', true);
    OPEN cur FOR
        SELECT t.id, (t.embedding <-> q)::float8 AS d
        FROM items t
        WHERE guard_filter(v_heap, v_hnsw, 0, 0, t.age_bucket, filter_max)
        ORDER BY t.embedding <-> q;
    PERFORM set_config('enable_seqscan', old_seq,  true);
    PERFORM set_config('enable_sort',    old_sort, true);

    LOOP
        j := 0;
        WHILE j < batch_size LOOP
            FETCH cur INTO r;
            IF NOT FOUND THEN
                exhausted := true;
                EXIT;
            END IF;
            j := j + 1;
            n_rows  := n_rows + 1;
            n_valid := n_valid + 1;   -- every fetched row already passed the filter
            ids := ids || r.id;
            ds  := ds  || r.d;
        END LOOP;

        EXIT WHEN j = 0;   -- nothing fetched in this batch

        b := b + 1;
        batch_no     := b;
        rows_fetched := n_rows;
        valid_found  := n_valid;
        pages        := pages_accessed() - p0;
        elapsed_ms   := extract(epoch FROM clock_timestamp() - t0) * 1000.0;

        SELECT array_agg(x.vid ORDER BY x.vd), array_agg(x.vd ORDER BY x.vd)
          INTO topk_ids, topk_dists
          FROM (SELECT u.vid, u.vd FROM unnest(ids, ds) AS u(vid, vd)
                ORDER BY u.vd LIMIT k) x;

        RETURN NEXT;

        EXIT WHEN exhausted OR n_rows >= max_rows;
    END LOOP;

    CLOSE cur;
END;
$$;
