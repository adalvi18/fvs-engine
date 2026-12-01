-- 05_adaptive_search.sql
-- The Planner's main function: run the HNSW cursor in batches, enforce the budget
-- and the fetch cap that the Estimator predicted, and bail out to the pre-filter
-- plan if the budget is blown.
--
--   adaptive_vector_search(q, k, filter_max, budget, fetch_cap, batch_size,
--                          budget_unit, max_rows)
--
--   budget       limit on pages accessed (budget_unit = 'pages') or on rows fetched
--                (budget_unit = 'rows', the NDC-style proxy used for RQ4).
--   fetch_cap    stop once this many rows were fetched AND k valid rows were found.
--   Returns the k best valid rows (item_id, distance), closest first.
--
-- Stats for the harness, read in the SAME transaction after the call:
--   current_setting('vduo.pages')              total pages accessed (incl. fallback)
--   current_setting('vduo.pages_at_bailout')   pages when the bailout fired, else 0
--   current_setting('vduo.rows_fetched')
--   current_setting('vduo.batches')
--   current_setting('vduo.bailed')             't' or 'f'
--
-- 2026-11-30: reverted from the single-number (page budget only) contract. That
-- migration measured worse on our own numbers (higher latency, pages, violation and
-- regret -- see docs/RESULTS.md, "migrated to the single-number contract" then
-- "reverted to the two-number contract"), so the two-number contract is back.
--
-- The HNSW cursor pushes `age_bucket < filter_max` into its WHERE clause via
-- guard_filter() (db/02_helpers.sql), instead of filtering in this loop after
-- each FETCH. For budget_unit = 'pages', the same guard also carries the page
-- budget, so it can fire mid-FETCH (not just between batches) -- see
-- db/02_helpers.sql's comment and docs/RESULTS.md for why. Every fetched row is
-- therefore already valid (rows_fetched and the old valid_found are now the same
-- thing), and `used` for budget_unit = 'rows' is unaffected (it already counted
-- exactly, row by row, with no "hidden work inside one fetch" to catch sooner).

-- the single-number migration's 6-parameter signature (q, k, filter_max, budget,
-- batch_size, max_rows) is gone, not just defaulted -- drop it so it isn't left as a
-- stale overload ambiguous with this one.
DROP FUNCTION IF EXISTS adaptive_vector_search(vector, int, int, bigint, int, int);

CREATE OR REPLACE FUNCTION adaptive_vector_search(
    q           vector,
    k           int,
    filter_max  int,
    budget      bigint,
    fetch_cap   int,
    batch_size  int  DEFAULT 50,
    budget_unit text DEFAULT 'pages',
    max_rows    int  DEFAULT 20000
)
RETURNS TABLE (item_id int, distance float8)
LANGUAGE plpgsql AS $$
DECLARE
    cur          refcursor;
    r            record;
    ids          int[]    := '{}';
    ds           float8[] := '{}';
    n_rows       int := 0;
    n_batches    int := 0;
    j            int;
    exhausted    boolean := false;
    used         bigint;
    p0           bigint := pages_accessed();
    p_bail       bigint := 0;
    bail         boolean := false;
    old_seq      text := current_setting('enable_seqscan');
    old_sort     text := current_setting('enable_sort');
    v_heap       oid := to_regclass('items')::oid;
    v_hnsw       oid := to_regclass('items_hnsw')::oid;
    v_scan_start bigint;
    v_guard_budget bigint;
BEGIN
    PERFORM set_search_params();

    -- the in-scan guard only carries a real budget for the 'pages' unit; 'rows'
    -- counts exactly between batches already, so disable the guard's exception
    -- (guard_filter treats budget <= 0 as "filter only, never raise").
    v_guard_budget := CASE WHEN budget_unit = 'pages' THEN budget ELSE 0 END;
    v_scan_start := pg_stat_get_xact_blocks_fetched(v_heap) + pg_stat_get_xact_blocks_fetched(v_hnsw);

    -- Force the HNSW index scan. Without a LIMIT the planner prefers a sequential scan
    -- plus a full sort, which would do ALL the work on the first FETCH and make the
    -- batch loop (and the bailout) pointless. The plan is fixed when the cursor is
    -- opened, so the settings can be restored right after OPEN.
    PERFORM set_config('enable_seqscan', 'off', true);
    PERFORM set_config('enable_sort',    'off', true);

    BEGIN  -- sub-transaction: the in-scan guard aborts via a raised exception inside FETCH
        OPEN cur FOR
            SELECT t.id, (t.embedding <-> q)::float8 AS d
            FROM items t
            WHERE guard_filter(v_heap, v_hnsw, v_scan_start, v_guard_budget, t.age_bucket, filter_max)
            ORDER BY t.embedding <-> q;
        PERFORM set_config('enable_seqscan', old_seq,  true);
        PERFORM set_config('enable_sort',    old_sort, true);

        LOOP
            -- one micro-batch
            j := 0;
            WHILE j < batch_size LOOP
                FETCH cur INTO r;   -- may raise SQLSTATE VD001 (in-scan guard)
                IF NOT FOUND THEN
                    exhausted := true;
                    EXIT;
                END IF;
                j := j + 1;
                n_rows := n_rows + 1;
                ids := ids || r.id;   -- already passed the filter, see guard_filter()
                ds  := ds  || r.d;
            END LOOP;
            n_batches := n_batches + 1;

            -- check 1: enough rows and past the predicted fetch cap -> stop, success
            IF n_rows >= fetch_cap AND n_rows >= k THEN
                EXIT;
            END IF;

            -- check 2: budget blown (between batches), cursor exhausted or hard row limit -> bail out
            IF budget_unit = 'pages' THEN
                used := pages_accessed() - p0;
            ELSE
                used := n_rows;
            END IF;

            IF used > budget OR exhausted OR n_rows >= max_rows THEN
                bail := true;
                p_bail := pages_accessed() - p0;
                EXIT;
            END IF;
        END LOOP;

        IF NOT bail THEN
            CLOSE cur;
        END IF;

    EXCEPTION WHEN SQLSTATE 'VD001' THEN
        -- in-scan guard fired mid-FETCH: the sub-transaction rollback already closed
        -- the cursor and undid every SET LOCAL made inside this block (including the
        -- restore above), so redo it here -- prefilter_search() below only manages
        -- enable_indexscan itself and assumes enable_seqscan is in its normal state.
        -- ids/ds/n_rows are plain PL/pgSQL variables, not database state, so they
        -- survive the rollback untouched.
        PERFORM set_config('enable_seqscan', old_seq,  true);
        PERFORM set_config('enable_sort',    old_sort, true);
        bail   := true;
        p_bail := pages_accessed() - p0;
    END;

    IF bail THEN
        PERFORM set_config('vduo.pages_at_bailout', p_bail::text, true);
        RETURN QUERY SELECT * FROM prefilter_search(q, k, filter_max);
    ELSE
        PERFORM set_config('vduo.pages_at_bailout', '0', true);
        RETURN QUERY
            SELECT u.vid, u.vd
            FROM unnest(ids, ds) AS u(vid, vd)
            ORDER BY u.vd
            LIMIT k;
    END IF;

    PERFORM set_config('vduo.pages',        (pages_accessed() - p0)::text, true);
    PERFORM set_config('vduo.rows_fetched', n_rows::text,                  true);
    PERFORM set_config('vduo.batches',      n_batches::text,               true);
    PERFORM set_config('vduo.bailed',       CASE WHEN bail THEN 't' ELSE 'f' END, true);
END;
$$;
