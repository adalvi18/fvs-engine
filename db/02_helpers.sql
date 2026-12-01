-- 02_helpers.sql
-- Supporting SQL functions: the page counter, the one place pgvector scan settings are
-- fixed, the in-scan budget guard, and the pre-filter fallback plan. Merged from several
-- small files (2026-12-01) since none of them are independent `make` targets of their
-- own -- `make index` always loads all of db/ together, so one fewer file is pure
-- simplification with nothing to break.
--
-- pages_accessed(): number of 8KB pages touched so far IN THE CURRENT TRANSACTION,
-- summed over the table, the HNSW index and the age B-tree.
--
-- It counts every page access (buffer hit OR disk read), so a warm cache does not
-- hide thrashing. It is cumulative inside a transaction, so always take a
-- difference: p1 - p0.
--
-- Written in PL/pgSQL on purpose: relation names are resolved at call time, so
-- this file can be loaded before or after the indexes exist.

CREATE OR REPLACE FUNCTION pages_accessed() RETURNS bigint
LANGUAGE plpgsql VOLATILE AS $$
DECLARE
    total   bigint := 0;
    rel     text;
    toast   oid;
    toast_i oid;
BEGIN
    FOREACH rel IN ARRAY ARRAY['items', 'items_hnsw', 'items_age_idx'] LOOP
        IF to_regclass(rel) IS NOT NULL THEN
            total := total + COALESCE(pg_stat_get_xact_blocks_fetched(to_regclass(rel)::oid), 0);
        END IF;
    END LOOP;

    -- safeguard: the TOAST table of items (and its index) if vectors were ever moved there
    SELECT reltoastrelid INTO toast FROM pg_class WHERE oid = to_regclass('items')::oid;
    IF toast IS NOT NULL AND toast <> 0 THEN
        total := total + COALESCE(pg_stat_get_xact_blocks_fetched(toast), 0);
        SELECT indexrelid INTO toast_i FROM pg_index WHERE indrelid = toast LIMIT 1;
        IF toast_i IS NOT NULL THEN
            total := total + COALESCE(pg_stat_get_xact_blocks_fetched(toast_i), 0);
        END IF;
    END IF;
    RETURN total;
END;
$$;


-- set_search_params(): ONE place that fixes the pgvector scan settings used by probe(),
-- trace_search() and adaptive_vector_search(). They MUST be identical in all three,
-- otherwise the page counts seen at training time differ from those seen at run time
-- (hnsw.max_scan_tuples in particular changes the pages touched per fetched row).
-- hnsw.ef_search is left at the session default (config: search.ef_search).

CREATE OR REPLACE FUNCTION set_search_params() RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
    PERFORM set_config('hnsw.iterative_scan',  'relaxed_order', true);
    PERFORM set_config('hnsw.max_scan_tuples', '20000',         true);
END;
$$;


-- In-scan budget guard, adapted from the technique in Aryan's separate FVS Engine
-- repo (fvs-engine/sql/fvs_engine_function.sql, see vector-duo/fvs-engine/README.md
-- in the vault). Not copied code: our filter is a numeric range on `age_bucket`,
-- not his tag-array containment, and our table has no TOAST (STORAGE PLAIN), so the
-- oid bookkeeping is simpler. Same underlying idea.
--
-- WHY: trace_search() and adaptive_vector_search() used to check the budget only
-- BETWEEN batches, filtering age_bucket in PL/pgSQL after each row was already
-- fetched. That is fine when every fetch costs about the same (our cursor was
-- unfiltered, so it was), but it means the filter predicate is never pushed into
-- the index scan itself -- the planner can't skip non-matching candidates before
-- returning them. guard_filter() below IS the cursor's WHERE clause: PostgreSQL
-- evaluates it on every candidate tuple before deciding whether to emit a row, so
-- pushing the age_bucket test there (instead of after FETCH) lets invalid rows be
-- skipped inside the scan rather than paid for and then discarded. For
-- adaptive_vector_search() specifically, folding a budget check into the same
-- expression (CASE ... THEN raise an exception ... ELSE the filter test) also
-- catches a budget overrun mid-scan, not just at the next batch boundary.
--
-- budget_exceeded() raises a custom SQLSTATE; adaptive_vector_search() catches it
-- to trigger the bailout. guard_filter() is a single-SELECT SQL function with no
-- FROM clause, so the planner inlines it into the scan (cheap: two counter reads
-- and a comparison per candidate, no function-call overhead).

CREATE OR REPLACE FUNCTION budget_exceeded(p_budget bigint) RETURNS boolean
LANGUAGE plpgsql VOLATILE AS $$
BEGIN
    RAISE EXCEPTION 'adaptive_vector_search: page budget of % exceeded inside the index scan', p_budget
        USING ERRCODE = 'VD001';
END;
$$;

-- p_heap/p_hnsw: oids of `items` and `items_hnsw`, resolved once before OPEN (not
-- per tuple). p_start: pages_accessed()-style counter over just those two
-- relations, read at the same point. p_budget <= 0 disables the guard (used when
-- budget_unit = 'rows', where the between-batch row count is already exact).
CREATE OR REPLACE FUNCTION guard_filter(p_heap oid, p_hnsw oid, p_start bigint, p_budget bigint,
                                        p_age_bucket smallint, p_filter_max int)
RETURNS boolean
LANGUAGE sql VOLATILE AS $$
    SELECT CASE
        WHEN p_budget > 0
         AND pg_stat_get_xact_blocks_fetched(p_heap) + pg_stat_get_xact_blocks_fetched(p_hnsw) - p_start > p_budget
        THEN budget_exceeded(p_budget)
        ELSE p_age_bucket < p_filter_max
    END
$$;


-- prefilter_search(): Plan B, apply the filter first, then rank the surviving rows
-- exactly. enable_indexscan = off removes the HNSW index (it only supports plain index
-- scans), so the planner uses the B-tree (bitmap scan) or a sequential scan on
-- age_bucket and then sorts by exact distance. The setting is restored before returning.
-- (Was its own file, db/04_prefilter_search.sql, merged in here 2026-12-01.)

CREATE OR REPLACE FUNCTION prefilter_search(q vector, k int, filter_max int)
RETURNS TABLE (item_id int, distance float8)
LANGUAGE plpgsql AS $$
DECLARE
    old_setting text := current_setting('enable_indexscan');
BEGIN
    PERFORM set_config('enable_indexscan', 'off', true);

    RETURN QUERY
        SELECT t.id, (t.embedding <-> q)::float8
        FROM items t
        WHERE t.age_bucket < filter_max
        ORDER BY t.embedding <-> q
        LIMIT k;

    PERFORM set_config('enable_indexscan', old_setting, true);
END;
$$;
