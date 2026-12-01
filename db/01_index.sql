-- 01_index.sql
-- Run AFTER the table is loaded (make data), building the HNSW index on empty
-- data is slow and gives a worse graph.
--
-- Index names are used by pages_accessed() in 02_helpers.sql. Do not rename.

SET maintenance_work_mem = '1GB';
SET max_parallel_maintenance_workers = 4;

DROP INDEX IF EXISTS items_hnsw;
DROP INDEX IF EXISTS items_age_idx;

CREATE INDEX items_age_idx ON items (age_bucket);

CREATE INDEX items_hnsw ON items
    USING hnsw (embedding vector_l2_ops)
    WITH (m = 16, ef_construction = 64);

ANALYZE items;
