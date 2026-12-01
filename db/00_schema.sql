-- 00_schema.sql
-- Table that holds the (semi-synthetic) PathVQA/PLIP vectors plus the synthetic
-- age metadata used as the SQL filter.
--
-- Change vector(512) if PLIP turns out to have a different dimension
-- (check `data.dim` in config.yaml, make_data.py asserts they match).

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS items CASCADE;

CREATE TABLE items (
    id          integer PRIMARY KEY,
    embedding   vector(512) NOT NULL,
    cluster_id  smallint    NOT NULL,   -- k-means cluster (kept for analysis only)
    age_bucket  smallint    NOT NULL,   -- 0..99, filter is: age_bucket < filter_max
    study_id    integer     NOT NULL    -- random, unused filter column
);

-- Keep the 2 KB vectors INLINE in the heap pages. By default a 512-float vector is moved
-- to a TOAST table, which would hide the vector reads from the heap page counts and make
-- the "page access per candidate" effect depend on TOAST internals. With PLAIN, one heap
-- row = one vector and about 3 rows share an 8 KB page. State this choice in the report.
-- (pages_accessed() also counts the TOAST relation, as a safeguard.)
ALTER TABLE items ALTER COLUMN embedding SET STORAGE PLAIN;
