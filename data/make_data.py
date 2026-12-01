"""Build and load the table.

Pipeline
  1. base vectors      real PathVQA images embedded with PLIP (source: plip), or a synthetic
                       Gaussian mixture for quick tests (source: fake)
  2. hold out          a fraction of the BASE vectors becomes the query pool, so no query has
                       a near-duplicate inside the table
  3. scale up          table rows = jittered copies of the remaining base vectors
                       (semi-synthetic, say so in the report)
  4. clusters          k-means on the table vectors
  5. age buckets       clusters are put in a random order and rows are ranked by it, so
                       `age_bucket < s` is a union of whole clusters holding s percent of the
                       rows (the last cluster at the boundary may be cut)
  6. load              schema + COPY into Postgres (indexes come later, see `make index`)

Run from the repo root:
    python -m data.make_data
    python -m data.make_data --source fake --n-table 20000      # quick test, no PLIP needed
"""
import argparse
import json

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from common import ROOT, artifacts_dir, connect, load_config, run_sql_file, vec_literal


def l2_normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def embed_plip(cfg):
    """Embed every UNIQUE PathVQA image with PLIP. Returns an (n_images, dim) array."""
    import hashlib
    import io

    import torch
    from datasets import Image as HFImage
    from datasets import load_dataset
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    d = cfg["data"]
    ds = load_dataset(d["hf_dataset"])

    # The same image appears in many QA rows. Hash the raw bytes and keep one copy.
    unique = {}
    for split in ds.keys():
        part = ds[split].cast_column("image", HFImage(decode=False))
        for row in part:
            raw = row["image"]["bytes"]
            unique.setdefault(hashlib.md5(raw).hexdigest(), raw)
    raws = list(unique.values())
    print(f"PathVQA: {len(raws)} unique images")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(d["plip_model"]).to(device).eval()
    proc = CLIPProcessor.from_pretrained(d["plip_model"])

    chunks = []
    bs = d["embed_batch_size"]
    with torch.no_grad():
        for start in range(0, len(raws), bs):
            imgs = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws[start:start + bs]]
            inputs = proc(images=imgs, return_tensors="pt").to(device)
            feats = model.get_image_features(**inputs)
            if not torch.is_tensor(feats):          # some transformers versions wrap the output
                feats = feats.pooler_output
            chunks.append(feats.cpu().numpy())
            if (start // bs) % 10 == 0:
                print(f"  embedded {start + len(imgs)}/{len(raws)}")
    return l2_normalize(np.concatenate(chunks))


def fake_bases(cfg, rng):
    """Synthetic stand-in for PLIP vectors: a Gaussian mixture on the unit sphere."""
    d = cfg["data"]
    n, dim = d["n_fake_bases"], d["dim"]
    centers = rng.normal(size=(40, dim)).astype(np.float32)
    which = rng.integers(0, len(centers), size=n)
    return l2_normalize(centers[which] + 0.7 * rng.normal(size=(n, dim)).astype(np.float32))


def get_bases(cfg, rng):
    art = artifacts_dir(cfg)
    if cfg["data"]["source"] == "fake":
        return fake_bases(cfg, rng)
    cache = art / "real_embeddings.npy"
    if cache.exists():
        print(f"using cached {cache}")
        return np.load(cache)
    bases = embed_plip(cfg)
    np.save(cache, bases)
    return bases


def jitter(rng, base_vecs, sigma):
    """Add Gaussian noise of norm ~sigma to each (unit-norm) vector, then renormalize."""
    noise = rng.normal(size=base_vecs.shape).astype(np.float32)
    noise *= sigma / np.linalg.norm(noise, axis=1, keepdims=True)
    return l2_normalize(base_vecs + noise)


def make_age_buckets(labels, n_clusters, rng):
    """Bucket 0..99 per row so that `age_bucket < s` holds exactly s percent of the rows
    and is made of WHOLE clusters (plus at most one partial cluster at the boundary).

    Clusters get a random order. Rows are sorted by (cluster order, random tie-break) and
    the bucket is the row's rank in that order, scaled to 0..99.
    """
    n_rows = len(labels)
    cluster_rank = rng.permutation(n_clusters)          # random order of the clusters
    order = np.lexsort((rng.random(n_rows), cluster_rank[labels]))
    rank = np.empty(n_rows, dtype=np.int64)
    rank[order] = np.arange(n_rows)
    return (100 * rank) // n_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["plip", "fake"])
    ap.add_argument("--n-table", type=int)
    args = ap.parse_args()

    cfg = load_config()
    d = cfg["data"]
    if args.source:
        d["source"] = args.source
    if args.n_table:
        d["n_table"] = args.n_table
    if d["dim"] != 512:
        raise SystemExit("db/00_schema.sql declares vector(512). Edit it if you change data.dim.")

    rng = np.random.default_rng(d["seed"])
    art = artifacts_dir(cfg)

    # 1. base vectors
    bases = get_bases(cfg, rng)
    if bases.shape[1] != d["dim"]:
        raise SystemExit(f"embedding dim is {bases.shape[1]}, config says {d['dim']}. "
                         "Change data.dim in config.yaml and vector(...) in db/00_schema.sql.")
    print(f"base vectors: {bases.shape}")

    # 2. hold out whole base vectors as the query pool
    perm = rng.permutation(len(bases))
    n_held = max(1, int(d["heldout_frac"] * len(bases)))
    held, kept = perm[:n_held], perm[n_held:]

    # 3. scale up: table rows are jittered copies of kept bases
    table_base = rng.choice(kept, size=d["n_table"], replace=True)
    table = jitter(rng, bases[table_base], d["jitter_sigma"])

    n_var = d["query_variants_per_group"]
    q_groups = np.repeat(np.arange(n_held, dtype=np.int32), n_var)
    q_vecs = jitter(rng, bases[np.repeat(held, n_var)], d["jitter_sigma"])
    print(f"table: {table.shape}, query pool: {q_vecs.shape} from {n_held} held-out groups")

    # 4. clusters  5. age buckets
    km = MiniBatchKMeans(n_clusters=d["n_clusters"], random_state=d["seed"], n_init=3,
                         batch_size=4096)
    labels = km.fit_predict(table)
    age = make_age_buckets(labels, d["n_clusters"], rng)
    study = rng.integers(0, 10_000, size=len(table))

    # which bucket threshold gives which selectivity
    selectivity = {}
    for s in cfg["workload"]["selectivities"]:
        filter_max = int(round(100 * s))
        actual = float(np.mean(age < filter_max))
        selectivity[str(s)] = {"filter_max": filter_max, "actual": actual}
        flag = "" if actual > 0 and abs(actual - s) <= 0.3 * s else "   <-- far from target"
        print(f"selectivity target {s:.2%}: age_bucket < {filter_max} -> actual {actual:.2%}{flag}")
        if actual == 0:
            raise SystemExit("A selectivity has zero rows. Increase data.n_clusters.")

    # artifacts used by data.make_queries and the harness
    np.save(art / "table_vectors.npy", table)
    np.save(art / "table_age.npy", age.astype(np.int16))
    np.save(art / "table_cluster.npy", labels.astype(np.int16))
    np.save(art / "query_vecs.npy", q_vecs)
    np.save(art / "query_groups.npy", q_groups)
    (art / "selectivity.json").write_text(json.dumps(selectivity, indent=2))

    # 6. load into Postgres
    conn = connect(cfg)
    run_sql_file(conn, ROOT / "db" / "00_schema.sql")
    with conn.cursor() as cur:
        with cur.copy("COPY items (id, embedding, cluster_id, age_bucket, study_id) FROM STDIN") as cp:
            for i in range(len(table)):
                cp.write_row((i, vec_literal(table[i]), int(labels[i]), int(age[i]), int(study[i])))
                if i % 20000 == 0:
                    print(f"  loaded {i}/{len(table)}")
    conn.commit()
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM items")
        print("rows in items:", cur.fetchone()[0])
    conn.close()
    print("Done. Next: make index   (builds HNSW + B-tree and installs the SQL functions)")


if __name__ == "__main__":
    main()
