"""
Phase 1 — Dataset Loader & Embedding Generator
===============================================
Loads the PathVQA dataset, generates 512-dim embeddings (CLIP or BLIP),
and bulk-inserts everything into the pathvqa PostgreSQL table.

Usage (one-time setup)
──────────────────────
  python phase1_oracle/load_dataset.py \
      --data-dir  /path/to/pathvqa/ \
      --model     clip               \
      --batch     64

The PathVQA dataset structure expected:
  pathvqa/
    train/     # images + questions
    val/
    test/
    qas/
      train_qa.json
      val_qa.json
      test_qa.json

If you don't have PathVQA locally, the script can generate SYNTHETIC data
(random unit vectors + realistic-looking metadata) for dry-run testing:
  python phase1_oracle/load_dataset.py --synthetic --rows 50000

Dependencies
────────────
  pip install psycopg2-binary numpy tqdm
  # For real CLIP embeddings:
  pip install torch transformers pillow
"""

import argparse
import json
import os
import sys
import time
import random
import string
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

try:
    import psycopg2
    import psycopg2.extras
    import numpy as np
    from tqdm import tqdm
except ImportError:
    sys.exit("❌  pip install psycopg2-binary numpy tqdm")


# ─────────────────────────────────────────────────────────────────────────────
#  SYNTHETIC DATA GENERATOR (Fallback / Dry-Run)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_QUESTIONS = [
    "Is there a tumor visible?",
    "What color is the organ?",
    "Is the lesion benign or malignant?",
    "How many cells are present?",
    "Is the staining normal?",
    "What anatomical structure is shown?",
    "Is inflammation visible?",
    "Is the tissue healthy?",
    "What pathology is indicated?",
    "Is the boundary well-defined?",
]

SAMPLE_ANSWERS_YESNO = ["yes", "no"]
SAMPLE_ANSWERS_OPEN  = ["red", "blue", "3", "liver", "abnormal", "healthy", "undefined"]
SAMPLE_CATEGORIES    = ["yes/no", "open-ended"]
SAMPLE_SPLITS        = ["train", "val", "test"]


def gen_clustered_embeddings(n: int, dim: int, n_clusters: int = 100,
                             latent_dim: int = 32, spread: float = 0.35,
                             ambient_noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """
    Unit-norm embeddings with the two properties real image embeddings (e.g.
    CLIP) have and isotropic Gaussian noise lacks:

      * cluster structure  — points group around n_clusters centres
      * low intrinsic dim  — they live near a latent_dim-dimensional subspace

    Pure random 512-d vectors are the worst case for HNSW (every point is
    roughly equidistant from every other, so greedy graph search can't
    navigate; recall@10 ~0.19). Results on that data say nothing about HNSW
    on real embeddings.
    """
    rng = np.random.default_rng(seed)
    proj = rng.normal(size=(latent_dim, dim)) / np.sqrt(latent_dim)
    centres = rng.normal(size=(n_clusters, latent_dim))
    sizes = rng.dirichlet(np.full(n_clusters, 2.0))          # uneven cluster sizes
    labels = rng.choice(n_clusters, size=n, p=sizes)
    z = centres[labels] + rng.normal(scale=spread, size=(n, latent_dim))
    x = z @ proj + rng.normal(scale=ambient_noise, size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def gen_synthetic_records(n: int, dim: int, clustered: bool = True,
                          seed: int = 0) -> list[dict]:
    """Generate n synthetic PathVQA-like records (clustered embeddings by default)."""
    random.seed(seed)
    if clustered:
        X = gen_clustered_embeddings(n, dim, seed=seed)
    else:
        X = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    records = []
    for i in range(n):
        cat  = random.choice(SAMPLE_CATEGORIES)
        split = random.choices(SAMPLE_SPLITS, weights=[0.7, 0.15, 0.15])[0]
        q    = random.choice(SAMPLE_QUESTIONS)
        a    = random.choice(SAMPLE_ANSWERS_YESNO if cat == "yes/no" else SAMPLE_ANSWERS_OPEN)
        records.append({
            "image_id":  f"img_{i:06d}",
            "question":  q,
            "answer":    a,
            "category":  cat,
            "split":     split,
            "embedding": X[i],
        })
    return records


# ─────────────────────────────────────────────────────────────────────────────
#  REAL PATHVQA LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_pathvqa_json(data_dir: Path) -> list[dict]:
    """
    Load QA pairs from PathVQA JSON files.
    Returns list of dicts with image_id, question, answer, category, split.
    Embeddings are added separately.
    """
    records = []
    for split in ["train", "val", "test"]:
        qa_file = data_dir / "qas" / f"{split}_qa.json"
        if not qa_file.exists():
            print(f"  ⚠  {qa_file} not found. Skipping {split} split.")
            continue
        with open(qa_file) as f:
            qa_data = json.load(f)
        for item in qa_data:
            answer = item.get("answer", "").strip().lower()
            category = "yes/no" if answer in {"yes", "no"} else "open-ended"
            records.append({
                "image_id": item.get("image", f"unknown_{len(records)}"),
                "question": item.get("question", ""),
                "answer":   answer,
                "category": category,
                "split":    split,
                "embedding": None,  # Filled by generate_embeddings()
            })
    print(f"  → Loaded {len(records)} QA pairs from {data_dir}")
    return records


def generate_embeddings_clip(records: list[dict], image_dir: Path, batch_size: int) -> list[dict]:
    """
    Generate CLIP (ViT-B/32) embeddings for each record.
    Requires: pip install torch transformers pillow
    """
    try:
        import torch
        from transformers import CLIPProcessor, CLIPModel
        from PIL import Image
    except ImportError:
        sys.exit("❌  pip install torch transformers pillow (for CLIP embeddings)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  → Loading CLIP model on {device}...")
    model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    for i in tqdm(range(0, len(records), batch_size), desc="  Embedding", unit="batch"):
        batch = records[i:i + batch_size]
        images, texts = [], []
        for rec in batch:
            img_path = image_dir / rec["split"] / (rec["image_id"] + ".jpg")
            if img_path.exists():
                images.append(Image.open(img_path).convert("RGB"))
            else:
                images.append(Image.new("RGB", (224, 224), (128, 128, 128)))
            texts.append(rec["question"])

        with torch.no_grad():
            inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(device)
            outputs = model(**inputs)
            # Fuse image + text embeddings by averaging (512-dim each)
            img_emb  = outputs.image_embeds.cpu().numpy()   # (batch, 512)
            text_emb = outputs.text_embeds.cpu().numpy()    # (batch, 512)
            fused    = (img_emb + text_emb) / 2.0
            # Normalize
            norms = np.linalg.norm(fused, axis=1, keepdims=True)
            fused = fused / np.maximum(norms, 1e-9)

        for j, rec in enumerate(batch):
            rec["embedding"] = fused[j]

    return records


# ─────────────────────────────────────────────────────────────────────────────
#  BULK INSERT
# ─────────────────────────────────────────────────────────────────────────────

def bulk_insert(conn, records: list[dict], chunk_size: int = 1000,
                replace: bool = False):
    """
    Insert records into pathvqa table using psycopg2 execute_batch
    for maximum throughput.

    replace=True empties the table first and rebuilds the HNSW index once at
    the end (much faster than 50K incremental HNSW inserts). Without it rows
    are APPENDED — the table has no unique key, so reloading duplicates data.
    """
    if replace:
        with conn.cursor() as cur:
            cur.execute(f"TRUNCATE {config.TABLE_NAME} RESTART IDENTITY")
            cur.execute(f"DROP INDEX IF EXISTS {config.INDEX_NAME}")
        conn.commit()
        print(f"  ✓ Emptied {config.TABLE_NAME} (--replace)")
    sql = f"""
        INSERT INTO {config.TABLE_NAME}
            (image_id, question, answer, category, split, embedding)
        VALUES
            (%s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT DO NOTHING
    """
    total = len(records)
    inserted = 0
    with conn.cursor() as cur:
        for i in tqdm(range(0, total, chunk_size), desc="  Inserting", unit="chunk"):
            chunk = records[i:i + chunk_size]
            args = [
                (
                    r["image_id"],
                    r["question"],
                    r["answer"],
                    r["category"],
                    r["split"],
                    "[" + ",".join(f"{x:.6f}" for x in r["embedding"]) + "]",
                )
                for r in chunk
                if r.get("embedding") is not None
            ]
            if args:
                psycopg2.extras.execute_batch(cur, sql, args, page_size=500)
                inserted += len(args)
        conn.commit()
    print(f"  ✓ Inserted {inserted:,} rows into {config.TABLE_NAME}.")

    if replace:
        print("  → Rebuilding HNSW index...")
        with conn.cursor() as cur:
            cur.execute("SET maintenance_work_mem = '512MB'")
            cur.execute(f"""
                CREATE INDEX {config.INDEX_NAME} ON {config.TABLE_NAME}
                USING hnsw ({config.VECTOR_COLUMN} vector_cosine_ops)
                WITH (m = {int(config.HNSW_M)}, ef_construction = {int(config.HNSW_EF_CONSTRUCT)})
            """)
        conn.commit()
        old_ac = conn.autocommit
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(f"VACUUM ANALYZE {config.TABLE_NAME}")
        conn.autocommit = old_ac
        print("  ✓ HNSW index rebuilt.")

    # Save query vectors for Phase 1 oracle
    save_query_vectors(records)


def save_query_vectors(records: list[dict], n_queries: int = 500):
    """Save a subset of embeddings as query_vectors.npy for oracle testing."""
    out = Path(__file__).parent.parent / "data" / "query_vectors.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    sample = random.sample([r for r in records if r.get("embedding") is not None],
                           min(n_queries, len(records)))
    arr = np.stack([r["embedding"] for r in sample])
    np.save(out, arr)
    print(f"  ✓ Saved {len(sample)} query vectors to {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FVS Engine Phase 1 — Dataset Loader"
    )
    parser.add_argument("--data-dir",  type=Path, default=None,
                        help="Path to PathVQA dataset directory")
    parser.add_argument("--model",     type=str,  default="clip",
                        choices=["clip"],
                        help="Embedding model to use (default: clip)")
    parser.add_argument("--batch",     type=int,  default=64,
                        help="Embedding batch size (default: 64)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate synthetic data instead of loading real PathVQA")
    parser.add_argument("--rows",      type=int,  default=50_000,
                        help="Number of synthetic rows (used with --synthetic)")
    parser.add_argument("--uniform",   action="store_true",
                        help="Synthetic: isotropic random vectors (HNSW worst case) instead of clustered")
    parser.add_argument("--seed",      type=int,  default=0,
                        help="Synthetic: RNG seed")
    parser.add_argument("--replace",   action="store_true",
                        help="Empty the table before loading (otherwise rows are appended)")
    parser.add_argument("--chunk",     type=int,  default=1_000,
                        help="DB insert chunk size")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  FVS ENGINE — Dataset Loader")
    print(f"{'='*60}\n")

    # ── Connect ───────────────────────────────────────────────────────────────
    try:
        conn = get_connection()
        print(f"  ✓ Connected to {config.DB_CONFIG['dbname']} @ {config.DB_CONFIG['host']}")
    except Exception as e:
        sys.exit(f"  ❌  DB connection failed: {e}")

    # ── Load or generate data ─────────────────────────────────────────────────
    if args.synthetic:
        kind = "uniform" if args.uniform else "clustered"
        print(f"  → Generating {args.rows:,} {kind} synthetic records (dim={config.VECTOR_DIM})...")
        records = gen_synthetic_records(args.rows, config.VECTOR_DIM,
                                        clustered=not args.uniform, seed=args.seed)
    else:
        if args.data_dir is None:
            sys.exit("  ❌  Provide --data-dir or use --synthetic for testing.")
        records = load_pathvqa_json(args.data_dir)
        print(f"  → Generating CLIP embeddings ({args.model})...")
        records = generate_embeddings_clip(records, args.data_dir, args.batch)

    # ── Bulk insert ───────────────────────────────────────────────────────────
    bulk_insert(conn, records, chunk_size=args.chunk, replace=args.replace)
    conn.close()
    print(f"\n  ✓ Done. Run oracle_baseline.py next.\n")


def get_connection():
    return psycopg2.connect(**config.DB_CONFIG)


if __name__ == "__main__":
    main()

