"""
Load REAL PathVQA into the pathvqa table of the database in .env (pathvqa_real). LOCAL ONLY.

  python local_model/load_pathvqa.py [--raw ../pathvqa_raw]

- Source: Hugging Face flaviagiammarino/path-vqa parquet shards (MIT licence),
  32,632 question-answer pairs over ~5K pathology images.
- One table row per QA pair (as the schema intends). The embedding is the CLIP
  ViT-B/32 IMAGE embedding (512-d, L2-normalised), computed once per unique image
  and shared by that image's QA rows.
- category = 'yes/no' if the answer is yes/no, else 'open-ended'; split from the shard.
- Reuses phase1_oracle/load_dataset.bulk_insert(replace=True): TRUNCATE, insert,
  rebuild HNSW, VACUUM ANALYZE.
"""

import argparse
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import config
import psycopg2
from phase1_oracle.load_dataset import bulk_insert


def read_shards(raw: Path):
    rows = []
    for f in sorted((raw / "data").glob("*.parquet")):
        split = f.name.split("-")[0]
        t = pq.read_table(f).to_pydict()
        for img, q, a in zip(t["image"], t["question"], t["answer"]):
            b = img["bytes"]
            rows.append({"img_bytes": b, "image_id": hashlib.sha1(b).hexdigest()[:16],
                         "question": q, "answer": a, "split": split,
                         "category": "yes/no" if a.strip().lower() in ("yes", "no") else "open-ended"})
    return rows


def embed_images(unique: dict[str, bytes], batch: int = 64) -> dict[str, np.ndarray]:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    ids, out = list(unique), {}
    t0 = time.time()
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        ims = [Image.open(io.BytesIO(unique[k])).convert("RGB") for k in chunk]
        with torch.no_grad():
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            e = model.get_image_features(pixel_values=x)
            if not torch.is_tensor(e):           # newer transformers return a model output
                e = e.pooler_output if getattr(e, "pooler_output", None) is not None else e[0]
            e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
        out.update(zip(chunk, e))
        if (i // batch) % 10 == 0:
            print(f"    embedded {min(i + batch, len(ids))}/{len(ids)} images ({time.time() - t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT.parent / "pathvqa_raw")
    a = ap.parse_args()
    rows = read_shards(a.raw)
    unique = {r["image_id"]: r["img_bytes"] for r in rows}
    print(f"  {len(rows):,} QA pairs, {len(unique):,} unique images, "
          f"{sum(r['category'] == 'yes/no' for r in rows) / len(rows):.0%} yes/no")
    emb = embed_images(unique)
    np.save(HERE / "data" / "image_embeddings.npy",
            np.stack([emb[k] for k in unique]).astype(np.float32))
    for r in rows:
        r["embedding"] = emb[r["image_id"]]
        del r["img_bytes"]
    conn = psycopg2.connect(**config.DB_CONFIG)
    print(f"  → loading into {config.DB_CONFIG['dbname']}.{config.TABLE_NAME}")
    bulk_insert(conn, rows, replace=True)
    conn.close()


if __name__ == "__main__":
    main()
