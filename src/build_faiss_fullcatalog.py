#!/usr/bin/env python3
"""
build_faiss_fullcatalog.py
==========================
Builds the exact nearest-neighbour index over the FULL content representation,
including the aggregate feature c_other (101 dimensions).

This is the FIRST script to run: it also writes event_ids.npy, which fixes the
row order that build_fullcatalog_meta_arrays.py and every consumer of the
metadata arrays depend on.

Which index the experiments use
-------------------------------
This 101-dimensional index is NOT the one behind the reported results. It is
used for the "with c_other" column of Table 6.6 and for the baseline
distributions discussed in Section 6.3. Every other experiment queries the
100-dimensional index produced by build_faiss_words_only.py, because the
aggregate feature accounts for 94.2% of the squared vector norm on average and
dominates the neighbour ordering (Section 6.3).

Correspondence with the thesis
------------------------------
  Section 4.3.2   content-based retrieval over the full catalogue
  Section 4.5.2   offline index construction
  Section 6.3     why the aggregate feature is removed for the reported results

Method
------
Cosine similarity is obtained by L2-normalising the vectors and using an inner
product index (IndexFlatIP). The index is exact rather than approximate: the
thesis reports content-based retrieval as a lower bound on what the
representation supports, and an approximate index would confound a weak
representation with a lossy search (Section 4.3.2).

Usage
-----
    python build_faiss_fullcatalog.py
    python build_faiss_fullcatalog.py --art-dir /path/to/artifacts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import faiss  # type: ignore
except ImportError:
    raise SystemExit("faiss is not installed. Install it with: pip install faiss-cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_EVENTS = os.path.join(DATA_DIR, "events.csv.gz")
DEFAULT_ART_DIR = os.environ.get("ART_DIR", os.path.join(BASE_DIR, "artifacts"))

CHUNK = 200_000  # tune between 50k and 200k according to available memory


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Zero vectors are left at zero: their inner product with every query is
    zero, so they are never retrieved, and keeping them preserves the row
    alignment that the metadata arrays rely on."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the 101-dimensional content index.")
    ap.add_argument("--art-dir", default=DEFAULT_ART_DIR,
                    help="output directory for the index and arrays (env: ART_DIR)")
    ap.add_argument("--events", default=DEFAULT_EVENTS, help="path to events.csv.gz")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="rows read per chunk")
    args = ap.parse_args()

    out_dir = args.art_dir
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "events_cbf_faiss.index")
    eids_path = os.path.join(out_dir, "event_ids.npy")
    meta_path = os.path.join(out_dir, "meta.json")

    print("Reading:", args.events)
    print("Writing to:", out_dir)

    first = pd.read_csv(args.events, compression="gzip", nrows=5)
    if "event_id" not in first.columns:
        raise SystemExit("no event_id column in the events file.")
    cat_cols = [c for c in first.columns if c.startswith("c_")]  # c_1..c_100 + c_other
    if not cat_cols:
        raise SystemExit("no c_ columns found in the events file.")
    dim = len(cat_cols)
    print("Content dimensions:", dim)

    index = faiss.IndexFlatIP(dim)
    all_event_ids = []
    n_zero = 0

    t0 = time.time()
    reader = pd.read_csv(args.events, compression="gzip",
                         usecols=["event_id"] + cat_cols, chunksize=args.chunk)
    for chunk in tqdm(reader, desc="Indexing chunks"):
        eids = chunk["event_id"].to_numpy(dtype=np.int64)
        X = chunk[cat_cols].fillna(0).to_numpy(dtype=np.float32)
        n_zero += int(np.sum(np.linalg.norm(X, axis=1) == 0))
        index.add(l2_normalize(X))
        all_event_ids.append(eids)

    build_secs = time.time() - t0
    event_ids = np.concatenate(all_event_ids, axis=0)

    t1 = time.time()
    faiss.write_index(index, index_path)
    write_secs = time.time() - t1
    np.save(eids_path, event_ids)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"cat_cols": cat_cols, "dim": dim,
                   "events_path": args.events,
                   "build_seconds": build_secs,
                   "zero_vector_events": n_zero}, f, ensure_ascii=False, indent=2)

    n = len(event_ids)
    print("\n" + "=" * 70)
    print("INDEX MEASUREMENTS")
    print(f"  events indexed       : {n:,}")
    print(f"  vector dimension     : {dim}")
    print(f"  zero content vectors : {n_zero:,} ({n_zero / max(n, 1) * 100:.1f}%)")
    print(f"  index build time     : {build_secs:.1f} s ({build_secs / 60:.1f} min)")
    print(f"  write time           : {write_secs:.1f} s")
    print(f"  index file size      : {os.path.getsize(index_path) / 1024 ** 3:.2f} GB")
    print(f"  IndexFlatIP memory   : {n * dim * 4 / 1024 ** 3:.2f} GB")
    print("=" * 70)
    print("\nSaved index:", index_path)
    print("Saved ids  :", eids_path)
    print("Saved meta :", meta_path)
    print("\nNext: build_fullcatalog_meta_arrays.py, then build_faiss_words_only.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
