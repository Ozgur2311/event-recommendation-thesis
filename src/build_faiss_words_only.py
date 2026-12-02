#!/usr/bin/env python3
"""
build_faiss_words_only.py
=========================
Rebuilds the content index WITHOUT the aggregate feature c_other, giving the
100-dimensional representation c_1..c_100 that every reported experiment uses.

Run this AFTER build_faiss_fullcatalog.py and build_fullcatalog_meta_arrays.py.
The original artifacts are left untouched and the output goes to a separate
directory, so the two representations can be compared against each other.

Why the feature is removed (Section 6.3)
----------------------------------------
The aggregate feature accounts for 94.2% of the squared vector norm on
average, for more than half of it in 99.0% of events, and is the largest
single component in 99.4% of them. Nearest-neighbour search over such vectors
orders candidates predominantly by the magnitude of that one feature rather
than by thematic content, which makes the resulting similarities
uninformative:

                              random pairs    retrieved neighbours
    101-dim (with c_other)          0.9699                  0.9958
    100-dim (without c_other)       0.1562                  0.8369

Values are median cosine similarities (Table 6.5 and Section 6.3). Under the
full representation the two distributions are almost indistinguishable, a
separation of 0.64 baseline standard deviations; removing the feature widens
this to 2.88, more than fourfold. The coherence figures above 0.97 that the
full representation produces are the random-pair baseline itself and carry no
evidence of thematic similarity.

The effect on retrieval is smaller than the effect on separation: HitRate at a
budget of 50 rises by 0.0105 and MAP by 0.0062, roughly 15% in relative terms,
which leaves content-based expansion in the same position relative to the
other sources (Table 6.6). The word-count features do carry thematic
information; the aggregate feature was suppressing it.

Design decision: zero vectors are kept
--------------------------------------
Events whose word vector is entirely zero (6.6% of the catalogue, Table 3.4)
are NOT dropped from the index. event_ids.npy, event_start_ts.npy,
event_lat.npy and event_lng.npy are matched BY ROW POSITION; dropping rows
would shift every metadata array and force all of them to be rebuilt. A
normalised zero vector is still zero, so its inner product with every query is
zero and these events never reach the top of any result. Alignment is
preserved at no cost to the results, and the script verifies the alignment
before finishing.

Correspondence with the thesis
------------------------------
  Section 6.3     the diagnostic that motivates this rebuild
  Table 6.5       cosine similarity distributions after removal
  Table 6.6       content-based retrieval under the two representations
  Section 5.1.6   the 1.17 GB index memory figure is the measurement printed
                  by this script for the 100-dimensional index

Usage
-----
    python build_faiss_words_only.py
    python build_faiss_words_only.py --art-dir ART --out ART_WORDS
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

try:
    import faiss
except ImportError:
    raise SystemExit("faiss is not installed. Install it with: pip install faiss-cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_EVENTS = os.path.join(DATA_DIR, "events.csv.gz")
DEFAULT_ART_DIR = os.environ.get("ART_DIR", os.path.join(BASE_DIR, "artifacts"))
DEFAULT_OUT = os.environ.get("ART_DIR_WORDS", DEFAULT_ART_DIR + "_words")

CHUNK = 200_000
COPY_FILES = ["event_start_ts.npy", "event_lat.npy", "event_lng.npy"]


def l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild the content index without c_other.")
    ap.add_argument("--art-dir", default=DEFAULT_ART_DIR,
                    help="source artifacts from build_faiss_fullcatalog.py (env: ART_DIR)")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="output directory (env: ART_DIR_WORDS)")
    ap.add_argument("--events", default=DEFAULT_EVENTS, help="path to events.csv.gz")
    ap.add_argument("--drop", default="c_other", help="feature to remove")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="rows read per chunk")
    args = ap.parse_args()

    src_dir = args.art_dir
    os.makedirs(args.out, exist_ok=True)
    index_path = os.path.join(args.out, "events_cbf_faiss.index")
    eids_path = os.path.join(args.out, "event_ids.npy")
    meta_path = os.path.join(args.out, "meta.json")

    first = pd.read_csv(args.events, compression="gzip", nrows=5)
    all_cat = [c for c in first.columns if c.startswith("c_")]
    if args.drop not in all_cat:
        raise SystemExit(f"column '{args.drop}' not found. Available: {all_cat[:5]} ...")
    cat_cols = [c for c in all_cat if c != args.drop]
    dim = len(cat_cols)

    print("=" * 70)
    print(f"REBUILDING THE FAISS INDEX  (without '{args.drop}')")
    print(f"  input  : {args.events}")
    print(f"  source : {src_dir}")
    print(f"  output : {args.out}")
    print(f"  dims   : {len(all_cat)} -> {dim}")
    print("=" * 70)

    index = faiss.IndexFlatIP(dim)
    all_ids = []
    n_zero = 0
    n_rows = 0

    t0 = time.time()
    reader = pd.read_csv(args.events, compression="gzip",
                         usecols=["event_id"] + cat_cols, chunksize=args.chunk)
    for ci, chunk in enumerate(reader, 1):
        eids = chunk["event_id"].to_numpy(dtype=np.int64)
        X = chunk[cat_cols].fillna(0).to_numpy(dtype=np.float32)
        n_zero += int(np.sum(np.linalg.norm(X, axis=1) == 0))
        # Zero vectors are kept; see the module docstring.
        index.add(l2_normalize(X))
        all_ids.append(eids)
        n_rows += len(eids)
        if ci % 5 == 0:
            el = time.time() - t0
            print(f"  {n_rows:,} events indexed  ({el:.0f}s, "
                  f"{n_rows / max(el, 1e-9):,.0f} rows/s)")

    build_secs = time.time() - t0
    event_ids = np.concatenate(all_ids, axis=0)

    t1 = time.time()
    faiss.write_index(index, index_path)
    write_secs = time.time() - t1
    np.save(eids_path, event_ids)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"cat_cols": cat_cols, "dim": dim,
                   "events_path": args.events,
                   "dropped_feature": args.drop,
                   "build_seconds": build_secs,
                   "zero_vector_events": n_zero}, f, ensure_ascii=False, indent=2)

    # The metadata arrays match by row position. No row was dropped, so the
    # originals remain valid and are copied next to the new index.
    print("\nCopying metadata arrays (row alignment preserved)...")
    for fn in COPY_FILES:
        src = os.path.join(src_dir, fn)
        dst = os.path.join(args.out, fn)
        if os.path.exists(src):
            shutil.copyfile(src, dst)
            print(f"  {fn}  ({os.path.getsize(dst) / 1e6:.1f} MB)")
        else:
            print(f"  [WARNING] not found: {src}")

    # Alignment verification against the index this one is derived from.
    old_ids_path = os.path.join(src_dir, "event_ids.npy")
    if os.path.exists(old_ids_path):
        old_ids = np.load(old_ids_path)
        same = len(old_ids) == len(event_ids) and bool(np.array_equal(old_ids, event_ids))
        print(f"\nALIGNMENT CHECK: event_ids identical to the source index -> {same}")
        if not same:
            print("  [CRITICAL] The row order differs, so the copied metadata")
            print("  arrays describe the wrong events. Rerun")
            print("  build_fullcatalog_meta_arrays.py against this directory.")
            return 1
    else:
        print(f"\n[WARNING] {old_ids_path} not found; alignment could not be verified.")

    size_gb = os.path.getsize(index_path) / 1024 ** 3
    print("\n" + "=" * 70)
    print("INDEX MEASUREMENTS")
    print(f"  events indexed       : {len(event_ids):,}")
    print(f"  vector dimension     : {dim}")
    print(f"  zero word vectors    : {n_zero:,} ({n_zero / len(event_ids) * 100:.1f}%)")
    print(f"  index build time     : {build_secs:.1f} s ({build_secs / 60:.1f} min)")
    print(f"  write time           : {write_secs:.1f} s")
    print(f"  index file size      : {size_gb:.2f} GB")
    print(f"  IndexFlatIP memory   : {len(event_ids) * dim * 4 / 1024 ** 3:.2f} GB")
    print("=" * 70)
    print("\nPoint the experiments at this directory to use the 100-dimensional")
    print("representation, for example:")
    print(f"  python run_representation_diagnostic.py --art-dir \"{args.out}\"")
    print(f"  python run_candidate_experiments.py --art-dir \"{args.out}\"")
    print("Any cached candidate pool built from the other index is invalid;")
    print("do NOT pass --reuse_cache on the first run against a new index.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
