#!/usr/bin/env python3
"""
run_representation_diagnostic.py
================================
Experiment 2: content representation diagnostic.

The question
------------
Content coherence values above 0.97 are reported for almost every method in
the literature this work builds on. Similarities that uniformly high suggest
the representation may be dominated by features shared across all events, in
particular the aggregate feature c_other, rather than by thematic content. A
similarity figure means nothing without a RANDOM-EVENT BASELINE to compare it
against, so this script measures both distributions and reports the
separation between them.

That also answers a second question: why does catalogue-wide content
expansion add no measurable value? If two random events are already ~0.97
similar, "nearest neighbour" carries no information in that space and FAISS is
effectively returning arbitrary candidates. The failure would then lie in the
representation, which a larger dataset would not fix but a better
representation (for example a text embedding) would.

THIS SCRIPT MUST BE RUN TWICE
-----------------------------
Everything below is computed from the artifact directory given by --art-dir:
cat_cols comes from its meta.json and the queries run against its index. The
two runs therefore measure two different representations and produce
different tables.

  Run A -- the 101-dimensional index, WITH c_other:
      python run_representation_diagnostic.py --art-dir ARTIFACTS
    produces Table 3.5 (concentration of the representation) and the
    with-c_other figures quoted in Section 6.3: random-pair median 0.9699
    against 0.9958 for retrieved neighbours.

  Run B -- the 100-dimensional index from build_faiss_words_only.py:
      python run_representation_diagnostic.py --art-dir ARTIFACTS_words
    produces Table 6.5: random pairs mean 0.2055, median 0.1562 over 499,965
    pairs; neighbours mean 0.8099, median 0.8369 over 15,000; separation
    (0.8099 - 0.2055) / 0.2096 = 2.88 baseline standard deviations.

Under run B the c_other column is absent, so steps [2/6] and [5/6] are skipped
automatically. Running only the default will therefore NOT reproduce Table
3.5. The output filename carries the dimension so that the two runs do not
overwrite each other.

Diagnostics produced
--------------------
1. Random-pair cosine distribution (THE BASELINE)
2. Nearest-neighbour cosine distribution from the index
3. Discriminability: standardised difference and AUC
   AUC ~ 0.5  -> neighbours indistinguishable from random (representation
                 carries no usable signal)
   AUC ~ 1.0  -> neighbours clearly more similar (representation informative)
4. c_other dominance: how much of the squared norm one component accounts for
5. Ablation: how discriminability changes when c_other is removed
6. Sparsity: how many events have an all-zero c_1..c_100 vector

Step 5 is a quick in-sample check that does not require rebuilding the index,
and its numbers are NOT the ones reported in the thesis. The reported ablation
comes from rebuilding the index without the feature and rerunning this whole
script against it, which is run B above.

A note on the neighbour distribution
------------------------------------
6.6% of catalogue events have an all-zero word vector (Table 3.4). When such
an event is drawn as a query, its normalised vector is still zero, every inner
product is zero, and FAISS returns arbitrary events at similarity 0. Those
zeros enter the neighbour distribution and account for part of its left tail,
which is why its mean sits below its median. They are kept rather than
filtered, because excluding them would describe a catalogue that does not
exist.

Usage
-----
    python run_representation_diagnostic.py --art-dir ARTIFACTS
    python run_representation_diagnostic.py --art-dir ARTIFACTS_words
    python run_representation_diagnostic.py --sample 50000 --seeds 500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import pandas as pd

import faiss

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
EVENTS_PATH = os.path.join(DATA_DIR, "events.csv.gz")

DEFAULT_ART_DIR = os.environ.get("ART_DIR_WORDS",
                                 os.path.join(BASE_DIR, "artifacts_words"))
ART_DIR = DEFAULT_ART_DIR
INDEX_PATH = os.path.join(ART_DIR, "events_cbf_faiss.index")
EIDS_PATH = os.path.join(ART_DIR, "event_ids.npy")
META_PATH = os.path.join(ART_DIR, "meta.json")

OUT_DIR = os.path.join(BASE_DIR, "results")


def require_data_file(path: str, what: str) -> str:
    """Fails with an actionable message rather than a traceback when the dataset
    has not been downloaded. The data is not redistributed with the code, so a
    fresh clone legitimately starts without it."""
    if not os.path.exists(path):
        raise SystemExit(
            f"{what} not found at {path}\n"
            "The Kaggle Event Recommendation Engine Challenge dataset is not "
            "included in this repository. Download it and place events.csv.gz, "
            "train.csv, user_friends.csv.gz and event_attendees.csv.gz in the "
            "data/ directory next to the code. See the README for the expected "
            "layout.")
    return path


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def reservoir_sample_events(cat_cols: List[str], n_sample: int, seed: int,
                            chunksize: int = 200_000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads events.csv.gz in chunks and takes a reservoir sample (Algorithm R),
    giving an unbiased sample of the catalogue without holding all 3.1M rows
    in memory.
    """
    rng = np.random.default_rng(seed)
    res_ids = np.zeros(n_sample, dtype=np.int64)
    res_vec = np.zeros((n_sample, len(cat_cols)), dtype=np.float32)
    seen = 0

    reader = pd.read_csv(require_data_file(EVENTS_PATH, "events.csv.gz"),
                         compression="gzip",
                         usecols=["event_id"] + cat_cols, chunksize=chunksize)
    for ci, chunk in enumerate(reader):
        ids = chunk["event_id"].to_numpy(dtype=np.int64)
        vecs = chunk[cat_cols].fillna(0).to_numpy(dtype=np.float32)
        for i in range(len(ids)):
            if seen < n_sample:
                res_ids[seen] = ids[i]
                res_vec[seen] = vecs[i]
            else:
                j = int(rng.integers(0, seen + 1))
                if j < n_sample:
                    res_ids[j] = ids[i]
                    res_vec[j] = vecs[i]
            seen += 1
        if (ci + 1) % 5 == 0:
            print(f"    {seen:,} rows read...")
    print(f"    scanned {seen:,} events, sampled {n_sample:,}")
    return res_ids, res_vec


def describe(name: str, x: np.ndarray) -> dict:
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
    print(f"  {name:<34} mean={x.mean():.4f}  sd={x.std():.4f}")
    print(f"  {'':<34} p1={q[0]:.4f} p25={q[2]:.4f} med={q[3]:.4f} "
          f"p75={q[4]:.4f} p99={q[6]:.4f}")
    return {"name": name, "mean": float(x.mean()), "std": float(x.std()),
            "p1": float(q[0]), "p5": float(q[1]), "p25": float(q[2]),
            "median": float(q[3]), "p75": float(q[4]), "p95": float(q[5]),
            "p99": float(q[6]), "n": int(len(x))}


def auc_separation(pos: np.ndarray, neg: np.ndarray, seed: int = 0,
                   n_pairs: int = 200_000) -> float:
    """
    P(a random neighbour similarity > a random baseline similarity).
    0.5 = indistinguishable, 1.0 = perfect separation. This estimates the
    Mann-Whitney U statistic divided by (n*m) by sampling pairs rather than
    enumerating them; the estimate is seeded and therefore reproducible.
    """
    rng = np.random.default_rng(seed)
    a = pos[rng.integers(0, len(pos), n_pairs)]
    b = neg[rng.integers(0, len(neg), n_pairs)]
    return float(np.mean(a > b) + 0.5 * np.mean(a == b))


def random_pair_sims(Xn: np.ndarray, n_pairs: int, seed: int) -> np.ndarray:
    """Cosine similarity of randomly drawn event pairs. Self-pairs are
    discarded, which is why the count comes out slightly below n_pairs."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(Xn), n_pairs)
    j = rng.integers(0, len(Xn), n_pairs)
    m = i != j
    return np.einsum("ij,ij->i", Xn[i[m]], Xn[j[m]])


def brute_force_topk_sims(Xn: np.ndarray, n_query: int, k: int,
                          seed: int) -> np.ndarray:
    """Exact nearest-neighbour similarities within the sample, excluding the
    query itself. Used for the in-sample ablation of step 5, where no index
    exists for the ablated representation."""
    rng = np.random.default_rng(seed)
    qi = rng.choice(len(Xn), size=min(n_query, len(Xn)), replace=False)
    out = []
    for start in range(0, len(qi), 256):
        blk = qi[start:start + 256]
        S = Xn[blk] @ Xn.T
        S[np.arange(len(blk)), blk] = -np.inf
        kk = min(k, S.shape[1] - 1)
        part = np.partition(S, -kk, axis=1)[:, -kk:]
        out.append(part.ravel())
    return np.concatenate(out)


def main() -> int:
    global ART_DIR, INDEX_PATH, EIDS_PATH, META_PATH

    ap = argparse.ArgumentParser(description="Experiment 2: content representation diagnostic.")
    ap.add_argument("--sample", type=int, default=20000, help="events to sample")
    ap.add_argument("--seeds", type=int, default=300, help="FAISS query seeds")
    ap.add_argument("--topk", type=int, default=50, help="neighbours per seed")
    ap.add_argument("--pairs", type=int, default=500_000, help="random pairs")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--art-dir", dest="art_dir", default=DEFAULT_ART_DIR,
                    help="artifact directory whose index and meta.json define "
                         "the representation under test (env: ART_DIR_WORDS)")
    args = ap.parse_args()

    ART_DIR = args.art_dir
    INDEX_PATH = os.path.join(ART_DIR, "events_cbf_faiss.index")
    EIDS_PATH = os.path.join(ART_DIR, "event_ids.npy")
    META_PATH = os.path.join(ART_DIR, "meta.json")

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    if not os.path.exists(META_PATH):
        raise SystemExit(f"meta.json not found in {ART_DIR}. Build the artifacts "
                         "first, or point --art-dir at an existing directory.")
    with open(META_PATH, "r", encoding="utf-8") as f:
        cat_cols = json.load(f)["cat_cols"]
    print("=" * 74)
    print("CONTENT REPRESENTATION DIAGNOSTIC")
    print(f"  artifacts : {ART_DIR}")
    print(f"  dimensions: {len(cat_cols)}  ({cat_cols[0]} ... {cat_cols[-1]})")
    print("=" * 74)

    print(f"\n[1/6] Sampling events.csv.gz (n={args.sample:,})...")
    ids, Xraw = reservoir_sample_events(cat_cols, args.sample, args.seed)

    # ---------- sparsity and concentration ----------
    print("\n[2/6] Sparsity and c_other dominance")
    has_other = "c_other" in cat_cols
    oi = cat_cols.index("c_other") if has_other else -1
    word_idx = [i for i in range(len(cat_cols)) if i != oi]

    words = Xraw[:, word_idx]
    nz = (words != 0).sum(axis=1)
    all_zero = float(np.mean(nz == 0))
    print(f"  events whose word features (c_1..c_100) are ALL ZERO: {all_zero * 100:.1f}%")
    print(f"  mean non-zero word features: {nz.mean():.1f} / {len(word_idx)}")

    rows_stats = []
    if has_other:
        # These are the figures of Table 3.5; they require the 101-dimensional
        # artifacts and are skipped entirely on the words-only index.
        sq = Xraw ** 2
        tot = sq.sum(axis=1)
        share = np.divide(sq[:, oi], tot, out=np.zeros(len(tot)), where=tot > 0)
        print(f"  share of the squared norm held by c_other: mean={share.mean():.4f} "
              f"median={np.median(share):.4f}")
        print(f"  events where c_other exceeds half the norm: "
              f"{float(np.mean(share > 0.5)) * 100:.1f}%")
        print(f"  events where c_other is the LARGEST component: "
              f"{float(np.mean(np.argmax(Xraw, axis=1) == oi)) * 100:.1f}%")
        rows_stats.append({"metric": "c_other_norm_share_mean", "value": float(share.mean())})
    else:
        print("  no c_other column in this representation; concentration skipped")
        print("  (run with --art-dir pointing at the 101-dimensional artifacts")
        print("   to produce Table 3.5)")
    rows_stats.append({"metric": "all_zero_word_features_frac", "value": all_zero})
    rows_stats.append({"metric": "dim", "value": float(len(cat_cols))})

    Xn = l2_normalize_rows(Xraw)

    # ---------- random-pair baseline ----------
    print(f"\n[3/6] BASELINE: random event pairs (n={args.pairs:,})")
    rand_sims = random_pair_sims(Xn, args.pairs, args.seed)
    dist = [describe("random pair cosine", rand_sims)]

    # ---------- index neighbours ----------
    print(f"\n[4/6] Index nearest neighbours ({args.seeds} seeds x top-{args.topk})")
    index = faiss.read_index(INDEX_PATH)
    full_ids = np.load(EIDS_PATH)
    print(f"  index: {index.ntotal:,} vectors")
    rng = np.random.default_rng(args.seed)
    qi = rng.choice(len(Xn), size=min(args.seeds, len(Xn)), replace=False)
    sims, _ = index.search(Xn[qi].astype(np.float32), args.topk + 1)
    nb_sims = sims[:, 1:].ravel()          # column 0 is the query event itself
    nb_sims = nb_sims[np.isfinite(nb_sims)]
    dist.append(describe("index neighbour cosine", nb_sims))

    auc = auc_separation(nb_sims, rand_sims, args.seed)
    gap = (nb_sims.mean() - rand_sims.mean()) / (rand_sims.std() + 1e-12)
    print(f"\n  DISCRIMINABILITY")
    print(f"    mean difference: {nb_sims.mean() - rand_sims.mean():+.4f} "
          f"({gap:+.2f} baseline standard deviations)")
    print(f"    AUC = {auc:.4f}   (0.50 = indistinguishable from random)")
    rows_stats += [{"metric": "auc_full", "value": auc},
                   {"metric": "gap_sd_full", "value": float(gap)}]

    # ---------- in-sample ablation ----------
    print(f"\n[5/6] ABLATION: what happens when c_other is removed?")
    if has_other:
        # In-sample approximation only. The reported ablation (Table 6.6) comes
        # from rebuilding the index without the feature and rerunning this
        # script against it, not from the numbers below.
        Xw = l2_normalize_rows(words.copy())
        keep = np.linalg.norm(words, axis=1) > 0
        print(f"  events that become zero vectors without c_other: "
              f"{float(np.mean(~keep)) * 100:.1f}%")
        Xw = Xw[keep]
        rand_w = random_pair_sims(Xw, min(args.pairs, 300_000), args.seed)
        nb_w = brute_force_topk_sims(Xw, n_query=min(300, len(Xw)),
                                     k=args.topk, seed=args.seed)
        dist.append(describe("random pair (without c_other)", rand_w))
        dist.append(describe("nearest neighbour (without c_other)", nb_w))
        auc_w = auc_separation(nb_w, rand_w, args.seed)
        print(f"\n    AUC (without c_other) = {auc_w:.4f}   against {auc:.4f} for the full representation")
        rows_stats.append({"metric": "auc_without_c_other", "value": auc_w})
    else:
        print("  no c_other column, ablation skipped")

    # ---------- interpretation ----------
    print(f"\n[6/6] INTERPRETATION")
    print(f"  Random-pair median {np.median(rand_sims):.4f}, "
          f"index neighbour median {np.median(nb_sims):.4f}.")
    print(f"  NOTE: AUC is rank-based and can be inflated when the baseline has")
    print(f"        a long left tail. The verdict below uses both the AUC and the")
    print(f"        EFFECT SIZE (the difference in baseline standard deviations).")
    weak = (gap < 1.0) or (np.median(rand_sims) > 0.90)
    if weak:
        print(f"\n  -> BASELINE TOO HIGH (median {np.median(rand_sims):.4f}) or the")
        print(f"     effect size is small ({gap:+.2f} sd). Two random events are")
        print(f"     already very similar, so 'high content coherence' values are")
        print(f"     NOT EVIDENCE of thematic proximity. Even a high AUC would")
        print(f"     carry little practical information here.")
    elif auc < 0.60:
        print("  -> AUC below 0.60: index neighbours are barely distinguishable")
        print("     from random events. 'Nearest neighbour' carries no information")
        print("     in this representation, and that is the likely reason content")
        print("     expansion adds nothing measurable. A LARGER dataset would not")
        print("     fix this; a BETTER representation (e.g. text embeddings) would.")
    elif auc < 0.80:
        print("  -> AUC moderate: the representation carries some information but")
        print("     the separation is weak. The low contribution of content")
        print("     expansion is partly explained by the representation.")
    else:
        print("  -> AUC high: neighbours separate clearly from random events. The")
        print("     representation carries information, so the failure of content")
        print("     expansion to contribute lies NOT in the representation but in")
        print("     candidate generation design or task alignment.")

    out = os.path.join(OUT_DIR, f"representation_diagnostic_dim{len(cat_cols)}.csv")
    pd.concat([pd.DataFrame(dist),
               pd.DataFrame(rows_stats)], ignore_index=True).to_csv(out, index=False)
    print(f"\nResults: {out}")
    print(f"Total time: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
