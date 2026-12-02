#!/usr/bin/env python3
"""
run_candidate_experiments.py
============================
Experiment 1: candidate generation and component ablation.

Produces the candidate-generation results of Chapter 6:

  Table 6.1   HitRate at five candidate budgets, all methods
  Table 6.2   Paired differences in HitRate@1000 against CF+CBF+Pop
  Table 6.3   CF+CBF100+Pop against CF+Pop, 2,000 bootstrap resamples
  Table 6.4   Retrieval quality against marginal generation cost per user
  Table 6.7   Decomposition of the social signal by attendance channel
              (methods Social_inv / Social_yes / Social_maybe)
  Table A.1, A.2   MAP and NDCG at the same budgets

Correspondence with the thesis
------------------------------
  Section 4.3.1   popularity baseline          build_popularity()
  Section 4.3.3   item-item collaborative      top_item_neighbors(), cf_ranked()
  Section 4.3.2   content-based retrieval      faiss_expand()
  Section 4.3.4   social retrieval             social_common.social_ranked()
  Section 4.3.5   hybrid candidate assembly    merge_sources()
  Section 5.1.3   chronological hold-out       make_chrono_split()
  Section 5.2     experiment design
  Section 5.5.1   bootstrap intervals          paired_bootstrap(), paired_diff()

Protocol
--------
The split is built once and every method runs on it, so the tables describe
the same users, the same hold-out targets and the same candidate pool. The
hold-out is the user's LAST positive interaction in chronological order, not a
random one: a random choice would leave interactions that occurred after the
target in the training history (Section 5.1.3).

Leakage control: popularity counts and the item-item co-occurrence matrix are
built only after the held-out (user, event) pairs have been removed, so a
target never contributes to the statistics used to retrieve it
(_drop_held(), Section 5.1.3).

HitRate is named as such deliberately. Each user contributes exactly one
hold-out target, so the measure is not a general recall figure, and MAP
reduces to the mean reciprocal rank of that single target (Section 5.2.3).

Retrieval space against reachable space
---------------------------------------
Content expansion searches the whole index (3,137,972 events), while the
hold-out target always lies in the 8,846-event pool observed in train.csv.
Popularity and collaborative filtering draw from that pool only. Content
expansion therefore spends most of its budget on events that cannot be the
target under this protocol, which is a property of offline evaluation rather
than of the component: recommending only events that already appear in an
interaction log would defeat the purpose of catalogue-wide retrieval. The
asymmetry is not the whole explanation for the weakness of the component,
since removing the aggregate feature improves retrieval measurably under the
same asymmetry (Table 6.6), but it should be kept in mind when reading the
content-expansion rows.

Efficiency
----------
Only the RANK of the target is stored per user, with -1 when it is absent.
HitRate, MAP and NDCG at every budget follow from that single number, so
changing the budgets does not require regenerating candidates.

Usage
-----
    python run_candidate_experiments.py --n_users 200    # quick trial
    python run_candidate_experiments.py                  # full run
    python run_candidate_experiments.py --reuse_cache    # re-score only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import DefaultDict, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

import faiss

from social_common import (
    build_social_index, self_presence_report, social_ranked)

# =========================================================
# CONFIG  (defaults reproduce Table 4.4)
# =========================================================
M = 1000                      # K_c, maximum candidates per user
BUDGETS = [50, 100, 200, 500, 1000]
MIN_POS = 2                   # users need a training history and a hold-out

TOPL = 200                    # neighbours retained per item in the CF model
CF_SEEDS = 30                 # CF candidates used as content-expansion seeds
FAISS_TOPK_PER_SEED = 800
FAISS_HARD_CAP = 50000        # global retrieval cap per user
CBF_SEEDS = 30                # training positives used as seeds for pure CBF

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
EVENTS_PATH = os.path.join(DATA_DIR, "events.csv.gz")
FRIENDS_PATH = os.path.join(DATA_DIR, "user_friends.csv.gz")
ATTENDEES_PATH = os.path.join(DATA_DIR, "event_attendees.csv.gz")

# The 100-dimensional index from build_faiss_words_only.py, i.e. the
# representation without c_other. Overridden by --art-dir in main().
DEFAULT_ART_DIR = os.environ.get("ART_DIR_WORDS",
                                 os.path.join(BASE_DIR, "artifacts_words"))
ART_DIR = DEFAULT_ART_DIR
INDEX_PATH = os.path.join(ART_DIR, "events_cbf_faiss.index")
EIDS_PATH = os.path.join(ART_DIR, "event_ids.npy")
META_PATH = os.path.join(ART_DIR, "meta.json")

OUT_DIR = os.path.join(BASE_DIR, "results")
CACHE_PATH = os.path.join(OUT_DIR, "candidate_ranks.csv")

# Method -> ordered [(source, maximum candidates taken from it), ...]
#
# An uncapped source can absorb the whole budget. Content expansion returns
# about 900 candidates per user (Table 6.4) and, left uncapped, fills nearly
# all of a 1000-candidate budget, displacing the popularity fill. That is why
# the full hybrid scores below CF+Pop. The *_cap variants separate a BUDGET
# ALLOCATION problem from a problem with the component itself; the capped
# variant CF+CBF100+Pop is the one reported in Table 6.3.
METHODS: Dict[str, Tuple[Tuple[str, Optional[int]], ...]] = {
    "Pop":            (("pop", None),),
    "CF":             (("cf", None),),
    "CBF":            (("cbf", None),),
    "CF+Pop":         (("cf", None), ("pop", None)),
    "CBF+Pop":        (("cbf", None), ("pop", None)),
    "CF+CBF":         (("cf", None), ("cbf", None)),
    "CF+CBF+Pop":     (("cf", None), ("cbf", None), ("pop", None)),
    # --- budget allocation variants ---
    "CF+CBF100+Pop":  (("cf", None), ("cbf", 100), ("pop", None)),
    "CF+CBF200+Pop":  (("cf", None), ("cbf", 200), ("pop", None)),
    "CF+CBF500+Pop":  (("cf", None), ("cbf", 500), ("pop", None)),
    # --- social component; read with the leakage caveats of Section 5.4.3 ---
    "Social":              (("social", None),),
    "Social+Pop":          (("social", None), ("pop", None)),
    "CF+Social+Pop":       (("cf", None), ("social", None), ("pop", None)),
    "CF+Social+CBF100+Pop": (("cf", None), ("social", None), ("cbf", 100), ("pop", None)),
    # --- channel ablation (Table 6.7): identifies the mechanism ---
    # invited  : invitations are issued BEFORE the event, so a high hit rate
    #            here points at how the dataset was assembled
    # yes/maybe: responses form AFTER the decision, so a high hit rate here
    #            would point at temporal leakage instead
    "Social_inv":          (("social_inv", None),),
    "Social_yes":          (("social_yes", None),),
    "Social_maybe":        (("social_maybe", None),),
}


# =========================================================
# Helpers
# =========================================================
def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def to_unix_seconds(series: pd.Series) -> pd.Series:
    """Resolution-independent parse to Unix seconds.

    The cast to datetime64[s] is explicit because astype('int64') // 1e9
    depends on the resolution pandas chose when parsing.

    Missing values become 0 here, NOT the -1 sentinel used by
    build_fullcatalog_meta_arrays.py. The two serve different purposes: there,
    -1 marks an event whose date is unknown and must not be treated as a date;
    here the value only orders a user's own history, so an unparsed timestamp
    simply sorts first. Start timestamp coverage is 100.0% (Table 3.4), so
    neither path is exercised on this dataset.
    """
    ts = pd.to_datetime(series, errors="coerce", utc=True)
    if ts.notna().mean() > 0.5:
        naive = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        secs = naive.to_numpy(dtype="datetime64[s]").astype("int64")
        secs = np.where(naive.isna().to_numpy(), 0, secs)
        return pd.Series(secs, index=series.index, dtype="int64")
    return pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")


@dataclass
class ChronoSplit:
    train_pos: Dict[int, Set[int]]
    train_pos_ordered: Dict[int, List[int]]
    held: Dict[int, int]
    users: np.ndarray
    event_pool: np.ndarray
    pos_count: Dict[int, int]


def make_chrono_split(df: pd.DataFrame, min_pos: int = MIN_POS) -> ChronoSplit:
    """Per-user chronological hold-out (Section 5.1.3): the user's LAST
    positive interaction becomes the target, everything earlier is training
    history. Users need at least min_pos positives so that removing the target
    still leaves a history to retrieve from."""
    pos = df[df["interested"] == 1][["user", "event", "timestamp"]].copy()
    pos["ts_unix"] = to_unix_seconds(pos["timestamp"])
    cnt = pos.groupby("user")["event"].nunique()
    users = cnt[cnt >= min_pos].index.to_numpy(dtype=int)
    pos = pos[pos["user"].isin(users)].copy()

    train_pos, train_ord, held, pos_count = {}, {}, {}, {}
    for u, g in pos.groupby("user"):
        g = g.drop_duplicates(subset=["event"]).sort_values("ts_unix")
        evs = [int(e) for e in g["event"].to_numpy()]
        u = int(u)
        held[u] = evs[-1]
        train_pos[u] = set(evs[:-1])
        train_ord[u] = evs[:-1]
        pos_count[u] = len(evs) - 1
    return ChronoSplit(train_pos, train_ord, held, users,
                       df["event"].unique().astype(int), pos_count)


def _drop_held(df: pd.DataFrame, split: ChronoSplit) -> pd.DataFrame:
    """Removes the held-out (user, event) pairs. Everything derived from the
    interaction log for retrieval passes through here, so a target never
    contributes to the statistics used to retrieve it."""
    pos = df[df["interested"] == 1][["user", "event"]].copy()
    pos["user"] = pos["user"].astype(int)
    pos["event"] = pos["event"].astype(int)
    held_pairs = {(u, e) for u, e in split.held.items()}
    keep = [(u, e) not in held_pairs for u, e in zip(pos["user"], pos["event"])]
    return pos[keep]


def build_popularity(df: pd.DataFrame, split: ChronoSplit) -> List[int]:
    """Popularity over train.csv POSITIVES, with the held-out pairs removed.
    Restricted to the observed event pool, so the ranking covers the 8,846
    events that can actually be targets."""
    pos = _drop_held(df, split)
    cnt = pos["event"].value_counts()
    cnt = cnt[cnt.index.isin(split.event_pool)]
    return cnt.index.astype(int).tolist()


def build_interaction_matrix(df: pd.DataFrame, split: ChronoSplit):
    """Binary user-item matrix over the observed pool, held-out pairs removed.
    Repeated interactions are collapsed to 1: the signal is that the user
    engaged, not how often the row was recorded."""
    pos = _drop_held(df, split)
    user_ids = pos["user"].unique().astype(int)
    event_ids = split.event_pool.astype(int)
    u2r = {int(u): i for i, u in enumerate(user_ids)}
    e2c = {int(e): j for j, e in enumerate(event_ids)}
    X = sparse.csr_matrix(
        (np.ones(len(pos), dtype=np.float32),
         (pos["user"].map(u2r).to_numpy(np.int32), pos["event"].map(e2c).to_numpy(np.int32))),
        shape=(len(user_ids), len(event_ids)), dtype=np.float32)
    X.sum_duplicates()
    X.data[:] = 1.0
    return X, event_ids, e2c


def top_item_neighbors(X: sparse.csr_matrix, topL: int = 200):
    """Cosine item-item neighbourhoods, truncated to the top L per item
    (Section 4.3.3). Self-similarity is removed."""
    C = (X.T @ X).tocsr()
    norms = np.sqrt(C.diagonal().astype(np.float32))
    norms[norms == 0] = 1.0
    out: List[List[Tuple[int, float]]] = [[] for _ in range(C.shape[0])]
    for i in range(C.shape[0]):
        s, e = C.indptr[i], C.indptr[i + 1]
        js, vals = C.indices[s:e], C.data[s:e].astype(np.float32)
        if js.size == 0:
            continue
        sims = vals / (norms[i] * norms[js])
        m = js != i
        js, sims = js[m], sims[m]
        if js.size == 0:
            continue
        if js.size > topL:
            idx = np.argpartition(-sims, topL - 1)[:topL]
            js, sims = js[idx], sims[idx]
        order = np.argsort(-sims)
        out[i] = [(int(js[k]), float(sims[k])) for k in order]
    return out


def cf_ranked(user, train_pos, event_ids, e2c, neighbors) -> List[int]:
    """Scores an event by the summed similarity to the user's history.
    Ties break on ascending event id so the ordering is deterministic."""
    seen = train_pos.get(user, set())
    if not seen:
        return []
    scores: DefaultDict[int, float] = defaultdict(float)
    for e in seen:
        col = e2c.get(int(e))
        if col is None:
            continue
        for j, sim in neighbors[col]:
            ev = int(event_ids[j])
            if ev not in seen:
                scores[ev] += sim
    return [int(e) for e, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def load_faiss_and_meta():
    for p in (INDEX_PATH, EIDS_PATH, META_PATH):
        if not os.path.exists(p):
            raise SystemExit(
                f"Missing file: {p}\n"
                "Build the artifacts first (build_faiss_fullcatalog.py, "
                "build_fullcatalog_meta_arrays.py, build_faiss_words_only.py) "
                "or point --art-dir at an existing artifact directory.")
    index = faiss.read_index(INDEX_PATH)
    full_event_ids = np.load(EIDS_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        cat_cols = json.load(f)["cat_cols"]
    return index, full_event_ids, cat_cols


def load_seed_vectors(seed_ids: Set[int], cat_cols: List[str]) -> Dict[int, np.ndarray]:
    """Loads and L2-normalises the content vectors of the seed events only.
    The full matrix is 3.1M x 100; only the seeds are ever used as queries."""
    ev = pd.read_csv(EVENTS_PATH, compression="gzip", usecols=["event_id"] + cat_cols)
    ev = ev[ev["event_id"].isin(seed_ids)].set_index("event_id")
    X = l2_normalize_rows(ev[cat_cols].fillna(0).to_numpy(dtype=np.float32))
    return {int(e): X[i] for i, e in enumerate(ev.index.to_numpy(dtype=int))}


def faiss_expand(seeds: Sequence[int], seen: Set[int], index, full_event_ids,
                 seed_vecs: Dict[int, np.ndarray], limit: int = M) -> List[int]:
    """Content expansion (Section 4.3.5): one exact nearest-neighbour query per
    seed over the full catalogue, merged by MAXIMUM similarity so that an event
    close to any one seed is retained rather than averaged away.

    FAISS_HARD_CAP bounds the total number of results examined per user, which
    keeps the per-user cost bounded regardless of how many seeds are supplied.
    """
    seeds = [e for e in seeds if e in seed_vecs]
    if not seeds:
        return []
    best: Dict[int, float] = {}
    budget = 0
    for s_e in seeds:
        sims, idxs = index.search(seed_vecs[s_e].reshape(1, -1), FAISS_TOPK_PER_SEED)
        for p, sim in zip(idxs[0], sims[0]):
            if p < 0:
                continue
            eid = int(full_event_ids[int(p)])
            if eid in seen:
                continue
            if eid not in best or sim > best[eid]:
                best[eid] = float(sim)
            budget += 1
            if budget >= FAISS_HARD_CAP:
                break
        if budget >= FAISS_HARD_CAP:
            break
    ranked = sorted(best.items(), key=lambda x: (-x[1], x[0]))
    return [int(e) for e, _ in ranked[:limit]]


def merge_sources(sources: Sequence[Tuple[str, List[int]]],
                  plan: Sequence[Tuple[str, Optional[int]]],
                  seen: Set[int], limit: int) -> List[int]:
    """
    Merges sources in the given order, without duplicates, up to the budget.
    plan: (source name, maximum candidates taken from that source) pairs;
    a limit of None lets the source run until the budget is full.
    """
    by_name = dict(sources)
    out: List[int] = []
    used: Set[int] = set()
    for name, cap in plan:
        taken = 0
        for e in by_name.get(name, []):
            if len(out) >= limit:
                return out
            if cap is not None and taken >= cap:
                break
            e = int(e)
            if e in seen or e in used:
                continue
            out.append(e)
            used.add(e)
            taken += 1
    return out


# =========================================================
# Metrics
# =========================================================
def metrics_from_rank(ranks: np.ndarray, k: int) -> Dict[str, np.ndarray]:
    """
    ranks: 1-based rank of the target per user, -1 when absent.

    HitRate: is the target within the first k. With one target per user this
    is not a general recall measure.
    MAP: with a single relevant item, average precision is 1/rank, so this
    coincides with the mean reciprocal rank.
    NDCG: binary gain, 1/log2(rank+1).
    """
    hit = (ranks > 0) & (ranks <= k)
    safe = np.where(hit, ranks, 1)
    return {
        "HitRate": hit.astype(float),
        "MAP": np.where(hit, 1.0 / safe, 0.0),
        "NDCG": np.where(hit, 1.0 / np.log2(safe + 1.0), 0.0),
    }


def paired_bootstrap(per_method: Dict[str, np.ndarray], B: int, seed: int):
    """User-level bootstrap with resampling indices SHARED across methods
    (Section 5.5.1). Every method is evaluated on the same users and the same
    hold-out targets, so pairing removes the between-user variance that would
    otherwise dominate the intervals."""
    names = list(per_method)
    n = len(per_method[names[0]]) if names else 0
    if n == 0 or B <= 0:
        return {m: (float(np.mean(a)), float("nan"), float("nan"))
                for m, a in per_method.items()}, np.zeros((0, 0), dtype=int)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    out = {}
    for m, a in per_method.items():
        boots = np.mean(a[idx], axis=1)
        out[m] = (float(np.mean(a)),
                  float(np.percentile(boots, 2.5)),
                  float(np.percentile(boots, 97.5)))
    return out, idx


def paired_diff(a: np.ndarray, b: np.ndarray, idx: np.ndarray):
    """Per-user difference resampled on the SAME indices as the intervals.
    Returns (mean, lo, hi, P(difference > 0))."""
    d = a - b
    if idx.size == 0:
        return float(np.mean(d)), float("nan"), float("nan"), float("nan")
    boots = np.mean(d[idx], axis=1)
    return (float(np.mean(d)), float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)), float(np.mean(boots > 0)))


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


def check_cache_covers(cache: pd.DataFrame, users: np.ndarray) -> None:
    """A cache written by a --n_users trial does not cover a full run. Without
    this check the missing users would silently score -1, be counted as misses
    and deflate every reported figure."""
    cached = set(cache["user"].astype(int).tolist())
    missing = [int(u) for u in users if int(u) not in cached]
    if missing:
        raise SystemExit(
            f"The cache at {CACHE_PATH} covers {len(cached)} users but this run "
            f"needs {len(users)}; {len(missing)} are absent "
            f"(for example {missing[:5]}).\n"
            "It was most likely written by a --n_users trial. Rerun without "
            "--reuse_cache, or delete the cache file.")
    cached_methods = set(cache["method"].astype(str).tolist())
    missing_m = [m for m in METHODS if m not in cached_methods]
    if missing_m:
        raise SystemExit(
            f"The cache at {CACHE_PATH} is missing methods: {missing_m}. "
            "Rerun without --reuse_cache.")


# =========================================================
# main
# =========================================================
def main() -> int:
    global ART_DIR, INDEX_PATH, EIDS_PATH, META_PATH

    ap = argparse.ArgumentParser(description="Experiment 1: candidate generation.")
    ap.add_argument("--n_users", type=int, default=0,
                    help="evaluate a random subset of users (trial runs only)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--ref_method", default="CF+CBF+Pop")
    ap.add_argument("--reuse_cache", action="store_true",
                    help="re-score from the cached ranks instead of regenerating")
    ap.add_argument("--art-dir", dest="art_dir", default=DEFAULT_ART_DIR,
                    help="artifact directory holding the 100-dimensional index "
                         "(env: ART_DIR_WORDS)")
    args = ap.parse_args()

    ART_DIR = args.art_dir
    INDEX_PATH = os.path.join(ART_DIR, "events_cbf_faiss.index")
    EIDS_PATH = os.path.join(ART_DIR, "event_ids.npy")
    META_PATH = os.path.join(ART_DIR, "meta.json")

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    df = pd.read_csv(require_data_file(TRAIN_PATH, "train.csv"))
    df["user"] = df["user"].astype(int)
    df["event"] = df["event"].astype(int)
    split = make_chrono_split(df, MIN_POS)

    users = split.users.copy()
    if args.n_users and args.n_users < len(users):
        users = np.random.default_rng(args.seed).choice(users, args.n_users, replace=False)
    users = np.sort(users.astype(int))

    print("=" * 78)
    print("EXPERIMENT 1: CANDIDATE GENERATION  --  chronological hold-out")
    print(f"  users     : {len(users)} / {len(split.users)} (min_pos>={MIN_POS})")
    print(f"  held out  : each user's LAST positive interaction")
    print(f"  budgets   : {BUDGETS}")
    print(f"  artifacts : {ART_DIR}")
    print(f"  methods   : {', '.join(METHODS)}")
    print("=" * 78)

    if args.reuse_cache and os.path.exists(CACHE_PATH):
        print("\nRead from cache.")
        cache = pd.read_csv(CACHE_PATH)
        check_cache_covers(cache, users)
        cache = cache[cache["user"].isin(users)]
        gen_times = (cache.groupby("method")["gen_ms"].mean().to_dict()
                     if "gen_ms" in cache.columns else {})
    else:
        print("\nBuilding popularity and CF (held-out pairs removed)...")
        pop_rank = build_popularity(df, split)
        Xui, ev_ids_cf, e2c = build_interaction_matrix(df, split)
        neighbors = top_item_neighbors(Xui, TOPL)

        print("Loading FAISS...")
        index, full_event_ids, cat_cols = load_faiss_and_meta()
        print(f"  catalogue: {len(full_event_ids)} | dimensions: {len(cat_cols)}")

        print("\nLoading social data...")
        print("  LEAKAGE CAVEAT: event_attendees.csv carries no timestamps, so a")
        print("  friend's response may postdate the hold-out instant. Read the")
        print("  social results as an OPTIMISTIC UPPER BOUND (Section 5.4.3).")
        friends_map, chan_events = build_social_index(
            set(int(u) for u in users), set(int(e) for e in split.event_pool),
            FRIENDS_PATH, ATTENDEES_PATH)
        self_presence_report(users, split.held, chan_events)

        print("\nComputing CF candidates...")
        cf_cache: Dict[int, List[int]] = {}
        seed_ids: Set[int] = set()
        for u in users:
            u = int(u)
            r = cf_ranked(u, split.train_pos, ev_ids_cf, e2c, neighbors)
            cf_cache[u] = r
            seed_ids.update(r[:CF_SEEDS])                                    # CF-seeded expansion
            seed_ids.update(split.train_pos_ordered.get(u, [])[:CBF_SEEDS])  # pure CBF
        print(f"Loading seed vectors ({len(seed_ids)} events)...")
        seed_vecs = load_seed_vectors(seed_ids, cat_cols)

        print("\nGenerating candidates (two FAISS passes per user)...")
        rows: List[dict] = []
        t_gen = time.time()
        acc_ms: DefaultDict[str, float] = defaultdict(float)

        for i, u in enumerate(users, 1):
            u = int(u)
            seen = split.train_pos.get(u, set())
            target = int(split.held[u])

            t1 = time.time()
            cf_list = cf_cache[u]
            cf_ms = (time.time() - t1) * 1000.0

            t1 = time.time()
            soc_list = social_ranked(u, seen, friends_map, chan_events)
            soc_inv = social_ranked(u, seen, friends_map, chan_events, ("invited",))
            soc_yes = social_ranked(u, seen, friends_map, chan_events, ("yes",))
            soc_may = social_ranked(u, seen, friends_map, chan_events, ("maybe",))
            soc_ms = (time.time() - t1) * 1000.0

            # CF-seeded expansion, used on the hybrid path
            t1 = time.time()
            exp_cf = faiss_expand(cf_list[:CF_SEEDS], seen, index, full_event_ids, seed_vecs)
            exp_cf_ms = (time.time() - t1) * 1000.0

            # Expansion seeded from the training positives, for the pure CBF ablation
            t1 = time.time()
            exp_tp = faiss_expand(split.train_pos_ordered.get(u, [])[:CBF_SEEDS],
                                  seen, index, full_event_ids, seed_vecs)
            exp_tp_ms = (time.time() - t1) * 1000.0

            for name, plan in METHODS.items():
                names = [n for n, _ in plan]
                # Seeds for content expansion come from the CF candidates in the
                # hybrid and from the training positives in the standalone
                # ablation. Using the CF list for the standalone method would
                # make it depend on the component it is meant to be compared
                # against (Section 4.3.5).
                cbf_list = exp_cf if "cf" in names else exp_tp
                srcs = [("cf", cf_list), ("cbf", cbf_list),
                        ("social", soc_list), ("social_inv", soc_inv),
                        ("social_yes", soc_yes), ("social_maybe", soc_may),
                        ("pop", pop_rank)]
                lst = merge_sources(srcs, plan, seen, M)
                rank = lst.index(target) + 1 if target in lst else -1

                ms = 0.0
                if "cf" in names:
                    ms += cf_ms
                if "cbf" in names:
                    ms += exp_cf_ms if "cf" in names else exp_tp_ms
                if any(n.startswith("social") for n in names):
                    ms += soc_ms
                acc_ms[name] += ms

                rows.append({"user": u, "method": name, "rank": rank,
                             "list_len": len(lst), "gen_ms": ms})

            if i % 100 == 0:
                el = time.time() - t_gen
                print(f"  {i}/{len(users)}  ({el:.0f}s, {el / i * 1000:.0f} ms/user)")

        cache = pd.DataFrame(rows)
        cache.to_csv(CACHE_PATH, index=False)
        gen_times = {m: acc_ms[m] / len(users) for m in METHODS}
        print(f"  total {time.time() - t_gen:.1f}s | cache: {CACHE_PATH}")

    # ---------- evaluation ----------
    order_users = list(users)
    ranks = {}
    lens = {}
    for m in METHODS:
        sub = cache[cache["method"] == m].set_index("user")
        ranks[m] = np.array([int(sub["rank"].get(u, -1)) for u in order_users])
        lens[m] = np.array([float(sub["list_len"].get(u, 0)) for u in order_users])

    print("\n" + "=" * 78)
    print("HitRate@K  (one target per user -- NOT a general recall measure)")
    print("=" * 78)
    header = f"  {'method':<22}" + "".join(f"{k:>10}" for k in BUDGETS) + f"{'mean list':>11}{'ms/user':>10}"
    print(header)
    out_rows: List[dict] = []
    for m in METHODS:
        line = f"  {m:<22}"
        for k in BUDGETS:
            line += f"{np.mean(metrics_from_rank(ranks[m], k)['HitRate']):>10.4f}"
        line += f"{lens[m].mean():>11.1f}{gen_times.get(m, float('nan')):>10.1f}"
        print(line)

    for k in BUDGETS:
        for m in METHODS:
            mm = metrics_from_rank(ranks[m], k)
            out_rows.append({"K": k, "method": m, "n_users": len(order_users),
                             "HitRate": float(np.mean(mm["HitRate"])),
                             "MAP": float(np.mean(mm["MAP"])),
                             "NDCG": float(np.mean(mm["NDCG"])),
                             "avg_list_len": float(lens[m].mean()),
                             "gen_ms_per_user": gen_times.get(m, float("nan"))})

    # ---------- confidence intervals ----------
    if args.bootstrap > 0:
        for k in BUDGETS:
            print(f"\n--- K={k}: 95% confidence interval (paired bootstrap, B={args.bootstrap}) ---")
            print(f"  {'method':<22}{'HitRate':>24}{'MAP':>24}")
            per = {m: metrics_from_rank(ranks[m], k) for m in METHODS}
            ci_hit, idx = paired_bootstrap({m: per[m]["HitRate"] for m in METHODS},
                                           args.bootstrap, args.seed)
            ci_map, _ = paired_bootstrap({m: per[m]["MAP"] for m in METHODS},
                                         args.bootstrap, args.seed)
            for m in METHODS:
                h, mp = ci_hit[m], ci_map[m]
                print(f"  {m:<22}{h[0]:>9.4f} [{h[1]:.3f},{h[2]:.3f}]"
                      f"{mp[0]:>9.4f} [{mp[1]:.3f},{mp[2]:.3f}]")

            ref = args.ref_method
            if ref in per:
                print(f"\n  Paired difference: method - {ref}   (significant when the CI excludes zero)")
                for m in METHODS:
                    if m == ref:
                        continue
                    d = paired_diff(per[m]["HitRate"], per[ref]["HitRate"], idx)
                    print(f"  {m:<22}dHitRate {d[0]:>+8.4f} [{d[1]:+.3f},{d[2]:+.3f}]"
                          f"   P(>0)={d[3]:.3f}")
                    out_rows.append({"K": k, "method": f"{m}_minus_{ref}",
                                     "n_users": len(order_users), "dHitRate": d[0],
                                     "dHitRate_lo": d[1], "dHitRate_hi": d[2],
                                     "P_gt0": d[3]})

    out_csv = os.path.join(OUT_DIR, "candidate_results.csv")
    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    print(f"\nResults: {out_csv}")
    print(f"Total time: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
