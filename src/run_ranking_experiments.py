#!/usr/bin/env python3
"""
run_ranking_experiments.py
==========================
Experiments 4 and 6: feasibility-aware ranking, sensitivity and cold start.

Produces, from a SINGLE candidate-generation pass:

  Table 6.8    Composition of the feasibility-ranked list
  Table 6.9    Share of the ranked list contributed by each candidate source
  Table 6.10   Flat against tiered ordering  -- requires --keep_past, see below
  Table 6.14   Sensitivity over the tau and Dmax grid
  Table 6.15   Cold-start groups (pos=1, pos=2-3, pos>=4)
  Table 6.16   Reliability of the inferred user location -- derived from the
               user_locations_<tag>.csv written by this script, grouped by its
               pos_count column; the console prints the pooled figures only

Correspondence with the thesis
------------------------------
  Section 4.4      feasibility scoring and tiers   feasibility_common
  Section 4.5.1    candidate generation            generate_candidates()
  Section 3.3.5    inferred user location          infer_user_location()
  Section 5.5      ranking experiment design
  Section 5.7.1    sensitivity analysis
  Section 5.7.2    cold-start group analysis
  Section 5.7.3    reliability of the inferred location

THIS IS NOT A HOLD-OUT EXPERIMENT
---------------------------------
Unlike run_candidate_experiments.py, nothing is held out here. make_seed_
split_min1() keeps ALL of a user's positives as history and takes ref_ts from
the last of them. There is no target event, so build_popularity() and
build_interaction_matrix() deliberately do NOT remove held-out pairs: there
are none to remove and nothing to leak.

What is measured is the FEASIBILITY COMPOSITION of the ranked list -- what
fraction of the top K is attendable, how far away and how far ahead it is,
and which source contributed it -- not whether a known target was retrieved.
Relevance and feasibility are brought together separately, on the hold-out
population, by run_relevance_experiments.py.

The population also differs. min_pos=1 admits every user with at least one
positive interaction, which is the 2,034-user ranking population of the
thesis. The hold-out population of 856 users requires min_pos=2 and lives in
the other scripts. Both are reported, for the reasons given in Section 5.1.2.

THIS SCRIPT MUST BE RUN TWICE
-----------------------------
  python run_ranking_experiments.py
      Tables 6.8, 6.9, 6.14, 6.15, 6.16. Generation drops candidates already
      known to be in the past (GEN_DROP_KNOWN_PAST), which is the production
      setting.

  python run_ranking_experiments.py --keep_past
      Table 6.10. Because the base run removes past events during generation,
      PastFrac is near zero there by construction and cannot show whether the
      ORDERING pushes past events down. Retaining them makes the question
      answerable: 42.0% of that pool is in the past, a flat ordering still
      leaves 15.7% of the top ten in the past, and the tiered ordering takes
      it to 0.0% (Table 6.10).

The two runs write separate caches and separate result files, keyed by --tag,
so neither overwrites the other.

Why one script rather than one per table
----------------------------------------
Every table below must describe the same pipeline. Generating candidates
separately per table invites different user samples and different settings to
creep in, which is the usual reason tables that should agree do not. Here
generation happens once per user and is cached with the RAW, unclipped,
unimputed time and distance fields; every feasibility configuration is then
evaluated by re-ranking that same cached pool. The sensitivity grid therefore
cannot change which events were available to be ranked, only how they are
ordered (Section 5.1.6).

Group results are reconciled against the overall figures programmatically by
assert_consistency(), and a mismatch makes the script exit non-zero.

Usage
-----
    python run_ranking_experiments.py                    # full run
    python run_ranking_experiments.py --keep_past        # counterfactual pool
    python run_ranking_experiments.py --n_users 200      # quick trial
    python run_ranking_experiments.py --reuse_cache      # re-rank only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import DefaultDict, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

import faiss

from social_common import build_social_index, social_ranked

from feasibility_common import (
    FeasibilityConfig, MetricAccumulator, compute_metrics_for_user,
    event_time_geo, haversine_km, infer_user_location, rank_candidates,
)

# =========================================================
# CONFIG  (defaults reproduce Table 4.4)
# =========================================================
M = 1000
K_LIST = [10, 20, 200, 1000]
RADII = [5.0, 10.0, 25.0, 50.0]

TOPL = 200
CF_SEEDS = 30
FAISS_TOPK_PER_SEED = 800
FAISS_HARD_CAP = 50000
CBF_CAP = 100          # Experiment 1: uncapped content expansion absorbs the
                       # budget and costs performance
                       # (CF+CBF+Pop 0.2921 against CF+CBF100+Pop 0.3692 at K=1000)

# --- Candidate generation filters ---
# Generation runs at the LOOSEST setting in the sensitivity grid; the hard
# eligibility decisions are taken during ranking. One generation pass then
# serves every configuration, and filtering never becomes entangled with the
# metric being reported.
GEN_MAX_DIST_KM = 100.0        # the maximum of the sensitivity grid
GEN_DROP_KNOWN_PAST = True     # drop candidates KNOWN to be in the past; see --keep_past
GEN_FILTER_ALL_SOURCES = True  # the same rule for CF / social / expand / pop

USER_LOC_MODE = "median"       # "first" | "median" | "centroid"; every reported
                               # table uses the component-wise median of
                               # Section 3.3.5

# --- Sensitivity grid (Table 6.14) ---
TAU_GRID = [14.0, 30.0]
DMAX_GRID = [25.0, 50.0, 100.0]

# Main configuration (Tables 6.8, 6.9, 6.15)
BASE_TAU = 30.0
BASE_DMAX = 50.0
LEAD_MIN_DAYS = 0.5
LAMBDA_KM = 25.0
W_TIME, W_GEO = 0.6, 0.4
RANK_SCORE_COL = "util_geo"    # the geometric variant, which does not allow
                               # one dimension to compensate for the other

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
EVENTS_PATH = os.path.join(DATA_DIR, "events.csv.gz")
FRIENDS_PATH = os.path.join(DATA_DIR, "user_friends.csv.gz")
ATTENDEES_PATH = os.path.join(DATA_DIR, "event_attendees.csv.gz")

DEFAULT_ART_DIR = os.environ.get("ART_DIR_WORDS",
                                 os.path.join(BASE_DIR, "artifacts_words"))
ART_DIR = DEFAULT_ART_DIR
INDEX_PATH = os.path.join(ART_DIR, "events_cbf_faiss.index")
EIDS_PATH = os.path.join(ART_DIR, "event_ids.npy")
META_PATH = os.path.join(ART_DIR, "meta.json")
START_TS_PATH = os.path.join(ART_DIR, "event_start_ts.npy")
LAT_PATH = os.path.join(ART_DIR, "event_lat.npy")
LNG_PATH = os.path.join(ART_DIR, "event_lng.npy")

OUT_DIR = os.path.join(BASE_DIR, "results")
CACHE_BASE = os.path.join(OUT_DIR, "candidates_cache")  # tag appended in main()
LOC_BASE = os.path.join(OUT_DIR, "user_locations")

CACHE_COLS = ["user", "event", "src", "cf_score", "faiss_sim",
              "time_delta_days", "geo_dist_km"]


def cache_write(df: pd.DataFrame) -> str:
    """Prefers parquet, falls back to csv.gz so that pyarrow is not a hard
    dependency."""
    try:
        p = CACHE_BASE + ".parquet"
        df.to_parquet(p, index=False)
        return p
    except (ImportError, ValueError):
        p = CACHE_BASE + ".csv.gz"
        df.to_csv(p, index=False, compression="gzip")
        return p


def cache_read() -> Optional[pd.DataFrame]:
    for p, fn in ((CACHE_BASE + ".parquet", pd.read_parquet),
                  (CACHE_BASE + ".csv.gz", pd.read_csv)):
        if os.path.exists(p):
            try:
                return fn(p)
            except (ImportError, ValueError):
                continue
    return None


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
    this check the absent users would be evaluated as EMPTY candidate lists,
    silently deflating ListCoverage and every strict fraction."""
    cached = set(cache["user"].astype(int).tolist())
    missing = [int(u) for u in users if int(u) not in cached]
    if missing:
        raise SystemExit(
            f"The cache at {CACHE_BASE}.* covers {len(cached)} users but this "
            f"run needs {len(users)}; {len(missing)} are absent "
            f"(for example {missing[:5]}).\n"
            "It was most likely written by a --n_users trial. Rerun without "
            "--reuse_cache, or delete the cache file.")


# =========================================================
# Helpers
# =========================================================
def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def to_unix_seconds(series: pd.Series) -> pd.Series:
    """
    Resolution-independent parse to Unix seconds.

    `ts.astype("int64") // 10**9` assumes pandas always parses to nanosecond
    resolution. pandas >= 2.0 may infer microseconds or seconds from ISO
    strings, in which case that expression is off by a factor of 1000 or 10^9
    and EVERY time difference is silently wrong. The cast to datetime64[s]
    below is explicit and therefore stable across versions.
    """
    ts = pd.to_datetime(series, errors="coerce", utc=True)
    if ts.notna().mean() > 0.5:
        naive = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        secs = naive.to_numpy(dtype="datetime64[s]").astype("int64")
        secs = np.where(naive.isna().to_numpy(), 0, secs)
        return pd.Series(secs, index=series.index, dtype="int64")
    return pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")


@dataclass
class SeedSplit:
    train_pos: Dict[int, Set[int]]
    train_pos_ordered: Dict[int, List[int]]   # CHRONOLOGICAL order, not a set
    users: np.ndarray
    event_pool: np.ndarray
    ref_ts: Dict[int, int]
    pos_count: Dict[int, int]


def load_train(path: str) -> pd.DataFrame:
    df = pd.read_csv(require_data_file(path, "train.csv"))
    needed = {"user", "event", "timestamp", "interested"}
    miss = needed - set(df.columns)
    if miss:
        raise ValueError(f"train.csv is missing columns: {miss}")
    df["user"] = df["user"].astype(int)
    df["event"] = df["event"].astype(int)
    return df


def make_seed_split_min1(df: pd.DataFrame, min_pos: int = 1) -> SeedSplit:
    """Builds the ranking population: every user with at least min_pos
    positives, with ALL of those positives kept as history. No target is held
    out (see the module docstring). ref_ts is the timestamp of the user's last
    positive interaction and serves as the evaluation instant against which
    temporal feasibility is measured.

    train_pos_ordered preserves chronological order because infer_user_location
    needs an ordered sequence; iterating a set would give a hash-dependent
    order.
    """
    pos = df[df["interested"] == 1][["user", "event", "timestamp"]].copy()
    pos["ts_unix"] = to_unix_seconds(pos["timestamp"])

    cnt = pos.groupby("user")["event"].nunique()
    users = cnt[cnt >= min_pos].index.to_numpy(dtype=int)
    pos = pos[pos["user"].isin(users)].copy()

    train_pos: Dict[int, Set[int]] = {}
    train_pos_ordered: Dict[int, List[int]] = {}
    ref_ts: Dict[int, int] = {}
    pos_count: Dict[int, int] = {}

    for u, g in pos.groupby("user"):
        g = g.drop_duplicates(subset=["event"]).sort_values("ts_unix")
        evs = [int(e) for e in g["event"].to_numpy()]
        train_pos[int(u)] = set(evs)
        train_pos_ordered[int(u)] = evs
        ref_ts[int(u)] = int(g["ts_unix"].iloc[-1])
        pos_count[int(u)] = len(evs)

    return SeedSplit(train_pos, train_pos_ordered, users,
                     df["event"].unique().astype(int), ref_ts, pos_count)


def build_popularity(df: pd.DataFrame, event_pool: np.ndarray) -> List[int]:
    """Popularity counted from the POSITIVE interactions of train.csv, not
    from event_attendees.csv. No hold-out pairs are removed because this
    experiment holds nothing out."""
    pos = df[df["interested"] == 1][["event"]]
    pop = pos["event"].value_counts()
    pop = pop[pop.index.isin(event_pool)]
    return pop.index.astype(int).tolist()


def build_interaction_matrix(df: pd.DataFrame, event_pool: np.ndarray):
    """Binary user-item matrix over the observed pool. Repeated interactions
    collapse to 1. As above, nothing is held out here."""
    pos = df[df["interested"] == 1][["user", "event"]].copy()
    user_ids = pos["user"].unique().astype(int)
    event_ids = event_pool.astype(int)
    user_to_row = {int(u): i for i, u in enumerate(user_ids)}
    event_to_col = {int(e): j for j, e in enumerate(event_ids)}
    rows = pos["user"].map(user_to_row).to_numpy(dtype=np.int32)
    cols = pos["event"].map(event_to_col).to_numpy(dtype=np.int32)
    data = np.ones(len(pos), dtype=np.float32)
    X = sparse.csr_matrix((data, (rows, cols)),
                          shape=(len(user_ids), len(event_ids)), dtype=np.float32)
    X.sum_duplicates()
    X.data[:] = 1.0
    return X, event_ids, event_to_col


def top_item_neighbors(X: sparse.csr_matrix, topL: int = 200):
    """Cosine item-item neighbourhoods truncated to the top L per item
    (Section 4.3.3), with self-similarity removed."""
    C = (X.T @ X).tocsr()
    norms = np.sqrt(C.diagonal().astype(np.float32))
    norms[norms == 0] = 1.0
    neighbors: List[List[Tuple[int, float]]] = [[] for _ in range(C.shape[0])]
    for i in range(C.shape[0]):
        s, e = C.indptr[i], C.indptr[i + 1]
        js, vals = C.indices[s:e], C.data[s:e].astype(np.float32)
        if js.size == 0:
            continue
        sims = vals / (norms[i] * norms[js])
        mask = js != i
        js, sims = js[mask], sims[mask]
        if js.size == 0:
            continue
        if js.size > topL:
            idx = np.argpartition(-sims, topL - 1)[:topL]
            js, sims = js[idx], sims[idx]
        order = np.argsort(-sims)
        neighbors[i] = [(int(js[k]), float(sims[k])) for k in order]
    return neighbors


def cf_candidates_with_scores(user, train_pos, event_ids, event_to_col, neighbors):
    """Returns (event, score) pairs, score being the summed similarity to the
    user's history. The score is carried into the cache so that ranking can
    use it, unlike in the candidate experiment where only the order matters."""
    seen = train_pos.get(user, set())
    if not seen:
        return []
    scores: DefaultDict[int, float] = defaultdict(float)
    for e in seen:
        col = event_to_col.get(int(e))
        if col is None:
            continue
        for j, sim in neighbors[col]:
            ev_j = int(event_ids[j])
            if ev_j not in seen:
                scores[ev_j] += sim
    if not scores:
        return []
    items = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return [(int(e), float(s)) for e, s in items]


def load_faiss_and_meta():
    for p in [INDEX_PATH, EIDS_PATH, META_PATH, START_TS_PATH, LAT_PATH, LNG_PATH]:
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
    n = len(full_event_ids)
    # The metadata arrays match event_ids.npy BY ROW POSITION; the alignment is
    # established and verified by build_fullcatalog_meta_arrays.py.
    start_ts = np.memmap(START_TS_PATH, dtype="int64", mode="r", shape=(n,))
    lat_arr = np.memmap(LAT_PATH, dtype="float32", mode="r", shape=(n,))
    lng_arr = np.memmap(LNG_PATH, dtype="float32", mode="r", shape=(n,))
    return index, full_event_ids, start_ts, lat_arr, lng_arr, cat_cols


def load_seed_vectors(seed_event_ids: Set[int], cat_cols: List[str]) -> Dict[int, np.ndarray]:
    ev = pd.read_csv(EVENTS_PATH, compression="gzip", usecols=["event_id"] + cat_cols)
    ev = ev[ev["event_id"].isin(seed_event_ids)].set_index("event_id")
    X = l2_normalize_rows(ev[cat_cols].fillna(0).to_numpy(dtype=np.float32))
    return {int(e): X[i] for i, e in enumerate(ev.index.to_numpy(dtype=int))}


def build_eventid_to_fullpos(full_event_ids: np.ndarray, needed: Set[int]) -> Dict[int, int]:
    """Maps event id -> row position in the catalogue arrays, for the events
    whose metadata has to be resolved by id. Content-expansion candidates do
    not need this map because the index returns their row position directly."""
    left = set(int(x) for x in needed)
    out: Dict[int, int] = {}
    for i, eid in enumerate(full_event_ids):
        e = int(eid)
        if e in left:
            out[e] = i
            left.discard(e)
            if not left:
                break
    return out


# =========================================================
# Candidate generation -- every source uses the same metadata path
# =========================================================
def generate_candidates(u, split, cf_scored, pop_rank, soc_list, index, full_event_ids,
                        seed_vecs, eventid_to_pos, start_ts, lat_arr, lng_arr,
                        user_loc) -> pd.DataFrame:
    """Generates one candidate pool for user u and returns it with the RAW,
    unclipped time and distance fields. Resolving metadata for some sources
    only would push the unresolved ones to the bottom of the ranking for
    reasons unrelated to their relevance (Section 4.4.1), so every source
    passes through event_time_geo() and the same keep() filter.
    """
    seen = split.train_pos.get(u, set())
    ref_ts = int(split.ref_ts.get(u, 0))
    ulat, ulng = user_loc.lat, user_loc.lng

    def keep(tdd: float, dist: float) -> bool:
        """Generation filter -- the SAME rule for every source."""
        if GEN_DROP_KNOWN_PAST and np.isfinite(tdd) and tdd < 0:
            return False
        if np.isfinite(dist) and dist > GEN_MAX_DIST_KM:
            return False
        return True

    used: Set[int] = set()
    rows: List[dict] = []

    def add(eid, src, cf_score, faiss_sim, tdd, dist):
        rows.append({"event": int(eid), "src": src,
                     "cf_score": cf_score, "faiss_sim": faiss_sim,
                     "time_delta_days": tdd, "geo_dist_km": dist})
        used.add(int(eid))

    # ---- collaborative filtering ----
    for eid, cf_score in cf_scored:
        if len(used) >= M:
            break
        if eid in seen or eid in used:
            continue
        tdd, dist = event_time_geo(eid, ref_ts, ulat, ulng,
                                   eventid_to_pos, start_ts, lat_arr, lng_arr)
        if GEN_FILTER_ALL_SOURCES and not keep(tdd, dist):
            continue
        add(eid, "cf", cf_score, np.nan, tdd, dist)

    # ---- social ----
    # The strongest single source in Experiment 1 (HitRate@1000 = 0.9451 from
    # 151.6 candidates). Read with the leakage caveats in social_common.py.
    for eid in soc_list:
        if len(used) >= M:
            break
        if eid in seen or eid in used:
            continue
        tdd, dist = event_time_geo(eid, ref_ts, ulat, ulng,
                                   eventid_to_pos, start_ts, lat_arr, lng_arr)
        if GEN_FILTER_ALL_SOURCES and not keep(tdd, dist):
            continue
        add(eid, "social", np.nan, np.nan, tdd, dist)

    # ---- content expansion over the full catalogue ----
    if len(used) < M:
        # Seeds are the top CF candidates; a user with no CF candidates falls
        # back to their own history (Algorithm 4.1).
        seeds = [e for e, _ in cf_scored[:CF_SEEDS]] if cf_scored \
            else split.train_pos_ordered.get(u, [])[:CF_SEEDS]
        seeds = [e for e in seeds if e in seed_vecs]

        cand_best: Dict[int, Tuple[float, int]] = {}
        budget = 0
        for s_e in seeds:
            sims, idxs = index.search(seed_vecs[s_e].reshape(1, -1), FAISS_TOPK_PER_SEED)
            for pos, sim in zip(idxs[0], sims[0]):
                if pos < 0:
                    continue
                pos = int(pos)
                eid = int(full_event_ids[pos])
                if eid in seen or eid in used:
                    continue
                # The index returns the row position, so the metadata arrays
                # are read directly rather than through eventid_to_pos.
                st = int(start_ts[pos])
                tdd = (st - ref_ts) / 86400.0 if (st != -1 and ref_ts > 0) else np.nan
                la, lo = float(lat_arr[pos]), float(lng_arr[pos])
                dist = (haversine_km(ulat, ulng, la, lo)
                        if np.isfinite(ulat) and np.isfinite(la) else np.nan)
                if not keep(tdd, dist):
                    continue
                # Merge by MAXIMUM similarity: an event close to any one seed
                # is kept rather than averaged away across seeds.
                prev = cand_best.get(eid)
                if prev is None or sim > prev[0]:
                    cand_best[eid] = (float(sim), pos)
                budget += 1
                if budget >= FAISS_HARD_CAP:
                    break
            if budget >= FAISS_HARD_CAP:
                break

        taken = 0
        for eid, (sim, pos) in sorted(cand_best.items(), key=lambda x: (-x[1][0], x[0])):
            if len(used) >= M or taken >= CBF_CAP:
                break
            if eid in used:
                continue
            taken += 1
            st = int(start_ts[pos])
            tdd = (st - ref_ts) / 86400.0 if (st != -1 and ref_ts > 0) else np.nan
            la, lo = float(lat_arr[pos]), float(lng_arr[pos])
            dist = (haversine_km(ulat, ulng, la, lo)
                    if np.isfinite(ulat) and np.isfinite(la) else np.nan)
            add(eid, "expand", np.nan, sim, tdd, dist)

    # ---- popularity fill ----
    if len(used) < M:
        for eid in pop_rank:
            if len(used) >= M:
                break
            if eid in seen or eid in used:
                continue
            tdd, dist = event_time_geo(eid, ref_ts, ulat, ulng,
                                       eventid_to_pos, start_ts, lat_arr, lng_arr)
            if GEN_FILTER_ALL_SOURCES and not keep(tdd, dist):
                continue
            add(eid, "pop", np.nan, np.nan, tdd, dist)

    if not rows:
        return pd.DataFrame(columns=["event", "src", "cf_score", "faiss_sim",
                                     "time_delta_days", "geo_dist_km"])
    return pd.DataFrame(rows)


# =========================================================
# Evaluation
# =========================================================
def group_name(c: int) -> str:
    """Cold-start groups of Table 6.15, by the size of the user's history."""
    if c == 1:
        return "pos=1"
    if 2 <= c <= 3:
        return "pos=2-3"
    return "pos>=4"


GROUP_ORDER = ["pos=1", "pos=2-3", "pos>=4"]


def metric_keys(k: int) -> List[str]:
    keys = [f"ListLen@{k}", f"ListCoverage@{k}",
            f"EligibleStrict@{k}", f"FutureStrict@{k}", f"NearStrict@{k}",
            f"Eligible@{k}", f"Future@{k}", f"Near@{k}",
            f"KnownTimeFrac@{k}", f"KnownGeoFrac@{k}",
            f"MedianTimeDaysRaw@{k}", f"MedianDistanceKmRaw@{k}", f"PastFrac@{k}",
            f"AvgUtilityAdd@{k}", f"AvgUtilityGeo@{k}"]
    keys += [f"Within{int(r)}km@{k}" for r in RADII]
    keys += [f"SrcFrac_{s}@{k}" for s in ("cf", "social", "expand", "pop")]
    keys += [f"TierFrac_{t}@{k}" for t in ("eligible", "geo_unknown", "far", "past")]
    return keys


def evaluate(cands: Dict[int, pd.DataFrame], groups: Dict[int, str],
             cfg: FeasibilityConfig,
             use_tiers: bool = True) -> Tuple[MetricAccumulator, Dict[str, MetricAccumulator]]:
    """Re-ranks the cached pool under cfg and accumulates metrics overall and
    per cold-start group.

    faiss_sim is used as the tie-breaker. It is NaN for CF, social and
    popularity candidates, and pandas sorts NaN last, so among candidates with
    an identical ordering key the content-expansion ones come first. Keys are
    continuous within tier 3, so ties there are rare; they occur mainly in
    tier 0, where candidates of unknown date all score zero. The effect is
    confined to the deep tail of the list.
    """
    overall = MetricAccumulator()
    by_group = {g: MetricAccumulator() for g in GROUP_ORDER}
    for u, dfu in cands.items():
        ranked = rank_candidates(dfu, cfg, score_col=RANK_SCORE_COL,
                                 tie_breaker="faiss_sim", use_tiers=use_tiers)
        for k in K_LIST:
            mm = compute_metrics_for_user(ranked, k=k, cfg=cfg, radii=RADII)
            overall.add(mm)
            by_group[groups[u]].add(mm)
    return overall, by_group


def assert_consistency(overall: MetricAccumulator,
                       by_group: Dict[str, MetricAccumulator]) -> int:
    """Reconciles the group results against the overall figures. Every reported
    aggregate carries the number of contributing users, and the groups must
    partition the population exactly; a mismatch means a user was counted twice
    or dropped. Section 5.1.6 states that this check runs programmatically, and
    a non-zero count makes the script exit non-zero."""
    merged = MetricAccumulator()
    for g in GROUP_ORDER:
        merged = merged.merge(by_group[g])

    problems = 0
    for key in overall.counts:
        if merged.n(key) != overall.n(key):
            print(f"    [INCONSISTENT] {key}: n {merged.n(key)} != {overall.n(key)}")
            problems += 1
            continue
        a, b = merged.mean(key), overall.mean(key)
        if np.isfinite(a) and np.isfinite(b) and abs(a - b) > 1e-9:
            print(f"    [INCONSISTENT] {key}: {a:.6f} != {b:.6f}")
            problems += 1
    return problems


def acc_to_rows(acc: MetricAccumulator, label: str, extra: dict) -> List[dict]:
    rows = []
    for k in K_LIST:
        for key in metric_keys(k):
            if acc.n(key) > 0:
                rows.append({"config": label, "K": k,
                             "metric": key.split("@")[0],
                             "value": acc.mean(key), "n_users": acc.n(key), **extra})
    return rows


# =========================================================
# main
# =========================================================
def main() -> int:
    global ART_DIR, INDEX_PATH, EIDS_PATH, META_PATH
    global START_TS_PATH, LAT_PATH, LNG_PATH
    global GEN_DROP_KNOWN_PAST, CACHE_BASE

    ap = argparse.ArgumentParser(description="Experiments 4 and 6: feasibility ranking.")
    ap.add_argument("--n_users", type=int, default=0, help="0 = all users")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--reuse_cache", action="store_true",
                    help="skip generation and re-rank from the cache")
    ap.add_argument("--keep_past", action="store_true",
                    help="COUNTERFACTUAL: do NOT drop past events during "
                         "generation. This is what makes PastFrac meaningful: "
                         "it shows whether the ordering actually pushes past "
                         "events down. Required for Table 6.10.")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--art-dir", dest="art_dir", default=DEFAULT_ART_DIR,
                    help="artifact directory holding the index and the aligned "
                         "metadata arrays (env: ART_DIR_WORDS)")
    args = ap.parse_args()

    ART_DIR = args.art_dir
    INDEX_PATH = os.path.join(ART_DIR, "events_cbf_faiss.index")
    EIDS_PATH = os.path.join(ART_DIR, "event_ids.npy")
    META_PATH = os.path.join(ART_DIR, "meta.json")
    START_TS_PATH = os.path.join(ART_DIR, "event_start_ts.npy")
    LAT_PATH = os.path.join(ART_DIR, "event_lat.npy")
    LNG_PATH = os.path.join(ART_DIR, "event_lng.npy")

    if args.keep_past:
        GEN_DROP_KNOWN_PAST = False
    tag = args.tag or ("keeppast" if args.keep_past else "base")

    os.makedirs(OUT_DIR, exist_ok=True)
    CACHE_BASE = CACHE_BASE + "_" + tag
    t0 = time.time()

    df = load_train(TRAIN_PATH)
    split = make_seed_split_min1(df, min_pos=1)

    users = split.users.copy()
    if args.n_users and args.n_users < len(users):
        users = np.random.default_rng(args.seed).choice(users, args.n_users, replace=False)
    users = np.sort(users.astype(int))
    groups = {int(u): group_name(split.pos_count[int(u)]) for u in users}

    print("=" * 70)
    print("SETTINGS")
    print(f"  users     : {len(users)} / {len(split.users)}   event_pool: {len(split.event_pool)}")
    print(f"  artifacts : {ART_DIR}")
    print(f"  generation: Dmax={GEN_MAX_DIST_KM}km, drop_past={GEN_DROP_KNOWN_PAST}, "
          f"all_sources={GEN_FILTER_ALL_SOURCES}")
    print(f"  location  : {USER_LOC_MODE}   ranking score: {RANK_SCORE_COL}")
    for g in GROUP_ORDER:
        print(f"  group {g}: {sum(1 for v in groups.values() if v == g)} users")
    print("=" * 70)

    # ---------- candidate generation (or cache) ----------
    cache = cache_read() if args.reuse_cache else None
    if cache is not None:
        print("\nRead from cache.")
        check_cache_covers(cache, users)
        cands = {int(u): g.drop(columns=["user"]).reset_index(drop=True)
                 for u, g in cache.groupby("user")}
        cands = {int(u): cands.get(int(u), pd.DataFrame(columns=CACHE_COLS[1:]))
                 for u in users}
        gen_secs = 0.0
    else:
        print("\nBuilding popularity and CF neighbourhoods...")
        pop_rank = build_popularity(df, split.event_pool)
        Xui, ev_ids_cf, ev_to_col = build_interaction_matrix(df, split.event_pool)
        neighbors = top_item_neighbors(Xui, topL=TOPL)

        print("Loading FAISS and the metadata arrays...")
        t_idx = time.time()
        index, full_event_ids, start_ts, lat_arr, lng_arr, cat_cols = load_faiss_and_meta()
        print(f"  catalogue: {len(full_event_ids)} events | dimensions: {len(cat_cols)} "
              f"| load: {time.time() - t_idx:.1f}s")
        # Catalogue-wide metadata coverage. This explains the low KnownGeoFrac
        # seen in the candidate lists and should match Table 3.4 and the
        # coverage report printed by build_fullcatalog_meta_arrays.py.
        geo_ok = float(np.mean(np.isfinite(np.asarray(lat_arr))))
        t_ok = float(np.mean(np.asarray(start_ts) != -1))
        print(f"  CATALOGUE COVERAGE: coordinates {geo_ok * 100:.1f}% | "
              f"start time {t_ok * 100:.1f}%")

        print("\nLoading social data...")
        friends_map, chan_events = build_social_index(
            set(int(u) for u in users), set(int(e) for e in split.event_pool),
            FRIENDS_PATH, ATTENDEES_PATH)
        cf_cache: Dict[int, List[Tuple[int, float]]] = {}
        seed_ids: Set[int] = set()
        for u in users:
            u = int(u)
            sc = cf_candidates_with_scores(u, split.train_pos, ev_ids_cf, ev_to_col, neighbors)
            cf_cache[u] = sc
            if sc:
                seed_ids.update(int(e) for e, _ in sc[:CF_SEEDS])
            else:
                seed_ids.update(split.train_pos.get(u, set()))
        seed_vecs = load_seed_vectors(seed_ids, cat_cols)

        # The whole candidate pool is mapped, not only the seeds, so that the
        # time and distance of CF, social and popularity candidates can be
        # resolved too. Mapping seeds alone would leave those sources NaN and
        # sink them in the ranking for the wrong reason (Section 4.4.1).
        needed: Set[int] = set(seed_vecs.keys())
        needed.update(int(e) for e in split.event_pool)
        for u in users:
            needed.update(split.train_pos.get(int(u), set()))
        print(f"Building the catalogue map ({len(needed)} events)...")
        eventid_to_pos = build_eventid_to_fullpos(full_event_ids, needed)
        print(f"  mapped: {len(eventid_to_pos)} / {len(needed)}")

        # ---- inferred user locations (Section 3.3.5, Table 6.16) ----
        print(f"Inferring user locations (mode={USER_LOC_MODE})...")
        locs = {int(u): infer_user_location(split.train_pos_ordered.get(int(u), []),
                                            eventid_to_pos, lat_arr, lng_arr,
                                            mode=USER_LOC_MODE) for u in users}
        loc_df = pd.DataFrame([{"user": u, "lat": l.lat, "lng": l.lng,
                                "n_known_events": l.n_known, "spread_km": l.spread_km,
                                "pos_count": split.pos_count[u]} for u, l in locs.items()])
        loc_df.to_csv(f"{LOC_BASE}_{tag}.csv", index=False)
        res = loc_df["lat"].notna()
        print(f"  location resolved: {int(res.sum())}/{len(loc_df)} ({res.mean() * 100:.1f}%)")
        # Spread is only meaningful for users with >=2 events carrying
        # coordinates. For a user with exactly one, the location IS that event,
        # so the spread is zero by definition and averaging the two groups
        # together would make the metric meaningless.
        multi = loc_df[loc_df["n_known_events"] >= 2]
        single = loc_df[loc_df["n_known_events"] == 1]
        print(f"  location reliability (users with >=2 located events: "
              f"{len(multi)}):")
        if len(multi):
            q = multi["spread_km"].quantile([0.25, 0.5, 0.75, 0.9]).to_dict()
            print(f"    spread km  median={q[0.5]:.1f}  p25={q[0.25]:.1f}  "
                  f"p75={q[0.75]:.1f}  p90={q[0.9]:.1f}")
            for thr in (10.0, 50.0):
                print(f"    share of users with spread <= {thr:.0f} km: "
                      f"{(multi['spread_km'] <= thr).mean():.3f}")
        print(f"  CIRCULARITY CAVEAT: {len(single)} users have exactly one located")
        print(f"    event; their location is inferred FROM that event, so any")
        print(f"    locality measured for them is self-confirming and is not evidence.")
        print(f"  Table 6.16 is produced by grouping {LOC_BASE}_{tag}.csv on pos_count.")

        print("\nGenerating candidates...")
        t_gen = time.time()
        cands, frames = {}, []
        for i, u in enumerate(users, 1):
            u = int(u)
            soc = social_ranked(u, split.train_pos.get(u, set()),
                                friends_map, chan_events)
            dfu = generate_candidates(u, split, cf_cache[u], pop_rank, soc, index,
                                      full_event_ids, seed_vecs, eventid_to_pos,
                                      start_ts, lat_arr, lng_arr, locs[u])
            cands[u] = dfu
            f = dfu.copy()
            f.insert(0, "user", u)
            frames.append(f)
            if i % 200 == 0:
                el = time.time() - t_gen
                print(f"  {i}/{len(users)}  ({el:.0f}s, {el / i * 1000:.1f} ms/user)")
        gen_secs = time.time() - t_gen
        cpath = cache_write(pd.concat(frames, ignore_index=True))
        print(f"  total {gen_secs:.1f}s | {gen_secs / max(len(users),1) * 1000:.1f} ms per user")
        print(f"  cache: {cpath}")

    lens = np.array([len(v) for v in cands.values()], dtype=float)
    print(f"\nCandidate list length: mean {lens.mean():.1f}, median {np.median(lens):.0f}, "
          f"empty {int((lens == 0).sum())}, full ({M}) {int((lens == M).sum())}")

    all_rows: List[dict] = []

    # ---------- Tables 6.8, 6.9 and 6.15 ----------
    base = FeasibilityConfig(tau_days=BASE_TAU, lead_min_days=LEAD_MIN_DAYS,
                             lambda_km=LAMBDA_KM, max_dist_km=BASE_DMAX,
                             w_time=W_TIME, w_geo=W_GEO, user_loc_mode=USER_LOC_MODE)
    print("\n" + "=" * 70)
    print(f"MAIN CONFIGURATION  ({base.label()})")
    print("=" * 70)
    overall, by_group = evaluate(cands, groups, base)

    print("\n--- Consistency check (sum of groups == overall) ---")
    n_bad = assert_consistency(overall, by_group)
    if n_bad == 0:
        print("    OK: all metrics reconcile.")
    else:
        print(f"    {n_bad} inconsistencies found.")

    print("\n--- Tables 6.8 and 6.9: overall composition and source shares ---")
    for k in K_LIST:
        print(f"\n  K={k}")
        for key in metric_keys(k):
            if overall.n(key) > 0:
                print(f"    {key:<28} {overall.mean(key):>10.4f}  (n={overall.n(key)})")
    all_rows += acc_to_rows(overall, "base", {"group": "ALL"})

    print("\n--- Table 6.15: cold-start groups ---")
    for g in GROUP_ORDER:
        acc = by_group[g]
        print(f"\n  {g}  ({sum(1 for v in groups.values() if v == g)} users)")
        for k in K_LIST:
            parts = [f"{m}@{k}={acc.mean(f'{m}@{k}'):.4f}"
                     for m in ("EligibleStrict", "ListCoverage", "AvgUtilityGeo")
                     if acc.n(f"{m}@{k}") > 0]
            if parts:
                print(f"    K={k:<5} " + "  ".join(parts))
        all_rows += acc_to_rows(acc, "base", {"group": g})

    # ---------- Table 6.10: flat against tiered ----------
    print("\n" + "=" * 70)
    print("Table 6.10 -- RANKING VARIANT: flat (util_geo only) against tiered")
    print("Under a flat ordering, past events and future events of unknown")
    print("location both score exactly zero, so their relative order falls to")
    print("whatever tie-breaking the sort applies.")
    if GEN_DROP_KNOWN_PAST:
        print("NOTE: this run DROPPED past events during generation, so PastFrac")
        print("      is near zero by construction. Table 6.10 requires --keep_past.")
    print("=" * 70)
    flat, _ = evaluate(cands, groups, base, use_tiers=False)
    cmp_keys = ["PastFrac", "EligibleStrict", "FutureStrict", "KnownGeoFrac",
                "MedianTimeDaysRaw", "AvgUtilityGeo"]
    print(f"\n  {'metric':<26}{'flat':>12}{'tiered':>12}{'diff':>12}")
    for k in (10, 20):
        print(f"  --- K={k} ---")
        for m in cmp_keys:
            key = f"{m}@{k}"
            if flat.n(key) and overall.n(key):
                a, b = flat.mean(key), overall.mean(key)
                print(f"  {key:<26}{a:>12.4f}{b:>12.4f}{b - a:>+12.4f}")
    all_rows += acc_to_rows(flat, "flat_ranking", {"group": "ALL"})

    # ---------- Table 6.14: sensitivity ----------
    print("\n" + "=" * 70)
    print("Table 6.14 -- SENSITIVITY  (same candidate pool, re-ranking only)")
    print("NOTE: AvgUtility is NOT comparable across configurations; changing")
    print("      tau or Dmax changes the DEFINITION of the metric. The measures")
    print("      whose definition stays fixed are the raw median time and")
    print("      distance and the Within-r shares.")
    print("=" * 70)
    for tau in TAU_GRID:
        for dmax in DMAX_GRID:
            cfg = FeasibilityConfig(tau_days=tau, lead_min_days=LEAD_MIN_DAYS,
                                    lambda_km=LAMBDA_KM, max_dist_km=dmax,
                                    w_time=W_TIME, w_geo=W_GEO,
                                    user_loc_mode=USER_LOC_MODE)
            acc, _ = evaluate(cands, groups, cfg)
            print(f"\n  tau={tau:g}  Dmax={dmax:g}")
            for k in (10, 20):
                bits = []
                for m in ("MedianTimeDaysRaw", "MedianDistanceKmRaw",
                          "Within10km", "EligibleStrict"):
                    key = f"{m}@{k}"
                    if acc.n(key) > 0:
                        bits.append(f"{m}@{k}={acc.mean(key):.4f}")
                print("    " + "  ".join(bits))
            all_rows += acc_to_rows(acc, f"tau={tau:g},Dmax={dmax:g}",
                                    {"group": "ALL", "tau": tau, "dmax": dmax})

    out_csv = os.path.join(OUT_DIR, f"ranking_results_{tag}.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nAll results: {out_csv}")
    print(f"User locations: {LOC_BASE}_{tag}.csv")
    print(f"Total time: {time.time() - t0:.1f}s (generation {gen_secs:.1f}s)")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
