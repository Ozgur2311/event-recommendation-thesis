#!/usr/bin/env python3
"""
run_relevance_experiments.py
============================
Experiment 5: does feasibility-aware ranking still produce RELEVANT
recommendations, or does it buy attendability by discarding what the user
would actually have chosen?

Produces:

  Table 6.11   Ranking variants at K=10, relevance and feasibility metrics
  Table 6.12   The same at K=20
  Table 6.13   Paired differences against the feasibility-only ordering at
               K=10 (the --ref_variant default)

All three are read from the FIRST printed subset, "all test users" (428 of
them). The second subset, restricted to users whose target is in the pool, is
a diagnostic and is not reported as a table.

The six ranking variants
------------------------
  0. prior               candidate generation order, no ranking -- the baseline
  1. relevance           relevance only; feasibility never consulted
  2. relevance_filtered  eligible candidates first, ordered by relevance
  3. feasibility         feasibility only (the tiered pipeline)
  4. combined            tier primary, relevance secondary WITHIN a tier
  5. learned_all         one model over relevance and feasibility features

Every variant reports BOTH relevance and independent feasibility metrics, so
the trade-off between the two objectives is visible rather than asserted.

Correspondence with the thesis
------------------------------
  Section 5.1.3   chronological hold-out        make_chrono_split()
  Section 5.6     experiment design
  Section 5.6.4   relevance model and features  add_features(), main()
  Section 5.5.1   paired bootstrap              paired_bootstrap()
  Section 4.4     feasibility components        feasibility_common

Protocol
--------
Chronological hold-out: the user's LAST positive interaction is the target and
ref_ts is the timestamp of the one before it, so the evaluation instant sits
immediately before the target interaction happened. Selecting a random
positive instead would leave interactions that occurred after the target in
the training history (Section 5.1.3).

Popularity counts and the item-item co-occurrence matrix are built only after
the held-out pairs are removed, so a target never inflates its own popularity
or its own neighbourhood.

The relevance model is fitted on one half of the users and evaluated on the
other half, split at the user level. A candidate-level split would let the
same user appear on both sides.

Reproducibility
---------------
Randomness enters at exactly three points and all three take args.seed: the
partition of users into model-fitting and evaluation halves, the bootstrap
resampling indices, and the construction of the random forest. This is the
claim made in Section 5.1.6, and it is the reason the seed is threaded
explicitly rather than left to a global.

Generation settings differ from the ranking experiment
------------------------------------------------------
GEN_DROP_KNOWN_PAST is False here. The target is the user's last positive
interaction, but the EVENT it refers to may start before ref_ts: 28.6% of the
prior pool is in the past (Table 6.11, Future = 0.7143). Dropping past events
during generation would therefore remove some targets from the pool and make
the relevance metrics meaningless. run_ranking_experiments.py drops them by
default because it measures composition, not retrieval, and offers
--keep_past for the counterfactual.

Feature treatment
-----------------
A missing time_delta_days is NEVER filled with 0.0. Doing so encodes "no
metadata" as "starts right now", which is the single best attainable temporal
value. Missing values are instead carried as an explicit indicator plus a
neutral sentinel outside the valid range (Section 5.6.4).

HitRate is named as such deliberately: one target per user means it is not a
general recall measure, and MAP reduces to the reciprocal rank of that target.

Usage
-----
    python run_relevance_experiments.py --n_users 300     # quick trial
    python run_relevance_experiments.py                   # full run
    python run_relevance_experiments.py --reuse_cache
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

from social_common import (
    build_social_index, self_presence_report, social_ranked)

from feasibility_common import (
    FeasibilityConfig, haversine_km, infer_user_location, score_candidates,
)

# =========================================================
# CONFIG  (defaults reproduce Table 4.4)
# =========================================================
M = 1000
K_LIST = [10, 20, 200]           # 10 and 20 are Tables 6.11 and 6.12
MIN_POS = 2                      # a hold-out needs at least two positives

TOPL = 200
CF_SEEDS = 30
FAISS_TOPK_PER_SEED = 800
FAISS_HARD_CAP = 50000
CBF_CAP = 100                    # Experiment 1: uncapped expansion absorbs the budget

GEN_MAX_DIST_KM = 100.0
GEN_DROP_KNOWN_PAST = False      # see the module docstring: dropping past events
                                 # would remove targets from the pool
USER_LOC_MODE = "median"

BASE_TAU = 30.0
BASE_DMAX = 50.0
LEAD_MIN_DAYS = 0.5
LAMBDA_KM = 25.0
W_TIME, W_GEO = 0.6, 0.4

MODEL_TRAIN_FRAC = 0.5           # half the users fit the model, half evaluate it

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
CACHE_BASE = os.path.join(OUT_DIR, "relevance_cache")

RELEVANCE_FEATURES = ["cf_score", "faiss_sim", "pop_score", "social_score",
                      "src_cf", "src_social", "src_expand", "src_pop"]
FEASIBILITY_FEATURES = ["time_delta_days_f", "geo_dist_km_f",
                        "known_time_f", "known_geo_f", "is_future_f", "is_near_f"]


# =========================================================
# Helpers
# =========================================================
def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def to_unix_seconds(series: pd.Series) -> pd.Series:
    """Resolution-independent parse to Unix seconds; see the note in
    run_ranking_experiments.py for why the int64 view is avoided."""
    ts = pd.to_datetime(series, errors="coerce", utc=True)
    if ts.notna().mean() > 0.5:
        naive = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        secs = naive.to_numpy(dtype="datetime64[s]").astype("int64")
        secs = np.where(naive.isna().to_numpy(), 0, secs)
        return pd.Series(secs, index=series.index, dtype="int64")
    return pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")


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
    this check the absent users would silently drop out of the population and
    every reported figure would describe a different, smaller sample."""
    cached = set(cache["user"].astype(int).tolist())
    missing = [int(u) for u in users if int(u) not in cached]
    if missing:
        raise SystemExit(
            f"The cache at {CACHE_BASE}.csv.gz covers {len(cached)} users but "
            f"this run needs {len(users)}; {len(missing)} are absent "
            f"(for example {missing[:5]}).\n"
            "It was most likely written by a --n_users trial. Rerun without "
            "--reuse_cache, or delete the cache file.")


@dataclass
class ChronoSplit:
    train_pos: Dict[int, Set[int]]
    train_pos_ordered: Dict[int, List[int]]
    held: Dict[int, int]              # user -> held-out event
    users: np.ndarray
    event_pool: np.ndarray
    ref_ts: Dict[int, int]
    pos_count: Dict[int, int]         # number of TRAINING positives


def make_chrono_split(df: pd.DataFrame, min_pos: int = MIN_POS) -> ChronoSplit:
    """
    Chronological hold-out: each user's LAST positive interaction is removed
    and becomes the target. ref_ts is the timestamp of the last REMAINING
    training interaction, so the evaluation instant is immediately before the
    target interaction occurred.
    """
    pos = df[df["interested"] == 1][["user", "event", "timestamp"]].copy()
    pos["ts_unix"] = to_unix_seconds(pos["timestamp"])

    cnt = pos.groupby("user")["event"].nunique()
    users = cnt[cnt >= min_pos].index.to_numpy(dtype=int)
    pos = pos[pos["user"].isin(users)].copy()

    train_pos, train_ord, held, ref_ts, pos_count = {}, {}, {}, {}, {}
    for u, g in pos.groupby("user"):
        g = g.drop_duplicates(subset=["event"]).sort_values("ts_unix")
        evs = [int(e) for e in g["event"].to_numpy()]
        h = evs[-1]                       # the last interaction is held out
        tr = evs[:-1]
        u = int(u)
        held[u] = h
        train_pos[u] = set(tr)
        train_ord[u] = tr
        ref_ts[u] = int(g["ts_unix"].iloc[-2])
        pos_count[u] = len(tr)

    return ChronoSplit(train_pos, train_ord, held, users,
                       df["event"].unique().astype(int), ref_ts, pos_count)


def build_popularity(df: pd.DataFrame, split: ChronoSplit) -> Dict[int, float]:
    """
    Popularity counted from the training positives ONLY; held-out pairs are
    removed first, otherwise a target would raise its own popularity and be
    retrieved partly because it was the answer.

    Returns scores normalised to the most popular event, because popularity
    enters the relevance model as a feature rather than only as an ordering.
    """
    pos = df[df["interested"] == 1][["user", "event"]].copy()
    pos["user"] = pos["user"].astype(int)
    pos["event"] = pos["event"].astype(int)
    held_pairs = {(u, e) for u, e in split.held.items()}
    mask = [(u, e) not in held_pairs for u, e in zip(pos["user"], pos["event"])]
    pos = pos[mask]

    cnt = pos["event"].value_counts()
    cnt = cnt[cnt.index.isin(split.event_pool)]
    if len(cnt) == 0:
        return {}
    mx = float(cnt.iloc[0])
    return {int(e): float(c) / mx for e, c in cnt.items()}


def build_interaction_matrix_no_leakage(df: pd.DataFrame, split: ChronoSplit):
    """Binary user-item matrix with the held-out pairs removed, so a target
    never contributes to the neighbourhood used to retrieve it."""
    pos = df[df["interested"] == 1][["user", "event"]].copy()
    pos["user"] = pos["user"].astype(int)
    pos["event"] = pos["event"].astype(int)
    held_pairs = {(u, e) for u, e in split.held.items()}
    mask = [(u, e) not in held_pairs for u, e in zip(pos["user"], pos["event"])]
    pos = pos[mask]

    user_ids = pos["user"].unique().astype(int)
    event_ids = split.event_pool.astype(int)
    u2r = {int(u): i for i, u in enumerate(user_ids)}
    e2c = {int(e): j for j, e in enumerate(event_ids)}
    rows = pos["user"].map(u2r).to_numpy(dtype=np.int32)
    cols = pos["event"].map(e2c).to_numpy(dtype=np.int32)
    X = sparse.csr_matrix((np.ones(len(pos), dtype=np.float32), (rows, cols)),
                          shape=(len(user_ids), len(event_ids)), dtype=np.float32)
    X.sum_duplicates()
    X.data[:] = 1.0
    return X, event_ids, e2c


def top_item_neighbors(X: sparse.csr_matrix, topL: int = 200):
    """Cosine item-item neighbourhoods truncated to the top L, self excluded."""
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
        m = js != i
        js, sims = js[m], sims[m]
        if js.size == 0:
            continue
        if js.size > topL:
            idx = np.argpartition(-sims, topL - 1)[:topL]
            js, sims = js[idx], sims[idx]
        order = np.argsort(-sims)
        neighbors[i] = [(int(js[k]), float(sims[k])) for k in order]
    return neighbors


def cf_candidates_with_scores(user, train_pos, event_ids, e2c, neighbors):
    """CF candidates with scores normalised to the user's own best candidate,
    so that cf_score is comparable across users as a model feature."""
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
    if not scores:
        return []
    items = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    mx = items[0][1] if items[0][1] > 0 else 1.0
    return [(int(e), float(s) / mx) for e, s in items]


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
    return (index, full_event_ids,
            np.memmap(START_TS_PATH, dtype="int64", mode="r", shape=(n,)),
            np.memmap(LAT_PATH, dtype="float32", mode="r", shape=(n,)),
            np.memmap(LNG_PATH, dtype="float32", mode="r", shape=(n,)),
            cat_cols)


def load_seed_vectors(seed_ids: Set[int], cat_cols: List[str]) -> Dict[int, np.ndarray]:
    ev = pd.read_csv(EVENTS_PATH, compression="gzip", usecols=["event_id"] + cat_cols)
    ev = ev[ev["event_id"].isin(seed_ids)].set_index("event_id")
    X = l2_normalize_rows(ev[cat_cols].fillna(0).to_numpy(dtype=np.float32))
    return {int(e): X[i] for i, e in enumerate(ev.index.to_numpy(dtype=int))}


def build_eventid_to_fullpos(full_event_ids: np.ndarray, needed: Set[int]) -> Dict[int, int]:
    """Maps event id -> row position in the catalogue arrays."""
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


def event_time_geo(eid, ref_ts, ulat, ulng, e2p, start_ts, lat_arr, lng_arr):
    """Same contract as feasibility_common.event_time_geo: signed, unclipped
    days and a distance in km, NaN where unresolvable."""
    p = e2p.get(int(eid))
    if p is None:
        return float("nan"), float("nan")
    st = int(start_ts[p])
    tdd = (st - ref_ts) / 86400.0 if (st != -1 and ref_ts > 0) else float("nan")
    la, lo = float(lat_arr[p]), float(lng_arr[p])
    dist = (haversine_km(ulat, ulng, la, lo)
            if np.isfinite(ulat) and np.isfinite(ulng) and np.isfinite(la) else float("nan"))
    return tdd, dist


# =========================================================
# Candidate generation and features
# =========================================================
def candidates_for_user(u, split, cf_scored, pop_map, pop_rank, soc_list, index,
                        full_event_ids, seed_vecs, e2p, start_ts, lat_arr, lng_arr,
                        user_loc) -> pd.DataFrame:
    """Builds the candidate pool for one user, carrying the RAW time and
    distance fields plus the per-source relevance features the model consumes.

    Only the distance bound is applied at generation. Past events are retained
    (GEN_DROP_KNOWN_PAST is False) because the target may itself be a past
    event; see the module docstring.
    """
    seen = split.train_pos.get(u, set())
    ref_ts = int(split.ref_ts.get(u, 0))
    ulat, ulng = user_loc.lat, user_loc.lng

    used: Set[int] = set()
    rows: List[dict] = []

    # Social candidates arrive ordered but unscored, so position is turned into
    # a score in [0, 1] to give the model a usable feature.
    soc_score = {int(e): 1.0 - i / max(len(soc_list), 1)
                 for i, e in enumerate(soc_list)}

    def add(eid, src, cf_s, fs, tdd, dist):
        rows.append({"event": int(eid), "src": src,
                     "cf_score": cf_s, "faiss_sim": fs,
                     "pop_score": pop_map.get(int(eid), 0.0),
                     "social_score": soc_score.get(int(eid), 0.0),
                     "time_delta_days": tdd, "geo_dist_km": dist})
        used.add(int(eid))

    for eid, cf_s in cf_scored:
        if len(used) >= M:
            break
        if eid in seen or eid in used:
            continue
        tdd, dist = event_time_geo(eid, ref_ts, ulat, ulng, e2p, start_ts, lat_arr, lng_arr)
        if np.isfinite(dist) and dist > GEN_MAX_DIST_KM:
            continue
        add(eid, "cf", cf_s, np.nan, tdd, dist)

    for eid in soc_list:
        if len(used) >= M:
            break
        if eid in seen or eid in used:
            continue
        tdd, dist = event_time_geo(eid, ref_ts, ulat, ulng, e2p, start_ts, lat_arr, lng_arr)
        if np.isfinite(dist) and dist > GEN_MAX_DIST_KM:
            continue
        add(eid, "social", np.nan, np.nan, tdd, dist)

    if len(used) < M:
        seeds = [e for e, _ in cf_scored[:CF_SEEDS]] if cf_scored \
            else split.train_pos_ordered.get(u, [])[:CF_SEEDS]
        seeds = [e for e in seeds if e in seed_vecs]
        best: Dict[int, Tuple[float, int]] = {}
        budget = 0
        for s_e in seeds:
            sims, idxs = index.search(seed_vecs[s_e].reshape(1, -1), FAISS_TOPK_PER_SEED)
            for p, sim in zip(idxs[0], sims[0]):
                if p < 0:
                    continue
                p = int(p)
                eid = int(full_event_ids[p])
                if eid in seen or eid in used:
                    continue
                la = float(lat_arr[p])
                dist = (haversine_km(ulat, ulng, la, float(lng_arr[p]))
                        if np.isfinite(ulat) and np.isfinite(la) else np.nan)
                if np.isfinite(dist) and dist > GEN_MAX_DIST_KM:
                    continue
                # merge by MAXIMUM similarity across seeds
                prev = best.get(eid)
                if prev is None or sim > prev[0]:
                    best[eid] = (float(sim), p)
                budget += 1
                if budget >= FAISS_HARD_CAP:
                    break
            if budget >= FAISS_HARD_CAP:
                break
        taken = 0
        for eid, (sim, p) in sorted(best.items(), key=lambda x: (-x[1][0], x[0])):
            if len(used) >= M or taken >= CBF_CAP:
                break
            taken += 1
            st = int(start_ts[p])
            tdd = (st - ref_ts) / 86400.0 if (st != -1 and ref_ts > 0) else np.nan
            la = float(lat_arr[p])
            dist = (haversine_km(ulat, ulng, la, float(lng_arr[p]))
                    if np.isfinite(ulat) and np.isfinite(la) else np.nan)
            add(eid, "expand", np.nan, sim, tdd, dist)

    if len(used) < M:
        for eid in pop_rank:
            if len(used) >= M:
                break
            if eid in seen or eid in used:
                continue
            tdd, dist = event_time_geo(eid, ref_ts, ulat, ulng, e2p, start_ts, lat_arr, lng_arr)
            if np.isfinite(dist) and dist > GEN_MAX_DIST_KM:
                continue
            add(eid, "pop", np.nan, np.nan, tdd, dist)

    cols = ["event", "src", "cf_score", "faiss_sim", "pop_score", "social_score",
            "time_delta_days", "geo_dist_km"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def add_features(dfu: pd.DataFrame, cfg: FeasibilityConfig) -> pd.DataFrame:
    """Model features (Section 5.6.4).

    time_delta_days is NEVER filled with 0.0. Zero means "starts right now",
    the best attainable temporal value, so imputing it would tell the model
    that an event with no metadata is maximally timely. Missingness is carried
    explicitly instead: a known_* indicator plus a sentinel outside the valid
    range (-999 days, -1 km), which a tree-based model can split on without
    being misled about magnitude.
    """
    out = dfu.copy()
    comp = score_candidates(out["time_delta_days"].to_numpy(dtype=float),
                            out["geo_dist_km"].to_numpy(dtype=float), cfg)
    for k, v in comp.items():
        out[k] = v

    out["cf_score"] = out["cf_score"].fillna(0.0)
    out["faiss_sim"] = out["faiss_sim"].fillna(0.0)
    out["pop_score"] = out["pop_score"].fillna(0.0)
    out["social_score"] = out.get("social_score", pd.Series(0.0, index=out.index)).fillna(0.0)
    for s in ("cf", "social", "expand", "pop"):
        out[f"src_{s}"] = (out["src"] == s).astype(float)

    t = out["time_delta_days"].to_numpy(dtype=float)
    d = out["geo_dist_km"].to_numpy(dtype=float)
    out["known_time_f"] = np.isfinite(t).astype(float)
    out["known_geo_f"] = np.isfinite(d).astype(float)
    out["time_delta_days_f"] = np.where(np.isfinite(t), t, -999.0)
    out["geo_dist_km_f"] = np.where(np.isfinite(d), d, -1.0)
    out["is_future_f"] = out["is_future"].astype(float)
    out["is_near_f"] = out["is_near"].astype(float)
    return out


# =========================================================
# Ranking variants
# =========================================================
def rank_variant(dfu: pd.DataFrame, name: str) -> pd.DataFrame:
    """Returns a copy ordered according to one variant. mergesort is used
    throughout because it is stable, so candidates tied on the sort key keep
    their generation order rather than being permuted arbitrarily.

    relevance_filtered APPENDS the ineligible remainder rather than discarding
    it, so the list length is unchanged and the variant stays comparable with
    the others at every K. When at least K eligible candidates exist it
    behaves exactly like a hard filter.
    """
    d = dfu
    if name == "prior":
        return d.reset_index(drop=True)                       # generation order
    if name == "relevance":
        return d.sort_values("rel_score", ascending=False, kind="mergesort").reset_index(drop=True)
    if name == "relevance_filtered":
        elig = d[d["is_eligible"]].sort_values("rel_score", ascending=False, kind="mergesort")
        rest = d[~d["is_eligible"]].sort_values("rel_score", ascending=False, kind="mergesort")
        return pd.concat([elig, rest], ignore_index=True)
    if name == "feasibility":
        return d.sort_values(["tier", "tier_score"], ascending=[False, False],
                             kind="mergesort").reset_index(drop=True)
    if name == "combined":
        return d.sort_values(["tier", "rel_score"], ascending=[False, False],
                             kind="mergesort").reset_index(drop=True)
    if name == "learned_all":
        return d.sort_values("all_score", ascending=False, kind="mergesort").reset_index(drop=True)
    raise ValueError(name)


VARIANTS = ["prior", "relevance", "relevance_filtered",
            "feasibility", "combined", "learned_all"]


def variant_metrics(ranked: pd.DataFrame, k: int) -> Dict[str, float]:
    """Relevance and feasibility metrics for one user's ranked list.

    There is one relevant item, so MAP is its reciprocal rank and NDCG uses
    binary gain. The feasibility metrics use the strict denominator k, which
    keeps variants comparable when a list is shorter than k.
    """
    top = ranked.head(k)
    n = len(top)
    slots = float(k)
    lab = top["label"].to_numpy(dtype=int) if n else np.zeros(0, int)
    hit_pos = np.where(lab == 1)[0]

    out = {
        "HitRate": 1.0 if len(hit_pos) else 0.0,
        "MAP": 1.0 / (hit_pos[0] + 1) if len(hit_pos) else 0.0,
        "NDCG": 1.0 / np.log2(hit_pos[0] + 2) if len(hit_pos) else 0.0,
    }
    elig = top["is_eligible"].to_numpy(dtype=bool) if n else np.zeros(0, bool)
    fut = top["is_future"].to_numpy(dtype=bool) if n else np.zeros(0, bool)
    t_raw = top["time_delta_days"].to_numpy(dtype=float) if n else np.zeros(0)
    d_raw = top["geo_dist_km"].to_numpy(dtype=float) if n else np.zeros(0)
    fin_t, fin_d = np.isfinite(t_raw), np.isfinite(d_raw)

    out["EligibleStrict"] = float(np.sum(elig)) / slots
    out["FutureStrict"] = float(np.sum(fut)) / slots
    out["PastFrac"] = float(np.mean(t_raw[fin_t] < 0)) if np.any(fin_t) else float("nan")
    out["MedianTimeDaysRaw"] = float(np.median(t_raw[fin_t])) if np.any(fin_t) else float("nan")
    out["MedianDistanceKmRaw"] = float(np.median(d_raw[fin_d])) if np.any(fin_d) else float("nan")
    return out


# =========================================================
# Confidence intervals -- user-level PAIRED bootstrap
# =========================================================
def paired_bootstrap(per_user: Dict[str, np.ndarray], B: int, seed: int
                     ) -> Tuple[Dict[str, Tuple[float, float, float]], np.ndarray]:
    """
    per_user: variant -> per-user metric values, in the SAME user order.

    The same resampling indices are applied to every variant (paired). The
    variants run on the same users and the same candidate pool, so unpaired
    intervals would attribute between-user variance to the difference between
    variants and make it look wider than it is (Section 5.5.1).
    """
    names = list(per_user)
    n = len(per_user[names[0]]) if names else 0
    if n == 0 or B <= 0:
        return ({v: (float(np.nanmean(a)) if len(a) else float("nan"),
                     float("nan"), float("nan")) for v, a in per_user.items()},
                np.zeros((0, 0), dtype=int))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    out = {}
    for v, a in per_user.items():
        with np.errstate(invalid="ignore"):
            boots = np.nanmean(a[idx], axis=1)
        out[v] = (float(np.nanmean(a)),
                  float(np.nanpercentile(boots, 2.5)),
                  float(np.nanpercentile(boots, 97.5)))
    return out, idx


def paired_diff(a: np.ndarray, b: np.ndarray, idx: np.ndarray
                ) -> Tuple[float, float, float, float]:
    """(mean, lo, hi, P(difference > 0)) for a - b, resampled on the SAME
    indices used for the intervals."""
    d = a - b
    if idx.size == 0:
        return float(np.nanmean(d)), float("nan"), float("nan"), float("nan")
    with np.errstate(invalid="ignore"):
        boots = np.nanmean(d[idx], axis=1)
    return (float(np.nanmean(d)),
            float(np.nanpercentile(boots, 2.5)),
            float(np.nanpercentile(boots, 97.5)),
            float(np.mean(boots > 0)))


# =========================================================
# main
# =========================================================
def main() -> int:
    global ART_DIR, INDEX_PATH, EIDS_PATH, META_PATH
    global START_TS_PATH, LAT_PATH, LNG_PATH

    ap = argparse.ArgumentParser(description="Experiment 5: relevance against feasibility.")
    ap.add_argument("--n_users", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13,
                    help="seeds the user split, the bootstrap and the random forest")
    ap.add_argument("--reuse_cache", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="bootstrap resamples (0 = skip confidence intervals)")
    ap.add_argument("--ref_variant", default="feasibility",
                    help="reference variant for the paired comparison (Table 6.13)")
    ap.add_argument("--no_model", action="store_true",
                    help="use the heuristic relevance score instead of the learned model")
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

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    cfg = FeasibilityConfig(tau_days=BASE_TAU, lead_min_days=LEAD_MIN_DAYS,
                            lambda_km=LAMBDA_KM, max_dist_km=BASE_DMAX,
                            w_time=W_TIME, w_geo=W_GEO, user_loc_mode=USER_LOC_MODE)

    df = pd.read_csv(require_data_file(TRAIN_PATH, "train.csv"))
    df["user"] = df["user"].astype(int)
    df["event"] = df["event"].astype(int)
    split = make_chrono_split(df, MIN_POS)

    users = split.users.copy()
    if args.n_users and args.n_users < len(users):
        users = np.random.default_rng(args.seed).choice(users, args.n_users, replace=False)
    users = np.sort(users.astype(int))

    print("=" * 74)
    print("RELEVANCE EVALUATION -- chronological hold-out")
    print(f"  users     : {len(users)} / {len(split.users)} (min_pos>={MIN_POS})")
    print(f"  held out  : each user's LAST positive interaction")
    print(f"  artifacts : {ART_DIR}")
    print(f"  generation: Dmax={GEN_MAX_DIST_KM}km, drop_past={GEN_DROP_KNOWN_PAST}")
    print("=" * 74)

    cache_path = CACHE_BASE + ".csv.gz"
    if args.reuse_cache and os.path.exists(cache_path):
        print("\nRead from cache.")
        cache = pd.read_csv(cache_path)
        check_cache_covers(cache, users)
        cands = {int(u): g.drop(columns=["user"]).reset_index(drop=True)
                 for u, g in cache.groupby("user")}
        cands = {int(u): cands.get(int(u), pd.DataFrame()) for u in users}
    else:
        print("\nBuilding popularity and CF (held-out pairs removed)...")
        pop_map = build_popularity(df, split)
        pop_rank = [e for e, _ in sorted(pop_map.items(), key=lambda x: -x[1])]
        Xui, ev_ids_cf, e2c = build_interaction_matrix_no_leakage(df, split)
        neighbors = top_item_neighbors(Xui, TOPL)

        print("Loading FAISS...")
        index, full_event_ids, start_ts, lat_arr, lng_arr, cat_cols = load_faiss_and_meta()
        print(f"  catalogue: {len(full_event_ids)} | dimensions: {len(cat_cols)}")

        print("\nLoading social data...")
        friends_map, chan_events = build_social_index(
            set(int(u) for u in users), set(int(e) for e in split.event_pool),
            FRIENDS_PATH, ATTENDEES_PATH)
        self_presence_report(users, split.held, chan_events)

        cf_cache, seed_ids = {}, set()
        for u in users:
            u = int(u)
            sc = cf_candidates_with_scores(u, split.train_pos, ev_ids_cf, e2c, neighbors)
            cf_cache[u] = sc
            # Seeds come from the CF candidates; a user with none falls back
            # to their own history (Algorithm 4.1).
            if sc:
                seed_ids.update(int(e) for e, _ in sc[:CF_SEEDS])
            else:
                seed_ids.update(split.train_pos.get(u, set()))
        seed_vecs = load_seed_vectors(seed_ids, cat_cols)

        # The whole pool is mapped, plus each user's history and target, so
        # that time and distance resolve for every source rather than only for
        # content-expansion candidates (Section 4.4.1).
        needed = set(seed_vecs.keys()) | {int(e) for e in split.event_pool}
        for u in users:
            needed |= split.train_pos.get(int(u), set())
            needed.add(int(split.held[int(u)]))
        e2p = build_eventid_to_fullpos(full_event_ids, needed)

        locs = {int(u): infer_user_location(split.train_pos_ordered.get(int(u), []),
                                            e2p, lat_arr, lng_arr, USER_LOC_MODE)
                for u in users}
        n_loc = sum(1 for l in locs.values() if np.isfinite(l.lat))
        print(f"Location resolved: {n_loc}/{len(users)} ({n_loc / len(users) * 100:.1f}%)")

        print("Generating candidates...")
        t_gen = time.time()
        cands, frames = {}, []
        for i, u in enumerate(users, 1):
            u = int(u)
            soc = social_ranked(u, split.train_pos.get(u, set()), friends_map, chan_events)
            dfu = candidates_for_user(u, split, cf_cache[u], pop_map, pop_rank, soc,
                                      index, full_event_ids, seed_vecs, e2p, start_ts,
                                      lat_arr, lng_arr, locs[u])
            cands[u] = dfu
            f = dfu.copy()
            f.insert(0, "user", u)
            frames.append(f)
            if i % 200 == 0:
                el = time.time() - t_gen
                print(f"  {i}/{len(users)}  ({el:.0f}s, {el / i * 1000:.0f} ms/user)")
        pd.concat(frames, ignore_index=True).to_csv(cache_path, index=False,
                                                    compression="gzip")
        print(f"  total {time.time() - t_gen:.1f}s | cache: {cache_path}")

    # ---------- labels and features ----------
    prepared, in_pool = {}, {}
    for u in users:
        u = int(u)
        dfu = cands.get(u)
        if dfu is None or len(dfu) == 0:
            in_pool[u] = False
            continue
        dfu = add_features(dfu, cfg)
        dfu["label"] = (dfu["event"].astype(int) == int(split.held[u])).astype(int)
        in_pool[u] = bool(dfu["label"].sum() > 0)
        prepared[u] = dfu

    pool_users = [u for u in prepared if in_pool[u]]
    print(f"\nTARGET PRESENT IN THE POOL: {len(pool_users)}/{len(users)} "
          f"({len(pool_users) / max(len(users), 1) * 100:.1f}%)")
    if pool_users:
        tgt = pd.DataFrame([prepared[u][prepared[u]["label"] == 1].iloc[0] for u in pool_users])
        print(f"  users whose target is ELIGIBLE: {int(tgt['is_eligible'].sum())}"
              f"/{len(tgt)} ({tgt['is_eligible'].mean() * 100:.1f}%)")
        print(f"  target in the future: {tgt['is_future'].mean() * 100:.1f}% | "
              f"has coordinates: {np.isfinite(tgt['geo_dist_km']).mean() * 100:.1f}%")
        print("  NOTE: where the target is NOT eligible, a hard feasibility filter")
        print("        lowers relevance STRUCTURALLY. This bounds what any")
        print("        feasibility-filtering variant can achieve and is the source")
        print("        of the trade-off reported below.")

    # ---------- relevance score ----------
    # Randomness point 1 of 3: the user-level split into model-fitting and
    # evaluation halves.
    rng = np.random.default_rng(args.seed)
    shuffled = rng.permutation(list(prepared.keys()))
    n_tr = int(len(shuffled) * MODEL_TRAIN_FRAC)
    train_users, test_users = set(shuffled[:n_tr].tolist()), list(shuffled[n_tr:])
    print(f"\nModel: fitted on {len(train_users)} users, evaluated on {len(test_users)}")

    def heuristic(d):
        """Fallback used when sklearn is unavailable or positives are too few.
        Fixed weights, not fitted; reported only as a degradation path."""
        return (0.4 * d["cf_score"] + 0.3 * d["social_score"]
                + 0.2 * d["faiss_sim"] + 0.1 * d["pop_score"]).to_numpy()

    used_model = False
    if not args.no_model:
        try:
            from sklearn.ensemble import RandomForestClassifier
            tr = pd.concat([prepared[u] for u in train_users if in_pool[u]], ignore_index=True)
            if tr["label"].sum() >= 20:
                # Two models over the SAME fitting users: rel_score sees only
                # relevance features, all_score also sees feasibility features.
                # The difference between them is what isolates the contribution
                # of feasibility information to the learned ranker.
                # Randomness point 3 of 3: random_state=args.seed.
                for feats, col in ((RELEVANCE_FEATURES, "rel_score"),
                                   (RELEVANCE_FEATURES + FEASIBILITY_FEATURES, "all_score")):
                    m = RandomForestClassifier(n_estimators=120, max_depth=12,
                                               min_samples_leaf=20, n_jobs=-1,
                                               class_weight="balanced_subsample",
                                               random_state=args.seed)
                    m.fit(tr[feats].to_numpy(dtype=float), tr["label"].to_numpy(dtype=int))
                    for u in prepared:
                        prepared[u][col] = m.predict_proba(
                            prepared[u][feats].to_numpy(dtype=float))[:, 1]
                    print(f"  {col}: RandomForest fitted ({len(feats)} features)")
                used_model = True
            else:
                print("  too few positive examples -- falling back to the heuristic")
        except ImportError:
            print("  sklearn not available -- falling back to the heuristic")

    if not used_model:
        for u in prepared:
            prepared[u]["rel_score"] = heuristic(prepared[u])
            prepared[u]["all_score"] = prepared[u]["rel_score"]

    # ---------- evaluation ----------
    print("\n" + "=" * 74)
    print("RANKING VARIANTS  (evaluation users only)")
    print("Tables 6.11 (K=10), 6.12 (K=20) and 6.13 are read from the FIRST")
    print("subset below, 'all evaluation users'.")
    print("=" * 74)

    rows = []
    for subset_name, subset in (("all evaluation users", test_users),
                                ("target in pool", [u for u in test_users if in_pool[u]])):
        if not subset:
            continue
        print(f"\n### {subset_name}  (n={len(subset)}) ###")
        for k in K_LIST:
            print(f"\n  K={k}")
            print(f"  {'variant':<20}{'HitRate':>9}{'MAP':>8}{'NDCG':>8}"
                  f"{'Eligible':>10}{'Future':>8}{'MedDays':>9}{'MedKm':>8}")
            # Per-user values are retained because the bootstrap must be PAIRED.
            per_user: Dict[str, Dict[str, np.ndarray]] = {}
            for v in VARIANTS:
                cols: DefaultDict[str, List[float]] = defaultdict(list)
                for u in subset:
                    mm = variant_metrics(rank_variant(prepared[u], v), k)
                    for kk, vv in mm.items():
                        cols[kk].append(vv)
                per_user[v] = {kk: np.asarray(vv, dtype=float) for kk, vv in cols.items()}

                g = {kk: float(np.nanmean(a)) for kk, a in per_user[v].items()
                     if np.any(np.isfinite(a))}
                print(f"  {v:<20}{g.get('HitRate', float('nan')):>9.4f}"
                      f"{g.get('MAP', float('nan')):>8.4f}{g.get('NDCG', float('nan')):>8.4f}"
                      f"{g.get('EligibleStrict', float('nan')):>10.4f}"
                      f"{g.get('FutureStrict', float('nan')):>8.4f}"
                      f"{g.get('MedianTimeDaysRaw', float('nan')):>9.1f}"
                      f"{g.get('MedianDistanceKmRaw', float('nan')):>8.1f}")
                rows.append({"subset": subset_name, "K": k, "variant": v,
                             "n_users": len(subset), **g})

            if args.bootstrap > 0:
                boot_idx = None
                print(f"\n  95% confidence interval (paired bootstrap, B={args.bootstrap}, "
                      f"n={len(subset)} users)")
                print(f"  {'variant':<20}{'HitRate':>22}{'MAP':>22}{'NDCG':>22}")
                ci_all = {}
                for metric in ("HitRate", "MAP", "NDCG"):
                    pu = {v: per_user[v][metric] for v in VARIANTS}
                    # Randomness point 2 of 3: the resampling indices. The same
                    # seed is used for every metric, so the indices are shared.
                    ci, boot_idx = paired_bootstrap(pu, args.bootstrap, args.seed)
                    ci_all[metric] = ci
                for v in VARIANTS:
                    line = f"  {v:<20}"
                    for metric in ("HitRate", "MAP", "NDCG"):
                        m, lo, hi = ci_all[metric][v]
                        line += f"{m:>8.4f} [{lo:.3f},{hi:.3f}]"
                        # The last len(VARIANTS) rows are the variant rows
                        # appended immediately above; the paired-difference
                        # rows are appended only after this block.
                        rows[-len(VARIANTS) + VARIANTS.index(v)][f"{metric}_lo"] = lo
                        rows[-len(VARIANTS) + VARIANTS.index(v)][f"{metric}_hi"] = hi
                    print(line)

                ref = args.ref_variant
                if ref in per_user:
                    print(f"\n  Paired difference: variant - {ref}   "
                          f"(significant when the interval excludes zero)")
                    print(f"  {'variant':<20}{'dHitRate [95% CI]':>28}"
                          f"{'dMAP [95% CI]':>28}{'P(dMAP>0)':>11}")
                    for v in VARIANTS:
                        if v == ref:
                            continue
                        dh = paired_diff(per_user[v]["HitRate"],
                                         per_user[ref]["HitRate"], boot_idx)
                        dm = paired_diff(per_user[v]["MAP"],
                                         per_user[ref]["MAP"], boot_idx)
                        print(f"  {v:<20}{dh[0]:>+10.4f} [{dh[1]:+.3f},{dh[2]:+.3f}]"
                              f"{dm[0]:>+10.4f} [{dm[1]:+.3f},{dm[2]:+.3f}]"
                              f"{dm[3]:>11.3f}")
                        rows.append({"subset": subset_name, "K": k,
                                     "variant": f"{v}_minus_{ref}", "n_users": len(subset),
                                     "dHitRate": dh[0], "dHitRate_lo": dh[1], "dHitRate_hi": dh[2],
                                     "dMAP": dm[0], "dMAP_lo": dm[1], "dMAP_hi": dm[2],
                                     "P_dMAP_gt0": dm[3]})

    out_csv = os.path.join(OUT_DIR, "relevance_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nResults: {out_csv}")
    print(f"Total time: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
