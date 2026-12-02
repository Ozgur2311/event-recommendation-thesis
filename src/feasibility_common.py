"""
feasibility_common.py
=====================
Shared core of the temporal and geographic feasibility stage (Stage 2).

This module implements the definitions given in Chapter 4 of the thesis and is
imported by every ranking and relevance experiment. It contains no experiment
logic of its own: it resolves candidate metadata, computes the feasibility
components, assigns eligibility tiers, orders candidates, and accumulates the
reported metrics.

Correspondence with the thesis
------------------------------
  FeasibilityConfig           Table 4.4, default hyperparameter configuration
  infer_user_location()       Section 3.3.5, inferred user reference location
  event_time_geo()            Section 4.4.1, candidate metadata resolution
  score_candidates()          Section 4.4.2-4.4.3, utility and tier assignment
                              Algorithm 4.1, lines computing S_t, S_g, S_add,
                              S_geo, tier(e) and key(e)
  rank_candidates()           Section 4.4.4, tiered ordering
  compute_metrics_for_user()  Section 5.5, feasibility metrics

Design points that the thesis argues for and that this module enforces
----------------------------------------------------------------------
1. A single metadata resolution path for every candidate source. CF,
   popularity, content expansion and social candidates all pass through
   event_time_geo(). Resolving metadata for some sources only would push the
   unresolved sources to the bottom of the list for reasons unrelated to their
   relevance (Section 4.4.1).

2. A signed, unclipped time difference. Past events must be distinguishable
   from imminent ones, so event_time_geo() returns a negative delta for past
   events rather than clipping at zero (Section 4.5.1).

3. A minimum lead time. An event starting immediately offers no opportunity to
   travel or prepare, so eligibility requires Delta_t >= lead_min_days rather
   than Delta_t >= 0 (Section 4.4.2).

4. A multiplicative combination for the ranking score. Under an additive
   combination a candidate that fails badly on one dimension can be rescued by
   the other; the weighted geometric form cannot be compensated in this way. The
   additive variant is still computed and reported for comparability
   (Section 4.4.3).

5. A hard distance bound. Candidates beyond max_dist_km are not eligible rather
   than being assigned a common floor score (Section 4.4.2).

6. Eligibility tiers. The geometric score is exactly zero both for past events
   and for future events of unknown location, which leaves their relative order
   to the sort's tie-breaking. The two cases are not equivalent, so the tier
   assignment separates them. Within tier 3 the ordering key is the feasibility
   score itself, so the tier assignment cannot reorder eligible candidates
   (Section 4.4.4, Table 4.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EARTH_R = 6371.0


# =============================================================
# Configuration
# =============================================================
@dataclass
class FeasibilityConfig:
    """Defaults reproduce Table 4.4. All reported results use these values
    except in the sensitivity analysis of Section 6.7, which varies tau_days
    and max_dist_km over a grid."""
    # temporal
    tau_days: float = 30.0
    lead_min_days: float = 0.5      # minimum lead time; below this an event is not eligible
    # spatial
    lambda_km: float = 25.0
    max_dist_km: float = 50.0       # hard eligibility bound
    # component weights
    w_time: float = 0.6
    w_geo: float = 0.4
    # Whether a candidate with unknown coordinates counts as eligible.
    # NOT USED BY ANY REPORTED TABLE. The thesis declines to assert
    # eligibility in either direction when coordinates are missing
    # (Section 4.5.3), which corresponds to the default False.
    unknown_geo_eligible: bool = False
    # user reference location: "first" | "median" | "centroid".
    # "median" is the component-wise median described in Section 3.3.5 and is
    # the setting behind every reported table.
    user_loc_mode: str = "median"

    def label(self) -> str:
        return (f"tau={self.tau_days:g} lead={self.lead_min_days:g} "
                f"lam={self.lambda_km:g} Dmax={self.max_dist_km:g} "
                f"wt={self.w_time:g} wg={self.w_geo:g} "
                f"loc={self.user_loc_mode}")


# =============================================================
# Geometry
# =============================================================
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    lat1, lon1 = np.radians(lat1), np.radians(lon1)
    lat2, lon2 = np.radians(lat2), np.radians(lon2)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * (np.sin(dlon / 2.0) ** 2)
    return float(2 * EARTH_R * np.arcsin(np.sqrt(a)))


def haversine_km_vec(lat1: float, lon1: float,
                     lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Single point against an array. NaN inputs propagate as NaN."""
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)
    dlat, dlon = lat2r - lat1r, lon2r - lon1r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * (np.sin(dlon / 2.0) ** 2)
    return 2.0 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# =============================================================
# Inferred user reference location (Section 3.3.5)
# =============================================================
@dataclass
class UserLocation:
    lat: float = float("nan")
    lng: float = float("nan")
    mode: str = "none"
    n_known: int = 0                  # training events with resolved coordinates
    spread_km: float = float("nan")   # median distance from the reference point
                                      # to those events; reported in Table 6.16


def infer_user_location(ordered_event_ids: Sequence[int],
                        eventid_to_pos: Dict[int, int],
                        lat_arr, lng_arr,
                        mode: str = "median") -> UserLocation:
    """
    ordered_event_ids: the user's training positives in CHRONOLOGICAL order.

    The order matters for mode="first" only, but the caller must supply an
    ordered sequence rather than a set: iterating a set yields a hash-dependent
    order, which would make "first" select an arbitrary event instead of the
    earliest one.
    """
    lats, lngs = [], []
    for e in ordered_event_ids:
        p = eventid_to_pos.get(int(e))
        if p is None:
            continue
        la, lo = float(lat_arr[p]), float(lng_arr[p])
        if np.isfinite(la) and np.isfinite(lo):
            lats.append(la)
            lngs.append(lo)

    if not lats:
        return UserLocation(mode="none", n_known=0)

    lats_a, lngs_a = np.asarray(lats), np.asarray(lngs)

    if mode == "first":
        lat, lng = float(lats_a[0]), float(lngs_a[0])
    elif mode == "centroid":
        # spherical centroid (mean of unit vectors); robust to longitude wrap
        la_r, lo_r = np.radians(lats_a), np.radians(lngs_a)
        x = np.mean(np.cos(la_r) * np.cos(lo_r))
        y = np.mean(np.cos(la_r) * np.sin(lo_r))
        z = np.mean(np.sin(la_r))
        lng = float(np.degrees(np.arctan2(y, x)))
        lat = float(np.degrees(np.arctan2(z, np.sqrt(x * x + y * y))))
    elif mode == "median":
        lat, lng = float(np.median(lats_a)), float(np.median(lngs_a))
    else:
        raise ValueError(f"unknown user_loc_mode: {mode}")

    spread = float(np.median(haversine_km_vec(lat, lng, lats_a, lngs_a))) if len(lats_a) else float("nan")
    return UserLocation(lat=lat, lng=lng, mode=mode, n_known=len(lats_a), spread_km=spread)


# =============================================================
# Candidate metadata resolution -- identical path for every source
# =============================================================
def event_time_geo(event_id: int, ref_ts: int,
                   user_lat: float, user_lng: float,
                   eventid_to_pos: Dict[int, int],
                   start_ts, lat_arr, lng_arr) -> Tuple[float, float]:
    """
    Returns (time_delta_days, geo_dist_km); NaN where unresolvable.

    time_delta_days is SIGNED and NOT clipped: a negative value means the event
    starts before the reference timestamp. Clipping at zero would give past
    events the highest attainable temporal score (Section 4.5.1).
    """
    p = eventid_to_pos.get(int(event_id))
    if p is None:
        return float("nan"), float("nan")

    st = int(start_ts[p])
    tdd = float("nan")
    if st != -1 and ref_ts > 0:
        tdd = (st - ref_ts) / 86400.0

    dist = float("nan")
    la, lo = float(lat_arr[p]), float(lng_arr[p])
    if np.isfinite(user_lat) and np.isfinite(user_lng) and np.isfinite(la) and np.isfinite(lo):
        dist = haversine_km(user_lat, user_lng, la, lo)
    return tdd, dist


# =============================================================
# Feasibility components, utility and tiers (Algorithm 4.1)
# =============================================================
def score_candidates(time_delta_days: np.ndarray,
                     geo_dist_km: np.ndarray,
                     cfg: FeasibilityConfig) -> Dict[str, np.ndarray]:
    """
    Computes the feasibility components from the raw, unclipped time and
    distance arrays.

    Returns:
      u_time, u_geo          component scores in [0, 1]   (S_t, S_g)
      util_add               additive utility, reported only  (S_add)
      util_geo               weighted geometric utility, used for ranking (S_geo)
      tier, tier_score       eligibility tier and within-tier ordering key
      is_future, is_near, is_eligible, known_time, known_geo   boolean masks
    """
    t = np.asarray(time_delta_days, dtype=float)
    d = np.asarray(geo_dist_km, dtype=float)

    known_time = np.isfinite(t)
    known_geo = np.isfinite(d)

    # future AND with sufficient lead time
    is_future = known_time & (t >= cfg.lead_min_days)
    # hard distance bound
    is_near = known_geo & (d <= cfg.max_dist_km)
    if cfg.unknown_geo_eligible:
        is_near = is_near | (~known_geo)

    u_time = np.where(is_future,
                      np.exp(-(np.where(is_future, t, 0.0) - cfg.lead_min_days) / cfg.tau_days),
                      0.0)
    u_geo = np.where(is_near & known_geo,
                     np.exp(-np.where(known_geo, np.maximum(d, 0.0), 0.0) / cfg.lambda_km),
                     0.0)
    if cfg.unknown_geo_eligible:
        # neutral value when coordinates are missing: not excluded, not rewarded
        u_geo = np.where(~known_geo, np.exp(-cfg.max_dist_km / cfg.lambda_km), u_geo)

    util_add = cfg.w_time * u_time + cfg.w_geo * u_geo

    # Weights are renormalised so that the geometric form is a weighted
    # geometric mean. With the defaults of Table 4.4 they already sum to one,
    # so wt, wg = w_time, w_geo and this is a no-op for every reported result.
    ws = cfg.w_time + cfg.w_geo
    wt, wg = cfg.w_time / ws, cfg.w_geo / ws
    with np.errstate(divide="ignore", invalid="ignore"):
        util_geo = np.where((u_time > 0) & (u_geo > 0),
                            np.power(np.clip(u_time, 1e-12, None), wt) *
                            np.power(np.clip(u_geo, 1e-12, None), wg),
                            0.0)

    is_eligible = is_future & is_near

    # ---------------------------------------------------------
    # Tier assignment (Table 4.2)
    # ---------------------------------------------------------
    # Tiers (higher is better):
    #   3  eligible: future, within Dmax
    #   2  future, coordinates unknown  -> cannot be assessed, not excluded
    #   1  future, coordinates known but beyond Dmax
    #   0  past, insufficient lead time, or start time unknown -> certainly infeasible
    #
    # Ordering within a tier uses the information available in that tier. Since
    # tiers are never compared against one another, using a different key per
    # tier is consistent.
    tier = np.zeros(len(t), dtype=np.int8)
    tier[is_eligible] = 3
    tier[is_future & ~known_geo] = 2
    tier[is_future & known_geo & ~is_near] = 1

    # Soft distance score: the same decay WITHOUT the hard Dmax bound, used for
    # within-tier ordering only (every candidate in tier 1 is beyond Dmax).
    u_geo_soft = np.where(known_geo,
                          np.exp(-np.where(known_geo, np.maximum(d, 0.0), 0.0) / cfg.lambda_km),
                          0.0)
    # Soft temporal score: for past events, how recently they occurred.
    u_time_soft = np.where(known_time,
                           np.exp(-np.abs(np.where(known_time, t, 0.0)) / cfg.tau_days),
                           0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        tier1_score = (np.power(np.clip(u_time, 1e-12, None), wt) *
                       np.power(np.clip(u_geo_soft, 1e-12, None), wg))

    tier_score = np.select(
        [tier == 3, tier == 2, tier == 1],
        [util_geo, u_time, tier1_score],
        default=u_time_soft,      # tier 0: most recent past first
    )

    return {
        "u_time": u_time, "u_geo": u_geo,
        "util_add": util_add, "util_geo": util_geo,
        "tier": tier, "tier_score": tier_score,
        "is_future": is_future, "is_near": is_near,
        "is_eligible": is_eligible,
        "known_time": known_time, "known_geo": known_geo,
    }


def rank_candidates(dfu: pd.DataFrame, cfg: FeasibilityConfig,
                    score_col: str = "util_geo",
                    tie_breaker: Optional[str] = None,
                    use_tiers: bool = True) -> pd.DataFrame:
    """
    Orders candidates by feasibility. The raw columns are preserved.

    use_tiers=True  (default) tiered ordering by (tier, tier_score). The
                    internal order of eligible candidates (tier 3) is
                    UNCHANGED, because there tier_score = util_geo. Only the
                    infeasible tail gains a meaningful order. This is the
                    property verified empirically in Section 6.5.2.
    use_tiers=False flat ordering by score_col alone, for comparison
                    (Table 6.10).
    """
    if len(dfu) == 0:
        return dfu.copy()

    comp = score_candidates(dfu["time_delta_days"].to_numpy(dtype=float),
                            dfu["geo_dist_km"].to_numpy(dtype=float), cfg)
    out = dfu.copy()
    for k, v in comp.items():
        out[k] = v
    out["rank_score"] = out[score_col]

    if use_tiers:
        sort_cols, asc = ["tier", "tier_score"], [False, False]
    else:
        sort_cols, asc = ["rank_score"], [False]
    if tie_breaker and tie_breaker in out.columns:
        sort_cols.append(tie_breaker)
        asc.append(False)
    return out.sort_values(sort_cols, ascending=asc, kind="mergesort").reset_index(drop=True)


# =============================================================
# Metrics
# =============================================================
def compute_metrics_for_user(ranked: pd.DataFrame, k: int,
                             cfg: FeasibilityConfig,
                             radii: Sequence[float] = (5.0, 10.0, 25.0, 50.0)) -> Dict[str, float]:
    """
    Metric keys are ALWAYS formed with the requested k, even when the list is
    shorter than k. Keying on min(k, len(ranked)) would silently drop users
    with short lists from the averages at large K.

    Two denominators are reported side by side (Section 5.5.2):
      *Strict        denominator = k, so unfilled slots count as failures
      everything else denominator = len(top), i.e. the candidates actually
                     returned

    Note on the reported tables: the strict forms feed the eligible fraction of
    Table 6.8, while SrcFrac_* uses the available denominator, which is why the
    source shares of Table 6.9 sum to one at every K. TierFrac_* uses the
    strict denominator, so those four fractions sum to ListCoverage@k rather
    than to one.
    """
    top = ranked.head(k)
    n = len(top)
    slots = float(k)

    def col(name):
        return top[name].to_numpy(dtype=float) if name in top.columns and n else np.zeros(0)

    t_raw = col("time_delta_days")
    d_raw = col("geo_dist_km")
    elig = top["is_eligible"].to_numpy(dtype=bool) if n and "is_eligible" in top.columns else np.zeros(0, bool)
    fut = top["is_future"].to_numpy(dtype=bool) if n and "is_future" in top.columns else np.zeros(0, bool)
    near = top["is_near"].to_numpy(dtype=bool) if n and "is_near" in top.columns else np.zeros(0, bool)

    fin_t = np.isfinite(t_raw)
    fin_d = np.isfinite(d_raw)
    nan = float("nan")

    out: Dict[str, float] = {
        # --- list shape (audit) ---
        f"ListLen@{k}": float(n),
        f"ListCoverage@{k}": float(n) / slots,
        # --- feasibility, denominator = k (strict) ---
        f"EligibleStrict@{k}": float(np.sum(elig)) / slots,
        f"FutureStrict@{k}": float(np.sum(fut)) / slots,
        f"NearStrict@{k}": float(np.sum(near)) / slots,
        # --- feasibility, denominator = candidates returned ---
        f"Eligible@{k}": float(np.mean(elig)) if n else nan,
        f"Future@{k}": float(np.mean(fut)) if n else nan,
        f"Near@{k}": float(np.mean(near)) if n else nan,
        # --- metadata coverage ---
        f"KnownTimeFrac@{k}": float(np.mean(fin_t)) if n else nan,
        f"KnownGeoFrac@{k}": float(np.mean(fin_d)) if n else nan,
        # --- RAW (unimputed, unclipped) distribution summaries ---
        f"MedianTimeDaysRaw@{k}": float(np.median(t_raw[fin_t])) if np.any(fin_t) else nan,
        f"MedianDistanceKmRaw@{k}": float(np.median(d_raw[fin_d])) if np.any(fin_d) else nan,
        f"PastFrac@{k}": float(np.mean(t_raw[fin_t] < 0.0)) if np.any(fin_t) else nan,
        # --- utility ---
        f"AvgUtilityAdd@{k}": float(top["util_add"].mean()) if n else nan,
        f"AvgUtilityGeo@{k}": float(top["util_geo"].mean()) if n else nan,
    }

    for r in radii:
        out[f"Within{int(r)}km@{k}"] = float(np.mean(d_raw[fin_d] <= r)) if np.any(fin_d) else nan

    if n and "tier" in top.columns:
        tiers = top["tier"].to_numpy(dtype=int)
        for tv, tname in ((3, "eligible"), (2, "geo_unknown"), (1, "far"), (0, "past")):
            out[f"TierFrac_{tname}@{k}"] = float(np.sum(tiers == tv)) / slots

    if n and "src" in top.columns:
        for s in ("cf", "social", "expand", "pop"):
            out[f"SrcFrac_{s}@{k}"] = float(np.mean(top["src"].to_numpy() == s))

    return out


# =============================================================
# Accumulator -- tracks the number of contributing users per metric
# =============================================================
class MetricAccumulator:
    """Non-finite values are skipped rather than counted as zero. This is what
    makes the two denominators behave differently: Eligible@k is NaN for a user
    with an empty list and that user is excluded from the average, whereas
    EligibleStrict@k is 0.0 and the user is retained."""

    def __init__(self) -> None:
        self.sums: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def add(self, metrics: Dict[str, float]) -> None:
        for key, val in metrics.items():
            if val is None or not np.isfinite(val):
                continue
            self.sums[key] = self.sums.get(key, 0.0) + float(val)
            self.counts[key] = self.counts.get(key, 0) + 1

    def mean(self, key: str) -> float:
        c = self.counts.get(key, 0)
        return self.sums[key] / c if c else float("nan")

    def n(self, key: str) -> int:
        return self.counts.get(key, 0)

    def merge(self, other: "MetricAccumulator") -> "MetricAccumulator":
        m = MetricAccumulator()
        m.sums = dict(self.sums)
        m.counts = dict(self.counts)
        for k, v in other.sums.items():
            m.sums[k] = m.sums.get(k, 0.0) + v
        for k, v in other.counts.items():
            m.counts[k] = m.counts.get(k, 0) + v
        return m

    def to_frame(self, keys: Sequence[str]) -> pd.DataFrame:
        return pd.DataFrame([{"metric": k, "value": self.mean(k), "n": self.n(k)}
                             for k in keys if self.n(k) > 0])
