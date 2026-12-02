"""
test_feasibility_common.py
==========================
Unit tests for feasibility_common.py. No real data required; every case is
constructed in the test.

Each section asserts one property that the thesis relies on. The properties
are not arbitrary: each one rules out a specific way of getting plausible but
wrong feasibility numbers, and the comments say which.

Run with:
    python test_feasibility_common.py

Exits non-zero on the first failed assertion.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from feasibility_common import (
    FeasibilityConfig, MetricAccumulator, compute_metrics_for_user,
    event_time_geo, infer_user_location, rank_candidates, score_candidates,
)

cfg = FeasibilityConfig(tau_days=30.0, lead_min_days=0.5, lambda_km=25.0,
                        max_dist_km=50.0, w_time=0.6, w_geo=0.4)
ok = 0


def check(name, cond, extra=""):
    global ok
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  {extra}" if extra else ""))
    assert cond, name
    ok += 1


# ---------------------------------------------------------------
print("\n=== Past events score zero, not maximally ===")
# An implementation that clips the time difference at zero gives past events
# the HIGHEST attainable temporal score, since exp(0) = 1. The three cases
# below span a long-past, a recently-past and a just-missed event.
c = score_candidates(np.array([-120.0, -5.0, -0.1]), np.array([5.0, 5.0, 5.0]), cfg)
check("past event u_time = 0", np.allclose(c["u_time"], 0.0), f"u_time={c['u_time']}")
check("past event is_future = False", not c["is_future"].any())
check("past event geometric utility = 0", np.allclose(c["util_geo"], 0.0))

print("\n=== Minimum lead time (Section 4.4.2) ===")
# An event starting now offers no opportunity to travel or prepare, so
# eligibility requires Delta_t >= lead_min_days rather than Delta_t >= 0.
c = score_candidates(np.array([0.0, 0.25, 0.5, 3.0]), np.full(4, 5.0), cfg)
check("t=0 is not eligible", not c["is_future"][0])
check("t=0.25 days (6 hours) is not eligible", not c["is_future"][1])
check("t=0.5 days is eligible", c["is_future"][2])
check("temporal utility decays with t", c["u_time"][2] > c["u_time"][3])

print("\n=== Additive compensation (Section 4.4.3) ===")
# A candidate 300 km away but imminent. Under an ADDITIVE combination the
# temporal term alone carries it; the weighted geometric form cannot be
# compensated this way. Both are computed, but only the geometric one ranks.
c = score_candidates(np.array([1.0]), np.array([300.0]), cfg)
check("additive form still scores it highly",
      c["util_add"][0] > 0.5, f"util_add={c['util_add'][0]:.4f}")
check("geometric form blocks the compensation",
      c["util_geo"][0] == 0.0, f"util_geo={c['util_geo'][0]:.4f}")

print("\n=== Dmax is a hard bound, not a floor (Section 4.4.2) ===")
# Clamping with min(d, Dmax) would give 50 km and 51 km the SAME score, so a
# candidate outside the bound would be indistinguishable from one on it.
c = score_candidates(np.array([5.0, 5.0, 5.0]), np.array([49.0, 50.0, 51.0]), cfg)
check("within 50 km is eligible", c["is_near"][0] and c["is_near"][1])
check("51 km is NOT eligible", not c["is_near"][2])
check("50 km and 51 km do not receive the same score",
      c["u_geo"][1] != c["u_geo"][2], f"{c['u_geo'][1]:.4f} vs {c['u_geo'][2]:.4f}")

print("\n=== Unknown metadata is distinguishable from known ===")
c = score_candidates(np.array([np.nan, 3.0]), np.array([np.nan, 5.0]), cfg)
check("unknown time is not eligible", not c["is_future"][0])
check("unknown is separated from known", c["util_geo"][1] > c["util_geo"][0])

# ---------------------------------------------------------------
print("\n=== Inferred user location (Section 3.3.5) ===")
# Four events around Warsaw plus one distant outlier, which is what makes the
# choice between median and centroid matter.
lat_arr = np.array([52.23, 52.25, 52.21, 52.24, 41.01], dtype=float)
lng_arr = np.array([21.01, 21.03, 20.99, 21.00, 28.98], dtype=float)
e2p = {101: 0, 102: 1, 103: 2, 104: 3, 105: 4}
chrono = [101, 102, 103, 104, 105]   # chronological order

loc_first = infer_user_location(chrono, e2p, lat_arr, lng_arr, mode="first")
loc_med = infer_user_location(chrono, e2p, lat_arr, lng_arr, mode="median")
loc_cent = infer_user_location(chrono, e2p, lat_arr, lng_arr, mode="centroid")
check("'first' takes the CHRONOLOGICALLY first event",
      abs(loc_first.lat - 52.23) < 1e-9, f"lat={loc_first.lat}")
check("the median resists the outlier",
      abs(loc_med.lat - 52.23) < 1e-9, f"lat={loc_med.lat:.4f} (median of 5)")
check("the centroid is pulled by the outlier",
      loc_cent.lat < 51.0, f"lat={loc_cent.lat:.3f} against median {loc_med.lat:.3f}")
check("median spread is smaller than centroid spread",
      loc_med.spread_km < loc_cent.spread_km,
      f"median={loc_med.spread_km:.1f}km centroid={loc_cent.spread_km:.1f}km")

# infer_user_location requires an ORDERED sequence. Passing a set would make
# "first" return a hash-dependent element rather than the earliest event.
print(f"  NOTE: set iteration would start at {list(set(chrono))[0]}, "
      f"chronological first is {chrono[0]}")

loc_none = infer_user_location([999], {}, lat_arr, lng_arr, mode="median")
check("an unresolvable location is NaN, not a default", not np.isfinite(loc_none.lat))

print("\n=== event_time_geo preserves the sign (Section 4.5.1) ===")
start_ts = np.array([1_000_000, 2_000_000, -1], dtype=np.int64)
tdd, dist = event_time_geo(101, ref_ts=2_000_000, user_lat=52.23, user_lng=21.01,
                           eventid_to_pos={101: 0}, start_ts=start_ts,
                           lat_arr=lat_arr, lng_arr=lng_arr)
check("a past event returns a NEGATIVE time delta", tdd < 0, f"tdd={tdd:.2f}")
tdd2, _ = event_time_geo(103, ref_ts=2_000_000, user_lat=52.23, user_lng=21.01,
                         eventid_to_pos={103: 2}, start_ts=start_ts,
                         lat_arr=lat_arr, lng_arr=lng_arr)
check("the -1 sentinel becomes NaN, not a date", not np.isfinite(tdd2))

# ---------------------------------------------------------------
print("\n=== Metric keys use the REQUESTED k (Section 5.5.2) ===")
# Keying on min(k, len(list)) would silently drop users with short lists from
# the averages at large K, since their metrics would land under a different key.
df = pd.DataFrame({
    "event": range(7), "src": ["cf"] * 3 + ["expand"] * 3 + ["pop"],
    "time_delta_days": [2.0, 10.0, -3.0, 1.0, 40.0, np.nan, 5.0],
    "geo_dist_km": [5.0, 12.0, 4.0, 80.0, 20.0, np.nan, 30.0],
})
ranked = rank_candidates(df, cfg)
m = compute_metrics_for_user(ranked, k=1000, cfg=cfg)
check("a 7-item list still keys at @1000",
      "EligibleStrict@1000" in m and "EligibleStrict@7" not in m)
check("ListLen reports the true length", m["ListLen@1000"] == 7.0)
check("ListCoverage = 7/1000", abs(m["ListCoverage@1000"] - 0.007) < 1e-9)
check("EligibleStrict uses denominator k", abs(m["EligibleStrict@1000"] - 4 / 1000) < 1e-9,
      f"={m['EligibleStrict@1000']:.5f}")
check("Eligible uses the candidates returned", abs(m["Eligible@1000"] - 4 / 7) < 1e-9)
check("PastFrac detects the past event", abs(m["PastFrac@1000"] - 1 / 6) < 1e-9)
check("the raw median distance is not imputed",
      abs(m["MedianDistanceKmRaw@1000"] - 16.0) < 1e-9, f"={m['MedianDistanceKmRaw@1000']}")

print("\n=== A past event does not reach the top ===")
top_t = ranked.head(3)["time_delta_days"].tolist()
check("the first-ranked event is in the future", ranked.iloc[0]["time_delta_days"] > 0,
      f"top 3 t={top_t}")
check("is_future holds for the first-ranked event", ranked.iloc[0]["is_future"])

print("\n=== Group results reconcile with the overall figures (Section 5.1.6) ===")
# This is the property assert_consistency() checks at the end of every ranking
# run: the groups must partition the population exactly, so merging them must
# reproduce the overall mean and count to the last digit.
rng = np.random.default_rng(7)
overall, groups = MetricAccumulator(), {"a": MetricAccumulator(), "b": MetricAccumulator()}
for i in range(300):
    n = int(rng.integers(1, 60))
    d = pd.DataFrame({
        "event": range(n), "src": ["expand"] * n,
        "time_delta_days": rng.uniform(-10, 60, n),
        "geo_dist_km": rng.uniform(0, 120, n),
    })
    r = rank_candidates(d, cfg)
    mm = compute_metrics_for_user(r, k=20, cfg=cfg)
    overall.add(mm)
    groups["a" if i % 2 == 0 else "b"].add(mm)

merged = groups["a"].merge(groups["b"])
key = "EligibleStrict@20"
check("merged groups equal the overall mean exactly",
      abs(merged.mean(key) - overall.mean(key)) < 1e-12,
      f"{merged.mean(key):.6f} against {overall.mean(key):.6f}")
check("the counts match too", merged.n(key) == overall.n(key) == 300)

# ---------------------------------------------------------------
print("\n=== Tiered ordering (Section 4.4.4) ===")
# Under a FLAT score, past events and future events of unknown location both
# score exactly zero, so their relative order falls to the sort's tie-breaking.
# The two cases are not equivalent, which is what the tiers separate.
cfg2 = FeasibilityConfig(tau_days=30.0, lead_min_days=0.5, lambda_km=25.0, max_dist_km=50.0)
df2 = pd.DataFrame({
    "event": range(6),
    "faiss_sim": [0.9, 0.99, 0.5, 0.5, 0.95, 0.5],
    #             eligible, past, geo unknown, far, past, eligible (distant in time)
    "time_delta_days": [3.0,  -5.0,   7.0,   2.0,  -1.0,  40.0],
    "geo_dist_km":     [5.0,   3.0, np.nan, 300.0,  2.0,  10.0],
})
r_flat = rank_candidates(df2, cfg2, tie_breaker="faiss_sim", use_tiers=False)
r_tier = rank_candidates(df2, cfg2, tie_breaker="faiss_sim", use_tiers=True)
check("under a flat order a PAST event outranks a future one of unknown location",
      int(r_flat.index[r_flat["tier"] == 0][0]) < int(r_flat.index[r_flat["tier"] == 2][0]),
      f"flat t={r_flat['time_delta_days'].tolist()}")
check("tiered ordering sends past events to the END",
      bool((r_tier.tail(2)["time_delta_days"] < 0).all()),
      f"tiered t={r_tier['time_delta_days'].tolist()}")
check("eligible candidates (tier 3) come first", bool((r_tier.head(2)["tier"] == 3).all()))
check("future-unknown-location outranks future-too-far",
      int(r_tier.index[r_tier["tier"] == 2][0]) < int(r_tier.index[r_tier["tier"] == 1][0]))
# The central claim of Section 4.4.4: the gain comes from ordering the
# INFEASIBLE remainder, not from reshuffling the eligible candidates.
check("the internal order of tier 3 is UNCHANGED",
      r_tier[r_tier["tier"] == 3]["event"].tolist() ==
      r_flat[r_flat["tier"] == 3]["event"].tolist())

print("\n=== A user with no location at all (Section 6.5.2) ===")
# 311 users (15.3%) have no inferable location. Every candidate then scores
# zero under a flat ordering, which makes that ordering entirely arbitrary.
df3 = pd.DataFrame({"event": range(4), "faiss_sim": [.1, .2, .3, .4],
                    "time_delta_days": [30.0, 2.0, -8.0, 90.0],
                    "geo_dist_km": [np.nan] * 4})
r3 = rank_candidates(df3, cfg2, tie_breaker="faiss_sim")
check("the flat score is completely tied for such a user",
      float(np.ptp(r3["util_geo"].to_numpy())) == 0.0)
check("tiered ordering still sorts by time",
      r3["time_delta_days"].tolist()[:3] == [2.0, 30.0, 90.0],
      f"t={r3['time_delta_days'].tolist()}")
check("the past event is still last", r3["time_delta_days"].iloc[-1] == -8.0)

print(f"\nAll {ok} tests passed.")
sys.exit(0)
