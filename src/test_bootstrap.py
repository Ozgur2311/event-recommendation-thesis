"""
test_bootstrap.py
=================
Unit tests for the paired bootstrap used to produce the confidence intervals
of Tables 6.3 and 6.13.

The point of the pairing is that every method or variant is evaluated on the
SAME users and the same candidate pool, so the resampling indices must be
shared across them (Section 5.5.1). Without pairing, the between-user variance
enters the interval for the DIFFERENCE and makes it far wider than it is. The
test below measures that directly: on the same data the paired interval comes
out several times narrower than the unpaired one.

Run with:
    python test_bootstrap.py

faiss is stubbed because run_relevance_experiments.py imports it at module
level but only calls it inside the generation path, which these tests do not
reach. The module is loaded by path so that the test can be run from anywhere.

Exits non-zero on the first failed assertion.
"""
import importlib.util
import os
import sys
import types

import numpy as np

# The module under test lives next to this file; resolve it from __file__ so
# the test does not depend on the current working directory.
HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "run_relevance_experiments.py")
if not os.path.exists(TARGET):
    raise SystemExit(f"run_relevance_experiments.py not found next to this test: {TARGET}")
if HERE not in sys.path:
    sys.path.insert(0, HERE)          # so its own imports resolve too

sys.modules["faiss"] = types.ModuleType("faiss")
spec = importlib.util.spec_from_file_location("rre", TARGET)
m = importlib.util.module_from_spec(spec)
sys.modules["rre"] = m
spec.loader.exec_module(m)

ok = 0


def check(name, cond, extra=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {extra}" if extra else ""))
    assert cond, name
    ok += 1


rng = np.random.default_rng(0)
n = 150
# b is systematically 0.05 better than a, but both are driven by the same
# per-user draw, so the between-user variance is large relative to the effect.
# This is the situation the real experiments are in.
base = rng.random(n)
a = (base > 0.5).astype(float)
b = (base > 0.45).astype(float)

print("\n=== Interval basics ===")
pu = {"a": a, "b": b}
ci, idx = m.paired_bootstrap(pu, B=2000, seed=1)
check("the reported mean is the true sample mean",
      abs(ci["a"][0] - a.mean()) < 1e-12)
check("the interval contains the mean", ci["a"][1] <= ci["a"][0] <= ci["a"][2],
      f"[{ci['a'][1]:.3f},{ci['a'][2]:.3f}]")
check("the index matrix is (B, n)", idx.shape == (2000, n))

print("\n=== Paired difference ===")
d = m.paired_diff(b, a, idx)
check("the difference equals the difference of means",
      abs(d[0] - (b.mean() - a.mean())) < 1e-12, f"diff={d[0]:+.4f}")
check("P(difference > 0) is high for a systematic effect", d[3] > 0.95, f"P={d[3]:.3f}")
check("the paired interval excludes zero", d[1] > 0, f"[{d[1]:+.4f},{d[2]:+.4f}]")

print("\n=== Why the pairing matters (Section 5.5.1) ===")
# Resampling each method independently lets the two samples differ in WHICH
# users they contain, so the interval absorbs the between-user variance.
unpaired = np.array([np.nanmean(b[rng.integers(0, n, n)]) - np.nanmean(a[rng.integers(0, n, n)])
                     for _ in range(2000)])
w_paired = d[2] - d[1]
w_unpaired = np.percentile(unpaired, 97.5) - np.percentile(unpaired, 2.5)
check("the paired interval is NARROWER than the unpaired one", w_paired < w_unpaired,
      f"paired={w_paired:.4f} against unpaired={w_unpaired:.4f} "
      f"({w_unpaired / w_paired:.1f}x)")

print("\n=== No effect means an interval that spans zero ===")
# Same values, shuffled: any apparent difference is now noise, and the
# interval must say so rather than reporting a significant result.
c = a.copy()
rng.shuffle(c)
d2 = m.paired_diff(c, a, idx)
check("with no real effect the interval contains zero", d2[1] <= 0 <= d2[2],
      f"[{d2[1]:+.4f},{d2[2]:+.4f}]")

print("\n=== Robustness ===")
# Some metrics are NaN for some users (a median distance needs at least one
# candidate with coordinates), so the estimator must skip them rather than
# propagating NaN through the whole interval.
z = a.copy()
z[::7] = np.nan
ci2, _ = m.paired_bootstrap({"z": z}, B=500, seed=2)
check("NaN values are skipped, not propagated",
      np.isfinite(ci2["z"][0]) and np.isfinite(ci2["z"][1]))
check("B=0 reports no interval rather than a fake one",
      not np.isfinite(m.paired_bootstrap({"z": z}, B=0, seed=2)[0]["z"][1]))

print(f"\nAll {ok} tests passed.")
sys.exit(0)
