#!/usr/bin/env python3
"""
build_fullcatalog_meta_arrays.py
================================
Builds the positionally aligned metadata arrays used by the feasibility stage:
event start timestamps, latitudes and longitudes for the full catalogue.

Run this AFTER build_faiss_fullcatalog.py, which produces event_ids.npy and
defines the row order that everything else must follow.

Correspondence with the thesis
------------------------------
  Section 4.5.2   offline precomputation of the aligned metadata arrays
  Table 4.3       partition of pipeline components between offline and online
  Table 3.4       metadata completeness over the 3,137,972 catalogue events

Outputs (written to the artifact directory)
-------------------------------------------
  event_start_ts.npy   int64  Unix seconds, -1 where the start time is missing
  event_lat.npy        float32  NaN where the coordinate is missing
  event_lng.npy        float32  NaN where the coordinate is missing
  meta.json            updated in place with the resolved column names

Positional alignment
--------------------
Every consumer of these arrays looks up an event by its ROW INDEX in
event_ids.npy, not by its identifier. Row i of event_start_ts.npy must
therefore describe the same event as row i of event_ids.npy. The arrays are
filled by reading events.csv.gz in the same chunked order that the index build
used, and the assumption that this reproduces the same row order is checked
explicitly rather than trusted: the event_id column is read alongside the
metadata and compared against event_ids.npy. A silent misalignment would
attach the wrong time and place to every candidate, which is the hardest kind
of error to notice downstream.

The -1 sentinel for missing start times is what feasibility_common.
event_time_geo() tests against; a missing value must not survive as a large
negative number, because that would be read as an event far in the past rather
than as an event of unknown date. On this dataset the distinction is
theoretical, since start timestamp coverage is 100.0% (Table 3.4), but the
sentinel has to be correct for the code to be reusable.

Usage
-----
    python build_fullcatalog_meta_arrays.py
    python build_fullcatalog_meta_arrays.py --art-dir /path/to/artifacts
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_EVENTS = os.path.join(DATA_DIR, "events.csv.gz")
DEFAULT_ART_DIR = os.environ.get("ART_DIR", os.path.join(BASE_DIR, "artifacts"))

CHUNK = 200_000

START_COL_CANDIDATES = ["start_time", "startTime", "start", "starttime"]
LAT_COL_CANDIDATES = ["lat", "latitude"]
LNG_COL_CANDIDATES = ["lng", "lon", "longitude"]


def to_unix_seconds(dt_series: pd.Series) -> np.ndarray:
    """Parses a datetime column to int64 Unix seconds, with -1 for missing.

    The cast to datetime64[s] is explicit so that the result does not depend on
    the resolution pandas chose when parsing. Missing values are detected on
    the datetime series itself: NaT viewed as an integer is the int64 minimum,
    not NaN, so testing the integer view for NaN never identifies them.
    """
    dt = pd.to_datetime(dt_series, errors="coerce", utc=True)
    missing = dt.isna().to_numpy()
    ts = dt.to_numpy(dtype="datetime64[s]").astype("int64")
    return np.where(missing, -1, ts).astype("int64")


def pick_column(available, candidates):
    for c in candidates:
        if c in available:
            return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--art-dir", default=DEFAULT_ART_DIR,
                    help="artifact directory holding event_ids.npy (env: ART_DIR)")
    ap.add_argument("--events", default=DEFAULT_EVENTS, help="path to events.csv.gz")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="rows read per chunk")
    args = ap.parse_args()

    art_dir = args.art_dir
    os.makedirs(art_dir, exist_ok=True)

    meta_path = os.path.join(art_dir, "meta.json")
    eids_path = os.path.join(art_dir, "event_ids.npy")
    start_ts_path = os.path.join(art_dir, "event_start_ts.npy")
    lat_path = os.path.join(art_dir, "event_lat.npy")
    lng_path = os.path.join(art_dir, "event_lng.npy")

    if not os.path.exists(eids_path):
        raise SystemExit(f"event_ids.npy not found in {art_dir}. "
                         "Run build_faiss_fullcatalog.py first.")

    event_ids = np.load(eids_path)
    n = len(event_ids)
    print("Total events (aligned with FAISS):", n)

    # Column names vary between releases of the dataset, so resolve them from
    # the header rather than assuming.
    sample = pd.read_csv(args.events, compression="gzip", nrows=5)
    cols = sample.columns
    start_col = pick_column(cols, START_COL_CANDIDATES)
    lat_col = pick_column(cols, LAT_COL_CANDIDATES)
    lng_col = pick_column(cols, LNG_COL_CANDIDATES)

    if "event_id" not in cols:
        raise SystemExit("no event_id column in the events file.")
    if start_col is None:
        raise SystemExit("no start_time-like column found in the events file.")
    if lat_col is None or lng_col is None:
        print("Warning: no lat/lng columns found. The geographic filter will be "
              "inactive and NaN will be written.")

    usecols = ["event_id", start_col]
    if lat_col and lng_col:
        usecols += [lat_col, lng_col]

    start_ts = np.memmap(start_ts_path, dtype="int64", mode="w+", shape=(n,))
    lat_arr = np.memmap(lat_path, dtype="float32", mode="w+", shape=(n,))
    lng_arr = np.memmap(lng_path, dtype="float32", mode="w+", shape=(n,))

    start_ts[:] = -1
    lat_arr[:] = np.nan
    lng_arr[:] = np.nan

    i = 0
    reader = pd.read_csv(args.events, compression="gzip",
                         chunksize=args.chunk, usecols=usecols)
    for chunk in tqdm(reader, desc="Writing meta arrays"):
        m = len(chunk)
        if i + m > n:
            raise SystemExit(f"the events file holds more rows than event_ids.npy "
                             f"({i + m} > {n}). Rebuild the index and the arrays together.")

        # Alignment check: this chunk must describe exactly the rows the index
        # placed at the same positions.
        chunk_ids = chunk["event_id"].to_numpy(dtype=np.int64)
        if not np.array_equal(chunk_ids, event_ids[i:i + m]):
            raise SystemExit(
                f"ALIGNMENT FAILURE at rows {i}:{i + m}. The events file is not "
                "being read in the order the FAISS index was built in, so the "
                "metadata arrays would describe the wrong events. Rebuild "
                "build_faiss_fullcatalog.py and this script from the same file.")

        start_ts[i:i + m] = to_unix_seconds(chunk[start_col])
        if lat_col and lng_col:
            lat_arr[i:i + m] = pd.to_numeric(chunk[lat_col], errors="coerce").to_numpy(dtype="float32")
            lng_arr[i:i + m] = pd.to_numeric(chunk[lng_col], errors="coerce").to_numpy(dtype="float32")
        i += m

    if i != n:
        raise SystemExit(f"the events file holds fewer rows than event_ids.npy "
                         f"({i} < {n}). Rebuild the index and the arrays together.")

    start_ts.flush()
    lat_arr.flush()
    lng_arr.flush()

    # Coverage report, comparable with Table 3.4.
    known_time = int(np.sum(np.asarray(start_ts) != -1))
    known_geo = int(np.sum(np.isfinite(np.asarray(lat_arr)) &
                           np.isfinite(np.asarray(lng_arr))))
    print(f"\nAlignment verified over all {n:,} rows.")
    print(f"  start timestamp present     : {known_time:,} ({known_time / n * 100:.1f}%)")
    print(f"  geographic coordinates      : {known_geo:,} ({known_geo / n * 100:.1f}%)")

    meta_update = {"start_col": start_col, "lat_col": lat_col,
                   "lng_col": lng_col, "meta_arrays": True}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {}
    meta.update(meta_update)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\nSaved:", start_ts_path)
    print("Saved:", lat_path)
    print("Saved:", lng_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
