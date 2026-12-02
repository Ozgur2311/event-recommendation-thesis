# Event Recommendation System Based on Users' Interests and Interactions

A two-stage event recommender built and evaluated over a catalogue of **3.1 million
events**, which treats *can the user actually attend this?* as a first-class
objective alongside *would the user like this?*

Events are not products. They expire at a fixed start time, attending one requires
physical travel, and individual users have very sparse histories because events are
infrequent. A recommendation that is topically perfect but refers to an event that
already happened, or one 400 km away, is worthless — yet a standard relevance
ranker has no way to know that. This project measures relevance and attendability
separately, so that improving one at the expense of the other is visible rather than
hidden inside a single score.

This is the implementation behind my MSc thesis at the Warsaw University of
Technology (Faculty of Electronics and Information Technology, Institute of Computer
Science), supervised by dr inż. Robert Bembenik. Section references in the code and
in the table map below point into that document.

---

## How it works

**Stage 1 — candidate generation.** Four retrieval sources run in parallel and are
merged into a budget of at most 1000 candidates per user:

| Source | Method |
| --- | --- |
| Popularity | Interaction counts over the observed pool |
| Collaborative | Item–item cosine neighbourhoods, top 200 per item |
| Content | Exact nearest-neighbour search over the **full 3.1M catalogue** via FAISS, 30 seeds × 800 neighbours per user |
| Social | Weighted friend overlap across three attendance channels (invited / maybe / yes) |

**Stage 2 — feasibility-aware re-ranking.** Each candidate gets a temporal score
`exp(-(Δt - ℓ)/τ)` and a geographic score `exp(-d/λ)`, combined as a *weighted
geometric* mean so that a candidate failing badly on one dimension cannot be rescued
by the other. Candidates are then assigned an eligibility tier and sorted by tier
first, score second:

| Tier | Meaning |
| --- | --- |
| 3 | Eligible — in the future, within the distance bound |
| 2 | Future, coordinates unknown — cannot be assessed, not excluded |
| 1 | Future, but beyond the distance bound |
| 0 | Past, insufficient lead time, or date unknown |

The tiers exist because a flat utility score assigns **exactly zero** both to a past
event and to a future event of unknown location, leaving their relative order to the
sort's tie-breaking. Within tier 3 the ordering key *is* the feasibility score, so
the tiers cannot reshuffle candidates that were already eligible — which is what
makes the resulting gain attributable to the mechanism rather than to favouritism.

---

## Dataset

Kaggle [Event Recommendation Engine Challenge](https://www.kaggle.com/competitions/event-recommendation-engine-challenge)
(2013). The data is **not redistributed here** — download it from Kaggle and place it
in `data/` (see Setup).

| | |
| --- | --- |
| Events in catalogue | 3,137,972 |
| Candidate pool (events seen in `train.csv`) | 8,846 |
| Users in training pool | 2,034 |
| Positive interactions | 4,131 |
| Users with social connection data | ~38,200 |
| Observation period | 27 Apr – 12 Dec 2012 |

The sparsity is the hard part: **57.9% of users have exactly one positive
interaction**, and only 856 (42.1%) have the two needed for a chronological hold-out.
Median positives per user is 1.

---

## Findings

Several of these are negative results. They are the point, not an embarrassment —
each one closes off an explanation that a retrieval score alone cannot distinguish.

**Catalogue-wide content retrieval did not pay off.** Content expansion reaches
HitRate@1000 = 0.1040 from a mean list of 902 candidates, against 0.3610 for plain
popularity. Worse, adding it *uncapped* to a hybrid actively hurts: CF+CBF+Pop scores
**0.2921** where CF+Pop alone scores **0.3692**, because ~900 content candidates
displace the popularity fill. Capping content at 100 recovers the loss exactly
(CF+CBF100+Pop = 0.3692). **Budget allocation across sources mattered as much as the
choice of sources** — an effect that only appears if you ablate the cap separately
from the component.

**But the representation was not the culprit — the diagnostic separated the two
explanations.** The dataset's 101-dimensional content vectors give *random event
pairs* a median cosine similarity of **0.9699**, against 0.9958 for retrieved
neighbours: a separation of 0.64 baseline standard deviations. In other words, the
"content coherence above 0.97" that this representation produces **is the random-pair
baseline itself** and carries no evidence of thematic similarity. The cause is
concentration: the aggregate feature `c_other` holds **94.2%** of the squared vector
norm on average and is the largest component in 99.4% of events. Dropping it moves
the random-pair median to 0.1562 while neighbours stay at 0.8369 — a separation of
**2.88** standard deviations, more than fourfold. Retrieval improves only marginally
(HitRate@50 +0.0105), which locates the real failure in **task alignment**: thematic
similarity, once it is genuinely measured, still does not predict which event a user
engages with next. That is not something a larger catalogue would fix.

**The social signal is strong, and survives a circularity test.** Social retrieval
reaches HitRate@1000 = **0.9451** from only 151.6 candidates — the highest retrieval
quality of any single source, at 17.0 ms per user against 260.6 ms for content
expansion, which scores 0.1040 from a list six times longer. On a dataset assembled
from an invitation graph, a result that strong needs auditing before it can be called
a preference signal, so three diagnostics ship with the component:

- *Direct circularity: negative.* In **0 of 856** users does the user themselves appear
  in any attendance list of their own held-out target event.
- *The signal is in the invitation channel* (invitations only: 0.8481; affirmative
  responses only: 0.3505). Invitations are issued **before** the event, so
  after-the-fact response timing is not the explanation.
- *Residual limitation:* `event_attendees.csv` has no timestamps, so exposure bias
  cannot be excluded. Social results are therefore reported as an **optimistic upper
  bound**, not an achievable production figure.

**Feasibility ranking works, and the counterfactual proves it's the ranking.**
70.1% of the top ten recommendations are both in the future and within the distance
bound, with a median 3.7 days ahead and 7.2 km away. Since the production pipeline
drops known-past events during *generation*, that alone proves nothing about the
ordering — so a counterfactual pool retains them. In that pool 42.0% of candidates are
past; a flat ordering still leaves **15.7%** of the top ten in the past, and the tiered
ordering takes it to **0.0%** — while leaving the eligible fraction and mean utility
*identical* (0.6952 both ways). The gain comes from ordering the infeasible remainder
correctly. The mechanism also matters most for the **15.3% of users for whom no
location can be inferred at all**, where every candidate scores zero and a flat
ordering is entirely arbitrary.

**Feasibility-only ranking is worse than not re-ranking at all** — and the learned
ranker beats both. At K=10 over 428 evaluation users:

| Variant | HitRate | MAP | Eligible | Future | Median days |
| --- | --- | --- | --- | --- | --- |
| `prior` (generation order, no re-ranking) | 0.3972 | 0.1530 | 0.2771 | 0.7143 | 9.0 |
| `relevance` (relevance only) | 0.2243 | 0.0990 | 0.2121 | 0.7355 | 14.8 |
| `relevance_filtered` | 0.3154 | 0.1428 | 0.7030 | 0.9126 | 19.8 |
| `feasibility` (tiered, feasibility only) | 0.2687 | 0.1019 | 0.7030 | 1.0000 | 4.0 |
| `combined` (tier, then relevance) | 0.2991 | 0.1377 | 0.7030 | 1.0000 | 22.1 |
| **`learned_all`** (one model, both feature sets) | **0.4860** | **0.2102** | 0.3299 | 0.8369 | 4.7 |

The learned ranker beats feasibility-only by **+0.2173 HitRate@10** [95% CI +0.164,
+0.271] and +0.1084 MAP [+0.074, +0.144], P(Δ>0) = 1.000 over 2,000 paired bootstrap
resamples. A hard feasibility filter is *structurally* capped here: the held-out
target is in the candidate pool for 81.9% of users, but only **49.1%** of those
targets satisfy the feasibility criteria — half of the events users actually engaged
with next were not attendable under the thresholds applied.

**The denominator you pick changes the headline.** Feasibility at a budget of 1000 is
0.0537 against a fixed denominator of K, but 0.0735 against the candidates actually
returned, because the users dropped from the second average are systematically those
with the shortest lists. Both are reported side by side throughout.

---

## Repository layout

The scripts resolve `data/`, `artifacts/` and `results/` **relative to the parent of
their own directory**, so keep them in `src/`:

```
event-recommendation-thesis/
├── src/                      # the code in this repository
├── data/                     # downloaded from Kaggle — gitignored
│   ├── events.csv.gz
│   ├── train.csv
│   ├── user_friends.csv.gz
│   └── event_attendees.csv.gz
├── artifacts/                # 101-dim index + metadata arrays — gitignored
├── artifacts_words/          # 100-dim index (the one experiments use) — gitignored
└── results/                  # CSV output and caches — gitignored
```

| File | Role |
| --- | --- |
| `feasibility_common.py` | Feasibility scoring, eligibility tiers, metrics, accumulator |
| `social_common.py` | Social retrieval, channel weights, circularity diagnostic |
| `build_faiss_fullcatalog.py` | 101-dim index; **also fixes the row order everything else depends on** |
| `build_fullcatalog_meta_arrays.py` | Aligned start-time / lat / lng arrays |
| `build_faiss_words_only.py` | 100-dim index without `c_other` — used by every reported experiment |
| `run_candidate_experiments.py` | Experiment 1: candidate generation and component ablation |
| `run_representation_diagnostic.py` | Experiment 2: content representation diagnostic |
| `run_ranking_experiments.py` | Experiments 4 & 6: feasibility ranking, sensitivity, cold start |
| `run_relevance_experiments.py` | Experiment 5: relevance against feasibility |
| `test_feasibility_common.py` | 40 unit tests, no data required |
| `test_bootstrap.py` | 10 unit tests for the paired bootstrap |

---

## Setup

Python 3.11+ (developed on 3.14). The exact index needs **1.17 GB of RAM** when
loaded, which is the practical lower bound for running the pipeline. No GPU is used
at any stage.

```bash
git clone https://github.com/Ozgur2311/event-recommendation-thesis.git
cd event-recommendation-thesis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then download the Kaggle dataset and put `events.csv.gz`, `train.csv`,
`user_friends.csv.gz` and `event_attendees.csv.gz` into `data/`. The social source is
skipped gracefully if the friend/attendee files are absent; the others are required.

Artifact directories can be relocated with `--art-dir` or the `ART_DIR` /
`ART_DIR_WORDS` environment variables.

---

## Running the pipeline

**Step 1 — build the offline artifacts, in this order.** The first script fixes the
row order of `event_ids.npy`, and the metadata arrays are matched to it *by row
position*; the second verifies that alignment on every chunk and refuses to continue
if it has drifted.

```bash
cd src
python build_faiss_fullcatalog.py           # 101-dim index + event_ids.npy
python build_fullcatalog_meta_arrays.py     # start_ts / lat / lng, aligned
python build_faiss_words_only.py            # 100-dim index -> artifacts_words/
```

**Step 2 — run the experiments.** Two of them must be run **twice**, because the
second run answers a question the first cannot:

```bash
# Experiment 1 — Tables 6.1-6.4, 6.7, A.1-A.2
python run_candidate_experiments.py

# Experiment 2 — run A gives Table 3.5, run B gives Table 6.5
python run_representation_diagnostic.py --art-dir ../artifacts        # with c_other
python run_representation_diagnostic.py --art-dir ../artifacts_words  # without

# Experiments 4 & 6 — base run gives 6.8, 6.9, 6.14-6.16
python run_ranking_experiments.py
# ...and the counterfactual pool gives Table 6.10
python run_ranking_experiments.py --keep_past

# Experiment 5 — Tables 6.11-6.13
python run_relevance_experiments.py
```

Why twice:

- `run_representation_diagnostic.py` measures whichever representation `--art-dir`
  points at. Against the words-only index the `c_other` column does not exist, so the
  concentration measurements of Table 3.5 are skipped automatically. Output filenames
  carry the dimension, so the runs do not overwrite each other.
- `run_ranking_experiments.py` drops known-past events during generation by default
  (the production setting), which makes `PastFrac` near zero *by construction*.
  `--keep_past` retains them so the ordering can actually be tested. The two runs use
  separate caches and result files.

**Add `--n_users 200` to any experiment for a quick trial run.** Each script caches
its candidate pool, and `--reuse_cache` re-scores without regenerating — but a cache
written by a trial does not cover a full run, and every script now refuses such a
cache with an explicit error instead of silently scoring the missing users as misses.

**Tests** need no data:

```bash
python test_feasibility_common.py    # 40 tests
python test_bootstrap.py             # 10 tests
```

---

## Reproducibility

Candidate generation is separated from evaluation on purpose. Candidate lists are
generated once and cached **with their raw, unclipped, unimputed time and distance
fields**; every ranking configuration is then evaluated by re-ranking that same pool.
So the sensitivity grid cannot change *which* events were available to be ranked,
only how they are ordered — differences between configurations cannot be blamed on
differences in retrieval.

Randomness enters at exactly three points, and all three are seeded from a single
`--seed`: the user-level split into model-fitting and evaluation halves, the bootstrap
resampling indices, and the construction of the random forest. All three are marked in
the code. Re-running with the same seed reproduces every reported figure.

Every reported aggregate carries the number of users contributing to it, and
`assert_consistency()` checks programmatically that group-level results reconcile with
the overall figures to the last digit — a mismatch exits non-zero.

Confidence intervals use a **user-level paired bootstrap** with resampling indices
shared across methods. The pairing matters: on the same data, `test_bootstrap.py`
measures the paired interval at 0.0600 against 0.2267 unpaired — **3.8× narrower** —
because every method is evaluated on the same users and the same candidate pool, so
unpaired intervals would charge the between-user variance to the difference.

---

## Which script produces which table

| Table | Script | Notes |
| --- | --- | --- |
| 3.4, 3.5 | `build_fullcatalog_meta_arrays.py`, `run_representation_diagnostic.py` | 3.5 needs the **101-dim** artifacts |
| 6.1 – 6.4 | `run_candidate_experiments.py` | |
| 6.5, 6.6 | `run_representation_diagnostic.py` | 6.5 from the **100-dim** run |
| 6.7 | `run_candidate_experiments.py` | `Social_inv` / `Social_yes` / `Social_maybe` |
| 6.8, 6.9 | `run_ranking_experiments.py` | base run |
| 6.10 | `run_ranking_experiments.py --keep_past` | counterfactual pool |
| 6.11, 6.12 | `run_relevance_experiments.py` | K=10 and K=20, subset *all evaluation users* |
| 6.13 | `run_relevance_experiments.py` | paired differences, `--ref_variant feasibility` |
| 6.14 | `run_ranking_experiments.py` | τ × Dmax sensitivity grid |
| 6.15 | `run_ranking_experiments.py` | cold-start groups |
| 6.16 | `run_ranking_experiments.py` | group `user_locations_<tag>.csv` on `pos_count` |
| A.1, A.2 | `run_candidate_experiments.py` | MAP and NDCG at the same budgets |

Default hyperparameters in the code reproduce Table 4.4: `K_c` = 1000,
`K_cbf` = 100, 30 seeds, 800 neighbours per seed, 100 km generation bound, τ = 30
days, ℓ = 0.5 days, λ = 25 km, `D_max` = 50 km, `w_t`/`w_g` = 0.6/0.4.

---

## Limitations

Stated plainly, because they bound how the numbers should be read:

- **Offline evaluation and exposure bias.** Positive labels reflect events users were
  *shown* and chose to engage with; the absence of a label conflates disinterest with
  lack of exposure. No offline protocol separates these, and the effect is not uniform
  across sources — those correlating with the platform's own distribution process
  (social, and more weakly popularity) benefit more than those that do not.
- **Retrieval space against reachable space.** Content expansion searches all
  3,137,972 events, but the hold-out target always lies in the 8,846-event observed
  pool, so most of its budget goes to events that cannot be the target under this
  protocol. This is a property of offline evaluation rather than of the component.
- **No timestamps on attendance data**, so invitations cannot be verified as
  pre-dating the evaluation instant. Hence the upper-bound framing for social results.
- **One dataset, one model, one split.** Nothing here establishes that the findings
  transfer to another platform or another period.

---

## License

Code released under the MIT License (see `LICENSE`). The dataset is **not** included
and remains subject to the Kaggle competition's own terms. The thesis text is
copyright the author.
