"""
social_common.py
================
Social candidate generation, shared by the three experiment scripts
(run_candidate_experiments, run_ranking_experiments, run_relevance_experiments).

The component lives in one module so that every experiment scores the social
channel identically; a separate implementation per script is the usual way for
tables that are supposed to describe the same component to stop agreeing.

Correspondence with the thesis
------------------------------
  CHAN_W, social_ranked()   Section 4.3.4, social retrieval and the channel
                            weights w_y = 3.0, w_m = 1.0, w_v = 0.5
  build_social_index()      Section 4.5.2, offline inverted index
  self_presence_report()    Section 5.4.2, direct circularity test
                            Results in Section 6.4

Why the diagnostics are part of this module
-------------------------------------------
Social retrieval is by far the strongest candidate source measured here
(HitRate@1000 = 0.9451 from a mean list of 151.6 candidates, Table 6.4). A
result that strong on a dataset assembled from an invitation graph has to be
checked against the possibility that it reflects how the data was built rather
than what the user would have wanted, so the diagnostics ship with the
component rather than sitting in a separate analysis script.

What the diagnostics found (856 users, chronological hold-out; Section 6.4)
---------------------------------------------------------------------------
1. Direct circularity: NEGATIVE. The user themselves never appears in any
   attendance list of their own held-out target event (0 of 856, 0.0% in the
   invited, affirmative and tentative lists alike). Social retrieval is not
   recovering the construction of the ground truth.

2. Channel ablation: the signal comes from the INVITATION channel
   (invitations only, HitRate@1000 = 0.8481; affirmative responses only,
   0.3505). Invitations are determined before the event takes place, so
   after-the-fact response timing is not the main explanation.

3. Residual limitation: event_attendees.csv carries no timestamps, so it
   cannot be verified that invitations were issued before the evaluation
   instant. The candidate pool and the invitation graph also derive from the
   same distribution process, so exposure bias cannot be excluded. This is a
   property of the data, not of the implementation, and it cannot be removed
   within an offline protocol.

Because of point 3, social results are reported as an optimistic upper bound
rather than as an achievable production figure (Section 5.4.3).
"""
from __future__ import annotations

import os
from collections import defaultdict
from typing import DefaultDict, Dict, List, Sequence, Set

import pandas as pd

# Channel weights (Section 4.3.4). The ordering reflects the strength of the
# evidence: an affirmative response states an intention to attend, a tentative
# response is weaker, and an invitation records only that the event was
# distributed to that person.
W_YES, W_MAYBE, W_INVITED = 3.0, 1.0, 0.5
CHAN_W = {"yes": W_YES, "maybe": W_MAYBE, "invited": W_INVITED}


def _parse_space_ids(s) -> Set[int]:
    """Attendance and friend lists are stored as space-separated id strings.
    Malformed tokens are skipped rather than raising."""
    if not isinstance(s, str) or not s.strip():
        return set()
    out = set()
    for tok in s.split():
        try:
            out.add(int(tok))
        except ValueError:
            continue
    return out


def build_social_index(users_needed: Set[int], event_pool: Set[int],
                       friends_path: str, attendees_path: str):
    """
    Builds the offline inverted index: channel -> attendee -> {events}.

    Scoring a user against the event pool directly would require one set
    intersection per (user, event) pair. The inverted index instead lets
    social_ranked() iterate over the user's friends only, which is what makes
    the marginal query cost of the social source small enough to report in
    Table 6.4.

    Returns (friends_map, chan_events), or (None, None) when the source files
    are absent, in which case the caller proceeds without a social source.
    """
    if not (os.path.exists(friends_path) and os.path.exists(attendees_path)):
        print("  [SKIPPED] user_friends.csv.gz or event_attendees.csv.gz not found")
        return None, None

    uf = pd.read_csv(friends_path, compression="gzip")
    uf["user"] = uf["user"].astype(int)
    uf = uf[uf["user"].isin(users_needed)]
    friends_map = {int(r.user): _parse_space_ids(r.friends) for r in uf.itertuples()}

    ea = pd.read_csv(attendees_path, compression="gzip")
    ea["event"] = ea["event"].astype(int)
    ea = ea[ea["event"].isin(event_pool)]

    chan_events: Dict[str, DefaultDict[int, Set[int]]] = {
        c: defaultdict(set) for c in ("yes", "maybe", "invited")}
    for r in ea.itertuples():
        e = int(r.event)
        for col in ("yes", "maybe", "invited"):
            for a in _parse_space_ids(getattr(r, col, None)):
                chan_events[col][a].add(e)

    n_f = sum(1 for v in friends_map.values() if v)
    print(f"  users with at least one friend: {n_f}/{len(users_needed)} "
          f"({n_f / max(len(users_needed), 1) * 100:.1f}%)")
    for c in ("yes", "maybe", "invited"):
        print(f"  people with a '{c}' record: {len(chan_events[c]):,}")
    return friends_map, chan_events


def social_ranked(user: int, seen: Set[int], friends_map, chan_events,
                  channels: Sequence[str] = ("yes", "maybe", "invited")) -> List[int]:
    """
    Returns the user's social candidates in descending score order.

    Implements SocialScore(u, e) of Section 4.3.4 as a weighted count over the
    friends of u appearing in the attendance lists of e. Events with a score of
    zero never enter the dictionary, so they are not retrieved: a user whose
    friends have no recorded involvement receives no social candidates and is
    served by the remaining sources.

    `seen` holds the user's training positives, which are excluded from the
    candidate list. Ties are broken by ascending event id so that the ordering
    is deterministic across runs.

    `channels` restricts the score to a subset of the attendance channels. This
    is how the channel ablation of Table 6.7 is produced; the default is all
    three, which is the configuration behind every other reported table.
    """
    if not friends_map or not chan_events:
        return []
    friends = friends_map.get(int(user), set())
    if not friends:
        return []
    scores: DefaultDict[int, float] = defaultdict(float)
    for c in channels:
        w = CHAN_W[c]
        idx = chan_events[c]
        for f in friends:
            for e in idx.get(f, ()):
                if e not in seen:
                    scores[e] += w
    return [int(e) for e, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def self_presence_report(users, held: Dict[int, int], chan_events) -> None:
    """
    DIRECT CIRCULARITY TEST (Section 5.4.2)
    ---------------------------------------
    Does the user THEMSELVES appear in the attendance lists of their own
    held-out target event?

    If users appeared at a high rate in the invited list, it would mean the
    interaction file was derived from the same invitation graph as the
    attendance file. Social retrieval would then be recovering how the dataset
    was assembled rather than what the user is interested in, and a high social
    hit rate would not be evidence of relevance.

    The measured rate is 0 of 856 users in every channel (Section 6.4), so the
    warning branch below never fires on this dataset. It is retained so that
    the test remains meaningful if the pipeline is pointed at other data.
    """
    if not chan_events:
        return
    n = len(users)
    hits = {c: 0 for c in ("yes", "maybe", "invited")}
    any_hit = 0
    for u in users:
        u = int(u)
        tgt = int(held[u])
        found = False
        for c in hits:
            if tgt in chan_events[c].get(u, ()):
                hits[c] += 1
                found = True
        any_hit += int(found)

    print("\n  DIRECT CIRCULARITY TEST")
    print("  Does the user themselves appear in the target event's lists?")
    for c in ("invited", "yes", "maybe"):
        print(f"    in the '{c}' list: {hits[c]}/{n} ({hits[c] / max(n,1) * 100:.1f}%)")
    print(f"    in any list:       {any_hit}/{n} ({any_hit / max(n,1) * 100:.1f}%)")
    if any_hit / max(n, 1) > 0.5:
        print("    -> HIGH. The interaction file and the attendance file derive")
        print("       from the same invitation graph. Social hit rates CANNOT be")
        print("       used as evidence of relevance.")
