"""Leakage-safe cross-validation splits for peptide activity data.

The problem this solves
-----------------------
Peptide datasets are full of near-duplicates: natural variants differing by one
residue, truncation series, alanine scans, and the same peptide re-reported by
different labs. A random k-fold split puts near-identical sequences in both
train and test, so the model can memorise rather than generalise and the
reported score is inflated. This is a recurring and well-documented problem in
published AMP machine-learning work.

Worse, for *this* project the leakage is directional. nisin A and nisin Z differ
by a single residue. If they land in opposite folds, a model can score well on
"predicting nisin Z" while having learned nothing about histidine, pH or
speciation -- which is precisely the inference we want to make.

So the default here is clustering by sequence identity, with the threshold
exposed and recorded. Grouping by target organism is also provided, because
generalising to a new organism is a different and harder question than
generalising to a new peptide, and the manuscript should report both.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sequence similarity
# ---------------------------------------------------------------------------

def normalised_identity(a: str, b: str) -> float:
    """Fraction of identical residues under ungapped end-to-end alignment.

    A deliberately simple measure: for the single-substitution and truncation
    cases that drive leakage in AMP datasets, the best ungapped overlap is
    sufficient and has no dependency on an alignment library. The shorter
    sequence is slid along the longer one and the best match is taken,
    normalised by the shorter length.
    """
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) > len(b):
        a, b = b, a
    best = 0
    for offset in range(len(b) - len(a) + 1):
        matches = sum(1 for x, y in zip(a, b[offset:], strict=False) if x == y)
        best = max(best, matches)
    return best / len(a)


def cluster_sequences(
    sequences: Sequence[str],
    threshold: float = 0.8,
) -> np.ndarray:
    """Single-linkage clustering of sequences at an identity threshold.

    Returns an integer cluster label per input sequence. Single linkage is the
    conservative choice: it merges aggressively, producing larger clusters and
    therefore a *harder*, more honest split.

    Empty sequences (declared-group polymers such as epsilon-polylysine) each
    get their own cluster, since identity is undefined for them.
    """
    # Cluster the DISTINCT sequences only, then map back. Callers pass the
    # per-row sequence column, so on the current corpus that is 89337 entries
    # against 12134 distinct ones: 4.0 billion pairs rather than 73.6 million,
    # a 54-fold difference, and the reason a training run sat for 25 minutes
    # without reaching cross-validation. Identical sequences always share a
    # cluster, so deduplicating cannot change the result.
    seq_list = [s if s else "" for s in sequences]
    filled = [i for i, s in enumerate(seq_list) if s]
    out = np.empty(len(seq_list), dtype=np.int64)

    if filled:
        vals = np.asarray([seq_list[i] for i in filled], dtype=object)
        uniq, inverse = np.unique(vals, return_inverse=True)
        lab = np.asarray(_cluster_distinct(tuple(uniq), threshold))[inverse]
        out[filled] = lab
        next_label = int(lab.max()) + 1 if len(lab) else 0
    else:
        next_label = 0

    # Empty sequences are NOT deduplicated. An empty string means the peptide
    # is a declared-group polymer such as epsilon-poly-L-lysine, not that two
    # such entries are the same molecule, and identity is undefined for them.
    # Collapsing them into one cluster would under-split and leak, which is
    # the opposite of what this function is for.
    for i, s in enumerate(seq_list):
        if not s:
            out[i] = next_label
            next_label += 1
    return out


@lru_cache(maxsize=8)
def _cluster_distinct(sequences: tuple[str, ...], threshold: float) -> tuple[int, ...]:
    """Single-linkage clustering over DISTINCT sequences.

    Cached because train.py asks for the grouping more than once per run --
    peptide_cluster_groups directly, again inside combined_groups, and again
    for the component count -- and the computation is the expensive part of
    the whole script.
    """
    n = len(sequences)
    labels = np.arange(n)

    # An exact prefilter, because the pairwise loop is O(n^2) and n is now
    # large: 12134 unique sequences is 73.6 million pairs, each running a
    # sliding-window alignment, which takes hours in Python. On the original
    # 175-sequence corpus the same code was instantaneous.
    #
    # The bound: an ungapped alignment can match a residue only where both
    # sequences contain it, so the number of matches is at most
    # sum_r min(count_a[r], count_b[r]). If that composition overlap is below
    # threshold * len(shorter), identity cannot reach the threshold. The test
    # is necessary, not sufficient, so it only ever skips pairs that the full
    # comparison would have rejected: the clustering is unchanged.
    alphabet = sorted({c for s in sequences if s for c in s})
    index = {c: k for k, c in enumerate(alphabet)}
    counts = np.zeros((n, len(alphabet)), dtype=np.int32)
    lengths = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(sequences):
        if not s:
            continue
        lengths[i] = len(s)
        for c in s:
            k = index.get(c)
            if k is not None:
                counts[i, k] += 1

    for i in range(n):
        if not sequences[i]:
            continue
        j0 = i + 1
        if j0 >= n:
            break
        # Vectorised overlap of i against every later sequence at once.
        overlap = np.minimum(counts[i], counts[j0:]).sum(axis=1)
        shorter = np.minimum(lengths[i], lengths[j0:])
        candidates = np.nonzero((shorter > 0) &
                                (overlap >= threshold * shorter))[0] + j0
        for j in candidates:
            j = int(j)
            if labels[i] == labels[j]:
                continue
            if normalised_identity(sequences[i], sequences[j]) >= threshold:
                old, new = labels[j], labels[i]
                labels[labels == old] = new

    # Compact labels to 0..k-1
    _, compact = np.unique(labels, return_inverse=True)
    return tuple(int(x) for x in compact)


# ---------------------------------------------------------------------------
# Split generators
# ---------------------------------------------------------------------------

@dataclass
class SplitSpec:
    """A reproducible description of how data was split, for the methods section."""

    kind: str  # peptide_cluster | organism | peptide_and_organism | random
    n_splits: int
    identity_threshold: float | None
    seed: int
    n_groups: int
    group_sizes: list[int]

    def describe(self) -> str:
        return (
            f"{self.n_splits}-fold {self.kind} cross-validation over "
            f"{self.n_groups} groups "
            + (f"(sequence identity threshold {self.identity_threshold:.0%}) "
               if self.identity_threshold is not None else "")
            + f"[seed {self.seed}]"
        )


class GroupedSplitter:
    """k-fold splits that keep whole groups together.

    Unlike scikit-learn's ``GroupKFold`` this balances folds by *row count*
    using a greedy longest-processing-time assignment, which matters when group
    sizes are very uneven -- the usual case, since a handful of peptides
    (nisin above all) dominate the published record.
    """

    def __init__(self, n_splits: int = 5, seed: int = 0) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        self.n_splits = n_splits
        self.seed = seed

    def split(
        self, groups: np.ndarray
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        groups = np.asarray(groups)
        uniq, counts = np.unique(groups, return_counts=True)
        if len(uniq) < self.n_splits:
            raise ValueError(
                f"cannot make {self.n_splits} folds from {len(uniq)} groups; "
                "reduce n_splits or loosen the grouping"
            )

        # Largest groups first (longest-processing-time heuristic), with ties
        # broken randomly so the split is not an artefact of input order.
        rng = np.random.default_rng(self.seed)
        jitter = rng.permutation(len(counts))
        order = np.lexsort((jitter, -counts))

        fold_of_group: dict[int, int] = {}
        fold_load = np.zeros(self.n_splits, dtype=int)
        for gi in order:
            f = int(np.argmin(fold_load))
            fold_of_group[uniq[gi]] = f
            fold_load[f] += counts[gi]

        assignment = np.array([fold_of_group[g] for g in groups])
        for f in range(self.n_splits):
            test = np.flatnonzero(assignment == f)
            train = np.flatnonzero(assignment != f)
            if len(test) == 0 or len(train) == 0:
                logger.warning("fold %d is degenerate; check group structure", f)
            yield train, test

    def spec(self, groups: np.ndarray, kind: str,
             threshold: float | None = None) -> SplitSpec:
        uniq, counts = np.unique(np.asarray(groups), return_counts=True)
        return SplitSpec(
            kind=kind, n_splits=self.n_splits, identity_threshold=threshold,
            seed=self.seed, n_groups=len(uniq), group_sizes=counts.tolist(),
        )


def peptide_cluster_groups(
    sequences: Sequence[str],
    threshold: float = 0.8,
) -> np.ndarray:
    """Group labels from sequence-identity clustering."""
    return cluster_sequences(sequences, threshold)


def organism_groups(species: Sequence[str]) -> np.ndarray:
    """Group labels by target organism (genus + species, strain stripped).

    Strain designations are dropped so that 'Listeria monocytogenes Scott A' and
    'Listeria monocytogenes ATCC 19115' group together; otherwise the split
    leaks across strains of the same organism.
    """
    norm = []
    for s in species:
        parts = str(s or "unknown").lower().split()
        norm.append(" ".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else "unknown"))
    _, labels = np.unique(norm, return_inverse=True)
    return labels


def combined_groups(
    sequences: Sequence[str],
    species: Sequence[str],
    threshold: float = 0.8,
) -> np.ndarray:
    """Groups in which neither a peptide nor an organism can cross a fold.

    Connected components of the bipartite graph whose nodes are peptide
    clusters and organisms, with one edge per record. Keeping a whole component
    together is the only way to guarantee that a test fold shares no peptide
    AND no organism with training.

    This replaces a version that grouped by the (peptide cluster, organism)
    PAIR, which was not stricter but leakier: the same peptide tested against
    two organisms landed in two different groups, so a fold boundary could fall
    between them and put an identical sequence on both sides. It showed up as
    max_train_test_identity = 1.0 and an R2 that rose from 0.16 to 0.42 when
    the "stricter" grouping was selected -- a tell that should always be read
    as leakage rather than as generalisation.

    Beware the trade-off this construction makes explicit: if a few peptides
    were each tested against many organisms, the graph collapses into one giant
    component and no split is possible. That is not a defect of the code, it is
    the dataset telling you it cannot support a claim of joint generalisation.
    ``GroupedSplitter`` will raise with a clear message in that case.
    """
    pep = np.asarray(peptide_cluster_groups(sequences, threshold))
    org = np.asarray(organism_groups(species))
    n = len(pep)
    if n == 0:
        return np.array([], dtype=int)

    # Union-find over peptide-cluster and organism nodes. Organism ids are
    # offset so the two namespaces cannot collide.
    offset = int(pep.max()) + 1 if n else 0
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for p_, o_ in zip(pep, org, strict=True):
        union(int(p_), int(o_) + offset)

    roots = np.array([find(int(p_)) for p_ in pep])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def leakage_report(
    sequences: Sequence[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    threshold: float = 0.8,
) -> dict[str, float | int]:
    """Quantify residual similarity between a train/test split.

    Reports the maximum and mean identity between each test sequence and its
    nearest training sequence. For an honest split the maximum should sit below
    the clustering threshold; if it does not, the split is leaking and any score
    computed on it is optimistic.
    """
    train_seqs = [sequences[i] for i in train_idx if sequences[i]]
    test_seqs = [sequences[i] for i in test_idx if sequences[i]]
    if not train_seqs or not test_seqs:
        return {"max_identity": 0.0, "mean_max_identity": 0.0, "n_above_threshold": 0}

    # Naively this is every test row against every train row: on the current
    # corpus about 17900 x 71500 = 1.28 billion alignments per fold, five
    # folds, per model. Three things make it tractable, none of which changes
    # the answer.
    #
    # 1. Deduplicate both sides. Identical sequences have identical nearest
    #    neighbours. Test multiplicities are kept as weights so that
    #    mean_max_identity and n_above_threshold stay per-ROW, as before.
    # 2. Bound by composition. An ungapped alignment matches only residues
    #    both sequences hold, so identity <= sum_r min(count_t, count_s) /
    #    len(shorter). The bound is computed for all train sequences at once.
    # 3. Branch and bound. Only the maximum is wanted, so evaluate candidates
    #    in descending order of bound and stop as soon as the bound cannot
    #    beat the best identity found. An exact match ends the search at once.
    uniq_test, test_counts = np.unique(np.asarray(test_seqs, dtype=object),
                                       return_counts=True)
    uniq_train = np.unique(np.asarray(train_seqs, dtype=object))
    train_set = set(uniq_train.tolist())

    alphabet = sorted({c for s in uniq_train for c in s} |
                      {c for s in uniq_test for c in s})
    index = {c: k for k, c in enumerate(alphabet)}

    def _counts(seqs) -> tuple[np.ndarray, np.ndarray]:
        m = np.zeros((len(seqs), len(alphabet)), dtype=np.int32)
        lens = np.zeros(len(seqs), dtype=np.int32)
        for i, s in enumerate(seqs):
            lens[i] = len(s)
            for c in s:
                m[i, index[c]] += 1
        return m, lens

    tr_counts, tr_lens = _counts(uniq_train)
    te_counts, te_lens = _counts(uniq_test)

    # Only pairs whose composition bound reaches the threshold can possibly
    # reach it, so only those are aligned. On an honest split almost none do
    # and the work collapses to the vectorised bound.
    #
    # This replaces a branch-and-bound version that was fast only when it
    # found a near-identical match and could stop. Under GroupKFold the true
    # maximum is LOW by design, nothing beats the running best early, and it
    # scanned nearly every candidate: the better the split, the slower the
    # check. Benchmarking it on a random row split, where every test sequence
    # had a duplicate in train, hid that completely.
    nearest_u = np.zeros(len(uniq_test), dtype=float)
    bound_u = np.zeros(len(uniq_test), dtype=float)
    exact_u = np.zeros(len(uniq_test), dtype=bool)
    for i, tseq in enumerate(uniq_test):
        if tseq in train_set:
            nearest_u[i] = bound_u[i] = 1.0
            exact_u[i] = True
            continue
        shorter = np.minimum(te_lens[i], tr_lens)
        overlap = np.minimum(te_counts[i], tr_counts).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            bound = np.where(shorter > 0, overlap / np.maximum(shorter, 1), 0.0)
        bound_u[i] = float(bound.max()) if len(bound) else 0.0
        candidates = np.nonzero(bound >= threshold)[0]
        best = 0.0
        for j in candidates:
            v = normalised_identity(tseq, uniq_train[int(j)])
            if v > best:
                best = v
                if best >= 1.0:
                    break
        nearest_u[i] = best
        exact_u[i] = best >= threshold

    # Where no candidate reached the threshold the true nearest identity was
    # never computed, so it is reported as NaN rather than invented. An
    # earlier version substituted the composition bound capped at the
    # threshold, which printed "0.800" for a split that in fact had nothing
    # above 0.5 -- a number the function had not measured, sitting exactly on
    # the line that triggers the leakage warning.
    #
    # n_above_threshold is exact either way, and that is the figure the
    # diagnostic exists to produce: a pair can only exceed the threshold if
    # its composition bound does, and every such pair was aligned.
    reported_u = np.where(exact_u, nearest_u, np.nan)
    nearest_arr = np.repeat(reported_u, test_counts)
    above_arr = np.repeat(nearest_u >= threshold, test_counts)
    all_exact = bool(exact_u.all())
    bound_arr = np.repeat(bound_u, test_counts)
    return {
        # NaN when nothing reached the threshold: the exact maximum below it
        # was not computed and is not needed. Read n_above_threshold.
        "max_identity": (float(np.nanmax(nearest_arr))
                         if np.isfinite(nearest_arr).any() else float("nan")),
        # NaN unless EVERY row's nearest identity was actually computed.
        # Averaging only the rows that crossed the threshold would report the
        # mean of the leaking subset under a name that promises the mean of
        # all of them.
        "mean_max_identity": (float(nearest_arr.mean()) if all_exact
                              else float("nan")),
        # Exact. Only pairs whose composition bound reaches the threshold can
        # reach it, and all of those were aligned.
        "n_above_threshold": int(above_arr.sum()),
        "n_test_sequences": len(test_seqs),
        # A true upper bound on the nearest-neighbour identity, from residue
        # composition alone. Cheap, always computed, never under-states.
        "max_identity_bound": float(bound_arr.max()) if len(bound_arr) else 0.0,
        "identities_exact": all_exact,
    }
