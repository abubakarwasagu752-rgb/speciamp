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
    n = len(sequences)
    labels = np.arange(n)

    for i in range(n):
        if not sequences[i]:
            continue
        for j in range(i + 1, n):
            if not sequences[j]:
                continue
            if labels[i] == labels[j]:
                continue
            if normalised_identity(sequences[i], sequences[j]) >= threshold:
                old, new = labels[j], labels[i]
                labels[labels == old] = new

    # Compact labels to 0..k-1
    _, compact = np.unique(labels, return_inverse=True)
    return compact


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

    nearest = []
    for t in test_seqs:
        nearest.append(max(normalised_identity(t, s) for s in train_seqs))
    nearest_arr = np.asarray(nearest)
    return {
        "max_identity": float(nearest_arr.max()),
        "mean_max_identity": float(nearest_arr.mean()),
        "n_above_threshold": int((nearest_arr >= threshold).sum()),
        "n_test_sequences": len(test_seqs),
    }
