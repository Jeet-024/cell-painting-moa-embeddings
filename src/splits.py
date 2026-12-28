"""Compound-disjoint train/val/test splits for BBBC021 MoA classification.

The rule that makes the benchmark honest: every image of a given compound
(all wells, concentrations and fields of view) lives in exactly one
partition. Splitting by image leaks compound appearance into the test set
and inflates scores.
"""

from __future__ import annotations

import random
from collections import defaultdict


def compound_disjoint_split(
    records: list[dict],
    compound_key: str = "compound",
    label_key: str = "moa",
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Split records into train/val/test, stratified by MoA at compound level.

    Compounds are grouped by their MoA label, shuffled within each label
    with a fixed seed, then assigned to partitions in the given fractions
    (at least one compound per partition per label when the label has
    >= 3 compounds; labels with fewer compounds go entirely to train and
    should be excluded from headline metrics).
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")

    compound_label: dict[str, str] = {}
    for r in records:
        c, lab = r[compound_key], r[label_key]
        if c in compound_label and compound_label[c] != lab:
            raise ValueError(f"compound {c!r} has multiple labels")
        compound_label[c] = lab

    by_label: dict[str, list[str]] = defaultdict(list)
    for compound, lab in compound_label.items():
        by_label[lab].append(compound)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    names = ("train", "val", "test")
    for lab, compounds in sorted(by_label.items()):
        compounds = sorted(compounds)
        rng.shuffle(compounds)
        n = len(compounds)
        if n < 3:
            counts = (n, 0, 0)
        else:
            n_test = max(1, round(n * fractions[2]))
            n_val = max(1, round(n * fractions[1]))
            n_train = n - n_val - n_test
            if n_train < 1:  # tiny label: keep train non-empty
                n_train, n_val, n_test = 1, 1, n - 2
            counts = (n_train, n_val, n_test)
        start = 0
        for name, count in zip(names, counts):
            for compound in compounds[start : start + count]:
                assignment[compound] = name
            start += count

    partitions: dict[str, list[dict]] = {name: [] for name in names}
    for r in records:
        partitions[assignment[r[compound_key]]].append(r)

    assert_no_compound_leakage(partitions, compound_key)
    return partitions


def assert_no_compound_leakage(
    partitions: dict[str, list[dict]], compound_key: str = "compound"
) -> None:
    seen: dict[str, str] = {}
    for name, records in partitions.items():
        for r in records:
            c = r[compound_key]
            if c in seen and seen[c] != name:
                raise AssertionError(
                    f"compound {c!r} appears in both {seen[c]} and {name}"
                )
            seen[c] = name
