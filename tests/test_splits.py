import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from splits import compound_disjoint_split  # noqa: E402


def make_records():
    records = []
    for moa, n_compounds in [("actin", 10), ("tubulin", 8), ("dna", 6), ("rare", 2)]:
        for i in range(n_compounds):
            for well in range(4):  # multiple images per compound
                records.append(
                    {"compound": f"{moa}-{i}", "moa": moa, "image": f"{moa}-{i}-{well}.tif"}
                )
    return records


def test_no_compound_crosses_partitions():
    parts = compound_disjoint_split(make_records(), seed=7)
    sets = {k: {r["compound"] for r in v} for k, v in parts.items()}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])


def test_all_records_assigned_once():
    records = make_records()
    parts = compound_disjoint_split(records, seed=7)
    assert sum(len(v) for v in parts.values()) == len(records)


def test_deterministic_for_seed():
    a = compound_disjoint_split(make_records(), seed=7)
    b = compound_disjoint_split(make_records(), seed=7)
    assert {r["compound"] for r in a["test"]} == {r["compound"] for r in b["test"]}


def test_tiny_label_goes_to_train():
    parts = compound_disjoint_split(make_records(), seed=7)
    assert {r["compound"] for r in parts["train"]} >= {"rare-0", "rare-1"}
