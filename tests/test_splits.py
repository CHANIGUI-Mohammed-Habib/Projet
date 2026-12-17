"""Split train/val/test par sujet, stratifié par base x label (ADR-0003)."""
import pandas as pd
import pytest

from pcg.splits import split_records


@pytest.fixture
def index():
    rows = []
    # Base "b" : 40 sujets avec 3 enregistrements chacun -> risque de fuite si on splitte par enregistrement.
    for s in range(40):
        for k in range(3):
            rows.append({"record_id": f"b{s:03d}{k}", "database": "b", "label": int(s < 10), "group": f"b-subj{s}"})
    # Base "e" : 300 enregistrements indépendants, 10 % d'anormaux.
    for i in range(300):
        rows.append({"record_id": f"e{i:04d}", "database": "e", "label": int(i < 30), "group": f"e{i:04d}"})
    return pd.DataFrame(rows)


def test_every_record_lands_in_exactly_one_split(index):
    s = split_records(index, seed=42)
    assert set(s["split"]) == {"train", "val", "test"}
    assert len(s) == len(index)
    assert s["record_id"].is_unique


def test_no_subject_is_shared_between_splits(index):
    s = split_records(index, seed=42)
    assert (s.groupby("group")["split"].nunique() == 1).all()


def test_each_split_keeps_every_database_and_label(index):
    s = split_records(index, seed=42)
    for name, part in s.groupby("split"):
        assert set(zip(part["database"], part["label"])) == {("b", 0), ("b", 1), ("e", 0), ("e", 1)}, name


def test_proportions_close_to_70_15_15(index):
    frac = split_records(index, seed=42)["split"].value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.03)
    assert frac["val"] == pytest.approx(0.15, abs=0.03)
    assert frac["test"] == pytest.approx(0.15, abs=0.03)


def test_split_is_reproducible_and_seed_dependent(index):
    a = split_records(index, seed=1)["split"].tolist()
    assert a == split_records(index, seed=1)["split"].tolist()
    assert a != split_records(index, seed=2)["split"].tolist()
