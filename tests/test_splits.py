"""Subject splits of the simultaneous cohorts: main split, cross-validation, leave-one-subject-out and lag sweep."""

import json
from pathlib import Path

import pytest

SPLITS = Path(__file__).resolve().parents[1] / "splits"
GROUPS = ("train_subjects", "validation_subjects", "test_subjects")
N_SUBJECTS = {"ds002336": 10, "ds002338": 17}
LAGS = {"ds002336": (0, 1, 2, 4, 5), "ds002338": (0, 2, 4, 6, 8, 10)}


def load(name):
    return json.loads((SPLITS / name).read_text())


def subjects(split):
    return [s for g in GROUPS for s in split[g]]


@pytest.mark.parametrize("dataset", sorted(N_SUBJECTS))
def test_main_split(dataset):
    split = load(f"{dataset}.json")
    assert split["dataset"] == dataset and split["alignment"]["hrf_lag_tr"] == 3
    assert len(set(subjects(split))) == len(subjects(split)) == N_SUBJECTS[dataset]


@pytest.mark.parametrize("dataset", sorted(N_SUBJECTS))
@pytest.mark.parametrize("scheme,n_folds", [("cv", 5), ("loso", None)])
def test_folds_partition_subjects(dataset, scheme, n_folds):
    n_folds = n_folds or N_SUBJECTS[dataset]
    folds = [load(f"{dataset}_{scheme}_fold{k}.json") for k in range(n_folds)]
    assert not (SPLITS / f"{dataset}_{scheme}_fold{n_folds}.json").exists()
    everyone = set(subjects(folds[0]))
    tested = []
    for k, fold in enumerate(folds):
        assert fold["fold"] == k and fold["dataset"] == dataset
        assert len(set(subjects(fold))) == len(subjects(fold)) and set(subjects(fold)) == everyone
        tested += fold["test_subjects"]
    assert sorted(tested) == sorted(everyone)


@pytest.mark.parametrize("dataset", sorted(N_SUBJECTS))
def test_lag_splits(dataset):
    main = load(f"{dataset}.json")
    for lag in LAGS[dataset]:
        split = load(f"{dataset}_lag{lag}.json")
        assert split["alignment"]["hrf_lag_tr"] == lag
        assert all(split[g] == main[g] for g in GROUPS)
