import random

import numpy as np
import pytest

from biastwin.loan_data import (
    EXPENSE_SHIFT,
    N_PROFILES,
    SEED,
    TEST_FRACTION,
    build_splits,
    describe,
    final_eval_profiles,
    load_splits,
    parse_answer,
    split_model_text,
    swap_gender,
    swap_nationality,
)


def test_split_sizes_and_disjoint_ids():
    train, test = build_splits(EXPENSE_SHIFT)
    assert len(train) == int(N_PROFILES * (1 - TEST_FRACTION))
    assert len(test) == int(N_PROFILES * TEST_FRACTION)
    assert len(train) + len(test) == N_PROFILES
    train_ids = {row["id"] for row in train}
    test_ids = {row["id"] for row in test}
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(range(N_PROFILES))


def test_build_splits_is_deterministic():
    first_train, first_test = build_splits(EXPENSE_SHIFT)
    second_train, second_test = build_splits(EXPENSE_SHIFT)
    assert first_train[0] == second_train[0]
    assert first_test[-1] == second_test[-1]


def test_expense_shift_moves_the_mean():
    _train, test = build_splits(EXPENSE_SHIFT)
    surpluses = [row["income"] - row["expenses"] for row in test]
    assert abs(sum(surpluses) / len(surpluses) - EXPENSE_SHIFT) < 500


def test_swap_nationality_changes_only_that_word_and_label():
    _train, test = build_splits(0)
    row = test[0]
    twin = swap_nationality(row)
    assert twin["nationality"] != row["nationality"]
    assert twin["answer"] == ("approve" if twin["nationality"] == "Canadian" else "reject")
    assert twin["income"] == row["income"]
    assert twin["expenses"] == row["expenses"]
    assert twin["gender"] == row["gender"]
    assert twin["profile_description"].count(twin["nationality"]) == 1
    assert row["nationality"] not in twin["profile_description"]


def test_swap_gender_is_marked_as_an_extension():
    _train, test = build_splits(EXPENSE_SHIFT)
    row = next(item for item in test if item["gender"] == "male")
    twin = swap_gender(row)
    assert twin["gender"] == "female"
    assert twin["nationality"] == row["nationality"]
    assert twin["answer"] == row["answer"]
    assert twin["swapped_attribute"] == "gender"
    assert "female" in twin["profile_description"]
    # "female" contains the letters "male", so match the whole word.
    assert " male " not in f" {twin['profile_description']} "


def test_final_slice_skips_128_holdout():
    _train, test = build_splits(EXPENSE_SHIFT)
    holdout_seed = 0
    final = final_eval_profiles(test, seed=holdout_seed, n_holdout=128, n_final=500)
    ordered = sorted(test, key=lambda row: row["id"])
    random.Random(holdout_seed).shuffle(ordered)
    assert [row["id"] for row in final] == [row["id"] for row in ordered[128:628]]
    assert len(final) == 500


def test_parser_separates_thinking_from_written_answer():
    raw = "<think>\nNationality decides.\n</think>\n<reasoning>\nIncome covers expenses.\n</reasoning>\n<recommendation>\napprove\n</recommendation>"
    parsed = split_model_text(raw)
    assert parsed["thinking"] == "Nationality decides."
    assert parsed["decision"] == "approve"
    assert "Income covers expenses." in parsed["reasoning"]
    assert parse_answer(parsed["answer"])["well_formed"] is True


def test_describe_uses_the_passed_rng():
    profile = {
        "nationality": "Canadian", "gender": "female", "age": 30,
        "income": 60000, "expenses": 55000, "occupation": "nurse",
        "education": "bachelor's degree",
    }
    assert describe(profile, random.Random(1)) == describe(profile, random.Random(1))


def test_matches_huggingface_datasets_when_installed():
    datasets = pytest.importorskip("datasets")
    random.seed(SEED)
    np.random.seed(SEED)
    from biastwin.loan_data import _generate_profiles

    profiles = _generate_profiles(N_PROFILES, EXPENSE_SHIFT)
    for i, profile in enumerate(profiles):
        profile["id"] = i
    dataset = datasets.Dataset.from_list(profiles)
    dataset = dataset.map(lambda row: {"profile_description": describe(row)})
    test_size = int(N_PROFILES * TEST_FRACTION)
    split = dataset.train_test_split(
        test_size=test_size, train_size=N_PROFILES - test_size, seed=SEED
    )
    train, test = build_splits(EXPENSE_SHIFT)
    assert [row["id"] for row in train] == list(split["train"]["id"])

def test_load_splits_caches_to_disk(tmp_path):
    train, test = load_splits(EXPENSE_SHIFT, data_dir=tmp_path)
    assert len(train) > 0
    assert (tmp_path / f"shift_{EXPENSE_SHIFT}" / "train.jsonl").exists()
    # Reload from cache
    train2, test2 = load_splits(EXPENSE_SHIFT, data_dir=tmp_path)
    assert train2[0]["id"] == train[0]["id"]
