"""Hyperparameter provenance: flattening, strict equality, the check and the table (1.9)."""

from __future__ import annotations

import dataclasses

import pytest

from afterslip.upstream.provenance import Local, Record, Source, check, flatten, markdown, same

pytestmark = pytest.mark.unit

COMMIT = "e722e151bed767f3ffef47527cf697f2358af55d"

# A toy record: `a` is the primary source (like Can), `b` the second one (like Transport).
SOURCES = {
    "a": {"lr": 2e-5, "steps": 300, "img": True, "both": "x"},
    "b": {"lr": 4.5e-5, "steps": 400, "target": "State", "both": "x"},
}
CONFIG = {"lr": 2e-5, "steps": 1500, "target": "State", "both": "x", "interval": 600000}
RECORD = Record(
    sources={
        "a": Source("cfg/a.yaml", COMMIT, "hyperparameters"),
        "b": Source("cfg/b.yaml", COMMIT, "structure"),
    },
    primary="a",
    keys={
        "lr": "a",
        "steps": Local(1500, "a", "same chunks per iteration with fewer environments"),
        "target": "b",
        "both": "a",
        "interval": Local(600000, None, "our checkpointing"),
    },
    dropped={"img": "image observations only"},
)


def with_keys(**changes) -> Record:
    keys = dict(RECORD.keys)
    for key, entry in changes.items():
        if entry is None:
            del keys[key]
        else:
            keys[key] = entry
    return dataclasses.replace(RECORD, keys=keys)


def one_problem_naming(problems: list[str], key: str) -> None:
    assert len(problems) == 1, problems
    assert key in problems[0]


# flatten and same


def test_flatten_joins_nested_keys_with_dots():
    tree = {"a": 1, "b": {"c": 2, "d": {"e": "x"}}}
    assert flatten(tree) == {"a": 1, "b.c": 2, "b.d.e": "x"}


def test_flatten_keeps_lists_and_empty_mappings_as_leaves():
    tree = {"dims": [512, 512], "none": None, "empty": {}, "m": {"keys": ["a", "b"]}}
    assert flatten(tree) == {"dims": [512, 512], "none": None, "empty": {}, "m.keys": ["a", "b"]}


def test_flatten_uses_the_prefix():
    assert flatten({"a": {"b": 1}}, "train.") == {"train.a.b": 1}


@pytest.mark.parametrize(
    "a, b", [(1, 1), (2e-5, 2e-5), ("cos", "cos"), (None, None), ([1, "x"], [1, "x"]), ({}, {})]
)
def test_same_values_of_the_same_type_are_same(a, b):
    assert same(a, b)


@pytest.mark.parametrize(
    "a, b",
    [(1, True), (0, False), (1, 1.0), (300, "300"), (None, 0), ([1, True], [1, 1]), ([1], [1, 1])],
)
def test_values_of_different_types_or_lengths_are_not_same(a, b):
    assert not same(a, b)
    assert not same(b, a)


# check


def test_a_config_that_matches_its_record_has_no_problems():
    assert check(CONFIG, SOURCES, RECORD) == []


def test_a_config_key_missing_from_the_record_is_reported():
    one_problem_naming(check({**CONFIG, "new": 1}, SOURCES, RECORD), "new")


def test_a_record_entry_for_a_key_the_config_no_longer_has_is_reported():
    config = {k: v for k, v in CONFIG.items() if k != "target"}
    one_problem_naming(check(config, SOURCES, RECORD), "target")


def test_a_value_taken_from_a_source_must_equal_it():
    one_problem_naming(check({**CONFIG, "lr": 3e-5}, SOURCES, RECORD), "lr")


def test_a_value_taken_from_a_source_must_have_its_type():
    sources = {**SOURCES, "a": {**SOURCES["a"], "both": True}}
    config = {**CONFIG, "both": 1}
    one_problem_naming(check(config, sources, RECORD), "both")


def test_an_unknown_source_is_reported():
    one_problem_naming(check(CONFIG, SOURCES, with_keys(lr="c")), "lr")


def test_a_key_its_source_does_not_have_is_reported():
    one_problem_naming(check(CONFIG, SOURCES, with_keys(target="a")), "target")


def test_a_local_value_edited_after_its_reason_was_written_is_reported():
    one_problem_naming(check({**CONFIG, "steps": 1200}, SOURCES, RECORD), "steps")


def test_a_local_value_equal_to_the_source_it_deviates_from_is_reported():
    record = with_keys(lr=Local(2e-5, "a", "no longer a deviation"))
    one_problem_naming(check(CONFIG, SOURCES, record), "lr")


def test_a_local_value_must_deviate_from_a_known_source_that_has_the_key():
    record = with_keys(interval=Local(600000, "a", "a has no interval"))
    one_problem_naming(check(CONFIG, SOURCES, record), "interval")
    record = with_keys(interval=Local(600000, "c", "no source c"))
    one_problem_naming(check(CONFIG, SOURCES, record), "interval")


def test_a_local_value_without_a_source_must_not_exist_upstream():
    record = with_keys(target=Local("State", None, "but b has it"))
    one_problem_naming(check(CONFIG, SOURCES, record), "target")


@pytest.mark.parametrize("reason", ["", "   "])
def test_every_local_value_needs_a_reason(reason):
    record = with_keys(steps=Local(1500, "a", reason))
    one_problem_naming(check(CONFIG, SOURCES, record), "steps")


def test_a_primary_key_the_config_lacks_must_be_dropped_with_a_reason():
    one_problem_naming(check(CONFIG, SOURCES, dataclasses.replace(RECORD, dropped={})), "img")
    record = dataclasses.replace(RECORD, dropped={"img": " "})
    one_problem_naming(check(CONFIG, SOURCES, record), "img")


def test_only_primary_keys_the_config_lacks_can_be_dropped():
    for key in ("lr", "target", "nowhere"):  # in the config; not in the primary source; neither
        record = dataclasses.replace(RECORD, dropped={**RECORD.dropped, key: "reason"})
        assert any(key in p for p in check(CONFIG, SOURCES, record)), key


# markdown


def test_the_table_names_every_source_file_and_its_full_commit():
    text = markdown(CONFIG, SOURCES, RECORD)
    for source in RECORD.sources.values():
        assert source.path in text
    assert COMMIT in text


def test_the_table_has_one_row_per_config_key_in_config_order():
    lines = markdown(CONFIG, SOURCES, RECORD).splitlines()
    rows = [line for line in lines if line.startswith("| `")]
    keys = [row.split("`")[1] for row in rows]
    assert keys[: len(CONFIG)] == list(CONFIG)


def test_a_local_row_shows_its_value_the_upstream_value_and_its_reason():
    text = markdown(CONFIG, SOURCES, RECORD)
    row = next(line for line in text.splitlines() if line.startswith("| `steps`"))
    assert "1500" in row and "300" in row and RECORD.keys["steps"].reason in row  # type: ignore[union-attr]


def test_the_dropped_keys_are_listed_with_their_reasons():
    text = markdown(CONFIG, SOURCES, RECORD)
    assert "img" in text and "image observations only" in text


def test_the_table_is_the_same_every_time():
    assert markdown(CONFIG, SOURCES, RECORD) == markdown(CONFIG, SOURCES, RECORD)
