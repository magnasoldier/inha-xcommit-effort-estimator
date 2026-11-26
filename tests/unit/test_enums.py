import pytest

from xcommit_core.enums import (
    ISSUE_TYPES,
    PRIORITIES,
    canonical_issue_type,
    canonical_priority,
)

ISSUE_TYPE_CASES = [
    ("Bug", "Bug"),
    ("Task", "Task"),
    ("New Feature", "Feature"),
    ("Epic", None),
    ("Sub-Task", "Task"),
    ("Sub-task", "Task"),
    ("Technical task", "Task"),
    ("Suggestion", "Feature"),
    ("Improvement", "Improvement"),
    ("Test", None),
    ("Wish", None),
    ("Question", None),
    ("Documentation", "Task"),
    ("Umbrella", None),
    ("Story", "Feature"),
]

PRIORITY_CASES = [
    ("Major", "Medium"),
    ("Minor", "Low"),
    ("Critical", "Critical"),
    ("Trivial", "Low"),
    ("Blocker", "Critical"),
    ("None", "Medium"),
    ("High", "High"),
    ("Medium", "Medium"),
    ("Low", "Low"),
    ("Highest", "Critical"),
    ("P2", "High"),
    ("P3", "Medium"),
    ("Normal", "Medium"),
]


@pytest.mark.parametrize(("raw", "expected"), ISSUE_TYPE_CASES)
def test_issue_type_mapping(raw, expected):
    assert canonical_issue_type(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), PRIORITY_CASES)
def test_priority_mapping(raw, expected):
    assert canonical_priority(raw) == expected


def test_missing_priority_defaults_to_medium():
    assert canonical_priority(None) == "Medium"


def test_unknown_values():
    assert canonical_issue_type("Foo") is None
    assert canonical_issue_type(None) is None
    assert canonical_priority("Foo") == "Medium"


def test_outputs_stay_inside_canonical_sets():
    assert {value for _, value in ISSUE_TYPE_CASES if value} <= set(ISSUE_TYPES)
    assert {value for _, value in PRIORITY_CASES} <= set(PRIORITIES)
