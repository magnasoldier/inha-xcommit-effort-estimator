import numpy as np
import pytest

from xcommit_core.tiers import tier_from_hours, tiers_from_hours

CASES = [
    (0.25, "XS"),
    (1.99, "XS"),
    (2, "S"),
    (3.99, "S"),
    (4, "M"),
    (7.99, "M"),
    (8, "L"),
    (23.9, "L"),
    (24, "XL"),
    (80, "XL"),
]


@pytest.mark.parametrize(("hours", "tier"), CASES)
def test_tier_from_hours(hours, tier):
    assert tier_from_hours(hours) == tier


def test_vectorised_matches_scalar():
    hours = [h for h, _ in CASES]
    assert list(tiers_from_hours(np.array(hours))) == [tier_from_hours(h) for h in hours]
