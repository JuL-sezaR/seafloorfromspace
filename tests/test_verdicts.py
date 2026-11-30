"""Every copy of the 10-seed verdict helper must follow the project rule, also with fewer seeds:
supported = better in all but one of 5 seeds (at least 8 of 10) and mean gain > std of the paired differences."""
import importlib

import numpy as np
import pytest

MODULES = ("src.h3", "experiments.aoa", "experiments.context_vs_pointwise", "experiments.geology_only",
           "experiments.label_noise", "experiments.local_base", "experiments.s_common", "experiments.vgg_relief",
           "experiments.holdout")
CASES = (  # (wins, seeds, verdict); every difference vector has mean > std, so only the win count decides
    (10, 10, "confirmed"),
    (8, 10, "supported"),
    (7, 10, "not confirmed"),
    (5, 5, "confirmed"),
    (4, 5, "supported"),
    (3, 5, "not confirmed"),
)


@pytest.mark.parametrize("module", MODULES)
def test_verdict_follows_the_rule(module):
    verdict = importlib.import_module(module).verdict
    for wins, seeds, expected in CASES:
        d = np.array([30.0] * wins + [-0.1] * (seeds - wins))
        assert d.mean() > d.std(ddof=1)
        assert verdict(d) == expected, f"{wins} of {seeds} seeds"
