"""Statistical helpers — bootstrap CIs, paired tests, Pareto frontier."""

from evalforge.stats.bootstrap import CIResult, bootstrap_ci, wilson_ci
from evalforge.stats.paired import (
    McNemarResult,
    PairedDiffResult,
    mcnemar_test,
    paired_bootstrap_diff,
)
from evalforge.stats.pareto import is_dominated, pareto_frontier

__all__ = [
    "CIResult",
    "McNemarResult",
    "PairedDiffResult",
    "bootstrap_ci",
    "is_dominated",
    "mcnemar_test",
    "paired_bootstrap_diff",
    "pareto_frontier",
    "wilson_ci",
]
