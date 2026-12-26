"""Tests de escala espacial (Seccion 3.4) y Pre-prueba S0 (Seccion 7.2)."""

from .pretest_s0 import evaluate_pair_s0, summarize_pretest_s0
from .scale_tests import (
    compute_hausman_amplitude_test,
    compute_symmetrized_d2,
    distance_to_cutout_border_px,
    evaluate_scale_diagnostics,
    match_nested_cutout_indices,
)

__all__ = [
    "compute_hausman_amplitude_test",
    "compute_symmetrized_d2",
    "distance_to_cutout_border_px",
    "evaluate_pair_s0",
    "evaluate_scale_diagnostics",
    "match_nested_cutout_indices",
    "summarize_pretest_s0",
]
