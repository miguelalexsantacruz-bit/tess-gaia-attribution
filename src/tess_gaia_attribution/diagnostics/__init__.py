"""Tests de escala espacial (Seccion 3.4) y Pre-prueba S0 (Seccion 7.2)."""

from .pretest_s0 import (
    S0_FAILURE_CRITERIA,
    build_stratified_t0_phases_btjd,
    compute_cluster_bootstrap_bca_ci95,
    compute_exact_binomial_fallback_ci95,
    compute_phase_hit_probability,
    deterministic_pair_u_phase,
    evaluate_pair_s0,
    evaluate_physical_pair_multiphase_s0,
    evaluate_s0_scope_decision,
    summarize_pretest_s0,
    summarize_s0_multiphase_subset,
)
from .scale_tests import (
    compute_hausman_amplitude_test,
    compute_symmetrized_d2,
    distance_to_cutout_border_px,
    evaluate_scale_diagnostics,
    match_nested_cutout_indices,
)

__all__ = [
    "S0_FAILURE_CRITERIA",
    "build_stratified_t0_phases_btjd",
    "compute_cluster_bootstrap_bca_ci95",
    "compute_exact_binomial_fallback_ci95",
    "compute_hausman_amplitude_test",
    "compute_phase_hit_probability",
    "compute_symmetrized_d2",
    "deterministic_pair_u_phase",
    "distance_to_cutout_border_px",
    "evaluate_pair_s0",
    "evaluate_physical_pair_multiphase_s0",
    "evaluate_s0_scope_decision",
    "evaluate_scale_diagnostics",
    "match_nested_cutout_indices",
    "summarize_pretest_s0",
    "summarize_s0_multiphase_subset",
]
