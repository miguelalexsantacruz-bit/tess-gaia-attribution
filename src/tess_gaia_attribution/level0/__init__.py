"""Nivel 0: modelo espacial diferencial TESS, cotas fisicas y verosimilitud."""

from .covariance import (
    build_background_covariance,
    build_linear_total_covariance,
    build_non_wcs_covariance,
    build_photonic_covariance,
    enforce_eigenvalue_floor,
    gauss_hermite_2d_nodes_weights,
    select_wcs_regime,
    wcs_effective_sigma_px,
)
from .differential import build_box_transit_profile, compute_differential_image
from .flux_bounds import (
    DELTA_GT_MIN_NO_BPRP_MAG,
    TESS_DEFAULT_ZP_MAG,
    alpha_prior_logpdf,
    alpha_prior_pdf,
    compute_delta_gt_max_no_bprp,
    compute_sigma_phot_eff,
    compute_star_flux_bounds,
    is_bprp_forbidden,
    is_inside_spatial_domain,
    select_candidate_members,
)
from .likelihood import (
    compute_level0_posteriors_and_entropy,
    estimate_level0_alpha_mle,
    evaluate_level0_loglik,
    evaluate_level0_null_loglik,
    integrate_level0_marginal_loglik,
)
from .prf import AnalyticGaussianPRF, PRFModel

__all__ = [
    "AnalyticGaussianPRF",
    "DELTA_GT_MIN_NO_BPRP_MAG",
    "PRFModel",
    "TESS_DEFAULT_ZP_MAG",
    "alpha_prior_logpdf",
    "alpha_prior_pdf",
    "build_background_covariance",
    "build_box_transit_profile",
    "build_linear_total_covariance",
    "build_non_wcs_covariance",
    "build_photonic_covariance",
    "compute_delta_gt_max_no_bprp",
    "compute_differential_image",
    "compute_level0_posteriors_and_entropy",
    "compute_sigma_phot_eff",
    "compute_star_flux_bounds",
    "enforce_eigenvalue_floor",
    "estimate_level0_alpha_mle",
    "evaluate_level0_loglik",
    "evaluate_level0_null_loglik",
    "gauss_hermite_2d_nodes_weights",
    "integrate_level0_marginal_loglik",
    "is_bprp_forbidden",
    "is_inside_spatial_domain",
    "select_candidate_members",
    "select_wcs_regime",
    "wcs_effective_sigma_px",
]
