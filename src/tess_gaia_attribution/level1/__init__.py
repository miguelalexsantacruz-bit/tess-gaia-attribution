"""Nivel 1: fotometria de epocas Gaia DR4 banda G, mascara AF, grilla y potencia MC."""

from .depth_prior import (
    build_depth_prior,
    depth_prior_logpdf,
    depth_prior_pdf,
    depth_prior_quadrature,
)
from .ephemeris_grid import (
    build_ephemeris_grid,
    compute_n_eff_2d,
    select_competitive_modes,
)
from .likelihood import (
    Level1PrecomputedCurve,
    compute_level1_loo_pit,
    evaluate_level1_bf,
    precompute_level1_depth_curve,
)
from .power import compute_exact_snr_g, compute_level1_power
from .scan_mask import (
    apply_scan_angle_mask,
    compute_geometric_scan_mask,
    resolve_af_window_thresholds,
)
from .templates import (
    EclipseTemplate,
    EmpiricalFoldedTemplate,
    TrapezoidalTemplate,
    build_eclipse_template,
    compute_effective_trapezoid_params,
)
from .time_scale import (
    BTJD_OFFSET_JD_TDB,
    GAIA_EPOCH_JD_TCB,
    IAU_2006_L_B,
    IAU_2006_TDB_0_S,
    fairhead_annual_periodic_s,
    gaia_tcb_to_btjd,
    gaia_tcb_to_btjd_analytic,
    resolve_series_btjd,
)

__all__ = [
    "BTJD_OFFSET_JD_TDB",
    "EclipseTemplate",
    "EmpiricalFoldedTemplate",
    "GAIA_EPOCH_JD_TCB",
    "IAU_2006_L_B",
    "IAU_2006_TDB_0_S",
    "Level1PrecomputedCurve",
    "TrapezoidalTemplate",
    "apply_scan_angle_mask",
    "build_depth_prior",
    "build_eclipse_template",
    "build_ephemeris_grid",
    "compute_effective_trapezoid_params",
    "compute_exact_snr_g",
    "compute_geometric_scan_mask",
    "compute_level1_loo_pit",
    "compute_level1_power",
    "compute_n_eff_2d",
    "depth_prior_logpdf",
    "depth_prior_pdf",
    "depth_prior_quadrature",
    "evaluate_level1_bf",
    "fairhead_annual_periodic_s",
    "gaia_tcb_to_btjd",
    "gaia_tcb_to_btjd_analytic",
    "precompute_level1_depth_curve",
    "resolve_af_window_thresholds",
    "resolve_series_btjd",
    "select_competitive_modes",
]
