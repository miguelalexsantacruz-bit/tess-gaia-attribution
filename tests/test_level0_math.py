"""Pruebas unitarias SINTETICAS de las ecuaciones matematicas de Nivel 0 y Ec. 3.4.

NOTA: Todos los datos empleados en este archivo son explicitamente SINTETICOS.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from tess_gaia_attribution.config import C1Constants
from tess_gaia_attribution.diagnostics.scale_tests import (
    compute_hausman_amplitude_test,
    compute_symmetrized_d2,
    evaluate_scale_diagnostics,
    match_nested_cutout_indices,
)
from tess_gaia_attribution.level0.covariance import (
    build_photonic_covariance,
    gauss_hermite_2d_nodes_weights,
    select_wcs_regime,
)
from tess_gaia_attribution.level0.differential import compute_differential_image
from tess_gaia_attribution.level0.flux_bounds import (
    TESS_DEFAULT_ZP_MAG,
    alpha_prior_pdf,
    compute_delta_gt_max_no_bprp,
    compute_star_flux_bounds,
    select_candidate_members,
)
from tess_gaia_attribution.level0.likelihood import (
    _prepare_star_spectral_model,
    estimate_level0_alpha_mle,
    evaluate_level0_loglik,
    evaluate_level0_null_loglik,
    integrate_level0_marginal_loglik,
)
from tess_gaia_attribution.level0.prf import AnalyticGaussianPRF, PRFModel
from tess_gaia_attribution.types import CandidateStar, DifferentialImage


def _make_synthetic_grid(size: int, offset: int = 0) -> np.ndarray:
    """Construye una grilla cuadrada SINTETICA de centros de pixel [px]."""
    axis = np.arange(offset, offset + size, dtype=np.float64)
    uu, vv = np.meshgrid(axis, axis, indexing="xy")
    return np.column_stack((uu.ravel(), vv.ravel()))


def test_analytic_gaussian_prf_protocol_normalization_and_jacobian() -> None:
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    assert prf.is_synthetic_only is True
    assert prf.is_synthetic is True
    assert isinstance(prf, PRFModel)

    # Soporte amplio (aprox. Omega_tot) -> suma unitaria exacta en distintas fases sub-pixel
    wide_coords = _make_synthetic_grid(27, offset=-3)
    for sub_pos in [(9.0, 9.0), (9.37, 8.81), (9.5, 9.5)]:
        p_wide, _ = prf.evaluate(np.array(sub_pos), wide_coords)
        assert np.all(p_wide >= 0.0)
        assert np.isclose(np.sum(p_wide), 1.0, rtol=0.0, atol=1e-14)

    # En un recorte pequeno 3x3 NO se debe renormalizar a 1
    small_coords = _make_synthetic_grid(3, offset=8)
    p_small, j_small = prf.evaluate(np.array([9.25, 8.85]), small_coords)
    assert float(np.sum(p_small)) < 0.99

    # Verificacion del jacobiano analitico contra diferencias finitas centrales
    r0 = np.array([9.25, 8.85], dtype=np.float64)
    eps = 1e-6
    p_xp, _ = prf.evaluate(r0 + np.array([eps, 0.0]), small_coords)
    p_xm, _ = prf.evaluate(r0 - np.array([eps, 0.0]), small_coords)
    p_yp, _ = prf.evaluate(r0 + np.array([0.0, eps]), small_coords)
    p_ym, _ = prf.evaluate(r0 - np.array([0.0, eps]), small_coords)
    j_num = np.column_stack(((p_xp - p_xm) / (2.0 * eps), (p_yp - p_ym) / (2.0 * eps)))
    np.testing.assert_allclose(j_small, j_num, rtol=1e-9, atol=1e-11)

    # En el centro exacto del pixel central (9.0, 9.0), la fila central del jacobiano se anula
    _, j_center = prf.evaluate(np.array([9.0, 9.0]), small_coords)
    center_idx = int(
        np.where((small_coords[:, 0] == 9.0) & (small_coords[:, 1] == 9.0))[0][0]
    )
    np.testing.assert_allclose(j_center[center_idx], [0.0, 0.0], atol=1e-15)


def test_differential_ec31_exact_variance_collapse_and_ramp_elimination() -> None:
    coords = _make_synthetic_grid(3)
    n_pix = coords.shape[0]
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    p_true, _ = prf.evaluate(np.array([1.2, 0.9]), coords)

    # Ventana simetrica alrededor de T_0 = 10.0 d, D = 0.20 d, P = 5.0 d
    t0 = 10.0
    period = 5.0
    duration = 0.20
    # Grilla simetrica con paso 0.02 d en [9.51, 10.49] -> 10 cadencias en transito, 40 fuera
    dt_grid = np.arange(-24.5, 25.0, 1.0) * 0.02
    time_btjd = t0 + dt_grid
    n_cad = time_btjd.size

    in_tr = np.abs(time_btjd - t0) <= 0.5 * duration
    n_in = int(np.sum(in_tr))
    n_out = int(np.sum(~in_tr))
    assert n_in == 10
    assert n_out == 40

    sigma_cad_per_pix = np.linspace(2.5, 6.5, n_pix)
    sigma_cad = np.broadcast_to(sigma_cad_per_pix[None, :], (n_cad, n_pix))
    alpha_true = 420.0

    # Flujo sintetico con linea base constante + rampa lineal de luz dispersa por pixel
    c_base = np.linspace(1000.0, 3000.0, n_pix)
    b_ramp = np.linspace(-80.0, 120.0, n_pix)
    s_box = in_tr.astype(np.float64)
    flux_clean = (
        c_base[None, :]
        + b_ramp[None, :] * (time_btjd[:, None] - t0)
        - alpha_true * s_box[:, None] * p_true[None, :]
    )
    quality = np.zeros(n_cad, dtype=np.int32)

    # 1) Proyeccion completa [1, t - t_m] sobre ventana simetrica: colapso exacto + anulacion de rampa
    diff_sym = compute_differential_image(
        time_btjd=time_btjd,
        flux_e_s=flux_clean,
        sigma_cad_e_s=sigma_cad,
        quality=quality,
        pixel_coords=coords,
        t0_btjd=t0,
        period_d=period,
        duration_d=duration,
        flank_durations=2.0,
        include_linear_trend=True,
    )
    expected_var = (sigma_cad_per_pix ** 2) * (1.0 / n_in + 1.0 / n_out)
    np.testing.assert_allclose(diff_sym.var_phot, expected_var, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(diff_sym.d, alpha_true * p_true, rtol=1e-12, atol=1e-12)

    # 2) Tiempos asimetricos con linea base constante (include_linear_trend=False) + QUALITY != 0
    asym_idx = np.concatenate([np.arange(0, 10), np.arange(18, n_cad)])
    t_asym = time_btjd[asym_idx]
    q_asym = np.zeros(t_asym.size, dtype=np.int32)
    # Contaminar 3 cadencias con valores extremos pero marcar QUALITY != 0
    q_asym[[1, 14, 20]] = 8
    flux_const = c_base[None, :] - alpha_true * (np.abs(t_asym - t0) <= 0.5 * duration)[:, None] * p_true[None, :]
    flux_const[[1, 14, 20], :] = 1.0e9
    sig_asym = np.broadcast_to(sigma_cad_per_pix[None, :], (t_asym.size, n_pix))

    valid_mask = q_asym == 0
    in_valid = np.abs(t_asym[valid_mask] - t0) <= 0.5 * duration
    n_in_asym = int(np.sum(in_valid))
    n_out_asym = int(np.sum(~in_valid))

    diff_const = compute_differential_image(
        time_btjd=t_asym,
        flux_e_s=flux_const,
        sigma_cad_e_s=sig_asym,
        quality=q_asym,
        pixel_coords=coords,
        t0_btjd=t0,
        period_d=period,
        duration_d=duration,
        flank_durations=2.0,
        include_linear_trend=False,
    )
    expected_var_asym = (sigma_cad_per_pix ** 2) * (1.0 / n_in_asym + 1.0 / n_out_asym)
    np.testing.assert_allclose(diff_const.var_phot, expected_var_asym, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(diff_const.d, alpha_true * p_true, rtol=1e-12, atol=1e-12)


def test_flux_bounds_no_bprp_ceiling_and_faint_exclusion() -> None:
    constants = C1Constants()
    coords = _make_synthetic_grid(7)
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    sigma_phot = np.eye(coords.shape[0], dtype=np.float64) * 25.0  # sigma_pix = 5 e- s-1

    # Par cercano (theta = 1.8" < 3.5"): prohibido usar BP/RP o T_k de TIC
    star_close_blue_spoof = CandidateStar(
        star_id="SYNTH_CLOSE_1",
        pos_px=np.array([3.2, 3.1]),
        g_mag=13.0,
        min_sep_arcsec=1.8,
        av_max_mag=1.2,
        t_mag=16.5,  # valor espurio que DEBE ser ignorado
        bp_rp_mag=-0.4,
        is_synthetic=True,
    )
    star_close_red_spoof = CandidateStar(
        star_id="SYNTH_CLOSE_2",
        pos_px=np.array([3.2, 3.1]),
        g_mag=13.0,
        min_sep_arcsec=1.8,
        av_max_mag=1.2,
        t_mag=9.5,  # valor opuesto que tambien DEBE ser ignorado
        bp_rp_mag=4.2,
        is_synthetic=True,
    )

    b1 = compute_star_flux_bounds(star_close_blue_spoof, prf, coords, sigma_phot)
    b2 = compute_star_flux_bounds(star_close_red_spoof, prf, coords, sigma_phot)

    expected_dgt = 2.2 + 0.25 * 1.2 + 0.30
    assert np.isclose(compute_delta_gt_max_no_bprp(1.2, constants), expected_dgt)
    assert b1.bprp_forbidden is True
    assert b1.f_t_tic is None
    assert b1.delta_gt_max_mag == pytest.approx(expected_dgt)
    assert b1.f_t_max == pytest.approx(b2.f_t_max, rel=0.0, abs=1e-12)
    assert b1.f_t_min == pytest.approx(b2.f_t_min, rel=0.0, abs=1e-12)
    assert b1.f_t_max == pytest.approx(
        10.0 ** (-0.4 * (13.0 - expected_dgt - TESS_DEFAULT_ZP_MAG))
    )
    assert b1.f_t_min == pytest.approx(
        10.0 ** (-0.4 * (13.0 + 0.10 - TESS_DEFAULT_ZP_MAG))
    )

    # Exceso C* en estrella aislada (theta = 10" >= 3.5", pero |C*| > 3*sigma_C*) -> tambien prohibido
    star_excess_c = CandidateStar(
        star_id="SYNTH_EXCESS_C",
        pos_px=np.array([3.2, 3.1]),
        g_mag=13.0,
        min_sep_arcsec=10.0,
        c_star=0.16,
        sigma_c_star=0.05,
        av_max_mag=1.2,
        t_mag=12.5,
        is_synthetic=True,
    )
    b_excess = compute_star_flux_bounds(star_excess_c, prf, coords, sigma_phot)
    assert b_excess.bprp_forbidden is True
    assert b_excess.f_t_max == pytest.approx(b1.f_t_max)

    # Estrella aislada limpia -> usa TIC T_k con margen 3*sigma_T + 0.15 mag
    star_iso = CandidateStar(
        star_id="SYNTH_ISO",
        pos_px=np.array([3.2, 3.1]),
        g_mag=13.0,
        min_sep_arcsec=8.0,
        c_star=0.02,
        sigma_c_star=0.05,
        t_mag=12.4,
        sigma_t_mag=0.03,
        is_synthetic=True,
    )
    b_iso = compute_star_flux_bounds(star_iso, prf, coords, sigma_phot)
    assert b_iso.bprp_forbidden is False
    assert b_iso.f_t_tic == pytest.approx(10.0 ** (-0.4 * (12.4 - TESS_DEFAULT_ZP_MAG)))
    assert b_iso.f_t_max == pytest.approx(
        10.0 ** (-0.4 * (12.4 - (3.0 * 0.03 + 0.15) - TESS_DEFAULT_ZP_MAG))
    )

    # Estrella muy tenue (G = 22.0) -> F_T^max < alpha_min = 2*sigma_phot,eff -> excluida de K
    star_faint = CandidateStar(
        star_id="SYNTH_FAINT",
        pos_px=np.array([3.0, 3.0]),
        g_mag=22.0,
        min_sep_arcsec=1.2,
        av_max_mag=0.1,
        is_synthetic=True,
    )
    # Estrella fuera del margen de 1.5 px del recorte [0..6] (borde en 6.5 -> limite 8.0)
    star_outside = CandidateStar(
        star_id="SYNTH_OUTSIDE",
        pos_px=np.array([8.3, 3.0]),
        g_mag=11.0,
        min_sep_arcsec=10.0,
        t_mag=10.5,
        is_synthetic=True,
    )
    members, all_bounds = select_candidate_members(
        [star_iso, star_faint, star_outside],
        prf,
        coords,
        sigma_phot,
    )
    assert [m.star_id for m in members] == ["SYNTH_ISO"]
    assert all_bounds[1].in_spatial_domain is True
    assert all_bounds[1].passes_flux_ceiling is False
    assert all_bounds[1].is_member is False
    assert all_bounds[2].in_spatial_domain is False
    assert all_bounds[2].is_member is False

    # Normalizacion unitaria del prior log-uniforme truncado p(alpha_k | H_k)
    integral, _ = quad(
        lambda a: float(alpha_prior_pdf(a, b_iso.alpha_min, b_iso.f_t_max)),
        b_iso.alpha_min,
        b_iso.f_t_max,
    )
    assert integral == pytest.approx(1.0, rel=1e-10, abs=1e-10)
    assert alpha_prior_pdf(0.5 * b_iso.alpha_min, b_iso.alpha_min, b_iso.f_t_max) == 0.0
    assert alpha_prior_pdf(1.5 * b_iso.f_t_max, b_iso.alpha_min, b_iso.f_t_max) == 0.0

    # Caso limite exacto F_{T,k}^max == alpha_min (fracciones diadicas exactas en IEEE-754) -> excluida
    p_iso, _ = prf.evaluate(star_iso.pos_px, coords)
    alpha_min_exact = 100.0  # 10^2 exacto en IEEE-754
    sigma_pix_exact = (0.5 * alpha_min_exact) * float(np.linalg.norm(p_iso))
    sigma_phot_exact = np.eye(coords.shape[0], dtype=np.float64) * (sigma_pix_exact ** 2)
    # Con min_sep < 3.5" y av_max = 0.0 -> delta_gt_max = 2.5 exacto; g_mag = 17.5, zp = 20.0 -> -5.0 exacto
    star_boundary = CandidateStar(
        star_id="SYNTH_EXACT_BOUNDARY",
        pos_px=star_iso.pos_px,
        g_mag=17.5,
        min_sep_arcsec=1.0,
        av_max_mag=0.0,
        is_synthetic=True,
    )
    b_boundary = compute_star_flux_bounds(
        star_boundary, prf, coords, sigma_phot_exact, zp_t_mag=20.0
    )
    assert b_boundary.f_t_max == b_boundary.alpha_min == 100.0
    assert b_boundary.passes_flux_ceiling is False
    assert b_boundary.is_member is False


def test_covariance_floor_gh_quadrature_linear_concordance_and_center_nonsingularity() -> None:
    coords = _make_synthetic_grid(7)
    n_pix = coords.shape[0]
    var_phot = np.linspace(4.0, 9.0, n_pix)

    # Piso de autovalor impuesto incluso ante perturbacion indefinida artificial
    bad_bg = -3.0 * np.eye(n_pix)
    cov_clamped = build_photonic_covariance(var_phot, coords, sigma_bg_corr=bad_bg)
    eigvals = np.linalg.eigvalsh(cov_clamped)
    assert float(np.min(eigvals)) >= float(np.min(var_phot)) - 1e-13

    # Exactitud de momentos 0, 1, 2 y 4 de la cuadratura GH 2D 3x3
    cov_wcs = np.array([[0.0016, 0.0005], [0.0005, 0.0009]], dtype=np.float64)
    dr, w = gauss_hermite_2d_nodes_weights(cov_wcs, order_1d=3)
    assert dr.shape == (9, 2)
    assert np.isclose(np.sum(w), 1.0, atol=1e-15)
    np.testing.assert_allclose(w @ dr, [0.0, 0.0], atol=1e-15)
    emp_cov = (dr.T * w[None, :]) @ dr
    np.testing.assert_allclose(emp_cov, cov_wcs, rtol=1e-13, atol=1e-15)
    assert np.isclose(np.sum(w * (dr[:, 0] ** 4)), 3.0 * (cov_wcs[0, 0] ** 2), rtol=1e-13)

    # Concordancia entre regimen lineal interior y cuadratura GH 2D 3x3
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    sigma_phot = build_photonic_covariance(
        var_phot,
        coords,
        sigma_bg=0.5,
        ell_bg_px=2.0,
        sigma_ramp=0.2,
    )
    r_interior = np.array([3.36, 2.68], dtype=np.float64)
    cov_wcs_interior = np.diag([0.04 ** 2, 0.035 ** 2])
    assert select_wcs_regime(r_interior, cov_wcs_interior) == "linear"

    p_int, _ = prf.evaluate(r_interior, coords)
    alpha_eval = 90.0
    rng = np.random.default_rng(12345)
    d_synth = alpha_eval * p_int + rng.multivariate_normal(np.zeros(n_pix), sigma_phot)
    c_prf = (0.015 ** 2) * np.eye(n_pix)

    ev_lin = evaluate_level0_loglik(
        d_synth,
        alpha_eval,
        r_interior,
        coords,
        prf,
        sigma_phot,
        cov_wcs_interior,
        c_prf=c_prf,
        regime_override="linear",
    )
    ev_gh = evaluate_level0_loglik(
        d_synth,
        alpha_eval,
        r_interior,
        coords,
        prf,
        sigma_phot,
        cov_wcs_interior,
        c_prf=c_prf,
        regime_override="gauss_hermite",
    )
    assert ev_lin.regime == "linear"
    assert ev_gh.regime == "gauss_hermite"
    assert abs(ev_lin.log_lik - ev_gh.log_lik) < 0.03
    np.testing.assert_allclose(ev_lin.p_bar, ev_gh.p_bar, atol=2e-3)
    np.testing.assert_allclose(ev_lin.sigma_eff, ev_gh.sigma_eff, rtol=5e-2, atol=5e-2)

    # Equivalencia exacta con H_0 en alpha = 0
    ll_null = evaluate_level0_null_loglik(d_synth, sigma_phot)
    ev_zero_lin = evaluate_level0_loglik(
        d_synth, 0.0, r_interior, coords, prf, sigma_phot, cov_wcs_interior, regime_override="linear"
    )
    ev_zero_gh = evaluate_level0_loglik(
        d_synth, 0.0, r_interior, coords, prf, sigma_phot, cov_wcs_interior, regime_override="gauss_hermite"
    )
    assert ev_zero_lin.log_lik == pytest.approx(ll_null, abs=1e-12)
    assert ev_zero_gh.log_lik == pytest.approx(ll_null, abs=1e-12)

    # Ausencia total de singularidad en el centro exacto de pixel (3.0, 3.0)
    r_center = np.array([3.0, 3.0], dtype=np.float64)
    assert select_wcs_regime(r_center, cov_wcs_interior) == "gauss_hermite"
    p_center, _ = prf.evaluate(r_center, coords)
    ev_center = evaluate_level0_loglik(
        alpha_eval * p_center,
        alpha_eval,
        r_center,
        coords,
        prf,
        sigma_phot,
        np.diag([0.08 ** 2, 0.08 ** 2]),
        c_prf=c_prf,
    )
    assert ev_center.regime == "gauss_hermite"
    assert np.isfinite(ev_center.log_lik)
    assert float(np.min(np.linalg.eigvalsh(ev_center.sigma_eff))) >= float(np.min(var_phot))


def test_scale_diagnostics_hausman_and_symmetrized_d2() -> None:
    coords_s2 = _make_synthetic_grid(9, offset=0)  # [0..8] x [0..8]
    coords_s1 = _make_synthetic_grid(5, offset=2)  # [2..6] x [2..6] anidado
    idx1 = match_nested_cutout_indices(coords_s1, coords_s2)

    prf = AnalyticGaussianPRF(sigma_px=0.80, is_synthetic=True)
    var_s2 = np.full(coords_s2.shape[0], 4.0, dtype=np.float64)
    sigma_phot_s2 = build_photonic_covariance(var_s2, coords_s2)
    cov_wcs = np.diag([0.03 ** 2, 0.03 ** 2])

    star_center = CandidateStar(
        star_id="SYNTH_CENTER",
        pos_px=np.array([4.35, 4.40]),  # a > 2.5 px del borde de Omega_{s1} ([1.5, 6.5])
        g_mag=12.0,
        min_sep_arcsec=6.0,
        t_mag=11.5,
        is_synthetic=True,
    )
    star_edge = CandidateStar(
        star_id="SYNTH_EDGE",
        pos_px=np.array([2.20, 4.40]),  # a 0.70 px < 1.5 px del borde u_min - 0.5 = 1.5
        g_mag=12.0,
        min_sep_arcsec=6.0,
        t_mag=11.5,
        is_synthetic=True,
    )

    # 1) Datos sinteticos sin ruido generados por star_center -> H_k == 0 en star_center
    p_center_s2, _ = prf.evaluate(star_center.pos_px, coords_s2)
    d_clean_s2 = 600.0 * p_center_s2
    diff_s2_clean = DifferentialImage(d=d_clean_s2, var_phot=var_s2, pixel_coords=coords_s2)
    diff_s1_clean = DifferentialImage(
        d=d_clean_s2[idx1], var_phot=var_s2[idx1], pixel_coords=coords_s1
    )

    diag_clean = evaluate_scale_diagnostics(
        diff_s1=diff_s1_clean,
        diff_s2=diff_s2_clean,
        stars=[star_center, star_edge],
        prf_model=prf,
        sigma_wcs_tot=cov_wcs,
        h_crit=6.63,
    )
    assert diag_clean.hausman_applicable["SYNTH_CENTER"] is True
    assert diag_clean.hausman_stat["SYNTH_CENTER"] == pytest.approx(0.0, abs=1e-10)
    assert diag_clean.hausman_applicable["SYNTH_EDGE"] is False
    assert diag_clean.hausman_stat["SYNTH_EDGE"] is None
    assert diag_clean.leader_s1 == "SYNTH_CENTER"
    assert diag_clean.leader_s2 == "SYNTH_CENTER"
    assert diag_clean.tess_degenerate is False

    # 2) Contaminante intenso en el anillo exterior Omega_{s2} \ Omega_{s1} -> Hausman alto
    p_outer_s2, _ = prf.evaluate(np.array([6.8, 4.4]), coords_s2)
    d_contam_s2 = 400.0 * p_center_s2 + 2500.0 * p_outer_s2
    h_contam, _, _, app_contam = compute_hausman_amplitude_test(
        d_s2=d_contam_s2,
        idx_s1_in_s2=idx1,
        r_k=star_center.pos_px,
        pixel_coords_s1=coords_s1,
        pixel_coords_s2=coords_s2,
        prf_model=prf,
        sigma_phot_s2=sigma_phot_s2,
        sigma_wcs_tot=cov_wcs,
        f_t_max=50000.0,
    )
    assert app_contam is True
    assert h_contam is not None and h_contam > 25.0

    # 3) Simetria bit a bit de D^2_jk(s)
    d2_jk = compute_symmetrized_d2(
        star_center.pos_px,
        star_edge.pos_px,
        500.0,
        coords_s2,
        prf,
        sigma_phot_s2,
        cov_wcs,
    )
    d2_kj = compute_symmetrized_d2(
        star_edge.pos_px,
        star_center.pos_px,
        500.0,
        coords_s2,
        prf,
        sigma_phot_s2,
        cov_wcs,
    )
    assert d2_jk == pytest.approx(d2_kj, rel=0.0, abs=1e-12)
    assert d2_jk > 4.0

    # 4) Consistencia entre estimador MLE e integracion marginal con evaluacion directa
    alpha_mle = estimate_level0_alpha_mle(
        d_clean_s2,
        star_center.pos_px,
        coords_s2,
        prf,
        sigma_phot_s2,
        cov_wcs,
        alpha_low=10.0,
        alpha_high=5000.0,
    )
    assert alpha_mle == pytest.approx(600.0, rel=1e-3)
    ll_marg = integrate_level0_marginal_loglik(
        d_clean_s2,
        star_center.pos_px,
        coords_s2,
        prf,
        sigma_phot_s2,
        cov_wcs,
        alpha_min=10.0,
        f_t_max=5000.0,
    )
    assert np.isfinite(ll_marg)


def test_agh_batch_consistency_and_marginal_loglik_vs_scipy_quad() -> None:
    """Verifica equivalencia `< 1e-10` en `eval_loglik_batch` y `< 1e-5` vs `quad` a `SNR_phot=1e3`."""
    coords = _make_synthetic_grid(7)
    n_pix = coords.shape[0]
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)

    r_star = np.array([3.34, 2.71], dtype=np.float64)
    p_star, _ = prf.evaluate(r_star, coords)

    alpha_true = 1000.0
    snr_phot = 1.0e3
    sigma_pix = (alpha_true / snr_phot) * float(np.linalg.norm(p_star))
    var_phot = np.full(n_pix, sigma_pix ** 2, dtype=np.float64)
    sigma_phot = build_photonic_covariance(var_phot, coords)
    c_prf = (0.015 ** 2) * np.eye(n_pix, dtype=np.float64)

    rng = np.random.default_rng(98765)
    dr_sim = np.array([0.025, -0.018], dtype=np.float64)
    p_sim, _ = prf.evaluate(r_star + dr_sim, coords)
    d_synth = (
        alpha_true * (p_sim + 0.015 * rng.standard_normal(n_pix))
        + sigma_pix * rng.standard_normal(n_pix)
    )

    alpha_min = 2.0
    f_t_max = 20000.0
    test_alphas = np.array([250.0, 600.0, 1000.0, 2000.0, 4500.0], dtype=np.float64)

    for regime, swcs in [("linear", 0.04), ("gauss_hermite", 0.08)]:
        cov_wcs = np.diag([swcs ** 2, swcs ** 2])

        # 1) Consistencia exacta `< 1e-10` entre eval_loglik_batch y evaluate_level0_loglik
        prep = _prepare_star_spectral_model(
            r_k=r_star,
            pixel_coords=coords,
            prf_model=prf,
            sigma_phot=sigma_phot,
            sigma_wcs_tot=cov_wcs,
            c_prf=c_prf,
            regime_override=regime,  # type: ignore[arg-type]
        )
        batch_vals = prep.eval_loglik_batch(prep.transform_data(d_synth), test_alphas)
        single_vals = np.array(
            [
                evaluate_level0_loglik(
                    d=d_synth,
                    alpha=float(a),
                    r_k=r_star,
                    pixel_coords=coords,
                    prf_model=prf,
                    sigma_phot=sigma_phot,
                    sigma_wcs_tot=cov_wcs,
                    c_prf=c_prf,
                    regime_override=regime,  # type: ignore[arg-type]
                ).log_lik
                for a in test_alphas
            ],
            dtype=np.float64,
        )
        assert float(np.max(np.abs(batch_vals - single_vals))) < 1e-10

        # 2) Exactitud `< 1e-5` de integrate_level0_marginal_loglik contra scipy.integrate.quad
        ll_marginal = integrate_level0_marginal_loglik(
            d=d_synth,
            r_k=r_star,
            pixel_coords=coords,
            prf_model=prf,
            sigma_phot=sigma_phot,
            sigma_wcs_tot=cov_wcs,
            alpha_min=alpha_min,
            f_t_max=f_t_max,
            c_prf=c_prf,
            regime_override=regime,  # type: ignore[arg-type]
        )

        ll_ref = evaluate_level0_loglik(
            d=d_synth,
            alpha=alpha_true,
            r_k=r_star,
            pixel_coords=coords,
            prf_model=prf,
            sigma_phot=sigma_phot,
            sigma_wcs_tot=cov_wcs,
            c_prf=c_prf,
            regime_override=regime,  # type: ignore[arg-type]
        ).log_lik

        def integrand(a_val: float) -> float:
            ll_a = evaluate_level0_loglik(
                d=d_synth,
                alpha=float(a_val),
                r_k=r_star,
                pixel_coords=coords,
                prf_model=prf,
                sigma_phot=sigma_phot,
                sigma_wcs_tot=cov_wcs,
                c_prf=c_prf,
                regime_override=regime,  # type: ignore[arg-type]
            ).log_lik
            prior_a = float(alpha_prior_pdf(float(a_val), alpha_min, f_t_max))
            return float(np.exp(ll_a - ll_ref)) * prior_a

        quad_val, _ = quad(
            integrand,
            alpha_min,
            f_t_max,
            points=[alpha_true * 0.8, alpha_true, alpha_true * 1.2],
            epsabs=1e-11,
            epsrel=1e-9,
            limit=200,
        )
        ll_quad = ll_ref + float(np.log(quad_val))
        assert abs(ll_marginal - ll_quad) < 1e-5, (
            f"Regimen {regime}: |{ll_marginal} - {ll_quad}| = {abs(ll_marginal - ll_quad)}"
        )
