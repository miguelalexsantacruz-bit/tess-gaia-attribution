"""Pruebas unitarias SINTETICAS de Nivel 1: escala temporal, mascara AF, plantillas y prior.

NOTA: Todos los datos empleados en este archivo son explicitamente SINTETICOS.
"""

from __future__ import annotations

import importlib.util
import numpy as np
import pytest
from scipy.integrate import quad

from tess_gaia_attribution.config import C1Constants, Level1NoiseParams
from tess_gaia_attribution.level1.depth_prior import (
    build_depth_prior,
    depth_prior_pdf,
    depth_prior_quadrature,
)
from tess_gaia_attribution.level1.ephemeris_grid import build_ephemeris_grid
from tess_gaia_attribution.level1.likelihood import evaluate_level1_bf
from tess_gaia_attribution.level1.scan_mask import (
    apply_scan_angle_mask,
    compute_geometric_scan_mask,
    resolve_af_window_thresholds,
)
from tess_gaia_attribution.level1.templates import (
    EmpiricalFoldedTemplate,
    TrapezoidalTemplate,
    build_eclipse_template,
)
from tess_gaia_attribution.level1.time_scale import (
    BTJD_OFFSET_JD_TDB,
    GAIA_EPOCH_JD_TCB,
    IAU_1977_T0_JD,
    IAU_2006_L_B,
    IAU_2006_TDB_0_S,
    fairhead_annual_periodic_s,
    gaia_tcb_to_btjd,
    gaia_tcb_to_btjd_analytic,
)
from tess_gaia_attribution.types import (
    EphemerisGrid,
    EphemerisMixture,
    EphemerisMode,
    GaiaEpochSeries,
    GaiaNeighbor,
    StarFluxBounds,
)


def test_time_scale_tcb_to_tdb_to_btjd_conversion() -> None:
    # Epoca sintetica ~J2020 (3652.5 d despues de J2010.0)
    t_gaia = np.array([0.0, 1802.5, 3652.5], dtype=np.float64)
    btjd_an = gaia_tcb_to_btjd_analytic(t_gaia)
    btjd_def = gaia_tcb_to_btjd(t_gaia)

    # En t_Gaia = 1802.5 d (JD_TCB = 2457000.0), TDB atrasa ~18.9 s respecto a TCB
    expected_drift_s = (
        -IAU_2006_L_B * (2_457_000.0 - IAU_1977_T0_JD) * 86_400.0 + IAU_2006_TDB_0_S
    )
    assert np.isclose(btjd_an[1] * 86_400.0, expected_drift_s, rtol=1e-12, atol=1e-9)
    assert -25.0 < (btjd_an[2] - (3652.5 - 1802.5)) * 86_400.0 < -18.0

    # Termino periodico anual de Fairhead & Bretagnon acotado en ~[-1.7 ms, +1.7 ms]
    per_s = fairhead_annual_periodic_s(np.linspace(0.0, 365.25, 50))
    assert float(np.max(np.abs(per_s))) == pytest.approx(0.001657, rel=0.05)

    if importlib.util.find_spec("astropy") is not None:
        # Con astropy instalado debe coincidir a precision sub-microsegundo (< 1e-11 d)
        np.testing.assert_allclose(btjd_def, btjd_an, rtol=0.0, atol=1e-11)
    else:
        np.testing.assert_allclose(btjd_def, btjd_an, rtol=0.0, atol=1e-15)
    assert GAIA_EPOCH_JD_TCB - BTJD_OFFSET_JD_TDB == -1802.5


def test_flag_filtering_retains_rejected_by_variability() -> None:
    n_ep = 20
    t_btjd = np.linspace(2000.0, 2600.0, n_ep)
    flux = np.full(n_ep, 5000.0, dtype=np.float64)
    sigma = np.full(n_ep, 10.0, dtype=np.float64)
    psi = np.linspace(0.0, np.pi, n_ep)

    rej_phot = np.zeros(n_ep, dtype=bool)
    rej_phot[[2, 7]] = True
    sigma[5] = 0.0
    sigma[9] = -3.0

    # Marcar la mitad de las epocas validas con rejected_by_variability = True
    rej_var = np.zeros(n_ep, dtype=bool)
    rej_var[[0, 1, 3, 4, 6, 8, 10, 11]] = True

    series = GaiaEpochSeries(
        star_id="SYNTH_VAR_STAR",
        t_btjd=t_btjd,
        flux=flux,
        sigma_flux=sigma,
        scan_angle_rad=psi,
        rejected_by_photometry=rej_phot,
        rejected_by_variability=rej_var,
        is_synthetic=True,
    )
    res = apply_scan_angle_mask(series, g_mag_star=13.0, neighbors=())

    # Exactamente 4 descartadas (2 por fotometria + 2 por sigma <= 0); CERO por variabilidad
    assert res.n_total == 20
    assert res.n_valid_photometry == 16
    assert res.n_clean == 16
    assert res.unresolved_gaia_pair is False
    for idx_v in [0, 1, 3, 4, 6, 8, 10, 11]:
        assert bool(res.clean_mask[idx_v]) is True
    for idx_bad in [2, 5, 7, 9]:
        assert bool(res.clean_mask[idx_bad]) is False


def test_af_window_geometry_harmonic_audit_and_hard_thresholds() -> None:
    constants = C1Constants()
    # Vecina sintetica a theta = 1.60" (< 2.5") en PA = 0.0 rad, brillante (Delta G = +1.0 <= 3.0)
    nb_close = GaiaNeighbor(
        neighbor_id="SYNTH_NB_1P6",
        sep_arcsec=1.60,
        pa_rad=0.0,
        g_mag=14.0,
        is_synthetic=True,
    )
    # Vecina muy tenue (Delta G = +4.5 > 3.0) a 1.0" -> NO debe enmascarar
    nb_faint = GaiaNeighbor(
        neighbor_id="SYNTH_NB_FAINT",
        sep_arcsec=1.00,
        pa_rad=0.5 * np.pi,
        g_mag=17.5,
        is_synthetic=True,
    )

    # Para theta = 1.60", PA = 0:
    # Delta_AL = 1.60 * |cos(psi)| < 0.80" <=> |cos(psi)| < 0.5 <=> psi in (pi/3, 2*pi/3)
    # Delta_AC = 1.60 * |sin(psi)|: en psi = pi/2, Delta_AL = 0 < 0.80", PERO Delta_AC = 1.60" >= 1.50"!
    # En psi = pi/2 - 0.40 (~1.1708 rad): cos = 0.389 (< 0.5 -> AL = 0.623" < 0.80"),
    # sin = 0.921 -> AC = 1.474" < 1.50" -> ENMASCARADA!
    psi_special = np.array(
        [
            0.0,  # AL = 1.60", AC = 0.00" -> conservada
            0.5 * np.pi,  # AL = 0.00" < 0.80", AC = 1.60" >= 1.50" -> conservada!
            0.5 * np.pi - 0.40,  # AL = 0.623" < 0.80", AC = 1.474" < 1.50" -> enmascarada!
        ],
        dtype=np.float64,
    )
    psi_extra = np.linspace(-0.30, 0.30, 22)  # todas con AL >= 1.6*cos(0.3)=1.528" -> conservadas
    psi_all = np.concatenate((psi_special, psi_extra))
    n_ep = psi_all.size
    t_btjd = np.linspace(2100.0, 2800.0, n_ep)
    sigma = np.full(n_ep, 5.0, dtype=np.float64)
    rej = np.zeros(n_ep, dtype=bool)

    geo = compute_geometric_scan_mask(
        time_d=t_btjd,
        sigma_e_s=sigma,
        scan_angle_rad=psi_all,
        rejected_by_photometry=rej,
        g_mag_star=13.0,
        neighbors=[nb_close, nb_faint],
        constants=constants,
    )
    assert bool(geo.af_window_keep_mask[0]) is True
    assert bool(geo.af_window_keep_mask[1]) is True
    assert bool(geo.af_window_keep_mask[2]) is False
    assert geo.n_clean == n_ep - 1
    assert geo.unresolved_gaia_pair is False

    # Auditoria armonica: inyectar modulacion fuerte cos(2*(psi - PA)) -> scan_angle_contaminated = True
    flux_contam = 1000.0 + 120.0 * np.cos(2.0 * (psi_all - nb_close.pa_rad))
    series_contam = GaiaEpochSeries(
        star_id="SYNTH_SCAN_CONTAM",
        t_btjd=t_btjd,
        flux=flux_contam,
        sigma_flux=sigma,
        scan_angle_rad=psi_all,
        rejected_by_photometry=rej,
        is_synthetic=True,
    )
    res_contam = apply_scan_angle_mask(series_contam, g_mag_star=13.0, neighbors=[nb_close])
    assert res_contam.scan_angle_contaminated is True
    assert res_contam.max_abs_r_scan > 0.95
    assert res_contam.min_harmonic_p_value < 1e-6

    # Verificar que scan_angle_contaminated neutraliza BF_{1,k} == 1 (ln_bf == 0.0)
    eph = EphemerisMixture(
        modes=(EphemerisMode("P", 2100.0, 3.0, np.diag([1e-6, 1e-8])),),
        d_tess_d=0.15,
    )
    grid = build_ephemeris_grid(eph, t_btjd[res_contam.clean_mask])
    tmpl = build_eclipse_template(0.1, 0.15)
    dummy_bounds = StarFluxBounds(
        star_id="SYNTH_SCAN_CONTAM",
        f_t_min=500.0,
        f_t_max=5000.0,
        sigma_phot_eff=2.0,
        alpha_min=4.0,
        bprp_forbidden=True,
        in_spatial_domain=True,
        passes_flux_ceiling=True,
        is_member=True,
        delta_gt_max_mag=2.5,
    )
    noise = Level1NoiseParams(p_out=0.02, sigma_out=0.10, sigma_jit_inst=0.005, sigma_act=0.005)
    bf_contam = evaluate_level1_bf(
        series_contam, res_contam, grid, tmpl, 300.0, dummy_bounds, noise
    )
    assert bf_contam.neutralized is True
    assert bf_contam.ln_bf == 0.0
    assert bf_contam.scan_angle_contaminated is True

    # Umbral duro 1: vecina a theta = 0.65" < 0.80" -> unresolved_gaia_pair = True
    nb_sub08 = GaiaNeighbor("SYNTH_NB_0P65", sep_arcsec=0.65, pa_rad=0.2, g_mag=13.5, is_synthetic=True)
    res_sub08 = apply_scan_angle_mask(series_contam, g_mag_star=13.0, neighbors=[nb_sub08])
    assert res_sub08.unresolved_gaia_pair is True
    assert "SYNTH_NB_0P65" in res_sub08.unresolved_neighbor_ids

    # Umbral duro 2: N_clean < 10 incluso sin vecinas -> unresolved_gaia_pair = True
    series_short = GaiaEpochSeries(
        star_id="SYNTH_SHORT",
        t_btjd=t_btjd[:8],
        flux=np.full(8, 1000.0),
        sigma_flux=np.full(8, 5.0),
        scan_angle_rad=psi_all[:8],
        rejected_by_photometry=np.zeros(8, dtype=bool),
        is_synthetic=True,
    )
    res_short = apply_scan_angle_mask(series_short, g_mag_star=13.0, neighbors=())
    assert res_short.n_clean == 8
    assert res_short.unresolved_gaia_pair is True


def test_level1_templates_and_depth_priors() -> None:
    # Plantilla trapezoidal (m < 0.5)
    tmpl_trap = build_eclipse_template(0.2, d_tess_d=0.20, t_exp_d=0.02)
    assert isinstance(tmpl_trap, TrapezoidalTemplate)
    assert tmpl_trap.d_eff_d == pytest.approx(0.19)
    s_vals = tmpl_trap.evaluate(np.array([10.0, 10.09, 10.10]), 10.0, 4.0)
    assert s_vals[0] == pytest.approx(1.0)
    assert 0.0 < s_vals[1] < 1.0
    assert s_vals[2] == 0.0

    # Plantilla empirica plegada (m >= 0.5)
    ph_emp = np.linspace(0.0, 0.98, 50)
    fl_emp = 1000.0 - 250.0 * np.cos(2.0 * np.pi * ph_emp)  # minimo en fase 0.0
    tmpl_emp = build_eclipse_template(
        0.75, d_tess_d=0.40, folded_phase=ph_emp, folded_flux=fl_emp
    )
    assert isinstance(tmpl_emp, EmpiricalFoldedTemplate)
    s_emp = tmpl_emp.evaluate(np.array([0.0, 1.0, 2.0]), 0.0, 2.0)
    assert s_emp[0] == pytest.approx(1.0, abs=1e-3)
    assert s_emp[1] == pytest.approx(0.0, abs=1e-3)
    assert s_emp[2] == pytest.approx(1.0, abs=1e-3)

    # Prior de profundidad aislada vs par cercano / exclusion
    b_iso = StarFluxBounds(
        star_id="SYNTH_ISO",
        f_t_min=800.0,
        f_t_max=1200.0,
        sigma_phot_eff=1.0,
        alpha_min=2.0,
        bprp_forbidden=False,
        in_spatial_domain=True,
        passes_flux_ceiling=True,
        is_member=True,
        f_t_tic=1000.0,
    )
    p_iso = build_depth_prior(200.0, b_iso)
    assert p_iso.kind == "truncated_lognormal"
    int_iso, _ = quad(lambda d: float(depth_prior_pdf(d, p_iso)), p_iso.delta_low, p_iso.delta_high)
    assert int_iso == pytest.approx(1.0, rel=1e-8)

    b_close = StarFluxBounds(
        star_id="SYNTH_CLOSE",
        f_t_min=500.0,
        f_t_max=2000.0,
        sigma_phot_eff=1.0,
        alpha_min=2.0,
        bprp_forbidden=True,
        in_spatial_domain=True,
        passes_flux_ceiling=True,
        is_member=True,
        delta_gt_max_mag=2.5,
    )
    p_close = build_depth_prior(300.0, b_close)
    assert p_close.kind == "log_uniform"
    assert p_close.delta_low == pytest.approx(0.6 * 300.0 / 2000.0)
    assert p_close.delta_high == pytest.approx(1.5 * 300.0 / 500.0)
    _, w_q = depth_prior_quadrature(p_close)
    assert np.sum(w_q) == pytest.approx(1.0)

    # Exclusion cuando 0.6 * alpha / F_max > 1
    p_excl = build_depth_prior(4000.0, b_close)
    assert p_excl.is_valid is False
    assert p_excl.kind == "excluded"


def test_ephemeris_grid_conditional_bivariate_prior_matches_direct_mc() -> None:
    """Verifica `< 0.15 nats` contra MC directo del prior bivariado `(T_0, P)` con `rho = -0.7`."""
    t0_hat = 1500.0
    p_hat = 4.0
    d_tess = 0.20

    # Prior bivariado correlacionado en (T_0, P) con rho = -0.7 y brazo n_mid = 300 ciclos
    sigma_t0 = 0.015
    sigma_p = 4.0e-4
    rho = -0.7
    cov_t0_p = rho * sigma_t0 * sigma_p
    cov_eph = np.array(
        [[sigma_t0 ** 2, cov_t0_p], [cov_t0_p, sigma_p ** 2]],
        dtype=np.float64,
    )

    rng = np.random.default_rng(20260901)
    in_t = t0_hat + np.array([250.0, 275.0, 300.0, 325.0, 350.0]) * p_hat
    out_t = t0_hat + (np.arange(252, 348, 3, dtype=np.float64) + 0.42) * p_hat
    t_gaia = np.sort(np.concatenate((in_t, out_t)))
    n_ep = t_gaia.size

    tmpl = build_eclipse_template(0.1, d_tess)
    s_true = tmpl.evaluate(t_gaia, t0_hat, p_hat)
    f0_true = 8000.0
    delta_true = 0.12
    sig_flux = np.full(n_ep, 150.0, dtype=np.float64)
    flux = f0_true * (1.0 - delta_true * s_true) + rng.normal(0.0, 80.0, size=n_ep)

    series = GaiaEpochSeries(
        star_id="SYNTH_BIVAR_STAR",
        t_btjd=t_gaia,
        flux=flux,
        sigma_flux=sig_flux,
        scan_angle_rad=np.linspace(0.0, 2.0 * np.pi, n_ep),
        rejected_by_photometry=np.zeros(n_ep, dtype=bool),
        is_synthetic=True,
    )
    scan_res = apply_scan_angle_mask(series, g_mag_star=12.0, neighbors=())

    eph_mix = EphemerisMixture(
        modes=(EphemerisMode("P", t0_hat, p_hat, cov_eph),),
        d_tess_d=d_tess,
    )
    grid_cond = build_ephemeris_grid(eph_mix, t_gaia)

    bounds = StarFluxBounds(
        star_id="SYNTH_BIVAR_STAR",
        f_t_min=6000.0,
        f_t_max=10000.0,
        sigma_phot_eff=2.0,
        alpha_min=4.0,
        bprp_forbidden=False,
        in_spatial_domain=True,
        passes_flux_ceiling=True,
        is_member=True,
        f_t_tic=8000.0,
    )
    alpha_eval = delta_true * 8000.0
    noise = Level1NoiseParams(p_out=0.01, sigma_out=0.08, sigma_jit_inst=0.002, sigma_act=0.002)

    bf_cond = evaluate_level1_bf(series, scan_res, grid_cond, tmpl, alpha_eval, bounds, noise)

    # Referencia Monte Carlo directa desde N((T_0_hat, P_hat), cov_eph) sin reparametrizar
    n_mc_direct = 8000
    draws_t0_p = rng.multivariate_normal(
        mean=np.array([t0_hat, p_hat], dtype=np.float64),
        cov=cov_eph,
        size=n_mc_direct,
    )
    grid_direct_mc = EphemerisGrid(
        t_mid_nodes_btjd=draws_t0_p[:, 0],
        period_nodes_d=draws_t0_p[:, 1],
        weights=np.full(n_mc_direct, 1.0 / float(n_mc_direct), dtype=np.float64),
        mode_indices=np.zeros(n_mc_direct, dtype=np.int64),
        t_mid_gaia_btjd=grid_cond.t_mid_gaia_btjd,
        delta_t_gaia_d=grid_cond.delta_t_gaia_d,
        d_eff_d=grid_cond.d_eff_d,
        sigma_t_mid_eff_d=grid_cond.sigma_t_mid_eff_d,
        sigma_p_drift_d=grid_cond.sigma_p_drift_d,
        n_eff_2d=grid_cond.n_eff_2d,
        regime=grid_cond.regime,
        gaia_phase_lost=False,
    )
    bf_mc = evaluate_level1_bf(series, scan_res, grid_direct_mc, tmpl, alpha_eval, bounds, noise)

    assert bf_cond.ln_bf > 5.0
    assert abs(bf_cond.ln_bf - bf_mc.ln_bf) < 0.15, (
        f"|ln_bf_cond ({bf_cond.ln_bf:.4f}) - ln_bf_mc ({bf_mc.ln_bf:.4f})| >= 0.15"
    )


def test_af_window_class_exact_g13_boundary_and_asymmetric_pair() -> None:
    """Verifica frontera exacta G = 13.0 (2D, 1.15\") vs G = 13.001 (1D, 0.80\") y par asimetrico."""
    constants = C1Constants()

    with pytest.raises(ValueError):
        resolve_af_window_thresholds(float("nan"), constants)

    # 1) Frontera exacta G = 13.0 -> 2D_G_le_13 vs G = 13.001 -> 1D_G_gt_13
    wc_2d, al_2d, ac_2d, min_sep_2d = resolve_af_window_thresholds(13.0, constants)
    assert wc_2d == "2D_G_le_13"
    assert al_2d == pytest.approx(1.15)
    assert ac_2d == pytest.approx(1.50)
    assert min_sep_2d == pytest.approx(1.15)

    wc_1d, al_1d, ac_1d, min_sep_1d = resolve_af_window_thresholds(13.001, constants)
    assert wc_1d == "1D_G_gt_13"
    assert al_1d == pytest.approx(0.80)
    assert ac_1d == pytest.approx(1.50)
    assert min_sep_1d == pytest.approx(0.80)

    # Epoca sintetica con theta = 1.40", PA = 0, dpsi = arccos(1.00 / 1.40):
    # Delta_AL = 1.00" in [0.80", 1.15") y Delta_AC = sqrt(1.40^2 - 1.00^2) = 0.9798" < 1.50":
    # -> Enmascarada en G = 13.0 (2D), conservada en G = 13.001 (1D)
    dpsi_test = float(np.arccos(1.00 / 1.40))
    psi_vec = np.concatenate(([dpsi_test], np.zeros(14, dtype=np.float64)))
    t_vec = np.linspace(2000.0, 2500.0, psi_vec.size)
    sig_vec = np.full(psi_vec.size, 5.0, dtype=np.float64)
    rej_vec = np.zeros(psi_vec.size, dtype=bool)
    nb_1p4 = GaiaNeighbor("SYNTH_NB_1P4", sep_arcsec=1.40, pa_rad=0.0, g_mag=14.0, is_synthetic=True)

    mask_g13 = compute_geometric_scan_mask(
        t_vec, sig_vec, psi_vec, rej_vec, g_mag_star=13.0, neighbors=[nb_1p4], constants=constants
    )
    mask_g13001 = compute_geometric_scan_mask(
        t_vec, sig_vec, psi_vec, rej_vec, g_mag_star=13.001, neighbors=[nb_1p4], constants=constants
    )
    assert mask_g13.window_class == "2D_G_le_13"
    assert mask_g13.gaia_min_sep_applied_arcsec == pytest.approx(1.15)
    assert bool(mask_g13.af_window_keep_mask[0]) is False
    assert mask_g13.n_clean == 14
    assert mask_g13.unresolved_gaia_pair is False

    assert mask_g13001.window_class == "1D_G_gt_13"
    assert mask_g13001.gaia_min_sep_applied_arcsec == pytest.approx(0.80)
    assert bool(mask_g13001.af_window_keep_mask[0]) is True
    assert mask_g13001.n_clean == 15
    assert mask_g13001.unresolved_gaia_pair is False

    # 2) Par sintetico asimetrico en theta = 1.00":
    #    - brighter (G = 12.0 <= 13.0, ventana 2D): unresolved_gaia_pair = True y n_clean == 0
    #    - fainter  (G = 13.5 > 13.0, ventana 1D): unresolved_gaia_pair = False con epocas limpias
    n_ep = 24
    t_asym = np.linspace(2100.0, 2700.0, n_ep)
    sig_asym = np.full(n_ep, 6.0, dtype=np.float64)
    rej_asym = np.zeros(n_ep, dtype=bool)
    # 16 epocas casi alineadas con PA = 0 (Delta_AL = 1.00*cos(dpsi) >= 0.955" >= 0.80") + 8 ortogonales
    psi_asym = np.concatenate(
        (
            np.linspace(-0.30, 0.30, 16),
            np.linspace(0.45 * np.pi, 0.55 * np.pi, 8),
        )
    )

    nb_fainter_for_brighter = GaiaNeighbor(
        neighbor_id="SYNTH_ASYM_FAINTER",
        sep_arcsec=1.00,
        pa_rad=0.0,
        g_mag=13.5,
        is_synthetic=True,
    )
    nb_brighter_for_fainter = GaiaNeighbor(
        neighbor_id="SYNTH_ASYM_BRIGHTER",
        sep_arcsec=1.00,
        pa_rad=np.pi,
        g_mag=12.0,
        is_synthetic=True,
    )

    res_brighter = compute_geometric_scan_mask(
        time_d=t_asym,
        sigma_e_s=sig_asym,
        scan_angle_rad=psi_asym,
        rejected_by_photometry=rej_asym,
        g_mag_star=12.0,
        neighbors=[nb_fainter_for_brighter],
        constants=constants,
    )
    assert res_brighter.window_class == "2D_G_le_13"
    assert res_brighter.gaia_min_sep_applied_arcsec == pytest.approx(1.15)
    assert res_brighter.n_clean == 0
    assert res_brighter.unresolved_gaia_pair is True
    assert res_brighter.unresolved_neighbor_ids == ("SYNTH_ASYM_FAINTER",)

    res_fainter = compute_geometric_scan_mask(
        time_d=t_asym,
        sigma_e_s=sig_asym,
        scan_angle_rad=psi_asym,
        rejected_by_photometry=rej_asym,
        g_mag_star=13.5,
        neighbors=[nb_brighter_for_fainter],
        constants=constants,
    )
    assert res_fainter.window_class == "1D_G_gt_13"
    assert res_fainter.gaia_min_sep_applied_arcsec == pytest.approx(0.80)
    assert res_fainter.n_clean == 16
    assert res_fainter.unresolved_gaia_pair is False
    assert res_fainter.unresolved_neighbor_ids == ()
