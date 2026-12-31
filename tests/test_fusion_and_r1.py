"""Pruebas unitarias SINTETICAS de Fusion acoplada, Mundo Abierto y Residuo R1 (Secciones 5.1-5.2).

NOTA: Todos los datos empleados en este archivo son explicitamente SINTETICOS.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest

from tess_gaia_attribution.config import Level1NoiseParams
from tess_gaia_attribution.fusion.bayesian_fusion import fuse_level0_level1
from tess_gaia_attribution.fusion.open_world import evaluate_open_world_gate
from tess_gaia_attribution.fusion.residual_r1 import (
    compute_r1_residual,
    symmetric_zca_whiten,
)
from tess_gaia_attribution.level0.covariance import build_photonic_covariance
from tess_gaia_attribution.level0.flux_bounds import compute_star_flux_bounds
from tess_gaia_attribution.level0.prf import AnalyticGaussianPRF
from tess_gaia_attribution.level1.ephemeris_grid import build_ephemeris_grid
from tess_gaia_attribution.level1.likelihood import (
    compute_level1_loo_pit,
    precompute_level1_depth_curve,
)
from tess_gaia_attribution.level1.scan_mask import apply_scan_angle_mask
from tess_gaia_attribution.level1.templates import build_eclipse_template
from tess_gaia_attribution.types import (
    CandidateStar,
    DifferentialImage,
    EphemerisMixture,
    EphemerisMode,
    GaiaEpochSeries,
    GaiaNeighbor,
)


def _make_grid_coords(size: int = 7) -> np.ndarray:
    ax = np.arange(size, dtype=np.float64)
    uu, vv = np.meshgrid(ax, ax, indexing="xy")
    return np.column_stack((uu.ravel(), vv.ravel()))


def test_coupled_fusion_breaks_tess_degeneracy_and_aggregates_unresolved_pairs() -> None:
    coords = _make_grid_coords(7)
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    var_phot = np.full(coords.shape[0], 9.0, dtype=np.float64)
    sigma_phot = build_photonic_covariance(var_phot, coords)
    sigma_wcs = np.diag([0.07 ** 2, 0.07 ** 2])

    # Par cercano resuelto por Gaia (theta = 1.20" in [0.80", 2.5"], ~0.057 px en TESS -> degenerado en Nivel 0)
    star_j = CandidateStar(
        star_id="SYNTH_FUS_J",
        pos_px=np.array([3.30, 3.40]),
        g_mag=12.5,
        min_sep_arcsec=1.20,
        av_max_mag=0.1,
        ruwe=1.05,
        is_synthetic=True,
    )
    star_k = CandidateStar(
        star_id="SYNTH_FUS_K",
        pos_px=np.array([3.357, 3.40]),
        g_mag=12.5,
        min_sep_arcsec=1.20,
        av_max_mag=0.1,
        ruwe=1.65,  # high_ruwe > 1.4
        is_synthetic=True,
    )

    alpha_true = 600.0
    p_j, _ = prf.evaluate(star_j.pos_px, coords)
    diff_img = DifferentialImage(d=alpha_true * p_j, var_phot=var_phot, pixel_coords=coords)

    # Series Gaia sinteticas: star_j presenta eclipses profundos en fase; star_k es constante
    t0, period, d_tess = 1800.0, 4.0, 0.20
    in_t = t0 + np.array([100, 120, 140, 160, 180], dtype=np.float64) * period
    out_t = t0 + (np.arange(101, 131, dtype=np.float64) + 0.45) * period
    t_gaia = np.sort(np.concatenate((in_t, out_t)))
    n_ep = t_gaia.size
    # Angulos de barrido perpendiculares a PA = pi/2 (psi ~ pi/2 -> Delta_AL = 1.2 > 0.8 -> limpias)
    psi = np.full(n_ep, 0.5 * np.pi, dtype=np.float64) + np.linspace(-0.2, 0.2, n_ep)

    tmpl = build_eclipse_template(0.1, d_tess)
    s_vals = tmpl.evaluate(t_gaia, t0, period)
    rng = np.random.default_rng(20260801)
    f0 = 4000.0
    sig_g = np.full(n_ep, 12.0, dtype=np.float64)

    series_j = GaiaEpochSeries(
        star_id="SYNTH_FUS_J",
        t_btjd=t_gaia,
        flux=f0 * (1.0 - 0.18 * s_vals) + rng.normal(0.0, 12.0, n_ep),
        sigma_flux=sig_g,
        scan_angle_rad=psi,
        rejected_by_photometry=np.zeros(n_ep, dtype=bool),
        is_synthetic=True,
    )
    series_k = GaiaEpochSeries(
        star_id="SYNTH_FUS_K",
        t_btjd=t_gaia,
        flux=f0 + rng.normal(0.0, 12.0, n_ep),
        sigma_flux=sig_g,
        scan_angle_rad=psi,
        rejected_by_photometry=np.zeros(n_ep, dtype=bool),
        is_synthetic=True,
    )

    nb_for_j = [GaiaNeighbor("SYNTH_FUS_K", 1.20, 0.5 * np.pi, 12.5, is_synthetic=True)]
    nb_for_k = [GaiaNeighbor("SYNTH_FUS_J", 1.20, -0.5 * np.pi, 12.5, is_synthetic=True)]
    sm_j = apply_scan_angle_mask(series_j, 12.5, nb_for_j)
    sm_k = apply_scan_angle_mask(series_k, 12.5, nb_for_k)

    eph = EphemerisMixture(
        modes=(EphemerisMode("P", t0, period, np.diag([1e-6, 1e-10])),),
        d_tess_d=d_tess,
    )
    grid_j = build_ephemeris_grid(eph, t_gaia[sm_j.clean_mask])
    grid_k = build_ephemeris_grid(eph, t_gaia[sm_k.clean_mask])
    noise = Level1NoiseParams(p_out=0.01, sigma_out=0.08, sigma_jit_inst=0.002, sigma_act=0.001)

    curve_j = precompute_level1_depth_curve(series_j, sm_j, grid_j, tmpl, noise)
    curve_k = precompute_level1_depth_curve(series_k, sm_k, grid_k, tmpl, noise)

    fus = fuse_level0_level1(
        diff_image=diff_img,
        stars=[star_j, star_k],
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
        level1_curves={"SYNTH_FUS_J": curve_j, "SYNTH_FUS_K": curve_k},
        scan_masks={"SYNTH_FUS_J": sm_j, "SYNTH_FUS_K": sm_k},
    )
    # En Nivel 0 ambas eran casi equiprobables (~0.5 / ~0.5); tras Nivel 1, star_j domina > 0.999
    assert abs(fus.p0_all[1] - fus.p0_all[2]) < 0.25
    assert fus.p01_all[1] > 0.999
    assert fus.leader_star_id == "SYNTH_FUS_J"
    assert fus.high_ruwe["SYNTH_FUS_J"] is False
    assert fus.high_ruwe["SYNTH_FUS_K"] is True

    # Ahora probar par no resuelto (< 0.80", theta = 0.45") -> probabilidad agregada P_01(H_j U H_k)
    star_u1 = CandidateStar("SYNTH_U1", np.array([3.30, 3.40]), 12.5, min_sep_arcsec=0.45, is_synthetic=True)
    star_u2 = CandidateStar("SYNTH_U2", np.array([3.32, 3.40]), 12.5, min_sep_arcsec=0.45, is_synthetic=True)
    sm_u1 = apply_scan_angle_mask(
        series_j, 12.5, [GaiaNeighbor("SYNTH_U2", 0.45, 0.0, 12.5, is_synthetic=True)]
    )
    sm_u2 = apply_scan_angle_mask(
        series_k, 12.5, [GaiaNeighbor("SYNTH_U1", 0.45, np.pi, 12.5, is_synthetic=True)]
    )
    fus_unres = fuse_level0_level1(
        diff_image=diff_img,
        stars=[star_u1, star_u2],
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
        scan_masks={"SYNTH_U1": sm_u1, "SYNTH_U2": sm_u2},
    )
    assert fus_unres.unresolved_gaia_pair["SYNTH_U1"] is True
    assert ("SYNTH_U1", "SYNTH_U2") in fus_unres.aggregated_pair_probs
    assert fus_unres.aggregated_pair_probs[("SYNTH_U1", "SYNTH_U2")] == pytest.approx(
        fus_unres.p01_all[1] + fus_unres.p01_all[2], abs=1e-12
    )


def test_open_world_gate_rejects_displaced_uncatalogued_source() -> None:
    coords = _make_grid_coords(7)
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    var_phot = np.full(coords.shape[0], 4.0, dtype=np.float64)
    sigma_phot = build_photonic_covariance(var_phot, coords)
    sigma_wcs = np.diag([0.03 ** 2, 0.03 ** 2])

    cat_star = CandidateStar(
        star_id="SYNTH_CAT_ONLY",
        pos_px=np.array([1.80, 1.80]),
        g_mag=12.0,
        min_sep_arcsec=10.0,
        t_mag=11.5,
        is_synthetic=True,
    )

    # 1) Fuente desplazada fuera del catalogo en (4.60, 4.50) -> model_rejected = True
    p_uncat, _ = prf.evaluate(np.array([4.60, 4.50]), coords)
    diff_bad = DifferentialImage(d=500.0 * p_uncat, var_phot=var_phot, pixel_coords=coords)
    ow_bad = evaluate_open_world_gate(
        diff_image=diff_bad,
        stars=[cat_star],
        leader_star_id="SYNTH_CAT_ONLY",
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
        p_emp_q1=0.0001,
    )
    assert ow_bad.delta_ln_l0_free > 10.0
    assert ow_bad.model_rejected is True
    assert float(np.linalg.norm(ow_bad.r_hat_free_px - np.array([4.60, 4.50]))) < 0.15

    # 2) Fuente bien especificada sobre cat_star -> model_rejected = False
    p_cat, _ = prf.evaluate(cat_star.pos_px, coords)
    diff_good = DifferentialImage(d=500.0 * p_cat, var_phot=var_phot, pixel_coords=coords)
    ow_good = evaluate_open_world_gate(
        diff_image=diff_good,
        stars=[cat_star],
        leader_star_id="SYNTH_CAT_ONLY",
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
        p_emp_q1=0.50,
    )
    assert ow_good.delta_ln_l0_free < 1.0
    assert ow_good.model_rejected is False


def test_r1_zca_whitening_covariance_and_pit_normality() -> None:
    coords = _make_grid_coords(5)  # 25 pixeles
    n_pix = coords.shape[0]
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    var_phot = np.linspace(4.0, 9.0, n_pix)
    sigma_phot = build_photonic_covariance(
        var_phot, coords, sigma_bg=0.8, ell_bg_px=1.8, sigma_ramp=0.4
    )

    # 1) Verificacion Monte Carlo de blanqueo ZCA: E[r1_esp * r1_esp^T] ~= I_{N_pix}
    rng = np.random.default_rng(20260820)
    n_mc = 600
    chol = np.linalg.cholesky(sigma_phot)
    samples = np.empty((n_mc, n_pix), dtype=np.float64)
    for m in range(n_mc):
        eps = chol @ rng.standard_normal(n_pix)
        samples[m] = symmetric_zca_whiten(eps, sigma_phot)

    emp_cov = (samples.T @ samples) / float(n_mc)
    np.testing.assert_allclose(np.diag(emp_cov), np.ones(n_pix), atol=0.16)
    off_diag = emp_cov - np.diag(np.diag(emp_cov))
    assert float(np.max(np.abs(off_diag))) < 0.16

    # 2) Objeto R1 completo + normalidad de residuos PIT r1_ep_pit bajo modelo bien especificado
    star = CandidateStar(
        star_id="SYNTH_R1_HOST",
        pos_px=np.array([2.35, 2.40]),
        g_mag=12.0,
        min_sep_arcsec=10.0,
        t_mag=11.6,
        is_synthetic=True,
    )
    sigma_wcs = np.diag([0.02 ** 2, 0.02 ** 2])
    bounds = compute_star_flux_bounds(star, prf, coords, sigma_phot)
    alpha_true = 450.0
    p_star, _ = prf.evaluate(star.pos_px, coords)
    d_obs = alpha_true * p_star + (chol @ rng.standard_normal(n_pix))
    diff_img = DifferentialImage(d=d_obs, var_phot=var_phot, pixel_coords=coords)

    # 120 epocas sinteticas limpias en banda G generadas del mismo modelo fisico
    n_ep = 120
    t0, period, d_tess = 2000.0, 3.5, 0.18
    t_gaia = np.linspace(2000.0, 2600.0, n_ep)
    tmpl = build_eclipse_template(0.1, d_tess)
    s_true = tmpl.evaluate(t_gaia, t0, period)
    delta_true = float(alpha_true / (bounds.f_t_tic or 3000.0))
    f0_g = 5000.0
    noise = Level1NoiseParams(p_out=0.0, sigma_out=0.1, sigma_jit_inst=0.002, sigma_act=0.0)
    sig_g = np.full(n_ep, 15.0, dtype=np.float64)
    sd_tot = np.sqrt((sig_g ** 2) + ((f0_g * noise.sigma_jit_inst) ** 2))
    flux_g = f0_g * (1.0 - delta_true * s_true) + rng.normal(0.0, sd_tot)

    series = GaiaEpochSeries(
        star_id="SYNTH_R1_HOST",
        t_btjd=t_gaia,
        flux=flux_g,
        sigma_flux=sig_g,
        scan_angle_rad=np.linspace(0.0, 4.0 * np.pi, n_ep),
        rejected_by_photometry=np.zeros(n_ep, dtype=bool),
        is_synthetic=True,
    )
    sm = apply_scan_angle_mask(series, 12.0, ())
    eph = EphemerisMixture(
        modes=(EphemerisMode("P", t0, period, np.diag([1e-8, 1e-12])),),
        d_tess_d=d_tess,
    )
    grid = build_ephemeris_grid(eph, t_gaia)
    curve = precompute_level1_depth_curve(series, sm, grid, tmpl, noise)

    fus = fuse_level0_level1(
        diff_image=diff_img,
        stars=[star],
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
        level1_curves={"SYNTH_R1_HOST": curve},
        scan_masks={"SYNTH_R1_HOST": sm},
    )

    r1 = compute_r1_residual(
        diff_image=diff_img,
        stars=[star],
        fusion_result=fus,
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
        leader_gaia_series=series,
        leader_scan_mask=sm,
        leader_ephemeris_grid=grid,
        leader_template=tmpl,
        leader_bounds=bounds,
        level1_noise_params=noise,
        p_emp_calibrator=lambda q: float(np.exp(-0.01 * q)),
    )

    assert r1.r1_esp.shape == (n_pix,)
    assert r1.r1_mix_esp.shape == (n_pix,)
    assert r1.r1_ep_pit.shape == (n_ep,)
    assert r1.q1_esp == pytest.approx(float(np.sum(r1.r1_esp ** 2)))
    assert r1.p_emp_q1 is not None and 0.0 < r1.p_emp_q1 <= 1.0

    # Test de Kolmogorov-Smirnov sobre normalidad N(0, 1) de los residuos PIT
    ks_res = kstest(r1.r1_ep_pit, "norm")
    assert ks_res.pvalue > 0.05


def test_loo_pit_exact_in_b2_regime_over_256_nodes() -> None:
    """Verifica `compute_level1_loo_pit` en regimen B2 (`> 256` nodos) sin truncamiento."""
    rng = np.random.default_rng(20260915)
    n_ep = 60
    t0, period, d_tess = 1500.0, 4.0, 0.20
    t_gaia = np.linspace(2500.0, 3100.0, n_ep)
    tmpl = build_eclipse_template(0.1, d_tess)

    # Configurar covarianza en regimen B2 (4*sigma_T_mid >= P/2) con > 256 nodos
    sigma_t0 = 0.015
    sigma_p = 1.8e-3
    eph_b2 = EphemerisMixture(
        modes=(EphemerisMode("P", t0, period, np.diag([sigma_t0 ** 2, sigma_p ** 2])),),
        d_tess_d=d_tess,
    )
    grid_b2 = build_ephemeris_grid(eph_b2, t_gaia)
    assert grid_b2.regime == "B2"
    assert grid_b2.weights.size > 256

    f0_g = 5000.0
    sig_g = np.full(n_ep, 20.0, dtype=np.float64)
    noise = Level1NoiseParams(p_out=0.01, sigma_out=0.08, sigma_jit_inst=0.002, sigma_act=0.001)
    sd_tot = np.sqrt((sig_g ** 2) + ((f0_g * noise.sigma_jit_inst) ** 2))
    s_true = tmpl.evaluate(t_gaia, t0, period)
    flux_g = f0_g * (1.0 - 0.12 * s_true) + rng.normal(0.0, sd_tot)

    series = GaiaEpochSeries(
        star_id="SYNTH_PIT_B2",
        t_btjd=t_gaia,
        flux=flux_g,
        sigma_flux=sig_g,
        scan_angle_rad=np.linspace(0.0, 3.0 * np.pi, n_ep),
        rejected_by_photometry=np.zeros(n_ep, dtype=bool),
        is_synthetic=True,
    )
    sm = apply_scan_angle_mask(series, 12.0, ())
    coords = _make_grid_coords(5)
    prf = AnalyticGaussianPRF(0.75, is_synthetic=True)
    star = CandidateStar(
        "SYNTH_PIT_B2",
        np.array([2.3, 2.4]),
        12.0,
        min_sep_arcsec=8.0,
        t_mag=11.6,
        is_synthetic=True,
    )
    bounds = compute_star_flux_bounds(star, prf, coords, np.eye(25) * 4.0)

    # Pasada por bloques pequenos (32) debe coincidir a precision de maquina con 1 solo bloque completo
    u_chunked = compute_level1_loo_pit(
        series=series,
        scan_mask=sm,
        ephemeris_grid=grid_b2,
        template=tmpl,
        alpha_hat=400.0,
        star_bounds=bounds,
        noise_params=noise,
        grid_chunk_size=32,
    )
    u_single = compute_level1_loo_pit(
        series=series,
        scan_mask=sm,
        ephemeris_grid=grid_b2,
        template=tmpl,
        alpha_hat=400.0,
        star_bounds=bounds,
        noise_params=noise,
        grid_chunk_size=180,
    )
    np.testing.assert_allclose(u_chunked, u_single, rtol=0.0, atol=1e-13)
    assert np.all((u_chunked > 0.0) & (u_chunked < 1.0))


def test_fusion_unresolved_gaia_pair_respects_2d_vs_1d_window_class() -> None:
    """Verifica en `fuse_level0_level1` el umbral 1.15\" (2D, G=12.0) vs 0.80\" (1D, G=14.0) en sep=1.00\"."""
    coords = _make_grid_coords(7)
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    var_phot = np.full(coords.shape[0], 9.0, dtype=np.float64)
    sigma_phot = build_photonic_covariance(var_phot, coords)
    sigma_wcs = np.diag([0.05 ** 2, 0.05 ** 2])

    p_ref, _ = prf.evaluate(np.array([3.30, 3.40]), coords)
    diff_img = DifferentialImage(d=500.0 * p_ref, var_phot=var_phot, pixel_coords=coords)

    # 1) Par brillante (G = 12.0 <= 13.0, ventana 2D) con min_sep_arcsec = 1.00" (< 1.15"):
    #    unresolved_gaia_pair debe ser True incluso sin pasar scan_masks explicito
    star_2d_a = CandidateStar(
        star_id="SYNTH_2D_A",
        pos_px=np.array([3.30, 3.40]),
        g_mag=12.0,
        min_sep_arcsec=1.00,
        is_synthetic=True,
    )
    star_2d_b = CandidateStar(
        star_id="SYNTH_2D_B",
        pos_px=np.array([3.348, 3.40]),
        g_mag=12.0,
        min_sep_arcsec=1.00,
        is_synthetic=True,
    )
    fus_2d = fuse_level0_level1(
        diff_image=diff_img,
        stars=[star_2d_a, star_2d_b],
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
    )
    assert fus_2d.unresolved_gaia_pair["SYNTH_2D_A"] is True
    assert fus_2d.unresolved_gaia_pair["SYNTH_2D_B"] is True
    assert ("SYNTH_2D_A", "SYNTH_2D_B") in fus_2d.aggregated_pair_probs
    assert fus_2d.aggregated_pair_probs[("SYNTH_2D_A", "SYNTH_2D_B")] == pytest.approx(
        fus_2d.p01_all[1] + fus_2d.p01_all[2], abs=1e-12
    )

    # 2) Misma separacion min_sep_arcsec = 1.00" pero G = 14.0 (> 13.0, ventana 1D >= 0.80"):
    #    unresolved_gaia_pair debe ser False
    star_1d_a = CandidateStar(
        star_id="SYNTH_1D_A",
        pos_px=np.array([3.30, 3.40]),
        g_mag=14.0,
        min_sep_arcsec=1.00,
        is_synthetic=True,
    )
    star_1d_b = CandidateStar(
        star_id="SYNTH_1D_B",
        pos_px=np.array([3.348, 3.40]),
        g_mag=14.0,
        min_sep_arcsec=1.00,
        is_synthetic=True,
    )
    fus_1d = fuse_level0_level1(
        diff_image=diff_img,
        stars=[star_1d_a, star_1d_b],
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
    )
    assert fus_1d.unresolved_gaia_pair["SYNTH_1D_A"] is False
    assert fus_1d.unresolved_gaia_pair["SYNTH_1D_B"] is False
    assert fus_1d.aggregated_pair_probs == {}
