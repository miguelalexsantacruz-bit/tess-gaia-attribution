"""Invariantes obligatorios de la Compuerta C1 — Casos borde A, B y C (Seccion 6.2).

NOTA: Todos los escenarios de este archivo son explicitamente SINTETICOS:
- Caso borde A: cero visitas Gaia dentro de `+/-(D_eff/2 + 4*sigma_{t,eph})`.
- Caso borde B: barrido creciente de `sigma_P` a traves de B1 -> B2 -> B3 con `phi_hat = phi_true`.
- Caso borde C: par sub-WCS `theta_jk = 0.5 * sigma_wcs` a `SNR_phot = 1e3` (determinista y MC).
"""

from __future__ import annotations

import numpy as np

from tess_gaia_attribution.config import C1Constants, Level1NoiseParams
from tess_gaia_attribution.diagnostics.scale_tests import evaluate_scale_diagnostics
from tess_gaia_attribution.fusion.bayesian_fusion import fuse_level0_level1
from tess_gaia_attribution.level0.covariance import build_photonic_covariance
from tess_gaia_attribution.level0.flux_bounds import compute_star_flux_bounds
from tess_gaia_attribution.level0.likelihood import (
    compute_level0_posteriors_and_entropy,
    evaluate_level0_loglik,
    evaluate_level0_null_loglik,
    integrate_level0_marginal_loglik,
)
from tess_gaia_attribution.level0.prf import AnalyticGaussianPRF
from tess_gaia_attribution.level1.ephemeris_grid import build_ephemeris_grid
from tess_gaia_attribution.level1.likelihood import (
    evaluate_level1_bf,
    precompute_level1_depth_curve,
)
from tess_gaia_attribution.level1.power import compute_level1_power
from tess_gaia_attribution.level1.scan_mask import apply_scan_angle_mask
from tess_gaia_attribution.level1.templates import build_eclipse_template
from tess_gaia_attribution.types import (
    CandidateStar,
    DifferentialImage,
    EphemerisMixture,
    EphemerisMode,
    GaiaEpochSeries,
)


# ---------------------------------------------------------------------------
# Caso borde A (Seccion 6.2): cero visitas Gaia en transito
# ---------------------------------------------------------------------------


def test_case_a_zero_visits_in_transit_neutrality() -> None:
    """Caso borde A: sin visitas en `+/-(D_eff/2 + 4*sigma_{t,eph})` -> `|ln BF| < 1e-12`, `Pi_det == 0`."""
    t0_true = 1500.0
    period_true = 5.0
    d_tess = 0.20
    sigma_t0 = 0.002
    sigma_p = 1.0e-5

    # Colocar 40 visitas sinteticas todas en fase ~0.5 (a ~2.5 d del transito >> D_eff/2 + 4*sigma)
    rng = np.random.default_rng(20260601)
    cycle_numbers = np.arange(100, 140, dtype=np.float64)
    t_gaia_btjd = t0_true + (cycle_numbers + 0.5) * period_true + rng.uniform(-0.3, 0.3, 40)

    f0_true = 8000.0
    sigma_flux = np.full(40, 16.0, dtype=np.float64)
    flux = f0_true + rng.normal(0.0, 16.0, size=40)
    psi = np.linspace(0.0, 2.0 * np.pi, 40)

    series = GaiaEpochSeries(
        star_id="SYNTH_CASE_A_1",
        t_btjd=t_gaia_btjd,
        flux=flux,
        sigma_flux=sigma_flux,
        scan_angle_rad=psi,
        rejected_by_photometry=np.zeros(40, dtype=bool),
        is_synthetic=True,
    )

    eph_mix = EphemerisMixture(
        modes=(
            EphemerisMode(
                alias_label="P",
                t0_btjd=t0_true,
                period_d=period_true,
                cov_eph=np.diag([sigma_t0 ** 2, sigma_p ** 2]),
            ),
        ),
        d_tess_d=d_tess,
    )
    scan_res = apply_scan_angle_mask(series, g_mag_star=12.5, neighbors=())
    grid = build_ephemeris_grid(eph_mix, t_gaia_btjd[scan_res.clean_mask])
    tmpl = build_eclipse_template(0.1, d_tess)

    # Verificar geometricamente que ninguna visita esta dentro de +/-(D_eff/2 + 4*sigma_{t,eph})
    n_mid = np.round((grid.t_mid_gaia_btjd - t0_true) / period_true)
    t_mid_hat = t0_true + n_mid * period_true
    max_dn = float(np.max(np.abs(np.round((t_gaia_btjd - t_mid_hat) / period_true))))
    sigma_t_eph_max = float(np.sqrt((grid.sigma_t_mid_eff_d ** 2) + ((max_dn * sigma_p) ** 2)))
    dt_fold = np.abs(
        np.mod(t_gaia_btjd - t0_true + 0.5 * period_true, period_true) - 0.5 * period_true
    )
    assert float(np.min(dt_fold)) > (0.5 * grid.d_eff_d + 4.0 * sigma_t_eph_max)

    # Escena espacial Nivel 0 sintetica con 2 estrellas para verificar P_01(H_k) == P_0(H_k)
    axis = np.arange(0, 7, dtype=np.float64)
    uu, vv = np.meshgrid(axis, axis, indexing="xy")
    coords = np.column_stack((uu.ravel(), vv.ravel()))
    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    var_phot = np.full(coords.shape[0], 4.0, dtype=np.float64)
    sigma_phot = build_photonic_covariance(var_phot, coords)
    sigma_wcs = np.diag([0.03 ** 2, 0.03 ** 2])

    star_1 = CandidateStar(
        star_id="SYNTH_CASE_A_1",
        pos_px=np.array([3.30, 3.40]),
        g_mag=12.5,
        min_sep_arcsec=2.0,
        av_max_mag=0.1,
        is_synthetic=True,
    )
    star_2 = CandidateStar(
        star_id="SYNTH_CASE_A_2",
        pos_px=np.array([3.55, 3.40]),
        g_mag=12.8,
        min_sep_arcsec=2.0,
        av_max_mag=0.1,
        is_synthetic=True,
    )
    b1 = compute_star_flux_bounds(star_1, prf, coords, sigma_phot)
    noise = Level1NoiseParams(p_out=0.02, sigma_out=0.08, sigma_jit_inst=0.002, sigma_act=0.004)

    bf_res = evaluate_level1_bf(series, scan_res, grid, tmpl, 400.0, b1, noise)
    assert abs(bf_res.ln_bf) < 1e-12

    power_res = compute_level1_power(
        t_clean_btjd=t_gaia_btjd[scan_res.clean_mask],
        sigma_clean_e_s=sigma_flux[scan_res.clean_mask],
        f0_ref_e_s=f0_true,
        ephemeris_grid=grid,
        template=tmpl,
        delta_g=0.25,
        noise_params=noise,
        scan_mask=scan_res,
        n_mc=200,
        seed=20260602,
    )
    assert power_res.pi_det == 0.0
    assert power_res.e_n_in_clean == 0.0

    p1, _ = prf.evaluate(star_1.pos_px, coords)
    diff_img = DifferentialImage(d=400.0 * p1, var_phot=var_phot, pixel_coords=coords)
    curve_a = precompute_level1_depth_curve(series, scan_res, grid, tmpl, noise)
    fusion = fuse_level0_level1(
        diff_image=diff_img,
        stars=[star_1, star_2],
        prf_model=prf,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs,
        level1_curves={"SYNTH_CASE_A_1": curve_a},
    )
    np.testing.assert_allclose(fusion.p01_all, fusion.p0_all, rtol=0.0, atol=1e-13)


# ---------------------------------------------------------------------------
# Caso borde B (Seccion 6.2): deriva de fase B1 -> B2 -> B3 y monotonia
# ---------------------------------------------------------------------------


def test_case_b_phase_drift_regimes_and_monotonic_decay() -> None:
    """Caso borde B: barrido creciente de `sigma_P` con `phi_hat = phi_true` en B1 -> B2 -> B3."""
    t0_true = 1500.0
    period_true = 4.0
    d_tess = 0.20  # D_eff = 0.20 d
    sigma_t0 = 5.0e-4

    # Epocas sinteticas de Gaia centradas ~1200 d despues de TESS (n_mid = 300 ciclos)
    # y linea base Delta_t_Gaia = 800 d (ciclos 200..400 respecto de T_0):
    # 45 visitas de barrido de fondo + 3 visitas adicionales en phi_true
    t_bg = np.linspace(t0_true + 200.0 * period_true + 0.7, t0_true + 400.0 * period_true - 0.7, 45)
    t_in = t0_true + np.array([200.0, 300.0, 400.0], dtype=np.float64) * period_true

    t_gaia = np.sort(np.concatenate((t_in, t_bg)))
    n_ep = t_gaia.size
    tmpl = build_eclipse_template(0.1, d_tess)
    s_true = tmpl.evaluate(t_gaia, t0_true, period_true)

    f0_true = 10_000.0
    delta_true = 0.10
    # SNR realista donde la deteccion en Gaia depende de la coherencia de fase de TESS:
    # ~6 visitas en phi_true dan SNR ~ 7.3 (ln BF > 15, Pi_det > 0.90 en B1), mientras que
    # en B2 (~1.9 visitas promedio frente a N_eff ~ 200..850) ln BF y Pi_det caen monotonamente a 0
    sigma_flux = np.full(n_ep, 310.0, dtype=np.float64)
    flux_synth = f0_true * (1.0 - delta_true * s_true)

    series = GaiaEpochSeries(
        star_id="SYNTH_CASE_B",
        t_btjd=t_gaia,
        flux=flux_synth,
        sigma_flux=sigma_flux,
        scan_angle_rad=np.linspace(0.0, 3.0 * np.pi, n_ep),
        rejected_by_photometry=np.zeros(n_ep, dtype=bool),
        is_synthetic=True,
    )
    scan_res = apply_scan_angle_mask(series, g_mag_star=12.0, neighbors=())

    bounds = compute_star_flux_bounds(
        CandidateStar(
            star_id="SYNTH_CASE_B",
            pos_px=np.array([3.0, 3.0]),
            g_mag=12.0,
            min_sep_arcsec=6.0,
            t_mag=11.8,
            is_synthetic=True,
        ),
        AnalyticGaussianPRF(0.75, is_synthetic=True),
        np.column_stack(
            tuple(
                x.ravel()
                for x in np.meshgrid(
                    np.arange(7, dtype=np.float64), np.arange(7, dtype=np.float64)
                )
            )
        ),
        np.eye(49, dtype=np.float64) * 4.0,
    )
    alpha_eval = float(delta_true * (bounds.f_t_tic or 1000.0))
    noise = Level1NoiseParams(p_out=0.01, sigma_out=0.08, sigma_jit_inst=0.002, sigma_act=0.0)

    # Barrido monotono de sigma_P cubriendo B1 (< 1.67e-3), B2 ([1.67e-3, 1.0e-2]) y B3 (> 1.0e-2)
    sigma_p_sweep = [1.0e-5, 3.0e-4, 1.0e-3, 2.2e-3, 5.0e-3, 8.5e-3, 1.25e-2]

    regimes: list[str] = []
    phase_lost_flags: list[bool] = []
    ln_bfs: list[float] = []
    pi_dets: list[float] = []

    for sp in sigma_p_sweep:
        mix = EphemerisMixture(
            modes=(
                EphemerisMode(
                    alias_label="P",
                    t0_btjd=t0_true,
                    period_d=period_true,
                    cov_eph=np.diag([sigma_t0 ** 2, sp ** 2]),
                ),
            ),
            d_tess_d=d_tess,
        )
        grid = build_ephemeris_grid(mix, t_gaia)
        bf_r = evaluate_level1_bf(series, scan_res, grid, tmpl, alpha_eval, bounds, noise)
        pow_r = compute_level1_power(
            t_clean_btjd=t_gaia,
            sigma_clean_e_s=sigma_flux,
            f0_ref_e_s=f0_true,
            ephemeris_grid=grid,
            template=tmpl,
            delta_g=delta_true,
            noise_params=noise,
            scan_mask=scan_res,
            n_mc=200,
            seed=20260610,
        )
        regimes.append(grid.regime)
        phase_lost_flags.append(grid.gaia_phase_lost)
        ln_bfs.append(bf_r.ln_bf)
        pi_dets.append(pow_r.pi_det)

    # Deben visitarse los tres regimenes B1 -> B2 -> B3 en orden
    assert regimes[:3] == ["B1", "B1", "B1"]
    assert regimes[3:6] == ["B2", "B2", "B2"]
    assert regimes[6] == "B3"
    assert phase_lost_flags[:6] == [False] * 6
    assert phase_lost_flags[6] is True

    # En B1 inicial hay evidencia alta y poder alto; en B3 ambos caen exactamente a 0.0
    assert ln_bfs[0] > 10.0
    assert pi_dets[0] >= 0.70
    assert ln_bfs[-1] == 0.0
    assert pi_dets[-1] == 0.0

    # Decrecimiento monotono sin saltos espurios ni picos por submuestreo
    for idx in range(len(sigma_p_sweep) - 1):
        assert ln_bfs[idx + 1] <= ln_bfs[idx] + 1e-9, (
            f"ln_bf no monotono entre sp={sigma_p_sweep[idx]} y {sigma_p_sweep[idx+1]}: {ln_bfs}"
        )
        # Tolerancia <= 1/n_mc (0.01) solo por discretizacion binaria de 200 muestras MC
        assert pi_dets[idx + 1] <= pi_dets[idx] + 0.01, (
            f"pi_det no monotono entre sp={sigma_p_sweep[idx]} y {sigma_p_sweep[idx+1]}: {pi_dets}"
        )


# ---------------------------------------------------------------------------
# Caso borde C (Seccion 6.2): par sub-WCS en Nivel 0
# ---------------------------------------------------------------------------


def _build_synthetic_sub_wcs_scene(
    *,
    sigma_wcs_px: float = 0.01,
    r_j_xy: tuple[float, float] = (3.35, 3.40),
    c_prf_frac_std: float = 0.0,
) -> dict[str, object]:
    """Construye la escena SINTETICA canonica del Caso borde C (`theta_jk = 0.5 * sigma_wcs`)."""
    constants = C1Constants()
    axis_s2 = np.arange(0, 7, dtype=np.float64)
    uu2, vv2 = np.meshgrid(axis_s2, axis_s2, indexing="xy")
    coords_s2 = np.column_stack((uu2.ravel(), vv2.ravel()))

    axis_s1 = np.arange(1, 6, dtype=np.float64)
    uu1, vv1 = np.meshgrid(axis_s1, axis_s1, indexing="xy")
    coords_s1 = np.column_stack((uu1.ravel(), vv1.ravel()))

    prf = AnalyticGaussianPRF(sigma_px=0.75, is_synthetic=True)
    sigma_wcs_tot = np.diag([sigma_wcs_px ** 2, sigma_wcs_px ** 2])

    sep_px = 0.5 * sigma_wcs_px
    tess_plate_scale_arcsec_per_px = 21.0
    sep_arcsec = sep_px * tess_plate_scale_arcsec_per_px

    r_j = np.array([r_j_xy[0], r_j_xy[1]], dtype=np.float64)
    r_k = np.array([r_j_xy[0] + sep_px, r_j_xy[1]], dtype=np.float64)

    star_j = CandidateStar(
        star_id="SYNTH_CASE_C_J",
        pos_px=r_j,
        g_mag=12.0,
        min_sep_arcsec=sep_arcsec,
        av_max_mag=0.2,
        is_synthetic=True,
    )
    star_k = CandidateStar(
        star_id="SYNTH_CASE_C_K",
        pos_px=r_k,
        g_mag=12.0,
        min_sep_arcsec=sep_arcsec,
        av_max_mag=0.2,
        is_synthetic=True,
    )

    alpha_true = 1000.0  # [e- s-1]
    snr_phot_target = 1.0e3
    p_j, _ = prf.evaluate(r_j, coords_s2)
    sigma_phot_eff_target = alpha_true / snr_phot_target  # 1.0 e- s-1
    sigma_pix = sigma_phot_eff_target * float(np.linalg.norm(p_j))
    var_phot_s2 = np.full(coords_s2.shape[0], sigma_pix ** 2, dtype=np.float64)
    sigma_phot_s2 = build_photonic_covariance(var_phot_s2, coords_s2)

    c_prf = (
        None
        if c_prf_frac_std <= 0.0
        else (c_prf_frac_std ** 2) * np.eye(coords_s2.shape[0], dtype=np.float64)
    )

    bounds_j = compute_star_flux_bounds(
        star_j, prf, coords_s2, sigma_phot_s2, constants=constants
    )
    bounds_k = compute_star_flux_bounds(
        star_k, prf, coords_s2, sigma_phot_s2, constants=constants
    )

    assert bounds_j.bprp_forbidden is True
    assert bounds_k.bprp_forbidden is True
    assert bounds_j.is_member is True
    assert bounds_k.is_member is True
    assert np.isclose(alpha_true / bounds_j.sigma_phot_eff, snr_phot_target, rtol=1e-12)

    return {
        "constants": constants,
        "coords_s1": coords_s1,
        "coords_s2": coords_s2,
        "prf": prf,
        "sigma_wcs_tot": sigma_wcs_tot,
        "c_prf": c_prf,
        "star_j": star_j,
        "star_k": star_k,
        "bounds_j": bounds_j,
        "bounds_k": bounds_k,
        "alpha_true": alpha_true,
        "p_j": p_j,
        "var_phot_s2": var_phot_s2,
        "sigma_phot_s2": sigma_phot_s2,
    }


def test_case_c_deterministic_noiseless_bound() -> None:
    """Caso borde C (a): sin ruido (`d = alpha * p_j`), `|ln L0(H_j) - ln L0(H_k)| < 0.5`."""
    scene = _build_synthetic_sub_wcs_scene(sigma_wcs_px=0.04, c_prf_frac_std=0.0)
    coords_s1 = scene["coords_s1"]
    coords_s2 = scene["coords_s2"]
    prf = scene["prf"]
    sigma_wcs_tot = scene["sigma_wcs_tot"]
    star_j = scene["star_j"]
    star_k = scene["star_k"]
    bounds_j = scene["bounds_j"]
    bounds_k = scene["bounds_k"]
    alpha_true = float(scene["alpha_true"])
    p_j = scene["p_j"]
    var_phot_s2 = scene["var_phot_s2"]
    sigma_phot_s2 = scene["sigma_phot_s2"]

    d_noiseless = alpha_true * p_j

    ll_marg_j = integrate_level0_marginal_loglik(
        d=d_noiseless,
        r_k=star_j.pos_px,
        pixel_coords=coords_s2,
        prf_model=prf,
        sigma_phot=sigma_phot_s2,
        sigma_wcs_tot=sigma_wcs_tot,
        alpha_min=bounds_j.alpha_min,
        f_t_max=bounds_j.f_t_max,
    )
    ll_marg_k = integrate_level0_marginal_loglik(
        d=d_noiseless,
        r_k=star_k.pos_px,
        pixel_coords=coords_s2,
        prf_model=prf,
        sigma_phot=sigma_phot_s2,
        sigma_wcs_tot=sigma_wcs_tot,
        alpha_min=bounds_k.alpha_min,
        f_t_max=bounds_k.f_t_max,
    )
    assert abs(ll_marg_j - ll_marg_k) < 0.5

    ev_j = evaluate_level0_loglik(
        d_noiseless, alpha_true, star_j.pos_px, coords_s2, prf, sigma_phot_s2, sigma_wcs_tot
    )
    ev_k = evaluate_level0_loglik(
        d_noiseless, alpha_true, star_k.pos_px, coords_s2, prf, sigma_phot_s2, sigma_wcs_tot
    )
    assert abs(ev_j.log_lik - ev_k.log_lik) < 0.5

    in_s1 = (
        (coords_s2[:, 0] >= 1.0)
        & (coords_s2[:, 0] <= 5.0)
        & (coords_s2[:, 1] >= 1.0)
        & (coords_s2[:, 1] <= 5.0)
    )
    diff_s2 = DifferentialImage(d=d_noiseless, var_phot=var_phot_s2, pixel_coords=coords_s2)
    diff_s1 = DifferentialImage(
        d=d_noiseless[in_s1], var_phot=var_phot_s2[in_s1], pixel_coords=coords_s1
    )
    scale_diag = evaluate_scale_diagnostics(
        diff_s1=diff_s1,
        diff_s2=diff_s2,
        stars=[star_j, star_k],
        prf_model=prf,
        sigma_wcs_tot=sigma_wcs_tot,
    )
    assert scale_diag.tess_degenerate is True


def _run_case_c_monte_carlo(scene: dict[str, object], seed: int) -> None:
    coords_s2 = scene["coords_s2"]
    prf = scene["prf"]
    sigma_wcs_tot = scene["sigma_wcs_tot"]
    c_prf = scene["c_prf"]
    star_j = scene["star_j"]
    star_k = scene["star_k"]
    bounds_j = scene["bounds_j"]
    bounds_k = scene["bounds_k"]
    alpha_true = float(scene["alpha_true"])
    sigma_phot_s2 = scene["sigma_phot_s2"]

    n_realizations = 220
    assert n_realizations >= 200
    rng = np.random.default_rng(seed)

    n_pix = coords_s2.shape[0]
    chol_phot = np.linalg.cholesky(sigma_phot_s2)
    chol_wcs = np.linalg.cholesky(sigma_wcs_tot)
    chol_cprf = None if c_prf is None else np.linalg.cholesky(c_prf)

    delta_ln_l0 = np.empty(n_realizations, dtype=np.float64)
    h1_samples = np.empty(n_realizations, dtype=np.float64)

    for m in range(n_realizations):
        delta_r_wcs = chol_wcs @ rng.standard_normal(2)
        eps_phot = chol_phot @ rng.standard_normal(n_pix)
        p_realized, _ = prf.evaluate(star_j.pos_px + delta_r_wcs, coords_s2)
        if chol_cprf is not None:
            p_realized = p_realized + (chol_cprf @ rng.standard_normal(n_pix))
        d_m = alpha_true * p_realized + eps_phot

        ll_j = integrate_level0_marginal_loglik(
            d=d_m,
            r_k=star_j.pos_px,
            pixel_coords=coords_s2,
            prf_model=prf,
            sigma_phot=sigma_phot_s2,
            sigma_wcs_tot=sigma_wcs_tot,
            alpha_min=bounds_j.alpha_min,
            f_t_max=bounds_j.f_t_max,
            c_prf=c_prf,
        )
        ll_k = integrate_level0_marginal_loglik(
            d=d_m,
            r_k=star_k.pos_px,
            pixel_coords=coords_s2,
            prf_model=prf,
            sigma_phot=sigma_phot_s2,
            sigma_wcs_tot=sigma_wcs_tot,
            alpha_min=bounds_k.alpha_min,
            f_t_max=bounds_k.f_t_max,
            c_prf=c_prf,
        )
        ll_0 = evaluate_level0_null_loglik(d_m, sigma_phot_s2)

        delta_ln_l0[m] = ll_j - ll_k
        _, h1_nats = compute_level0_posteriors_and_entropy(ll_0, [ll_j, ll_k], pi_0=0.5)
        h1_samples[m] = h1_nats

    mean_delta = float(np.mean(delta_ln_l0))
    var_delta = float(np.var(delta_ln_l0, ddof=1))
    median_h1 = float(np.median(h1_samples))

    assert abs(mean_delta) < 0.25, f"|E[Delta ln L0]| = {abs(mean_delta):.4f} >= 0.25"
    assert var_delta <= 0.35, f"Var(Delta ln L0) = {var_delta:.4f} > 0.35"
    assert median_h1 >= 0.85 * float(np.log(2.0)), (
        f"mediana(H1) = {median_h1:.4f} < 0.85*ln(2) = {0.85 * np.log(2.0):.4f}"
    )


def test_case_c_stochastic_monte_carlo_linear_interior() -> None:
    """Caso borde C (b) en regimen lineal interior (`C_PRF = 0`, `SNR_phot = 1e3`)."""
    scene = _build_synthetic_sub_wcs_scene(
        sigma_wcs_px=0.01,
        r_j_xy=(3.35, 3.40),
        c_prf_frac_std=0.0,
    )
    _run_case_c_monte_carlo(scene, seed=20260401)


def test_case_c_stochastic_monte_carlo_gauss_hermite_general() -> None:
    """Caso borde C (b) en regimen general AGH 2D 3x3 (`sigma_wcs > 0.06 px`, `C_PRF = 0`)."""
    scene = _build_synthetic_sub_wcs_scene(
        sigma_wcs_px=0.08,
        r_j_xy=(3.35, 3.40),
        c_prf_frac_std=0.0,
    )
    _run_case_c_monte_carlo(scene, seed=20260402)


def test_case_c_stochastic_monte_carlo_exact_pixel_center() -> None:
    """Caso borde C (b) en centro exacto de pixel `(3.0, 3.0)` con `c_prf=0.005`, `sigma_wcs=0.08`."""
    scene = _build_synthetic_sub_wcs_scene(
        sigma_wcs_px=0.08,
        r_j_xy=(3.0, 3.0),
        c_prf_frac_std=0.005,
    )
    _run_case_c_monte_carlo(scene, seed=20260403)
