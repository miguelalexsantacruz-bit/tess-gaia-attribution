"""Construccion exacta del objeto matematico de residuo fisico base `R_1` (Seccion 5.2).

Incluye:
1. Blanqueo espacial ZCA simetrico `r_1^{esp} = (Sigma_{k_hat_01}^{eff})^{-1/2} (d - alpha_hat * p_bar)`.
2. Residuo espacial de mezcla posterior `r_{1,mix}^{esp} = Sigma_bar_{01}^{-1/2} (d - d_bar_{01})`.
3. Residuos PIT en banda G `r_{1,i}^{ep} = Phi^{-1}(u_i)` con `u_i = F_pred(f_i | D_G, H_{k_hat_01})`.
4. Escalares `Q_1^{esp} = ||r_1^{esp}||_2^2`, `H_1` [`nats`] y calibrador empirico inyectable `p_emp`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import numpy as np
from scipy.special import ndtri

from ..config import C1Constants, Level1NoiseParams
from ..level0.likelihood import evaluate_level0_loglik
from ..level0.prf import PRFModel
from ..level1.likelihood import compute_level1_loo_pit
from ..level1.templates import EclipseTemplate
from ..types import (
    CandidateStar,
    DifferentialImage,
    EphemerisGrid,
    FusionResult,
    GaiaEpochSeries,
    R1Residual,
    ScanMaskResult,
    StarFluxBounds,
)


def symmetric_zca_whiten(
    residual: np.ndarray,
    cov: np.ndarray,
) -> np.ndarray:
    """Aplica blanqueo ZCA simetrico `Sigma^{-1/2} = Q * Lambda^{-1/2} * Q^T` sobre `residual`."""
    r_arr = np.asarray(residual, dtype=np.float64)
    c_arr = np.asarray(cov, dtype=np.float64)
    if r_arr.ndim != 1 or r_arr.size == 0 or not np.all(np.isfinite(r_arr)):
        raise ValueError("residual debe ser un vector 1D finito no vacio.")
    if c_arr.shape != (r_arr.size, r_arr.size) or not np.all(np.isfinite(c_arr)):
        raise ValueError("cov debe ser finita de forma (N_pix, N_pix).")

    sym = 0.5 * (c_arr + c_arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) <= 0.0:
        raise ValueError("cov debe ser estrictamente definida positiva para blanqueo ZCA.")

    inv_sqrt = 1.0 / np.sqrt(eigvals)
    zca_mat = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return zca_mat @ r_arr


def compute_r1_residual(
    diff_image: DifferentialImage,
    stars: Sequence[CandidateStar],
    fusion_result: FusionResult,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    *,
    leader_gaia_series: GaiaEpochSeries | None = None,
    leader_scan_mask: ScanMaskResult | None = None,
    leader_ephemeris_grid: EphemerisGrid | None = None,
    leader_template: EclipseTemplate | None = None,
    leader_bounds: StarFluxBounds | None = None,
    level1_noise_params: Level1NoiseParams | None = None,
    c_prf_provider: Callable[[np.ndarray], np.ndarray] | None = None,
    p_emp_calibrator: Callable[[float], float] | None = None,
    delta_min: float = 1e-4,
    constants: C1Constants = C1Constants(),
) -> R1Residual:
    """Construye el residuo final `R_1` tras la fusion Nivel 0 + Nivel 1 (Seccion 5.2)."""
    if len(stars) != len(fusion_result.star_ids):
        raise ValueError("stars debe coincidir con fusion_result.star_ids.")
    for s, sid in zip(stars, fusion_result.star_ids):
        if s.star_id != sid:
            raise ValueError("El orden de stars debe coincidir con fusion_result.star_ids.")

    d_arr = diff_image.d
    coords = diff_image.pixel_coords
    n_pix = d_arr.size
    k_count = len(stars)

    p_bars: list[np.ndarray] = []
    sigma_effs: list[np.ndarray] = []
    means_k = np.empty((k_count, n_pix), dtype=np.float64)

    for idx, star in enumerate(stars):
        a_hat = float(fusion_result.alpha_hat_stars[idx])
        c_prf = None if c_prf_provider is None else c_prf_provider(star.pos_px)
        ev = evaluate_level0_loglik(
            d=d_arr,
            alpha=a_hat,
            r_k=star.pos_px,
            pixel_coords=coords,
            prf_model=prf_model,
            sigma_phot=sigma_phot,
            sigma_wcs_tot=sigma_wcs_tot,
            c_prf=c_prf,
            constants=constants,
        )
        p_bars.append(ev.p_bar)
        sigma_effs.append(ev.sigma_eff)
        means_k[idx] = a_hat * ev.p_bar

    lead_idx = fusion_result.leader_index
    r1_esp = symmetric_zca_whiten(
        d_arr - means_k[lead_idx],
        sigma_effs[lead_idx],
    )
    q1_esp = float(np.dot(r1_esp, r1_esp))

    # Mezcla posterior: d_bar_01 y Sigma_bar_01
    w_tilde = fusion_result.weights_tilde
    d_bar_01 = w_tilde @ means_k  # (N_pix,)
    sigma_bar_01 = np.zeros((n_pix, n_pix), dtype=np.float64)
    for idx in range(k_count):
        wk = float(w_tilde[idx])
        if wk <= 0.0:
            continue
        diff_mean = means_k[idx] - d_bar_01
        sigma_bar_01 = sigma_bar_01 + wk * (
            sigma_effs[idx] + np.outer(diff_mean, diff_mean)
        )
    sigma_bar_01 = 0.5 * (sigma_bar_01 + sigma_bar_01.T)
    r1_mix_esp = symmetric_zca_whiten(d_arr - d_bar_01, sigma_bar_01)

    # Residuos PIT en banda G sobre la candidata ganadora k_hat_01
    if (
        leader_gaia_series is not None
        and leader_scan_mask is not None
        and leader_ephemeris_grid is not None
        and leader_template is not None
        and leader_bounds is not None
        and level1_noise_params is not None
    ):
        pit_u = compute_level1_loo_pit(
            series=leader_gaia_series,
            scan_mask=leader_scan_mask,
            ephemeris_grid=leader_ephemeris_grid,
            template=leader_template,
            alpha_hat=float(fusion_result.alpha_hat_stars[lead_idx]),
            star_bounds=leader_bounds,
            noise_params=level1_noise_params,
            delta_min=delta_min,
            constants=constants,
        )
        r1_ep_pit = ndtri(pit_u) if pit_u.size > 0 else np.empty(0, dtype=np.float64)
    else:
        pit_u = np.empty(0, dtype=np.float64)
        r1_ep_pit = np.empty(0, dtype=np.float64)

    p_emp_val: float | None = None
    if p_emp_calibrator is not None:
        p_emp_val = float(p_emp_calibrator(q1_esp))
        if not np.isfinite(p_emp_val) or not (0.0 <= p_emp_val <= 1.0):
            raise ValueError("p_emp_calibrator debe devolver un valor finito en [0.0, 1.0].")

    return R1Residual(
        r1_esp=r1_esp,
        r1_mix_esp=r1_mix_esp,
        r1_ep_pit=r1_ep_pit,
        pit_u=pit_u,
        q1_esp=q1_esp,
        h1_nats=fusion_result.h1_nats,
        p_emp_q1=p_emp_val,
    )
