"""Tests multiescala de consistencia (Hausman) e identificabilidad D^2_jk(s) (Seccion 3.4).

Evalua recortes anidados `Omega_{s1} subset Omega_{s2}`:
1. Test tipo Hausman con covarianza fija `Sigma_k^{(s2)}(alpha_hat_k^{(s2)})` y su submatriz
   `Sigma_k^{(s1)}` para estrellas a `>= 1.5 px` del borde de `Omega_{s1}` con
   `alpha_hat_k^{(s2)} in (0, F_{T,k}^max)`.
2. Distancia de Mahalanobis simetrizada `D^2_{jk}(s)` entre pares candidatos y bandera
   `tess_degenerate`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from ..config import C1Constants
from ..level0.covariance import build_photonic_covariance
from ..level0.flux_bounds import TESS_DEFAULT_ZP_MAG, compute_star_flux_bounds
from ..level0.likelihood import (
    estimate_level0_alpha_mle,
    evaluate_level0_loglik,
    integrate_level0_marginal_loglik,
)
from ..level0.prf import PRFModel
from ..types import CandidateStar, DifferentialImage, ScaleDiagnostics


def match_nested_cutout_indices(
    pixel_coords_s1: np.ndarray,
    pixel_coords_s2: np.ndarray,
    *,
    tol_px: float = 1e-9,
) -> np.ndarray:
    """Devuelve los indices en `Omega_{s2}` que corresponden exactamente a `Omega_{s1}`.

    Exige que `Omega_{s1}` sea un subconjunto estricto (`1 <= N_1 < N_2`) de `Omega_{s2}`
    sin pixeles duplicados.
    """
    c1 = np.asarray(pixel_coords_s1, dtype=np.float64)
    c2 = np.asarray(pixel_coords_s2, dtype=np.float64)
    if c1.ndim != 2 or c1.shape[1] != 2 or c1.shape[0] == 0:
        raise ValueError("pixel_coords_s1 debe tener forma (N_1, 2) con N_1 >= 1.")
    if c2.ndim != 2 or c2.shape[1] != 2 or c2.shape[0] <= c1.shape[0]:
        raise ValueError(
            "Omega_{s1} debe ser un subconjunto propio de Omega_{s2} (N_1 < N_2)."
        )

    diff_11 = np.linalg.norm(c1[:, None, :] - c1[None, :, :], axis=-1)
    np.fill_diagonal(diff_11, np.inf)
    if float(np.min(diff_11)) <= tol_px:
        raise ValueError("pixel_coords_s1 contiene coordenadas duplicadas.")

    diff_12 = np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=-1)  # (N_1, N_2)
    best_j = np.argmin(diff_12, axis=1)
    min_dists = diff_12[np.arange(c1.shape[0]), best_j]
    if np.any(min_dists > tol_px):
        raise ValueError("Omega_{s1} contiene pixeles ausentes en Omega_{s2}.")
    if np.unique(best_j).size != c1.shape[0]:
        raise ValueError("Mapeo ambiguo entre Omega_{s1} y Omega_{s2}.")

    return best_j.astype(np.int64)


def distance_to_cutout_border_px(
    pos_px: np.ndarray,
    pixel_coords: np.ndarray,
) -> float:
    """Distancia con signo [`px`] desde `pos_px` al borde exterior del recorte rectangular `Omega`.

    Para pixeles centrados en `[u_min, u_max] x [v_min, v_max]`, la huella fisica del recorte es
    `[u_min - 0.5, u_max + 0.5] x [v_min - 0.5, v_max + 0.5]`. Un valor positivo indica
    distancia interior al borde mas cercano; un valor negativo indica posicion exterior.
    """
    r = np.asarray(pos_px, dtype=np.float64)
    coords = np.asarray(pixel_coords, dtype=np.float64)
    if r.shape != (2,) or not np.all(np.isfinite(r)):
        raise ValueError("pos_px debe ser un vector finito de forma (2,).")
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
        raise ValueError("pixel_coords debe tener forma (N_pix, 2).")

    u_min = float(np.min(coords[:, 0])) - 0.5
    u_max = float(np.max(coords[:, 0])) + 0.5
    v_min = float(np.min(coords[:, 1])) - 0.5
    v_max = float(np.max(coords[:, 1])) + 0.5

    return float(min(r[0] - u_min, u_max - r[0], r[1] - v_min, v_max - r[1]))


def compute_hausman_amplitude_test(
    d_s2: np.ndarray,
    idx_s1_in_s2: np.ndarray,
    r_k: np.ndarray,
    pixel_coords_s1: np.ndarray,
    pixel_coords_s2: np.ndarray,
    prf_model: PRFModel,
    sigma_phot_s2: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    f_t_max: float,
    *,
    alpha_hat_s2_ref: float | None = None,
    c_prf_s2: np.ndarray | None = None,
    constants: C1Constants = C1Constants(),
) -> tuple[float | None, float | None, float | None, bool]:
    """Calcula `H_k(s1, s2)` con covarianza fija `Sigma_k^{(s2)}(alpha_hat_k^{(s2)})` (Ec. 3.4).

    Returns
    -------
    h_stat : float | None
        Estadistico `H_k(s1, s2)` [adimensional], o `None` si no es aplicable.
    alpha_lin_s1 : float | None
        Estimador lineal `w_k^{(s1)T} d^{(s1)}` [`e- s-1`].
    alpha_lin_s2 : float | None
        Estimador lineal `w_k^{(s2)T} d^{(s2)}` [`e- s-1`].
    applicable : bool
        `True` si `k` esta a `>= 1.5 px` del borde de `Omega_{s1}` y `alpha_hat_k^{(s2)} in (0, F_max)`.
    """
    d2 = np.asarray(d_s2, dtype=np.float64)
    idx1 = np.asarray(idx_s1_in_s2, dtype=np.int64)
    if not np.isfinite(f_t_max) or f_t_max <= 0.0:
        raise ValueError("f_t_max debe ser finito y > 0.")

    border_dist = distance_to_cutout_border_px(r_k, pixel_coords_s1)
    if border_dist < constants.k_wing_margin_px:
        return None, None, None, False

    if alpha_hat_s2_ref is None:
        alpha_ref = estimate_level0_alpha_mle(
            d=d2,
            r_k=r_k,
            pixel_coords=pixel_coords_s2,
            prf_model=prf_model,
            sigma_phot=sigma_phot_s2,
            sigma_wcs_tot=sigma_wcs_tot,
            alpha_low=0.0,
            alpha_high=f_t_max,
            include_log_prior=False,
            c_prf=c_prf_s2,
            constants=constants,
        )
    else:
        alpha_ref = float(alpha_hat_s2_ref)

    if not (0.0 < alpha_ref < f_t_max):
        return None, None, alpha_ref, False

    eval_s2 = evaluate_level0_loglik(
        d=d2,
        alpha=alpha_ref,
        r_k=r_k,
        pixel_coords=pixel_coords_s2,
        prf_model=prf_model,
        sigma_phot=sigma_phot_s2,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf_s2,
        constants=constants,
    )
    p_s2 = eval_s2.p_bar
    cov_s2 = eval_s2.sigma_eff

    p_s1 = p_s2[idx1]
    cov_s1 = cov_s2[np.ix_(idx1, idx1)]
    d1 = d2[idx1]

    chol_s2 = np.linalg.cholesky(cov_s2)
    u_s2 = cho_solve((chol_s2, True), p_s2, check_finite=True)
    denom_s2 = float(np.dot(p_s2, u_s2))

    chol_s1 = np.linalg.cholesky(cov_s1)
    u_s1 = cho_solve((chol_s1, True), p_s1, check_finite=True)
    denom_s1 = float(np.dot(p_s1, u_s1))

    if denom_s1 <= 0.0 or denom_s2 <= 0.0:
        return None, None, None, False

    w_s1 = u_s1 / denom_s1
    w_s2 = u_s2 / denom_s2

    alpha_lin_s1 = float(np.dot(w_s1, d1))
    alpha_lin_s2 = float(np.dot(w_s2, d2))

    if not (0.0 < alpha_lin_s2 < f_t_max):
        return None, alpha_lin_s1, alpha_lin_s2, False

    w_s1_padded = np.zeros_like(w_s2)
    w_s1_padded[idx1] = w_s1
    v_12 = w_s1_padded - w_s2

    var_diff = float(v_12 @ (cov_s2 @ v_12))
    if var_diff <= 1e-30 * (alpha_lin_s2 * alpha_lin_s2 + 1.0):
        return None, alpha_lin_s1, alpha_lin_s2, False

    h_stat = float(((alpha_lin_s1 - alpha_lin_s2) ** 2) / var_diff)
    return h_stat, alpha_lin_s1, alpha_lin_s2, True


def compute_symmetrized_d2(
    r_j: np.ndarray,
    r_k: np.ndarray,
    alpha_ref: float,
    pixel_coords: np.ndarray,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    *,
    c_prf_j: np.ndarray | None = None,
    c_prf_k: np.ndarray | None = None,
    constants: C1Constants = C1Constants(),
) -> float:
    """Calcula `D^2_{jk}(s) = alpha_ref^2 * (p_j - p_k)^T * Sigma_bar_{jk}^{-1} * (p_j - p_k)` (Ec. 3.4)."""
    if not np.isfinite(alpha_ref) or alpha_ref < 0.0:
        raise ValueError("alpha_ref debe ser finito y >= 0.")
    coords = np.asarray(pixel_coords, dtype=np.float64)
    n_pix = coords.shape[0]
    zero_d = np.zeros(n_pix, dtype=np.float64)

    eval_j = evaluate_level0_loglik(
        d=zero_d,
        alpha=float(alpha_ref),
        r_k=r_j,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf_j,
        constants=constants,
    )
    eval_k = evaluate_level0_loglik(
        d=zero_d,
        alpha=float(alpha_ref),
        r_k=r_k,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf_k,
        constants=constants,
    )

    sigma_bar = 0.5 * (eval_j.sigma_eff + eval_k.sigma_eff)
    sigma_bar = 0.5 * (sigma_bar + sigma_bar.T)
    dp = eval_j.p_bar - eval_k.p_bar

    chol_bar = np.linalg.cholesky(sigma_bar)
    z = solve_triangular(chol_bar, dp, lower=True, check_finite=True)
    return float((alpha_ref * alpha_ref) * np.dot(z, z))


def evaluate_scale_diagnostics(
    diff_s1: DifferentialImage,
    diff_s2: DifferentialImage,
    stars: Sequence[CandidateStar],
    prf_model: PRFModel,
    sigma_wcs_tot: np.ndarray,
    *,
    sigma_phot_s2: np.ndarray | None = None,
    c_prf_provider_s2: Callable[[np.ndarray], np.ndarray] | None = None,
    zp_t_mag: float = TESS_DEFAULT_ZP_MAG,
    h_crit: float | None = None,
    constants: C1Constants = C1Constants(),
) -> ScaleDiagnostics:
    """Evalua `H_k(s1, s2)`, `D^2_{jk}(s)` y `tess_degenerate` sobre recortes anidados (Ec. 3.4)."""
    idx1 = match_nested_cutout_indices(diff_s1.pixel_coords, diff_s2.pixel_coords)
    if not np.allclose(diff_s1.d, diff_s2.d[idx1], rtol=1e-10, atol=1e-10):
        raise ValueError(
            "diff_s1.d debe coincidir con la restriccion de diff_s2.d a Omega_{s1}."
        )

    if sigma_phot_s2 is None:
        cov_phot_s2 = build_photonic_covariance(diff_s2.var_phot, diff_s2.pixel_coords)
    else:
        cov_phot_s2 = np.asarray(sigma_phot_s2, dtype=np.float64)
        if cov_phot_s2.shape != (diff_s2.d.size, diff_s2.d.size):
            raise ValueError("sigma_phot_s2 debe tener forma (N_2, N_2).")

    cov_phot_s1 = cov_phot_s2[np.ix_(idx1, idx1)]

    hausman_stat: dict[str, float | None] = {}
    hausman_applicable: dict[str, bool] = {}
    alpha_hat_s1: dict[str, float | None] = {}
    alpha_hat_s2: dict[str, float | None] = {}
    bounds_s2_map: dict[str, tuple[float, float]] = {}

    ll_s1_by_star: dict[str, float] = {}
    ll_s2_by_star: dict[str, float] = {}

    for star in stars:
        c_s2 = None if c_prf_provider_s2 is None else c_prf_provider_s2(star.pos_px)
        c_s1 = None if c_s2 is None else c_s2[np.ix_(idx1, idx1)]

        b_s2 = compute_star_flux_bounds(
            star=star,
            prf_model=prf_model,
            pixel_coords=diff_s2.pixel_coords,
            sigma_phot=cov_phot_s2,
            zp_t_mag=zp_t_mag,
            constants=constants,
        )
        b_s1 = compute_star_flux_bounds(
            star=star,
            prf_model=prf_model,
            pixel_coords=diff_s1.pixel_coords,
            sigma_phot=cov_phot_s1,
            zp_t_mag=zp_t_mag,
            constants=constants,
        )
        bounds_s2_map[star.star_id] = (b_s2.alpha_min, b_s2.f_t_max)

        if b_s2.is_member and b_s2.f_t_max > b_s2.alpha_min:
            ll_s2_by_star[star.star_id] = integrate_level0_marginal_loglik(
                d=diff_s2.d,
                r_k=star.pos_px,
                pixel_coords=diff_s2.pixel_coords,
                prf_model=prf_model,
                sigma_phot=cov_phot_s2,
                sigma_wcs_tot=sigma_wcs_tot,
                alpha_min=b_s2.alpha_min,
                f_t_max=b_s2.f_t_max,
                c_prf=c_s2,
                constants=constants,
            )

        if b_s1.is_member and b_s1.f_t_max > b_s1.alpha_min:
            ll_s1_by_star[star.star_id] = integrate_level0_marginal_loglik(
                d=diff_s1.d,
                r_k=star.pos_px,
                pixel_coords=diff_s1.pixel_coords,
                prf_model=prf_model,
                sigma_phot=cov_phot_s1,
                sigma_wcs_tot=sigma_wcs_tot,
                alpha_min=b_s1.alpha_min,
                f_t_max=b_s1.f_t_max,
                c_prf=c_s1,
                constants=constants,
            )

        h_val, a1_val, a2_val, app = compute_hausman_amplitude_test(
            d_s2=diff_s2.d,
            idx_s1_in_s2=idx1,
            r_k=star.pos_px,
            pixel_coords_s1=diff_s1.pixel_coords,
            pixel_coords_s2=diff_s2.pixel_coords,
            prf_model=prf_model,
            sigma_phot_s2=cov_phot_s2,
            sigma_wcs_tot=sigma_wcs_tot,
            f_t_max=b_s2.f_t_max,
            c_prf_s2=c_s2,
            constants=constants,
        )
        hausman_stat[star.star_id] = h_val
        hausman_applicable[star.star_id] = app
        alpha_hat_s1[star.star_id] = a1_val
        alpha_hat_s2[star.star_id] = a2_val

    leader_s1 = (
        max(ll_s1_by_star, key=lambda sid: ll_s1_by_star[sid]) if ll_s1_by_star else None
    )
    leader_s2 = (
        max(ll_s2_by_star, key=lambda sid: ll_s2_by_star[sid]) if ll_s2_by_star else None
    )
    leader_changed = bool(
        leader_s1 is not None and leader_s2 is not None and leader_s1 != leader_s2
    )

    star_by_id = {s.star_id: s for s in stars}
    if leader_s2 is not None:
        lead_star = star_by_id[leader_s2]
        a_min_lead, f_max_lead = bounds_s2_map[leader_s2]
        c_lead_s2 = (
            None if c_prf_provider_s2 is None else c_prf_provider_s2(lead_star.pos_px)
        )
        alpha_ref = estimate_level0_alpha_mle(
            d=diff_s2.d,
            r_k=lead_star.pos_px,
            pixel_coords=diff_s2.pixel_coords,
            prf_model=prf_model,
            sigma_phot=cov_phot_s2,
            sigma_wcs_tot=sigma_wcs_tot,
            alpha_low=a_min_lead,
            alpha_high=f_max_lead,
            include_log_prior=True,
            c_prf=c_lead_s2,
            constants=constants,
        )
    else:
        alpha_ref = 0.0

    d2_pairs_s1: dict[tuple[str, str], float] = {}
    d2_pairs_s2: dict[tuple[str, str], float] = {}
    pair_degenerate_with_leader = False

    n_stars = len(stars)
    for i in range(n_stars):
        for j in range(i + 1, n_stars):
            sj = stars[i]
            sk = stars[j]
            pair_key = (sj.star_id, sk.star_id)

            cj_s2 = None if c_prf_provider_s2 is None else c_prf_provider_s2(sj.pos_px)
            ck_s2 = None if c_prf_provider_s2 is None else c_prf_provider_s2(sk.pos_px)
            cj_s1 = None if cj_s2 is None else cj_s2[np.ix_(idx1, idx1)]
            ck_s1 = None if ck_s2 is None else ck_s2[np.ix_(idx1, idx1)]

            d2_1 = compute_symmetrized_d2(
                r_j=sj.pos_px,
                r_k=sk.pos_px,
                alpha_ref=alpha_ref,
                pixel_coords=diff_s1.pixel_coords,
                prf_model=prf_model,
                sigma_phot=cov_phot_s1,
                sigma_wcs_tot=sigma_wcs_tot,
                c_prf_j=cj_s1,
                c_prf_k=ck_s1,
                constants=constants,
            )
            d2_2 = compute_symmetrized_d2(
                r_j=sj.pos_px,
                r_k=sk.pos_px,
                alpha_ref=alpha_ref,
                pixel_coords=diff_s2.pixel_coords,
                prf_model=prf_model,
                sigma_phot=cov_phot_s2,
                sigma_wcs_tot=sigma_wcs_tot,
                c_prf_j=cj_s2,
                c_prf_k=ck_s2,
                constants=constants,
            )
            d2_pairs_s1[pair_key] = d2_1
            d2_pairs_s2[pair_key] = d2_2

            involves_leader = leader_s2 in pair_key
            if (
                involves_leader
                and d2_1 <= constants.tess_degenerate_d2_max
                and d2_2 <= constants.tess_degenerate_d2_max
            ):
                pair_degenerate_with_leader = True

    tess_degenerate = bool(leader_changed or pair_degenerate_with_leader)

    hausman_exceeded: dict[str, bool] | None = None
    if h_crit is not None:
        if not np.isfinite(h_crit) or h_crit <= 0.0:
            raise ValueError("h_crit debe ser finito y > 0 cuando se especifica.")
        hausman_exceeded = {
            sid: bool(val is not None and val > h_crit)
            for sid, val in hausman_stat.items()
        }

    return ScaleDiagnostics(
        hausman_stat=hausman_stat,
        hausman_applicable=hausman_applicable,
        alpha_hat_s1=alpha_hat_s1,
        alpha_hat_s2=alpha_hat_s2,
        d2_pairs_s1=d2_pairs_s1,
        d2_pairs_s2=d2_pairs_s2,
        leader_s1=leader_s1,
        leader_s2=leader_s2,
        leader_changed=leader_changed,
        tess_degenerate=tess_degenerate,
        hausman_exceeded=hausman_exceeded,
    )
