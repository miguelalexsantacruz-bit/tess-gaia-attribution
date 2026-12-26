"""Techos fisicos de flujo en TESS, membresia al conjunto K y prior p(alpha_k | H_k) (Seccion 3.2).

Respeta estrictamente la Decision 002:
- Prohibido usar `BP - RP` o magnitud TIC `T_k` derivada de `BP/RP` si
  `theta_jk < 3.5"` o `|C*| > 3 * sigma_{C*}(G)`.
"""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np
from scipy.linalg import solve_triangular

from ..config import C1Constants
from ..types import CandidateStar, StarFluxBounds
from .prf import PRFModel

# Punto cero fotometrico estandar de TESS en unidades de tasa [e- s-1] (Handbook TESS)
TESS_DEFAULT_ZP_MAG: float = 20.44

# Cota inferior conservadora de G - T sin BP/RP (Seccion 4.2: G - T in [-0.10, Delta_GT^max])
DELTA_GT_MIN_NO_BPRP_MAG: float = -0.10


def is_bprp_forbidden(
    star: CandidateStar,
    constants: C1Constants = C1Constants(),
) -> bool:
    """Evalua si esta prohibido usar fotometria/colores BP/RP (Decision 002, Seccion 3.2)."""
    close_pair = star.min_sep_arcsec < constants.bprp_min_sep_arcsec
    c_star_excess = abs(star.c_star) > (constants.c_star_excess_sigma_max * star.sigma_c_star)
    return bool(close_pair or c_star_excess)


def compute_delta_gt_max_no_bprp(
    av_max_mag: float,
    constants: C1Constants = C1Constants(),
) -> float:
    """Techo conservador `Delta_{GT}^max(l, b)` [`mag`] sin usar BP/RP (Ec. 3.2)."""
    if not np.isfinite(av_max_mag) or av_max_mag < 0.0:
        raise ValueError("av_max_mag debe ser finito y >= 0.")
    return float(
        constants.delta_gt_m8v_mag
        + constants.delta_gt_av_slope * av_max_mag
        + constants.delta_gt_zero_point_margin_mag
    )


def is_inside_spatial_domain(
    pos_px: np.ndarray,
    pixel_coords: np.ndarray,
    wing_margin_px: float = 1.5,
) -> bool:
    """Determina si `pos_px` cae dentro de la huella de `Omega` mas `wing_margin_px` [`px`].

    Cada pixel centrado en `(u_p, v_p)` cubre `[u_p - 0.5, u_p + 0.5] x [v_p - 0.5, v_p + 0.5]`.
    """
    r = np.asarray(pos_px, dtype=np.float64)
    coords = np.asarray(pixel_coords, dtype=np.float64)
    if r.shape != (2,) or not np.all(np.isfinite(r)):
        raise ValueError("pos_px debe ser un vector finito de forma (2,).")
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
        raise ValueError("pixel_coords debe tener forma (N_pix, 2).")
    if not np.isfinite(wing_margin_px) or wing_margin_px < 0.0:
        raise ValueError("wing_margin_px debe ser finito y >= 0.")

    dx = np.maximum(np.abs(r[0] - coords[:, 0]) - 0.5, 0.0)
    dy = np.maximum(np.abs(r[1] - coords[:, 1]) - 0.5, 0.0)
    linf_dist_to_pixels = np.maximum(dx, dy)
    return bool(np.min(linf_dist_to_pixels) <= wing_margin_px)


def compute_sigma_phot_eff(
    p_k: np.ndarray,
    sigma_phot: np.ndarray,
) -> float:
    """Calcula `sigma_{phot,eff} = (p_k^T Sigma_phot^{-1} p_k)^{-1/2}` [`e- s-1`] (Ec. 3.2)."""
    p_arr = np.asarray(p_k, dtype=np.float64)
    cov = np.asarray(sigma_phot, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError("p_k debe ser un vector 1D no vacio.")
    if cov.shape != (p_arr.size, p_arr.size):
        raise ValueError("sigma_phot debe tener forma (N_pix, N_pix).")

    chol = np.linalg.cholesky(cov)
    z = solve_triangular(chol, p_arr, lower=True, check_finite=True)
    norm_z = float(np.linalg.norm(z))
    if norm_z <= 0.0:
        return float("inf")
    return 1.0 / norm_z


def compute_star_flux_bounds(
    star: CandidateStar,
    prf_model: PRFModel,
    pixel_coords: np.ndarray,
    sigma_phot: np.ndarray,
    *,
    zp_t_mag: float = TESS_DEFAULT_ZP_MAG,
    constants: C1Constants = C1Constants(),
) -> StarFluxBounds:
    """Calcula `F_{T,k}^min`, `F_{T,k}^max`, `alpha_min` y membresia en `K` (Ec. 3.2).

    Si `theta_jk < 3.5"` o `|C*| > 3*sigma_{C*}(G)`, ignora estrictamente `star.t_mag`
    y `star.bp_rp_mag`, aplicando `G - T in [-0.10, Delta_{GT}^max(l, b)]`.
    """
    if not np.isfinite(zp_t_mag):
        raise ValueError("zp_t_mag debe ser finito.")

    bprp_forbidden = is_bprp_forbidden(star, constants)

    if bprp_forbidden or star.t_mag is None:
        delta_gt_max = compute_delta_gt_max_no_bprp(star.av_max_mag, constants)
        t_min_mag = star.g_mag - delta_gt_max
        t_max_mag = star.g_mag - DELTA_GT_MIN_NO_BPRP_MAG
        f_t_max = float(10.0 ** (-0.4 * (t_min_mag - zp_t_mag)))
        f_t_min = float(10.0 ** (-0.4 * (t_max_mag - zp_t_mag)))
        f_t_tic: float | None = None
        delta_gt_used: float | None = delta_gt_max
    else:
        margin_mag = 3.0 * star.sigma_t_mag + constants.isolated_tmag_margin_mag
        f_t_tic = float(10.0 ** (-0.4 * (star.t_mag - zp_t_mag)))
        f_t_max = float(10.0 ** (-0.4 * (star.t_mag - margin_mag - zp_t_mag)))
        f_t_min = float(10.0 ** (-0.4 * (star.t_mag + margin_mag - zp_t_mag)))
        delta_gt_used = None

    p_k, _ = prf_model.evaluate(star.pos_px, pixel_coords)
    sigma_phot_eff = compute_sigma_phot_eff(p_k, sigma_phot)
    alpha_min = float(constants.alpha_min_sigma_factor * sigma_phot_eff)

    in_domain = is_inside_spatial_domain(
        star.pos_px,
        pixel_coords,
        wing_margin_px=constants.k_wing_margin_px,
    )
    passes_ceiling = bool(np.isfinite(alpha_min) and (f_t_max > alpha_min))
    is_member = bool(in_domain and passes_ceiling)

    return StarFluxBounds(
        star_id=star.star_id,
        f_t_min=f_t_min,
        f_t_max=f_t_max,
        sigma_phot_eff=sigma_phot_eff,
        alpha_min=alpha_min,
        bprp_forbidden=bprp_forbidden,
        in_spatial_domain=in_domain,
        passes_flux_ceiling=passes_ceiling,
        is_member=is_member,
        delta_gt_max_mag=delta_gt_used,
        f_t_tic=f_t_tic,
    )


def select_candidate_members(
    stars: Sequence[CandidateStar],
    prf_model: PRFModel,
    pixel_coords: np.ndarray,
    sigma_phot: np.ndarray,
    *,
    zp_t_mag: float = TESS_DEFAULT_ZP_MAG,
    constants: C1Constants = C1Constants(),
) -> tuple[list[CandidateStar], list[StarFluxBounds]]:
    """Evalua todas las estrellas y devuelve el subconjunto activo `K` junto con todas las cotas."""
    members: list[CandidateStar] = []
    all_bounds: list[StarFluxBounds] = []
    for star in stars:
        bounds = compute_star_flux_bounds(
            star=star,
            prf_model=prf_model,
            pixel_coords=pixel_coords,
            sigma_phot=sigma_phot,
            zp_t_mag=zp_t_mag,
            constants=constants,
        )
        all_bounds.append(bounds)
        if bounds.is_member:
            members.append(star)
    return members, all_bounds


def alpha_prior_logpdf(
    alpha: float | np.ndarray,
    alpha_min: float,
    f_t_max: float,
) -> float | np.ndarray:
    """Log-densidad del prior log-uniforme truncado `p(alpha_k | H_k)` en `[alpha_min, F_{T,k}^max]`."""
    if not (np.isfinite(alpha_min) and np.isfinite(f_t_max)):
        raise ValueError("alpha_min y f_t_max deben ser finitos.")
    if alpha_min <= 0.0 or f_t_max <= alpha_min:
        raise ValueError("Se requiere 0 < alpha_min < f_t_max para el prior log-uniforme.")

    log_norm = float(np.log(np.log(f_t_max / alpha_min)))
    is_scalar = np.ndim(alpha) == 0
    a_arr = np.asarray(alpha, dtype=np.float64)

    out = np.full(a_arr.shape, -np.inf, dtype=np.float64)
    in_support = (a_arr >= alpha_min) & (a_arr <= f_t_max)
    if np.any(in_support):
        out[in_support] = -np.log(a_arr[in_support]) - log_norm

    return float(out) if is_scalar else out


def alpha_prior_pdf(
    alpha: float | np.ndarray,
    alpha_min: float,
    f_t_max: float,
) -> float | np.ndarray:
    """Densidad `p(alpha_k | H_k) = 1 / (alpha_k * ln(F_{T,k}^max / alpha_min))` en soporte."""
    log_p = alpha_prior_logpdf(alpha, alpha_min, f_t_max)
    if isinstance(log_p, float):
        return 0.0 if np.isneginf(log_p) else float(np.exp(log_p))
    return np.exp(log_p)
