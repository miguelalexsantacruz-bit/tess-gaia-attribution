"""Covarianza espacial de Nivel 0, selector de regimen WCS y cuadratura GH 2D 3x3 (Seccion 3.3).

Respeta estrictamente la Decision 004:
- Prohibido estimar covarianza espacial placebo sobre el propio recorte variable `d`.
  `build_photonic_covariance` solo acepta `var_phot` y parametros calibrados externamente en `S_cal`.
"""

from __future__ import annotations

import numpy as np

from ..config import C1Constants
from ..types import WCSRegime


def build_background_covariance(
    pixel_coords: np.ndarray,
    sigma_bg: float,
    ell_bg_px: float,
    sigma_ramp: float,
) -> np.ndarray:
    """Construye `[Sigma_{bg,corr}]_{pq} = sigma_bg^2 * exp(-d_{pq} / ell_bg) + sigma_ramp^2`."""
    coords = np.asarray(pixel_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
        raise ValueError("pixel_coords debe tener forma (N_pix, 2).")
    if not np.all(np.isfinite(coords)):
        raise ValueError("pixel_coords contiene valores no finitos.")
    if not np.isfinite(sigma_bg) or sigma_bg < 0.0:
        raise ValueError("sigma_bg debe ser finito y >= 0.")
    if not np.isfinite(sigma_ramp) or sigma_ramp < 0.0:
        raise ValueError("sigma_ramp debe ser finito y >= 0.")

    n_pix = coords.shape[0]
    cov_bg = np.full((n_pix, n_pix), sigma_ramp * sigma_ramp, dtype=np.float64)
    if sigma_bg > 0.0:
        if not np.isfinite(ell_bg_px) or ell_bg_px <= 0.0:
            raise ValueError("ell_bg_px debe ser finito y > 0 cuando sigma_bg > 0.")
        diff = coords[:, None, :] - coords[None, :, :]
        dist_pq = np.linalg.norm(diff, axis=-1)
        cov_bg = cov_bg + (sigma_bg * sigma_bg) * np.exp(-dist_pq / ell_bg_px)
    return cov_bg


def enforce_eigenvalue_floor(
    cov: np.ndarray,
    lambda_floor: float,
) -> np.ndarray:
    """Garantiza simetria y piso espectral `lambda_min(cov) >= lambda_floor`."""
    mat = np.asarray(cov, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise ValueError("cov debe ser una matriz cuadrada no vacia.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("cov contiene valores no finitos.")
    if not np.isfinite(lambda_floor) or lambda_floor <= 0.0:
        raise ValueError("lambda_floor debe ser finito y > 0.")

    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) >= lambda_floor:
        return sym

    clamped = np.maximum(eigvals, lambda_floor)
    reconstructed = (eigvecs * clamped[None, :]) @ eigvecs.T
    return 0.5 * (reconstructed + reconstructed.T)


def build_photonic_covariance(
    var_phot: np.ndarray,
    pixel_coords: np.ndarray,
    *,
    sigma_bg: float = 0.0,
    ell_bg_px: float = 1.0,
    sigma_ramp: float = 0.0,
    sigma_bg_corr: np.ndarray | None = None,
) -> np.ndarray:
    """Construye `Sigma_phot = diag(var_phot) + Sigma_{bg,corr}` con piso de autovalor (Ec. 3.3).

    Impone `lambda_min(Sigma_phot) >= min_{p in Omega} var_phot_p`.
    """
    v_arr = np.asarray(var_phot, dtype=np.float64)
    coords = np.asarray(pixel_coords, dtype=np.float64)
    if v_arr.ndim != 1 or v_arr.size == 0:
        raise ValueError("var_phot debe ser un vector 1D no vacio.")
    if not np.all(np.isfinite(v_arr)) or np.any(v_arr <= 0.0):
        raise ValueError("var_phot debe ser finito y estrictamente positivo.")
    if coords.shape != (v_arr.size, 2):
        raise ValueError("pixel_coords debe tener forma (N_pix, 2).")

    if sigma_bg_corr is None:
        bg = build_background_covariance(
            coords,
            sigma_bg=sigma_bg,
            ell_bg_px=ell_bg_px,
            sigma_ramp=sigma_ramp,
        )
    else:
        bg = np.asarray(sigma_bg_corr, dtype=np.float64)
        if bg.shape != (v_arr.size, v_arr.size) or not np.all(np.isfinite(bg)):
            raise ValueError("sigma_bg_corr debe ser finita de forma (N_pix, N_pix).")

    raw = np.diag(v_arr) + bg
    floor = float(np.min(v_arr))
    return enforce_eigenvalue_floor(raw, lambda_floor=floor)


def wcs_effective_sigma_px(sigma_wcs_tot: np.ndarray) -> float:
    """Devuelve `sigma_wcs = sqrt(lambda_max(Sigma_{wcs,tot}))` [`px`]."""
    cov_wcs = validate_wcs_covariance(sigma_wcs_tot)
    eigvals = np.linalg.eigvalsh(cov_wcs)
    return float(np.sqrt(max(0.0, float(np.max(eigvals)))))


def validate_wcs_covariance(sigma_wcs_tot: np.ndarray) -> np.ndarray:
    """Valida que `Sigma_{wcs,tot}` sea una matriz 2x2 simetrica semidefinida positiva."""
    cov_wcs = np.asarray(sigma_wcs_tot, dtype=np.float64)
    if cov_wcs.shape != (2, 2) or not np.all(np.isfinite(cov_wcs)):
        raise ValueError("sigma_wcs_tot debe ser una matriz finita de forma (2, 2).")
    if not np.allclose(cov_wcs, cov_wcs.T, rtol=1e-10, atol=1e-12):
        raise ValueError("sigma_wcs_tot debe ser simetrica.")
    sym = 0.5 * (cov_wcs + cov_wcs.T)
    eigvals = np.linalg.eigvalsh(sym)
    if float(np.min(eigvals)) < -1e-12:
        raise ValueError("sigma_wcs_tot debe ser semidefinida positiva.")
    return sym


def select_wcs_regime(
    r_k: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    constants: C1Constants = C1Constants(),
) -> WCSRegime:
    """Selecciona entre regimen `"linear"` e integracion `"gauss_hermite"` (Seccion 3.3).

    - `"linear"`: `sigma_wcs <= 0.06 px` y `||r_k - round(r_k)||_inf > 0.15 px`.
    - `"gauss_hermite"`: `sigma_wcs > 0.06 px` o `||r_k - round(r_k)||_inf <= 0.15 px`.
    """
    r = np.asarray(r_k, dtype=np.float64)
    if r.shape != (2,) or not np.all(np.isfinite(r)):
        raise ValueError("r_k debe ser un vector finito de forma (2,).")

    sigma_wcs = wcs_effective_sigma_px(sigma_wcs_tot)
    dist_center_inf = float(np.max(np.abs(r - np.round(r))))

    if (
        sigma_wcs <= constants.wcs_linear_sigma_max_px
        and dist_center_inf > constants.wcs_linear_center_margin_px
    ):
        return "linear"
    return "gauss_hermite"


def gauss_hermite_2d_nodes_weights(
    sigma_wcs_tot: np.ndarray,
    order_1d: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera nodos `delta_r_q` `(M^2, 2)` [`px`] y pesos `omega_q` `(M^2,)` para `N(0, Sigma_{wcs,tot})`.

    Para `order_1d = 3`, genera los `3 x 3 = 9` nodos exactos hasta polinomios de grado 5,
    transformados mediante la raiz cuadrada simetrica `Sigma_{wcs,tot}^{1/2}`.
    """
    if order_1d < 1:
        raise ValueError("order_1d debe ser un entero >= 1.")
    cov_wcs = validate_wcs_covariance(sigma_wcs_tot)

    # Nodos de Hermite de fisicos (peso exp(-z^2)) -> normal estandar u = sqrt(2)*z, w = v/sqrt(pi)
    z_1d, v_1d = np.polynomial.hermite.hermgauss(order_1d)
    u_1d = np.sqrt(2.0) * z_1d
    w_1d = v_1d / np.sqrt(np.pi)

    ux, uy = np.meshgrid(u_1d, u_1d, indexing="ij")
    wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
    u_grid = np.column_stack((ux.ravel(), uy.ravel()))  # (M^2, 2)
    weights = (wx * wy).ravel()  # (M^2,)
    weights = weights / float(np.sum(weights))

    eigvals, eigvecs = np.linalg.eigh(cov_wcs)
    sqrt_eigvals = np.sqrt(np.maximum(eigvals, 0.0))
    sqrt_cov = (eigvecs * sqrt_eigvals[None, :]) @ eigvecs.T  # Sigma_{wcs,tot}^{1/2}

    delta_r = u_grid @ sqrt_cov.T
    return delta_r, weights


def build_non_wcs_covariance(
    sigma_phot: np.ndarray,
    alpha: float,
    c_prf: np.ndarray | None = None,
) -> np.ndarray:
    """Construye `A_k(alpha_k) = Sigma_phot + alpha_k^2 * C_PRF(r_k)` [`(e- s-1)^2`] (Ec. 3.3)."""
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha debe ser finito y >= 0.")
    cov_phot = np.asarray(sigma_phot, dtype=np.float64)
    if cov_phot.ndim != 2 or cov_phot.shape[0] != cov_phot.shape[1] or cov_phot.shape[0] == 0:
        raise ValueError("sigma_phot debe ser una matriz cuadrada no vacia.")

    if c_prf is None or alpha == 0.0:
        return cov_phot.copy()

    c_mat = np.asarray(c_prf, dtype=np.float64)
    if c_mat.shape != cov_phot.shape or not np.all(np.isfinite(c_mat)):
        raise ValueError("c_prf debe ser finita y tener la misma forma que sigma_phot.")
    c_sym = 0.5 * (c_mat + c_mat.T)
    return cov_phot + (alpha * alpha) * c_sym


def build_linear_total_covariance(
    sigma_phot: np.ndarray,
    alpha: float,
    j_k: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    c_prf: np.ndarray | None = None,
) -> np.ndarray:
    """Construye `Sigma_k(alpha_k) = A_k(alpha_k) + alpha_k^2 * J_k * Sigma_{wcs,tot} * J_k^T`."""
    a_k = build_non_wcs_covariance(sigma_phot, alpha, c_prf=c_prf)
    cov_wcs = validate_wcs_covariance(sigma_wcs_tot)
    jac = np.asarray(j_k, dtype=np.float64)
    if jac.shape != (a_k.shape[0], 2) or not np.all(np.isfinite(jac)):
        raise ValueError("j_k debe ser finita de forma (N_pix, 2).")
    if alpha == 0.0:
        return a_k
    wcs_term = jac @ cov_wcs @ jac.T
    out = a_k + (alpha * alpha) * wcs_term
    return 0.5 * (out + out.T)
