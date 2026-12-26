"""Verosimilitud espacial de Nivel 0, marginalizacion en alpha_k y entropia sin Gaia (Secciones 3.3 y 5).

Conserva estrictamente el termino `ln det(2*pi*Sigma)` en ambos regimenes (`"linear"` y
`"gauss_hermite"`). En el regimen `"gauss_hermite"`, evalua `ln L_0(d | H_k, alpha_k)`
mediante cuadratura de Gauss-Hermite adaptativa 2D 3x3 (AGH) centrada en el modo local
de Gauss-Newton amortiguado con covarianza de propuesta local `Sigma_q`, evitando el
colapso de nodos estaticos a alto `SNR_phot`, mientras conserva la GH 3x3 estatica sobre
`N(0, Sigma_{wcs,tot})` para los momentos predictivos a priori `(p_bar, sigma_eff)`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from ..config import C1Constants
from ..types import Level0Eval, WCSRegime
from .covariance import (
    build_linear_total_covariance,
    build_non_wcs_covariance,
    gauss_hermite_2d_nodes_weights,
    select_wcs_regime,
    validate_wcs_covariance,
)
from .prf import PRFModel

_LOG_2PI: float = float(np.log(2.0 * np.pi))
_GL_NODES_16, _GL_WEIGHTS_16 = leggauss(16)
_GH_STD_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _standard_gh_2d_nodes_weights(order_1d: int) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve nodos `u_q` `(M^2, 2)` y pesos probabilisticos `omega_q` `(M^2,)` para `N(0, I_2)`."""
    cached = _GH_STD_CACHE.get(order_1d)
    if cached is not None:
        return cached
    if order_1d < 1:
        raise ValueError("order_1d debe ser un entero >= 1.")
    z_1d, v_1d = np.polynomial.hermite.hermgauss(order_1d)
    u_1d = np.sqrt(2.0) * z_1d
    w_1d = v_1d / np.sqrt(np.pi)
    ux, uy = np.meshgrid(u_1d, u_1d, indexing="ij")
    wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
    u_grid = np.column_stack((ux.ravel(), uy.ravel()))
    weights = (wx * wy).ravel()
    weights = weights / float(np.sum(weights))
    _GH_STD_CACHE[order_1d] = (u_grid, weights)
    return u_grid, weights


def _eval_prf_batch(
    prf_model: PRFModel,
    r_batch: np.ndarray,
    pixel_coords: np.ndarray,
    *,
    need_jacobian: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evalua un lote `(M, 2)` de posiciones usando `evaluate_batch` si existe o el protocolo base."""
    batch_fn = getattr(prf_model, "evaluate_batch", None)
    if callable(batch_fn):
        return batch_fn(r_batch, pixel_coords, need_jacobian=need_jacobian)

    m_count = r_batch.shape[0]
    n_pix = pixel_coords.shape[0]
    p_out = np.empty((m_count, n_pix), dtype=np.float64)
    j_out = np.empty((m_count, n_pix, 2), dtype=np.float64) if need_jacobian else None
    for idx in range(m_count):
        p_i, j_i = prf_model.evaluate(r_batch[idx], pixel_coords)
        p_out[idx] = p_i
        if j_out is not None:
            j_out[idx] = j_i
    return p_out, j_out


def _compute_agh_2d_loglik_batch(
    d_white: np.ndarray,
    alphas: np.ndarray,
    r_k: np.ndarray,
    pixel_coords: np.ndarray,
    prf_model: PRFModel,
    b_inv: np.ndarray,
    gamma: np.ndarray,
    base_logdet_2pi: float,
    cov_wcs: np.ndarray,
    order_1d: int = 3,
) -> np.ndarray:
    """Evalua en lote `ln L_0(d | H_k, alpha)` mediante Gauss-Hermite adaptativa 2D (AGH).

    1. Para cada `alpha`, halla independientemente el modo local `delta_r_hat` de
       `ln N(d; alpha*p(r_k + dr), A_k) + ln N(dr; 0, Sigma_{wcs,tot})`
       mediante Gauss-Newton amortiguado (backtracking simple, max. 6 iteraciones,
       criterio de parada `||step_dr||_2 < 1e-8`).
    2. Construye `Sigma_q = (Sigma_{wcs,tot}^{-1} + alpha^2 J(r_k + dr_hat)^T A_k^{-1} J(r_k + dr_hat))^{-1}`
       mediante `Sigma_q = S_wcs C_v S_wcs`.
    3. Evalua los `M^2` nodos `dr_q = dr_hat + Sigma_q^{1/2} u_q` con pesos exactos de
       importancia `log_w_q + log_lik(dr_q) + log_prior(dr_q) - log_prop(dr_q) + log N(u_q; 0, I_2)`.
    """
    a = np.asarray(alphas, dtype=np.float64)
    m_count = a.size
    n_pix = d_white.size

    denom_a = 1.0 + (a[:, None] ** 2) * gamma[None, :]  # (M, N_pix)
    w_alpha = 1.0 / denom_a
    logdet_2pi_a = base_logdet_2pi + np.sum(np.log(denom_a), axis=1)  # (M,)

    out = np.empty(m_count, dtype=np.float64)
    zero_mask = a == 0.0
    if np.any(zero_mask):
        out[zero_mask] = -0.5 * (float(np.dot(d_white, d_white)) + base_logdet_2pi)
    if np.all(zero_mask):
        return out

    eigvals_w, eigvecs_w = np.linalg.eigh(cov_wcs)
    eigvals_w = np.maximum(eigvals_w, 0.0)
    r_base = np.asarray(r_k, dtype=np.float64)

    if float(np.max(eigvals_w)) <= 0.0:
        p_0, _ = prf_model.evaluate(r_base, pixel_coords)
        p_t0 = b_inv @ p_0
        res_0 = d_white[None, :] - a[:, None] * p_t0[None, :]
        return -0.5 * (np.sum(w_alpha * (res_0 * res_0), axis=1) + logdet_2pi_a)

    pos_idx = np.where(~zero_mask)[0]
    k_pos = pos_idx.size
    a_pos = a[pos_idx]
    w_pos = w_alpha[pos_idx]
    logdet_pos = logdet_2pi_a[pos_idx]

    sqrt_eigvals_w = np.sqrt(eigvals_w)
    s_wcs = (eigvecs_w * sqrt_eigvals_w[None, :]) @ eigvecs_w.T  # Sigma_{wcs,tot}^{1/2}

    p_0, j_0 = prf_model.evaluate(r_base, pixel_coords)
    p_t0 = b_inv @ p_0
    j_t0 = b_inv @ (j_0 @ s_wcs)

    v = np.zeros((k_pos, 2), dtype=np.float64)
    dr = np.zeros((k_pos, 2), dtype=np.float64)
    p_t_curr = np.broadcast_to(p_t0[None, :], (k_pos, n_pix)).copy()
    j_t_curr = np.broadcast_to(j_t0[None, :, :], (k_pos, n_pix, 2)).copy()
    res_curr = d_white[None, :] - a_pos[:, None] * p_t_curr
    obj_curr = -0.5 * np.sum(w_pos * (res_curr * res_curr), axis=1)
    active = np.ones(k_pos, dtype=bool)
    eye2 = np.eye(2, dtype=np.float64)

    for _ in range(6):
        act_idx = np.where(active)[0]
        if act_idx.size == 0:
            break

        aa = a_pos[act_idx]
        wa = w_pos[act_idx]
        jta = j_t_curr[act_idx]
        resa = res_curr[act_idx]
        va = v[act_idx]

        w_resa = wa * resa
        grad_v = aa[:, None] * np.sum(jta * w_resa[:, :, None], axis=1) - va
        wjta = wa[:, :, None] * jta
        h_v = eye2[None, :, :] + (aa[:, None, None] ** 2) * (
            np.swapaxes(jta, 1, 2) @ wjta
        )
        step_v = np.linalg.solve(h_v, grad_v[..., None])[..., 0]
        slope = np.sum(grad_v * step_v, axis=1)

        # Parada temprana si el paso completo en posicion ya es < 1e-8 px
        full_dr_step_norm = np.linalg.norm(step_v @ s_wcs.T, axis=1)
        keep_mask = (slope > 0.0) & (full_dr_step_norm >= 1e-8)
        if not np.any(keep_mask):
            break
        if not np.all(keep_mask):
            active[act_idx[~keep_mask]] = False
            act_idx = act_idx[keep_mask]
            step_v = step_v[keep_mask]
            slope = slope[keep_mask]

        pending = np.ones(act_idx.size, dtype=bool)
        step_scale = 1.0
        for _ in range(8):
            pend_local = np.where(pending)[0]
            if pend_local.size == 0:
                break
            g_idx = act_idx[pend_local]
            scaled_step = step_scale * step_v[pend_local]
            dr_step_try = scaled_step @ s_wcs.T
            small_try = np.linalg.norm(dr_step_try, axis=1) < 1e-8
            if np.all(small_try):
                active[g_idx] = False
                pending[pend_local] = False
                break

            v_cand = v[g_idx] + scaled_step
            dr_cand = dr[g_idx] + dr_step_try
            p_cand, j_cand = _eval_prf_batch(
                prf_model,
                r_base[None, :] + dr_cand,
                pixel_coords,
                need_jacobian=True,
            )
            assert j_cand is not None
            p_t_cand = p_cand @ b_inv.T
            res_cand = d_white[None, :] - a_pos[g_idx, None] * p_t_cand
            obj_cand = -0.5 * np.sum(
                w_pos[g_idx] * (res_cand * res_cand), axis=1
            ) - 0.5 * np.sum(v_cand * v_cand, axis=1)

            ok = obj_cand >= obj_curr[g_idx] + 1e-4 * step_scale * slope[pend_local]
            if np.any(ok):
                ok_g = g_idx[ok]
                step_dr_norm = np.linalg.norm(dr_cand[ok] - dr[ok_g], axis=1)
                v[ok_g] = v_cand[ok]
                dr[ok_g] = dr_cand[ok]
                p_t_curr[ok_g] = p_t_cand[ok]
                j_s_ok = j_cand[ok] @ s_wcs
                # (P_ok, N_pix, 2) -> aplicar b_inv sobre eje N_pix usando BLAS gemm
                j_t_curr[ok_g] = np.swapaxes(
                    np.swapaxes(j_s_ok, 1, 2) @ b_inv.T, 1, 2
                )
                res_curr[ok_g] = res_cand[ok]
                obj_curr[ok_g] = obj_cand[ok]
                active[ok_g[step_dr_norm < 1e-8]] = False
                pending[pend_local[ok]] = False
            step_scale *= 0.5

        if np.any(pending):
            active[act_idx[pending]] = False

    # Covarianza de propuesta local Sigma_q en dr_hat para cada alpha
    w_jt = w_pos[:, :, None] * j_t_curr
    h_v_hat = eye2[None, :, :] + (a_pos[:, None, None] ** 2) * (
        np.swapaxes(j_t_curr, 1, 2) @ w_jt
    )
    h_v_hat = 0.5 * (h_v_hat + np.swapaxes(h_v_hat, -1, -2))
    eig_hv, vec_hv = np.linalg.eigh(h_v_hat)
    c_v = (vec_hv * (1.0 / eig_hv)[:, None, :]) @ np.swapaxes(vec_hv, -1, -2)

    u_grid, weights_std = _standard_gh_2d_nodes_weights(order_1d)
    n_nodes = weights_std.size
    u_norm2 = np.sum(u_grid * u_grid, axis=1)
    log_std_norm = -0.5 * (u_norm2 + 2.0 * _LOG_2PI)
    log_w_q = np.log(weights_std) - log_std_norm

    if float(np.min(eigvals_w)) > 1e-20:
        sigma_q = s_wcs[None, :, :] @ c_v @ s_wcs.T[None, :, :]
        sigma_q = 0.5 * (sigma_q + np.swapaxes(sigma_q, -1, -2))
        eig_sq, vec_sq = np.linalg.eigh(sigma_q)
        eig_sq = np.maximum(eig_sq, 1e-30)
        sqrt_sigma_q = (vec_sq * np.sqrt(eig_sq)[:, None, :]) @ np.swapaxes(
            vec_sq, -1, -2
        )

        dr_nodes = dr[:, None, :] + (u_grid[None, :, :] @ np.swapaxes(sqrt_sigma_q, -1, -2))

        inv_sqrt_w = (eigvecs_w * (1.0 / sqrt_eigvals_w)[None, :]) @ eigvecs_w.T
        prior_white = dr_nodes @ inv_sqrt_w.T
        logdet_2pi_wcs = 2.0 * _LOG_2PI + float(np.sum(np.log(eigvals_w)))
        log_prior = -0.5 * (np.sum(prior_white * prior_white, axis=2) + logdet_2pi_wcs)

        logdet_2pi_q = 2.0 * _LOG_2PI + np.sum(np.log(eig_sq), axis=1)
        log_prop = -0.5 * (u_norm2[None, :] + logdet_2pi_q[:, None])
    else:
        sqrt_cv = (vec_hv * (1.0 / np.sqrt(eig_hv))[:, None, :]) @ np.swapaxes(
            vec_hv, -1, -2
        )
        v_nodes = v[:, None, :] + (u_grid[None, :, :] @ np.swapaxes(sqrt_cv, -1, -2))
        dr_nodes = v_nodes @ s_wcs.T
        log_prior = -0.5 * (np.sum(v_nodes * v_nodes, axis=2) + 2.0 * _LOG_2PI)
        log_prop = -0.5 * (
            u_norm2[None, :] + 2.0 * _LOG_2PI - np.sum(np.log(eig_hv), axis=1)[:, None]
        )

    r_query = r_base[None, :] + dr_nodes.reshape(k_pos * n_nodes, 2)
    p_flat, _ = _eval_prf_batch(prf_model, r_query, pixel_coords, need_jacobian=False)
    p_t_nodes = (p_flat @ b_inv.T).reshape(k_pos, n_nodes, n_pix)

    res_nodes = d_white[None, None, :] - a_pos[:, None, None] * p_t_nodes
    quad_lik = np.sum(w_pos[:, None, :] * (res_nodes * res_nodes), axis=2)
    log_lik_nodes = -0.5 * (quad_lik + logdet_pos[:, None])

    log_terms = (
        log_w_q[None, :] + log_lik_nodes + log_prior - log_prop + log_std_norm[None, :]
    )
    out[pos_idx] = logsumexp(log_terms, axis=1)
    return out


def evaluate_level0_null_loglik(
    d: np.ndarray,
    sigma_phot: np.ndarray,
) -> float:
    """Evalua `ln L_0(d | H_0)` para `d | H_0 ~ N(0, Sigma_phot)` [`nats`] (Seccion 3.2)."""
    d_arr = np.asarray(d, dtype=np.float64)
    cov = np.asarray(sigma_phot, dtype=np.float64)
    if d_arr.ndim != 1 or d_arr.size == 0 or not np.all(np.isfinite(d_arr)):
        raise ValueError("d debe ser un vector 1D finito no vacio.")
    n_pix = d_arr.size
    if cov.shape != (n_pix, n_pix) or not np.all(np.isfinite(cov)):
        raise ValueError("sigma_phot debe ser finita de forma (N_pix, N_pix).")

    chol = np.linalg.cholesky(cov)
    z = solve_triangular(chol, d_arr, lower=True, check_finite=True)
    quad = float(np.dot(z, z))
    logdet_2pi = n_pix * _LOG_2PI + 2.0 * float(np.sum(np.log(np.diag(chol))))
    return -0.5 * (quad + logdet_2pi)


def evaluate_level0_loglik(
    d: np.ndarray,
    alpha: float,
    r_k: np.ndarray,
    pixel_coords: np.ndarray,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    *,
    c_prf: np.ndarray | None = None,
    constants: C1Constants = C1Constants(),
    regime_override: WCSRegime | None = None,
) -> Level0Eval:
    """Evalua `ln L_0(d | H_k, alpha_k)`, `p_bar_k` y `Sigma_k^{eff}` (Ec. 3.3 y 5.2).

    En el regimen `"gauss_hermite"`, `log_lik` se calcula con Gauss-Hermite adaptativa
    2D 3x3 (AGH), mientras que los momentos predictivos a priori `(p_bar, sigma_eff)`
    se calculan mediante GH 3x3 estatica sobre `N(0, Sigma_{wcs,tot})` (Seccion 5.2).
    """
    d_arr = np.asarray(d, dtype=np.float64)
    if d_arr.ndim != 1 or d_arr.size == 0 or not np.all(np.isfinite(d_arr)):
        raise ValueError("d debe ser un vector 1D finito no vacio.")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha debe ser finito y >= 0.")

    n_pix = d_arr.size
    cov_phot = np.asarray(sigma_phot, dtype=np.float64)
    if cov_phot.shape != (n_pix, n_pix):
        raise ValueError("sigma_phot debe tener forma (N_pix, N_pix).")
    cov_wcs = validate_wcs_covariance(sigma_wcs_tot)

    if regime_override is None:
        regime: WCSRegime = select_wcs_regime(r_k, cov_wcs, constants)
    elif regime_override in ("linear", "gauss_hermite"):
        regime = regime_override
    else:
        raise ValueError(f"Regimen desconocido: {regime_override!r}")

    if regime == "linear":
        p_k, j_k = prf_model.evaluate(r_k, pixel_coords)
        sigma_k = build_linear_total_covariance(
            cov_phot,
            alpha=float(alpha),
            j_k=j_k,
            sigma_wcs_tot=cov_wcs,
            c_prf=c_prf,
        )
        chol = np.linalg.cholesky(sigma_k)
        residual = d_arr - float(alpha) * p_k
        z = solve_triangular(chol, residual, lower=True, check_finite=True)
        quad = float(np.dot(z, z))
        logdet_2pi = n_pix * _LOG_2PI + 2.0 * float(np.sum(np.log(np.diag(chol))))
        log_lik = -0.5 * (quad + logdet_2pi)
        return Level0Eval(
            log_lik=log_lik,
            alpha=float(alpha),
            p_bar=p_k,
            sigma_eff=sigma_k,
            regime="linear",
        )

    # Regimen general: log_lik via AGH 2D 3x3 + momentos a priori via GH 2D 3x3 estatica
    prep = _prepare_star_spectral_model(
        r_k=r_k,
        pixel_coords=pixel_coords,
        prf_model=prf_model,
        sigma_phot=cov_phot,
        sigma_wcs_tot=cov_wcs,
        c_prf=c_prf,
        constants=constants,
        regime_override="gauss_hermite",
    )
    d_tilde = prep.transform_data(d_arr)
    log_lik = float(prep.eval_loglik_batch(d_tilde, np.array([float(alpha)]))[0])

    delta_r_static, weights_static = gauss_hermite_2d_nodes_weights(
        cov_wcs,
        order_1d=constants.gh_order_1d,
    )
    n_nodes = weights_static.size
    p_nodes_static = np.empty((n_pix, n_nodes), dtype=np.float64)
    r_base = np.asarray(r_k, dtype=np.float64)
    for q in range(n_nodes):
        p_q, _ = prf_model.evaluate(r_base + delta_r_static[q], pixel_coords)
        p_nodes_static[:, q] = p_q

    a_k = build_non_wcs_covariance(cov_phot, alpha=float(alpha), c_prf=c_prf)
    p_bar = p_nodes_static @ weights_static
    dp = p_nodes_static - p_bar[:, None]
    wcs_cov_emp = (dp * weights_static[None, :]) @ dp.T
    sigma_eff = a_k + (float(alpha) ** 2) * wcs_cov_emp
    sigma_eff = 0.5 * (sigma_eff + sigma_eff.T)

    return Level0Eval(
        log_lik=log_lik,
        alpha=float(alpha),
        p_bar=p_bar,
        sigma_eff=sigma_eff,
        regime="gauss_hermite",
    )


@dataclass(frozen=True)
class _PreparedStarSpectralModel:
    """Descomposicion espectral exacta `Sigma_phot + alpha^2 * M_k` para barridos en `alpha`."""

    regime: WCSRegime
    chol_phot: np.ndarray
    b_inv: np.ndarray  # U^T L_0^{-1}, forma (N_pix, N_pix)
    gamma: np.ndarray
    base_logdet_2pi: float
    p_tilde: np.ndarray | None  # (N_pix,) en linear; None en gauss_hermite (usa AGH)
    r_k: np.ndarray
    pixel_coords: np.ndarray
    prf_model: PRFModel
    cov_wcs: np.ndarray
    gh_order_1d: int
    p_wls_dir: np.ndarray
    sigma_phot_eff: float

    def transform_data(self, d: np.ndarray) -> np.ndarray:
        return self.b_inv @ np.asarray(d, dtype=np.float64)

    def wls_alpha_guess(self, d: np.ndarray) -> float:
        y = solve_triangular(self.chol_phot, d, lower=True, check_finite=True)
        denom = float(np.dot(self.p_wls_dir, self.p_wls_dir))
        if denom <= 0.0:
            return 0.0
        return float(np.dot(self.p_wls_dir, y) / denom)

    def eval_loglik_batch(self, d_tilde: np.ndarray, alphas: np.ndarray) -> np.ndarray:
        a = np.asarray(alphas, dtype=np.float64)
        if self.regime == "linear":
            assert self.p_tilde is not None
            denom = 1.0 + (a[:, None] ** 2) * self.gamma[None, :]
            logdet = self.base_logdet_2pi + np.sum(np.log(denom), axis=1)
            res = d_tilde[None, :] - a[:, None] * self.p_tilde[None, :]
            quad = np.sum((res * res) / denom, axis=1)
            return -0.5 * (quad + logdet)

        return _compute_agh_2d_loglik_batch(
            d_white=d_tilde,
            alphas=a,
            r_k=self.r_k,
            pixel_coords=self.pixel_coords,
            prf_model=self.prf_model,
            b_inv=self.b_inv,
            gamma=self.gamma,
            base_logdet_2pi=self.base_logdet_2pi,
            cov_wcs=self.cov_wcs,
            order_1d=self.gh_order_1d,
        )


def _prepare_star_spectral_model(
    r_k: np.ndarray,
    pixel_coords: np.ndarray,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    *,
    c_prf: np.ndarray | None = None,
    constants: C1Constants = C1Constants(),
    regime_override: WCSRegime | None = None,
) -> _PreparedStarSpectralModel:
    cov_phot = np.asarray(sigma_phot, dtype=np.float64)
    n_pix = cov_phot.shape[0]
    cov_wcs = validate_wcs_covariance(sigma_wcs_tot)
    r_arr = np.asarray(r_k, dtype=np.float64)
    coords_arr = np.asarray(pixel_coords, dtype=np.float64)

    chol_phot = np.linalg.cholesky(cov_phot)
    chol_inv = solve_triangular(
        chol_phot, np.eye(n_pix, dtype=np.float64), lower=True, check_finite=True
    )
    base_logdet_2pi = n_pix * _LOG_2PI + 2.0 * float(np.sum(np.log(np.diag(chol_phot))))

    if regime_override is None:
        regime: WCSRegime = select_wcs_regime(r_arr, cov_wcs, constants)
    elif regime_override in ("linear", "gauss_hermite"):
        regime = regime_override
    else:
        raise ValueError(f"Regimen desconocido: {regime_override!r}")

    c_sym: np.ndarray | None = None
    if c_prf is not None:
        c_arr = np.asarray(c_prf, dtype=np.float64)
        if c_arr.shape != (n_pix, n_pix) or not np.all(np.isfinite(c_arr)):
            raise ValueError("c_prf debe ser finita de forma (N_pix, N_pix).")
        c_sym = 0.5 * (c_arr + c_arr.T)

    p_k, j_k = prf_model.evaluate(r_arr, coords_arr)
    if regime == "linear":
        m_mat: np.ndarray | None = j_k @ cov_wcs @ j_k.T
        if c_sym is not None:
            m_mat = m_mat + c_sym
    else:
        m_mat = c_sym

    p_wls_dir = chol_inv @ p_k
    wls_norm = float(np.linalg.norm(p_wls_dir))
    sigma_phot_eff = (1.0 / wls_norm) if wls_norm > 0.0 else float("inf")

    if m_mat is None or not np.any(m_mat != 0.0):
        gamma = np.zeros(n_pix, dtype=np.float64)
        b_inv = chol_inv
    else:
        m_tilde = chol_inv @ m_mat @ chol_inv.T
        m_tilde = 0.5 * (m_tilde + m_tilde.T)
        eigvals, eigvecs = np.linalg.eigh(m_tilde)
        gamma = np.maximum(eigvals, 0.0)
        b_inv = eigvecs.T @ chol_inv

    p_tilde = (b_inv @ p_k) if regime == "linear" else None

    return _PreparedStarSpectralModel(
        regime=regime,
        chol_phot=chol_phot,
        b_inv=b_inv,
        gamma=gamma,
        base_logdet_2pi=base_logdet_2pi,
        p_tilde=p_tilde,
        r_k=r_arr,
        pixel_coords=coords_arr,
        prf_model=prf_model,
        cov_wcs=cov_wcs,
        gh_order_1d=constants.gh_order_1d,
        p_wls_dir=p_wls_dir,
        sigma_phot_eff=sigma_phot_eff,
    )


def estimate_level0_alpha_mle(
    d: np.ndarray,
    r_k: np.ndarray,
    pixel_coords: np.ndarray,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    *,
    alpha_low: float = 0.0,
    alpha_high: float,
    include_log_prior: bool = False,
    c_prf: np.ndarray | None = None,
    constants: C1Constants = C1Constants(),
    regime_override: WCSRegime | None = None,
) -> float:
    """Estima la amplitud optima `alpha_hat_k` [`e- s-1`] en `[alpha_low, alpha_high]`."""
    d_arr = np.asarray(d, dtype=np.float64)
    if alpha_low < 0.0 or alpha_high <= alpha_low or not np.isfinite(alpha_high):
        raise ValueError("Se requiere 0 <= alpha_low < alpha_high < inf.")
    if include_log_prior and alpha_low <= 0.0:
        raise ValueError("include_log_prior=True requiere alpha_low > 0.")

    prep = _prepare_star_spectral_model(
        r_k=r_k,
        pixel_coords=pixel_coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf,
        constants=constants,
        regime_override=regime_override,
    )
    d_tilde = prep.transform_data(d_arr)

    def neg_obj(alpha_val: float) -> float:
        ll = float(prep.eval_loglik_batch(d_tilde, np.array([alpha_val]))[0])
        if include_log_prior:
            ll -= float(np.log(alpha_val))
        return -ll

    wls_guess = float(np.clip(prep.wls_alpha_guess(d_arr), alpha_low, alpha_high))
    if alpha_low > 0.0:
        grid = np.geomspace(alpha_low, alpha_high, 32)
    else:
        pos_floor = min(max(1e-6 * alpha_high, 0.1 * prep.sigma_phot_eff), 0.5 * alpha_high)
        grid = np.concatenate(([0.0], np.geomspace(pos_floor, alpha_high, 31)))
    candidates = np.unique(np.clip(np.append(grid, wls_guess), alpha_low, alpha_high))
    vals = prep.eval_loglik_batch(d_tilde, candidates)
    if include_log_prior:
        vals = vals - np.log(candidates)
    best_idx = int(np.argmax(vals))

    left = candidates[max(0, best_idx - 2)]
    right = candidates[min(candidates.size - 1, best_idx + 2)]
    if right <= left:
        left, right = alpha_low, alpha_high

    res = minimize_scalar(
        neg_obj,
        bounds=(float(left), float(right)),
        method="bounded",
        options={"xatol": 1e-9},
    )
    best_alpha = float(res.x)
    edge_alphas = np.array([alpha_low, best_alpha, alpha_high], dtype=np.float64)
    edge_ll = prep.eval_loglik_batch(d_tilde, edge_alphas)
    if include_log_prior:
        edge_ll = edge_ll - np.log(edge_alphas)
    return float(edge_alphas[int(np.argmax(edge_ll))])


def integrate_level0_marginal_loglik(
    d: np.ndarray,
    r_k: np.ndarray,
    pixel_coords: np.ndarray,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    alpha_min: float,
    f_t_max: float,
    *,
    c_prf: np.ndarray | None = None,
    constants: C1Constants = C1Constants(),
    regime_override: WCSRegime | None = None,
) -> float:
    """Integra `ln L_0(H_k) = ln int_{alpha_min}^{F_{T,k}^max} L_0(d | H_k, a) p(a | H_k) da` [`nats`]."""
    d_arr = np.asarray(d, dtype=np.float64)
    if d_arr.ndim != 1 or d_arr.size == 0 or not np.all(np.isfinite(d_arr)):
        raise ValueError("d debe ser un vector 1D finito no vacio.")
    if not (np.isfinite(alpha_min) and np.isfinite(f_t_max)):
        raise ValueError("alpha_min y f_t_max deben ser finitos.")
    if alpha_min <= 0.0 or f_t_max <= alpha_min:
        raise ValueError("Se requiere 0 < alpha_min < f_t_max.")

    prep = _prepare_star_spectral_model(
        r_k=r_k,
        pixel_coords=pixel_coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf,
        constants=constants,
        regime_override=regime_override,
    )
    return _integrate_prepared_marginal_loglik(prep, d_arr, alpha_min, f_t_max)


def _integrate_prepared_marginal_loglik(
    prep: _PreparedStarSpectralModel,
    d_arr: np.ndarray,
    alpha_min: float,
    f_t_max: float,
) -> float:
    d_tilde = prep.transform_data(d_arr)
    u_min = float(np.log(alpha_min))
    u_max = float(np.log(f_t_max))
    span_u = u_max - u_min

    # Localizar con alta exactitud el pico u_star de ln L_0(e^u) mediante zoom vectorizado + ajuste cuadratico
    wls_alpha = prep.wls_alpha_guess(d_arr)
    u_guess = float(np.clip(np.log(max(wls_alpha, 1e-30)), u_min, u_max))
    coarse_u = np.unique(np.append(np.linspace(u_min, u_max, 25), u_guess))
    coarse_ll = prep.eval_loglik_batch(d_tilde, np.exp(coarse_u))
    idx_peak = int(np.argmax(coarse_ll))
    u_left = float(coarse_u[max(0, idx_peak - 1)])
    u_right = float(coarse_u[min(coarse_u.size - 1, idx_peak + 1)])
    u_star = float(coarse_u[idx_peak])
    for _ in range(2):
        if u_right <= u_left:
            break
        zoom_u = np.linspace(u_left, u_right, 17)
        zoom_ll = prep.eval_loglik_batch(d_tilde, np.exp(zoom_u))
        z_idx = int(np.argmax(zoom_ll))
        u_star = float(zoom_u[z_idx])
        if 0 < z_idx < zoom_u.size - 1:
            y0, y1, y2 = float(zoom_ll[z_idx - 1]), float(zoom_ll[z_idx]), float(zoom_ll[z_idx + 1])
            denom_q = y0 - 2.0 * y1 + y2
            if denom_q < 0.0:
                step_z = float(zoom_u[1] - zoom_u[0])
                u_parab = u_star + 0.5 * step_z * (y0 - y2) / denom_q
                u_star = float(np.clip(u_parab, zoom_u[z_idx - 1], zoom_u[z_idx + 1]))
        u_left = float(zoom_u[max(0, z_idx - 1)])
        u_right = float(zoom_u[min(zoom_u.size - 1, z_idx + 1)])

    alpha_star = float(np.exp(u_star))
    du_phot_floor = max(1e-6, prep.sigma_phot_eff / max(alpha_star, alpha_min))

    # Estimar el ancho local sigma_u = (-d2ll/du2)^{-1/2} por curvatura numerica en u_star
    h = min(0.25 * span_u, max(1e-4, 0.25 * min(du_phot_floor, 0.05)))
    sigma_u = du_phot_floor
    if h > 0.0:
        u_c = float(np.clip(u_star, u_min + h, u_max - h))
        ll_3 = prep.eval_loglik_batch(
            d_tilde, np.exp(np.array([u_c - h, u_c, u_c + h], dtype=np.float64))
        )
        diff2 = float(ll_3[2] - 2.0 * ll_3[1] + ll_3[0])
        if abs(diff2) < 1e-6 and 10.0 * h <= 0.25 * span_u:
            h_wide = min(0.25 * span_u, max(10.0 * h, 1e-3))
            u_cw = float(np.clip(u_star, u_min + h_wide, u_max - h_wide))
            ll_3w = prep.eval_loglik_batch(
                d_tilde,
                np.exp(np.array([u_cw - h_wide, u_cw, u_cw + h_wide], dtype=np.float64)),
            )
            diff2 = float(ll_3w[2] - 2.0 * ll_3w[1] + ll_3w[0])
            h = h_wide

        d2ll_du2 = diff2 / (h * h)
        if d2ll_du2 < 0.0:
            sigma_u = float((-d2ll_du2) ** (-0.5))
        else:
            sigma_u = 0.25 * span_u

    du = min(0.5 * span_u, max(du_phot_floor, sigma_u))

    raw_breaks = [
        u_min,
        u_star - 16.0 * du,
        u_star - 6.0 * du,
        u_star - 2.0 * du,
        u_star + 2.0 * du,
        u_star + 6.0 * du,
        u_star + 16.0 * du,
        u_max,
    ]
    clipped = sorted({float(np.clip(b, u_min, u_max)) for b in raw_breaks})
    breaks = [clipped[0]]
    for b in clipped[1:]:
        if b - breaks[-1] > 1e-12 * max(1.0, span_u):
            breaks.append(b)
    if len(breaks) < 2:
        breaks = [u_min, u_max]

    u_nodes_list: list[np.ndarray] = []
    w_nodes_list: list[np.ndarray] = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        u_nodes_list.append(mid + half * _GL_NODES_16)
        w_nodes_list.append(half * _GL_WEIGHTS_16)

    u_all = np.concatenate(u_nodes_list)
    w_all = np.concatenate(w_nodes_list)
    ll_all = prep.eval_loglik_batch(d_tilde, np.exp(u_all))
    return float(logsumexp(ll_all + np.log(w_all)) - np.log(span_u))


def compute_level0_posteriors_and_entropy(
    log_lik_null: float,
    log_lik_stars: Sequence[float],
    *,
    pi_0: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Calcula `P_0(H_k | d)` (`k = 0..K`) y la entropia `H_1` [`nats`] sin Gaia (`BF_{1,k} = 1`)."""
    k_count = len(log_lik_stars)
    if k_count == 0:
        raise ValueError("Se requiere al menos una estrella candidata en log_lik_stars.")
    if not (0.0 <= pi_0 < 1.0):
        raise ValueError("pi_0 debe pertenecer a [0.0, 1.0).")
    if not np.isfinite(log_lik_null):
        raise ValueError("log_lik_null debe ser finito.")

    ll_stars = np.asarray(log_lik_stars, dtype=np.float64)
    if not np.all(np.isfinite(ll_stars)):
        raise ValueError("log_lik_stars contiene valores no finitos.")

    pi_k = (1.0 - pi_0) / float(k_count)
    log_terms = np.empty(k_count + 1, dtype=np.float64)
    log_terms[0] = (-np.inf) if pi_0 == 0.0 else (np.log(pi_0) + float(log_lik_null))
    log_terms[1:] = np.log(pi_k) + ll_stars

    log_norm = float(logsumexp(log_terms))
    log_post = log_terms - log_norm
    post = np.exp(log_post)
    post = post / float(np.sum(post))

    pos = post > 0.0
    h1_nats = float(-np.sum(post[pos] * log_post[pos]))
    return post, max(0.0, h1_nats)
