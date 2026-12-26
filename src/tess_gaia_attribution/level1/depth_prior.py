"""Prior cromatico de profundidad en banda G `p(delta_{G,k} | H_k, alpha_k)` (Seccion 4.2).

Respeta estrictamente la Decision 002:
- Estrella aislada (`not bprp_forbidden` y `f_t_tic is not None`):
  `delta_{T,k}(alpha_k) = min(1, alpha_k / F_{T,k}^{TIC})`,
  `LogNormalTrunc_{[delta_min, 1]}(ln delta_{T,k}(alpha_k), sigma_{ln delta, iso}^2)` con `sigma = 0.25`.
- Par cercano (`theta < 3.5"`) o exceso `C*` (o sin `f_t_tic`):
  `delta_{G,low}(alpha_k) = max(delta_min, 0.6 * alpha_k / F_{T,k}^max)`,
  `delta_{G,high}(alpha_k) = min(1, 1.5 * alpha_k / F_{T,k}^min)`,
  prior log-uniforme en `[delta_{G,low}, delta_{G,high}]`, excluyendo si `delta_{G,low} > 1`.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr

from ..config import C1Constants
from ..types import DepthPrior, StarFluxBounds


def build_depth_prior(
    alpha_k: float,
    star_bounds: StarFluxBounds,
    *,
    delta_min: float = 1e-4,
    constants: C1Constants = C1Constants(),
) -> DepthPrior:
    """Construye el prior de profundidad `p(delta_{G,k} | H_k, alpha_k)` para `alpha_k` (Ec. 4.2)."""
    if not np.isfinite(alpha_k) or alpha_k <= 0.0:
        raise ValueError("alpha_k debe ser finito y > 0.")
    if not np.isfinite(delta_min) or not (0.0 < delta_min < 1.0):
        raise ValueError("delta_min debe cumplir 0 < delta_min < 1.")

    if (not star_bounds.bprp_forbidden) and (star_bounds.f_t_tic is not None):
        delta_t = min(1.0, max(1e-12, float(alpha_k) / float(star_bounds.f_t_tic)))
        mu_ln = float(np.log(delta_t))
        sigma_ln = float(constants.sigma_ln_delta_isolated)
        return DepthPrior(
            kind="truncated_lognormal",
            alpha_e_s=float(alpha_k),
            delta_low=float(delta_min),
            delta_high=1.0,
            mu_ln_delta=mu_ln,
            sigma_ln_delta=sigma_ln,
            is_valid=True,
        )

    raw_low = 0.6 * float(alpha_k) / float(star_bounds.f_t_max)
    if raw_low > 1.0:
        return DepthPrior(
            kind="excluded",
            alpha_e_s=float(alpha_k),
            delta_low=float(raw_low),
            delta_high=1.0,
            mu_ln_delta=None,
            sigma_ln_delta=None,
            is_valid=False,
        )

    delta_low = float(max(delta_min, raw_low))
    raw_high = 1.5 * float(alpha_k) / float(star_bounds.f_t_min)
    delta_high = float(min(1.0, max(delta_low, raw_high)))

    return DepthPrior(
        kind="log_uniform",
        alpha_e_s=float(alpha_k),
        delta_low=delta_low,
        delta_high=delta_high,
        mu_ln_delta=None,
        sigma_ln_delta=None,
        is_valid=True,
    )


def depth_prior_logpdf(
    delta: float | np.ndarray,
    prior: DepthPrior,
) -> float | np.ndarray:
    """Evalua `ln p(delta_G | H_k, alpha_k)` en soporte `[delta_low, delta_high]`."""
    is_scalar = np.ndim(delta) == 0
    d_arr = np.asarray(delta, dtype=np.float64)
    out = np.full(d_arr.shape, -np.inf, dtype=np.float64)

    if not prior.is_valid or prior.kind == "excluded":
        return float(out) if is_scalar else out

    in_sup = (d_arr >= prior.delta_low) & (d_arr <= prior.delta_high) & (d_arr > 0.0)
    if not np.any(in_sup):
        return float(out) if is_scalar else out

    d_ok = d_arr[in_sup]
    if prior.kind == "truncated_lognormal":
        assert prior.mu_ln_delta is not None and prior.sigma_ln_delta is not None
        mu = prior.mu_ln_delta
        sig = prior.sigma_ln_delta
        a = (np.log(prior.delta_low) - mu) / sig
        b = (np.log(prior.delta_high) - mu) / sig
        norm_cdf = float(max(1e-300, ndtr(b) - ndtr(a)))
        z = (np.log(d_ok) - mu) / sig
        out[in_sup] = (
            -np.log(d_ok)
            - np.log(sig * np.sqrt(2.0 * np.pi) * norm_cdf)
            - 0.5 * (z * z)
        )
    elif prior.kind == "log_uniform":
        span = float(np.log(prior.delta_high / prior.delta_low))
        if span <= 0.0:
            raise ValueError(
                "Intervalo puntual degenerado en DepthPrior; use depth_prior_quadrature."
            )
        out[in_sup] = -np.log(d_ok) - np.log(span)

    return float(out) if is_scalar else out


def depth_prior_pdf(
    delta: float | np.ndarray,
    prior: DepthPrior,
) -> float | np.ndarray:
    """Evalua la densidad `p(delta_G | H_k, alpha_k)`."""
    lp = depth_prior_logpdf(delta, prior)
    if isinstance(lp, float):
        return 0.0 if np.isneginf(lp) else float(np.exp(lp))
    return np.exp(lp)


def depth_prior_quadrature(
    prior: DepthPrior,
    n_nodes: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve nodos `delta_q` y pesos `w_q` (con `sum(w_q) == 1`) para integrar sobre `p(delta_G)`."""
    if n_nodes < 1:
        raise ValueError("n_nodes debe ser >= 1.")
    if not prior.is_valid or prior.kind == "excluded":
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if prior.delta_high <= prior.delta_low * (1.0 + 1e-13):
        return np.array([prior.delta_low], dtype=np.float64), np.array([1.0], dtype=np.float64)

    xi, wi = leggauss(n_nodes)
    u_low = float(np.log(prior.delta_low))
    u_high = float(np.log(prior.delta_high))

    if prior.kind == "log_uniform":
        u_nodes = 0.5 * (u_low + u_high) + 0.5 * (u_high - u_low) * xi
        weights = 0.5 * wi
        weights = weights / float(np.sum(weights))
        return np.exp(u_nodes), weights

    assert prior.mu_ln_delta is not None and prior.sigma_ln_delta is not None
    mu = prior.mu_ln_delta
    sig = prior.sigma_ln_delta
    eff_low = max(u_low, mu - 7.0 * sig)
    eff_high = min(u_high, mu + 7.0 * sig)
    if eff_high <= eff_low:
        eff_low, eff_high = u_low, u_high

    u_nodes = 0.5 * (eff_low + eff_high) + 0.5 * (eff_high - eff_low) * xi
    z = (u_nodes - mu) / sig
    raw_w = wi * np.exp(-0.5 * (z * z))
    w_sum = float(np.sum(raw_w))
    if w_sum <= 0.0:
        return np.array([float(np.exp(np.clip(mu, u_low, u_high)))], dtype=np.float64), np.array(
            [1.0], dtype=np.float64
        )
    weights = raw_w / w_sum
    return np.exp(u_nodes), weights
