"""Grilla de efemerides reparametrizada en `(T_mid, P)` y regimenes B1/B2/B3 (Secciones 4.3 y 6.2B).

Implementa:
1. Mezcla discreta de modos competitivos `A <= {P, 2P, P/2}` con `Delta ln L_per < 6`.
2. Factorizacion condicional exacta del prior bivariado `p(P) * p(T_mid | P)` en `t_{mid,Gaia}`:
   - `n_{mid,a} = round((t_{mid,Gaia} - T_{0,a}) / P_a)`
   - `cov(T_mid, P) = cov(T_0, P) + n_{mid,a} * var(P)`
   - `beta = cov(T_mid, P) / var(P)` y `var(T_mid | P) = var(T_mid) - cov(T_mid, P)^2 / var(P)`
   - `T_mid = t_mid_hat + beta * (P - P_hat) + eps_t`, `eps_t ~ N(0, var(T_mid | P))`.
3. Paso `Delta P <= D_eff / (4 * max_lever)` con `max_lever = max(1, max_i |beta + (n_i - n_mid)| + 0.5)`
   y `Delta eps_t <= D_eff / 4`.
4. Clasificacion `regime` (`B1`, `B2` si `4 * sigma_{T_mid} >= 0.5 * P_hat`, `B3` si
   `sigma_P * Delta_t_Gaia / P_hat > 10 * D_eff`) basada en las marginales exactas.
"""

from __future__ import annotations

import numpy as np

from ..config import C1Constants
from ..types import DriftRegime, EphemerisGrid, EphemerisMixture, EphemerisMode
from .templates import compute_effective_trapezoid_params

_COMPETITIVE_MODE_DELTA_LN_L_MAX: float = 6.0


def _wrapped_normal_weights(
    dt: np.ndarray,
    sigma_t: float,
    period_d: float,
) -> np.ndarray:
    """Evalua pesos proporcionales a la densidad normal envuelta de periodo `P` en `dt`."""
    if sigma_t <= 0.0:
        out = np.zeros_like(dt)
        out[int(np.argmin(np.abs(dt)))] = 1.0
        return out

    ratio = sigma_t / period_d
    if ratio <= 0.35:
        m_shifts = np.arange(-4, 5, dtype=np.float64)[:, None] * period_d
        z = (dt[None, :] + m_shifts) / sigma_t
        max_z2 = float(np.min(0.5 * (z * z)))
        dens = np.sum(np.exp(-0.5 * (z * z) + max_z2), axis=0)
    else:
        dens = np.ones_like(dt, dtype=np.float64)
        two_pi_dt_p = (2.0 * np.pi / period_d) * dt
        for k_harm in range(1, 8):
            damp = np.exp(-2.0 * (np.pi * k_harm * ratio) ** 2)
            if damp < 1e-16:
                break
            dens = dens + 2.0 * damp * np.cos(k_harm * two_pi_dt_p)
        dens = np.maximum(dens, 0.0)

    total = float(np.sum(dens))
    if total <= 0.0:
        return np.full(dt.shape, 1.0 / dt.size, dtype=np.float64)
    return dens / total


def compute_n_eff_2d(
    period_d: float,
    sigma_t_mid_d: float,
    sigma_p_d: float,
    delta_t_gaia_d: float,
    d_eff_d: float,
) -> float:
    """Factor 2D de ensayos efectivos `N_eff` basado en incertidumbres marginales (Ec. 4.4.3)."""
    two_sqrt_2pi = float(2.0 * np.sqrt(2.0 * np.pi))
    term_t = max(1.0, min(period_d, two_sqrt_2pi * sigma_t_mid_d) / d_eff_d)
    term_p = max(1.0, (two_sqrt_2pi * sigma_p_d * delta_t_gaia_d) / (period_d * d_eff_d))
    return float(term_t * term_p)


def select_competitive_modes(
    mixture: EphemerisMixture,
) -> tuple[list[EphemerisMode], np.ndarray]:
    """Filtra modos con `Delta ln L_per < 6` y normaliza sus pesos a priori `pi_a`."""
    min_dll = min(m.delta_ln_l_per for m in mixture.modes)
    retained = [
        m
        for m in mixture.modes
        if (m.delta_ln_l_per - min_dll) < _COMPETITIVE_MODE_DELTA_LN_L_MAX
    ]
    if not retained:
        retained = [min(mixture.modes, key=lambda m: m.delta_ln_l_per)]

    if all(m.weight is not None for m in retained) and sum(
        float(m.weight or 0.0) for m in retained
    ) > 0.0:
        raw_w = np.array([float(m.weight or 0.0) for m in retained], dtype=np.float64)
    else:
        dll = np.array([m.delta_ln_l_per - min_dll for m in retained], dtype=np.float64)
        raw_w = np.exp(-dll)

    weights = raw_w / float(np.sum(raw_w))
    return retained, weights


def build_ephemeris_grid(
    mixture: EphemerisMixture,
    t_gaia_clean_btjd: np.ndarray,
    *,
    constants: C1Constants = C1Constants(),
) -> EphemerisGrid:
    """Construye la grilla 2D condicional exacta `p(P) * p(T_mid | P)` y clasifica B1/B2/B3."""
    t_arr = np.asarray(t_gaia_clean_btjd, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0 or not np.all(np.isfinite(t_arr)):
        raise ValueError("t_gaia_clean_btjd debe ser un vector 1D finito no vacio.")

    d_eff, _ = compute_effective_trapezoid_params(
        d_tess_d=mixture.d_tess_d,
        t_exp_d=mixture.t_exp_tess_d,
        d_min_d=mixture.d_min_d,
    )

    t_min = float(np.min(t_arr))
    t_max = float(np.max(t_arr))
    t_mid_gaia = 0.5 * (t_min + t_max)
    delta_t_gaia = (
        (t_max - t_min) if t_arr.size >= 2 else float(constants.gaia_delta_t_baseline_d)
    )

    modes, mode_weights = select_competitive_modes(mixture)

    t_mid_list: list[np.ndarray] = []
    p_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    m_idx_list: list[np.ndarray] = []

    active_prior_mass = 0.0
    sigma_t_mid_weighted = 0.0
    sigma_p_drift_weighted = 0.0
    n_eff_weighted = 0.0
    any_b1 = False
    any_b2 = False

    dt_max_step = 0.25 * d_eff
    b3_drift_limit = constants.gaia_phase_lost_d_eff_factor * d_eff  # 10 * D_eff

    for idx_a, (mode, pi_a) in enumerate(zip(modes, mode_weights)):
        p_hat = float(mode.period_d)
        n_mid = float(np.round((t_mid_gaia - mode.t0_btjd) / p_hat))
        t_mid_hat = float(mode.t0_btjd + n_mid * p_hat)

        var_t0 = max(0.0, float(mode.cov_eph[0, 0]))
        cov_t0_p = float(mode.cov_eph[0, 1])
        var_p = max(0.0, float(mode.cov_eph[1, 1]))

        var_t_mid = max(0.0, var_t0 + 2.0 * n_mid * cov_t0_p + (n_mid * n_mid) * var_p)
        sigma_t_mid = float(np.sqrt(var_t_mid))
        sigma_p = float(np.sqrt(var_p))

        # (a)-(b) Covarianza cruzada y distribucion condicional T_mid | P
        cov_tm_p = cov_t0_p + n_mid * var_p
        if var_p > 0.0:
            beta = cov_tm_p / var_p
            var_t_cond = max(0.0, var_t_mid - (cov_tm_p * cov_tm_p) / var_p)
        else:
            beta = 0.0
            var_t_cond = var_t_mid
        sigma_t_cond = float(np.sqrt(var_t_cond))

        drift_d = (sigma_p * delta_t_gaia) / p_hat
        n_eff_a = compute_n_eff_2d(
            period_d=p_hat,
            sigma_t_mid_d=sigma_t_mid,
            sigma_p_d=sigma_p,
            delta_t_gaia_d=delta_t_gaia,
            d_eff_d=d_eff,
        )

        sigma_t_mid_weighted += float(pi_a) * sigma_t_mid
        sigma_p_drift_weighted += float(pi_a) * drift_d
        n_eff_weighted += float(pi_a) * n_eff_a

        if drift_d > b3_drift_limit:
            continue

        # (f) Clasificacion de regimen B1 vs B2 basada en la marginal exacta sigma_t_mid
        if (4.0 * sigma_t_mid) >= (0.5 * p_hat):
            any_b2 = True
        else:
            any_b1 = True

        # (c) Nodos en P con brazo de palanca completo |beta + (n_i - n_mid)|
        n_rel = np.round((t_arr - t_mid_hat) / p_hat)  # (n_i - n_mid)
        max_lever = float(max(1.0, float(np.max(np.abs(beta + n_rel))) + 0.5))
        dp_max_step = d_eff / (4.0 * max_lever)
        half_span_p = min(4.0 * sigma_p, 0.5 * p_hat)

        if half_span_p <= 1e-12 * d_eff:
            p_nodes = np.array([p_hat], dtype=np.float64)
            w_p = np.array([1.0], dtype=np.float64)
        else:
            n_half_p = max(5, int(np.ceil(half_span_p / dp_max_step)))
            dp_nodes = np.linspace(-half_span_p, half_span_p, 2 * n_half_p + 1)
            p_nodes = p_hat + dp_nodes
            z_p = dp_nodes / sigma_p
            raw_wp = np.exp(-0.5 * (z_p * z_p))
            w_p = raw_wp / float(np.sum(raw_wp))

        # (d) Nodos condicionales eps_t ~ N(0, var_t_cond) con paso <= D_eff / 4
        if (4.0 * sigma_t_cond) >= (0.5 * p_hat):
            n_eps = max(13, int(np.ceil(p_hat / dt_max_step)))
            step_eps = p_hat / float(n_eps)
            k_offsets = np.arange(n_eps, dtype=np.float64) - float(n_eps // 2)
            eps_nodes = k_offsets * step_eps
            w_eps = _wrapped_normal_weights(eps_nodes, sigma_t_cond, p_hat)
        else:
            half_span_eps = 4.0 * sigma_t_cond
            if half_span_eps <= 1e-12 * d_eff:
                eps_nodes = np.array([0.0], dtype=np.float64)
                w_eps = np.array([1.0], dtype=np.float64)
            else:
                n_half_eps = max(2, int(np.ceil(half_span_eps / dt_max_step)))
                eps_nodes = np.linspace(-half_span_eps, half_span_eps, 2 * n_half_eps + 1)
                w_eps = _wrapped_normal_weights(eps_nodes, sigma_t_cond, p_hat)

        # (e) Producto tensorial (P_node, eps_t) con T_mid = t_mid_hat + beta*(P_node - p_hat) + eps_t
        pp, ee = np.meshgrid(p_nodes, eps_nodes, indexing="ij")
        tt = t_mid_hat + beta * (pp - p_hat) + ee
        ww = float(pi_a) * (w_p[:, None] * w_eps[None, :]).ravel()

        t_mid_list.append(tt.ravel())
        p_list.append(pp.ravel())
        w_list.append(ww)
        m_idx_list.append(np.full(ww.size, idx_a, dtype=np.int64))
        active_prior_mass += float(pi_a)

    if active_prior_mass <= 0.0 or len(w_list) == 0:
        lead_mode = modes[0]
        n_mid_0 = float(np.round((t_mid_gaia - lead_mode.t0_btjd) / lead_mode.period_d))
        t_mid_0 = float(lead_mode.t0_btjd + n_mid_0 * lead_mode.period_d)
        return EphemerisGrid(
            t_mid_nodes_btjd=np.array([t_mid_0], dtype=np.float64),
            period_nodes_d=np.array([float(lead_mode.period_d)], dtype=np.float64),
            weights=np.array([1.0], dtype=np.float64),
            mode_indices=np.array([0], dtype=np.int64),
            t_mid_gaia_btjd=t_mid_gaia,
            delta_t_gaia_d=delta_t_gaia,
            d_eff_d=d_eff,
            sigma_t_mid_eff_d=sigma_t_mid_weighted,
            sigma_p_drift_d=sigma_p_drift_weighted,
            n_eff_2d=n_eff_weighted,
            regime="B3",
            gaia_phase_lost=True,
        )

    all_t = np.concatenate(t_mid_list)
    all_p = np.concatenate(p_list)
    all_w = np.concatenate(w_list)
    all_w = all_w / float(np.sum(all_w))
    all_m = np.concatenate(m_idx_list)

    regime: DriftRegime = "B2" if any_b2 else "B1"
    return EphemerisGrid(
        t_mid_nodes_btjd=all_t,
        period_nodes_d=all_p,
        weights=all_w,
        mode_indices=all_m,
        t_mid_gaia_btjd=t_mid_gaia,
        delta_t_gaia_d=delta_t_gaia,
        d_eff_d=d_eff,
        sigma_t_mid_eff_d=sigma_t_mid_weighted,
        sigma_p_drift_d=sigma_p_drift_weighted,
        n_eff_2d=n_eff_weighted,
        regime=regime,
        gaia_phase_lost=False,
    )
