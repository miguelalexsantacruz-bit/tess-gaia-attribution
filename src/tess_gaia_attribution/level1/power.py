"""Poder esperado de deteccion y refutacion en Nivel 1 SIN inspeccionar flujos (Seccion 4.4).

Evalua exclusivamente sobre `{t_{k,i}, sigma_{k,i}}`:
1. `E_phi[N_{in,limpias}]`
2. `SNR_{G,k}(phi; delta_{G,k})` exacta con linea base constante marginalizada
3. `N_eff` 2D
4. Monte Carlo (`n_mc = 200`) vectorizado con Common Random Numbers (CRN, semilla fija) para
   `Pi_det = P_{H_k}(ln BF_{1,k} > 3)` y `Pi_ref = P_{H_0}(ln BF_{1,k} < -3)`.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from ..config import C1Constants, Level1NoiseParams
from ..types import EphemerisGrid, Level1PowerResult, ScanMaskResult
from .likelihood import _LOG_2PI, _build_half_normal_quadrature
from .templates import EclipseTemplate

_LN_BF_DET_THRESHOLD: float = 3.0
_LN_BF_REF_THRESHOLD: float = -3.0
_MIN_POWER_FLOOR: float = 0.10
_MIN_REFUTE_POWER: float = 0.80


def compute_exact_snr_g(
    s_matrix: np.ndarray,
    sigma_clean_e_s: np.ndarray,
    f0_ref_e_s: float,
    delta_g: float,
    sigma_jit_inst: float,
) -> np.ndarray:
    """Evalua `SNR_{G,k}(phi_g; delta_G)` exacta con linea base constante marginalizada (Ec. 4.4.2).

    `SNR = delta_G * sqrt( (sum_i w_i s_i^2) * [1 - (sum_i w_i s_i)^2 / ((sum_i w_i)(sum_i w_i s_i^2))] )`,
    con `w_i = sigma_{y,k,i}^{-2}` y `sigma_{y,k,i}^2 = (sigma_{k,i}/f_{0,ref})^2 + sigma_{jit,inst}^2`.
    """
    s_mat = np.atleast_2d(np.asarray(s_matrix, dtype=np.float64))
    sig_y_sq = ((sigma_clean_e_s / f0_ref_e_s) ** 2) + (sigma_jit_inst ** 2)
    w_i = 1.0 / np.maximum(sig_y_sq, 1e-30)  # (N_clean,)
    sum_w = float(np.sum(w_i))
    if sum_w <= 0.0:
        return np.zeros(s_mat.shape[0], dtype=np.float64)

    sum_ws = s_mat @ w_i  # (N_grid,)
    sum_ws2 = (s_mat * s_mat) @ w_i  # (N_grid,)

    out = np.zeros(s_mat.shape[0], dtype=np.float64)
    pos = sum_ws2 > 0.0
    if np.any(pos):
        proj_factor = np.maximum(
            0.0,
            1.0 - (sum_ws[pos] * sum_ws[pos]) / (sum_w * sum_ws2[pos]),
        )
        out[pos] = float(delta_g) * np.sqrt(sum_ws2[pos] * proj_factor)
    return out


def _batch_mc_ln_bf_fixed_depth(
    flux_mc: np.ndarray,
    sigma_clean: np.ndarray,
    f0_ref: float,
    s_mat: np.ndarray,
    eph_weights: np.ndarray,
    delta_g: float,
    noise_params: Level1NoiseParams,
) -> np.ndarray:
    """Evalua en lote `ln BF_{1,k}` para `(M, N_clean)` series sinteticas a profundidad `delta_g`.

    Comparte exactamente los mismos nodos `(f_0, sigma_{jit,astro})` entre `L_{1,var}` y `L_{1,const}`,
    garantizando `ln BF == 0.0` cuando `s_mat == 0` en todo el soporte.
    """
    m_mc, _ = flux_mc.shape
    row_has_transit = np.any(s_mat > 0.0, axis=1)
    if not np.any(row_has_transit) or delta_g <= 0.0:
        return np.zeros(m_mc, dtype=np.float64)

    # Cuadratura compartida sobre f_0 centrada en f0_ref cubriendo caidas de flujo y ruido
    var_ref = (sigma_clean ** 2) + ((f0_ref * noise_params.sigma_jit_inst) ** 2)
    sig_f0 = float((np.sum(1.0 / np.maximum(var_ref, 1e-30))) ** (-0.5))
    du = max(5e-4, sig_f0 / f0_ref)
    half_u = max(0.35, 8.0 * du, -np.log(max(0.25, 1.0 - 0.8 * delta_g)))

    xi_c, wi_c = leggauss(5)
    xi_w, wi_w = leggauss(4)
    core_half = min(half_u, 6.0 * du)
    breaks = sorted({-half_u, -core_half, core_half, half_u})
    u_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        if b - a <= 1e-12:
            continue
        is_core = abs(0.5 * (a + b)) < 0.5 * core_half
        xx, ww = (xi_c, wi_c) if is_core else (xi_w, wi_w)
        u_parts.append(0.5 * (a + b) + 0.5 * (b - a) * xx)
        w_parts.append(0.5 * (b - a) * ww)

    u_f0 = np.concatenate(u_parts)
    w_f0 = np.concatenate(w_parts)
    w_f0 = w_f0 / float(np.sum(w_f0))
    f0_nodes = f0_ref * np.exp(u_f0)

    jit_nodes, jit_weights = _build_half_normal_quadrature(noise_params.sigma_act, n_nodes=3)

    ff0, jja = np.meshgrid(f0_nodes, jit_nodes, indexing="ij")
    f0_vec = ff0.ravel()  # (K,)
    jit_sq_vec = (noise_params.sigma_jit_inst ** 2) + (jja.ravel() ** 2)  # (K,)
    w_nuis = (w_f0[:, None] * jit_weights[None, :]).ravel()
    log_w_nuis = np.log(w_nuis / float(np.sum(w_nuis)))
    k_nuis = f0_vec.size

    # Varianza (K, N_clean) y log(var_ke)
    var_ke = (sigma_clean[None, :] ** 2) + ((f0_vec[:, None] ** 2) * jit_sq_vec[:, None])
    log_var_ke = np.log(var_ke)

    # Transponer flux_mc una sola vez a disposicion C-contigua (N_clean, M)
    flux_em = np.ascontiguousarray(flux_mc.T, dtype=np.float64)

    # L_{1,const} para las M realizaciones en disposicion (K, N_clean, M)
    res_const_kem = flux_em[None, :, :] - f0_vec[:, None, None]
    ll_in_const_kem = -0.5 * (
        (res_const_kem * res_const_kem) / var_ke[:, :, None]
        + log_var_ke[:, :, None]
        + _LOG_2PI
    )
    p_out = float(noise_params.p_out)
    if p_out > 0.0:
        log_1m_p_out = float(np.log(1.0 - p_out))
        log_p_out = float(np.log(p_out))
        var_out_k = np.maximum((f0_vec * float(noise_params.sigma_out)) ** 2, 1e-30)
        log_var_out_k = np.log(var_out_k)
        ll_out_kem = -0.5 * (
            (res_const_kem * res_const_kem) / var_out_k[:, None, None]
            + log_var_out_k[:, None, None]
            + _LOG_2PI
        )
        log_p_out_plus_ll_out_kem: np.ndarray | None = log_p_out + ll_out_kem
        ll_const_kem = np.logaddexp(
            log_1m_p_out + ll_in_const_kem,
            log_p_out_plus_ll_out_kem,
        )
    else:
        log_1m_p_out = 0.0
        log_p_out_plus_ll_out_kem = None
        ll_const_kem = ll_in_const_kem

    ll_const_mk = np.ascontiguousarray(np.sum(ll_const_kem, axis=1).T)  # (M, K)
    ln_l1_const_m = logsumexp(ll_const_mk + log_w_nuis[None, :], axis=1)  # (M,)

    hit_rows = np.where(row_has_transit)[0]
    s_hit = s_mat[hit_rows]  # (G_hit, N_clean)
    local_g, col_e = np.nonzero(s_hit > 0.0)
    s_nz = s_hit[local_g, col_e]  # (N_nz,)
    g_hit_count = hit_rows.size

    # Deduplicar exactamente pares (col_e, s_nz) presentes en s_hit > 0.0
    pair_dtype = np.dtype([("col_e", np.int64), ("s_nz", np.float64)])
    pairs_nz = np.empty(s_nz.size, dtype=pair_dtype)
    pairs_nz["col_e"] = col_e
    pairs_nz["s_nz"] = s_nz
    uniq_pairs, inv_uniq_raw = np.unique(pairs_nz, return_inverse=True)
    inv_uniq = np.asarray(inv_uniq_raw, dtype=np.int64).ravel()
    uniq_col_e = uniq_pairs["col_e"]  # (N_uniq,)
    uniq_s = uniq_pairs["s_nz"]  # (N_uniq,)
    n_uniq = uniq_s.size

    inc_mat_t = csr_matrix(
        (np.ones(inv_uniq.size, dtype=np.float64), (local_g, inv_uniq)),
        shape=(g_hit_count, n_uniq),
    )

    log_w_hit = np.log(eph_weights[hit_rows])  # (G_hit,)
    w_empty = float(np.sum(eph_weights[~row_has_transit]))

    # Mantener eje M contiguo en segunda dimension (N_uniq, M) para multiplicacion CSR directa
    flux_um = np.ascontiguousarray(flux_em[uniq_col_e])  # (N_uniq, M)
    ll_hit_mk = np.empty((m_mc, k_nuis), dtype=np.float64)

    for k_idx in range(k_nuis):
        f0_k = float(f0_vec[k_idx])
        mu_u = f0_k * (1.0 - float(delta_g) * uniq_s)  # (N_uniq,)
        var_u = var_ke[k_idx, uniq_col_e]  # (N_uniq,)
        log_var_u = log_var_ke[k_idx, uniq_col_e]  # (N_uniq,)
        res_in_um = flux_um - mu_u[:, None]
        ll_in_um = -0.5 * (
            (res_in_um * res_in_um) / var_u[:, None]
            + log_var_u[:, None]
            + _LOG_2PI
        )
        if log_p_out_plus_ll_out_kem is not None:
            ll_var_um = np.logaddexp(
                log_1m_p_out + ll_in_um,
                log_p_out_plus_ll_out_kem[k_idx, uniq_col_e],
            )
        else:
            ll_var_um = ll_in_um

        ll_const_um = ll_const_kem[k_idx, uniq_col_e]  # (N_uniq, M)
        diff_um = np.ascontiguousarray(ll_var_um - ll_const_um)
        delta_ll_gm = inc_mat_t.dot(diff_um)  # (G_hit, M) en C++
        weighted_gm = delta_ll_gm + log_w_hit[:, None]
        max_m = np.max(weighted_gm, axis=0)  # (M,)
        lse_delta_m = max_m + np.log(np.sum(np.exp(weighted_gm - max_m[None, :]), axis=0))
        ll_hit_mk[:, k_idx] = ll_const_mk[:, k_idx] + lse_delta_m

    if w_empty > 0.0:
        ll_tot_mk = np.logaddexp(np.log(w_empty) + ll_const_mk, ll_hit_mk)
    else:
        ll_tot_mk = ll_hit_mk

    ln_l1_var_m = logsumexp(ll_tot_mk + log_w_nuis[None, :], axis=1)
    return ln_l1_var_m - ln_l1_const_m


def compute_level1_power(
    t_clean_btjd: np.ndarray,
    sigma_clean_e_s: np.ndarray,
    f0_ref_e_s: float,
    ephemeris_grid: EphemerisGrid,
    template: EclipseTemplate,
    delta_g: float,
    noise_params: Level1NoiseParams,
    *,
    scan_mask: ScanMaskResult | None = None,
    n_mc: int = 200,
    seed: int = 20260404,
    compute_refutation: bool = True,
    constants: C1Constants = C1Constants(),
) -> Level1PowerResult:
    """Evalua el poder esperado de deteccion y refutacion en Nivel 1 SIN recibir flujos (Ec. 4.4)."""
    t_arr = np.asarray(t_clean_btjd, dtype=np.float64)
    sig_arr = np.asarray(sigma_clean_e_s, dtype=np.float64)
    if t_arr.ndim != 1 or sig_arr.shape != t_arr.shape:
        raise ValueError("t_clean_btjd y sigma_clean_e_s deben ser vectores 1D de igual forma.")
    if not np.isfinite(f0_ref_e_s) or f0_ref_e_s <= 0.0:
        raise ValueError("f0_ref_e_s debe ser finito y > 0.")
    if not np.isfinite(delta_g) or not (0.0 < delta_g <= 1.0):
        raise ValueError("delta_g debe pertenecer a (0, 1].")
    if n_mc < 1:
        raise ValueError("n_mc debe ser >= 1.")

    mask_blocked = bool(
        scan_mask is not None
        and (scan_mask.unresolved_gaia_pair or scan_mask.scan_angle_contaminated)
    )
    if t_arr.size == 0 or mask_blocked or ephemeris_grid.gaia_phase_lost:
        return Level1PowerResult(
            e_n_in_clean=0.0,
            snr_g_median=0.0,
            snr_g_mean=0.0,
            n_eff=float(ephemeris_grid.n_eff_2d),
            pi_det=0.0,
            pi_ref=0.0,
            delta_g_ref=float(delta_g),
            lacks_power=True,
            can_refute=False,
            gaia_phase_lost=bool(ephemeris_grid.gaia_phase_lost),
        )

    s_mat = np.atleast_2d(
        template.evaluate(
            t_arr,
            ephemeris_grid.t_mid_nodes_btjd,
            ephemeris_grid.period_nodes_d,
        )
    )  # (N_grid, N_clean)

    w_phi = ephemeris_grid.weights
    n_in_by_phi = np.sum(s_mat * s_mat, axis=1)
    e_n_in = float(np.dot(w_phi, n_in_by_phi))

    snr_by_phi = compute_exact_snr_g(
        s_matrix=s_mat,
        sigma_clean_e_s=sig_arr,
        f0_ref_e_s=f0_ref_e_s,
        delta_g=delta_g,
        sigma_jit_inst=noise_params.sigma_jit_inst,
    )
    snr_mean = float(np.dot(w_phi, snr_by_phi))
    order_snr = np.argsort(snr_by_phi)
    cdf_snr = np.cumsum(w_phi[order_snr])
    med_idx = int(np.searchsorted(cdf_snr, 0.5))
    snr_median = float(snr_by_phi[order_snr[min(med_idx, snr_by_phi.size - 1)]])

    # Caso borde A: cero visitas en transito en todo el soporte -> Pi_det = Pi_ref = 0 exacto
    if not np.any(s_mat > 0.0):
        phase_lost = bool(
            ephemeris_grid.gaia_phase_lost
            or (delta_g >= 1.0 - 1e-12 and 0.0 < constants.gaia_phase_lost_max_power)
        )
        return Level1PowerResult(
            e_n_in_clean=0.0,
            snr_g_median=0.0,
            snr_g_mean=0.0,
            n_eff=float(ephemeris_grid.n_eff_2d),
            pi_det=0.0,
            pi_ref=0.0,
            delta_g_ref=float(delta_g),
            lacks_power=True,
            can_refute=False,
            gaia_phase_lost=phase_lost,
        )

    # Monte Carlo con Common Random Numbers (CRN) 2D desacoplados en (modo, T_mid, P)
    rng = np.random.default_rng(seed)
    n_clean = t_arr.size
    u_mode = rng.random(n_mc)
    u_t = rng.random(n_mc)
    u_p = rng.random(n_mc)
    z_inlier = rng.standard_normal((n_mc, n_clean))
    u_outlier = rng.random((n_mc, n_clean))
    z_outlier = rng.standard_normal((n_mc, n_clean))
    z_jit_astro = np.abs(rng.standard_normal(n_mc)) * noise_params.sigma_act

    jit_tot_mc = np.sqrt((noise_params.sigma_jit_inst ** 2) + (z_jit_astro ** 2))
    sd_in_mc = np.sqrt((sig_arr[None, :] ** 2) + ((f0_ref_e_s * jit_tot_mc[:, None]) ** 2))
    is_out_mc = u_outlier < noise_params.p_out

    noise_in = sd_in_mc * z_inlier
    noise_out = (f0_ref_e_s * noise_params.sigma_out) * z_outlier
    noise_mc = np.where(is_out_mc, noise_out, noise_in)

    # Bajo H_k: muestreo jerarquico CRN alineado con la factorizacion p(P) * p(T_mid | P)
    # (modo con u_mode -> P marginal con u_p -> T_mid | P con u_t)
    phi_draw_idx = np.zeros(n_mc, dtype=np.int64)
    uniq_modes = np.unique(ephemeris_grid.mode_indices)
    mode_masses = np.array(
        [float(np.sum(w_phi[ephemeris_grid.mode_indices == m])) for m in uniq_modes],
        dtype=np.float64,
    )
    mode_masses = mode_masses / float(np.sum(mode_masses))
    mode_cdf = np.cumsum(mode_masses)
    mode_cdf[-1] = 1.0
    chosen_mode_pos = np.clip(
        np.searchsorted(mode_cdf, u_mode, side="right"), 0, uniq_modes.size - 1
    )

    for m_pos, m_val in enumerate(uniq_modes):
        mc_sel = np.where(chosen_mode_pos == m_pos)[0]
        if mc_sel.size == 0:
            continue
        g_mode = np.where(ephemeris_grid.mode_indices == m_val)[0]
        t_mode = ephemeris_grid.t_mid_nodes_btjd[g_mode]
        p_mode = ephemeris_grid.period_nodes_d[g_mode]
        w_mode = w_phi[g_mode]
        w_mode = w_mode / float(np.sum(w_mode))

        uniq_p, inv_p = np.unique(p_mode, return_inverse=True)
        wp_marg = np.bincount(inv_p, weights=w_mode)
        wp_marg = wp_marg / float(np.sum(wp_marg))
        cdf_p = np.cumsum(wp_marg)
        cdf_p[-1] = 1.0
        p_choice = np.clip(
            np.searchsorted(cdf_p, u_p[mc_sel], side="right"), 0, uniq_p.size - 1
        )

        for pc in np.unique(p_choice):
            sub_mc = mc_sel[p_choice == pc]
            g_sub = g_mode[inv_p == pc]
            order_t = np.argsort(t_mode[inv_p == pc])
            g_sub_sorted = g_sub[order_t]
            wt_sub = w_phi[g_sub_sorted]
            wt_sub = wt_sub / float(np.sum(wt_sub))
            cdf_t = np.cumsum(wt_sub)
            cdf_t[-1] = 1.0
            t_choice = np.clip(
              np.searchsorted(cdf_t, u_t[sub_mc], side="right"),
              0,
              g_sub_sorted.size - 1,
            )
            phi_draw_idx[sub_mc] = g_sub_sorted[t_choice]

    s_drawn = s_mat[phi_draw_idx]  # (n_mc, n_clean)

    mu_hk_inlier = f0_ref_e_s * (1.0 - float(delta_g) * s_drawn)
    flux_hk = np.where(is_out_mc, f0_ref_e_s + noise_out, mu_hk_inlier + noise_in)

    ln_bf_hk = _batch_mc_ln_bf_fixed_depth(
        flux_mc=flux_hk,
        sigma_clean=sig_arr,
        f0_ref=f0_ref_e_s,
        s_mat=s_mat,
        eph_weights=w_phi,
        delta_g=delta_g,
        noise_params=noise_params,
    )
    pi_det = float(np.mean(ln_bf_hk > _LN_BF_DET_THRESHOLD))

    if compute_refutation:
        flux_h0 = f0_ref_e_s + noise_mc
        ln_bf_h0 = _batch_mc_ln_bf_fixed_depth(
            flux_mc=flux_h0,
            sigma_clean=sig_arr,
            f0_ref=f0_ref_e_s,
            s_mat=s_mat,
            eph_weights=w_phi,
            delta_g=delta_g,
            noise_params=noise_params,
        )
        pi_ref = float(np.mean(ln_bf_h0 < _LN_BF_REF_THRESHOLD))
    else:
        pi_ref = 0.0

    phase_lost = bool(
        ephemeris_grid.gaia_phase_lost
        or (
            delta_g >= 1.0 - 1e-12
            and pi_det < constants.gaia_phase_lost_max_power
        )
    )
    if phase_lost and not ephemeris_grid.gaia_phase_lost:
        # Si Pi_det(delta_G = 1) < 0.05 activa B3, Nivel 1 queda neutralizado
        pi_det = 0.0
        pi_ref = 0.0

    return Level1PowerResult(
        e_n_in_clean=e_n_in,
        snr_g_median=snr_median,
        snr_g_mean=snr_mean,
        n_eff=float(ephemeris_grid.n_eff_2d),
        pi_det=pi_det,
        pi_ref=pi_ref,
        delta_g_ref=float(delta_g),
        lacks_power=bool(pi_det < _MIN_POWER_FLOOR),
        can_refute=bool(
            compute_refutation
            and pi_ref >= _MIN_REFUTE_POWER
            and e_n_in >= constants.s0_min_e_nin
        ),
        gaia_phase_lost=phase_lost,
    )
