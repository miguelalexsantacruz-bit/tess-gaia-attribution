"""Estimador lineal optimo de imagen diferencial y varianza fotonica (Seccion 3.1).

Implementa la proyeccion ortogonal ponderada por varianza inversa `w_p(t) = sigma_{cad,p}(t)^{-2}`
sobre el subespacio local de linea base `[1, t - t_m]` alrededor de cada ventana de
transito `W_m`, filtrando estrictamente cadencias con `QUALITY == 0`.
"""

from __future__ import annotations

import numpy as np

from ..types import DifferentialImage


def build_box_transit_profile(
    time_btjd: np.ndarray,
    t0_btjd: float,
    period_d: float,
    duration_d: float,
) -> np.ndarray:
    """Construye el perfil temporal de caja `s(t; theta_eph) in {0.0, 1.0}` (Seccion 3.1).

    Parameters
    ----------
    time_btjd : np.ndarray, shape (N_cad,)
        Tiempos de cadencia en [`d BTJD`].
    t0_btjd : float
        Epoca central de referencia `T_0` [`d BTJD`].
    period_d : float
        Periodo orbital `P > 0` [`d`].
    duration_d : float
        Duracion total del transito `D > 0` [`d`].

    Returns
    -------
    s : np.ndarray, shape (N_cad,)
        Mascara `1.0` dentro de `|t - (T_0 + m*P)| <= D/2` y `0.0` fuera.
    """
    t_arr = np.asarray(time_btjd, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("time_btjd debe ser un vector 1D no vacio.")
    if not np.isfinite(t0_btjd):
        raise ValueError("t0_btjd debe ser finito.")
    if not np.isfinite(period_d) or period_d <= 0.0:
        raise ValueError("period_d debe ser finito y > 0.")
    if not np.isfinite(duration_d) or duration_d <= 0.0 or duration_d >= period_d:
        raise ValueError("duration_d debe cumplir 0 < duration_d < period_d.")

    m_nearest = np.floor((t_arr - t0_btjd) / period_d + 0.5)
    dt = t_arr - (t0_btjd + m_nearest * period_d)
    return np.where(np.abs(dt) <= 0.5 * duration_d, 1.0, 0.0)


def compute_differential_image(
    time_btjd: np.ndarray,
    flux_e_s: np.ndarray,
    sigma_cad_e_s: np.ndarray,
    quality: np.ndarray,
    pixel_coords: np.ndarray,
    t0_btjd: float,
    period_d: float,
    duration_d: float,
    *,
    s_profile: np.ndarray | None = None,
    flank_durations: float = 2.0,
    include_linear_trend: bool = True,
    epoch_btjd: float | None = None,
) -> DifferentialImage:
    """Calcula la imagen diferencial `d` y su varianza diagonal `var_phot` (Ec. 3.1).

    Para cada ventana local `W_m` centrada en `t_m = T_0 + m*P`, modela
    `F_p(t) = c_{p,m} + b_{p,m}*(t - t_m) - Delta f_p * s(t) + eps_p(t)`
    y elimina `(c_{p,m}, b_{p,m})` mediante proyeccion ortogonal ponderada por
    `W_{p,m}^{1/2} = diag(sigma_{cad,p}(t)^{-1})`.

    Parameters
    ----------
    time_btjd : np.ndarray, shape (N_cad,)
        Tiempos de cadencia en [`d BTJD`].
    flux_e_s : np.ndarray, shape (N_cad, N_pix)
        Flujo calibrado del recorte FFI por cadencia y pixel [`e- s-1`].
    sigma_cad_e_s : np.ndarray, shape (N_cad, N_pix) o compatible por broadcast
        Incertidumbre 1-sigma por cadencia y pixel [`e- s-1`].
    quality : np.ndarray, shape (N_cad,)
        Banderas de calidad de TESS; se retienen exclusivamente `quality == 0`.
    pixel_coords : np.ndarray, shape (N_pix, 2)
        Coordenadas de centros de pixel `(u_p, v_p) in Omega` [`px`].
    t0_btjd : float
        Tiempo central de transito `T_0` [`d BTJD`].
    period_d : float
        Periodo orbital `P > 0` [`d`].
    duration_d : float
        Duracion del eclipse `D > 0` [`d`].
    s_profile : np.ndarray | None, shape (N_cad,)
        Perfil temporal normalizado `s(t) in [0, 1]`. Si es `None`, usa perfil de caja.
    flank_durations : float
        Semiancho de los flancos fuera de transito a cada lado en unidades de `D` (~1-3 D).
    include_linear_trend : bool
        Si es `True` (defecto de Ec. 3.1), proyecta sobre `[1, t - t_m]`. Si es `False`,
        proyecta unicamente sobre linea base constante `[1]`.
    epoch_btjd : float | None
        Epoca media opcional del sector `t_sec` [`d BTJD`].

    Returns
    -------
    DifferentialImage
        Estructura con `d` [`e- s-1`] y `var_phot` [`(e- s-1)^2`].
    """
    t_arr = np.asarray(time_btjd, dtype=np.float64)
    f_arr = np.asarray(flux_e_s, dtype=np.float64)
    q_arr = np.asarray(quality)
    coords_arr = np.asarray(pixel_coords, dtype=np.float64)

    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("time_btjd debe ser un vector 1D no vacio.")
    n_cad = t_arr.size
    if f_arr.ndim != 2 or f_arr.shape[0] != n_cad:
        raise ValueError("flux_e_s debe tener forma (N_cad, N_pix).")
    n_pix = f_arr.shape[1]
    if n_pix == 0:
        raise ValueError("flux_e_s debe contener al menos un pixel.")
    if q_arr.shape != (n_cad,):
        raise ValueError("quality debe tener forma (N_cad,).")
    if coords_arr.shape != (n_pix, 2):
        raise ValueError("pixel_coords debe tener forma (N_pix, 2).")
    if not np.isfinite(flank_durations) or flank_durations <= 0.0:
        raise ValueError("flank_durations debe ser finito y > 0.")
    if not np.isfinite(period_d) or period_d <= 0.0:
        raise ValueError("period_d debe ser finito y > 0.")
    if not np.isfinite(duration_d) or duration_d <= 0.0 or duration_d >= period_d:
        raise ValueError("duration_d debe cumplir 0 < duration_d < period_d.")

    sig_arr = np.broadcast_to(
        np.asarray(sigma_cad_e_s, dtype=np.float64),
        (n_cad, n_pix),
    )

    if s_profile is None:
        s_arr = build_box_transit_profile(t_arr, t0_btjd, period_d, duration_d)
    else:
        s_arr = np.asarray(s_profile, dtype=np.float64)
        if s_arr.shape != (n_cad,):
            raise ValueError("s_profile debe tener forma (N_cad,).")
        if not np.all(np.isfinite(s_arr)) or np.any(s_arr < 0.0) or np.any(s_arr > 1.0):
            raise ValueError("s_profile debe ser finito y pertenecer a [0, 1].")

    valid_cad = q_arr == 0
    if not np.any(valid_cad):
        raise ValueError("No existen cadencias validas con QUALITY == 0.")

    t_valid = t_arr[valid_cad]
    f_valid = f_arr[valid_cad]
    sig_valid = sig_arr[valid_cad]
    s_valid = s_arr[valid_cad]

    if not (
        np.all(np.isfinite(t_valid))
        and np.all(np.isfinite(f_valid))
        and np.all(np.isfinite(sig_valid))
    ):
        raise ValueError("Las cadencias con QUALITY == 0 contienen valores no finitos.")
    if np.any(sig_valid <= 0.0):
        raise ValueError("sigma_cad_e_s debe ser > 0 en todas las cadencias con QUALITY == 0.")

    # Asignacion disjunta de cada cadencia valida a su transito mas cercano m
    m_idx = np.floor((t_valid - t0_btjd) / period_d + 0.5).astype(np.int64)
    dt_nearest = t_valid - (t0_btjd + m_idx * period_d)
    half_window_d = min((0.5 + flank_durations) * duration_d, 0.5 * period_d)
    in_any_window = np.abs(dt_nearest) <= half_window_d

    if not np.any(in_any_window):
        raise ValueError("Ninguna cadencia con QUALITY == 0 cae dentro de las ventanas W_m.")

    t_win_all = t_valid[in_any_window]
    f_win_all = f_valid[in_any_window]
    sig_win_all = sig_valid[in_any_window]
    s_win_all = s_valid[in_any_window]
    m_win_all = m_idx[in_any_window]

    n_base_cols = 2 if include_linear_trend else 1
    info_sum = np.zeros(n_pix, dtype=np.float64)
    num_sum = np.zeros(n_pix, dtype=np.float64)
    n_valid_used = 0
    n_windows_used = 0

    for m in np.unique(m_win_all):
        mask_m = m_win_all == m
        n_m = int(np.sum(mask_m))
        if n_m <= n_base_cols:
            continue

        s_m = s_win_all[mask_m]
        # La ventana debe contener senal en transito y variacion respecto a fuera de transito
        if np.all(s_m == 0.0) or np.ptp(s_m) == 0.0:
            continue

        t_m_center = t0_btjd + float(m) * period_d
        dt_m = (t_win_all[mask_m] - t_m_center) / duration_d
        if include_linear_trend:
            x_base = np.column_stack((np.ones(n_m, dtype=np.float64), dt_m))
        else:
            x_base = np.ones((n_m, 1), dtype=np.float64)

        f_m = f_win_all[mask_m]
        w_half_m = 1.0 / sig_win_all[mask_m]

        window_contributed = False
        for p in range(n_pix):
            wh = w_half_m[:, p]
            xw = wh[:, None] * x_base
            q_mat, r_mat = np.linalg.qr(xw, mode="reduced")
            diag_r = np.abs(np.diag(r_mat))
            if diag_r.size < n_base_cols or np.min(diag_r) <= 1e-12 * max(float(np.max(diag_r)), 1.0):
                continue

            sw = wh * s_m
            fw = wh * f_m[:, p]
            s_perp = sw - q_mat @ (q_mat.T @ sw)
            info_pm = float(np.dot(s_perp, s_perp))
            sw_norm2 = float(np.dot(sw, sw))
            if info_pm <= 1e-14 * sw_norm2:
                continue

            f_perp = fw - q_mat @ (q_mat.T @ fw)
            info_sum[p] += info_pm
            num_sum[p] += -float(np.dot(s_perp, f_perp))
            window_contributed = True

        if window_contributed:
            n_windows_used += 1
            n_valid_used += n_m

    if n_windows_used == 0 or np.any(info_sum <= 0.0):
        raise ValueError(
            "Informacion de Fisher nula en al menos un pixel tras proyectar la linea base."
        )

    var_phot = 1.0 / info_sum
    d_est = var_phot * num_sum

    return DifferentialImage(
        d=d_est,
        var_phot=var_phot,
        pixel_coords=coords_arr,
        n_valid_cadences=n_valid_used,
        n_windows_used=n_windows_used,
        epoch_btjd=epoch_btjd,
    )
