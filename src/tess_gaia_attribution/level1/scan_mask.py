"""Seleccion de epocas Gaia DR4 banda G, mascara geometrica AF y auditoria armonica (Seccion 4.1).

Reglas estrictas (Decisiones 002, 004 y 008):
1. Prohibido descartar epocas por `rejected_by_variability` (solo `rejected_by_photometry` o `sigma <= 0`).
2. Diferenciacion por clase de ventana AF de la estrella objetivo `k` (Tabla 6.1):
   - `G_k <= 13.0` (`2D_G_le_13`): `Delta_AL < 1.15"`, `Delta_AC < 1.50"`, umbral duro `1.15"`.
   - `G_k > 13.0` (`1D_G_gt_13`): `Delta_AL < 0.80"`, `Delta_AC < 1.50"`, umbral duro `0.80"`.
3. Sobre epocas supervivientes con vecina a `< 2.5"`, si `|r_scan| > 0.35` y `p < 0.01` contra
   `cos(2*(psi_i - PA_{jk}))`, activar `scan_angle_contaminated = True`.
4. Si alguna vecina relevante tiene `theta_{jk} < gaia_min_sep_eff` o `N_clean < 10`, activar
   `unresolved_gaia_pair = True`.
"""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np
from scipy.stats import pearsonr

from ..config import C1Constants
from ..types import GaiaEpochSeries, GaiaNeighbor, ScanMaskResult
from .time_scale import resolve_series_btjd


def resolve_af_window_thresholds(
    g_mag_star: float,
    constants: C1Constants = C1Constants(),
) -> tuple[str, float, float, float]:
    """Resuelve `(window_class, al_mask_arcsec, ac_mask_arcsec, gaia_min_sep_arcsec)` segun `G_k`."""
    if not np.isfinite(g_mag_star):
        raise ValueError("g_mag_star debe ser finito.")
    if float(g_mag_star) <= constants.window_class_g_mag_boundary:
        return (
            "2D_G_le_13",
            float(constants.al_mask_2d_arcsec),
            float(constants.ac_mask_arcsec),
            float(constants.gaia_min_sep_2d_arcsec),
        )
    return (
        "1D_G_gt_13",
        float(constants.al_mask_arcsec),
        float(constants.ac_mask_arcsec),
        float(constants.gaia_min_sep_arcsec),
    )


def compute_geometric_scan_mask(
    time_d: np.ndarray,
    sigma_e_s: np.ndarray,
    scan_angle_rad: np.ndarray,
    rejected_by_photometry: np.ndarray,
    g_mag_star: float,
    neighbors: Sequence[GaiaNeighbor] = (),
    *,
    extra_valid_mask: np.ndarray | None = None,
    constants: C1Constants = C1Constants(),
) -> ScanMaskResult:
    """Evalua la mascara geometrica AF diferenciada por `window_class` y `N_clean < 10` SIN flujos.

    Esta funcion es reutilizada directamente por la Pre-prueba S0 (Seccion 7.2) para garantizar
    que el filtrado geometrico nunca inspeccione flujos `f_{k,i}`.
    """
    t_arr = np.asarray(time_d, dtype=np.float64)
    sig_arr = np.asarray(sigma_e_s, dtype=np.float64)
    psi_arr = np.asarray(scan_angle_rad, dtype=np.float64)
    rej_phot = np.asarray(rejected_by_photometry, dtype=bool)

    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("time_d debe ser un vector 1D no vacio.")
    n_total = t_arr.size
    if (
        sig_arr.shape != (n_total,)
        or psi_arr.shape != (n_total,)
        or rej_phot.shape != (n_total,)
    ):
        raise ValueError(
            "sigma_e_s, scan_angle_rad y rejected_by_photometry deben tener forma (N_ep,)."
        )
    window_class, al_mask_eff, ac_mask_eff, gaia_min_sep_eff = resolve_af_window_thresholds(
        g_mag_star, constants
    )

    valid_phot = (
        (~rej_phot)
        & np.isfinite(t_arr)
        & np.isfinite(sig_arr)
        & (sig_arr > 0.0)
        & np.isfinite(psi_arr)
    )
    if extra_valid_mask is not None:
        ev = np.asarray(extra_valid_mask, dtype=bool)
        if ev.shape != (n_total,):
            raise ValueError("extra_valid_mask debe tener forma (N_ep,).")
        valid_phot = valid_phot & ev

    # Vecinas relevantes dentro del radio de contaminacion AF (< 2.5" y G_j <= G_k + 3.0 mag)
    relevant_neighbors = [
        nb
        for nb in neighbors
        if (nb.sep_arcsec < constants.scan_mask_max_sep_arcsec)
        and (nb.g_mag <= g_mag_star + constants.scan_mask_neighbor_delta_g_max)
    ]

    af_keep = np.ones(n_total, dtype=bool)
    for nb in relevant_neighbors:
        dpsi = psi_arr - nb.pa_rad
        delta_al = nb.sep_arcsec * np.abs(np.cos(dpsi))
        delta_ac = nb.sep_arcsec * np.abs(np.sin(dpsi))
        masked_by_nb = (delta_al < al_mask_eff) & (delta_ac < ac_mask_eff)
        af_keep = af_keep & (~masked_by_nb)

    clean_mask = valid_phot & af_keep
    n_valid = int(np.sum(valid_phot))
    n_clean = int(np.sum(clean_mask))

    if relevant_neighbors:
        min_rel_sep = float(min(nb.sep_arcsec for nb in relevant_neighbors))
    else:
        min_rel_sep = float("inf")

    unresolved_nb_ids = tuple(
        nb.neighbor_id
        for nb in relevant_neighbors
        if nb.sep_arcsec < gaia_min_sep_eff
    )
    relevant_nb_ids = tuple(nb.neighbor_id for nb in relevant_neighbors)
    unresolved_pair = bool(
        (len(unresolved_nb_ids) > 0) or (n_clean < constants.min_clean_epochs)
    )

    return ScanMaskResult(
        valid_photometry_mask=valid_phot,
        af_window_keep_mask=af_keep,
        clean_mask=clean_mask,
        n_total=n_total,
        n_valid_photometry=n_valid,
        n_clean=n_clean,
        min_relevant_sep_arcsec=min_rel_sep,
        unresolved_gaia_pair=unresolved_pair,
        unresolved_neighbor_ids=unresolved_nb_ids,
        relevant_neighbor_ids=relevant_nb_ids,
        scan_angle_contaminated=False,
        max_abs_r_scan=0.0,
        min_harmonic_p_value=1.0,
        window_class=window_class,
        gaia_min_sep_applied_arcsec=gaia_min_sep_eff,
    )


def apply_scan_angle_mask(
    series: GaiaEpochSeries,
    g_mag_star: float,
    neighbors: Sequence[GaiaNeighbor] = (),
    *,
    constants: C1Constants = C1Constants(),
) -> ScanMaskResult:
    """Aplica filtrado de banderas, mascara AF y auditoria armonica sobre una `GaiaEpochSeries`.

    IMPORTANTE: `series.rejected_by_variability` NO se utiliza nunca para descartar epocas.
    """
    t_btjd = resolve_series_btjd(series)
    flux_finite = np.isfinite(series.flux)

    geo = compute_geometric_scan_mask(
        time_d=t_btjd,
        sigma_e_s=series.sigma_flux,
        scan_angle_rad=series.scan_angle_rad,
        rejected_by_photometry=series.rejected_by_photometry,
        g_mag_star=g_mag_star,
        neighbors=neighbors,
        extra_valid_mask=flux_finite,
        constants=constants,
    )

    # Auditoria armonica sobre epocas supervivientes si existe alguna vecina a < 2.5"
    # (Seccion 4.1: incluye toda vecina cercana relevante en < 2.5")
    close_neighbors = [
        nb
        for nb in neighbors
        if (nb.sep_arcsec < constants.scan_mask_max_sep_arcsec)
        and (nb.g_mag <= g_mag_star + constants.scan_mask_neighbor_delta_g_max)
    ]

    contaminated = False
    max_abs_r = 0.0
    min_p = 1.0

    if close_neighbors and geo.n_clean >= 4:
        flux_clean = series.flux[geo.clean_mask]
        psi_clean = series.scan_angle_rad[geo.clean_mask]
        flux_span = float(np.ptp(flux_clean))
        if flux_span > 1e-12 * max(1.0, float(np.max(np.abs(flux_clean)))):
            for nb in close_neighbors:
                harmonic_basis = np.cos(2.0 * (psi_clean - nb.pa_rad))
                if float(np.ptp(harmonic_basis)) <= 1e-12:
                    continue
                res = pearsonr(flux_clean, harmonic_basis)
                r_val = float(res.statistic)
                p_val = float(res.pvalue)
                if not (np.isfinite(r_val) and np.isfinite(p_val)):
                    continue
                abs_r = abs(r_val)
                if abs_r > max_abs_r:
                    max_abs_r = abs_r
                if p_val < min_p:
                    min_p = p_val
                if (
                    abs_r > constants.harmonic_r_threshold
                    and p_val < constants.harmonic_p_threshold
                ):
                    contaminated = True

    return ScanMaskResult(
        valid_photometry_mask=geo.valid_photometry_mask,
        af_window_keep_mask=geo.af_window_keep_mask,
        clean_mask=geo.clean_mask,
        n_total=geo.n_total,
        n_valid_photometry=geo.n_valid_photometry,
        n_clean=geo.n_clean,
        min_relevant_sep_arcsec=geo.min_relevant_sep_arcsec,
        unresolved_gaia_pair=geo.unresolved_gaia_pair,
        unresolved_neighbor_ids=geo.unresolved_neighbor_ids,
        relevant_neighbor_ids=geo.relevant_neighbor_ids,
        scan_angle_contaminated=contaminated,
        max_abs_r_scan=max_abs_r,
        min_harmonic_p_value=min_p,
        window_class=geo.window_class,
        gaia_min_sep_applied_arcsec=geo.gaia_min_sep_applied_arcsec,
    )
