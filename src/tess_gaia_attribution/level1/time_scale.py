"""Conversion explicita de escala temporal Gaia TCB -> TDB -> BTJD (Seccion 4.1).

Ecuacion 4.1:
`t_{k,i}^{BTJD} = T_{TCB -> TDB}(t_{k,i}^{Gaia} + 2 455 197.5) - 2 457 000.0` [d].

Utiliza `astropy.time.Time` en aritmetica de doble parte (`jd1`, `jd2`) cuando esta
instalado en el entorno; en caso contrario recurre a la transformacion relativista
analitica IAU 2006 Resolucion B3 (`L_B = 1.550519768e-8`, `TDB_0 = -6.55e-5 s`),
conservando precision sub-microsegundo sin cancelacion catastrofica sobre `2 457 000`.
Incluye asimismo el termino periodico anual de Fairhead & Bretagnon (1990) para
diagnosticos `TT <-> TDB`.
"""

from __future__ import annotations

import importlib.util
import numpy as np

from ..types import GaiaEpochSeries

GAIA_EPOCH_JD_TCB: float = 2_455_197.5
BTJD_OFFSET_JD_TDB: float = 2_457_000.0
GAIA_TO_BTJD_BASE_OFFSET_D: float = GAIA_EPOCH_JD_TCB - BTJD_OFFSET_JD_TDB  # -1802.5 exacto

# Constantes congeladas IAU 2006 Resolucion B3 (definicion exacta de TDB respecto de TCB)
IAU_1977_T0_JD: float = 2_443_144.5003725
IAU_2006_L_B: float = 1.550519768e-8
IAU_2006_TDB_0_S: float = -6.55e-5
SECONDS_PER_DAY: float = 86_400.0
J2000_JD: float = 2_451_545.0

_HAS_ASTROPY: bool = importlib.util.find_spec("astropy") is not None


def fairhead_annual_periodic_s(t_gaia_tcb: float | np.ndarray) -> float | np.ndarray:
    """Termino periodico anual/semianual de Fairhead & Bretagnon (1990) [s] (`TDB - TT`).

    Nota: En la transformacion `TCB -> TDB` (IAU 2006 Res. B3), el termino cuasi-periodico
    heliocentrico ya forma parte de `TCB` y se cancela exactamente frente a `TDB`. Esta
    funcion se expone para verificaciones relativistas cuando se compara contra `TT`.
    """
    is_scalar = np.ndim(t_gaia_tcb) == 0
    t_arr = np.asarray(t_gaia_tcb, dtype=np.float64)
    # Siglos julianos desde J2000.0
    t_cent = ((GAIA_EPOCH_JD_TCB - J2000_JD) + t_arr) / 36_525.0
    # Anomalia media orbital de la Tierra g [rad]
    g_rad = np.deg2rad(357.5277233 + 35_999.05034 * t_cent)
    periodic_s = 0.001657 * np.sin(g_rad) + 0.000022 * np.sin(2.0 * g_rad)
    return float(periodic_s) if is_scalar else periodic_s


def gaia_tcb_to_btjd_analytic(
    t_gaia_tcb: float | np.ndarray,
    *,
    include_tt_periodic: bool = False,
) -> float | np.ndarray:
    """Conversion analitica de alta precision `t_Gaia [d TCB] -> BTJD [d TDB]` (IAU 2006).

    Implementa `TDB = TCB - L_B * (TCB - T_0) + TDB_0` en aritmetica diferencial para
    evitar perdida de digitos significativos al restar `2 457 000.0`. Si la entrada
    proviniese de `TT` en vez de `TCB`, `include_tt_periodic=True` anade el termino
    anual de Fairhead & Bretagnon (`1.657 ms`).
    """
    is_scalar = np.ndim(t_gaia_tcb) == 0
    t_arr = np.asarray(t_gaia_tcb, dtype=np.float64)
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("t_gaia_tcb contiene valores no finitos.")

    dt_from_1977_d = (GAIA_EPOCH_JD_TCB - IAU_1977_T0_JD) + t_arr
    delta_tdb_minus_tcb_d = (
        -IAU_2006_L_B * dt_from_1977_d + (IAU_2006_TDB_0_S / SECONDS_PER_DAY)
    )
    if include_tt_periodic:
        delta_tdb_minus_tcb_d = delta_tdb_minus_tcb_d + (
            np.asarray(fairhead_annual_periodic_s(t_arr), dtype=np.float64)
            / SECONDS_PER_DAY
        )

    btjd = (t_arr + GAIA_TO_BTJD_BASE_OFFSET_D) + delta_tdb_minus_tcb_d
    return float(btjd) if is_scalar else btjd


def gaia_tcb_to_btjd(
    t_gaia_tcb: float | np.ndarray,
    *,
    force_analytic: bool = False,
) -> float | np.ndarray:
    """Convierte epocas Gaia DR4 `t_Gaia` [`d TCB` desde J2010.0] a `BTJD` [`d TDB`] (Ec. 4.1)."""
    is_scalar = np.ndim(t_gaia_tcb) == 0
    t_arr = np.asarray(t_gaia_tcb, dtype=np.float64)
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("t_gaia_tcb contiene valores no finitos.")

    if _HAS_ASTROPY and not force_analytic:
        from astropy.time import Time

        t_obj = Time(
            val=GAIA_EPOCH_JD_TCB,
            val2=t_arr,
            format="jd",
            scale="tcb",
        ).tdb
        btjd = (t_obj.jd1 - BTJD_OFFSET_JD_TDB) + t_obj.jd2
        return float(btjd) if is_scalar else np.asarray(btjd, dtype=np.float64)

    return gaia_tcb_to_btjd_analytic(t_gaia_tcb)


def resolve_series_btjd(series: GaiaEpochSeries) -> np.ndarray:
    """Obtiene el vector `t_btjd` [`d BTJD`] de una `GaiaEpochSeries`."""
    if series.t_btjd is not None:
        return series.t_btjd
    assert series.t_gaia_tcb_d is not None
    return np.asarray(gaia_tcb_to_btjd(series.t_gaia_tcb_d), dtype=np.float64)
