"""Constantes congeladas [VERIFICADO] y contenedores de calibracion [VACIO / PENDIENTE].

Referencia: Especificacion_C1_Modelo_Base (Compuerta C1) y Decisiones 002 y 004.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class C1Constants:
    """Umbrales fisicos y reglas congeladas antes de S_cal [VERIFICADO]."""

    # Restriccion BP/RP (Decision 002 / Secciones 3.2 y 4.1)
    bprp_min_sep_arcsec: float = 3.5
    c_star_excess_sigma_max: float = 3.0

    # Techo fisico de flujo sin BP/RP (Seccion 3.2)
    delta_gt_m8v_mag: float = 2.2
    delta_gt_av_slope: float = 0.25
    delta_gt_zero_point_margin_mag: float = 0.30
    isolated_tmag_margin_mag: float = 0.15
    k_wing_margin_px: float = 1.5
    alpha_min_sigma_factor: float = 2.0

    # Regimen WCS y cuadratura Gauss-Hermite 2D (Seccion 3.3)
    wcs_linear_sigma_max_px: float = 0.06
    wcs_linear_center_margin_px: float = 0.15
    gh_order_1d: int = 3

    # Identificabilidad en Nivel 0 (Seccion 3.4)
    tess_degenerate_d2_max: float = 4.0

    # Enmascaramiento por angulo de barrido Gaia DR4 banda G (Seccion 4.1 y Tabla 6.1)
    scan_mask_max_sep_arcsec: float = 2.5
    scan_mask_neighbor_delta_g_max: float = 3.0
    window_class_g_mag_boundary: float = 13.0
    al_mask_arcsec: float = 0.80
    al_mask_2d_arcsec: float = 1.15
    ac_mask_arcsec: float = 1.50
    gaia_min_sep_arcsec: float = 0.80
    gaia_min_sep_2d_arcsec: float = 1.15
    min_clean_epochs: int = 10
    harmonic_r_threshold: float = 0.35
    harmonic_p_threshold: float = 0.01

    # Prior de profundidad y regimenes de deriva B1/B2/B3 (Secciones 4.2, 4.3, 6.2)
    sigma_ln_delta_isolated: float = 0.25
    gaia_delta_t_baseline_d: float = 2000.0
    gaia_phase_lost_d_eff_factor: float = 10.0
    gaia_phase_lost_max_power: float = 0.05

    # Compuerta de mundo abierto (Seccion 5.1)
    open_world_p_emp_max: float = 0.005
    open_world_delta_ln_l_min: float = 10.0
    high_ruwe_threshold: float = 1.4

    # Pre-prueba S0 (Seccion 7.2 y Enmienda pre-implementacion 2026-12-28)
    s0_min_e_nin: float = 2.0
    s0_ref_depth: float = 0.20
    s0_min_power: float = 0.50
    s0_scope_fraction_floor: float = 0.05
    s0_m_t0_phases: int = 16
    s0_m_phase_grid: int = 50
    s0_phase_hit_s_threshold: float = 0.5
    s0_phase_hit_min_visits: int = 2
    s0_bootstrap_resamples: int = 2000
    s0_cross_shard_buffer_arcsec: float = 3.0
    s0_critical_cell_min_pairs: int = 100


@dataclass(frozen=True)
class Level0Calibration:
    """Parametros empiricos de Nivel 0 a congelar en S_cal [VACIO / PENDIENTE]."""

    sigma_bg: float
    ell_bg_px: float
    sigma_ramp: float
    sigma_wcs_tot: np.ndarray  # shape (2, 2), unidades [px^2]
    c_prf_provider: Callable[[np.ndarray], np.ndarray]  # r_k (2,) -> C_PRF (N_pix, N_pix)
    is_provisional: bool = True


@dataclass(frozen=True)
class Level1NoiseParams:
    """Hiperparametros de ruido de Gaia DR4 banda G a congelar en S_cal [VACIO / PENDIENTE]."""

    p_out: float
    sigma_out: float
    sigma_jit_inst: float
    sigma_act: float
    is_provisional: bool = True


@dataclass(frozen=True)
class RuntimeProfile:
    """Perfil de recursos de computo para ejecucion local o en Google Colab.

    Referencia: Decisiones 005 y 008 (derogacion del veto previo a GPU en Colab).
    Todos los runtimes de Colab (`colab_cpu`, `colab_high_ram`, `colab_gpu`) estan
    autorizados en C1 y compuertas posteriores segun el cuello de botella real:
    - Cargas acotadas por I/O de red (HTTP Range/PyArrow) o codigo NumPy/SciPy
      no se aceleran automaticamente en GPU sin portar kernels a PyTorch, JAX o CuPy.
    - Cualquier kernel portado a GPU (`use_gpu=True`) debe operar obligatoriamente en
      `float64` y superar prueba unitaria de equivalencia CPU vs. GPU (`atol <= 1e-10`
      en log-verosimilitudes; `atol <= 1e-6` en potencia MC con RNG/CRN alineado).
    """

    n_workers: int
    max_ram_mb: int
    chunk_size: int
    use_gpu: bool
    default_data_root: str


RUNTIME_PROFILES: dict[str, RuntimeProfile] = {
    "local_i3_8gb": RuntimeProfile(
        n_workers=2,
        max_ram_mb=1500,
        chunk_size=16,
        use_gpu=False,
        default_data_root=r"G:\Mi unidad\tess-gaia-attribution\datos_pesados",
    ),
    "colab_cpu": RuntimeProfile(
        n_workers=2,
        max_ram_mb=8000,
        chunk_size=64,
        use_gpu=False,
        default_data_root="/content/drive/MyDrive/tess-gaia-attribution/datos_pesados",
    ),
    "colab_high_ram": RuntimeProfile(
        n_workers=8,
        max_ram_mb=32000,
        chunk_size=256,
        use_gpu=False,
        default_data_root="/content/drive/MyDrive/tess-gaia-attribution/datos_pesados",
    ),
    "colab_gpu": RuntimeProfile(
        n_workers=4,
        max_ram_mb=16000,
        chunk_size=256,
        use_gpu=True,
        default_data_root="/content/drive/MyDrive/tess-gaia-attribution/datos_pesados",
    ),
}
