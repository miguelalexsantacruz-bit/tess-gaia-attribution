"""Contratos de datos con unidades explicitas para la Compuerta C1.

Unidades estandarizadas del paquete:
- Flujo / tasa de conteo: `e- s-1`
- Varianza / covarianza de flujo: `(e- s-1)^2`
- Coordenadas espaciales en detector: `px`
- Covarianza astrometrica en detector: `px^2`
- Separacion angular: `arcsec`
- Tiempo baricentrico TESS: `d BTJD`
- Tiempo coordenado baricentrico Gaia: `d TCB`
- Angulos celestes / de barrido: `rad`
- Magnitudes fotometricas: `mag`
- Log-verosimilitudes y entropias: `nats`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal
import numpy as np

# Alias de tipos con metadatos de unidad explicitos
FluxRate = Annotated[float, "e- s-1"]
FluxRateArray = Annotated[np.ndarray, "e- s-1"]
FluxVarArray = Annotated[np.ndarray, "(e- s-1)^2"]
FluxCovArray = Annotated[np.ndarray, "(e- s-1)^2"]
Pixels = Annotated[float, "px"]
PixelCoordArray = Annotated[np.ndarray, "px"]
PixelCovArray = Annotated[np.ndarray, "px^2"]
Arcsec = Annotated[float, "arcsec"]
BTJDDays = Annotated[float, "d BTJD"]
BTJDArray = Annotated[np.ndarray, "d BTJD"]
TCBDays = Annotated[float, "d TCB"]
TCBArray = Annotated[np.ndarray, "d TCB"]
Radians = Annotated[float, "rad"]
RadiansArray = Annotated[np.ndarray, "rad"]
Mag = Annotated[float, "mag"]
Nats = Annotated[float, "nats"]

WCSRegime = Literal["linear", "gauss_hermite"]
DriftRegime = Literal["B1", "B2", "B3"]
DepthPriorKind = Literal["truncated_lognormal", "log_uniform", "excluded"]


@dataclass(frozen=True)
class DifferentialImage:
    """Imagen diferencial optima de Nivel 0 y su varianza fotonica diagonal (Ec. 3.1)."""

    d: FluxRateArray
    var_phot: FluxVarArray
    pixel_coords: PixelCoordArray
    n_valid_cadences: int = 0
    n_windows_used: int = 0
    epoch_btjd: BTJDDays | None = None

    def __post_init__(self) -> None:
        d_arr = np.asarray(self.d, dtype=np.float64)
        var_arr = np.asarray(self.var_phot, dtype=np.float64)
        coords_arr = np.asarray(self.pixel_coords, dtype=np.float64)

        if d_arr.ndim != 1 or d_arr.size == 0:
            raise ValueError("DifferentialImage.d debe ser un vector 1D no vacio.")
        if var_arr.shape != d_arr.shape:
            raise ValueError("DifferentialImage.var_phot debe tener la misma forma que d.")
        if coords_arr.ndim != 2 or coords_arr.shape != (d_arr.size, 2):
            raise ValueError(
                "DifferentialImage.pixel_coords debe tener forma (N_pix, 2)."
            )
        if not (
            np.all(np.isfinite(d_arr))
            and np.all(np.isfinite(var_arr))
            and np.all(np.isfinite(coords_arr))
        ):
            raise ValueError("DifferentialImage contiene valores no finitos.")
        if np.any(var_arr <= 0.0):
            raise ValueError("DifferentialImage.var_phot debe ser estrictamente positiva.")

        object.__setattr__(self, "d", d_arr)
        object.__setattr__(self, "var_phot", var_arr)
        object.__setattr__(self, "pixel_coords", coords_arr)


@dataclass(frozen=True)
class CandidateStar:
    """Estrella candidata proyectada al sistema detector de TESS (Seccion 3.1 y 3.2)."""

    star_id: str
    pos_px: PixelCoordArray
    g_mag: Mag
    min_sep_arcsec: Arcsec = float("inf")
    c_star: float = 0.0
    sigma_c_star: float = 1.0
    av_max_mag: Mag = 0.0
    t_mag: Mag | None = None
    sigma_t_mag: Mag = 0.0
    bp_rp_mag: Mag | None = None
    ruwe: float = 1.0
    ra_rad: Radians | None = None
    dec_rad: Radians | None = None
    is_synthetic: bool = False

    def __post_init__(self) -> None:
        pos_arr = np.asarray(self.pos_px, dtype=np.float64)
        if pos_arr.shape != (2,) or not np.all(np.isfinite(pos_arr)):
            raise ValueError("CandidateStar.pos_px debe ser un vector finito de forma (2,).")
        if not np.isfinite(self.g_mag):
            raise ValueError("CandidateStar.g_mag debe ser finito.")
        if self.min_sep_arcsec < 0.0 or np.isnan(self.min_sep_arcsec):
            raise ValueError("CandidateStar.min_sep_arcsec debe ser >= 0.")
        if not np.isfinite(self.c_star):
            raise ValueError("CandidateStar.c_star debe ser finito.")
        if not np.isfinite(self.sigma_c_star) or self.sigma_c_star <= 0.0:
            raise ValueError("CandidateStar.sigma_c_star debe ser finito y > 0.")
        if not np.isfinite(self.av_max_mag) or self.av_max_mag < 0.0:
            raise ValueError("CandidateStar.av_max_mag debe ser finito y >= 0.")
        if not np.isfinite(self.sigma_t_mag) or self.sigma_t_mag < 0.0:
            raise ValueError("CandidateStar.sigma_t_mag debe ser finito y >= 0.")
        if self.t_mag is not None and not np.isfinite(self.t_mag):
            raise ValueError("CandidateStar.t_mag debe ser finito cuando se especifica.")

        object.__setattr__(self, "pos_px", pos_arr)


@dataclass(frozen=True)
class StarFluxBounds:
    """Techos fisicos de flujo en TESS y diagnostico de membresia al conjunto K (Ec. 3.2).

    `passes_flux_ceiling` es `True` si `F_{T,k}^max > alpha_min` (soporte no degenerado).
    """

    star_id: str
    f_t_min: FluxRate
    f_t_max: FluxRate
    sigma_phot_eff: FluxRate
    alpha_min: FluxRate
    bprp_forbidden: bool
    in_spatial_domain: bool
    passes_flux_ceiling: bool
    is_member: bool
    delta_gt_max_mag: Mag | None = None
    f_t_tic: FluxRate | None = None


@dataclass(frozen=True)
class Level0Eval:
    """Resultado de evaluacion de verosimilitud espacial de Nivel 0 (Ec. 3.3 y 5.2)."""

    log_lik: Nats
    alpha: FluxRate
    p_bar: np.ndarray
    sigma_eff: FluxCovArray
    regime: WCSRegime


@dataclass(frozen=True)
class ScaleDiagnostics:
    """Diagnosticos multiescala de consistencia e identificabilidad en Nivel 0 (Ec. 3.4)."""

    hausman_stat: dict[str, float | None]
    hausman_applicable: dict[str, bool]
    alpha_hat_s1: dict[str, FluxRate | None]
    alpha_hat_s2: dict[str, FluxRate | None]
    d2_pairs_s1: dict[tuple[str, str], float]
    d2_pairs_s2: dict[tuple[str, str], float]
    leader_s1: str | None
    leader_s2: str | None
    leader_changed: bool
    tess_degenerate: bool
    hausman_exceeded: dict[str, bool] | None = None


# ---------------------------------------------------------------------------
# Contratos de Nivel 1 (Gaia DR4 banda G), Fusion, R1 y Pre-prueba S0 (Hito 2B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GaiaNeighbor:
    """Vecina Gaia DR4 respecto de una estrella candidata `k` (Seccion 4.1).

    Attributes
    ----------
    neighbor_id : str
        Identificador de la estrella vecina `j`.
    sep_arcsec : Arcsec
        Separacion angular `theta_{jk} >= 0` [`arcsec`].
    pa_rad : Radians
        Angulo de posicion `PA_{jk}` en el mismo marco que `psi_{k,i}` [`rad`].
    g_mag : Mag
        Magnitud media `G_j` en banda G [`mag`].
    is_synthetic : bool
        Etiqueta explicita para pruebas sinteticas.
    """

    neighbor_id: str
    sep_arcsec: Arcsec
    pa_rad: Radians
    g_mag: Mag
    is_synthetic: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.sep_arcsec) or self.sep_arcsec < 0.0:
            raise ValueError("GaiaNeighbor.sep_arcsec debe ser finito y >= 0.")
        if not np.isfinite(self.pa_rad):
            raise ValueError("GaiaNeighbor.pa_rad debe ser finito.")
        if not np.isfinite(self.g_mag):
            raise ValueError("GaiaNeighbor.g_mag debe ser finito.")


@dataclass(frozen=True)
class GaiaEpochSeries:
    """Serie de fotometria de epocas en banda G de Gaia DR4 (Seccion 4.1).

    Debe especificarse al menos uno de `t_btjd` [`d BTJD`] o `t_gaia_tcb_d` [`d TCB`].
    `rejected_by_variability` se conserva intacto y JAMAS se utiliza para descartar epocas.
    """

    star_id: str
    flux: FluxRateArray
    sigma_flux: FluxRateArray
    scan_angle_rad: RadiansArray
    rejected_by_photometry: np.ndarray
    t_btjd: BTJDArray | None = None
    t_gaia_tcb_d: TCBArray | None = None
    rejected_by_variability: np.ndarray | None = None
    ra_rad: Radians | None = None
    dec_rad: Radians | None = None
    is_synthetic: bool = False

    def __post_init__(self) -> None:
        f_arr = np.asarray(self.flux, dtype=np.float64)
        s_arr = np.asarray(self.sigma_flux, dtype=np.float64)
        psi_arr = np.asarray(self.scan_angle_rad, dtype=np.float64)
        rej_phot = np.asarray(self.rejected_by_photometry, dtype=bool)

        if f_arr.ndim != 1 or f_arr.size == 0:
            raise ValueError("GaiaEpochSeries.flux debe ser un vector 1D no vacio.")
        n_ep = f_arr.size
        if s_arr.shape != (n_ep,) or psi_arr.shape != (n_ep,) or rej_phot.shape != (n_ep,):
            raise ValueError(
                "sigma_flux, scan_angle_rad y rejected_by_photometry deben tener forma (N_ep,)."
            )
        if self.t_btjd is None and self.t_gaia_tcb_d is None:
            raise ValueError("Debe proveerse t_btjd o t_gaia_tcb_d en GaiaEpochSeries.")

        if self.t_btjd is not None:
            tb = np.asarray(self.t_btjd, dtype=np.float64)
            if tb.shape != (n_ep,):
                raise ValueError("GaiaEpochSeries.t_btjd debe tener forma (N_ep,).")
            object.__setattr__(self, "t_btjd", tb)

        if self.t_gaia_tcb_d is not None:
            tt = np.asarray(self.t_gaia_tcb_d, dtype=np.float64)
            if tt.shape != (n_ep,):
                raise ValueError("GaiaEpochSeries.t_gaia_tcb_d debe tener forma (N_ep,).")
            object.__setattr__(self, "t_gaia_tcb_d", tt)

        if self.rejected_by_variability is not None:
            rv = np.asarray(self.rejected_by_variability, dtype=bool)
            if rv.shape != (n_ep,):
                raise ValueError(
                    "GaiaEpochSeries.rejected_by_variability debe tener forma (N_ep,)."
                )
            object.__setattr__(self, "rejected_by_variability", rv)

        object.__setattr__(self, "flux", f_arr)
        object.__setattr__(self, "sigma_flux", s_arr)
        object.__setattr__(self, "scan_angle_rad", psi_arr)
        object.__setattr__(self, "rejected_by_photometry", rej_phot)


@dataclass(frozen=True)
class ScanMaskResult:
    """Resultado de filtrado de banderas, mascara geometrica AF y auditoria armonica (Ec. 4.1)."""

    valid_photometry_mask: np.ndarray
    af_window_keep_mask: np.ndarray
    clean_mask: np.ndarray
    n_total: int
    n_valid_photometry: int
    n_clean: int
    min_relevant_sep_arcsec: Arcsec
    unresolved_gaia_pair: bool
    unresolved_neighbor_ids: tuple[str, ...] = ()
    relevant_neighbor_ids: tuple[str, ...] = ()
    scan_angle_contaminated: bool = False
    max_abs_r_scan: float = 0.0
    min_harmonic_p_value: float = 1.0
    window_class: str = "1D_G_gt_13"
    gaia_min_sep_applied_arcsec: float = 0.80


@dataclass(frozen=True)
class EphemerisMode:
    """Modo individual de efemeride en `A <= {P, 2P, P/2}` (Seccion 4.3).

    `cov_eph` es la covarianza 2x2 de `(T_0, P)` en `[d^2]`.
    """

    alias_label: str
    t0_btjd: BTJDDays
    period_d: BTJDDays
    cov_eph: np.ndarray
    delta_ln_l_per: Nats = 0.0
    weight: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.t0_btjd):
            raise ValueError("EphemerisMode.t0_btjd debe ser finito.")
        if not np.isfinite(self.period_d) or self.period_d <= 0.0:
            raise ValueError("EphemerisMode.period_d debe ser finito y > 0.")
        cov = np.asarray(self.cov_eph, dtype=np.float64)
        if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
            raise ValueError("EphemerisMode.cov_eph debe ser finita de forma (2, 2).")
        if not np.allclose(cov, cov.T, rtol=1e-9, atol=1e-12):
            raise ValueError("EphemerisMode.cov_eph debe ser simetrica.")
        sym = 0.5 * (cov + cov.T)
        if float(np.min(np.linalg.eigvalsh(sym))) < -1e-12:
            raise ValueError("EphemerisMode.cov_eph debe ser semidefinida positiva.")
        if not np.isfinite(self.delta_ln_l_per) or self.delta_ln_l_per < 0.0:
            raise ValueError("EphemerisMode.delta_ln_l_per debe ser finito y >= 0.")
        if self.weight is not None and (not np.isfinite(self.weight) or self.weight < 0.0):
            raise ValueError("EphemerisMode.weight debe ser finito y >= 0.")
        object.__setattr__(self, "cov_eph", sym)


@dataclass(frozen=True)
class EphemerisMixture:
    """Mezcla discreta de modos competitivos de efemerides `Delta ln L_per < 6` (Seccion 4.3)."""

    modes: tuple[EphemerisMode, ...]
    d_tess_d: BTJDDays
    t_exp_tess_d: BTJDDays = 0.0
    d_min_d: BTJDDays = 5.0 / 1440.0

    def __post_init__(self) -> None:
        modes_tup = tuple(self.modes)
        if len(modes_tup) == 0:
            raise ValueError("EphemerisMixture requiere al menos un modo.")
        if not np.isfinite(self.d_tess_d) or self.d_tess_d <= 0.0:
            raise ValueError("EphemerisMixture.d_tess_d debe ser finito y > 0.")
        if not np.isfinite(self.t_exp_tess_d) or self.t_exp_tess_d < 0.0:
            raise ValueError("EphemerisMixture.t_exp_tess_d debe ser finito y >= 0.")
        if not np.isfinite(self.d_min_d) or self.d_min_d <= 0.0:
            raise ValueError("EphemerisMixture.d_min_d debe ser finito y > 0.")
        object.__setattr__(self, "modes", modes_tup)


@dataclass(frozen=True)
class EphemerisGrid:
    """Grilla 2D reparametrizada en `(T_mid, P)` en `t_{mid,Gaia}` y regimen B1/B2/B3 (Ec. 4.3 y 6.2B)."""

    t_mid_nodes_btjd: BTJDArray
    period_nodes_d: BTJDArray
    weights: np.ndarray
    mode_indices: np.ndarray
    t_mid_gaia_btjd: BTJDDays
    delta_t_gaia_d: BTJDDays
    d_eff_d: BTJDDays
    sigma_t_mid_eff_d: BTJDDays
    sigma_p_drift_d: BTJDDays
    n_eff_2d: float
    regime: DriftRegime
    gaia_phase_lost: bool


@dataclass(frozen=True)
class DepthPrior:
    """Prior cromatico de profundidad `p(delta_{G,k} | H_k, alpha_k)` en banda G (Ec. 4.2)."""

    kind: DepthPriorKind
    alpha_e_s: FluxRate
    delta_low: float
    delta_high: float
    mu_ln_delta: float | None = None
    sigma_ln_delta: float | None = None
    is_valid: bool = True


@dataclass(frozen=True)
class Level1BFResult:
    """Factor de Bayes de Nivel 1 `BF_{1,k}(alpha_k)` y diagnosticos de neutralizacion (Ec. 4.2-4.3)."""

    ln_bf: Nats
    ln_l1_var: Nats
    ln_l1_const: Nats
    alpha_e_s: FluxRate
    neutralized: bool
    neutralization_reason: str | None = None
    unresolved_gaia_pair: bool = False
    scan_angle_contaminated: bool = False
    gaia_phase_lost: bool = False
    excluded_by_depth_prior: bool = False


@dataclass(frozen=True)
class Level1PowerResult:
    """Metricas de poder esperado de deteccion y refutacion en Nivel 1 (Ec. 4.4, sin flujos)."""

    e_n_in_clean: float
    snr_g_median: float
    snr_g_mean: float
    n_eff: float
    pi_det: float
    pi_ref: float
    delta_g_ref: float
    lacks_power: bool
    can_refute: bool
    gaia_phase_lost: bool


@dataclass(frozen=True)
class FusionResult:
    """Resultado de la fusion bayesiana acoplada Nivel 0 + Nivel 1 sobre `alpha_k` (Ec. 5.1)."""

    star_ids: tuple[str, ...]
    ln_l0_null: Nats
    ln_l0_stars: np.ndarray
    ln_l01_stars: np.ndarray
    p0_all: np.ndarray
    p01_all: np.ndarray
    weights_tilde: np.ndarray
    leader_index: int
    leader_star_id: str
    alpha_hat_stars: np.ndarray
    aggregated_pair_probs: dict[tuple[str, str], float]
    high_ruwe: dict[str, bool]
    scan_angle_contaminated: dict[str, bool]
    unresolved_gaia_pair: dict[str, bool]
    gaia_phase_lost: dict[str, bool]
    h1_nats: Nats


@dataclass(frozen=True)
class OpenWorldResult:
    """Resultado de la compuerta de mundo abierto libre / 2 fuentes simultaneas (Ec. 5.1)."""

    leader_star_id: str
    ln_l0_leader_max: Nats
    r_hat_free_px: PixelCoordArray
    alpha_hat_free: FluxRate
    ln_l0_free: Nats
    delta_ln_l0_free: Nats
    double_pair_ids: tuple[str, str] | None
    alpha_hat_double: tuple[FluxRate, FluxRate] | None
    ln_l0_double: Nats
    delta_ln_l0_double: Nats
    max_delta_ln_l0: Nats
    p_emp_q1: float
    model_rejected: bool


@dataclass(frozen=True)
class R1Residual:
    """Objeto matematico completo del residuo fisico base `R_1` (Seccion 5.2)."""

    r1_esp: np.ndarray
    r1_mix_esp: np.ndarray
    r1_ep_pit: np.ndarray
    pit_u: np.ndarray
    q1_esp: float
    h1_nats: Nats
    p_emp_q1: float | None = None


@dataclass(frozen=True)
class S0PairGeometry:
    """Geometria de un par cercano Gaia DR4 para la Pre-prueba S0 (sin flujos, Seccion 7.2)."""

    pair_id: str
    star_id: str
    neighbor_id: str
    sep_arcsec: Arcsec
    pa_rad: Radians
    g_mag_star: Mag
    g_mag_neighbor: Mag
    extra_neighbors: tuple[GaiaNeighbor, ...] = ()
    is_synthetic: bool = False


@dataclass(frozen=True)
class S0PairRecord:
    """Evaluacion individual de un par en la Pre-prueba S0 en 1 sector y multisector (Seccion 7.2)."""

    pair_id: str
    sep_arcsec: Arcsec
    in_target_sep_band: bool
    n_clean: int
    e_n_in_1sec: float
    pi_det_1sec: float
    passes_1sec: bool
    e_n_in_multisec: float
    pi_det_multisec: float
    passes_multisec: bool
    is_synthetic: bool = False


@dataclass(frozen=True)
class S0Summary:
    """Resumen agregado de alcance publicable de la Pre-prueba S0 (Seccion 7.2)."""

    n_pairs_evaluated: int
    n_pass_1sec: int
    n_pass_multisec: int
    frac_pass_1sec: float
    frac_pass_multisec: float
    scope_restricted_to_multisector_or_wide: bool


@dataclass(frozen=True)
class S0ComponentMultiPhaseRecord:
    """Evaluacion multi-fase sin flujos de un componente (`brighter` o `fainter`) en S0 (Seccion 7.2)."""

    pair_id: str
    star_id: str
    neighbor_id: str
    component_role: Literal["brighter", "fainter"]
    sep_arcsec: Arcsec
    g_mag_star: Mag
    g_mag_neighbor: Mag
    window_class: str
    gaia_min_sep_applied_arcsec: Arcsec
    n_total: int
    n_valid_photometry: int
    n_clean: int
    unresolved_gaia_pair: bool
    p_phase_ge_2: float
    m_t0: int
    t0_phases_btjd: BTJDArray
    e_n_in_1sec_by_phase: np.ndarray
    pi_det_1sec_by_phase: np.ndarray
    passes_1sec_by_phase: np.ndarray
    regime_b3_1sec_by_phase: np.ndarray
    failure_1sec_by_phase: tuple[str, ...]
    e_n_in_multisec_by_phase: np.ndarray
    pi_det_multisec_by_phase: np.ndarray
    passes_multisec_by_phase: np.ndarray
    regime_b3_multisec_by_phase: np.ndarray
    failure_multisec_by_phase: tuple[str, ...]
    pass_rate_1sec: float
    pass_rate_multisec: float
    e_n_in_1sec_mean: float
    e_n_in_1sec_median: float
    pi_det_1sec_mean: float
    pi_det_1sec_median: float
    e_n_in_multisec_mean: float
    e_n_in_multisec_median: float
    pi_det_multisec_mean: float
    pi_det_multisec_median: float
    regime_b3_rate_1sec: float
    regime_b3_rate_multisec: float
    failure_fractions_1sec: dict[str, float]
    failure_fractions_multisec: dict[str, float]
    is_synthetic: bool = False


@dataclass(frozen=True)
class S0PhysicalPairMultiPhaseRecord:
    """Evaluacion multi-fase pareada sin flujos de un par fisico (`brighter` + `fainter`) en S0."""

    physical_pair_id: str
    sep_arcsec: Arcsec
    in_target_sep_band: bool
    period_d: BTJDDays
    duty_cycle: float
    delta_g: float
    m_t0: int
    t0_phases_btjd: BTJDArray
    brighter: S0ComponentMultiPhaseRecord
    fainter: S0ComponentMultiPhaseRecord
    pair_pass_any_1sec_by_phase: np.ndarray
    pair_pass_both_1sec_by_phase: np.ndarray
    pair_pass_any_multisec_by_phase: np.ndarray
    pair_pass_both_multisec_by_phase: np.ndarray
    pair_pass_any_1sec: float
    pair_pass_both_1sec: float
    brighter_pass_1sec: float
    fainter_pass_1sec: float
    n_comp_pass_1sec: float
    pair_pass_any_multisec: float
    pair_pass_both_multisec: float
    brighter_pass_multisec: float
    fainter_pass_multisec: float
    n_comp_pass_multisec: float
    is_synthetic: bool = False
