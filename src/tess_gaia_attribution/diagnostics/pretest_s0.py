"""Pre-prueba S0 de viabilidad geometrica y de poder en Gaia DR4 SIN flujos (Seccion 7.2).

REGLA ESTRICTA (AGENTS.md / Decisiones 004 y 008):
Esta prohibido pasar flujos `f_{k,i}` a la Pre-prueba S0. Tanto `evaluate_pair_s0` como
`evaluate_physical_pair_multiphase_s0` reciben unicamente geometria del par, marcas de
tiempo, errores formales, angulos de barrido, bandera `rejected_by_photometry`, nivel de
flujo de referencia de catalogo `f0_ref`, efemerides e hiperparametros explicitos
`Level1NoiseParams`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from typing import Any, Literal
import numpy as np
from scipy.stats import beta as _scipy_beta
from scipy.stats import norm as _scipy_norm

from ..config import C1Constants, Level1NoiseParams
from ..level1.ephemeris_grid import build_ephemeris_grid
from ..level1.power import compute_level1_power
from ..level1.scan_mask import compute_geometric_scan_mask
from ..level1.templates import EclipseTemplate, build_eclipse_template
from ..level1.time_scale import gaia_tcb_to_btjd
from ..types import (
    EphemerisMixture,
    EphemerisMode,
    GaiaNeighbor,
    S0ComponentMultiPhaseRecord,
    S0PairGeometry,
    S0PairRecord,
    S0PhysicalPairMultiPhaseRecord,
    S0Summary,
)

S0_FAILURE_CRITERIA: tuple[str, ...] = (
    "unresolved_2d",
    "n_clean_lt_10",
    "regime_b3",
    "e_n_in_lt_2",
    "pi_det_lt_0p5",
    "pass",
)


def _evaluate_s0_branch(
    t_clean_btjd: np.ndarray,
    sigma_clean_e_s: np.ndarray,
    f0_ref_e_s: float,
    eph_mixture: EphemerisMixture,
    morphology_m: float,
    tess_folded_phase: np.ndarray | None,
    tess_folded_profile: np.ndarray | None,
    noise_params: Level1NoiseParams,
    n_mc: int,
    seed: int,
    constants: C1Constants,
) -> tuple[float, float, bool]:
    if t_clean_btjd.size == 0:
        return 0.0, 0.0, False

    grid = build_ephemeris_grid(
        mixture=eph_mixture,
        t_gaia_clean_btjd=t_clean_btjd,
        constants=constants,
    )
    template = build_eclipse_template(
        morphology_m=morphology_m,
        d_tess_d=eph_mixture.d_tess_d,
        t_exp_d=eph_mixture.t_exp_tess_d,
        d_min_d=eph_mixture.d_min_d,
        folded_phase=tess_folded_phase,
        folded_profile=tess_folded_profile,
    )
    power_res = compute_level1_power(
        t_clean_btjd=t_clean_btjd,
        sigma_clean_e_s=sigma_clean_e_s,
        f0_ref_e_s=f0_ref_e_s,
        ephemeris_grid=grid,
        template=template,
        delta_g=constants.s0_ref_depth,
        noise_params=noise_params,
        n_mc=n_mc,
        seed=seed,
        compute_refutation=False,
        constants=constants,
    )
    passes = bool(
        (not grid.gaia_phase_lost)
        and (power_res.e_n_in_clean >= constants.s0_min_e_nin)
        and (power_res.pi_det >= constants.s0_min_power)
    )
    return power_res.e_n_in_clean, power_res.pi_det, passes


def evaluate_pair_s0(
    pair_geometry: S0PairGeometry,
    sigma_e_s: np.ndarray,
    scan_angle_rad: np.ndarray,
    rejected_by_photometry: np.ndarray,
    f0_ref_e_s: float,
    eph_1sec: EphemerisMixture,
    eph_multisec: EphemerisMixture,
    noise_params: Level1NoiseParams,
    *,
    t_btjd: np.ndarray | None = None,
    t_gaia_tcb_d: np.ndarray | None = None,
    morphology_m: float = 0.0,
    tess_folded_phase: np.ndarray | None = None,
    tess_folded_profile: np.ndarray | None = None,
    n_mc: int = 200,
    seed: int = 20260702,
    constants: C1Constants = C1Constants(),
) -> S0PairRecord:
    """Evalua un par cercano Gaia DR4 bajo efemerides de 1 sector y multisector SIN flujos (Ec. 7.2)."""
    if t_btjd is None and t_gaia_tcb_d is None:
        raise ValueError("Debe proveerse t_btjd o t_gaia_tcb_d en evaluate_pair_s0.")
    if t_btjd is not None:
        t_arr = np.asarray(t_btjd, dtype=np.float64)
    else:
        assert t_gaia_tcb_d is not None
        t_arr = np.asarray(gaia_tcb_to_btjd(t_gaia_tcb_d), dtype=np.float64)

    sig_arr = np.asarray(sigma_e_s, dtype=np.float64)
    primary_nb = GaiaNeighbor(
        neighbor_id=pair_geometry.neighbor_id,
        sep_arcsec=pair_geometry.sep_arcsec,
        pa_rad=pair_geometry.pa_rad,
        g_mag=pair_geometry.g_mag_neighbor,
        is_synthetic=pair_geometry.is_synthetic,
    )
    all_neighbors = (primary_nb, *pair_geometry.extra_neighbors)

    scan_res = compute_geometric_scan_mask(
        time_d=t_arr,
        sigma_e_s=sig_arr,
        scan_angle_rad=scan_angle_rad,
        rejected_by_photometry=rejected_by_photometry,
        g_mag_star=pair_geometry.g_mag_star,
        neighbors=all_neighbors,
        constants=constants,
    )

    in_target_band = bool(
        constants.gaia_min_sep_arcsec
        <= pair_geometry.sep_arcsec
        <= constants.scan_mask_max_sep_arcsec
    )

    if scan_res.unresolved_gaia_pair or scan_res.n_clean < constants.min_clean_epochs:
        return S0PairRecord(
            pair_id=pair_geometry.pair_id,
            sep_arcsec=pair_geometry.sep_arcsec,
            in_target_sep_band=in_target_band,
            n_clean=scan_res.n_clean,
            e_n_in_1sec=0.0,
            pi_det_1sec=0.0,
            passes_1sec=False,
            e_n_in_multisec=0.0,
            pi_det_multisec=0.0,
            passes_multisec=False,
            is_synthetic=pair_geometry.is_synthetic,
        )

    t_clean = t_arr[scan_res.clean_mask]
    sig_clean = sig_arr[scan_res.clean_mask]

    e_nin_1, pi_1, ok_1 = _evaluate_s0_branch(
        t_clean_btjd=t_clean,
        sigma_clean_e_s=sig_clean,
        f0_ref_e_s=f0_ref_e_s,
        eph_mixture=eph_1sec,
        morphology_m=morphology_m,
        tess_folded_phase=tess_folded_phase,
        tess_folded_profile=tess_folded_profile,
        noise_params=noise_params,
        n_mc=n_mc,
        seed=seed,
        constants=constants,
    )
    e_nin_m, pi_m, ok_m = _evaluate_s0_branch(
        t_clean_btjd=t_clean,
        sigma_clean_e_s=sig_clean,
        f0_ref_e_s=f0_ref_e_s,
        eph_mixture=eph_multisec,
        morphology_m=morphology_m,
        tess_folded_phase=tess_folded_phase,
        tess_folded_profile=tess_folded_profile,
        noise_params=noise_params,
        n_mc=n_mc,
        seed=seed + 1,
        constants=constants,
    )

    n_clean_ok = scan_res.n_clean >= constants.min_clean_epochs
    return S0PairRecord(
        pair_id=pair_geometry.pair_id,
        sep_arcsec=pair_geometry.sep_arcsec,
        in_target_sep_band=in_target_band,
        n_clean=scan_res.n_clean,
        e_n_in_1sec=e_nin_1,
        pi_det_1sec=pi_1,
        passes_1sec=bool(n_clean_ok and ok_1),
        e_n_in_multisec=e_nin_m,
        pi_det_multisec=pi_m,
        passes_multisec=bool(n_clean_ok and ok_m),
        is_synthetic=pair_geometry.is_synthetic,
    )


def summarize_pretest_s0(
    records: Sequence[S0PairRecord],
    *,
    constants: C1Constants = C1Constants(),
) -> S0Summary:
    """Resume la fraccion viable en `theta in [0.80", 2.5"]` y aplica la regla de alcance `< 5%`."""
    in_band = [r for r in records if r.in_target_sep_band]
    if len(in_band) == 0:
        raise ValueError(
            "summarize_pretest_s0 requiere al menos un par en el rango [0.80\", 2.5\"]."
        )

    n_eval = len(in_band)
    n_pass_1 = sum(1 for r in in_band if r.passes_1sec)
    n_pass_m = sum(1 for r in in_band if r.passes_multisec)

    frac_1 = float(n_pass_1) / float(n_eval)
    frac_m = float(n_pass_m) / float(n_eval)
    restricted = bool(frac_1 < constants.s0_scope_fraction_floor)

    return S0Summary(
        n_pairs_evaluated=n_eval,
        n_pass_1sec=n_pass_1,
        n_pass_multisec=n_pass_m,
        frac_pass_1sec=frac_1,
        frac_pass_multisec=frac_m,
        scope_restricted_to_multisector_or_wide=restricted,
    )


# ---------------------------------------------------------------------------
# Protocolo S0 revisado: multi-fase pareado (M_T0 = 16) y bootstrap BCa
# (Decision 008 + Enmienda pre-implementacion 2026-12-28)
# ---------------------------------------------------------------------------


def deterministic_pair_u_phase(physical_pair_id: str) -> float:
    """Extrae `u_pair in [0.0, 1.0)` determinista via SHA-256(`physical_pair_id`)."""
    if not isinstance(physical_pair_id, str) or not physical_pair_id.strip():
        raise ValueError("physical_pair_id debe ser un string no vacio.")
    digest = hashlib.sha256(physical_pair_id.encode("utf-8")).digest()
    return float(int.from_bytes(digest[:8], byteorder="big", signed=False) / float(1 << 64))


def build_stratified_t0_phases_btjd(
    physical_pair_id: str,
    period_d: float,
    anchor_btjd: float,
    m_t0: int = 16,
) -> np.ndarray:
    """Construye `m_t0` fases estratificadas `anchor + ((m + u_pair)/m_t0)*P` para `m=0..m_t0-1`."""
    if not np.isfinite(period_d) or period_d <= 0.0:
        raise ValueError("period_d debe ser finito y > 0.")
    if not np.isfinite(anchor_btjd):
        raise ValueError("anchor_btjd debe ser finito.")
    if isinstance(m_t0, bool) or not isinstance(m_t0, (int, np.integer)) or int(m_t0) < 1:
        raise ValueError("m_t0 debe ser un entero >= 1.")
    u_pair = deterministic_pair_u_phase(physical_pair_id)
    m_vec = np.arange(int(m_t0), dtype=np.float64)
    return float(anchor_btjd) + ((m_vec + u_pair) / float(m_t0)) * float(period_d)


def compute_phase_hit_probability(
    t_clean_btjd: np.ndarray,
    period_d: float,
    template: EclipseTemplate,
    *,
    m_phase: int = 50,
    min_hits: int = 2,
    s_threshold: float = 0.5,
) -> float:
    """Evalua `P(N_{in,actual} >= min_hits)` sobre grilla uniforme determinista de `m_phase` fases."""
    t_arr = np.asarray(t_clean_btjd, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError("t_clean_btjd debe ser un vector 1D.")
    if not np.isfinite(period_d) or period_d <= 0.0:
        raise ValueError("period_d debe ser finito y > 0.")
    if (
        isinstance(m_phase, bool)
        or not isinstance(m_phase, (int, np.integer))
        or int(m_phase) < 1
    ):
        raise ValueError("m_phase debe ser un entero >= 1.")
    if (
        isinstance(min_hits, bool)
        or not isinstance(min_hits, (int, np.integer))
        or int(min_hits) < 1
    ):
        raise ValueError("min_hits debe ser un entero >= 1.")
    if not np.isfinite(s_threshold) or not (0.0 < s_threshold <= 1.0):
        raise ValueError("s_threshold debe pertenecer a (0, 1].")
    if t_arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("t_clean_btjd contiene valores no finitos.")

    n_grid = int(m_phase)
    t0_grid = (np.arange(n_grid, dtype=np.float64) / float(n_grid)) * float(period_d)
    per_grid = np.full(n_grid, float(period_d), dtype=np.float64)
    s_mat = np.atleast_2d(template.evaluate(t_arr, t0_grid, per_grid))
    n_in_actual = np.sum(s_mat >= float(s_threshold), axis=1)
    return float(np.mean(n_in_actual >= int(min_hits)))


def _resolve_btjd_times(
    t_btjd: np.ndarray | None,
    t_gaia_tcb_d: np.ndarray | None,
    label: str,
) -> np.ndarray:
    if t_btjd is None and t_gaia_tcb_d is None:
        raise ValueError(f"Debe proveerse {label}_t_btjd o {label}_t_gaia_tcb_d.")
    if t_btjd is not None:
        return np.asarray(t_btjd, dtype=np.float64)
    assert t_gaia_tcb_d is not None
    return np.asarray(gaia_tcb_to_btjd(t_gaia_tcb_d), dtype=np.float64)


def _failure_fractions_from_labels(labels: Sequence[str]) -> dict[str, float]:
    n_tot = len(labels)
    if n_tot == 0:
        return {crit: 0.0 for crit in S0_FAILURE_CRITERIA}
    counts = {crit: 0 for crit in S0_FAILURE_CRITERIA}
    for lb in labels:
        counts[lb] = counts.get(lb, 0) + 1
    return {crit: float(counts[crit]) / float(n_tot) for crit in S0_FAILURE_CRITERIA}


def _evaluate_s0_single_phase_branch(
    t_clean_btjd: np.ndarray,
    sigma_clean_e_s: np.ndarray,
    f0_ref_e_s: float,
    eph_mixture: EphemerisMixture,
    template: EclipseTemplate,
    delta_g: float,
    noise_params: Level1NoiseParams,
    n_mc: int,
    seed: int,
    constants: C1Constants,
) -> tuple[float, float, bool, bool, str]:
    grid = build_ephemeris_grid(
        mixture=eph_mixture,
        t_gaia_clean_btjd=t_clean_btjd,
        constants=constants,
    )
    power_res = compute_level1_power(
        t_clean_btjd=t_clean_btjd,
        sigma_clean_e_s=sigma_clean_e_s,
        f0_ref_e_s=f0_ref_e_s,
        ephemeris_grid=grid,
        template=template,
        delta_g=delta_g,
        noise_params=noise_params,
        n_mc=n_mc,
        seed=seed,
        compute_refutation=False,
        constants=constants,
    )
    regime_b3 = bool(grid.gaia_phase_lost or power_res.gaia_phase_lost)
    if regime_b3:
        return float(power_res.e_n_in_clean), float(power_res.pi_det), False, True, "regime_b3"
    if power_res.e_n_in_clean < constants.s0_min_e_nin:
        return float(power_res.e_n_in_clean), float(power_res.pi_det), False, False, "e_n_in_lt_2"
    if power_res.pi_det < constants.s0_min_power:
        return (
            float(power_res.e_n_in_clean),
            float(power_res.pi_det),
            False,
            False,
            "pi_det_lt_0p5",
        )
    return float(power_res.e_n_in_clean), float(power_res.pi_det), True, False, "pass"


def _evaluate_component_multiphase(
    role: Literal["brighter", "fainter"],
    role_seed_offset: int,
    pair_geometry: S0PairGeometry,
    t_arr: np.ndarray,
    sigma_e_s: np.ndarray,
    scan_angle_rad: np.ndarray,
    rejected_by_photometry: np.ndarray,
    f0_ref_e_s: float,
    t0_phases_btjd: np.ndarray,
    period_d: float,
    d_tess_d: float,
    t_exp_tess_d: float,
    cov_1sec: np.ndarray,
    cov_multisec: np.ndarray,
    template: EclipseTemplate,
    delta_g: float,
    noise_params: Level1NoiseParams,
    m_phase: int,
    n_mc: int,
    seed: int,
    constants: C1Constants,
) -> S0ComponentMultiPhaseRecord:
    sig_arr = np.asarray(sigma_e_s, dtype=np.float64)
    primary_nb = GaiaNeighbor(
        neighbor_id=pair_geometry.neighbor_id,
        sep_arcsec=pair_geometry.sep_arcsec,
        pa_rad=pair_geometry.pa_rad,
        g_mag=pair_geometry.g_mag_neighbor,
        is_synthetic=pair_geometry.is_synthetic,
    )
    all_neighbors = (primary_nb, *pair_geometry.extra_neighbors)

    # 1. Evaluar mascara geometrica AF UNA sola vez por componente
    scan_res = compute_geometric_scan_mask(
        time_d=t_arr,
        sigma_e_s=sig_arr,
        scan_angle_rad=scan_angle_rad,
        rejected_by_photometry=rejected_by_photometry,
        g_mag_star=pair_geometry.g_mag_star,
        neighbors=all_neighbors,
        constants=constants,
    )

    t_clean = t_arr[scan_res.clean_mask]
    sig_clean = sig_arr[scan_res.clean_mask]

    # 2. Evaluar probabilidad de impacto de fase UNA sola vez por componente
    p_phase_ge_2 = compute_phase_hit_probability(
        t_clean_btjd=t_clean,
        period_d=period_d,
        template=template,
        m_phase=m_phase,
        min_hits=constants.s0_phase_hit_min_visits,
        s_threshold=constants.s0_phase_hit_s_threshold,
    )

    m_t0 = int(t0_phases_btjd.size)
    e_nin_1 = np.zeros(m_t0, dtype=np.float64)
    pi_det_1 = np.zeros(m_t0, dtype=np.float64)
    passes_1 = np.zeros(m_t0, dtype=bool)
    b3_1 = np.zeros(m_t0, dtype=bool)

    e_nin_m = np.zeros(m_t0, dtype=np.float64)
    pi_det_m = np.zeros(m_t0, dtype=np.float64)
    passes_m = np.zeros(m_t0, dtype=bool)
    b3_m = np.zeros(m_t0, dtype=bool)

    if scan_res.unresolved_gaia_pair or scan_res.n_clean < constants.min_clean_epochs:
        early_reason = (
            "unresolved_2d"
            if (
                scan_res.window_class == "2D_G_le_13"
                and len(scan_res.unresolved_neighbor_ids) > 0
            )
            else "n_clean_lt_10"
        )
        fail_1_tup = tuple([early_reason] * m_t0)
        fail_m_tup = tuple([early_reason] * m_t0)
    else:
        fail_1_list: list[str] = []
        fail_m_list: list[str] = []
        for m_idx in range(m_t0):
            t0_val = float(t0_phases_btjd[m_idx])
            eph_1 = EphemerisMixture(
                modes=(EphemerisMode("P", t0_val, float(period_d), cov_1sec),),
                d_tess_d=d_tess_d,
                t_exp_tess_d=float(t_exp_tess_d),
            )
            eph_m = EphemerisMixture(
                modes=(EphemerisMode("P", t0_val, float(period_d), cov_multisec),),
                d_tess_d=d_tess_d,
                t_exp_tess_d=float(t_exp_tess_d),
            )
            phase_seed = int(seed) + 4 * m_idx + 2 * role_seed_offset

            en1, pd1, ok1, is_b3_1, rs1 = _evaluate_s0_single_phase_branch(
                t_clean_btjd=t_clean,
                sigma_clean_e_s=sig_clean,
                f0_ref_e_s=f0_ref_e_s,
                eph_mixture=eph_1,
                template=template,
                delta_g=delta_g,
                noise_params=noise_params,
                n_mc=n_mc,
                seed=phase_seed,
                constants=constants,
            )
            enm, pdm, okm, is_b3_m, rsm = _evaluate_s0_single_phase_branch(
                t_clean_btjd=t_clean,
                sigma_clean_e_s=sig_clean,
                f0_ref_e_s=f0_ref_e_s,
                eph_mixture=eph_m,
                template=template,
                delta_g=delta_g,
                noise_params=noise_params,
                n_mc=n_mc,
                seed=phase_seed + 1,
                constants=constants,
            )
            e_nin_1[m_idx] = en1
            pi_det_1[m_idx] = pd1
            passes_1[m_idx] = ok1
            b3_1[m_idx] = is_b3_1
            fail_1_list.append(rs1)

            e_nin_m[m_idx] = enm
            pi_det_m[m_idx] = pdm
            passes_m[m_idx] = okm
            b3_m[m_idx] = is_b3_m
            fail_m_list.append(rsm)

        fail_1_tup = tuple(fail_1_list)
        fail_m_tup = tuple(fail_m_list)

    return S0ComponentMultiPhaseRecord(
        pair_id=pair_geometry.pair_id,
        star_id=pair_geometry.star_id,
        neighbor_id=pair_geometry.neighbor_id,
        component_role=role,
        sep_arcsec=float(pair_geometry.sep_arcsec),
        g_mag_star=float(pair_geometry.g_mag_star),
        g_mag_neighbor=float(pair_geometry.g_mag_neighbor),
        window_class=scan_res.window_class,
        gaia_min_sep_applied_arcsec=float(scan_res.gaia_min_sep_applied_arcsec),
        n_total=scan_res.n_total,
        n_valid_photometry=scan_res.n_valid_photometry,
        n_clean=scan_res.n_clean,
        unresolved_gaia_pair=scan_res.unresolved_gaia_pair,
        p_phase_ge_2=p_phase_ge_2,
        m_t0=m_t0,
        t0_phases_btjd=t0_phases_btjd.copy(),
        e_n_in_1sec_by_phase=e_nin_1,
        pi_det_1sec_by_phase=pi_det_1,
        passes_1sec_by_phase=passes_1,
        regime_b3_1sec_by_phase=b3_1,
        failure_1sec_by_phase=fail_1_tup,
        e_n_in_multisec_by_phase=e_nin_m,
        pi_det_multisec_by_phase=pi_det_m,
        passes_multisec_by_phase=passes_m,
        regime_b3_multisec_by_phase=b3_m,
        failure_multisec_by_phase=fail_m_tup,
        pass_rate_1sec=float(np.mean(passes_1)),
        pass_rate_multisec=float(np.mean(passes_m)),
        e_n_in_1sec_mean=float(np.mean(e_nin_1)),
        e_n_in_1sec_median=float(np.median(e_nin_1)),
        pi_det_1sec_mean=float(np.mean(pi_det_1)),
        pi_det_1sec_median=float(np.median(pi_det_1)),
        e_n_in_multisec_mean=float(np.mean(e_nin_m)),
        e_n_in_multisec_median=float(np.median(e_nin_m)),
        pi_det_multisec_mean=float(np.mean(pi_det_m)),
        pi_det_multisec_median=float(np.median(pi_det_m)),
        regime_b3_rate_1sec=float(np.mean(b3_1)),
        regime_b3_rate_multisec=float(np.mean(b3_m)),
        failure_fractions_1sec=_failure_fractions_from_labels(fail_1_tup),
        failure_fractions_multisec=_failure_fractions_from_labels(fail_m_tup),
        is_synthetic=bool(pair_geometry.is_synthetic),
    )


def evaluate_physical_pair_multiphase_s0(
    physical_pair_id: str,
    brighter_geometry: S0PairGeometry,
    brighter_sigma_e_s: np.ndarray,
    brighter_scan_angle_rad: np.ndarray,
    brighter_rejected_by_photometry: np.ndarray,
    brighter_f0_ref_e_s: float,
    fainter_geometry: S0PairGeometry,
    fainter_sigma_e_s: np.ndarray,
    fainter_scan_angle_rad: np.ndarray,
    fainter_rejected_by_photometry: np.ndarray,
    fainter_f0_ref_e_s: float,
    noise_params: Level1NoiseParams,
    *,
    brighter_t_btjd: np.ndarray | None = None,
    brighter_t_gaia_tcb_d: np.ndarray | None = None,
    fainter_t_btjd: np.ndarray | None = None,
    fainter_t_gaia_tcb_d: np.ndarray | None = None,
    sector_mid_btjd: float = 1800.0,
    t_exp_tess_d: float = 0.0,
    period_d: float = 3.0,
    duty_cycle: float = 0.04,
    sigma_t0_d: float = 2.0e-3,
    sigma_p_1sec_d: float = 2.0e-4,
    sigma_p_multisec_d: float = 5.0e-6,
    rho: float = 0.0,
    delta_g: float | None = None,
    morphology_m: float = 0.0,
    tess_folded_phase: np.ndarray | None = None,
    tess_folded_profile: np.ndarray | None = None,
    m_t0: int = 16,
    m_phase: int = 50,
    n_mc: int = 200,
    seed: int = 20260702,
    constants: C1Constants = C1Constants(),
) -> S0PhysicalPairMultiPhaseRecord:
    """Evalua un par fisico (`brighter` y `fainter`) en `m_t0` fases estratificadas compartidas SIN flujos."""
    if not np.isfinite(period_d) or period_d <= 0.0:
        raise ValueError("period_d debe ser finito y > 0.")
    if not np.isfinite(duty_cycle) or not (0.0 < duty_cycle < 1.0):
        raise ValueError("duty_cycle debe pertenecer a (0, 1).")
    if not np.isfinite(t_exp_tess_d) or t_exp_tess_d < 0.0:
        raise ValueError("t_exp_tess_d debe ser finito y >= 0.")
    if not np.isfinite(sigma_t0_d) or sigma_t0_d <= 0.0:
        raise ValueError("sigma_t0_d debe ser finito y > 0.")
    if not np.isfinite(sigma_p_1sec_d) or sigma_p_1sec_d <= 0.0:
        raise ValueError("sigma_p_1sec_d debe ser finito y > 0.")
    if not np.isfinite(sigma_p_multisec_d) or sigma_p_multisec_d <= 0.0:
        raise ValueError("sigma_p_multisec_d debe ser finito y > 0.")
    if not np.isfinite(rho) or not (-1.0 <= rho <= 1.0):
        raise ValueError("rho debe pertenecer a [-1, 1].")

    eff_delta_g = float(constants.s0_ref_depth) if delta_g is None else float(delta_g)
    if not np.isfinite(eff_delta_g) or not (0.0 < eff_delta_g <= 1.0):
        raise ValueError("delta_g debe pertenecer a (0, 1].")

    t_br = _resolve_btjd_times(brighter_t_btjd, brighter_t_gaia_tcb_d, "brighter")
    t_fa = _resolve_btjd_times(fainter_t_btjd, fainter_t_gaia_tcb_d, "fainter")

    t0_phases = build_stratified_t0_phases_btjd(
        physical_pair_id=physical_pair_id,
        period_d=float(period_d),
        anchor_btjd=float(sector_mid_btjd),
        m_t0=m_t0,
    )

    d_tess_d = float(duty_cycle) * float(period_d)
    template = build_eclipse_template(
        morphology_m=morphology_m,
        d_tess_d=d_tess_d,
        t_exp_d=float(t_exp_tess_d),
        folded_phase=tess_folded_phase,
        folded_profile=tess_folded_profile,
    )

    off_1 = float(rho) * float(sigma_t0_d) * float(sigma_p_1sec_d)
    cov_1sec = np.array(
        [[float(sigma_t0_d) ** 2, off_1], [off_1, float(sigma_p_1sec_d) ** 2]],
        dtype=np.float64,
    )
    off_m = float(rho) * float(sigma_t0_d) * float(sigma_p_multisec_d)
    cov_multisec = np.array(
        [[float(sigma_t0_d) ** 2, off_m], [off_m, float(sigma_p_multisec_d) ** 2]],
        dtype=np.float64,
    )

    br_rec = _evaluate_component_multiphase(
        role="brighter",
        role_seed_offset=0,
        pair_geometry=brighter_geometry,
        t_arr=t_br,
        sigma_e_s=brighter_sigma_e_s,
        scan_angle_rad=brighter_scan_angle_rad,
        rejected_by_photometry=brighter_rejected_by_photometry,
        f0_ref_e_s=float(brighter_f0_ref_e_s),
        t0_phases_btjd=t0_phases,
        period_d=float(period_d),
        d_tess_d=d_tess_d,
        t_exp_tess_d=float(t_exp_tess_d),
        cov_1sec=cov_1sec,
        cov_multisec=cov_multisec,
        template=template,
        delta_g=eff_delta_g,
        noise_params=noise_params,
        m_phase=m_phase,
        n_mc=n_mc,
        seed=seed,
        constants=constants,
    )
    fa_rec = _evaluate_component_multiphase(
        role="fainter",
        role_seed_offset=1,
        pair_geometry=fainter_geometry,
        t_arr=t_fa,
        sigma_e_s=fainter_sigma_e_s,
        scan_angle_rad=fainter_scan_angle_rad,
        rejected_by_photometry=fainter_rejected_by_photometry,
        f0_ref_e_s=float(fainter_f0_ref_e_s),
        t0_phases_btjd=t0_phases,
        period_d=float(period_d),
        d_tess_d=d_tess_d,
        t_exp_tess_d=float(t_exp_tess_d),
        cov_1sec=cov_1sec,
        cov_multisec=cov_multisec,
        template=template,
        delta_g=eff_delta_g,
        noise_params=noise_params,
        m_phase=m_phase,
        n_mc=n_mc,
        seed=seed,
        constants=constants,
    )

    any_1sec = br_rec.passes_1sec_by_phase | fa_rec.passes_1sec_by_phase
    both_1sec = br_rec.passes_1sec_by_phase & fa_rec.passes_1sec_by_phase
    any_multisec = br_rec.passes_multisec_by_phase | fa_rec.passes_multisec_by_phase
    both_multisec = br_rec.passes_multisec_by_phase & fa_rec.passes_multisec_by_phase

    sep_pair = float(brighter_geometry.sep_arcsec)
    in_target_band = bool(
        constants.gaia_min_sep_arcsec <= sep_pair <= constants.scan_mask_max_sep_arcsec
    )

    return S0PhysicalPairMultiPhaseRecord(
        physical_pair_id=physical_pair_id,
        sep_arcsec=sep_pair,
        in_target_sep_band=in_target_band,
        period_d=float(period_d),
        duty_cycle=float(duty_cycle),
        delta_g=eff_delta_g,
        m_t0=int(t0_phases.size),
        t0_phases_btjd=t0_phases,
        brighter=br_rec,
        fainter=fa_rec,
        pair_pass_any_1sec_by_phase=any_1sec,
        pair_pass_both_1sec_by_phase=both_1sec,
        pair_pass_any_multisec_by_phase=any_multisec,
        pair_pass_both_multisec_by_phase=both_multisec,
        pair_pass_any_1sec=float(np.mean(any_1sec)),
        pair_pass_both_1sec=float(np.mean(both_1sec)),
        brighter_pass_1sec=br_rec.pass_rate_1sec,
        fainter_pass_1sec=fa_rec.pass_rate_1sec,
        n_comp_pass_1sec=0.5 * (br_rec.pass_rate_1sec + fa_rec.pass_rate_1sec),
        pair_pass_any_multisec=float(np.mean(any_multisec)),
        pair_pass_both_multisec=float(np.mean(both_multisec)),
        brighter_pass_multisec=br_rec.pass_rate_multisec,
        fainter_pass_multisec=fa_rec.pass_rate_multisec,
        n_comp_pass_multisec=0.5 * (br_rec.pass_rate_multisec + fa_rec.pass_rate_multisec),
        is_synthetic=bool(brighter_geometry.is_synthetic or fainter_geometry.is_synthetic),
    )


def compute_exact_binomial_fallback_ci95(
    k_successes: float,
    n_eff: float,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Calcula intervalos exactos Clopper-Pearson (`beta.ppf`) y cerrados de Wilson."""
    if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha debe pertenecer a (0, 1).")
    if not np.isfinite(k_successes) or not np.isfinite(n_eff):
        raise ValueError("k_successes y n_eff deben ser finitos.")

    if n_eff <= 0.0:
        return {
            "clopper_pearson_low": 0.0,
            "clopper_pearson_high": 1.0,
            "wilson_low": 0.0,
            "wilson_high": 1.0,
        }

    n = float(n_eff)
    k = float(np.clip(k_successes, 0.0, n))
    half_alpha = 0.5 * float(alpha)

    cp_low = 0.0 if k <= 0.0 else float(_scipy_beta.ppf(half_alpha, k, n - k + 1.0))
    cp_high = 1.0 if k >= n else float(_scipy_beta.ppf(1.0 - half_alpha, k + 1.0, n - k))
    cp_low = float(np.clip(cp_low, 0.0, 1.0))
    cp_high = float(np.clip(cp_high, cp_low, 1.0))

    z = float(_scipy_norm.ppf(1.0 - half_alpha))
    z2 = z * z
    p_hat = k / n
    denom = 1.0 + (z2 / n)
    center = (p_hat + (z2 / (2.0 * n))) / denom
    rad = (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n))
    half_width = (z / denom) * float(np.sqrt(max(0.0, rad)))

    w_low = 0.0 if k <= 0.0 else float(np.clip(center - half_width, 0.0, 1.0))
    w_high = 1.0 if k >= n else float(np.clip(center + half_width, w_low, 1.0))

    return {
        "clopper_pearson_low": cp_low,
        "clopper_pearson_high": cp_high,
        "wilson_low": w_low,
        "wilson_high": w_high,
    }


def _resolve_effective_cluster_weights(
    n_clusters: int,
    weights: np.ndarray | None,
    strata: Sequence[str] | None,
    stratum_population_weights: Mapping[str, float] | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    float,
    tuple[str, ...] | None,
    dict[str, np.ndarray] | None,
    dict[str, float] | None,
]:
    """Resuelve pesos crudos `w_i`, pesos compuestos normalizados `tilde_w_i` y `n_eff_kish`."""
    if weights is None:
        w_raw = np.ones(n_clusters, dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        if w_raw.shape != (n_clusters,):
            raise ValueError("weights debe tener la misma longitud que values.")
        if not np.all(np.isfinite(w_raw)) or np.any(w_raw <= 0.0):
            raise ValueError("weights debe contener valores finitos estrictamente positivos.")

    if strata is None:
        if stratum_population_weights is not None:
            raise ValueError("stratum_population_weights requiere especificar strata.")
        sum_w = float(np.sum(w_raw))
        w_eff = w_raw / sum_w
        n_eff_kish = (
            float(n_clusters)
            if weights is None
            else float((sum_w * sum_w) / float(np.sum(w_raw * w_raw)))
        )
        return w_raw, w_eff, n_eff_kish, None, None, None

    if len(strata) != n_clusters:
        raise ValueError("strata debe tener la misma longitud que values.")
    strata_arr = np.array([str(s) for s in strata], dtype=object)
    present_strata = tuple(sorted({str(s) for s in strata}))

    idx_by_stratum: dict[str, np.ndarray] = {
        h: np.flatnonzero(strata_arr == h) for h in present_strata
    }

    if stratum_population_weights is None:
        raw_pop = {h: float(np.sum(w_raw[idx_by_stratum[h]])) for h in present_strata}
    else:
        raw_pop = {}
        for h in present_strata:
            if h not in stratum_population_weights:
                raise ValueError(
                    f"El estrato presente {h!r} no existe en stratum_population_weights."
                )
            wh_val = float(stratum_population_weights[h])
            if not np.isfinite(wh_val) or wh_val <= 0.0:
                raise ValueError(
                    f"El peso poblacional del estrato {h!r} debe ser finito y > 0."
                )
            raw_pop[h] = wh_val

    pop_sum = float(sum(raw_pop.values()))
    norm_pop = {h: raw_pop[h] / pop_sum for h in present_strata}

    w_eff = np.empty(n_clusters, dtype=np.float64)
    for h in present_strata:
        idx_h = idx_by_stratum[h]
        sum_wh = float(np.sum(w_raw[idx_h]))
        w_eff[idx_h] = norm_pop[h] * (w_raw[idx_h] / sum_wh)

    n_eff_kish = float(1.0 / float(np.sum(w_eff * w_eff)))
    return w_raw, w_eff, n_eff_kish, present_strata, idx_by_stratum, norm_pop


def compute_cluster_bootstrap_bca_ci95(
    values: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    strata: Sequence[str] | None = None,
    stratum_population_weights: Mapping[str, float] | None = None,
    n_boot: int = 2000,
    seed: int = 20260702,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Bootstrap por conglomerados BCa (`physical_pair_id`) con post-estratificacion y respaldo CP."""
    if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha debe pertenecer a (0, 1).")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or int(n_boot) < 1:
        raise ValueError("n_boot debe ser un entero >= 1.")

    v_raw = np.asarray(values, dtype=np.float64)
    if v_raw.ndim != 1:
        raise ValueError("values debe ser un vector 1D.")
    n_clusters = int(v_raw.size)
    n_boot_int = int(n_boot)

    if n_clusters == 0:
        return {
            "point": None,
            "ci95_low": None,
            "ci95_high": None,
            "n_clusters": 0,
            "n_eff_kish": 0.0,
            "n_boot": n_boot_int,
            "ci_method": "empty",
            "wilson_ci95": (0.0, 1.0),
        }

    if not np.all(np.isfinite(v_raw)):
        raise ValueError("values contiene entradas no finitas.")
    if np.any(v_raw < -1e-12) or np.any(v_raw > 1.0 + 1e-12):
        raise ValueError("Cada tasa de conglomerado en values debe pertenecer a [0, 1].")
    v_arr = np.clip(v_raw, 0.0, 1.0)

    (
        w_raw,
        w_eff,
        n_eff_kish,
        present_strata,
        idx_by_stratum,
        norm_pop,
    ) = _resolve_effective_cluster_weights(
        n_clusters=n_clusters,
        weights=weights,
        strata=strata,
        stratum_population_weights=stratum_population_weights,
    )

    theta_hat = float(np.clip(np.dot(w_eff, v_arr), 0.0, 1.0))

    def _build_cp_fallback() -> dict[str, Any]:
        k_eff = float(theta_hat * n_eff_kish)
        fb = compute_exact_binomial_fallback_ci95(k_eff, n_eff_kish, alpha=alpha)
        return {
            "point": theta_hat,
            "ci95_low": fb["clopper_pearson_low"],
            "ci95_high": fb["clopper_pearson_high"],
            "n_clusters": n_clusters,
            "n_eff_kish": n_eff_kish,
            "n_boot": n_boot_int,
            "ci_method": "clopper_pearson_fallback",
            "wilson_ci95": (fb["wilson_low"], fb["wilson_high"]),
        }

    if bool(np.all(v_arr == 0.0)) or bool(np.all(v_arr == 1.0)) or n_clusters < 2:
        return _build_cp_fallback()

    rng = np.random.default_rng(int(seed))
    theta_boot = np.zeros(n_boot_int, dtype=np.float64)
    chunk_b = 500

    if present_strata is None:
        for b0 in range(0, n_boot_int, chunk_b):
            b1 = min(n_boot_int, b0 + chunk_b)
            idx_b = rng.integers(0, n_clusters, size=(b1 - b0, n_clusters))
            if weights is None:
                theta_boot[b0:b1] = np.mean(v_arr[idx_b], axis=1)
            else:
                wb = w_raw[idx_b]
                vb = v_arr[idx_b]
                theta_boot[b0:b1] = np.sum(wb * vb, axis=1) / np.sum(wb, axis=1)
    else:
        assert idx_by_stratum is not None and norm_pop is not None
        for h in present_strata:
            idx_h = idx_by_stratum[h]
            v_h = v_arr[idx_h]
            w_h = w_raw[idx_h]
            n_h = int(v_h.size)
            wh_pop = norm_pop[h]
            if n_h == 1:
                theta_boot += wh_pop * float(v_h[0])
                continue
            unweighted_h = weights is None
            for b0 in range(0, n_boot_int, chunk_b):
                b1 = min(n_boot_int, b0 + chunk_b)
                draw_h = rng.integers(0, n_h, size=(b1 - b0, n_h))
                if unweighted_h:
                    mu_bh = np.mean(v_h[draw_h], axis=1)
                else:
                    wb_h = w_h[draw_h]
                    vb_h = v_h[draw_h]
                    mu_bh = np.sum(wb_h * vb_h, axis=1) / np.sum(wb_h, axis=1)
                theta_boot[b0:b1] += wh_pop * mu_bh

    boot_var = float(np.var(theta_boot))
    if boot_var <= 1e-30 or float(np.ptp(theta_boot)) <= 1e-15:
        return _build_cp_fallback()

    prop_less = (
        float(np.sum(theta_boot < theta_hat))
        + 0.5 * float(np.sum(theta_boot == theta_hat))
    ) / float(n_boot_int)
    if prop_less <= 0.0 or prop_less >= 1.0:
        return _build_cp_fallback()
    z0 = float(_scipy_norm.ppf(prop_less))

    # Aceleracion `a` por jackknife leave-one-cluster-out
    if present_strata is None:
        sum_wv = float(np.dot(w_raw, v_arr))
        sum_w = float(np.sum(w_raw))
        theta_jack = (sum_wv - w_raw * v_arr) / (sum_w - w_raw)
    else:
        assert idx_by_stratum is not None and norm_pop is not None
        theta_jack = np.full(n_clusters, theta_hat, dtype=np.float64)
        for h in present_strata:
            idx_h = idx_by_stratum[h]
            if idx_h.size < 2:
                # Estrato con n_h == 1: mantiene su contribucion fija en el jackknife
                continue
            v_h = v_arr[idx_h]
            w_h = w_raw[idx_h]
            sum_wv_h = float(np.dot(w_h, v_h))
            sum_w_h = float(np.sum(w_h))
            mu_h = sum_wv_h / sum_w_h
            mu_h_jack = (sum_wv_h - w_h * v_h) / (sum_w_h - w_h)
            theta_jack[idx_h] = theta_hat + norm_pop[h] * (mu_h_jack - mu_h)

    theta_dot = float(np.mean(theta_jack))
    diff_jack = theta_dot - theta_jack
    denom_sq = float(np.sum(diff_jack * diff_jack))
    if denom_sq <= 1e-30:
        acc = 0.0
    else:
        acc = float(np.sum(diff_jack * diff_jack * diff_jack) / (6.0 * (denom_sq ** 1.5)))

    z_low = float(_scipy_norm.ppf(0.5 * alpha))
    z_high = float(_scipy_norm.ppf(1.0 - 0.5 * alpha))

    def _bca_quantile_level(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - acc * num
        if den <= 1e-12:
            return 1.0 if num >= 0.0 else 0.0
        return float(np.clip(_scipy_norm.cdf(z0 + (num / den)), 0.0, 1.0))

    q_low = _bca_quantile_level(z_low)
    q_high = _bca_quantile_level(z_high)
    if q_high < q_low:
        q_low, q_high = q_high, q_low

    ci_vals = np.quantile(theta_boot, [q_low, q_high], method="linear")
    ci95_low = float(np.clip(ci_vals[0], 0.0, 1.0))
    ci95_high = float(np.clip(ci_vals[1], ci95_low, 1.0))

    return {
        "point": theta_hat,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "n_clusters": n_clusters,
        "n_eff_kish": n_eff_kish,
        "n_boot": n_boot_int,
        "ci_method": "cluster_bca",
    }


def _weighted_median(values: np.ndarray, norm_weights: np.ndarray) -> float:
    """Mediana ponderada exacta que coincide con `np.median` bajo pesos uniformes."""
    if values.size == 0:
        return 0.0
    if values.size == 1:
        return float(values[0])
    order = np.argsort(values, kind="mergesort")
    v_s = values[order]
    w_s = norm_weights[order]
    cdf = np.cumsum(w_s)
    cdf[-1] = 1.0
    idx = int(np.searchsorted(cdf, 0.5, side="left"))
    idx = min(idx, v_s.size - 1)
    if abs(float(cdf[idx]) - 0.5) <= 1e-12 and idx + 1 < v_s.size:
        return float(0.5 * (v_s[idx] + v_s[idx + 1]))
    return float(v_s[idx])


def _summarize_component_diagnostics(
    comp_records: Sequence[S0ComponentMultiPhaseRecord],
    norm_weights: np.ndarray,
) -> dict[str, Any]:
    if len(comp_records) == 0:
        empty_fail = {crit: None for crit in S0_FAILURE_CRITERIA}
        return {
            "n_components": 0,
            "unresolved_gaia_pair_rate": None,
            "window_class_fractions": {"2D_G_le_13": None, "1D_G_gt_13": None},
            "n_clean": {"mean": None, "median": None},
            "p_phase_ge_2": {"mean": None, "median": None},
            "e_n_in": {
                "1sec": {"mean": None, "median": None},
                "multisec": {"mean": None, "median": None},
            },
            "pi_det": {
                "1sec": {"mean": None, "median": None},
                "multisec": {"mean": None, "median": None},
            },
            "failure_criteria_rates": {
                "1sec": dict(empty_fail),
                "multisec": dict(empty_fail),
            },
        }

    w = norm_weights / float(np.sum(norm_weights))
    n_clean_v = np.array([float(c.n_clean) for c in comp_records], dtype=np.float64)
    p_hit_v = np.array([float(c.p_phase_ge_2) for c in comp_records], dtype=np.float64)
    unres_v = np.array([1.0 if c.unresolved_gaia_pair else 0.0 for c in comp_records], dtype=np.float64)
    is_2d_v = np.array(
        [1.0 if c.window_class == "2D_G_le_13" else 0.0 for c in comp_records],
        dtype=np.float64,
    )
    is_1d_v = 1.0 - is_2d_v

    enin_1_v = np.array([c.e_n_in_1sec_mean for c in comp_records], dtype=np.float64)
    enin_m_v = np.array([c.e_n_in_multisec_mean for c in comp_records], dtype=np.float64)
    pidet_1_v = np.array([c.pi_det_1sec_mean for c in comp_records], dtype=np.float64)
    pidet_m_v = np.array([c.pi_det_multisec_mean for c in comp_records], dtype=np.float64)

    fail_1_rates = {
        crit: float(
            np.dot(
                w,
                np.array(
                    [c.failure_fractions_1sec.get(crit, 0.0) for c in comp_records],
                    dtype=np.float64,
                ),
            )
        )
        for crit in S0_FAILURE_CRITERIA
    }
    fail_m_rates = {
        crit: float(
            np.dot(
                w,
                np.array(
                    [c.failure_fractions_multisec.get(crit, 0.0) for c in comp_records],
                    dtype=np.float64,
                ),
            )
        )
        for crit in S0_FAILURE_CRITERIA
    }

    return {
        "n_components": len(comp_records),
        "unresolved_gaia_pair_rate": float(np.dot(w, unres_v)),
        "window_class_fractions": {
            "2D_G_le_13": float(np.dot(w, is_2d_v)),
            "1D_G_gt_13": float(np.dot(w, is_1d_v)),
        },
        "n_clean": {
            "mean": float(np.dot(w, n_clean_v)),
            "median": _weighted_median(n_clean_v, w),
        },
        "p_phase_ge_2": {
            "mean": float(np.dot(w, p_hit_v)),
            "median": _weighted_median(p_hit_v, w),
        },
        "e_n_in": {
            "1sec": {
                "mean": float(np.dot(w, enin_1_v)),
                "median": _weighted_median(enin_1_v, w),
            },
            "multisec": {
                "mean": float(np.dot(w, enin_m_v)),
                "median": _weighted_median(enin_m_v, w),
            },
        },
        "pi_det": {
            "1sec": {
                "mean": float(np.dot(w, pidet_1_v)),
                "median": _weighted_median(pidet_1_v, w),
            },
            "multisec": {
                "mean": float(np.dot(w, pidet_m_v)),
                "median": _weighted_median(pidet_m_v, w),
            },
        },
        "failure_criteria_rates": {
            "1sec": fail_1_rates,
            "multisec": fail_m_rates,
        },
    }


def summarize_s0_multiphase_subset(
    records: Sequence[S0PhysicalPairMultiPhaseRecord],
    *,
    weights: np.ndarray | Sequence[float] | None = None,
    strata: Sequence[str] | None = None,
    stratum_population_weights: Mapping[str, float] | None = None,
    filter_target_sep_band: bool = True,
    n_boot: int | None = None,
    seed: int = 20260702,
    alpha: float = 0.05,
    constants: C1Constants = C1Constants(),
) -> dict[str, Any]:
    """Resume tasas pareadas, componentes, IC 95% BCa/CP y diagnosticos sobre conglomerados `physical_pair_id`."""
    n_total_in = len(records)
    if weights is not None and len(weights) != n_total_in:
        raise ValueError("weights debe tener la misma longitud que records.")
    if strata is not None and len(strata) != n_total_in:
        raise ValueError("strata debe tener la misma longitud que records.")

    if filter_target_sep_band:
        keep_idx = [i for i, r in enumerate(records) if r.in_target_sep_band]
    else:
        keep_idx = list(range(n_total_in))

    selected = [records[i] for i in keep_idx]
    w_sub = (
        None
        if weights is None
        else np.asarray([float(weights[i]) for i in keep_idx], dtype=np.float64)
    )
    strata_sub = None if strata is None else [str(strata[i]) for i in keep_idx]
    eff_n_boot = int(constants.s0_bootstrap_resamples if n_boot is None else n_boot)

    def _ci(arr: np.ndarray, offset: int) -> dict[str, Any]:
        return compute_cluster_bootstrap_bca_ci95(
            arr,
            weights=w_sub,
            strata=strata_sub,
            stratum_population_weights=stratum_population_weights,
            n_boot=eff_n_boot,
            seed=int(seed) + offset,
            alpha=alpha,
        )

    any_1 = np.array([r.pair_pass_any_1sec for r in selected], dtype=np.float64)
    any_m = np.array([r.pair_pass_any_multisec for r in selected], dtype=np.float64)
    both_1 = np.array([r.pair_pass_both_1sec for r in selected], dtype=np.float64)
    both_m = np.array([r.pair_pass_both_multisec for r in selected], dtype=np.float64)
    br_1 = np.array([r.brighter_pass_1sec for r in selected], dtype=np.float64)
    br_m = np.array([r.brighter_pass_multisec for r in selected], dtype=np.float64)
    fa_1 = np.array([r.fainter_pass_1sec for r in selected], dtype=np.float64)
    fa_m = np.array([r.fainter_pass_multisec for r in selected], dtype=np.float64)
    nc_1 = np.array([r.n_comp_pass_1sec for r in selected], dtype=np.float64)
    nc_m = np.array([r.n_comp_pass_multisec for r in selected], dtype=np.float64)

    pair_any_1_ci = _ci(any_1, 0)
    pair_any_m_ci = _ci(any_m, 1)
    pair_both_1_ci = _ci(both_1, 2)
    pair_both_m_ci = _ci(both_m, 3)
    brighter_1_ci = _ci(br_1, 4)
    brighter_m_ci = _ci(br_m, 5)
    fainter_1_ci = _ci(fa_1, 6)
    fainter_m_ci = _ci(fa_m, 7)
    n_comp_1_ci = _ci(nc_1, 8)
    n_comp_m_ci = _ci(nc_m, 9)

    if len(selected) == 0:
        w_eff = np.empty(0, dtype=np.float64)
    else:
        _, w_eff, _, _, _, _ = _resolve_effective_cluster_weights(
            n_clusters=len(selected),
            weights=w_sub,
            strata=strata_sub,
            stratum_population_weights=stratum_population_weights,
        )

    br_comps = [r.brighter for r in selected]
    fa_comps = [r.fainter for r in selected]
    all_comps = [*br_comps, *fa_comps]
    w_all_comps = (
        np.empty(0, dtype=np.float64)
        if len(selected) == 0
        else np.concatenate((0.5 * w_eff, 0.5 * w_eff))
    )

    diag_br = _summarize_component_diagnostics(br_comps, w_eff)
    diag_fa = _summarize_component_diagnostics(fa_comps, w_eff)
    diag_all = _summarize_component_diagnostics(all_comps, w_all_comps)

    return {
        "n_clusters": len(selected),
        "n_components": 2 * len(selected),
        "n_eff_kish": float(pair_any_1_ci["n_eff_kish"]),
        "n_boot": eff_n_boot,
        "pair_pass_any": {"1sec": pair_any_1_ci, "multisec": pair_any_m_ci},
        "pair_pass_both": {"1sec": pair_both_1_ci, "multisec": pair_both_m_ci},
        "brighter": {"1sec": brighter_1_ci, "multisec": brighter_m_ci},
        "fainter": {"1sec": fainter_1_ci, "multisec": fainter_m_ci},
        "n_comp": {"1sec": n_comp_1_ci, "multisec": n_comp_m_ci},
        "p_phase_ge_2": diag_all["p_phase_ge_2"],
        "e_n_in": diag_all["e_n_in"],
        "pi_det": diag_all["pi_det"],
        "failure_criteria_rates": diag_all["failure_criteria_rates"],
        "diagnostics": {
            "brighter": diag_br,
            "fainter": diag_fa,
            "all_components": diag_all,
        },
    }


def evaluate_s0_scope_decision(
    global_summary: Mapping[str, Any],
    bin_08_12_summary: Mapping[str, Any] | None = None,
    constants: C1Constants = C1Constants(),
) -> dict[str, Any]:
    """Aplica la regla unica vinculante sobre el IC 95% inferior de `pair_pass_any` en `1sec`."""
    n_global = int(global_summary.get("n_clusters", 0))
    if n_global < 1:
        raise ValueError("global_summary requiere n_clusters >= 1.")

    global_1sec = global_summary["pair_pass_any"]["1sec"]
    global_ci_low = float(global_1sec["ci95_low"])
    global_point = float(global_1sec["point"])
    floor = float(constants.s0_scope_fraction_floor)

    scope_restricted_global_1sec = bool(global_ci_low < floor)

    if bin_08_12_summary is None or int(bin_08_12_summary.get("n_clusters", 0)) == 0:
        scope_restricted_bin_0p80_1p20_1sec: bool | None = None
        bin_point: float | None = None
        bin_ci_low: float | None = None
    else:
        bin_1sec = bin_08_12_summary["pair_pass_any"]["1sec"]
        bin_ci_low = float(bin_1sec["ci95_low"])
        bin_point = float(bin_1sec["point"])
        scope_restricted_bin_0p80_1p20_1sec = bool(bin_ci_low < floor)

    return {
        "scope_restricted_global_1sec": scope_restricted_global_1sec,
        "scope_restricted_bin_0p80_1p20_1sec": scope_restricted_bin_0p80_1p20_1sec,
        "scope_restricted_to_multisector_or_wide": scope_restricted_global_1sec,
        "s0_scope_fraction_floor": floor,
        "global_pair_pass_any_1sec_point": global_point,
        "global_pair_pass_any_1sec_ci95_low": global_ci_low,
        "bin_0p80_1p20_pair_pass_any_1sec_point": bin_point,
        "bin_0p80_1p20_pair_pass_any_1sec_ci95_low": bin_ci_low,
    }
