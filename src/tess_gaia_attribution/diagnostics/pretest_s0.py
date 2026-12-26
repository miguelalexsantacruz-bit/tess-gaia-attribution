"""Pre-prueba S0 de viabilidad geometrica y de poder en Gaia DR4 SIN flujos (Seccion 7.2).

REGLA ESTRICTA (AGENTS.md / Decision 004):
Esta prohibido pasar flujos `f_{k,i}` a la Pre-prueba S0. `evaluate_pair_s0` recibe
unicamente geometria del par, marcas de tiempo, errores formales, angulos de barrido,
bandera `rejected_by_photometry`, nivel de flujo de referencia de catalogo `f0_ref`,
efemerides de 1 sector y multisector, e hiperparametros explicitos `Level1NoiseParams`.
"""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np

from ..config import C1Constants, Level1NoiseParams
from ..level1.ephemeris_grid import build_ephemeris_grid
from ..level1.power import compute_level1_power
from ..level1.scan_mask import compute_geometric_scan_mask
from ..level1.templates import build_eclipse_template
from ..level1.time_scale import gaia_tcb_to_btjd
from ..types import (
    EphemerisMixture,
    GaiaNeighbor,
    S0PairGeometry,
    S0PairRecord,
    S0Summary,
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
