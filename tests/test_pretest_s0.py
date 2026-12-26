"""Pruebas unitarias SINTETICAS de la Pre-prueba S0 sin flujos (Seccion 7.2).

NOTA: Todos los datos empleados en este archivo son explicitamente SINTETICOS.
"""

from __future__ import annotations

import inspect
import numpy as np
import pytest

from tess_gaia_attribution.config import Level1NoiseParams
from tess_gaia_attribution.diagnostics.pretest_s0 import (
    evaluate_pair_s0,
    summarize_pretest_s0,
)
from tess_gaia_attribution.types import (
    EphemerisMixture,
    EphemerisMode,
    GaiaEpochSeries,
    S0PairGeometry,
    S0PairRecord,
)


def test_pretest_s0_strict_flux_free_signature() -> None:
    """Verifica por introspeccion que `evaluate_pair_s0` NO acepta flujos `f_{k,i}`."""
    sig = inspect.signature(evaluate_pair_s0)
    forbidden_substrings = ("flux", "flujo", "f_k", "series")
    for param_name, param in sig.parameters.items():
        lower_name = param_name.lower()
        for bad in forbidden_substrings:
            assert bad not in lower_name, (
                f"Parametro prohibido con flujo en evaluate_pair_s0: {param_name!r}"
            )
        assert param.annotation != GaiaEpochSeries
        assert "GaiaEpochSeries" not in str(param.annotation)

    # Tampoco S0PairGeometry puede tener atributos de flujo observado
    geom_fields = set(S0PairGeometry.__dataclass_fields__.keys())
    for gf in geom_fields:
        assert "flux" not in gf.lower()


def test_pretest_s0_cutoffs_and_five_percent_scope_rule() -> None:
    t0 = 1500.0
    period = 4.0
    d_tess = 0.22

    # Epocas Gaia ~1200 d despues de TESS:
    # - Efemeride de 1 sector (sigma_P = 0.015 d -> deriva B3 > 10*D_eff) pierde fase -> falla 1sec
    # - Efemeride multisector (sigma_P = 2e-5 d) mantiene fase exacta -> pasa multisector
    in_t = t0 + np.array([250, 270, 290, 310, 330], dtype=np.float64) * period
    out_t = t0 + (np.arange(251, 291, dtype=np.float64) + 0.42) * period
    t_btjd = np.sort(np.concatenate((in_t, out_t)))
    n_ep = t_btjd.size

    # PA = pi/2 y psi ~ pi/2 -> Delta_AL = 1.60" > 0.80" -> todas las epocas sobreviven mascara AF
    psi = np.full(n_ep, 0.5 * np.pi, dtype=np.float64) + np.linspace(-0.15, 0.15, n_ep)
    sigma_e_s = np.full(n_ep, 12.0, dtype=np.float64)
    rej = np.zeros(n_ep, dtype=bool)
    f0_ref = 6000.0  # SNR alto para eclipse de referencia delta_G = 0.20

    eph_1sec_lost = EphemerisMixture(
        modes=(EphemerisMode("P", t0, period, np.diag([1e-5, 0.030 ** 2])),),
        d_tess_d=d_tess,
    )
    eph_multisec_good = EphemerisMixture(
        modes=(EphemerisMode("P", t0, period, np.diag([1e-6, (2.0e-5) ** 2])),),
        d_tess_d=d_tess,
    )
    noise = Level1NoiseParams(p_out=0.01, sigma_out=0.08, sigma_jit_inst=0.003, sigma_act=0.002)

    geom_viable = S0PairGeometry(
        pair_id="SYNTH_S0_PAIR_1",
        star_id="SYNTH_S0_A",
        neighbor_id="SYNTH_S0_B",
        sep_arcsec=1.60,
        pa_rad=0.5 * np.pi,
        g_mag_star=12.5,
        g_mag_neighbor=13.0,
        is_synthetic=True,
    )
    rec = evaluate_pair_s0(
        pair_geometry=geom_viable,
        sigma_e_s=sigma_e_s,
        scan_angle_rad=psi,
        rejected_by_photometry=rej,
        f0_ref_e_s=f0_ref,
        eph_1sec=eph_1sec_lost,
        eph_multisec=eph_multisec_good,
        noise_params=noise,
        t_btjd=t_btjd,
        n_mc=200,
        seed=20260710,
    )
    assert rec.in_target_sep_band is True
    assert rec.n_clean == n_ep >= 10
    assert rec.passes_1sec is False
    assert rec.e_n_in_multisec >= 2.0
    assert rec.pi_det_multisec >= 0.50
    assert rec.passes_multisec is True

    # Par con N_clean < 10 -> rechazado en ambas ramas
    rec_few = evaluate_pair_s0(
        pair_geometry=geom_viable,
        sigma_e_s=sigma_e_s[:8],
        scan_angle_rad=psi[:8],
        rejected_by_photometry=rej[:8],
        f0_ref_e_s=f0_ref,
        eph_1sec=eph_multisec_good,
        eph_multisec=eph_multisec_good,
        noise_params=noise,
        t_btjd=t_btjd[:8],
        n_mc=200,
    )
    assert rec_few.n_clean == 8
    assert rec_few.passes_1sec is False
    assert rec_few.passes_multisec is False

    # Regla de corte < 5% sobre una muestra sintetica de 25 pares en [0.80", 2.5"]
    # Caso 1: 1/25 = 4% (< 5%) pasa en 1 sector, 16/25 = 64% pasa en multisector -> restringir alcance
    synth_records_low = [
        S0PairRecord(
            pair_id=f"SYNTH_REC_{i}",
            sep_arcsec=1.4,
            in_target_sep_band=True,
            n_clean=35,
            e_n_in_1sec=2.5 if i == 0 else 0.4,
            pi_det_1sec=0.70 if i == 0 else 0.02,
            passes_1sec=(i == 0),
            e_n_in_multisec=3.2 if i < 16 else 1.1,
            pi_det_multisec=0.82 if i < 16 else 0.20,
            passes_multisec=(i < 16),
            is_synthetic=True,
        )
        for i in range(25)
    ]
    # Par fuera del rango [0.80", 2.5"] debe ignorarse en el denominador de S0
    out_of_band = S0PairRecord(
        pair_id="SYNTH_WIDE",
        sep_arcsec=3.2,
        in_target_sep_band=False,
        n_clean=40,
        e_n_in_1sec=4.0,
        pi_det_1sec=0.95,
        passes_1sec=True,
        e_n_in_multisec=4.0,
        pi_det_multisec=0.98,
        passes_multisec=True,
        is_synthetic=True,
    )
    summary_low = summarize_pretest_s0([*synth_records_low, out_of_band])
    assert summary_low.n_pairs_evaluated == 25
    assert summary_low.frac_pass_1sec == pytest.approx(0.04)
    assert summary_low.frac_pass_multisec == pytest.approx(0.64)
    assert summary_low.scope_restricted_to_multisector_or_wide is True

    # Caso 2: 2/25 = 8% (>= 5%) pasa en 1 sector -> no restringe alcance
    synth_records_ok = list(synth_records_low)
    synth_records_ok[1] = S0PairRecord(
        pair_id="SYNTH_REC_1",
        sep_arcsec=1.4,
        in_target_sep_band=True,
        n_clean=35,
        e_n_in_1sec=2.6,
        pi_det_1sec=0.65,
        passes_1sec=True,
        e_n_in_multisec=3.2,
        pi_det_multisec=0.85,
        passes_multisec=True,
        is_synthetic=True,
    )
    summary_ok = summarize_pretest_s0(synth_records_ok)
    assert summary_ok.frac_pass_1sec == pytest.approx(0.08)
    assert summary_ok.scope_restricted_to_multisector_or_wide is False

    # Soporte para sistemas de contacto / elipsoidales (morphology_m >= 0.5) con perfil plegado normalizado
    ph_tess = np.linspace(0.0, 0.99, 100)
    prof_tess = 0.5 * (1.0 + np.cos(2.0 * np.pi * ph_tess))  # s=1 en fase 0, s=0 en fase 0.5
    rec_morph = evaluate_pair_s0(
        pair_geometry=geom_viable,
        sigma_e_s=sigma_e_s,
        scan_angle_rad=psi,
        rejected_by_photometry=rej,
        f0_ref_e_s=f0_ref,
        eph_1sec=eph_1sec_lost,
        eph_multisec=eph_multisec_good,
        noise_params=noise,
        t_btjd=t_btjd,
        morphology_m=0.75,
        tess_folded_phase=ph_tess,
        tess_folded_profile=prof_tess,
        n_mc=200,
        seed=20260711,
    )
    assert rec_morph.passes_1sec is False
    assert rec_morph.passes_multisec is True
