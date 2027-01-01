"""Pruebas unitarias SINTETICAS de la Pre-prueba S0 sin flujos (Seccion 7.2).

NOTA: Todos los datos empleados en este archivo son explicitamente SINTETICOS.
"""

from __future__ import annotations

import inspect
import numpy as np
import pytest

from scipy.stats import beta as scipy_beta
from scipy.stats import norm as scipy_norm

from tess_gaia_attribution.config import C1Constants, Level1NoiseParams
import tess_gaia_attribution.diagnostics.pretest_s0 as pretest_s0_mod
from tess_gaia_attribution.diagnostics.pretest_s0 import (
    S0_FAILURE_CRITERIA,
    build_stratified_t0_phases_btjd,
    compute_cluster_bootstrap_bca_ci95,
    compute_exact_binomial_fallback_ci95,
    compute_phase_hit_probability,
    deterministic_pair_u_phase,
    evaluate_pair_s0,
    evaluate_physical_pair_multiphase_s0,
    evaluate_s0_scope_decision,
    summarize_pretest_s0,
    summarize_s0_multiphase_subset,
)
from tess_gaia_attribution.level1.templates import TrapezoidalTemplate
from tess_gaia_attribution.types import (
    EphemerisMixture,
    EphemerisMode,
    GaiaEpochSeries,
    S0ComponentMultiPhaseRecord,
    S0PairGeometry,
    S0PairRecord,
    S0PhysicalPairMultiPhaseRecord,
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

    # Introspeccion estricta anti-flujos tambien sobre evaluate_physical_pair_multiphase_s0
    sig_mp = inspect.signature(evaluate_physical_pair_multiphase_s0)
    for param_name, param in sig_mp.parameters.items():
        lower_name = param_name.lower()
        for bad in forbidden_substrings:
            assert bad not in lower_name, (
                f"Parametro prohibido con flujo en evaluate_physical_pair_multiphase_s0: {param_name!r}"
            )
        assert param.annotation != GaiaEpochSeries
        assert "GaiaEpochSeries" not in str(param.annotation)

    for dc_type in (S0ComponentMultiPhaseRecord, S0PhysicalPairMultiPhaseRecord):
        for fname in dc_type.__dataclass_fields__.keys():
            assert "flux" not in fname.lower()
            assert "flujo" not in fname.lower()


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


def test_compute_phase_hit_probability_exact_analytic_cases() -> None:
    """Verifica exactitud de `compute_phase_hit_probability` (M_phase = 50): 0%, 100% y fraccion exacta."""
    period = 1.0
    # Plantilla trapezoidal sintetica con d_eff = 0.22 d y tau = 0.04 d:
    # half_d = 0.11, tau_eff = 0.04 -> s(t) >= 0.5 <=> |dt| <= 0.11 - 0.5*0.04 = 0.09 d
    tmpl = TrapezoidalTemplate(d_eff_d=0.22, tau_d=0.04)

    # 1) Serie limpia vacia -> 0.0 exacto
    assert compute_phase_hit_probability(np.empty(0), period, tmpl, m_phase=50) == 0.0

    # 2) Una sola epoca limpia (< min_hits = 2) -> 0% exacto
    assert compute_phase_hit_probability(np.array([0.50]), period, tmpl, m_phase=50) == 0.0

    # 3) Cobertura uniforme densa (dos ciclos completos con paso 0.05 d < 0.09 d) -> 100% exacto
    t_dense = np.arange(0.0, 2.0, 0.05, dtype=np.float64)
    assert compute_phase_hit_probability(t_dense, period, tmpl, m_phase=50) == 1.0

    # 4) Fraccion intermedia analitica exacta con M_phase = 50:
    #    Dos epocas en exactamente la misma fase (0.50 y 1.50 d): para t0_k = k / 50 (k = 0..49),
    #    ambas golpean simultaneamente (N_in = 2 >= 2) ssi |0.50 - k/50| <= 0.09 <=> |25 - k| <= 4.5
    #    <=> k in {21, 22, 23, 24, 25, 26, 27, 28, 29} -> exactamente 9 / 50 = 0.18
    t_two_aligned = np.array([0.50, 1.50], dtype=np.float64)
    p_hit = compute_phase_hit_probability(t_two_aligned, period, tmpl, m_phase=50)
    assert p_hit == pytest.approx(9.0 / 50.0, abs=1e-15)


def test_multiphase_paired_s0_shared_phases_inequalities_and_delta_g(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifica M_T0=16 fases compartidas, desigualdades pareadas, llamada unica por componente y delta_g."""
    phys_id = "SYNTH_GDR4_PAIR_MULTIPHASE_01"
    period = 3.0
    anchor = 1800.0

    u_val = deterministic_pair_u_phase(phys_id)
    assert 0.0 <= u_val < 1.0
    assert deterministic_pair_u_phase(phys_id) == u_val

    t0_expected = build_stratified_t0_phases_btjd(phys_id, period, anchor, m_t0=16)
    assert t0_expected.shape == (16,)
    np.testing.assert_allclose(np.diff(t0_expected), np.full(15, period / 16.0), atol=1e-12)
    assert float(t0_expected[0]) >= anchor
    assert float(t0_expected[-1]) < anchor + period

    # Espiar que compute_geometric_scan_mask y compute_phase_hit_probability se llamen 1 vez por componente
    scan_calls = 0
    orig_scan = pretest_s0_mod.compute_geometric_scan_mask

    def _spy_scan(*args: object, **kwargs: object) -> object:
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan(*args, **kwargs)  # type: ignore[arg-type]

    phase_calls = 0
    orig_phase = pretest_s0_mod.compute_phase_hit_probability

    def _spy_phase(*args: object, **kwargs: object) -> float:
        nonlocal phase_calls
        phase_calls += 1
        return orig_phase(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pretest_s0_mod, "compute_geometric_scan_mask", _spy_scan)
    monkeypatch.setattr(pretest_s0_mod, "compute_phase_hit_probability", _spy_phase)

    # Construir par sintetico en theta = 1.40" (ambos >= 1.15") donde brighter y fainter cubren
    # subconjuntos parcialmente complementarios de las 16 fases T0_m (~60 d despues de TESS -> B1 en 1sec)
    def _make_component_epochs(target_phase_indices: list[int]) -> np.ndarray:
        in_epochs: list[float] = []
        for c_off in (15, 18, 21):
            for m_i in target_phase_indices:
                in_epochs.append(float(t0_expected[m_i]) + float(c_off) * period)
        # Epocas de linea base espaciadas sobre todos los ciclos para estabilizar f0
        base_epochs = anchor + np.linspace(45.13, 72.87, 18)
        return np.sort(np.concatenate((np.asarray(in_epochs, dtype=np.float64), base_epochs)))

    t_br = _make_component_epochs([0, 1, 2, 3, 4, 5])
    t_fa = _make_component_epochs([4, 5, 6, 7, 8])

    psi_br = np.full(t_br.size, 0.5 * np.pi, dtype=np.float64)
    psi_fa = np.full(t_fa.size, -0.5 * np.pi, dtype=np.float64)
    sig_br = np.full(t_br.size, 10.0, dtype=np.float64)
    sig_fa = np.full(t_fa.size, 10.0, dtype=np.float64)
    rej_br = np.zeros(t_br.size, dtype=bool)
    rej_fa = np.zeros(t_fa.size, dtype=bool)

    geom_br = S0PairGeometry(
        pair_id=f"{phys_id}_brighter",
        star_id="SYNTH_MP_BR",
        neighbor_id="SYNTH_MP_FA",
        sep_arcsec=1.40,
        pa_rad=0.5 * np.pi,
        g_mag_star=12.4,
        g_mag_neighbor=13.6,
        is_synthetic=True,
    )
    geom_fa = S0PairGeometry(
        pair_id=f"{phys_id}_fainter",
        star_id="SYNTH_MP_FA",
        neighbor_id="SYNTH_MP_BR",
        sep_arcsec=1.40,
        pa_rad=-0.5 * np.pi,
        g_mag_star=13.6,
        g_mag_neighbor=12.4,
        is_synthetic=True,
    )
    noise = Level1NoiseParams(p_out=0.01, sigma_out=0.08, sigma_jit_inst=0.002, sigma_act=0.001)

    rec = evaluate_physical_pair_multiphase_s0(
        physical_pair_id=phys_id,
        brighter_geometry=geom_br,
        brighter_sigma_e_s=sig_br,
        brighter_scan_angle_rad=psi_br,
        brighter_rejected_by_photometry=rej_br,
        brighter_f0_ref_e_s=6000.0,
        fainter_geometry=geom_fa,
        fainter_sigma_e_s=sig_fa,
        fainter_scan_angle_rad=psi_fa,
        fainter_rejected_by_photometry=rej_fa,
        fainter_f0_ref_e_s=4500.0,
        noise_params=noise,
        brighter_t_btjd=t_br,
        fainter_t_btjd=t_fa,
        sector_mid_btjd=anchor,
        t_exp_tess_d=10.0 / 1440.0,
        period_d=period,
        duty_cycle=0.04,
        m_t0=16,
        m_phase=50,
        n_mc=60,
        seed=20260720,
    )

    assert scan_calls == 2
    assert phase_calls == 2
    assert rec.m_t0 == 16
    np.testing.assert_array_equal(rec.t0_phases_btjd, t0_expected)
    np.testing.assert_array_equal(rec.brighter.t0_phases_btjd, rec.fainter.t0_phases_btjd)
    assert rec.brighter.window_class == "2D_G_le_13"
    assert rec.fainter.window_class == "1D_G_gt_13"

    # Desigualdades estrictas pareadas sobre las mismas 16 fases
    assert rec.pair_pass_any_1sec > max(rec.brighter_pass_1sec, rec.fainter_pass_1sec)
    assert min(rec.brighter_pass_1sec, rec.fainter_pass_1sec) > rec.pair_pass_both_1sec
    assert rec.n_comp_pass_1sec == pytest.approx(
        0.5 * (rec.brighter_pass_1sec + rec.fainter_pass_1sec)
    )
    assert rec.pair_pass_any_multisec >= max(rec.brighter_pass_multisec, rec.fainter_pass_multisec)
    assert min(rec.brighter_pass_multisec, rec.fainter_pass_multisec) >= rec.pair_pass_both_multisec
    assert sum(rec.brighter.failure_fractions_1sec.values()) == pytest.approx(1.0)
    assert sum(rec.fainter.failure_fractions_multisec.values()) == pytest.approx(1.0)

    # Par asimetrico en theta = 1.00": brighter (2D) cae por "unresolved_2d", fainter (1D) es evaluable
    geom_br_1p0 = S0PairGeometry(
        pair_id="SYNTH_ASYM_1P0_BR",
        star_id="SYNTH_BR_1P0",
        neighbor_id="SYNTH_FA_1P0",
        sep_arcsec=1.00,
        pa_rad=0.5 * np.pi,
        g_mag_star=12.0,
        g_mag_neighbor=13.5,
        is_synthetic=True,
    )
    geom_fa_1p0 = S0PairGeometry(
        pair_id="SYNTH_ASYM_1P0_FA",
        star_id="SYNTH_FA_1P0",
        neighbor_id="SYNTH_BR_1P0",
        sep_arcsec=1.00,
        pa_rad=-0.5 * np.pi,
        g_mag_star=13.5,
        g_mag_neighbor=12.0,
        is_synthetic=True,
    )
    rec_asym = evaluate_physical_pair_multiphase_s0(
        physical_pair_id=phys_id,
        brighter_geometry=geom_br_1p0,
        brighter_sigma_e_s=sig_br,
        brighter_scan_angle_rad=psi_br,
        brighter_rejected_by_photometry=rej_br,
        brighter_f0_ref_e_s=6000.0,
        fainter_geometry=geom_fa_1p0,
        fainter_sigma_e_s=sig_fa,
        fainter_scan_angle_rad=psi_fa,
        fainter_rejected_by_photometry=rej_fa,
        fainter_f0_ref_e_s=4500.0,
        noise_params=noise,
        brighter_t_btjd=t_br,
        fainter_t_btjd=t_fa,
        sector_mid_btjd=anchor,
        period_d=period,
        m_t0=16,
        n_mc=60,
    )
    assert rec_asym.in_target_sep_band is True
    assert rec_asym.brighter.unresolved_gaia_pair is True
    assert rec_asym.brighter.failure_fractions_1sec["unresolved_2d"] == 1.0
    assert rec_asym.fainter.unresolved_gaia_pair is False
    assert rec_asym.pair_pass_any_multisec == pytest.approx(rec_asym.fainter_pass_multisec)
    assert rec_asym.pair_pass_both_multisec == 0.0

    # Coherencia de delta_g: con SNR moderado, delta_g = 0.05 reduce Pi_det frente a delta_g = 0.20
    sig_mod = np.full(t_fa.size, 95.0, dtype=np.float64)
    rec_dg005 = evaluate_physical_pair_multiphase_s0(
        physical_pair_id=phys_id,
        brighter_geometry=geom_br_1p0,
        brighter_sigma_e_s=sig_br,
        brighter_scan_angle_rad=psi_br,
        brighter_rejected_by_photometry=rej_br,
        brighter_f0_ref_e_s=6000.0,
        fainter_geometry=geom_fa_1p0,
        fainter_sigma_e_s=sig_mod,
        fainter_scan_angle_rad=psi_fa,
        fainter_rejected_by_photometry=rej_fa,
        fainter_f0_ref_e_s=2000.0,
        noise_params=noise,
        brighter_t_btjd=t_br,
        fainter_t_btjd=t_fa,
        sector_mid_btjd=anchor,
        period_d=period,
        delta_g=0.05,
        m_t0=4,
        n_mc=80,
        seed=20260725,
    )
    rec_dg020 = evaluate_physical_pair_multiphase_s0(
        physical_pair_id=phys_id,
        brighter_geometry=geom_br_1p0,
        brighter_sigma_e_s=sig_br,
        brighter_scan_angle_rad=psi_br,
        brighter_rejected_by_photometry=rej_br,
        brighter_f0_ref_e_s=6000.0,
        fainter_geometry=geom_fa_1p0,
        fainter_sigma_e_s=sig_mod,
        fainter_scan_angle_rad=psi_fa,
        fainter_rejected_by_photometry=rej_fa,
        fainter_f0_ref_e_s=2000.0,
        noise_params=noise,
        brighter_t_btjd=t_br,
        fainter_t_btjd=t_fa,
        sector_mid_btjd=anchor,
        period_d=period,
        delta_g=0.20,
        m_t0=4,
        n_mc=80,
        seed=20260725,
    )
    assert rec_dg005.delta_g == pytest.approx(0.05)
    assert rec_dg020.delta_g == pytest.approx(0.20)
    assert rec_dg020.fainter.pi_det_multisec_mean > rec_dg005.fainter.pi_det_multisec_mean


def _make_synthetic_multiphase_record(
    idx: int,
    sep_arcsec: float,
    br_passes_1sec: int,
    fa_passes_1sec: int,
    overlap_1sec: int,
    passes_multisec: int = 12,
    m_t0: int = 16,
) -> S0PhysicalPairMultiPhaseRecord:
    """Construye un `S0PhysicalPairMultiPhaseRecord` SINTETICO determinista para pruebas de resumen/BCa."""
    t0s = np.linspace(1800.0, 1802.8, m_t0)
    br_1 = np.zeros(m_t0, dtype=bool)
    fa_1 = np.zeros(m_t0, dtype=bool)
    br_1[:br_passes_1sec] = True
    # Colocar `overlap_1sec` coincidencias con brighter y el resto disjunto
    if overlap_1sec > 0:
        fa_1[:overlap_1sec] = True
    rem_fa = fa_passes_1sec - overlap_1sec
    if rem_fa > 0:
        fa_1[br_passes_1sec : br_passes_1sec + rem_fa] = True

    br_m = np.zeros(m_t0, dtype=bool)
    br_m[:passes_multisec] = True
    fa_m = br_m.copy()

    def _comp(role: str, p1: np.ndarray, pm: np.ndarray) -> S0ComponentMultiPhaseRecord:
        f1 = tuple("pass" if b else "regime_b3" for b in p1.tolist())
        fm = tuple("pass" if b else "pi_det_lt_0p5" for b in pm.tolist())
        ff1 = {c: float(sum(1 for x in f1 if x == c)) / float(m_t0) for c in S0_FAILURE_CRITERIA}
        ffm = {c: float(sum(1 for x in fm if x == c)) / float(m_t0) for c in S0_FAILURE_CRITERIA}
        return S0ComponentMultiPhaseRecord(
            pair_id=f"SYNTH_PAIR_{idx}_{role}",
            star_id=f"SYNTH_STAR_{idx}_{role}",
            neighbor_id=f"SYNTH_NB_{idx}_{role}",
            component_role="brighter" if role == "brighter" else "fainter",
            sep_arcsec=sep_arcsec,
            g_mag_star=12.2 if role == "brighter" else 13.8,
            g_mag_neighbor=13.8 if role == "brighter" else 12.2,
            window_class="2D_G_le_13" if role == "brighter" else "1D_G_gt_13",
            gaia_min_sep_applied_arcsec=1.15 if role == "brighter" else 0.80,
            n_total=40,
            n_valid_photometry=38,
            n_clean=30,
            unresolved_gaia_pair=False,
            p_phase_ge_2=0.70,
            m_t0=m_t0,
            t0_phases_btjd=t0s,
            e_n_in_1sec_by_phase=np.where(p1, 2.5, 0.5),
            pi_det_1sec_by_phase=np.where(p1, 0.80, 0.02),
            passes_1sec_by_phase=p1,
            regime_b3_1sec_by_phase=~p1,
            failure_1sec_by_phase=f1,
            e_n_in_multisec_by_phase=np.where(pm, 3.0, 1.5),
            pi_det_multisec_by_phase=np.where(pm, 0.85, 0.30),
            passes_multisec_by_phase=pm,
            regime_b3_multisec_by_phase=np.zeros(m_t0, dtype=bool),
            failure_multisec_by_phase=fm,
            pass_rate_1sec=float(np.mean(p1)),
            pass_rate_multisec=float(np.mean(pm)),
            e_n_in_1sec_mean=float(np.mean(np.where(p1, 2.5, 0.5))),
            e_n_in_1sec_median=float(np.median(np.where(p1, 2.5, 0.5))),
            pi_det_1sec_mean=float(np.mean(np.where(p1, 0.80, 0.02))),
            pi_det_1sec_median=float(np.median(np.where(p1, 0.80, 0.02))),
            e_n_in_multisec_mean=float(np.mean(np.where(pm, 3.0, 1.5))),
            e_n_in_multisec_median=float(np.median(np.where(pm, 3.0, 1.5))),
            pi_det_multisec_mean=float(np.mean(np.where(pm, 0.85, 0.30))),
            pi_det_multisec_median=float(np.median(np.where(pm, 0.85, 0.30))),
            regime_b3_rate_1sec=float(np.mean(~p1)),
            regime_b3_rate_multisec=0.0,
            failure_fractions_1sec=ff1,
            failure_fractions_multisec=ffm,
            is_synthetic=True,
        )

    br_c = _comp("brighter", br_1, br_m)
    fa_c = _comp("fainter", fa_1, fa_m)
    any_1 = br_1 | fa_1
    both_1 = br_1 & fa_1
    any_m = br_m | fa_m
    both_m = br_m & fa_m
    return S0PhysicalPairMultiPhaseRecord(
        physical_pair_id=f"SYNTH_CLUSTER_{idx}",
        sep_arcsec=sep_arcsec,
        in_target_sep_band=bool(0.80 <= sep_arcsec <= 2.50),
        period_d=3.0,
        duty_cycle=0.04,
        delta_g=0.20,
        m_t0=m_t0,
        t0_phases_btjd=t0s,
        brighter=br_c,
        fainter=fa_c,
        pair_pass_any_1sec_by_phase=any_1,
        pair_pass_both_1sec_by_phase=both_1,
        pair_pass_any_multisec_by_phase=any_m,
        pair_pass_both_multisec_by_phase=both_m,
        pair_pass_any_1sec=float(np.mean(any_1)),
        pair_pass_both_1sec=float(np.mean(both_1)),
        brighter_pass_1sec=br_c.pass_rate_1sec,
        fainter_pass_1sec=fa_c.pass_rate_1sec,
        n_comp_pass_1sec=0.5 * (br_c.pass_rate_1sec + fa_c.pass_rate_1sec),
        pair_pass_any_multisec=float(np.mean(any_m)),
        pair_pass_both_multisec=float(np.mean(both_m)),
        brighter_pass_multisec=br_c.pass_rate_multisec,
        fainter_pass_multisec=fa_c.pass_rate_multisec,
        n_comp_pass_multisec=0.5 * (br_c.pass_rate_multisec + fa_c.pass_rate_multisec),
        is_synthetic=True,
    )


def test_cluster_bootstrap_bca_poststratification_fallbacks_and_scope_rule() -> None:
    """Verifica BCa (B=2000), reproducibilidad, post-estratificacion, respaldo CP/Wilson y regla < 0.05."""
    rng = np.random.default_rng(20261228)

    # 1) Reproducibilidad exacta con semilla fija y B = 2000
    vals = rng.integers(0, 17, size=80).astype(np.float64) / 16.0
    ci_a = compute_cluster_bootstrap_bca_ci95(vals, n_boot=2000, seed=20260702)
    ci_b = compute_cluster_bootstrap_bca_ci95(vals, n_boot=2000, seed=20260702)
    assert ci_a == ci_b
    assert ci_a["ci_method"] == "cluster_bca"
    assert ci_a["n_clusters"] == 80
    assert ci_a["n_eff_kish"] == pytest.approx(80.0)
    assert ci_a["n_boot"] == 2000
    assert 0.0 <= ci_a["ci95_low"] < ci_a["point"] < ci_a["ci95_high"] <= 1.0

    # 2) Recuperacion exacta de media post-estratificada con pesos inversos + estrato singleton (n_h == 1)
    v_strat = np.array([0.10, 0.20, 0.30, 0.70, 0.90, 0.50], dtype=np.float64)
    w_inv = np.array([1.0, 2.0, 1.0, 3.0, 1.0, 4.0], dtype=np.float64)
    strata = ["low_b", "low_b", "low_b", "high_b", "high_b", "mid_b_singleton"]
    # Pesos poblacionales no normalizados (60, 30, 10 -> W = 0.60, 0.30, 0.10)
    pop_w = {"low_b": 60.0, "high_b": 30.0, "mid_b_singleton": 10.0, "unused_stratum": 999.0}

    mu_low = (1.0 * 0.10 + 2.0 * 0.20 + 1.0 * 0.30) / 4.0  # 0.20
    mu_high = (3.0 * 0.70 + 1.0 * 0.90) / 4.0  # 0.75
    mu_mid = 0.50
    expected_post_mean = 0.60 * mu_low + 0.30 * mu_high + 0.10 * mu_mid  # 0.395

    ci_post = compute_cluster_bootstrap_bca_ci95(
        v_strat,
        weights=w_inv,
        strata=strata,
        stratum_population_weights=pop_w,
        n_boot=2000,
        seed=20260702,
    )
    assert ci_post["ci_method"] == "cluster_bca"
    assert ci_post["point"] == pytest.approx(expected_post_mean, abs=1e-12)
    assert ci_post["ci95_low"] <= ci_post["point"] <= ci_post["ci95_high"]

    # Verificar n_eff_kish con pesos compuestos tilde_w
    tilde_w = np.array(
        [0.60 * 0.25, 0.60 * 0.50, 0.60 * 0.25, 0.30 * 0.75, 0.30 * 0.25, 0.10 * 1.0],
        dtype=np.float64,
    )
    assert ci_post["n_eff_kish"] == pytest.approx(1.0 / float(np.sum(tilde_w ** 2)), rel=1e-12)

    # 3) Respaldo exacto Clopper-Pearson y Wilson en 0/n y n/n (y n_eff <= 0)
    fb_empty = compute_exact_binomial_fallback_ci95(0.0, 0.0)
    assert fb_empty == {
        "clopper_pearson_low": 0.0,
        "clopper_pearson_high": 1.0,
        "wilson_low": 0.0,
        "wilson_high": 1.0,
    }

    z975_sq = float(scipy_norm.ppf(0.975) ** 2)
    ci_zero = compute_cluster_bootstrap_bca_ci95(np.zeros(50, dtype=np.float64), n_boot=2000)
    assert ci_zero["ci_method"] == "clopper_pearson_fallback"
    assert ci_zero["point"] == 0.0
    assert ci_zero["ci95_low"] == 0.0
    assert ci_zero["ci95_high"] == pytest.approx(float(scipy_beta.ppf(0.975, 1.0, 50.0)), rel=1e-12)
    assert ci_zero["wilson_ci95"][0] == 0.0
    assert ci_zero["wilson_ci95"][1] == pytest.approx(z975_sq / (50.0 + z975_sq), rel=1e-12)

    ci_one = compute_cluster_bootstrap_bca_ci95(np.ones(50, dtype=np.float64), n_boot=2000)
    assert ci_one["ci_method"] == "clopper_pearson_fallback"
    assert ci_one["point"] == 1.0
    assert ci_one["ci95_high"] == 1.0
    assert ci_one["ci95_low"] == pytest.approx(float(scipy_beta.ppf(0.025, 50.0, 1.0)), rel=1e-12)
    assert ci_one["wilson_ci95"][1] == 1.0
    assert ci_one["wilson_ci95"][0] == pytest.approx(50.0 / (50.0 + z975_sq), rel=1e-12)

    # 4) Disparo exacto de scope_restricted_global_1sec y scope_restricted_bin_0p80_1p20_1sec
    #    UNICAMENTE por pair_pass_any["1sec"]["ci95_low"] < 0.05:
    #
    # Caso A: media puntual global = 3/50 = 0.06 (>= 0.05), pero IC 95% inferior < 0.05 -> RESTRINGE
    recs_case_a = [
        _make_synthetic_multiphase_record(
            i,
            sep_arcsec=1.00 if i < 20 else 1.60,
            br_passes_1sec=(16 if i >= 47 else 0),
            fa_passes_1sec=(16 if i >= 47 else 0),
            overlap_1sec=(16 if i >= 47 else 0),
        )
        for i in range(50)
    ]
    glob_a = summarize_s0_multiphase_subset(recs_case_a, n_boot=2000, seed=20260702)
    bin_a = summarize_s0_multiphase_subset(
        [r for r in recs_case_a if 0.80 <= r.sep_arcsec < 1.20],
        n_boot=2000,
        seed=20260702,
    )
    assert glob_a["pair_pass_any"]["1sec"]["point"] == pytest.approx(0.06)
    assert glob_a["pair_pass_any"]["1sec"]["ci95_low"] < 0.05
    assert bin_a["pair_pass_any"]["1sec"]["ci_method"] == "clopper_pearson_fallback"
    dec_a = evaluate_s0_scope_decision(glob_a, bin_a, C1Constants())
    assert dec_a["scope_restricted_global_1sec"] is True
    assert dec_a["scope_restricted_bin_0p80_1p20_1sec"] is True
    assert dec_a["scope_restricted_to_multisector_or_wide"] is True

    # Caso B: brighter = 0.00 en TODOS los pares (ci95_low = 0.0 < 0.05) y pair_pass_both = 0.00,
    #         pero fainter pasa en 15/60 = 25% de los pares -> pair_pass_any tiene ci95_low > 0.05 -> NO restringe!
    recs_case_b = [
        _make_synthetic_multiphase_record(
            i,
            sep_arcsec=1.50,
            br_passes_1sec=0,
            fa_passes_1sec=(16 if i < 15 else 0),
            overlap_1sec=0,
        )
        for i in range(60)
    ]
    glob_b = summarize_s0_multiphase_subset(recs_case_b, n_boot=2000, seed=20260702)
    empty_bin_b = summarize_s0_multiphase_subset(
        [r for r in recs_case_b if 0.80 <= r.sep_arcsec < 1.20],
        n_boot=2000,
        seed=20260702,
    )
    assert glob_b["brighter"]["1sec"]["point"] == 0.0
    assert glob_b["pair_pass_both"]["1sec"]["point"] == 0.0
    assert glob_b["pair_pass_any"]["1sec"]["ci95_low"] > 0.05
    dec_b = evaluate_s0_scope_decision(glob_b, empty_bin_b, C1Constants())
    assert dec_b["scope_restricted_global_1sec"] is False
    assert dec_b["scope_restricted_bin_0p80_1p20_1sec"] is None
    assert dec_b["scope_restricted_to_multisector_or_wide"] is False


def test_compute_level1_power_refutation_flag_bit_identical_detection() -> None:
    """Verifica que compute_refutation=False conserva pi_det y metricas bit a bit identicas (SINTETICO)."""
    from tess_gaia_attribution.level1.ephemeris_grid import build_ephemeris_grid
    from tess_gaia_attribution.level1.power import compute_level1_power

    t0 = 1800.0
    period = 3.0
    d_tess = 0.15
    in_t = t0 + np.array([10, 14, 18, 22], dtype=np.float64) * period
    ramp_t = in_t + 0.065
    out_t = t0 + (np.arange(10, 34, dtype=np.float64) + 0.45) * period
    t_clean = np.sort(np.concatenate((in_t, ramp_t, out_t)))
    sigma_clean = np.full(t_clean.size, 12.0, dtype=np.float64)
    f0_ref = 6500.0

    eph_mix = EphemerisMixture(
        modes=(EphemerisMode("P", t0, period, np.diag([(1.5e-3) ** 2, (2.0e-5) ** 2])),),
        d_tess_d=d_tess,
        t_exp_tess_d=10.0 / 1440.0,
    )
    grid = build_ephemeris_grid(mixture=eph_mix, t_gaia_clean_btjd=t_clean)
    tmpl = TrapezoidalTemplate(d_eff_d=d_tess, tau_d=0.03)
    noise = Level1NoiseParams(
        p_out=0.03,
        sigma_out=0.10,
        sigma_jit_inst=0.003,
        sigma_act=0.002,
    )

    res_true = compute_level1_power(
        t_clean_btjd=t_clean,
        sigma_clean_e_s=sigma_clean,
        f0_ref_e_s=f0_ref,
        ephemeris_grid=grid,
        template=tmpl,
        delta_g=0.20,
        noise_params=noise,
        n_mc=150,
        seed=20261231,
        compute_refutation=True,
    )
    res_false = compute_level1_power(
        t_clean_btjd=t_clean,
        sigma_clean_e_s=sigma_clean,
        f0_ref_e_s=f0_ref,
        ephemeris_grid=grid,
        template=tmpl,
        delta_g=0.20,
        noise_params=noise,
        n_mc=150,
        seed=20261231,
        compute_refutation=False,
    )

    assert res_true.pi_ref > 0.80
    assert res_true.can_refute is True

    assert res_false.pi_det == res_true.pi_det
    assert res_false.e_n_in_clean == res_true.e_n_in_clean
    assert res_false.snr_g_median == res_true.snr_g_median
    assert res_false.snr_g_mean == res_true.snr_g_mean
    assert res_false.n_eff == res_true.n_eff
    assert res_false.lacks_power is res_true.lacks_power
    assert res_false.gaia_phase_lost is res_true.gaia_phase_lost
    assert res_false.pi_ref == 0.0
    assert res_false.can_refute is False


def _direct_reference_batch_mc_ln_bf_fixed_depth(
    flux_mc: np.ndarray,
    sigma_clean: np.ndarray,
    f0_ref: float,
    s_mat: np.ndarray,
    eph_weights: np.ndarray,
    delta_g: float,
    noise_params: Level1NoiseParams,
) -> np.ndarray:
    """Referencia directa SINTETICA sin deduplicacion de `_batch_mc_ln_bf_fixed_depth`."""
    from numpy.polynomial.legendre import leggauss
    from scipy.sparse import csr_matrix
    from scipy.special import logsumexp
    from tess_gaia_attribution.level1.likelihood import (
        _build_half_normal_quadrature,
        _epoch_mixture_logpdf,
    )

    m_mc, _ = flux_mc.shape
    row_has_transit = np.any(s_mat > 0.0, axis=1)
    if not np.any(row_has_transit) or delta_g <= 0.0:
        return np.zeros(m_mc, dtype=np.float64)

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
    f0_vec = ff0.ravel()
    jit_sq_vec = (noise_params.sigma_jit_inst ** 2) + (jja.ravel() ** 2)
    w_nuis = (w_f0[:, None] * jit_weights[None, :]).ravel()
    log_w_nuis = np.log(w_nuis / float(np.sum(w_nuis)))
    k_nuis = f0_vec.size

    var_ke = (sigma_clean[None, :] ** 2) + ((f0_vec[:, None] ** 2) * jit_sq_vec[:, None])
    ll_const_mke = _epoch_mixture_logpdf(
        flux=flux_mc[:, None, :],
        mu=f0_vec[None, :, None],
        var_in=var_ke[None, :, :],
        f0=f0_vec[None, :, None],
        p_out=noise_params.p_out,
        sigma_out=noise_params.sigma_out,
    )
    ll_const_mk = np.sum(ll_const_mke, axis=2)
    ln_l1_const_m = logsumexp(ll_const_mk + log_w_nuis[None, :], axis=1)

    hit_rows = np.where(row_has_transit)[0]
    s_hit = s_mat[hit_rows]
    local_g, col_e = np.nonzero(s_hit > 0.0)
    s_nz = s_hit[local_g, col_e]
    n_nz = s_nz.size
    inc_mat_t = csr_matrix(
        (np.ones(n_nz, dtype=np.float64), (local_g, np.arange(n_nz, dtype=np.int64))),
        shape=(hit_rows.size, n_nz),
    )
    log_w_hit = np.log(eph_weights[hit_rows])
    w_empty = float(np.sum(eph_weights[~row_has_transit]))

    flux_nzm = np.ascontiguousarray(flux_mc[:, col_e].T)
    ll_hit_mk = np.empty((m_mc, k_nuis), dtype=np.float64)
    for k_idx in range(k_nuis):
        f0_k = float(f0_vec[k_idx])
        mu_nz = f0_k * (1.0 - float(delta_g) * s_nz)
        var_nz = var_ke[k_idx, col_e]
        ll_var_nzm = _epoch_mixture_logpdf(
            flux=flux_nzm,
            mu=mu_nz[:, None],
            var_in=var_nz[:, None],
            f0=np.asarray(f0_k, dtype=np.float64),
            p_out=noise_params.p_out,
            sigma_out=noise_params.sigma_out,
        )
        ll_const_nzm = ll_const_mke[:, k_idx, col_e].T
        diff_nzm = np.ascontiguousarray(ll_var_nzm - ll_const_nzm)
        delta_ll_gm = inc_mat_t.dot(diff_nzm)
        weighted_gm = delta_ll_gm + log_w_hit[:, None]
        max_m = np.max(weighted_gm, axis=0)
        lse_delta_m = max_m + np.log(np.sum(np.exp(weighted_gm - max_m[None, :]), axis=0))
        ll_hit_mk[:, k_idx] = ll_const_mk[:, k_idx] + lse_delta_m

    if w_empty > 0.0:
        ll_tot_mk = np.logaddexp(np.log(w_empty) + ll_const_mk, ll_hit_mk)
    else:
        ll_tot_mk = ll_hit_mk
    ln_l1_var_m = logsumexp(ll_tot_mk + log_w_nuis[None, :], axis=1)
    return ln_l1_var_m - ln_l1_const_m


@pytest.mark.parametrize("p_out_val", [0.0, 0.05])
def test_batch_mc_ln_bf_fixed_depth_dedup_equivalence_flat_and_ramp(
    p_out_val: float,
) -> None:
    """Verifica equivalencia numerica (atol <= 1e-12) frente a referencia sin deduplicacion (SINTETICO)."""
    from tess_gaia_attribution.level1.power import _batch_mc_ln_bf_fixed_depth

    rng = np.random.default_rng(20261231)
    period = 2.5
    # Plantilla trapezoidal con fondo plano amplio y rampas (d_eff=0.20, tau=0.05 -> plano |dt|<=0.075, rampa 0.075<|dt|<0.125)
    tmpl = TrapezoidalTemplate(d_eff_d=0.20, tau_d=0.05)

    # Grilla de 48 nodos de efemerides alrededor de t0=100.0 + un modo sin transito en t0=100.60 (w_empty > 0)
    t_mid_hit = 100.0 + np.linspace(-0.04, 0.04, 42, dtype=np.float64)
    t_mid_miss = np.full(6, 100.60, dtype=np.float64)
    t_mid_nodes = np.concatenate((t_mid_hit, t_mid_miss))
    period_nodes = np.concatenate(
        (
            period + np.linspace(-1.0e-5, 1.0e-5, 42, dtype=np.float64),
            np.full(6, period, dtype=np.float64),
        )
    )
    raw_w = rng.uniform(0.5, 2.0, size=t_mid_nodes.size)
    eph_weights = raw_w / float(np.sum(raw_w))

    # Epocas limpias SINTETICAS: caen en fondo plano (s == 1), en rampa (0 < s < 1) y fuera de transito (s == 0)
    t_flat = np.array([100.00, 100.01 + 2.0 * period, 99.99 + 5.0 * period], dtype=np.float64)
    t_ramp = np.array([100.095 + 1.0 * period, 99.905 + 3.0 * period], dtype=np.float64)
    t_out = 100.0 + (np.arange(0, 22, dtype=np.float64) + 0.50) * period
    t_clean = np.sort(np.concatenate((t_flat, t_ramp, t_out)))

    s_mat = np.atleast_2d(tmpl.evaluate(t_clean, t_mid_nodes, period_nodes))
    assert np.any(s_mat == 1.0), "Debe haber visitas en fondo plano s == 1.0"
    assert np.any((s_mat > 0.0) & (s_mat < 1.0)), "Debe haber visitas en rampa 0 < s < 1"
    assert np.any(np.all(s_mat == 0.0, axis=1)), "Debe haber filas vacias con s == 0"

    f0_ref = 5000.0
    delta_g = 0.20
    n_clean = t_clean.size
    m_mc = 96
    sigma_clean = rng.uniform(55.0, 95.0, size=n_clean)

    noise = Level1NoiseParams(
        p_out=float(p_out_val),
        sigma_out=0.12,
        sigma_jit_inst=0.003,
        sigma_act=0.002,
    )
    # Verificar que existen visitas repetidas en fondo plano para activar deduplicacion (N_uniq < N_nz)
    s_hit_chk = s_mat[np.any(s_mat > 0.0, axis=1)]
    _, col_chk = np.nonzero(s_hit_chk > 0.0)
    s_nz_chk = s_hit_chk[s_hit_chk > 0.0]
    uniq_chk = np.unique(
        np.rec.fromarrays([col_chk.astype(np.int64), s_nz_chk], names="c,s")
    )
    assert uniq_chk.size < s_nz_chk.size

    # Mezcla de realizaciones sinteticas bajo H_k y H_0 siguiendo noise_params (incluyendo outliers si p_out > 0)
    drawn_rows = rng.integers(0, s_mat.shape[0], size=m_mc)
    mu_mc = f0_ref * (1.0 - delta_g * s_mat[drawn_rows])
    mu_mc[m_mc // 2 :] = f0_ref
    is_out = rng.random((m_mc, n_clean)) < p_out_val
    flux_in = mu_mc + rng.normal(0.0, 1.0, size=(m_mc, n_clean)) * np.sqrt(
        sigma_clean[None, :] ** 2 + (f0_ref * 0.0035) ** 2
    )
    flux_out = f0_ref + rng.normal(0.0, f0_ref * 0.12, size=(m_mc, n_clean))
    flux_mc = np.where(is_out, flux_out, flux_in)

    ref_ln_bf = _direct_reference_batch_mc_ln_bf_fixed_depth(
        flux_mc=flux_mc,
        sigma_clean=sigma_clean,
        f0_ref=f0_ref,
        s_mat=s_mat,
        eph_weights=eph_weights,
        delta_g=delta_g,
        noise_params=noise,
    )
    opt_ln_bf = _batch_mc_ln_bf_fixed_depth(
        flux_mc=flux_mc,
        sigma_clean=sigma_clean,
        f0_ref=f0_ref,
        s_mat=s_mat,
        eph_weights=eph_weights,
        delta_g=delta_g,
        noise_params=noise,
    )
    np.testing.assert_allclose(opt_ln_bf, ref_ln_bf, rtol=0.0, atol=1.0e-12)
