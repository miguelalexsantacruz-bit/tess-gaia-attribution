"""Pruebas unitarias 100% SINTETICAS y OFFLINE para el cliente VOParquet Gaia DR4 y S0 (Etapa B).

NOTA EXPLICITA (AGENTS.md):
Todos los catalogos, orbitas `CommandedScanLaw`, banderas, tablas VOParquet en memoria
y pares binarios empleados en este modulo son estrictamente SINTETICOS y se ejecutan
completamente OFFLINE (cero conexiones de red), funcionando tanto en entornos minimos
(`numpy` + `scipy` + `pytest`) como con `pyarrow` instalado.
"""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from tess_gaia_attribution.config import RUNTIME_PROFILES
from tess_gaia_attribution.data.gaia_dr4_voparquet import (
    ALL_SOURCE_FLAGS_PREFIX,
    ALL_SOURCE_PHOTOMETRY_PREFIX,
    COMMANDED_SCAN_LAW_PREFIX,
    EPOCH_PHOTOMETRY_PREFIX,
    FORBIDDEN_EPOCH_COLUMNS,
    GAIA_SOURCE_PREFIX,
    GOLDEN_EPOCH_ASTROMETRY_PREFIX,
    GaiaDR4VOParquetClient,
    HTTPRangeFile,
    PhotometryRejectionRule,
    ScanLawIndex,
    SyntheticVOParquetTable,
    compute_pair_sep_and_pa_rad,
    extract_voparquet_xml_descriptions,
    healpix_ang2pix_nest,
    list_s3_prefix,
    map_dr4_rejected_by_photometry,
    read_voparquet_columns,
    reconstruct_scan_angle_rad,
    validate_voparquet_access,
    verify_scan_law_ne_convention,
    wrap_180_deg,
)
from tess_gaia_attribution.diagnostics.s0_runner import (
    DEFAULT_PROVISIONAL_L1_NOISE,
    EXPECTED_MANIFEST_SHA256,
    build_canonical_s0_ephemeris_pair,
    deterministic_pair_t0_btjd,
    freeze_b1_rejection_rule,
    load_and_verify_partition_manifest,
    run_scal_b1_validation,
    run_sdev_pretest_s0,
)
from tess_gaia_attribution.level1.time_scale import GAIA_TO_BTJD_BASE_OFFSET_D
from tess_gaia_attribution.partitions import PartitionManifest


_HAS_PYARROW: bool = importlib.util.find_spec("pyarrow") is not None
_OBLIQUITY_J2000_RAD: float = float(np.deg2rad(84381.406 / 3600.0))


def _synthetic_ecliptic_to_icrs_deg(
    ecl_lon_deg: float,
    ecl_lat_deg: float,
) -> tuple[float, float]:
    """Convierte coordenadas eclipticas SINTETICAS (lambda, beta) [deg] a ICRS (RA, Dec) [deg]."""
    lon_r = np.deg2rad(ecl_lon_deg)
    lat_r = np.deg2rad(ecl_lat_deg)
    x_e = np.cos(lat_r) * np.cos(lon_r)
    y_e = np.cos(lat_r) * np.sin(lon_r)
    z_e = np.sin(lat_r)

    ux = x_e
    uy = y_e * np.cos(_OBLIQUITY_J2000_RAD) - z_e * np.sin(_OBLIQUITY_J2000_RAD)
    uz = y_e * np.sin(_OBLIQUITY_J2000_RAD) + z_e * np.cos(_OBLIQUITY_J2000_RAD)

    ra_deg = float(np.mod(np.rad2deg(np.arctan2(uy, ux)), 360.0))
    dec_deg = float(np.rad2deg(np.arcsin(np.clip(uz, -1.0, 1.0))))
    return ra_deg, dec_deg


def _build_canonical_policy_a_manifest() -> PartitionManifest:
    """Construye el manifiesto Politica A cuyo SHA-256 coincide con EXPECTED_MANIFEST_SHA256."""
    sectors_by_part = {
        "S_cal": (4, 5, 6, 18, 19, 31, 32, 33, 58, 59),
        "S_dev": (8, 9, 10, 22, 23, 35, 36, 37, 49, 50, 62, 63, 64),
        "S_test": (27, 28, 53, 55, 56, 66, 67, 68),
    }
    assigned = {s for secs in sectors_by_part.values() for s in secs}
    buffers = tuple(s for s in range(1, 70) if s not in assigned)
    banned = (*range(1, 27), 34, 39, 41, 54, 58, 59, 61)
    return PartitionManifest(
        version="c1-partition-policy-a-v1",
        sectors_by_partition=sectors_by_part,
        buffer_sectors=buffers,
        banned_from_test=banned,
    ).sealed()


class _SyntheticHTTPResponse:
    """Respuesta HTTP SINTETICA en memoria sin sockets de red."""

    def __init__(
        self,
        status_code: int,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
        text: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.text = text if text is not None else content.decode("utf-8", errors="replace")


class _SyntheticRangeAndS3Session:
    """Sesion HTTP SINTETICA en memoria para probar HTTPRangeFile y list_s3_prefix offline."""

    def __init__(
        self,
        blob_by_url: dict[str, bytes] | None = None,
        s3_pages: list[str] | None = None,
    ) -> None:
        self.blob_by_url = blob_by_url or {}
        self.s3_pages = s3_pages or []
        self.calls: list[tuple[str, str, dict[str, str]]] = []
        self.closed = False

    def head(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        allow_redirects: bool = True,
    ) -> _SyntheticHTTPResponse:
        _ = (timeout, allow_redirects)
        hdrs = dict(headers or {})
        self.calls.append(("HEAD", url, hdrs))
        blob = self.blob_by_url[url]
        return _SyntheticHTTPResponse(200, b"", {"Content-Length": str(len(blob))})

    def get(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        allow_redirects: bool = True,
    ) -> _SyntheticHTTPResponse:
        _ = (timeout, allow_redirects)
        hdrs = dict(headers or {})
        self.calls.append(("GET", url, hdrs))
        if "list-type=2" in url:
            parsed = urlparse(url)
            qs = parse_qs(parsed.query)
            tok = qs.get("continuation-token", [None])[0]
            page_idx = 0 if tok is None else int(tok)
            return _SyntheticHTTPResponse(200, text=self.s3_pages[page_idx])

        blob = self.blob_by_url[url]
        range_hdr = hdrs.get("Range", "")
        m = re.fullmatch(r"bytes=(\d+)-(\d+)", range_hdr)
        assert m is not None, f"Cabecera Range invalida: {range_hdr!r}"
        a, b = int(m.group(1)), int(m.group(2))
        chunk = blob[a : b + 1]
        return _SyntheticHTTPResponse(
            206,
            chunk,
            {
                "Content-Range": f"bytes {a}-{b}/{len(blob)}",
                "Content-Length": str(len(chunk)),
            },
        )

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Bloqueo duro anti-flujos, anti-VariEpochFlags y lector selectivo VOParquet
# ---------------------------------------------------------------------------


def test_synthetic_hard_guards_block_fluxes_and_vari_epoch_flags_before_io() -> None:
    """Verifica que flujos de epoca, BP/RP y VariEpochFlags lancen ValueError ANTES de cualquier I/O."""
    spy_session = _SyntheticRangeAndS3Session()

    bad_vari_path = "Gaia/gdr4/Variability/VariEpochFlags/data/region=000/sector_001.parquet"
    with pytest.raises(ValueError, match="VariEpochFlags"):
        validate_voparquet_access(bad_vari_path, ["source_id"])

    with pytest.raises(ValueError, match="VariEpochFlags"):
        HTTPRangeFile(
            f"https://cdn.gea.esac.esa.int/{bad_vari_path}",
            session=spy_session,
        )

    with pytest.raises(ValueError, match="VariEpochFlags"):
        list_s3_prefix(bad_vari_path, session=spy_session)

    # Cero llamadas HTTP realizadas porque el bloqueo ocurre antes de cualquier I/O
    assert len(spy_session.calls) == 0

    expected_forbidden = {
        "g_flux",
        "g_flux_over_error",
        "g_mag",
        "bp_obs_time",
        "bp_flux",
        "bp_flux_error",
        "bp_flux_over_error",
        "bp_mag",
        "rp_obs_time",
        "rp_flux",
        "rp_flux_error",
        "rp_flux_over_error",
        "rp_mag",
    }
    assert expected_forbidden.issubset(FORBIDDEN_EPOCH_COLUMNS)

    ep_path = f"{EPOCH_PHOTOMETRY_PREFIX}region=010/sector_001.parquet"
    golden_path = f"{GOLDEN_EPOCH_ASTROMETRY_PREFIX}region=010/sector_001.parquet"
    for bad_col in sorted(expected_forbidden):
        with pytest.raises(ValueError, match=bad_col):
            validate_voparquet_access(ep_path, ["source_id", bad_col])
        with pytest.raises(ValueError, match=bad_col):
            validate_voparquet_access(golden_path, ["source_id", bad_col])
        with pytest.raises(ValueError, match=bad_col):
            read_voparquet_columns(io.BytesIO(b"NO_IO"), ["source_id", bad_col], path_hint=ep_path)

    with pytest.raises(ValueError, match="jd_time"):
        validate_voparquet_access(
            f"{COMMANDED_SCAN_LAW_PREFIX}CommandedScanLaw_000.parquet",
            ["bjd_fov1", "jd_time"],
        )
    with pytest.raises(ValueError):
        validate_voparquet_access(ep_path, None)


def test_synthetic_http_range_voparquet_xml_and_s3_pagination_offline(tmp_path: Path) -> None:
    """Verifica HTTPRangeFile selectivo, XML VOParquet y paginacion S3 offline sin red."""
    votable_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
      <RESOURCE>
        <TABLE name="EpochPhotometry">
          <FIELD name="g_n_obs" datatype="short"><DESCRIPTION>SYNTHETIC AF CCD count in G</DESCRIPTION></FIELD>
          <FIELD name="transit_acq_flags" datatype="int"><DESCRIPTION>SYNTHETIC acquisition bitmask</DESCRIPTION></FIELD>
          <FIELD name="transit_proc_flags" datatype="int"><DESCRIPTION>SYNTHETIC processing bitmask</DESCRIPTION></FIELD>
          <FIELD name="phot_ccd_proc_flags" datatype="int"><DESCRIPTION>SYNTHETIC CCD processing bitmask</DESCRIPTION></FIELD>
        </TABLE>
      </RESOURCE>
    </VOTABLE>
    """.encode("utf-8")

    synth_table = SyntheticVOParquetTable(
        {
            "source_id": np.array([1001, 1002], dtype=np.int64),
            "g_obs_time": np.array([1800.1, 1805.2], dtype=np.float64),
            "g_flux_error": np.array([10.5, 11.2], dtype=np.float64),
            "g_n_obs": np.array([9, 8], dtype=np.int32),
            "transit_acq_flags": np.array([0, 0], dtype=np.int32),
            "transit_proc_flags": np.array([564, 8240], dtype=np.int32),
        },
        xml_metadata=votable_xml,
    )
    xml_meta = extract_voparquet_xml_descriptions(synth_table)
    assert "SYNTHETIC acquisition bitmask" in xml_meta["transit_acq_flags"]["description"]
    assert "SYNTHETIC processing bitmask" in xml_meta["transit_proc_flags"]["description"]
    assert "SYNTHETIC CCD processing bitmask" in xml_meta["phot_ccd_proc_flags"]["description"]
    assert "SYNTHETIC AF CCD count in G" in xml_meta["g_n_obs"]["description"]

    synth_url = f"https://cdn.gea.esac.esa.int/{EPOCH_PHOTOMETRY_PREFIX}region=001/sector_001.parquet"
    synthetic_blob = bytes(range(256)) * 64  # 16384 bytes SINTETICOS
    page_0 = """<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>true</IsTruncated>
      <NextContinuationToken>1</NextContinuationToken>
      <CommonPrefixes><Prefix>Gaia/gdr4/GaiaSource/data/region=000/</Prefix></CommonPrefixes>
    </ListBucketResult>"""
    page_1 = """<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>false</IsTruncated>
      <CommonPrefixes><Prefix>Gaia/gdr4/GaiaSource/data/region=001/</Prefix></CommonPrefixes>
      <Contents><Key>Gaia/gdr4/GaiaSource/data/readme_synth.parquet</Key><Size>128</Size></Contents>
    </ListBucketResult>"""

    fake_sess = _SyntheticRangeAndS3Session(
        blob_by_url={synth_url: synthetic_blob},
        s3_pages=[page_0, page_1],
    )

    s3_res = list_s3_prefix(
        GAIA_SOURCE_PREFIX,
        session=fake_sess,
        cache_dir=tmp_path / "s3_cache",
    )
    assert s3_res["common_prefixes"] == [
        "Gaia/gdr4/GaiaSource/data/region=000/",
        "Gaia/gdr4/GaiaSource/data/region=001/",
    ]
    calls_after_first = len(fake_sess.calls)
    s3_cached = list_s3_prefix(
        GAIA_SOURCE_PREFIX,
        session=fake_sess,
        cache_dir=tmp_path / "s3_cache",
    )
    assert s3_cached == s3_res
    assert len(fake_sess.calls) == calls_after_first

    with HTTPRangeFile(synth_url, session=fake_sess, tail_buffer_bytes=512) as rf:
        assert rf.size == len(synthetic_blob)
        # Leer footer desde tail_buffer sin nueva peticion Range
        rf.seek(-8, io.SEEK_END)
        tail8 = rf.read(8)
        assert tail8 == synthetic_blob[-8:]
        assert rf.num_range_requests == 1
        # Leer bloque pequeno intermedio via Range: bytes=100-299
        rf.seek(100)
        mid200 = rf.read(200)
        assert mid200 == synthetic_blob[100:300]
        assert rf.bytes_downloaded == 512 + 200
        assert rf.bytes_downloaded < len(synthetic_blob)


# ---------------------------------------------------------------------------
# 2. Convencion N -> E, desambiguacion FOV1/FOV2, transporte paralelo (+82 deg) y PA_jk
# ---------------------------------------------------------------------------


def _build_synthetic_polar_scan_orbit(
    *,
    t_start_d: float = 2000.0,
    n_steps: int = 121,
    dt_s: float = 10.0,
) -> dict[str, Any]:
    """Genera una orbita SINTETICA de CommandedScanLaw pasando por dec = +82 deg con FOV1/FOV2 a 106.5 deg."""
    inc_rad = np.deg2rad(82.0)
    u_apex = np.array([np.cos(inc_rad), 0.0, np.sin(inc_rad)], dtype=np.float64)
    v_apex = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_pole = np.cross(u_apex, v_apex)

    omega_rad_s = np.deg2rad(60.0 / 3600.0)
    basic_angle_rad = np.deg2rad(106.5)

    k_idx = np.arange(n_steps, dtype=np.float64) - 0.5 * float(n_steps - 1)
    t_rel_s = k_idx * float(dt_s)
    t_rel_s[-1] = t_rel_s[-2] + 95.0  # Salto > 60 s para probar rechazo de brecha

    obmt_ns = np.int64(500_000_000_000_000) + np.round(t_rel_s * 1.0e9).astype(np.int64)
    bjd_1 = float(t_start_d) + t_rel_s / 86_400.0
    bjd_2 = bjd_1 + (250.0 / 86_400.0)

    def _eval_fov(phase_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.cos(phase_rad)[:, None] * u_apex[None, :] + np.sin(phase_rad)[:, None] * v_apex[None, :]
        v = -np.sin(phase_rad)[:, None] * u_apex[None, :] + np.cos(phase_rad)[:, None] * v_apex[None, :]
        ra_r = np.mod(np.arctan2(u[:, 1], u[:, 0]), 2.0 * np.pi)
        dec_r = np.arcsin(np.clip(u[:, 2], -1.0, 1.0))
        e = np.column_stack((-np.sin(ra_r), np.cos(ra_r), np.zeros_like(ra_r)))
        n = np.column_stack((-np.sin(dec_r) * np.cos(ra_r), -np.sin(dec_r) * np.sin(ra_r), np.cos(dec_r)))
        psi_deg = np.rad2deg(np.arctan2(np.sum(v * e, axis=-1), np.sum(v * n, axis=-1)))
        return np.rad2deg(ra_r), np.rad2deg(dec_r), psi_deg

    ph1 = omega_rad_s * t_rel_s
    ph2 = ph1 - basic_angle_rad
    ra1_deg, dec1_deg, sa1_deg = _eval_fov(ph1)
    ra2_deg, dec2_deg, sa2_deg = _eval_fov(ph2)

    index = ScanLawIndex(
        bjd_fov1=bjd_1,
        ra_fov1_deg=ra1_deg,
        dec_fov1_deg=dec1_deg,
        scan_angle_fov1_deg=sa1_deg,
        bjd_fov2=bjd_2,
        ra_fov2_deg=ra2_deg,
        dec_fov2_deg=dec2_deg,
        scan_angle_fov2_deg=sa2_deg,
    )
    return {
        "index": index,
        "obmt_ns": obmt_ns,
        "ra1_deg": ra1_deg,
        "dec1_deg": dec1_deg,
        "sa1_deg": sa1_deg,
        "u_apex": u_apex,
        "v_apex": v_apex,
        "z_pole": z_pole,
        "omega_rad_s": omega_rad_s,
        "basic_angle_rad": basic_angle_rad,
        "t_start_d": t_start_d,
    }


def test_synthetic_ne_convention_fov_disambiguation_parallel_transport_and_cardinal_pa(
    tmp_path: Path,
) -> None:
    """Verifica N->E (<1e-3 deg), FOV1/FOV2 (106.5 deg), transporte paralelo a +82 deg y PA_jk cardinales."""
    orb = _build_synthetic_polar_scan_orbit()
    scan_index: ScanLawIndex = orb["index"]

    # Persistencia compacta .npz de ScanLawIndex
    npz_cache = scan_index.save_cache(tmp_path / "synth_scan_law.npz")
    reloaded_index = ScanLawIndex.load_cache(npz_cache)
    np.testing.assert_allclose(reloaded_index.bjd_fov1, scan_index.bjd_fov1)

    # (a) verify_scan_law_ne_convention recupera residuo < 1e-3 deg cerca del polo (+82 deg)
    ne_stats = verify_scan_law_ne_convention(
        ra_fov_deg=orb["ra1_deg"],
        dec_fov_deg=orb["dec1_deg"],
        scan_angle_fov_deg=orb["sa1_deg"],
        obmt_time_ns=orb["obmt_ns"],
    )
    assert ne_stats["is_ne_convention"] is True
    assert ne_stats["median_abs_residual_deg"] < 1.0e-3
    assert ne_stats["p99_abs_residual_deg"] < 1.0e-3
    assert ne_stats["frac_within_1deg"] == 1.0
    assert ne_stats["median_abs_residual_plus90_deg"] > 89.0

    # (b) Desambiguacion 100% exacta entre FOV1 y FOV2 separados 106.5 deg + rechazo de brecha > 60 s
    t_mid_step_1 = 0.5 * (scan_index.bjd_fov1[30] + scan_index.bjd_fov1[31])
    t_mid_step_2 = 0.5 * (scan_index.bjd_fov2[75] + scan_index.bjd_fov2[76])
    t_in_gap = 0.5 * (scan_index.bjd_fov1[-2] + scan_index.bjd_fov1[-1])

    ph_q1 = orb["omega_rad_s"] * ((t_mid_step_1 - orb["t_start_d"]) * 86_400.0)
    u_q1 = np.cos(ph_q1) * orb["u_apex"] + np.sin(ph_q1) * orb["v_apex"]
    ra_q1 = float(np.mod(np.rad2deg(np.arctan2(u_q1[1], u_q1[0])), 360.0))
    dec_q1 = float(np.rad2deg(np.arcsin(u_q1[2])))

    ph_q2 = (
        orb["omega_rad_s"] * ((t_mid_step_2 - (250.0 / 86_400.0) - orb["t_start_d"]) * 86_400.0)
        - orb["basic_angle_rad"]
    )
    u_q2 = np.cos(ph_q2) * orb["u_apex"] + np.sin(ph_q2) * orb["v_apex"]
    ra_q2 = float(np.mod(np.rad2deg(np.arctan2(u_q2[1], u_q2[0])), 360.0))
    dec_q2 = float(np.rad2deg(np.arcsin(u_q2[2])))

    rec_fov = reconstruct_scan_angle_rad(
        g_obs_time_tcb_d=np.array([t_mid_step_1, t_mid_step_2, t_in_gap], dtype=np.float64),
        ra_star_deg=np.array([ra_q1, ra_q2, ra_q1], dtype=np.float64),
        dec_star_deg=np.array([dec_q1, dec_q2, dec_q1], dtype=np.float64),
        scan_law_index=scan_index,
    )
    assert rec_fov.matched_fov.tolist() == [1, 2, 0]
    assert np.isnan(rec_fov.psi_rad[2])

    # (c) Transporte paralelo esferico en desplazamiento AC = 0.4 deg cerca de dec = +82 deg
    t_polar_obs = float(orb["t_start_d"]) + 35.0 / 86_400.0
    ph_polar = orb["omega_rad_s"] * 35.0
    u_fov_true = np.cos(ph_polar) * orb["u_apex"] + np.sin(ph_polar) * orb["v_apex"]
    v_fov_true = -np.sin(ph_polar) * orb["u_apex"] + np.cos(ph_polar) * orb["v_apex"]
    eta_ac_rad = np.deg2rad(0.40)
    xi_al_rad = np.deg2rad(0.25)
    u_star_raw = (
        np.cos(eta_ac_rad) * (np.cos(xi_al_rad) * u_fov_true + np.sin(xi_al_rad) * v_fov_true)
        + np.sin(eta_ac_rad) * orb["z_pole"]
    )
    u_star = u_star_raw / float(np.linalg.norm(u_star_raw))
    ra_star_deg = float(np.mod(np.rad2deg(np.arctan2(u_star[1], u_star[0])), 360.0))
    dec_star_deg = float(np.rad2deg(np.arcsin(np.clip(u_star[2], -1.0, 1.0))))
    assert dec_star_deg > 81.5

    v_star_true = np.cross(orb["z_pole"], u_star)
    v_star_true = v_star_true / float(np.linalg.norm(v_star_true))
    ra_s_r = np.deg2rad(ra_star_deg)
    dec_s_r = np.deg2rad(dec_star_deg)
    e_star = np.array([-np.sin(ra_s_r), np.cos(ra_s_r), 0.0], dtype=np.float64)
    n_star = np.array(
        [-np.sin(dec_s_r) * np.cos(ra_s_r), -np.sin(dec_s_r) * np.sin(ra_s_r), np.cos(dec_s_r)],
        dtype=np.float64,
    )
    psi_true_deg = float(
        np.rad2deg(np.arctan2(float(np.dot(v_star_true, e_star)), float(np.dot(v_star_true, n_star))))
    )

    recon_with_tp = reconstruct_scan_angle_rad(
        g_obs_time_tcb_d=np.array([t_polar_obs], dtype=np.float64),
        ra_star_deg=ra_star_deg,
        dec_star_deg=dec_star_deg,
        scan_law_index=scan_index,
        apply_parallel_transport=True,
    )
    recon_no_tp = reconstruct_scan_angle_rad(
        g_obs_time_tcb_d=np.array([t_polar_obs], dtype=np.float64),
        ra_star_deg=ra_star_deg,
        dec_star_deg=dec_star_deg,
        scan_law_index=scan_index,
        apply_parallel_transport=False,
    )
    err_with_tp_deg = abs(float(wrap_180_deg(np.rad2deg(recon_with_tp.psi_rad[0]) - psi_true_deg)))
    err_no_tp_deg = abs(float(wrap_180_deg(np.rad2deg(recon_no_tp.psi_rad[0]) - psi_true_deg)))
    assert err_no_tp_deg > 1.5
    assert err_with_tp_deg < 1.0e-3

    # (d) PA_jk coincide con los cuatro puntos cardinales (N=0, E=+pi/2, S=pi, W=-pi/2) y HEALPix valido
    hpx_test = healpix_ang2pix_nest(8, np.array([0.0, 90.0, 180.0]), np.array([0.0, 82.0, -75.0]))
    assert np.all((hpx_test >= 0) & (hpx_test < 12 * 64))

    ra0, dec0 = 45.0, 30.0
    theta_arcsec = 1.50
    theta_rad = np.deg2rad(theta_arcsec / 3600.0)
    u0 = np.array(
        [
            np.cos(np.deg2rad(dec0)) * np.cos(np.deg2rad(ra0)),
            np.cos(np.deg2rad(dec0)) * np.sin(np.deg2rad(ra0)),
            np.sin(np.deg2rad(dec0)),
        ]
    )
    e0 = np.array([-np.sin(np.deg2rad(ra0)), np.cos(np.deg2rad(ra0)), 0.0])
    n0 = np.array(
        [
            -np.sin(np.deg2rad(dec0)) * np.cos(np.deg2rad(ra0)),
            -np.sin(np.deg2rad(dec0)) * np.sin(np.deg2rad(ra0)),
            np.cos(np.deg2rad(dec0)),
        ]
    )

    for dir_vec, expected_pa in (
        (n0, 0.0),
        (e0, 0.5 * np.pi),
        (-n0, np.pi),
        (-e0, -0.5 * np.pi),
    ):
        u_nb = np.cos(theta_rad) * u0 + np.sin(theta_rad) * dir_vec
        ra_nb = float(np.mod(np.rad2deg(np.arctan2(u_nb[1], u_nb[0])), 360.0))
        dec_nb = float(np.rad2deg(np.arcsin(np.clip(u_nb[2], -1.0, 1.0))))
        sep_out, pa_out = compute_pair_sep_and_pa_rad(ra0, dec0, ra_nb, dec_nb)
        assert float(sep_out) == pytest.approx(theta_arcsec, rel=1e-9, abs=1e-9)
        assert float(pa_out) == pytest.approx(expected_pa, abs=1e-11)


# ---------------------------------------------------------------------------
# 3. Mapeo `map_dr4_rejected_by_photometry` y `PhotometryRejectionRule`
# ---------------------------------------------------------------------------


def test_synthetic_map_dr4_rejected_by_photometry() -> None:
    """Verifica preservacion de bits sanos (564, 8240) y rechazo de invalidez dura / bits enmascarados."""
    rule = PhotometryRejectionRule(
        rule_status="frozen",
        reject_transit_proc_bitmask=(1 << 15),
        reject_transit_acq_bitmask=(1 << 3),
        excluded_variability_like_proc_bits=(13,),
        notes="SYNTHETIC unit test frozen rule",
    )
    assert PhotometryRejectionRule.from_dict(rule.to_dict()) == rule

    with pytest.raises(ValueError, match="variabilidad"):
        PhotometryRejectionRule(
            rule_status="frozen",
            reject_transit_proc_bitmask=(1 << 13),
            reject_transit_acq_bitmask=0,
            excluded_variability_like_proc_bits=(13,),
        )

    g_n_obs = np.array([9, 8, 9, 9, 0, None, 9, 9], dtype=object)
    g_obs_time = np.array([1800.1, 1805.2, 1810.3, 1815.4, 1820.5, 1825.6, np.nan, 1835.8])
    g_flux_error = np.array([10.0, 11.0, 10.5, 12.0, 10.0, 10.0, 10.0, 0.0])
    acq_flags = np.array([0, 0, 0, 8, 0, 0, 0, 0], dtype=np.int64)
    proc_flags = np.array([564, 8240, 32768, 564, 0, 0, 8240, 0], dtype=np.int64)

    rejected = map_dr4_rejected_by_photometry(
        g_n_obs=g_n_obs,
        g_obs_time=g_obs_time,
        g_flux_error=g_flux_error,
        transit_acq_flags=acq_flags,
        transit_proc_flags=proc_flags,
        rule=rule,
    )
    assert rejected.dtype == bool
    assert rejected.tolist() == [False, False, True, True, True, True, True, True]


# ---------------------------------------------------------------------------
# 4 y 5. Compuerta dura B1 -> B2, efemeride determinista y corrida SINTETICA B1 + B2/S0
# ---------------------------------------------------------------------------


def _build_synthetic_in_memory_dr4_tables() -> dict[str, SyntheticVOParquetTable]:
    """Construye tablas VOParquet SINTETICAS en memoria (S_cal + S_dev) sin flujos de epoca."""
    ra_scal, dec_scal = _synthetic_ecliptic_to_icrs_deg(60.0, 78.0)
    ra_sdev_1, dec_sdev_1 = _synthetic_ecliptic_to_icrs_deg(180.0, -78.0)
    ra_sdev_2, dec_sdev_2 = _synthetic_ecliptic_to_icrs_deg(150.0, -35.0)

    bjd1_list: list[np.ndarray] = []
    ra1_list: list[np.ndarray] = []
    dec1_list: list[np.ndarray] = []
    sa1_list: list[np.ndarray] = []
    obmt_list: list[np.ndarray] = []

    omega = np.deg2rad(60.0 / 3600.0)
    block_centers: list[tuple[float, float, float, float]] = [
        (3100.0, ra_scal, dec_scal, 0.35),
        (3120.0, ra_scal, dec_scal, 1.15),
    ]
    for k_ep in range(36):
        t_blk = 3150.0 + 15.13 * float(k_ep)
        ang_blk = 0.5 * np.pi + 0.12 * np.sin(float(k_ep))
        block_centers.append((t_blk, ra_sdev_1, dec_sdev_1, ang_blk))
        block_centers.append((t_blk + 0.5, ra_sdev_2, dec_sdev_2, ang_blk))

    obmt_base = np.int64(700_000_000_000_000)
    for t_c, ra_c, dec_c, psi_c in sorted(block_centers, key=lambda x: x[0]):
        ra_r = np.deg2rad(ra_c)
        dec_r = np.deg2rad(dec_c)
        u_c = np.array([np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)])
        e_c = np.array([-np.sin(ra_r), np.cos(ra_r), 0.0])
        n_c = np.array([-np.sin(dec_r) * np.cos(ra_r), -np.sin(dec_r) * np.sin(ra_r), np.cos(dec_r)])
        v_c = np.sin(psi_c) * e_c + np.cos(psi_c) * n_c

        dt_steps = np.array([-20.0, -10.0, 0.0, 10.0, 20.0], dtype=np.float64)
        ph = omega * dt_steps
        u_b = np.cos(ph)[:, None] * u_c[None, :] + np.sin(ph)[:, None] * v_c[None, :]
        v_b = -np.sin(ph)[:, None] * u_c[None, :] + np.cos(ph)[:, None] * v_c[None, :]
        ra_b = np.mod(np.arctan2(u_b[:, 1], u_b[:, 0]), 2.0 * np.pi)
        dec_b = np.arcsin(np.clip(u_b[:, 2], -1.0, 1.0))
        eb = np.column_stack((-np.sin(ra_b), np.cos(ra_b), np.zeros_like(ra_b)))
        nb = np.column_stack((-np.sin(dec_b) * np.cos(ra_b), -np.sin(dec_b) * np.sin(ra_b), np.cos(dec_r) + 0.0 * ra_b))
        # Base Norte exacta en cada muestra
        nb = np.column_stack((-np.sin(dec_b) * np.cos(ra_b), -np.sin(dec_b) * np.sin(ra_b), np.cos(dec_b)))
        psi_b_deg = np.rad2deg(np.arctan2(np.sum(v_b * eb, axis=-1), np.sum(v_b * nb, axis=-1)))

        bjd1_list.append(t_c + dt_steps / 86_400.0)
        ra1_list.append(np.rad2deg(ra_b))
        dec1_list.append(np.rad2deg(dec_b))
        sa1_list.append(psi_b_deg)
        obmt_blk = np.round((t_c - 3000.0) * 86_400.0e9 + dt_steps * 1.0e9).astype(np.int64)
        obmt_list.append(obmt_base + obmt_blk)

    bjd1_all = np.concatenate(bjd1_list)
    ra1_all = np.concatenate(ra1_list)
    dec1_all = np.concatenate(dec1_list)
    sa1_all = np.concatenate(sa1_list)
    obmt_all = np.concatenate(obmt_list)
    ra2_all = np.mod(ra1_all + 180.0, 360.0)
    dec2_all = -dec1_all
    # En la reflexion antipodal (RA + 180, -Dec), (u2, e2, n2) = (-u1, -e1, +n1),
    # por lo que v2 = -v1 tiene componentes (-v1.(-e1), -v1.n1) = (+sin(psi1), -cos(psi1)) -> 180 - psi1
    sa2_all = 180.0 - sa1_all

    sl_idx = ScanLawIndex(
        bjd_fov1=bjd1_all,
        ra_fov1_deg=ra1_all,
        dec_fov1_deg=dec1_all,
        scan_angle_fov1_deg=sa1_all,
        bjd_fov2=bjd1_all + 1.0e-4,
        ra_fov2_deg=ra2_all,
        dec_fov2_deg=dec2_all,
        scan_angle_fov2_deg=sa2_all,
    )

    n_scal_stars = 12
    scal_sids = np.arange(900100, 900100 + n_scal_stars, dtype=np.int64)
    scal_ras = np.full(n_scal_stars, ra_scal, dtype=np.float64) + np.linspace(-0.02, 0.02, n_scal_stars)
    scal_decs = np.full(n_scal_stars, dec_scal, dtype=np.float64) + np.linspace(-0.01, 0.01, n_scal_stars)

    gold_sids: list[int] = []
    gold_tids: list[int] = []
    gold_ra0: list[float] = []
    gold_dec0: list[float] = []
    gold_tcb_ns: list[float] = []
    gold_bary_ns: list[float] = []
    gold_psa_rad: list[float] = []

    ep_scal_sids: list[int] = []
    ep_scal_tids: list[int] = []
    ep_scal_time: list[float] = []
    ep_scal_err: list[float] = []
    ep_scal_nobs: list[int] = []
    ep_scal_acq: list[int] = []
    ep_scal_proc: list[int] = []
    ep_scal_ccd: list[int] = []

    for i_st in range(n_scal_stars):
        sid_i = int(scal_sids[i_st])
        ra_i = float(scal_ras[i_st])
        dec_i = float(scal_decs[i_st])
        for tr_k, t_ep in enumerate((3100.00005, 3120.00005), start=1):
            rec_gt = reconstruct_scan_angle_rad(
                np.array([t_ep]), ra_i, dec_i, sl_idx, apply_parallel_transport=True
            )
            psa_true = float(rec_gt.psi_rad[0])
            bary_corr_ns = 180.0e9
            tcb_uncorr_ns = t_ep * 86_400.0e9 - bary_corr_ns
            for ccd_shift_ns in (-2.0e9, 2.0e9):
                gold_sids.append(sid_i)
                gold_tids.append(tr_k)
                gold_ra0.append(ra_i)
                gold_dec0.append(dec_i)
                gold_tcb_ns.append(tcb_uncorr_ns + ccd_shift_ns)
                gold_bary_ns.append(bary_corr_ns)
                gold_psa_rad.append(psa_true)

            ep_scal_sids.append(sid_i)
            ep_scal_tids.append(tr_k)
            ep_scal_time.append(t_ep)
            ep_scal_err.append(10.0)
            ep_scal_nobs.append(9)
            ep_scal_acq.append(0)
            ep_scal_proc.append(564 if (i_st % 2 == 0) else 8240)
            ep_scal_ccd.append(0)

    sdev_sids = np.array([950001, 950002, 950003, 950004], dtype=np.int64)
    sdev_ras = np.array([ra_sdev_1, ra_sdev_1, ra_sdev_2, ra_sdev_2], dtype=np.float64)
    sdev_decs = np.array(
        [
            dec_sdev_1,
            dec_sdev_1 + (1.50 / 3600.0),
            dec_sdev_2,
            dec_sdev_2 + (2.10 / 3600.0),
        ],
        dtype=np.float64,
    )
    sdev_gmags = np.array([12.4, 13.1, 13.0, 14.2], dtype=np.float64)
    sdev_gflux = np.array([1.8e5, 9.5e4, 1.1e5, 3.6e4], dtype=np.float64)

    ep_dev_sids: list[int] = []
    ep_dev_tids: list[int] = []
    ep_dev_time: list[float] = []
    ep_dev_err: list[float] = []
    ep_dev_nobs: list[int] = []
    ep_dev_acq: list[int] = []
    ep_dev_proc: list[int] = []

    for idx_s, sid_s in enumerate(sdev_sids.tolist()):
        t_offset = 0.0 if idx_s < 2 else 0.5
        for k_ep in range(36):
            ep_dev_sids.append(sid_s)
            ep_dev_tids.append(k_ep + 1)
            ep_dev_time.append(3150.0 + 15.13 * float(k_ep) + t_offset)
            ep_dev_err.append(40.0)
            ep_dev_nobs.append(9)
            ep_dev_acq.append(0)
            ep_dev_proc.append(564)

    b1_xml = (
        b'<VOTABLE><RESOURCE><TABLE><FIELD name="transit_proc_flags" datatype="int">'
        b"<DESCRIPTION>SYNTHETIC B1 proc flags</DESCRIPTION></FIELD></TABLE></RESOURCE></VOTABLE>"
    )

    return {
        f"{COMMANDED_SCAN_LAW_PREFIX}CommandedScanLaw_synth.parquet": SyntheticVOParquetTable(
            {
                "obmt_time": obmt_all,
                "bjd_fov1": bjd1_all,
                "bjd_fov2": bjd1_all + 1.0e-4,
                "ra_fov1": ra1_all,
                "dec_fov1": dec1_all,
                "scan_angle_fov1": sa1_all,
                "ra_fov2": ra2_all,
                "dec_fov2": dec2_all,
                "scan_angle_fov2": sa2_all,
            }
        ),
        f"{GAIA_SOURCE_PREFIX}region=001/sector_001.parquet": SyntheticVOParquetTable(
            {
                "source_id": scal_sids,
                "ra": scal_ras,
                "dec": scal_decs,
                "phot_g_mean_mag": np.full(n_scal_stars, 13.0),
                "phot_g_mean_flux": np.full(n_scal_stars, 1.0e5),
                "phot_g_n_obs": np.full(n_scal_stars, 18, dtype=np.int32),
                "unreliable_g_photometry": np.zeros(n_scal_stars, dtype=bool),
            }
        ),
        f"{GOLDEN_EPOCH_ASTROMETRY_PREFIX}region=001/sector_001.parquet": SyntheticVOParquetTable(
            {
                "source_id": np.asarray(gold_sids, dtype=np.int64),
                "transit_id": np.asarray(gold_tids, dtype=np.int64),
                "ra0": np.asarray(gold_ra0, dtype=np.float64),
                "dec0": np.asarray(gold_dec0, dtype=np.float64),
                "obs_time_tcb": np.asarray(gold_tcb_ns, dtype=np.float64),
                "obs_time_bary_corr": np.asarray(gold_bary_ns, dtype=np.float64),
                "scan_pos_angle": np.asarray(gold_psa_rad, dtype=np.float64),
            }
        ),
        f"{EPOCH_PHOTOMETRY_PREFIX}region=001/sector_001.parquet": SyntheticVOParquetTable(
            {
                "source_id": np.asarray(ep_scal_sids, dtype=np.int64),
                "transit_id": np.asarray(ep_scal_tids, dtype=np.int64),
                "g_obs_time": np.asarray(ep_scal_time, dtype=np.float64),
                "g_flux_error": np.asarray(ep_scal_err, dtype=np.float64),
                "g_n_obs": np.asarray(ep_scal_nobs, dtype=np.int32),
                "transit_acq_flags": np.asarray(ep_scal_acq, dtype=np.int32),
                "transit_proc_flags": np.asarray(ep_scal_proc, dtype=np.int32),
                "phot_ccd_proc_flags": np.asarray(ep_scal_ccd, dtype=np.int32),
            },
            xml_metadata=b1_xml,
        ),
        f"{ALL_SOURCE_PHOTOMETRY_PREFIX}region=001/sector_001.parquet": SyntheticVOParquetTable(
            {
                "source_id": scal_sids,
                "phot_g_n_obs": np.full(n_scal_stars, 18, dtype=np.int32),
                "phot_g_n_cal": np.full(n_scal_stars, 18, dtype=np.int32),
                "phot_g_n_uncal": np.zeros(n_scal_stars, dtype=np.int32),
                "phot_g_n_outlier": np.zeros(n_scal_stars, dtype=np.int32),
                "phot_g_proc_flags": np.zeros(n_scal_stars, dtype=np.int64),
                "unreliable_g": np.zeros(n_scal_stars, dtype=bool),
            }
        ),
        f"{ALL_SOURCE_FLAGS_PREFIX}region=001/sector_001.parquet": SyntheticVOParquetTable(
            {
                "source_id": scal_sids,
                "phot_variable_flag": ["VARIABLE" if i < 4 else "CONSTANT" for i in range(n_scal_stars)],
                "phot_variable_best_class": ["ECL" if i < 2 else "" for i in range(n_scal_stars)],
            }
        ),
        f"{GAIA_SOURCE_PREFIX}region=002/sector_001.parquet": SyntheticVOParquetTable(
            {
                "source_id": sdev_sids,
                "ra": sdev_ras,
                "dec": sdev_decs,
                "phot_g_mean_mag": sdev_gmags,
                "phot_g_mean_flux": sdev_gflux,
                "phot_g_n_obs": np.full(4, 36, dtype=np.int32),
                "unreliable_g_photometry": np.zeros(4, dtype=bool),
            }
        ),
        f"{EPOCH_PHOTOMETRY_PREFIX}region=002/sector_001.parquet": SyntheticVOParquetTable(
            {
                "source_id": np.asarray(ep_dev_sids, dtype=np.int64),
                "transit_id": np.asarray(ep_dev_tids, dtype=np.int64),
                "g_obs_time": np.asarray(ep_dev_time, dtype=np.float64),
                "g_flux_error": np.asarray(ep_dev_err, dtype=np.float64),
                "g_n_obs": np.asarray(ep_dev_nobs, dtype=np.int32),
                "transit_acq_flags": np.asarray(ep_dev_acq, dtype=np.int32),
                "transit_proc_flags": np.asarray(ep_dev_proc, dtype=np.int32),
            }
        ),
    }


def test_synthetic_b1_to_b2_hard_gate_deterministic_ephemeris_and_s0_end_to_end(
    tmp_path: Path,
) -> None:
    """Verifica SHA-256 del manifiesto, compuerta dura B1->B2, T0 determinista y corrida SINTETICA S0."""
    assert RUNTIME_PROFILES["colab_cpu"].use_gpu is False
    assert DEFAULT_PROVISIONAL_L1_NOISE.is_provisional is True

    # 1. Verificar SHA-256 canonico del manifiesto de Politica A
    manifest = _build_canonical_policy_a_manifest()
    assert manifest.compute_sha256() == EXPECTED_MANIFEST_SHA256
    manifest_path = tmp_path / "partition_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(include_sha256=True)), encoding="utf-8")
    loaded_manifest = load_and_verify_partition_manifest(manifest_path)
    assert loaded_manifest.sha256 == EXPECTED_MANIFEST_SHA256

    # 2. Efemeride canonica determinista a partir de SHA-256(pair_id)
    t0_a1 = deterministic_pair_t0_btjd("SYNTH_PAIR_ALPHA", period_d=3.0, anchor_btjd=2100.0)
    t0_a2 = deterministic_pair_t0_btjd("SYNTH_PAIR_ALPHA", period_d=3.0, anchor_btjd=2100.0)
    t0_b = deterministic_pair_t0_btjd("SYNTH_PAIR_BETA", period_d=3.0, anchor_btjd=2100.0)
    assert t0_a1 == t0_a2
    assert 2100.0 <= t0_a1 < 2103.0
    assert t0_a1 != t0_b

    eph1, ephm = build_canonical_s0_ephemeris_pair(
        "SYNTH_PAIR_ALPHA", sector_mid_btjd=2100.0, t_exp_tess_d=600.0 / 86_400.0
    )
    assert eph1.d_tess_d == pytest.approx(0.12)
    assert eph1.modes[0].period_d == 3.0
    assert np.sqrt(eph1.modes[0].cov_eph[1, 1]) == pytest.approx(2.0e-4)
    assert np.sqrt(ephm.modes[0].cov_eph[1, 1]) == pytest.approx(5.0e-6)
    assert GAIA_TO_BTJD_BASE_OFFSET_D == -1802.5

    # 3. Construir cliente VOParquet SINTETICO en memoria y correr Etapa B1 en S_cal
    synth_tables = _build_synthetic_in_memory_dr4_tables()
    b1_json = tmp_path / "s0" / "scal_validation_b1.json"

    with GaiaDR4VOParquetClient(
        synthetic_tables=synth_tables,
        cache_dir=tmp_path / "s0" / "cache",
    ) as synth_client:
        b1_report = run_scal_b1_validation(
            manifest_path=manifest_path,
            output_json_path=b1_json,
            client=synth_client,
            min_b1a_sources=10,
            min_b1b_sources=10,
            use_tess_point=False,
            is_synthetic=True,
        )

        assert b1_report["b1a_passed"] is True
        assert b1_report["b1b_audit_complete"] is True
        assert b1_report["proposed_rule"]["rule_status"] == "pending_human_review"
        assert b1_report["gate_b1_passed"] is False
        assert "SYNTHETIC B1 proc flags" in (
            b1_report["b1b_metrics"]["voparquet_xml_descriptions"]["transit_proc_flags"]["description"]
        )

        pairs_parquet = (tmp_path / "s0" / "s0_pairs_sdev.parquet") if _HAS_PYARROW else None
        summary_json = tmp_path / "s0" / "s0_summary.json"

        # 4. Compuerta dura B1 -> B2: lanza RuntimeError mientras la regla no este 'frozen'
        with pytest.raises(RuntimeError, match="pending_human_review|gate_b1_passed"):
            run_sdev_pretest_s0(
                manifest_path=manifest_path,
                b1_validation_json_path=b1_json,
                output_pairs_parquet_path=pairs_parquet,
                output_summary_json_path=summary_json,
                client=synth_client,
                use_tess_point=False,
                is_synthetic=True,
            )

        tampered_b1 = tmp_path / "s0" / "scal_validation_tampered.json"
        tampered_payload = json.loads(b1_json.read_text(encoding="utf-8"))
        tampered_payload["gate_b1_passed"] = True
        tampered_b1.write_text(json.dumps(tampered_payload), encoding="utf-8")
        with pytest.raises(RuntimeError, match="pending_human_review"):
            run_sdev_pretest_s0(
                manifest_path=manifest_path,
                b1_validation_json_path=tampered_b1,
                output_pairs_parquet_path=pairs_parquet,
                output_summary_json_path=summary_json,
                client=synth_client,
                use_tess_point=False,
                is_synthetic=True,
            )

        # 5. Congelar regla revisada y correr flujo SINTETICO completo de 2 pares (4 componentes)
        reviewed_rule = PhotometryRejectionRule(
            rule_status="frozen",
            reject_transit_proc_bitmask=(1 << 15),
            reject_transit_acq_bitmask=(1 << 3),
            notes="SYNTHETIC human-approved rule for offline S0 pipeline test",
        )
        frozen_payload = freeze_b1_rejection_rule(b1_json, reviewed_rule)
        assert frozen_payload["gate_b1_passed"] is True

        s0_summary = run_sdev_pretest_s0(
            manifest_path=manifest_path,
            b1_validation_json_path=b1_json,
            output_pairs_parquet_path=pairs_parquet,
            output_summary_json_path=summary_json,
            client=synth_client,
            max_physical_pairs=2,
            n_mc=40,
            use_tess_point=False,
            is_synthetic=True,
        )

    assert summary_json.exists()
    if pairs_parquet is not None:
        import pyarrow.parquet as pq

        assert pairs_parquet.exists()
        out_tbl = pq.read_table(pairs_parquet)
        assert out_tbl.num_rows == 4

    saved_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert saved_summary == s0_summary
    assert saved_summary["manifest_sha256"] == EXPECTED_MANIFEST_SHA256
    assert saved_summary["noise_params"]["is_provisional"] is True
    assert saved_summary["b1_frozen_rule"]["rule_status"] == "frozen"
    assert saved_summary["n_physical_pairs"] == 2
    assert saved_summary["n_components_evaluated"] == 4
    assert saved_summary["global"]["n_pairs_evaluated"] == 4
    assert saved_summary["by_component_role"]["brighter"]["n_pairs_evaluated"] == 2
    assert saved_summary["by_component_role"]["fainter"]["n_pairs_evaluated"] == 2
    assert isinstance(saved_summary["scope_restricted_to_multisector_or_wide"], bool)


# ---------------------------------------------------------------------------
# 6. Pruebas SINTETICAS de memoria, round-robin por estrato y streaming B1(b)
# ---------------------------------------------------------------------------


def test_synthetic_scan_law_legacy_float64_npz_loads_as_float32_preserving_polar_accuracy(
    tmp_path: Path,
) -> None:
    """Verifica carga float64 -> float32 en .npz legado con error < 1e-3 deg a dec = +82 deg."""
    orb = _build_synthetic_polar_scan_orbit()
    idx_orig: ScanLawIndex = orb["index"]

    legacy_npz = tmp_path / "legacy_float64_scan_law.npz"
    np.savez_compressed(
        legacy_npz,
        bjd_fov1=idx_orig.bjd_fov1.astype(np.float64),
        ra_fov1_deg=idx_orig.ra_fov1_deg.astype(np.float64),
        dec_fov1_deg=idx_orig.dec_fov1_deg.astype(np.float64),
        scan_angle_fov1_deg=idx_orig.scan_angle_fov1_deg.astype(np.float64),
        bjd_fov2=idx_orig.bjd_fov2.astype(np.float64),
        ra_fov2_deg=idx_orig.ra_fov2_deg.astype(np.float64),
        dec_fov2_deg=idx_orig.dec_fov2_deg.astype(np.float64),
        scan_angle_fov2_deg=idx_orig.scan_angle_fov2_deg.astype(np.float64),
    )

    loaded = ScanLawIndex.load_cache(legacy_npz)
    assert loaded.bjd_fov1.dtype == np.float64
    assert loaded.bjd_fov2.dtype == np.float64
    for col_arr in (
        loaded.ra_fov1_deg,
        loaded.dec_fov1_deg,
        loaded.scan_angle_fov1_deg,
        loaded.ra_fov2_deg,
        loaded.dec_fov2_deg,
        loaded.scan_angle_fov2_deg,
    ):
        assert col_arr.dtype == np.float32

    t_polar = float(orb["t_start_d"]) + 35.0 / 86_400.0
    ph_polar = orb["omega_rad_s"] * 35.0
    u_fov = np.cos(ph_polar) * orb["u_apex"] + np.sin(ph_polar) * orb["v_apex"]
    v_fov = -np.sin(ph_polar) * orb["u_apex"] + np.cos(ph_polar) * orb["v_apex"]
    eta_ac = np.deg2rad(0.40)
    xi_al = np.deg2rad(0.25)
    u_star = (
        np.cos(eta_ac) * (np.cos(xi_al) * u_fov + np.sin(xi_al) * v_fov)
        + np.sin(eta_ac) * orb["z_pole"]
    )
    u_star = u_star / float(np.linalg.norm(u_star))
    ra_s = float(np.mod(np.rad2deg(np.arctan2(u_star[1], u_star[0])), 360.0))
    dec_s = float(np.rad2deg(np.arcsin(np.clip(u_star[2], -1.0, 1.0))))
    assert dec_s > 81.5

    v_true = np.cross(orb["z_pole"], u_star)
    v_true = v_true / float(np.linalg.norm(v_true))
    ra_r, dec_r = np.deg2rad(ra_s), np.deg2rad(dec_s)
    e_s = np.array([-np.sin(ra_r), np.cos(ra_r), 0.0], dtype=np.float64)
    n_s = np.array(
        [-np.sin(dec_r) * np.cos(ra_r), -np.sin(dec_r) * np.sin(ra_r), np.cos(dec_r)],
        dtype=np.float64,
    )
    psi_true_deg = float(np.rad2deg(np.arctan2(float(np.dot(v_true, e_s)), float(np.dot(v_true, n_s)))))

    rec_tp = reconstruct_scan_angle_rad(
        g_obs_time_tcb_d=np.array([t_polar], dtype=np.float64),
        ra_star_deg=ra_s,
        dec_star_deg=dec_s,
        scan_law_index=loaded,
        apply_parallel_transport=True,
    )
    rec_no = reconstruct_scan_angle_rad(
        g_obs_time_tcb_d=np.array([t_polar], dtype=np.float64),
        ra_star_deg=ra_s,
        dec_star_deg=dec_s,
        scan_law_index=loaded,
        apply_parallel_transport=False,
    )
    err_tp = abs(float(wrap_180_deg(np.rad2deg(rec_tp.psi_rad[0]) - psi_true_deg)))
    err_no = abs(float(wrap_180_deg(np.rad2deg(rec_no.psi_rad[0]) - psi_true_deg)))
    assert err_no > 1.5
    assert err_tp < 1.0e-3


def test_synthetic_b1a_round_robin_strata_and_row_group_quota_cutoff(
    tmp_path: Path,
) -> None:
    """Verifica round-robin entre regiones high_dec/low_dec, corte por cuota y captura de row-group tail."""
    manifest = _build_canonical_policy_a_manifest()
    manifest_path = tmp_path / "partition_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(include_sha256=True)), encoding="utf-8")

    # Dos regiones SINTETICAS en S_cal: region=001 (|dec|>60) y region=002 (|dec|<=60)
    ra_hi, dec_hi = _synthetic_ecliptic_to_icrs_deg(60.0, 78.0)
    ra_lo, dec_lo = _synthetic_ecliptic_to_icrs_deg(30.0, 0.0)
    assert abs(dec_hi) > 60.0
    assert abs(dec_lo) <= 60.0

    omega = np.deg2rad(60.0 / 3600.0)
    blocks = [
        (3100.0, ra_hi, dec_hi, 0.35),
        (3120.0, ra_hi, dec_hi, 1.15),
        (3140.0, ra_lo, dec_lo, 0.45),
        (3160.0, ra_lo, dec_lo, 1.25),
    ]
    b1_l, r1_l, d1_l, s1_l, ob_l = [], [], [], [], []
    ob_base = np.int64(700_000_000_000_000)
    for t_c, ra_c, dec_c, psi_c in blocks:
        ra_r, dec_r = np.deg2rad(ra_c), np.deg2rad(dec_c)
        u_c = np.array([np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)])
        e_c = np.array([-np.sin(ra_r), np.cos(ra_r), 0.0])
        n_c = np.array([-np.sin(dec_r) * np.cos(ra_r), -np.sin(dec_r) * np.sin(ra_r), np.cos(dec_r)])
        v_c = np.sin(psi_c) * e_c + np.cos(psi_c) * n_c
        dt_s = np.array([-20.0, -10.0, 0.0, 10.0, 20.0], dtype=np.float64)
        ph = omega * dt_s
        u_b = np.cos(ph)[:, None] * u_c[None, :] + np.sin(ph)[:, None] * v_c[None, :]
        v_b = -np.sin(ph)[:, None] * u_c[None, :] + np.cos(ph)[:, None] * v_c[None, :]
        ra_b = np.mod(np.arctan2(u_b[:, 1], u_b[:, 0]), 2.0 * np.pi)
        dec_b = np.arcsin(np.clip(u_b[:, 2], -1.0, 1.0))
        eb = np.column_stack((-np.sin(ra_b), np.cos(ra_b), np.zeros_like(ra_b)))
        nb = np.column_stack((-np.sin(dec_b) * np.cos(ra_b), -np.sin(dec_b) * np.sin(ra_b), np.cos(dec_b)))
        b1_l.append(t_c + dt_s / 86_400.0)
        r1_l.append(np.rad2deg(ra_b))
        d1_l.append(np.rad2deg(dec_b))
        s1_l.append(np.rad2deg(np.arctan2(np.sum(v_b * eb, axis=-1), np.sum(v_b * nb, axis=-1))))
        ob_l.append(ob_base + np.round((t_c - 3000.0) * 86_400.0e9 + dt_s * 1.0e9).astype(np.int64))

    b1_a = np.concatenate(b1_l)
    r1_a = np.concatenate(r1_l)
    d1_a = np.concatenate(d1_l)
    s1_a = np.concatenate(s1_l)
    ob_a = np.concatenate(ob_l)
    sl_idx = ScanLawIndex(
        bjd_fov1=b1_a,
        ra_fov1_deg=r1_a,
        dec_fov1_deg=d1_a,
        scan_angle_fov1_deg=s1_a,
        bjd_fov2=b1_a + 1.0e-4,
        ra_fov2_deg=np.mod(r1_a + 180.0, 360.0),
        dec_fov2_deg=-d1_a,
        scan_angle_fov2_deg=180.0 - s1_a,
    )

    tables: dict[str, SyntheticVOParquetTable] = {
        f"{COMMANDED_SCAN_LAW_PREFIX}CommandedScanLaw_synth_rr.parquet": SyntheticVOParquetTable(
            {
                "obmt_time": ob_a,
                "bjd_fov1": b1_a,
                "bjd_fov2": b1_a + 1.0e-4,
                "ra_fov1": r1_a,
                "dec_fov1": d1_a,
                "scan_angle_fov1": s1_a,
                "ra_fov2": np.mod(r1_a + 180.0, 360.0),
                "dec_fov2": -d1_a,
                "scan_angle_fov2": 180.0 - s1_a,
            }
        )
    }

    def _add_region_shards(reg_code: str, base_sid: int, ra0: float, dec0: float, t_pair: tuple[float, float]) -> None:
        for sh_i in range(1, 4):
            sids = np.arange(base_sid + sh_i * 100, base_sid + sh_i * 100 + 8, dtype=np.int64)
            ras = np.full(8, ra0) + np.linspace(-0.01, 0.01, 8)
            decs = np.full(8, dec0) + np.linspace(-0.005, 0.005, 8)

            # Colocar transito 1 en rg=0 (filas 0..7) y transito 2 en rg=1 (filas 8..15)
            g_sids, g_tids, g_ras, g_decs, g_tcb, g_bary, g_psa = [], [], [], [], [], [], []
            e_sids, e_tids, e_t, e_err, e_nobs, e_acq, e_proc, e_ccd = [], [], [], [], [], [], [], []
            for tr_k, t_ep in enumerate(t_pair, start=1):
                for s_v, r_v, d_v in zip(sids.tolist(), ras.tolist(), decs.tolist()):
                    rec_gt = reconstruct_scan_angle_rad(
                        np.array([t_ep]), r_v, d_v, sl_idx, apply_parallel_transport=True
                    )
                    bary_ns = 120.0e9
                    g_sids.append(s_v)
                    g_tids.append(tr_k)
                    g_ras.append(r_v)
                    g_decs.append(d_v)
                    g_tcb.append(t_ep * 86_400.0e9 - bary_ns)
                    g_bary.append(bary_ns)
                    g_psa.append(float(rec_gt.psi_rad[0]))

                    e_sids.append(s_v)
                    e_tids.append(tr_k)
                    e_t.append(t_ep)
                    e_err.append(10.0)
                    e_nobs.append(9)
                    e_acq.append(0)
                    e_proc.append(564)
                    e_ccd.append(0)

            suffix = f"region={reg_code}/sector_{sh_i:03d}.parquet"
            tables[f"{GOLDEN_EPOCH_ASTROMETRY_PREFIX}{suffix}"] = SyntheticVOParquetTable(
                {
                    "source_id": np.asarray(g_sids, dtype=np.int64),
                    "transit_id": np.asarray(g_tids, dtype=np.int64),
                    "ra0": np.asarray(g_ras, dtype=np.float64),
                    "dec0": np.asarray(g_decs, dtype=np.float64),
                    "obs_time_tcb": np.asarray(g_tcb, dtype=np.float64),
                    "obs_time_bary_corr": np.asarray(g_bary, dtype=np.float64),
                    "scan_pos_angle": np.asarray(g_psa, dtype=np.float64),
                },
                row_group_size=8,
            )
            tables[f"{EPOCH_PHOTOMETRY_PREFIX}{suffix}"] = SyntheticVOParquetTable(
                {
                    "source_id": np.asarray(e_sids, dtype=np.int64),
                    "transit_id": np.asarray(e_tids, dtype=np.int64),
                    "g_obs_time": np.asarray(e_t, dtype=np.float64),
                    "g_flux_error": np.asarray(e_err, dtype=np.float64),
                    "g_n_obs": np.asarray(e_nobs, dtype=np.int32),
                    "transit_acq_flags": np.asarray(e_acq, dtype=np.int32),
                    "transit_proc_flags": np.asarray(e_proc, dtype=np.int32),
                    "phot_ccd_proc_flags": np.asarray(e_ccd, dtype=np.int32),
                },
                row_group_size=8,
            )
            tables[f"{GAIA_SOURCE_PREFIX}{suffix}"] = SyntheticVOParquetTable(
                {
                    "source_id": sids,
                    "ra": ras,
                    "dec": decs,
                    "phot_g_mean_mag": np.full(8, 13.0),
                    "phot_g_mean_flux": np.full(8, 1.0e5),
                    "phot_g_n_obs": np.full(8, 18, dtype=np.int32),
                    "unreliable_g_photometry": np.zeros(8, dtype=bool),
                }
            )
            tables[f"{ALL_SOURCE_PHOTOMETRY_PREFIX}{suffix}"] = SyntheticVOParquetTable(
                {
                    "source_id": sids,
                    "phot_g_n_obs": np.full(8, 18, dtype=np.int32),
                    "phot_g_n_cal": np.full(8, 18, dtype=np.int32),
                    "phot_g_n_uncal": np.zeros(8, dtype=np.int32),
                    "phot_g_n_outlier": np.zeros(8, dtype=np.int32),
                    "phot_g_proc_flags": np.zeros(8, dtype=np.int64),
                    "unreliable_g": np.zeros(8, dtype=bool),
                }
            )
            tables[f"{ALL_SOURCE_FLAGS_PREFIX}{suffix}"] = SyntheticVOParquetTable(
                {
                    "source_id": sids,
                    "phot_variable_flag": ["CONSTANT"] * 8,
                    "phot_variable_best_class": [""] * 8,
                }
            )

    _add_region_shards("001", 810_000, ra_hi, dec_hi, (3100.00005, 3120.00005))
    _add_region_shards("002", 820_000, ra_lo, dec_lo, (3140.00005, 3160.00005))

    golden_keys_iterated: list[str] = []
    with GaiaDR4VOParquetClient(
        synthetic_tables=tables,
        cache_dir=tmp_path / "cache_rr",
    ) as client:
        orig_iter_rg = client.iter_row_groups

        def _spy_iter_rg(key: str, *args: Any, **kwargs: Any) -> Any:
            if key.startswith(GOLDEN_EPOCH_ASTROMETRY_PREFIX):
                golden_keys_iterated.append(key)
            return orig_iter_rg(key, *args, **kwargs)

        client.iter_row_groups = _spy_iter_rg  # type: ignore[method-assign]

        rep = run_scal_b1_validation(
            manifest_path=manifest_path,
            output_json_path=tmp_path / "scal_b1_rr.json",
            client=client,
            min_b1a_sources=8,
            min_b1b_sources=6,
            use_tess_point=False,
            is_synthetic=True,
            verbose=False,
        )

    assert rep["b1a_passed"] is True
    assert rep["b1b_audit_complete"] is True
    assert rep["b1a_metrics"]["n_joined_sources"] == 8
    # 8 fuentes x 2 transitos (el 2do transito estaba en rg=1) = 16 transitos unidos
    assert rep["b1a_metrics"]["n_joined_transits"] == 16
    assert rep["b1a_metrics"]["residuals_with_parallel_transport_abs_dec_gt_60"]["n_transits"] == 8

    unique_golden_shards = set(golden_keys_iterated)
    assert unique_golden_shards == {
        f"{GOLDEN_EPOCH_ASTROMETRY_PREFIX}region=001/sector_001.parquet",
        f"{GOLDEN_EPOCH_ASTROMETRY_PREFIX}region=002/sector_001.parquet",
    }


def test_synthetic_b1b_streaming_accumulator_matches_direct_reference() -> None:
    """Verifica equivalencia exacta bit a bit (0..31) y contable entre streaming y calculo directo."""
    from tess_gaia_attribution.diagnostics.s0_runner import (
        B1bStreamingAccumulator,
        _audit_bitmask_column,
        _compute_accounting_direct,
    )

    asp_all: dict[int, tuple[int, int, int, int, int, bool]] = {
        101: (18, 17, 1, 0, 0, False),
        102: (9, 8, 0, 1, 0, False),
        201: (27, 25, 2, 0, 0, False),
        202: (16, 16, 0, 0, 0, False),
    }
    asf_all: dict[int, tuple[str, str]] = {
        101: ("NON_VARIABLE", ""),
        102: ("VARIABLE", "ECL"),
        201: ("VARIABLE", "RR"),
        202: ("POSSIBLE", ""),
    }

    # Shard 1 incluye ademas fuente 999 ausente en asp/asf para verificar inner-join estricto
    shard_1 = [
        {
            "source_id": np.array([101, 101, 102, 102, 999], dtype=np.int64),
            "g_obs_time": np.array([1800.0, 1810.0, 1820.0, np.nan, 1830.0], dtype=np.float64),
            "g_flux_error": np.array([10.0, 11.0, 12.0, 10.0, 10.0], dtype=np.float64),
            "g_n_obs": np.array([9, 9, 9, 0, 9], dtype=np.int64),
            "transit_acq_flags": np.array([0, 1 << 2, 1 << 3, 1 << 3, 1 << 1], dtype=np.int64),
            "transit_proc_flags": np.array([564, 8240, (1 << 13) | 564, 1 << 15, 0], dtype=np.int64),
            "phot_ccd_proc_flags": np.array([0, 1 << 5, 1 << 7, 1 << 15, 0], dtype=np.int64),
        }
    ]
    shard_2 = [
        {
            "source_id": np.array([201, 201, 201, 202, 202], dtype=np.int64),
            "g_obs_time": np.array([1900.0, 1910.0, 1920.0, 1930.0, 1940.0], dtype=np.float64),
            "g_flux_error": np.array([8.0, 0.0, 9.0, 15.0, 14.0], dtype=np.float64),
            "g_n_obs": np.array([9, 9, 9, 8, 8], dtype=np.int64),
            "transit_acq_flags": np.array([0, 1 << 4, 0, 1 << 2, 0], dtype=np.int64),
            "transit_proc_flags": np.array([564, 1 << 15, 1 << 13, 8240, 564], dtype=np.int64),
            "phot_ccd_proc_flags": np.array([1 << 5, 1 << 15, 0, 0, 1 << 5], dtype=np.int64),
        }
    ]

    acc = B1bStreamingAccumulator()
    seen_1 = acc.ingest_shard_epochs_and_finalize_sources(
        shard_1, {101: asp_all[101], 102: asp_all[102]}, {101: asf_all[101], 102: asf_all[102]}
    )
    seen_2 = acc.ingest_shard_epochs_and_finalize_sources(
        shard_2, {201: asp_all[201], 202: asp_all[202]}, {201: asf_all[201], 202: asf_all[202]}
    )
    assert seen_1 == {101, 102}
    assert seen_2 == {201, 202}
    assert acc.n_sources_audited == 4

    # Calculo directo de referencia sobre los mismos transitos unidos
    all_chunks = shard_1 + shard_2
    s_all = np.concatenate([c["source_id"] for c in all_chunks])
    keep = np.isin(s_all, np.array([101, 102, 201, 202], dtype=np.int64))
    s_j = s_all[keep]
    t_j = np.concatenate([c["g_obs_time"] for c in all_chunks])[keep]
    sig_j = np.concatenate([c["g_flux_error"] for c in all_chunks])[keep]
    nobs_j = np.concatenate([c["g_n_obs"] for c in all_chunks])[keep]
    acq_j = np.concatenate([c["transit_acq_flags"] for c in all_chunks])[keep]
    proc_j = np.concatenate([c["transit_proc_flags"] for c in all_chunks])[keep]
    ccd_j = np.concatenate([c["phot_ccd_proc_flags"] for c in all_chunks])[keep]

    hard_j = (nobs_j <= 0) | (~np.isfinite(t_j)) | (~np.isfinite(sig_j)) | (sig_j <= 0.0)
    is_var_j = np.array(
        [asf_all[int(s)][0].strip().upper() == "VARIABLE" for s in s_j],
        dtype=bool,
    )
    is_const_j = np.array(
        [asf_all[int(s)][0].strip().upper() in ("NON_VARIABLE", "CONSTANT") for s in s_j],
        dtype=bool,
    )
    assert int(np.sum(is_const_j)) == 2  # NON_VARIABLE (sid=101), nunca clasificado como VARIABLE
    assert int(np.sum(is_var_j)) == 5    # VARIABLE estricto (sids=102, 201)
    is_ecl_j = np.array(["ECL" in asf_all[int(s)][1].upper() for s in s_j], dtype=bool)

    assert acc.proc_acc.finalize() == _audit_bitmask_column(proc_j, hard_j, is_const_j, is_var_j, is_ecl_j)
    assert acc.acq_acc.finalize() == _audit_bitmask_column(acq_j, hard_j, is_const_j, is_var_j, is_ecl_j)
    assert acc.ccd_acc.finalize() == _audit_bitmask_column(ccd_j, hard_j, is_const_j, is_var_j, is_ecl_j)
    assert acc.accounting_summary() == _compute_accounting_direct(
        s_j, nobs_j, hard_j, asp_all, [101, 102, 201, 202]
    )


def test_synthetic_adaptive_quadtree_region_stratification() -> None:
    """Verifica codificacion adaptativa HEALPix (000, 701013, 9333) y prioridad no ambigua en S_dev."""
    from tess_gaia_attribution.diagnostics.s0_runner import (
        _PartitionSiliconFilter,
        _hpx12_to_adaptive_key,
        _partition_regions_by_strata,
    )

    assert _hpx12_to_adaptive_key(0).startswith("000")
    assert _hpx12_to_adaptive_key(118_603_776).startswith("701013")
    assert _hpx12_to_adaptive_key(167_510_016).startswith("9333")

    ra_gal_sdev, dec_gal_sdev = 135.0, -45.0  # Vela/Puppis: cara 9, |b|<10 y dentro de S_dev
    hpx_gal = int(healpix_ang2pix_nest(4096, np.array([ra_gal_sdev]), np.array([dec_gal_sdev]))[0])
    tok_gal = _hpx12_to_adaptive_key(hpx_gal)[:5]
    assert tok_gal.startswith("9")

    synth_tokens = [
        "000", "0010", "002", "003",
        "1000", "1001", "1010", "1100", "1101",
        "200", "201", "202", "2030", "2031", "2032", "2033",
        "3000", "3001", "3002", "3003",
        "400", "401", "402", "403",
        "500", "501", "502", "503",
        "600", "601", "602", "603",
        "701013",
        tok_gal,
        "9330", "9331", "9332", "9333",
    ]
    ra_g, dec_g = np.meshgrid(np.linspace(1.0, 359.0, 72), np.linspace(-88.0, 88.0, 36))
    ra_flat, dec_flat = ra_g.ravel(), dec_g.ravel()
    hpx_flat = healpix_ang2pix_nest(4096, ra_flat, dec_flat)
    keys_flat = [_hpx12_to_adaptive_key(int(h)) for h in hpx_flat.tolist()]
    sample_by_tok: dict[str, tuple[int, float, float]] = {tok_gal: (hpx_gal, ra_gal_sdev, dec_gal_sdev)}
    for tok in synth_tokens:
        if tok in sample_by_tok:
            continue
        for h_v, r_v, d_v, k_v in zip(hpx_flat.tolist(), ra_flat.tolist(), dec_flat.tolist(), keys_flat):
            if k_v.startswith(tok):
                sample_by_tok[tok] = (int(h_v), float(r_v), float(d_v))
                break

    tables: dict[str, SyntheticVOParquetTable] = {}
    for tok in synth_tokens:
        key_p = f"{GAIA_SOURCE_PREFIX}region={tok}/sector_001/GaiaSource_{tok}_001_001.parquet"
        if tok in sample_by_tok:
            h_v, r_v, d_v = sample_by_tok[tok]
            tables[key_p] = SyntheticVOParquetTable(
                {
                    "source_id": np.array([h_v << 35], dtype=np.int64),
                    "ra": np.array([r_v], dtype=np.float64),
                    "dec": np.array([d_v], dtype=np.float64),
                }
            )
        else:
            tables[key_p] = SyntheticVOParquetTable(
                {
                    "source_id": np.empty(0, dtype=np.int64),
                    "ra": np.empty(0, dtype=np.float64),
                    "dec": np.empty(0, dtype=np.float64),
                }
            )

    manifest = _build_canonical_policy_a_manifest()
    sdev_filter = _PartitionSiliconFilter(manifest, "S_dev", use_tess_point=False)
    with GaiaDR4VOParquetClient(synthetic_tables=tables) as client:
        sa, sb, _ = _partition_regions_by_strata(
            client, GAIA_SOURCE_PREFIX, sdev_filter, stratify_by="galactic_b"
        )

    sa_toks = [r.rstrip("/").rsplit("region=", 1)[-1] for r in sa]
    sb_toks = [r.rstrip("/").rsplit("region=", 1)[-1] for r in sb]
    assert tok_gal in sa_toks
    assert any(t.startswith("2") for t in sb_toks)
    for lst in (sa_toks, sb_toks):
        seen_ambig = False
        for t in lst:
            is_a = t.startswith(("10", "11"))
            if is_a:
                seen_ambig = True
            else:
                assert not seen_ambig, f"Token no ambiguo {t} detras de prefijo ambiguo en {lst}"
