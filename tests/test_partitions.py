"""Pruebas unitarias SINTETICAS del contrato de particion S_cal / S_dev / S_test (Politica A).

Todos los registros, coordenadas y manifiestos de este archivo son SINTETICOS
y verifican las reglas matematicas de `partitions.py` sin red ni FITS reales.
"""

from __future__ import annotations

import numpy as np
import pytest

from tess_gaia_attribution import (
    CVZ_ECL_LAT_MIN_DEG,
    CVZ_WEDGE_GUARD_DEG,
    GAIA_DR4_MID_YEAR,
    GUARD_RADIUS_ARCSEC,
    POLAR_CAP_GUARD_LAT_DEG,
    PartitionManifest,
    PartitionRecord,
    assign_cvz_wedge,
    assign_sky_partition,
    icrs_to_ecliptic_lon_lat_deg,
    icrs_to_galactic_lat_deg,
    validate_partition_disjointness,
)

# 33 sectores de Paper I vetados en S_test bajo Politica A
SYNTHETIC_PAPER1_BANNED: tuple[int, ...] = (*range(1, 27), 34, 39, 41, 54, 58, 59, 61)

# Oblicuidad media J2000 IAU 2006 para construir puntos SINTETICOS con (lambda, beta) exactos
_EPS_RAD = float(np.deg2rad(84381.406 / 3600.0))


def _synthetic_ecliptic_to_icrs_deg(ecl_lon_deg: float, ecl_lat_deg: float) -> tuple[float, float]:
    """Convierte (lambda, beta) SINTETICOS [deg] a (RA, Dec) ICRS [deg]."""
    lon_r = np.deg2rad(ecl_lon_deg)
    lat_r = np.deg2rad(ecl_lat_deg)
    x_ecl = np.cos(lat_r) * np.cos(lon_r)
    y_ecl = np.cos(lat_r) * np.sin(lon_r)
    z_ecl = np.sin(lat_r)

    ux = x_ecl
    uy = y_ecl * np.cos(_EPS_RAD) - z_ecl * np.sin(_EPS_RAD)
    uz = y_ecl * np.sin(_EPS_RAD) + z_ecl * np.cos(_EPS_RAD)

    ra_deg = float(np.mod(np.rad2deg(np.arctan2(uy, ux)), 360.0))
    dec_deg = float(np.rad2deg(np.arcsin(np.clip(uz, -1.0, 1.0))))
    return ra_deg, dec_deg


def _build_synthetic_manifest() -> PartitionManifest:
    """Construye un manifiesto SINTETICO disjunto bajo Politica A para pruebas unitarias."""
    return PartitionManifest(
        version="synthetic-policy-a-v1",
        sectors_by_partition={
            "S_cal": (4, 5, 31, 58),
            "S_dev": (8, 9, 35, 62),
            "S_test": (27, 28, 53, 67),
        },
        buffer_sectors=(3, 7, 13, 14, 41, 54),
        banned_from_test=SYNTHETIC_PAPER1_BANNED,
        cvz_ecl_lat_min_deg=CVZ_ECL_LAT_MIN_DEG,
        cvz_wedge_guard_deg=CVZ_WEDGE_GUARD_DEG,
        polar_cap_guard_lat_deg=POLAR_CAP_GUARD_LAT_DEG,
        guard_radius_arcsec=GUARD_RADIUS_ARCSEC,
    )


def test_synthetic_frozen_constants_and_coordinate_transforms() -> None:
    """Verifica constantes congeladas y rotaciones exactas sobre puntos SINTETICOS."""
    assert CVZ_ECL_LAT_MIN_DEG == 72.0
    assert CVZ_WEDGE_GUARD_DEG == 1.0
    assert POLAR_CAP_GUARD_LAT_DEG == 88.0
    assert GUARD_RADIUS_ARCSEC == 180.0
    assert GAIA_DR4_MID_YEAR == 2017.3
    assert len(SYNTHETIC_PAPER1_BANNED) == 33

    # Punto sintetico en equinoccio vernal (0, 0) -> (lambda=0, beta=0)
    lon0, lat0 = icrs_to_ecliptic_lon_lat_deg(0.0, 0.0)
    assert abs(float(lon0) - 0.0) < 1e-12
    assert abs(float(lat0) - 0.0) < 1e-12

    # Polo Norte Galactico sintetico IAU J2000 -> b = +90 deg
    b_ngp = icrs_to_galactic_lat_deg(192.85948, 27.12825)
    assert abs(float(b_ngp) - 90.0) < 1e-12


def test_synthetic_global_wedges_guard_bands_and_polar_cap() -> None:
    """Verifica en puntos SINTETICOS: (a) guarda 0/120/240 +-1 deg global y (b) casquete |beta| > 88 deg."""
    manifest = _build_synthetic_manifest()

    # Cunas validas: S_cal [1, 119], S_dev [121, 239], S_test [241, 359]
    assert assign_cvz_wedge(1.0) == "S_cal"
    assert assign_cvz_wedge(60.0) == "S_cal"
    assert assign_cvz_wedge(119.0) == "S_cal"

    assert assign_cvz_wedge(121.0) == "S_dev"
    assert assign_cvz_wedge(180.0) == "S_dev"
    assert assign_cvz_wedge(239.0) == "S_dev"

    assert assign_cvz_wedge(241.0) == "S_test"
    assert assign_cvz_wedge(300.0) == "S_test"
    assert assign_cvz_wedge(359.0) == "S_test"

    # (a) Rechazo (None) en bandas de guarda 0/120/240 +- 1 deg a CUALQUIER latitud (incl. -35 y -78 deg)
    for synthetic_guard_lon in (
        -0.99,
        0.0,
        0.5,
        0.99,
        359.01,
        359.5,
        119.01,
        120.0,
        120.99,
        239.01,
        240.0,
        240.99,
    ):
        assert assign_cvz_wedge(synthetic_guard_lon) is None
        for synthetic_beta in (-35.0, -78.0, 0.0, 42.0, 78.0):
            ra_g, dec_g = _synthetic_ecliptic_to_icrs_deg(synthetic_guard_lon, synthetic_beta)
            assert assign_sky_partition(ra_g, dec_g, sector=4, manifest=manifest) is None
            assert assign_sky_partition(ra_g, dec_g, sector=8, manifest=manifest) is None
            assert assign_sky_partition(ra_g, dec_g, sector=27, manifest=manifest) is None

    # (b) Rechazo (None) en casquete polar |beta| > 88.0 deg (+89.0 y -89.0) incluso en centro de cuna
    for synthetic_polar_beta in (89.0, -89.0, 88.05, -88.05):
        for synthetic_lon, sec in ((60.0, 4), (180.0, 8), (300.0, 27)):
            ra_p, dec_p = _synthetic_ecliptic_to_icrs_deg(synthetic_lon, synthetic_polar_beta)
            assert assign_sky_partition(ra_p, dec_p, sector=sec, manifest=manifest) is None

    # Aceptacion dentro de cuna coincidente para |beta| <= 88.0 deg (tanto fuera como dentro de CVZ)
    for synthetic_beta in (-35.0, -78.0, 87.9):
        ra_cal, dec_cal = _synthetic_ecliptic_to_icrs_deg(60.0, synthetic_beta)
        assert assign_sky_partition(ra_cal, dec_cal, sector=4, manifest=manifest) == "S_cal"
        assert assign_sky_partition(ra_cal, dec_cal, sector=8, manifest=manifest) is None
        assert assign_sky_partition(ra_cal, dec_cal, sector=27, manifest=manifest) is None
        assert assign_sky_partition(ra_cal, dec_cal, sector=3, manifest=manifest) is None


def test_synthetic_no_dual_partition_and_min_barrier_by_construction() -> None:
    """Verifica (c): ningun punto SINTETICO recibe 2 particiones y la barrera minima supera 251\" > 180\"."""
    manifest = _build_synthetic_manifest()
    all_test_sectors = (4, 5, 31, 58, 8, 9, 35, 62, 27, 28, 53, 67, 3, 13, 41)

    synthetic_lons = np.linspace(0.0, 359.5, 144)
    synthetic_lats = np.array([-89.5, -88.0, -78.0, -35.0, 0.0, 35.0, 78.0, 88.0, 89.5])

    for lat_val in synthetic_lats:
        for lon_val in synthetic_lons:
            ra_pt, dec_pt = _synthetic_ecliptic_to_icrs_deg(float(lon_val), float(lat_val))
            assigned = {
                assign_sky_partition(ra_pt, dec_pt, sector=sec, manifest=manifest)
                for sec in all_test_sectors
            }
            non_none = {p for p in assigned if p is not None}
            assert len(non_none) <= 1

    # Caso extremo sintetico en |beta| = 87.999 deg a ambos lados de la frontera 119 vs 121 deg:
    # separacion minima >= 251" > 180" -> validate_partition_disjointness lo acepta sin descartes.
    ra_edge_cal, dec_edge_cal = _synthetic_ecliptic_to_icrs_deg(118.999, 87.999)
    ra_edge_dev, dec_edge_dev = _synthetic_ecliptic_to_icrs_deg(121.001, 87.999)
    assert assign_sky_partition(ra_edge_cal, dec_edge_cal, sector=4, manifest=manifest) == "S_cal"
    assert assign_sky_partition(ra_edge_dev, dec_edge_dev, sector=8, manifest=manifest) == "S_dev"

    validate_partition_disjointness(
        [
            PartitionRecord("S_cal", "SYNTH_EDGE_CAL", ra_edge_cal, dec_edge_cal, "target"),
            PartitionRecord("S_dev", "SYNTH_EDGE_DEV", ra_edge_dev, dec_edge_dev, "target"),
        ],
        guard_radius_arcsec=180.0,
    )


def test_synthetic_manifest_sha256_and_paper1_ban_blocking() -> None:
    """Verifica determinismo de `compute_sha256()`, `polar_cap_guard_lat_deg` y (d) bloqueo Paper I en S_test."""
    m1 = PartitionManifest(
        version="synthetic-hash-v2",
        sectors_by_partition={
            "S_test": (67, 27, 53, 28),
            "S_cal": (58, 4, 31, 5),
            "S_dev": (62, 8, 35, 9),
        },
        buffer_sectors=(54, 41, 3, 14, 13, 7),
        banned_from_test=tuple(reversed(SYNTHETIC_PAPER1_BANNED)),
        cvz_ecl_lat_min_deg=72.0,
        cvz_wedge_guard_deg=1.0,
        polar_cap_guard_lat_deg=88.0,
        guard_radius_arcsec=180.0,
    )
    m2 = _build_synthetic_manifest()
    m2_same_ver = PartitionManifest(
        version="synthetic-hash-v2",
        sectors_by_partition=m2.sectors_by_partition,
        buffer_sectors=m2.buffer_sectors,
        banned_from_test=m2.banned_from_test,
        cvz_ecl_lat_min_deg=m2.cvz_ecl_lat_min_deg,
        cvz_wedge_guard_deg=m2.cvz_wedge_guard_deg,
        polar_cap_guard_lat_deg=m2.polar_cap_guard_lat_deg,
        guard_radius_arcsec=m2.guard_radius_arcsec,
    )

    assert m1.canonical_json() == m2_same_ver.canonical_json()
    assert '"polar_cap_guard_lat_deg":88.0' in m1.canonical_json()
    assert '"sha256"' not in m1.canonical_json()
    assert m1.compute_sha256() == m2_same_ver.compute_sha256()
    sealed = m1.sealed()
    assert PartitionManifest.from_dict(sealed.to_dict()) == sealed

    # Valida rango estricto cvz_ecl_lat_min_deg < polar_cap_guard_lat_deg < 90.0
    for bad_polar in (72.0, 70.0, 90.0, 91.0):
        with pytest.raises(ValueError, match="polar_cap_guard_lat_deg"):
            PartitionManifest(
                version="synthetic-bad-polar",
                sectors_by_partition={"S_cal": (4,), "S_dev": (8,), "S_test": (27,)},
                buffer_sectors=(3,),
                banned_from_test=SYNTHETIC_PAPER1_BANNED,
                cvz_ecl_lat_min_deg=72.0,
                polar_cap_guard_lat_deg=bad_polar,
            )

    # (d) Bloqueo explicito de sectores de Paper I (1, 13, 41, 54) en S_test
    for paper1_sec in (1, 13, 41, 54):
        with pytest.raises(ValueError, match="banned_from_test"):
            PartitionManifest(
                version="synthetic-bad-paper1",
                sectors_by_partition={
                    "S_cal": (4,),
                    "S_dev": (8,),
                    "S_test": (27, paper1_sec),
                },
                buffer_sectors=(3,),
                banned_from_test=SYNTHETIC_PAPER1_BANNED,
            )


def test_synthetic_validate_partition_disjointness_rules() -> None:
    """Verifica aceptacion >= 180\" y rechazo estricto en los casos SINTETICOS (a), (b) y (c)."""
    valid_synthetic_records = [
        PartitionRecord("S_cal", "SYNTH_GAIA_1001", 10.0, 0.0, "target"),
        PartitionRecord("S_cal", "SYNTH_GAIA_1002", 10.0 + 10.0 / 3600.0, 0.0, "k_neighbor"),
        PartitionRecord("S_dev", "SYNTH_GAIA_2001", 10.0, 180.0 / 3600.0, "isolated_cal"),
        PartitionRecord("S_test", "SYNTH_GAIA_3001", 10.0, 360.5 / 3600.0, "clean_sky"),
    ]
    validate_partition_disjointness(valid_synthetic_records, guard_radius_arcsec=180.0)

    # (a) source_id sintetico duplicado entre S_cal y S_dev -> ValueError
    dup_source_records = [
        ("S_cal", "SYNTH_DUP_999", 20.0, -15.0, "target"),
        ("S_dev", "SYNTH_DUP_999", 140.0, 25.0, "k_neighbor"),
    ]
    with pytest.raises(ValueError, match="SYNTH_DUP_999"):
        validate_partition_disjointness(dup_source_records, guard_radius_arcsec=180.0)

    # (b) objetivo sintetico de S_test a 150" de una estrella aislada isolated_cal de S_cal -> ValueError
    target_vs_isolated_150 = [
        ("S_cal", "SYNTH_CAL_ISO_1", 50.0, 0.0, "isolated_cal"),
        ("S_test", "SYNTH_TEST_TGT_1", 50.0, 150.0 / 3600.0, "target"),
    ]
    with pytest.raises(ValueError, match="150.0000"):
        validate_partition_disjointness(target_vs_isolated_150, guard_radius_arcsec=180.0)

    # (c) centro clean_sky sintetico de S_cal a 179" de una vecina k_neighbor de S_dev -> ValueError
    clean_sky_vs_neighbor_179 = [
        ("S_cal", "SYNTH_CAL_SKY_1", 180.0, -30.0, "clean_sky"),
        ("S_dev", "SYNTH_DEV_NEI_1", 180.0, -30.0 + 179.0 / 3600.0, "k_neighbor"),
    ]
    with pytest.raises(ValueError, match="179.0000"):
        validate_partition_disjointness(clean_sky_vs_neighbor_179, guard_radius_arcsec=180.0)
