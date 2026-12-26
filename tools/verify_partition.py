"""Verificador local offline del manifiesto de particion S_cal / S_dev / S_test (Politica A).

Usa `tess-point` (`tess_stars2px_function_entry`) sin consultas a Gaia ni descargas FITS
para auditar sobre una esfera Fibonacci determinista (N=50000) + anillos polares CVZ:
1. Disjuncion exacta de sectores y respeto estricto a `--ban-from-test` (33 sectores de Paper I).
2. Cero conflictos de doble particion (`overlap_conflict_discarded == 0`) y cero violaciones
   de barrera espacial >= 180" (`spatial_guard_discarded == 0`) por construccion bajo Politica A.
3. Cobertura de Camaras 1-4, |b| < 10 deg y |b| >= 20 deg, cadencias FFI
   (30m/10m/200s en S_cal y S_dev; 10m/200s con 30m==0 en S_test), puntos multisector
   y brazo de palanca |epoch - 2017.3|.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tess_gaia_attribution.partitions import (  # noqa: E402
    CVZ_ECL_LAT_MIN_DEG,
    CVZ_WEDGE_GUARD_DEG,
    GAIA_DR4_MID_YEAR,
    GUARD_RADIUS_ARCSEC,
    POLAR_CAP_GUARD_LAT_DEG,
    VALID_PARTITIONS,
    PartitionManifest,
    PartitionRecord,
    assign_sky_partition,
    icrs_to_galactic_lat_deg,
    validate_partition_disjointness,
)

# Exactamente los 33 sectores empleados en Paper I, vetados en S_test bajo Politica A
PAPER1_BANNED_SECTORS: tuple[int, ...] = (*range(1, 27), 34, 39, 41, 54, 58, 59, 61)

# Sectores inclinados Norte (+85 deg), excluidos uniformemente en buffer_sectors
NORTH_TILTED_SECTORS: tuple[int, ...] = (14, 15, 16, 24, 25, 26)

# Tabla candidata por defecto bajo Politica A (cunas globales + casquete |beta| <= 88 deg):
DEFAULT_SECTORS_BY_PARTITION: dict[str, tuple[int, ...]] = {
    # Corredor lambda in [1, 119] deg:
    # 30m: S4-S6 (Sur Y1), S18-S19 (Norte Y2) | 10m: S31-S33 (Sur Y3) | 200s: S58-S59 (Norte Y5)
    "S_cal": (4, 5, 6, 18, 19, 31, 32, 33, 58, 59),
    # Corredor lambda in [121, 239] deg:
    # 30m: S8-S10 (Sur Y1), S22-S23 (Norte Y2) | 10m: S35-S37 (Sur Y3), S49-S50 (Norte Y4) | 200s: S62-S64 (Sur Y5)
    "S_dev": (8, 9, 10, 22, 23, 35, 36, 37, 49, 50, 62, 63, 64),
    # Corredor lambda in [241, 359] deg (100% sectores virgenes fuera de los 33 de Paper I):
    # 10m: S27-S28 (Sur Y3), S53, S55 (Norte Y4) | 200s: S56 (Norte Y5), S66-S68 (Sur Y5)
    "S_test": (27, 28, 53, 55, 56, 66, 67, 68),
}

MAX_DEFAULT_SECTOR: int = 69

# Oblicuidad media J2000 IAU 2006 para rotacion inversa ecliptica -> ICRS en anillos polares
_OBLIQUITY_J2000_RAD: float = float(np.deg2rad(84381.406 / 3600.0))
_COS_EPS: float = float(np.cos(_OBLIQUITY_J2000_RAD))
_SIN_EPS: float = float(np.sin(_OBLIQUITY_J2000_RAD))


def sector_ffi_cadence_label(sector: int) -> str:
    """Regimen de cadencia FFI nominal de TESS por numero de sector."""
    if 1 <= sector <= 26:
        return "30min"
    if 27 <= sector <= 55:
        return "10min"
    if sector >= 56:
        return "200s"
    raise ValueError(f"Sector invalido: {sector}.")


def sector_mid_epoch_year(sector: int) -> float:
    """Epoca media aproximada [ano juliano] del sector TESS (S1 mid ~ 2018.60, paso 27.4 d)."""
    if sector <= 0:
        raise ValueError(f"Sector invalido: {sector}.")
    return 2018.60 + (float(sector) - 1.0) * (27.4 / 365.25)


def ecliptic_to_icrs_deg(
    ecl_lon_deg: np.ndarray,
    ecl_lat_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transformacion inversa exacta ecliptica J2000 -> ICRS (RA, Dec) [deg]."""
    lon_rad = np.deg2rad(ecl_lon_deg)
    lat_rad = np.deg2rad(ecl_lat_deg)
    cos_lat = np.cos(lat_rad)
    x_ecl = cos_lat * np.cos(lon_rad)
    y_ecl = cos_lat * np.sin(lon_rad)
    z_ecl = np.sin(lat_rad)

    ux = x_ecl
    uy = y_ecl * _COS_EPS - z_ecl * _SIN_EPS
    uz = y_ecl * _SIN_EPS + z_ecl * _COS_EPS

    ra_deg = np.mod(np.rad2deg(np.arctan2(uy, ux)), 360.0)
    ra_deg = np.where(ra_deg >= 360.0, 0.0, ra_deg)
    dec_deg = np.rad2deg(np.arcsin(np.clip(uz, -1.0, 1.0)))
    return np.asarray(ra_deg, dtype=np.float64), np.asarray(dec_deg, dtype=np.float64)


def generate_audit_sky_grid(n_fibonacci: int = 50000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genera esfera Fibonacci determinista + anillos densos en ambos polos eclipticos."""
    if n_fibonacci < 1000:
        raise ValueError(f"n_fibonacci debe ser >= 1000, recibido {n_fibonacci}.")

    idx = np.arange(n_fibonacci, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (idx + 0.5) / float(n_fibonacci)
    ra_fib = np.mod(np.rad2deg(idx * golden_angle), 360.0)
    dec_fib = np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0)))

    # Anillos polares densos (|beta| >= 72 deg, incluyendo borde |beta| <= 88 y casquete |beta| > 88)
    polar_lats = np.array(
        [
            -89.0,
            -87.9,
            -84.0,
            -81.0,
            -78.0,
            -75.0,
            -72.5,
            72.5,
            75.0,
            78.0,
            81.0,
            84.0,
            87.9,
            89.0,
        ],
        dtype=np.float64,
    )
    polar_lons = np.linspace(0.0, 360.0, 360, endpoint=False, dtype=np.float64)
    lon_grid, lat_grid = np.meshgrid(polar_lons, polar_lats)
    ra_pol, dec_pol = ecliptic_to_icrs_deg(lon_grid.ravel(), lat_grid.ravel())

    ra_all = np.concatenate([ra_fib, ra_pol])
    dec_all = np.concatenate([dec_fib, dec_pol])
    star_ids = np.arange(1, ra_all.size + 1, dtype=np.int64)
    return star_ids, ra_all, dec_all


def parse_int_csv(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    return tuple(sorted(set(vals)))


def build_default_buffer_sectors(
    sectors_by_partition: dict[str, tuple[int, ...]],
    max_sector: int = MAX_DEFAULT_SECTOR,
) -> tuple[int, ...]:
    assigned: set[int] = set()
    for secs in sectors_by_partition.values():
        assigned.update(secs)
    return tuple(sec for sec in range(1, max_sector + 1) if sec not in assigned)


def _unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_rad = np.deg2rad(ra_deg)
    dec_rad = np.deg2rad(dec_deg)
    cos_d = np.cos(dec_rad)
    return np.column_stack((cos_d * np.cos(ra_rad), cos_d * np.sin(ra_rad), np.sin(dec_rad)))


def _prepare_restricted_scinfo(
    tess_stars2px_fn: Any,
    assigned_sectors: list[int],
) -> Any:
    """Inicializa una sola vez la geometria de apuntado de `tess-point` para los sectores activos."""
    probe_res = tess_stars2px_fn(
        np.array([1], dtype=np.int64),
        np.array([0.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
    )
    scinfo = probe_res[8]
    assigned_set = set(int(s) for s in assigned_sectors)
    available_set = {int(s) for s in scinfo.sectors}
    missing = sorted(assigned_set - available_set)
    if missing:
        raise ValueError(
            f"Sectores no disponibles en la tabla de apuntado de tess-point: {missing}."
        )

    keep_idx = [idx for idx, sec in enumerate(scinfo.sectors) if int(sec) in assigned_set]
    scinfo.sectors = scinfo.sectors[keep_idx]
    scinfo.ras = scinfo.ras[keep_idx]
    scinfo.decs = scinfo.decs[keep_idx]
    scinfo.rolls = scinfo.rolls[keep_idx]
    scinfo.midtimes = scinfo.midtimes[keep_idx]
    scinfo.camRa = scinfo.camRa[:, keep_idx]
    scinfo.camDec = scinfo.camDec[:, keep_idx]
    scinfo.fpgObjs = [scinfo.fpgObjs[idx] for idx in keep_idx]
    return scinfo


def run_verification(
    sectors_by_partition: dict[str, tuple[int, ...]],
    buffer_sectors: tuple[int, ...],
    banned_from_test: tuple[int, ...],
    n_fibonacci: int = 50000,
    manifest_version: str = "c1-partition-policy-a-v1",
) -> tuple[bool, PartitionManifest | None, dict[str, Any]]:
    """Ejecuta todas las auditorias geometricas y de cobertura con `tess-point`."""
    if importlib.util.find_spec("tess_stars2px") is None:
        raise RuntimeError(
            "El paquete opcional 'tess-point' no esta instalado en este entorno. "
            "Instalalo ejecutando: pip install tess-point"
        )
    from tess_stars2px import tess_stars2px_function_entry

    failures: list[str] = []

    # 1. Auditoria de conjuntos de sectores y respeto a --ban-from-test
    for i, p_a in enumerate(VALID_PARTITIONS):
        set_a = set(sectors_by_partition[p_a])
        for p_b in VALID_PARTITIONS[i + 1 :]:
            inter = sorted(set_a & set(sectors_by_partition[p_b]))
            if inter:
                failures.append(f"Solapamiento de sectores entre {p_a} y {p_b}: {inter}")
        buf_inter = sorted(set_a & set(buffer_sectors))
        if buf_inter:
            failures.append(f"Solapamiento entre {p_a} y buffer_sectors: {buf_inter}")

    banned_violations = sorted(set(sectors_by_partition["S_test"]) & set(banned_from_test))
    if banned_violations:
        failures.append(f"S_test viola --ban-from-test en sectores: {banned_violations}")

    tilted_counts = {
        p: len(set(sectors_by_partition[p]) & set(NORTH_TILTED_SECTORS))
        for p in VALID_PARTITIONS
    }
    if len(set(tilted_counts.values())) != 1:
        failures.append(
            f"Sectores inclinados Norte (+85 deg) desbalanceados entre particiones: {tilted_counts}"
        )

    if failures:
        return False, None, {"failures": failures}

    manifest = PartitionManifest(
        version=manifest_version,
        sectors_by_partition=sectors_by_partition,
        buffer_sectors=buffer_sectors,
        banned_from_test=banned_from_test,
        cvz_ecl_lat_min_deg=CVZ_ECL_LAT_MIN_DEG,
        cvz_wedge_guard_deg=CVZ_WEDGE_GUARD_DEG,
        polar_cap_guard_lat_deg=POLAR_CAP_GUARD_LAT_DEG,
        guard_radius_arcsec=GUARD_RADIUS_ARCSEC,
    ).sealed()

    # 2. Proyeccion offline con tess-point por bloques reutilizando scinfo
    star_ids, ra_all, dec_all = generate_audit_sky_grid(n_fibonacci=n_fibonacci)
    n_points = ra_all.size

    all_assigned_sectors = sorted(
        sec for secs in manifest.sectors_by_partition.values() for sec in secs
    )
    scinfo = _prepare_restricted_scinfo(tess_stars2px_function_entry, all_assigned_sectors)

    hit_parts_by_point: list[set[str]] = [set() for _ in range(n_points)]
    hit_sectors_by_point: list[set[int]] = [set() for _ in range(n_points)]
    hit_cameras_by_point: list[set[int]] = [set() for _ in range(n_points)]
    saw_silicon = np.zeros(n_points, dtype=bool)

    chunk_size = 2048
    for start in range(0, n_points, chunk_size):
        stop = min(start + chunk_size, n_points)
        res = tess_stars2px_function_entry(
            star_ids[start:stop],
            ra_all[start:stop],
            dec_all[start:stop],
            scInfo=scinfo,
        )
        out_ids = np.asarray(res[0], dtype=np.int64)
        out_sec = np.asarray(res[3], dtype=np.int64)
        out_cam = np.asarray(res[4], dtype=np.int64)

        valid_mask = (out_ids >= 1) & (out_sec >= 1) & (out_cam >= 1) & (out_cam <= 4)
        if not np.any(valid_mask):
            continue

        hit_idx = out_ids[valid_mask] - 1
        hit_sec = out_sec[valid_mask]
        hit_cam = out_cam[valid_mask]
        for pt_i, sec_i, cam_i in zip(hit_idx.tolist(), hit_sec.tolist(), hit_cam.tolist()):
            saw_silicon[pt_i] = True
            part = assign_sky_partition(
                float(ra_all[pt_i]),
                float(dec_all[pt_i]),
                int(sec_i),
                manifest,
            )
            if part is not None:
                hit_parts_by_point[pt_i].add(part)
                hit_sectors_by_point[pt_i].add(int(sec_i))
                hit_cameras_by_point[pt_i].add(int(cam_i))

    observed_indices = np.flatnonzero(saw_silicon)
    n_observed = int(observed_indices.size)
    if n_observed == 0:
        return False, None, {"failures": ["tess-point no devolvio impactos en silicio."]}

    wedge_or_polar_guard_discarded = 0
    overlap_conflict_discarded = 0
    tentative_indices: list[int] = []
    tentative_parts: list[str] = []

    for pt_i in observed_indices.tolist():
        parts = hit_parts_by_point[pt_i]
        if len(parts) == 0:
            wedge_or_polar_guard_discarded += 1
        elif len(parts) > 1:
            overlap_conflict_discarded += 1
        else:
            tentative_indices.append(pt_i)
            tentative_parts.append(next(iter(parts)))

    if overlap_conflict_discarded > 0:
        failures.append(
            f"Conflicto de doble particion detectado: overlap_conflict_discarded={overlap_conflict_discarded} (debe ser 0)."
        )

    # Auditoria de barrera espacial >= 180" entre puntos asignados de particiones distintas
    tent_idx_arr = np.asarray(tentative_indices, dtype=np.int64)
    tent_part_arr = np.asarray(tentative_parts, dtype=object)
    spatial_guard_mask = np.zeros(tent_idx_arr.size, dtype=bool)

    if tent_idx_arr.size >= 2:
        xyz_tent = _unit_xyz(ra_all[tent_idx_arr], dec_all[tent_idx_arr])
        theta_guard_rad = np.deg2rad(manifest.guard_radius_arcsec / 3600.0)
        r_chord = float(2.0 * np.sin(0.5 * theta_guard_rad))
        tree = cKDTree(xyz_tent)
        close_pairs = tree.query_pairs(r=r_chord * (1.0 + 1e-7), output_type="ndarray")
        if close_pairs.size > 0:
            cross = tent_part_arr[close_pairs[:, 0]] != tent_part_arr[close_pairs[:, 1]]
            cross_pairs = close_pairs[cross]
            if cross_pairs.size > 0:
                diffs = xyz_tent[cross_pairs[:, 0]] - xyz_tent[cross_pairs[:, 1]]
                half_chords = np.clip(0.5 * np.linalg.norm(diffs, axis=1), 0.0, 1.0)
                seps = 3600.0 * np.rad2deg(2.0 * np.arcsin(half_chords))
                viol = cross_pairs[seps < (manifest.guard_radius_arcsec - 1e-9)]
                if viol.size > 0:
                    spatial_guard_mask[viol[:, 0]] = True
                    spatial_guard_mask[viol[:, 1]] = True

    spatial_guard_discarded = int(np.sum(spatial_guard_mask))
    if spatial_guard_discarded > 0:
        failures.append(
            f"Violacion de barrera espacial < {manifest.guard_radius_arcsec}\": "
            f"spatial_guard_discarded={spatial_guard_discarded} (debe ser 0 por construccion)."
        )

    retained_mask = ~spatial_guard_mask
    retained_indices = tent_idx_arr[retained_mask]
    retained_parts = tent_part_arr[retained_mask]

    retained_records = [
        PartitionRecord(
            partition=str(part),
            source_id=f"SYNTH_GRID_{int(star_ids[pt_i])}",
            ra_deg=float(ra_all[pt_i]),
            dec_deg=float(dec_all[pt_i]),
            role="target",
        )
        for pt_i, part in zip(retained_indices.tolist(), retained_parts.tolist())
    ]

    validate_partition_disjointness(
        retained_records,
        guard_radius_arcsec=manifest.guard_radius_arcsec,
    )

    gal_b_all = icrs_to_galactic_lat_deg(ra_all, dec_all)
    total_guard_discarded = (
        wedge_or_polar_guard_discarded + overlap_conflict_discarded + spatial_guard_discarded
    )
    discard_fraction = float(total_guard_discarded) / float(n_observed)

    # 3. Cobertura por particion bajo Politica A
    summary_by_partition: dict[str, dict[str, Any]] = {}
    for part in VALID_PARTITIONS:
        p_mask = retained_parts == part
        p_pts = retained_indices[p_mask]
        n_pts = int(p_pts.size)

        cams: set[int] = set()
        cadence_counts = {"30min": 0, "10min": 0, "200s": 0}
        n_multisector = 0
        lever_arms: list[float] = []

        for pt_i in p_pts.tolist():
            cams.update(hit_cameras_by_point[pt_i])
            secs_pt = hit_sectors_by_point[pt_i]
            if len(secs_pt) >= 2:
                n_multisector += 1
            pt_cadences = {sector_ffi_cadence_label(s) for s in secs_pt}
            for cad in pt_cadences:
                cadence_counts[cad] += 1
            for s in secs_pt:
                lever_arms.append(abs(sector_mid_epoch_year(s) - GAIA_DR4_MID_YEAR))

        b_vals = np.abs(gal_b_all[p_pts]) if n_pts > 0 else np.empty(0, dtype=np.float64)
        n_low_b = int(np.sum(b_vals < 10.0))
        n_high_b = int(np.sum(b_vals >= 20.0))

        lever_arr = np.asarray(lever_arms, dtype=np.float64)
        lever_stats = {
            "min_yr": float(np.min(lever_arr)) if lever_arr.size else 0.0,
            "median_yr": float(np.median(lever_arr)) if lever_arr.size else 0.0,
            "max_yr": float(np.max(lever_arr)) if lever_arr.size else 0.0,
        }

        summary_by_partition[part] = {
            "sectors": list(manifest.sectors_by_partition[part]),
            "n_points": n_pts,
            "cameras": sorted(cams),
            "n_gal_low_lt10": n_low_b,
            "n_gal_high_ge20": n_high_b,
            "cadence_points": cadence_counts,
            "n_multisector_points": n_multisector,
            "lever_arm_yr": lever_stats,
        }

        if sorted(cams) != [1, 2, 3, 4]:
            failures.append(f"{part}: faltan camaras TESS, observadas={sorted(cams)}")
        if n_low_b == 0:
            failures.append(f"{part}: sin cobertura en plano galactico |b| < 10 deg")
        if n_high_b == 0:
            failures.append(f"{part}: sin cobertura extragalactica |b| >= 20 deg")

        if part in ("S_cal", "S_dev"):
            for cad_key in ("30min", "10min", "200s"):
                if cadence_counts[cad_key] == 0:
                    failures.append(f"{part}: sin cobertura en cadencia {cad_key}")
        else:
            if cadence_counts["30min"] != 0:
                failures.append(
                    f"S_test: prohibida cadencia 30min bajo Politica A, encontrados={cadence_counts['30min']}"
                )
            for cad_key in ("10min", "200s"):
                if cadence_counts[cad_key] == 0:
                    failures.append(f"S_test: sin cobertura en cadencia {cad_key}")

        if n_multisector == 0:
            failures.append(f"{part}: sin puntos multisector (>= 2 sectores)")

    report = {
        "n_grid_total": int(n_points),
        "n_observed_on_silicon": n_observed,
        "n_retained": int(retained_indices.size),
        "n_wedge_or_polar_guard_discarded": wedge_or_polar_guard_discarded,
        "n_sector_overlap_discarded": overlap_conflict_discarded,
        "n_spatial_180arcsec_discarded": spatial_guard_discarded,
        "total_guard_discard_fraction": discard_fraction,
        "sectors_by_partition": {
            part: list(manifest.sectors_by_partition[part]) for part in VALID_PARTITIONS
        },
        "tilted_north_counts": tilted_counts,
        "n_banned_from_test": len(manifest.banned_from_test),
        "banned_from_test": list(manifest.banned_from_test),
        "partitions": summary_by_partition,
        "failures": failures,
        "sha256": manifest.sha256,
    }
    return len(failures) == 0, manifest, report


def _print_report(report: dict[str, Any]) -> None:
    print("=== AUDITORIA DE PARTICION ESTRICTA C1 — POLITICA A (S_cal / S_dev / S_test) ===")
    if "n_grid_total" in report:
        secs_by_part = report["sectors_by_partition"]
        for part in VALID_PARTITIONS:
            print(f"Sectores {part:<6} ({len(secs_by_part[part]):>2})         : {secs_by_part[part]}")
        print(
            f"Sectores inclinados Norte +85 : {report['tilted_north_counts']} "
            f"(excluidos en buffer: {list(NORTH_TILTED_SECTORS)})"
        )
        print(
            f"Sectores vetados S_test       : {report['n_banned_from_test']} sectores "
            f"({report['banned_from_test']})"
        )
        print(
            f"Malla sintetica determinista  : {report['n_grid_total']} puntos "
            f"(en silicio: {report['n_observed_on_silicon']}, retenidos: {report['n_retained']})"
        )
        print(
            f"Descartes por guarda/borde    : "
            f"cuna_o_polo={report['n_wedge_or_polar_guard_discarded']}, "
            f"solape_doble={report['n_sector_overlap_discarded']}, "
            f"barrera_180\"={report['n_spatial_180arcsec_discarded']} "
            f"-> fraccion fuera de cuna/guarda = {100.0 * report['total_guard_discard_fraction']:.2f}%"
        )
        print("-" * 104)
        header = (
            f"{'Particion':<9} | {'Pts':>6} | {'Cams':<9} | {'|b|<10':>6} | {'|b|>=20':>7} | "
            f"{'30m/10m/200s':<18} | {'MultiSec':>8} | {'|t-2017.3| [yr] (min/med/max)':<30}"
        )
        print(header)
        print("-" * 104)
        for part in VALID_PARTITIONS:
            info = report["partitions"][part]
            cams_str = ",".join(str(c) for c in info["cameras"])
            cads = info["cadence_points"]
            cad_str = f"{cads['30min']}/{cads['10min']}/{cads['200s']}"
            lev = info["lever_arm_yr"]
            lev_str = f"{lev['min_yr']:.2f} / {lev['median_yr']:.2f} / {lev['max_yr']:.2f}"
            print(
                f"{part:<9} | {info['n_points']:>6} | {cams_str:<9} | "
                f"{info['n_gal_low_lt10']:>6} | {info['n_gal_high_ge20']:>7} | "
                f"{cad_str:<18} | {info['n_multisector_points']:>8} | {lev_str:<30}"
            )
        print("-" * 104)
        print(f"SHA-256 manifiesto candidato  : {report['sha256']}")

    failures = report.get("failures", [])
    if failures:
        print("\n[FALLO] Auditoria rechazada:")
        for msg in failures:
            print(f"  - {msg}")
    else:
        print("\n[OK] Todas las invariantes de Politica A (disjuncion, 0 solapes, barrera >= 180\" y cobertura) en verde.")


def build_arg_parser() -> argparse.ArgumentParser:
    default_banned_csv = ",".join(str(sec) for sec in PAPER1_BANNED_SECTORS)
    parser = argparse.ArgumentParser(
        description="Verifica localmente con tess-point el manifiesto S_cal / S_dev / S_test (Politica A)."
    )
    parser.add_argument(
        "--ban-from-test",
        type=str,
        default=default_banned_csv,
        help="Lista CSV de sectores vetados de S_test (por defecto: los 33 sectores de Paper I).",
    )
    parser.add_argument(
        "--n-fibonacci",
        type=int,
        default=50000,
        help="Numero de puntos en la esfera Fibonacci determinista (por defecto: 50000).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="c1-partition-policy-a-v1",
        help="Etiqueta de version del manifiesto.",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Ruta opcional para escribir el JSON sellado con sha256 si todas las pruebas pasan.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if importlib.util.find_spec("tess_stars2px") is None:
        print(
            "ERROR: No se encontro 'tess_stars2px' (paquete 'tess-point').\n"
            "Instala la dependencia opcional en tu entorno local con:\n"
            "  pip install tess-point",
            file=sys.stderr,
        )
        return 2

    banned = parse_int_csv(args.ban_from_test)
    buffers = build_default_buffer_sectors(DEFAULT_SECTORS_BY_PARTITION)

    ok, manifest, report = run_verification(
        sectors_by_partition=DEFAULT_SECTORS_BY_PARTITION,
        buffer_sectors=buffers,
        banned_from_test=banned,
        n_fibonacci=int(args.n_fibonacci),
        manifest_version=str(args.version),
    )
    _print_report(report)

    if not ok or manifest is None:
        return 1

    if args.write_manifest is not None:
        out_path: Path = args.write_manifest
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(manifest.to_dict(include_sha256=True), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Manifiesto sellado escrito en: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
