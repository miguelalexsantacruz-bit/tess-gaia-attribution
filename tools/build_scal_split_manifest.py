"""Constructor y auditor local offline del manifiesto interno de S_cal (S_cal_fit / S_cal_holdout).

Construye y audita un `ScalSplitManifest` (NSIDE=16 por defecto, 70%/30% estratificado
por |b| y cuartiles de densidad) sobre los 10 sectores de `S_cal` del manifiesto padre,
100% offline y sin leer `g_flux`.

Auditorias obligatorias antes de escribir el JSON sellado:
1. `fit_cells ∩ holdout_cells == ∅`.
2. Evaluacion de `assign_scal_split_batch` sobre puntos retenidos de `S_cal` en silicio
   + nube adversarial de estres a +-85" y +-95" de los bordes compartidos `fit`/`holdout`.
3. `validate_scal_split_disjointness(..., guard_radius_arcsec=guard_radius_arcsec)` con 0 violaciones.
4. Cobertura obligatoria en ambos splits (`S_cal_fit` y `S_cal_holdout`):
   - Fraccion global de celdas en `S_cal_fit` dentro de `[0.65, 0.75]`.
   - Las 4 camaras TESS `[1, 2, 3, 4]` presentes en ambos splits.
   - Las 3 cadencias FFI (`30min`, `10min`, `200s`) presentes en ambos splits.
   - Los 3 estratos de latitud galactica (`|b| < 10`, `10 <= |b| < 20`, `|b| >= 20`) en ambos splits.
   - Fraccion de descarte por banda de guarda en `|b| < 10` <= 0.25 (sin percolacion).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SRC_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tess_gaia_attribution.partitions import (  # noqa: E402
    SCAL_SPLIT_FIT_FRACTION,
    SCAL_SPLIT_GUARD_RADIUS_ARCSEC,
    SCAL_SPLIT_NSIDE,
    VALID_GALACTIC_B_STRATA,
    VALID_SCAL_SPLITS,
    PartitionManifest,
    PartitionRecord,
    ScalCellInfo,
    ScalSplitManifest,
    assign_scal_split_batch,
    assign_sky_partition,
    build_scal_split_manifest,
    galactic_b_stratum,
    healpix_ang2pix_nest,
    healpix_nest_pix2xyf,
    healpix_pix2ang_nest,
    healpix_xyf_to_icrs_deg,
    icrs_to_ecliptic_lon_lat_deg,
    icrs_to_galactic_lat_deg,
    validate_scal_split_disjointness,
)
from verify_partition import (  # noqa: E402
    _prepare_restricted_scinfo,
    generate_audit_sky_grid,
    sector_ffi_cadence_label,
)

DEFAULT_PARENT_MANIFEST_PATH = Path(
    r"G:\Mi unidad\tess-gaia-attribution\datos_pesados\manifests\partition_manifest_v1.json"
)
EXPECTED_PARENT_MANIFEST_SHA256: str = (
    "23aa4480d2777b085edfa2ba2b0c87d0bc4948bac348a21e7da963f6cfe79bbd"
)
MAX_LOW_B_GUARD_DISCARD_FRACTION: float = 0.25

# Constantes galacticas IAU/Hipparcos J2000 en ICRS (Liu et al. 2011; Astropy Galactic)
_ALPHA_NGP_RAD: float = float(np.deg2rad(192.85948))
_DELTA_NGP_RAD: float = float(np.deg2rad(27.12825))
_L_NCP_DEG: float = 122.93192


def icrs_to_galactic_lon_lat_deg(
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transforma ICRS (RA, Dec) [deg] a coordenadas galacticas J2000 (l, b) [deg] en NumPy puro."""
    ra_rad = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec_rad = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))

    dra = ra_rad - _ALPHA_NGP_RAD
    cos_dec = np.cos(dec_rad)
    sin_dec = np.sin(dec_rad)
    cos_dngp = np.cos(_DELTA_NGP_RAD)
    sin_dngp = np.sin(_DELTA_NGP_RAD)

    sin_b = sin_dec * sin_dngp + cos_dec * cos_dngp * np.cos(dra)
    b_deg = np.rad2deg(np.arcsin(np.clip(sin_b, -1.0, 1.0)))

    y_l = cos_dec * np.sin(dra)
    x_l = sin_dec * cos_dngp - cos_dec * sin_dngp * np.cos(dra)
    l_deg = np.mod(_L_NCP_DEG - np.rad2deg(np.arctan2(y_l, x_l)), 360.0)
    l_deg = np.where(l_deg >= 360.0, 0.0, l_deg)
    return np.asarray(l_deg, dtype=np.float64), np.asarray(b_deg, dtype=np.float64)


def analytic_galactic_disk_proxy(
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
) -> np.ndarray:
    """Proxy analitico determinista de densidad galactica: exp(-|b|/12) * (1 + 0.5*cos(l))."""
    l_deg, b_deg = icrs_to_galactic_lon_lat_deg(ra_deg, dec_deg)
    proxy = np.exp(-np.abs(b_deg) / 12.0) * (1.0 + 0.5 * np.cos(np.deg2rad(l_deg)))
    return np.asarray(proxy, dtype=np.float64)


def load_parent_manifest(
    path: Path,
    *,
    allow_custom_parent_sha: bool = False,
) -> PartitionManifest:
    """Carga y valida `PartitionManifest` padre y su SHA-256 esperado."""
    data = json.loads(path.read_text(encoding="utf-8"))
    manifest = PartitionManifest.from_dict(data)
    actual_sha = manifest.compute_sha256()
    if not allow_custom_parent_sha and actual_sha != EXPECTED_PARENT_MANIFEST_SHA256:
        raise ValueError(
            "SHA-256 del manifiesto padre no coincide con el esperado: "
            f"obtenido={actual_sha}, esperado={EXPECTED_PARENT_MANIFEST_SHA256}. "
            "Usa --allow-custom-parent-sha solo para pruebas sinteticas."
        )
    return manifest


def load_cell_density_json(path: Path) -> dict[int, float]:
    """Carga conteos reales por celda `{str(pix): count}` desde JSON (sin `g_flux`)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError("El archivo --cell-density-json debe contener un objeto JSON {pix: count}.")
    out: dict[int, float] = {}
    for k, v in raw.items():
        pix_i = int(k)
        val_f = float(v)
        if pix_i < 0:
            raise ValueError(f"Indice HEALPix negativo en --cell-density-json: {pix_i}.")
        if not np.isfinite(val_f) or val_f < 0.0:
            raise ValueError(f"Conteo invalido para pix={pix_i} en --cell-density-json: {v!r}.")
        out[pix_i] = val_f
    return out


def _unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_rad = np.deg2rad(ra_deg)
    dec_rad = np.deg2rad(dec_deg)
    cos_d = np.cos(dec_rad)
    return np.column_stack((cos_d * np.cos(ra_rad), cos_d * np.sin(ra_rad), np.sin(dec_rad)))


def _xyz_to_icrs_deg(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_xy = np.hypot(xyz[..., 0], xyz[..., 1])
    ra_deg = np.mod(np.rad2deg(np.arctan2(xyz[..., 1], xyz[..., 0])), 360.0)
    ra_deg = np.where(ra_deg >= 360.0, 0.0, ra_deg)
    dec_deg = np.rad2deg(np.arctan2(xyz[..., 2], r_xy))
    return np.asarray(ra_deg, dtype=np.float64), np.asarray(dec_deg, dtype=np.float64)


def _build_adversarial_boundary_cloud(
    split_manifest: ScalSplitManifest,
    offsets_arcsec: tuple[float, ...] = (-95.0, -85.0, 85.0, 95.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Genera nube adversarial a +-85" y +-95" de todos los bordes compartidos fit/holdout."""
    ns = split_manifest.nside
    inv_ns = 1.0 / float(ns)
    holdout_set = set(split_manifest.holdout_cells)
    fit_arr = np.asarray(split_manifest.fit_cells, dtype=np.int64)
    if fit_arr.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    faces, ixs, iys = healpix_nest_pix2xyf(ns, fit_arr)
    dt_xy = 1.0e-3 * inv_ns
    din_xy = 1.0e-2 * inv_ns
    delta_probe = min(1.0e-4, 0.01 * inv_ns)
    cos_p = float(np.cos(delta_probe))
    sin_p = float(np.sin(delta_probe))

    offsets_rad = [float(np.deg2rad(off / 3600.0)) for off in offsets_arcsec]
    adv_xyz_list: list[np.ndarray] = []

    for face_i, ix_i, iy_i in zip(faces.tolist(), ixs.tolist(), iys.tolist()):
        x0 = ix_i * inv_ns
        x1 = (ix_i + 1) * inv_ns
        y0 = iy_i * inv_ns
        y1 = (iy_i + 1) * inv_ns
        xc = (ix_i + 0.5) * inv_ns
        yc = (iy_i + 0.5) * inv_ns

        aux_xf = np.array(
            [
                xc, x1, xc, x0,
                xc - dt_xy, x1, xc + dt_xy, x0,
                xc + dt_xy, x1, xc - dt_xy, x0,
                xc, x1 - din_xy, xc, x0 + din_xy,
            ],
            dtype=np.float64,
        )
        aux_yf = np.array(
            [
                y0, yc, y1, yc,
                y0, yc - dt_xy, y1, yc + dt_xy,
                y0, yc + dt_xy, y1, yc - dt_xy,
                y0 + din_xy, yc, y1 - din_xy, yc,
            ],
            dtype=np.float64,
        )
        aux_ra, aux_dec = healpix_xyf_to_icrs_deg(
            np.full(16, face_i, dtype=np.int64),
            np.clip(aux_xf, 0.0, 1.0),
            np.clip(aux_yf, 0.0, 1.0),
        )
        aux_xyz = _unit_xyz(aux_ra, aux_dec)
        u_mid = aux_xyz[0:4]
        u_minus = aux_xyz[4:8]
        u_plus = aux_xyz[8:12]
        u_in = aux_xyz[12:16]

        normals = np.empty((4, 3), dtype=np.float64)
        probes = np.empty((4, 3), dtype=np.float64)
        for e_idx in range(4):
            um = u_mid[e_idx]
            t_raw = u_plus[e_idx] - u_minus[e_idx]
            t_perp = t_raw - float(np.dot(t_raw, um)) * um
            t_hat = t_perp / float(np.linalg.norm(t_perp))
            n_hat = np.cross(um, t_hat)
            n_hat = n_hat / float(np.linalg.norm(n_hat))
            if float(np.dot(n_hat, u_in[e_idx] - um)) > 0.0:
                n_hat = -n_hat
            normals[e_idx] = n_hat
            probes[e_idx] = cos_p * um + sin_p * n_hat

        p_ra, p_dec = _xyz_to_icrs_deg(probes)
        neigh_pix = healpix_ang2pix_nest(ns, p_ra, p_dec)
        for e_idx in range(4):
            if int(neigh_pix[e_idx]) in holdout_set:
                um = u_mid[e_idx]
                nh = normals[e_idx]
                for theta in offsets_rad:
                    adv_xyz_list.append(np.cos(theta) * um + np.sin(theta) * nh)

    if not adv_xyz_list:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    adv_xyz = np.vstack(adv_xyz_list)
    return _xyz_to_icrs_deg(adv_xyz)


def run_scal_split_build_and_audit(
    parent_manifest: PartitionManifest,
    *,
    n_fibonacci: int = 50000,
    nside: int = SCAL_SPLIT_NSIDE,
    fit_fraction: float = SCAL_SPLIT_FIT_FRACTION,
    guard_radius_arcsec: float = SCAL_SPLIT_GUARD_RADIUS_ARCSEC,
    seed: int = 20261228,
    version: str = "c1-scal-split-nside16-v1",
    cell_density_counts: Mapping[int, float] | None = None,
    use_tess_point: bool = True,
) -> tuple[bool, ScalSplitManifest | None, dict[str, Any]]:
    """Proyecta `S_cal` en silicio, construye `ScalSplitManifest` y ejecuta todas las auditorias."""
    failures: list[str] = []
    scal_sectors = list(parent_manifest.sectors_by_partition["S_cal"])
    if not scal_sectors:
        return False, None, {"failures": ["El manifiesto padre no contiene sectores en S_cal."]}

    # 1. Malla determinista de verify_partition + centros de todas las celdas NSIDE en corredor S_cal
    _, ra_grid, dec_grid = generate_audit_sky_grid(n_fibonacci=n_fibonacci)

    npix_total = 12 * int(nside) * int(nside)
    all_pix = np.arange(npix_total, dtype=np.int64)
    ra_centers, dec_centers = healpix_pix2ang_nest(nside, all_pix)
    lon_c, lat_c = icrs_to_ecliptic_lon_lat_deg(ra_centers, dec_centers)
    guard_deg = parent_manifest.cvz_wedge_guard_deg
    lon_c_mod = np.mod(lon_c, 360.0)
    if guard_deg == 0.0:
        in_scal_corridor = (lon_c_mod < 120.0) & (
            np.abs(lat_c) <= parent_manifest.polar_cap_guard_lat_deg
        )
    else:
        in_scal_corridor = (
            (lon_c_mod >= guard_deg)
            & (lon_c_mod <= (120.0 - guard_deg))
            & (np.abs(lat_c) <= parent_manifest.polar_cap_guard_lat_deg)
        )

    ra_all = np.concatenate([ra_grid, ra_centers[in_scal_corridor]])
    dec_all = np.concatenate([dec_grid, dec_centers[in_scal_corridor]])
    n_points = int(ra_all.size)
    star_ids = np.arange(1, n_points + 1, dtype=np.int64)

    hit_sectors_by_point: list[set[int]] = [set() for _ in range(n_points)]
    hit_cameras_by_point: list[set[int]] = [set() for _ in range(n_points)]
    in_scal_silicon = np.zeros(n_points, dtype=bool)

    # 2. Proyeccion offline en silicio de S_cal
    if use_tess_point:
        if importlib.util.find_spec("tess_stars2px") is None:
            raise RuntimeError(
                "El paquete opcional 'tess-point' no esta instalado en este entorno. "
                "Instalalo ejecutando: pip install tess-point"
            )
        from tess_stars2px import tess_stars2px_function_entry

        scinfo = _prepare_restricted_scinfo(tess_stars2px_function_entry, scal_sectors)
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
                part = assign_sky_partition(
                    float(ra_all[pt_i]),
                    float(dec_all[pt_i]),
                    int(sec_i),
                    parent_manifest,
                )
                if part == "S_cal":
                    in_scal_silicon[pt_i] = True
                    hit_sectors_by_point[pt_i].add(int(sec_i))
                    hit_cameras_by_point[pt_i].add(int(cam_i))
    else:
        # Modo sintetico determinista offline (sin tess-point) para pruebas unitarias
        lon_all, lat_all = icrs_to_ecliptic_lon_lat_deg(ra_all, dec_all)
        lon_mod = np.mod(lon_all, 360.0)
        if guard_deg == 0.0:
            corr_mask = (lon_mod < 120.0) & (
                np.abs(lat_all) <= parent_manifest.polar_cap_guard_lat_deg
            )
        else:
            corr_mask = (
                (lon_mod >= guard_deg)
                & (lon_mod <= (120.0 - guard_deg))
                & (np.abs(lat_all) <= parent_manifest.polar_cap_guard_lat_deg)
            )
        n_secs = len(scal_sectors)
        for pt_i in np.flatnonzero(corr_mask).tolist():
            in_scal_silicon[pt_i] = True
            sec_i = scal_sectors[pt_i % n_secs]
            cam_i = 1 + (pt_i % 4)
            hit_sectors_by_point[pt_i].add(int(sec_i))
            hit_cameras_by_point[pt_i].add(int(cam_i))

    obs_indices = np.flatnonzero(in_scal_silicon)
    n_obs = int(obs_indices.size)
    if n_obs == 0:
        return False, None, {"failures": ["No se observaron puntos en silicio de S_cal."]}

    # 3. Construir ScalCellInfo de todas las celdas activas en silicio de S_cal
    ra_obs = ra_all[obs_indices]
    dec_obs = dec_all[obs_indices]
    pix_obs = healpix_ang2pix_nest(nside, ra_obs, dec_obs)

    cell_pts_count: dict[int, int] = {}
    cell_sectors_map: dict[int, set[int]] = {}
    for pt_i, pix_val in zip(obs_indices.tolist(), pix_obs.tolist()):
        cell_pts_count[pix_val] = cell_pts_count.get(pix_val, 0) + 1
        if pix_val not in cell_sectors_map:
            cell_sectors_map[pix_val] = set()
        cell_sectors_map[pix_val].update(hit_sectors_by_point[pt_i])

    active_pix_sorted = sorted(cell_pts_count.keys())
    active_pix_arr = np.asarray(active_pix_sorted, dtype=np.int64)
    c_ra_arr, c_dec_arr = healpix_pix2ang_nest(nside, active_pix_arr)
    c_b_arr = icrs_to_galactic_lat_deg(c_ra_arr, c_dec_arr)

    if cell_density_counts is not None:
        density_source = "gaia_source_counts"
        c_dens_arr = np.asarray(
            [float(cell_density_counts.get(int(p), 0.0)) for p in active_pix_sorted],
            dtype=np.float64,
        )
    else:
        density_source = "analytic_galactic_disk_proxy"
        c_dens_arr = analytic_galactic_disk_proxy(c_ra_arr, c_dec_arr)

    cell_infos: list[ScalCellInfo] = []
    for idx_c, pix_val in enumerate(active_pix_sorted):
        cell_infos.append(
            ScalCellInfo(
                pix=int(pix_val),
                nside=int(nside),
                ra_center_deg=float(c_ra_arr[idx_c]),
                dec_center_deg=float(c_dec_arr[idx_c]),
                galactic_b_deg=float(c_b_arr[idx_c]),
                density_proxy=float(c_dens_arr[idx_c]),
                n_silicon_points=int(cell_pts_count[pix_val]),
                sectors=tuple(sorted(cell_sectors_map[pix_val])),
            )
        )

    split_manifest = build_scal_split_manifest(
        parent_manifest,
        cell_infos,
        version=version,
        fit_fraction=fit_fraction,
        guard_radius_arcsec=guard_radius_arcsec,
        seed=seed,
        density_source=density_source,
    )

    # 4. Auditorias obligatorias
    fit_set = set(split_manifest.fit_cells)
    holdout_set = set(split_manifest.holdout_cells)
    if fit_set & holdout_set:
        failures.append(
            f"Solapamiento prohibido entre fit_cells y holdout_cells: {sorted(fit_set & holdout_set)}."
        )

    n_total_cells = len(fit_set) + len(holdout_set)
    fit_cell_fraction = float(len(fit_set)) / float(n_total_cells)
    if not (0.65 <= fit_cell_fraction <= 0.75):
        failures.append(
            f"Fraccion global de celdas en S_cal_fit fuera de [0.65, 0.75]: {fit_cell_fraction:.4f}."
        )

    rep_sectors_obs = np.asarray(
        [min(hit_sectors_by_point[pt_i]) for pt_i in obs_indices.tolist()],
        dtype=np.int64,
    )
    obs_splits = assign_scal_split_batch(
        ra_obs,
        dec_obs,
        rep_sectors_obs,
        parent_manifest,
        split_manifest,
    )

    # Nube adversarial de estres a +-85" y +-95" de bordes compartidos fit/holdout
    adv_ra, adv_dec = _build_adversarial_boundary_cloud(split_manifest)
    if adv_ra.size > 0:
        adv_splits = assign_scal_split_batch(
            adv_ra,
            adv_dec,
            int(scal_sectors[0]),
            parent_manifest,
            split_manifest,
        )
    else:
        adv_splits = np.empty(0, dtype=object)

    retained_records: list[PartitionRecord] = []
    for rel_i, sp in enumerate(obs_splits.tolist()):
        if sp is not None:
            pt_i = int(obs_indices[rel_i])
            retained_records.append(
                PartitionRecord(
                    partition=str(sp),
                    source_id=f"SCAL_SILICON_{int(star_ids[pt_i])}",
                    ra_deg=float(ra_obs[rel_i]),
                    dec_deg=float(dec_obs[rel_i]),
                    role="target",
                )
            )
    n_adv_retained = 0
    for adv_i, sp in enumerate(adv_splits.tolist()):
        if sp is not None:
            n_adv_retained += 1
            retained_records.append(
                PartitionRecord(
                    partition=str(sp),
                    source_id=f"SCAL_ADV_{adv_i + 1}",
                    ra_deg=float(adv_ra[adv_i]),
                    dec_deg=float(adv_dec[adv_i]),
                    role="k_neighbor",
                )
            )

    try:
        validate_scal_split_disjointness(
            retained_records,
            guard_radius_arcsec=guard_radius_arcsec,
        )
    except ValueError as exc:
        failures.append(f"Fallo validate_scal_split_disjointness: {exc}")

    # Metricas de cobertura y descarte por banda de guarda
    gal_b_obs = icrs_to_galactic_lat_deg(ra_obs, dec_obs)
    obs_retained_mask = np.asarray([sp is not None for sp in obs_splits.tolist()], dtype=bool)
    n_obs_retained = int(np.sum(obs_retained_mask))
    n_obs_discarded = n_obs - n_obs_retained
    global_guard_discard_fraction = float(n_obs_discarded) / float(n_obs)

    low_b_mask = np.abs(gal_b_obs) < 10.0
    n_low_b_total = int(np.sum(low_b_mask))
    n_low_b_discarded = int(np.sum(low_b_mask & (~obs_retained_mask)))
    low_b_guard_discard_fraction = (
        float(n_low_b_discarded) / float(n_low_b_total) if n_low_b_total > 0 else 0.0
    )
    if low_b_guard_discard_fraction > MAX_LOW_B_GUARD_DISCARD_FRACTION:
        failures.append(
            f"Fraccion de descarte por banda de guarda en |b| < 10 deg supera "
            f"{MAX_LOW_B_GUARD_DISCARD_FRACTION:.2f}: {low_b_guard_discard_fraction:.4f}."
        )

    summary_by_split: dict[str, dict[str, Any]] = {}
    for split_name in VALID_SCAL_SPLITS:
        s_mask = np.asarray([sp == split_name for sp in obs_splits.tolist()], dtype=bool)
        s_rel_indices = np.flatnonzero(s_mask)
        n_pts_s = int(s_rel_indices.size)

        cams: set[int] = set()
        cadence_counts = {"30min": 0, "10min": 0, "200s": 0}
        b_strata_counts = {s: 0 for s in VALID_GALACTIC_B_STRATA}

        for rel_i in s_rel_indices.tolist():
            pt_i = int(obs_indices[rel_i])
            cams.update(hit_cameras_by_point[pt_i])
            pt_cads = {sector_ffi_cadence_label(sec) for sec in hit_sectors_by_point[pt_i]}
            for cad in pt_cads:
                cadence_counts[cad] += 1
            b_strata_counts[galactic_b_stratum(float(gal_b_obs[rel_i]))] += 1

        n_cells_s = (
            len(split_manifest.fit_cells)
            if split_name == "S_cal_fit"
            else len(split_manifest.holdout_cells)
        )
        summary_by_split[split_name] = {
            "n_cells": n_cells_s,
            "n_points": n_pts_s,
            "cameras": sorted(cams),
            "cadence_points": cadence_counts,
            "galactic_b_strata_points": b_strata_counts,
        }

        if sorted(cams) != [1, 2, 3, 4]:
            failures.append(f"{split_name}: faltan camaras TESS, observadas={sorted(cams)}.")
        for cad_key in ("30min", "10min", "200s"):
            if cadence_counts[cad_key] == 0:
                failures.append(f"{split_name}: sin cobertura en cadencia {cad_key}.")
        for b_key in VALID_GALACTIC_B_STRATA:
            if b_strata_counts[b_key] == 0:
                failures.append(f"{split_name}: sin cobertura en estrato galactico {b_key}.")

    report: dict[str, Any] = {
        "parent_manifest_version": parent_manifest.version,
        "parent_manifest_sha256": parent_manifest.compute_sha256(),
        "version": split_manifest.version,
        "nside": split_manifest.nside,
        "density_source": split_manifest.density_source,
        "n_active_cells": n_total_cells,
        "n_fit_cells": len(split_manifest.fit_cells),
        "n_holdout_cells": len(split_manifest.holdout_cells),
        "fit_cell_fraction": fit_cell_fraction,
        "n_grid_total": n_points,
        "n_scal_silicon_observed": n_obs,
        "n_scal_silicon_retained": n_obs_retained,
        "n_scal_silicon_guard_discarded": n_obs_discarded,
        "global_guard_discard_fraction": global_guard_discard_fraction,
        "n_low_b_observed": n_low_b_total,
        "n_low_b_guard_discarded": n_low_b_discarded,
        "low_b_guard_discard_fraction": low_b_guard_discard_fraction,
        "n_adversarial_points_tested": int(adv_ra.size),
        "n_adversarial_points_retained": n_adv_retained,
        "splits": summary_by_split,
        "failures": failures,
        "sha256": split_manifest.sha256,
    }
    return len(failures) == 0, split_manifest, report


def _print_report(report: dict[str, Any]) -> None:
    print("=== AUDITORIA DE SUB-PARTICION INTERNA S_cal (S_cal_fit / S_cal_holdout) ===")
    if "n_active_cells" in report:
        print(
            f"Manifiesto padre              : {report['parent_manifest_version']} "
            f"(sha256={report['parent_manifest_sha256'][:16]}...)"
        )
        print(
            f"Celdas NSIDE={report['nside']:<2} activas       : {report['n_active_cells']} "
            f"(fit={report['n_fit_cells']}, holdout={report['n_holdout_cells']}, "
            f"frac_fit={100.0 * report['fit_cell_fraction']:.2f}%)"
        )
        print(f"Fuente de densidad            : {report['density_source']}")
        print(
            f"Puntos en silicio S_cal       : observados={report['n_scal_silicon_observed']}, "
            f"retenidos={report['n_scal_silicon_retained']}, "
            f"guarda={report['n_scal_silicon_guard_discarded']} "
            f"({100.0 * report['global_guard_discard_fraction']:.2f}%)"
        )
        print(
            f"Descarte guarda en |b| < 10   : {report['n_low_b_guard_discarded']}/"
            f"{report['n_low_b_observed']} ({100.0 * report['low_b_guard_discard_fraction']:.2f}%)"
        )
        print(
            f"Nube adversarial (+-85\"/+-95\"): evaluados={report['n_adversarial_points_tested']}, "
            f"retenidos={report['n_adversarial_points_retained']}"
        )
        print("-" * 108)
        header = (
            f"{'Split':<14} | {'Celdas':>6} | {'Pts':>6} | {'Cams':<9} | "
            f"{'30m/10m/200s':<18} | {'|b|<10 / 10-20 / >=20':<24}"
        )
        print(header)
        print("-" * 108)
        for split_name in VALID_SCAL_SPLITS:
            info = report["splits"][split_name]
            cams_str = ",".join(str(c) for c in info["cameras"])
            cads = info["cadence_points"]
            cad_str = f"{cads['30min']}/{cads['10min']}/{cads['200s']}"
            bs = info["galactic_b_strata_points"]
            b_str = f"{bs['abs_b_lt_10']}/{bs['abs_b_10_to_20']}/{bs['abs_b_ge_20']}"
            print(
                f"{split_name:<14} | {info['n_cells']:>6} | {info['n_points']:>6} | "
                f"{cams_str:<9} | {cad_str:<18} | {b_str:<24}"
            )
        print("-" * 108)
        print(f"SHA-256 manifiesto sellado    : {report['sha256']}")

    failures = report.get("failures", [])
    if failures:
        print("\n[FALLO] Auditoria rechazada:")
        for msg in failures:
            print(f"  - {msg}")
    else:
        print(
            "\n[OK] Todas las invariantes de S_cal_fit / S_cal_holdout "
            "(disjuncion, barrera >= 180\", sin percolacion y cobertura) en verde."
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Construye y audita localmente (100% offline, sin g_flux) "
            "el manifiesto S_cal_fit / S_cal_holdout."
        )
    )
    parser.add_argument(
        "--parent-manifest",
        type=Path,
        default=DEFAULT_PARENT_MANIFEST_PATH,
        help="Ruta al PartitionManifest padre (por defecto: manifiesto v1 en Google Drive).",
    )
    parser.add_argument(
        "--allow-custom-parent-sha",
        action="store_true",
        help="Permite un SHA-256 del manifiesto padre distinto del sellado oficial (pruebas sinteticas).",
    )
    parser.add_argument(
        "--n-fibonacci",
        type=int,
        default=50000,
        help="Numero de puntos en la esfera Fibonacci determinista (por defecto: 50000).",
    )
    parser.add_argument(
        "--nside",
        type=int,
        default=SCAL_SPLIT_NSIDE,
        help="NSIDE HEALPix NESTED para la sub-particion de S_cal (por defecto: 16).",
    )
    parser.add_argument(
        "--fit-fraction",
        type=float,
        default=SCAL_SPLIT_FIT_FRACTION,
        help="Fraccion objetivo de celdas en S_cal_fit (por defecto: 0.70).",
    )
    parser.add_argument(
        "--guard-radius-arcsec",
        type=float,
        default=SCAL_SPLIT_GUARD_RADIUS_ARCSEC,
        help="Radio de barrera espacial [arcsec] entre S_cal_fit y S_cal_holdout (por defecto: 180.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261228,
        help="Semilla determinista del RNG (por defecto: 20261228).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="c1-scal-split-nside16-v1",
        help="Etiqueta de version del manifiesto sellado.",
    )
    parser.add_argument(
        "--cell-density-json",
        type=Path,
        default=None,
        help="JSON opcional {str(pix): count} con conteos GaiaSource por celda (sin g_flux).",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Ruta opcional para escribir el JSON sellado si todas las auditorias pasan.",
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

    parent_manifest = load_parent_manifest(
        args.parent_manifest,
        allow_custom_parent_sha=bool(args.allow_custom_parent_sha),
    )
    cell_density_counts = (
        load_cell_density_json(args.cell_density_json)
        if args.cell_density_json is not None
        else None
    )

    ok, split_manifest, report = run_scal_split_build_and_audit(
        parent_manifest,
        n_fibonacci=int(args.n_fibonacci),
        nside=int(args.nside),
        fit_fraction=float(args.fit_fraction),
        guard_radius_arcsec=float(args.guard_radius_arcsec),
        seed=int(args.seed),
        version=str(args.version),
        cell_density_counts=cell_density_counts,
        use_tess_point=True,
    )
    _print_report(report)

    if not ok or split_manifest is None:
        return 1

    if args.write_manifest is not None:
        out_path: Path = args.write_manifest
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(split_manifest.to_dict(include_sha256=True), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Manifiesto sellado escrito en: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
