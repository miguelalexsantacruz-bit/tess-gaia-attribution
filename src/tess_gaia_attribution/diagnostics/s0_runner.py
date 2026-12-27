"""Orquestador de Etapa B1 en `S_cal` y Pre-prueba S0 (Etapa B2) en `S_dev` SIN flujos.

REGLAS ESTRICTAS (Decisiones 002, 004, 005 y 006 / AGENTS.md):
1. Prohibido leer flujos `f_{k,i}` (`g_flux`, `bp_*`, `rp_*`) o `VariEpochFlags`.
2. Etapa B1 (`run_scal_b1_validation`) corre exclusivamente en `S_cal`, auditando:
   - B1(a): convencion `N -> E` y residuos de `scan_angle_rad` frente a
     `EpochAstrometryGoldenSample` con transporte paralelo esferico.
   - B1(b): auditoria bit a bit `0..31` de `transit_proc_flags`, `transit_acq_flags`
     y `phot_ccd_proc_flags` frente a `AllSourcePhotometry` y `AllSourceFlags` con
     acumuladores streaming exactos de memoria constante.
   Nunca congela una regla automaticamente (`rule_status = "pending_human_review"`,
   `gate_b1_passed = False`).
3. Etapa B2 (`run_sdev_pretest_s0`) exige compuerta dura al inicio (`b1a_passed == True`,
   `gate_b1_passed == True` y `rule_status == "frozen"`), verifica el SHA-256 del
   manifiesto de particion y evalua ambos componentes (`brighter` y `fainter`) de cada
   par real `[0.80", 2.5"]` en `S_dev` llamando intacto a `evaluate_pair_s0`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..config import C1Constants, Level1NoiseParams
from ..data.gaia_dr4_voparquet import (
    ALL_SOURCE_FLAGS_PREFIX,
    ALL_SOURCE_PHOTOMETRY_PREFIX,
    COMMANDED_SCAN_LAW_PREFIX,
    EPOCH_PHOTOMETRY_PREFIX,
    GAIA_SOURCE_PREFIX,
    GOLDEN_EPOCH_ASTROMETRY_PREFIX,
    GaiaDR4VOParquetClient,
    PhotometryRejectionRule,
    ScanLawIndex,
    _require_pyarrow,
    compute_pair_sep_and_pa_rad,
    concat_voparquet_tables,
    filter_table_by_source_ids,
    healpix_ang2pix_nest,
    map_dr4_rejected_by_photometry,
    normalize_epoch_photometry_table,
    normalize_golden_epoch_astrometry_table,
    reconstruct_scan_angle_rad,
    verify_scan_law_ne_convention,
    wrap_180_deg,
)
from ..level1.scan_mask import compute_geometric_scan_mask
from ..level1.time_scale import gaia_tcb_to_btjd
from ..partitions import (
    PartitionManifest,
    PartitionRecord,
    assign_sky_partition,
    icrs_to_ecliptic_lon_lat_deg,
    icrs_to_galactic_lat_deg,
    validate_partition_disjointness,
)
from ..types import (
    EphemerisMixture,
    EphemerisMode,
    GaiaNeighbor,
    S0PairGeometry,
    S0PairRecord,
)
from .pretest_s0 import evaluate_pair_s0, summarize_pretest_s0


# ---------------------------------------------------------------------------
# 1. Constantes confirmadas para la Pre-prueba S0 (Decisiones 005 y 006)
# ---------------------------------------------------------------------------

EXPECTED_MANIFEST_SHA256: str = (
    "23aa4480d2777b085edfa2ba2b0c87d0bc4948bac348a21e7da963f6cfe79bbd"
)

DEFAULT_PROVISIONAL_L1_NOISE: Level1NoiseParams = Level1NoiseParams(
    p_out=0.01,
    sigma_out=0.10,
    sigma_jit_inst=0.003,
    sigma_act=0.002,
    is_provisional=True,
)

CANONICAL_S0_PERIOD_D: float = 3.0
CANONICAL_S0_DUTY_CYCLE: float = 0.04  # D = 0.12 d para P = 3.0 d
SENSITIVITY_S0_PERIODS_D: tuple[float, float] = (1.5, 7.0)
CANONICAL_S0_SIGMA_T0_D: float = 2.0e-3
CANONICAL_S0_SIGMA_P_1SEC_D: float = 2.0e-4
CANONICAL_S0_SIGMA_P_MULTISEC_D: float = 5.0e-6
CANONICAL_S0_RHO: float = 0.0

_GAIA_OBMT_REV_NS: float = 21_600.0e9
_BTJD_JD_OFFSET: float = 2_457_000.0
_OBLIQUITY_J2000_RAD: float = float(np.deg2rad(84381.406 / 3600.0))
_PROC_SELF_STATUS: Path = Path("/proc/self/status")
_BIT_INDICES_32: np.ndarray = np.arange(32, dtype=np.int64)
_BIT_MASKS_32_COL: np.ndarray = (np.int64(1) << _BIT_INDICES_32)[:, None]


# ---------------------------------------------------------------------------
# 2. Monitoreo de RSS, manifiesto, sectores TESS y efemerides canonicas S0
# ---------------------------------------------------------------------------


def _current_rss_mb() -> float | None:
    """Lee `VmRSS` [MB] desde `/proc/self/status` en Linux/Colab sin dependencias externas."""
    if not _PROC_SELF_STATUS.exists():
        return None
    text = _PROC_SELF_STATUS.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return float(int(parts[1])) / 1024.0
    return None


def _log_progress(verbose: bool, phase: str, message: str) -> None:
    if not verbose:
        return
    rss_mb = _current_rss_mb()
    rss_str = f"{rss_mb:.1f} MB" if rss_mb is not None else "n/a"
    print(f"[{phase} | RSS={rss_str}] {message}", flush=True)


def load_and_verify_partition_manifest(
    manifest_source: Path | str | Mapping[str, Any] | PartitionManifest,
    *,
    expected_sha256: str | None = EXPECTED_MANIFEST_SHA256,
) -> PartitionManifest:
    """Carga un `PartitionManifest` y verifica su hash SHA-256 canonico."""
    if isinstance(manifest_source, PartitionManifest):
        manifest = manifest_source.sealed()
    elif isinstance(manifest_source, Mapping):
        manifest = PartitionManifest.from_dict(manifest_source).sealed()
    else:
        mpath = Path(manifest_source)
        raw = json.loads(mpath.read_text(encoding="utf-8"))
        manifest = PartitionManifest.from_dict(raw).sealed()

    actual_sha = manifest.compute_sha256()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"SHA-256 del manifiesto de particion ({actual_sha}) no coincide con "
            f"EXPECTED_MANIFEST_SHA256 ({expected_sha256})."
        )
    return manifest


def sector_ffi_cadence_and_texp_d(sector: int) -> tuple[str, float]:
    """Devuelve `(cadence_label, t_exp_tess_d)` para un sector FFI real de TESS."""
    sec = int(sector)
    if 1 <= sec <= 26:
        return "30min", 30.0 / 1440.0
    if 27 <= sec <= 55:
        return "10min", 10.0 / 1440.0
    if sec >= 56:
        return "200s", 200.0 / 86_400.0
    raise ValueError(f"Sector TESS invalido: {sector!r}.")


def approximate_sector_mid_btjd(sector: int) -> float:
    """Epoca media aproximada [d BTJD] de respaldo cuando `tess-point` no esta activo."""
    sec = int(sector)
    if sec <= 0:
        raise ValueError(f"Sector TESS invalido: {sector!r}.")
    return 1339.0 + (float(sec) - 1.0) * 27.4


def deterministic_pair_t0_btjd(
    pair_id: str,
    period_d: float,
    anchor_btjd: float,
) -> float:
    """Sortea deterministicamente `T_0` en `[anchor_btjd, anchor_btjd + P)` via SHA-256(`pair_id`)."""
    if not isinstance(pair_id, str) or not pair_id.strip():
        raise ValueError("pair_id debe ser un string no vacio.")
    if not np.isfinite(period_d) or period_d <= 0.0:
        raise ValueError("period_d debe ser finito y > 0.")
    if not np.isfinite(anchor_btjd):
        raise ValueError("anchor_btjd debe ser finito.")

    digest = hashlib.sha256(pair_id.encode("utf-8")).digest()
    u_phase = int.from_bytes(digest[:8], byteorder="big", signed=False) / float(1 << 64)
    return float(anchor_btjd) + float(u_phase) * float(period_d)


def build_canonical_s0_ephemeris_pair(
    pair_id: str,
    sector_mid_btjd: float,
    t_exp_tess_d: float,
    *,
    period_d: float = CANONICAL_S0_PERIOD_D,
    duty_cycle: float = CANONICAL_S0_DUTY_CYCLE,
    sigma_t0_d: float = CANONICAL_S0_SIGMA_T0_D,
    sigma_p_1sec_d: float = CANONICAL_S0_SIGMA_P_1SEC_D,
    sigma_p_multisec_d: float = CANONICAL_S0_SIGMA_P_MULTISEC_D,
    rho: float = CANONICAL_S0_RHO,
) -> tuple[EphemerisMixture, EphemerisMixture]:
    """Construye `(eph_1sec, eph_multisec)` canonicos para `pair_id` con `D/P = duty_cycle`."""
    t0_btjd = deterministic_pair_t0_btjd(pair_id, period_d, sector_mid_btjd)
    d_tess_d = float(duty_cycle) * float(period_d)

    off_1 = float(rho) * float(sigma_t0_d) * float(sigma_p_1sec_d)
    cov_1 = np.array(
        [[sigma_t0_d ** 2, off_1], [off_1, sigma_p_1sec_d ** 2]],
        dtype=np.float64,
    )
    off_m = float(rho) * float(sigma_t0_d) * float(sigma_p_multisec_d)
    cov_m = np.array(
        [[sigma_t0_d ** 2, off_m], [off_m, sigma_p_multisec_d ** 2]],
        dtype=np.float64,
    )

    eph_1sec = EphemerisMixture(
        modes=(EphemerisMode("P", t0_btjd, float(period_d), cov_1),),
        d_tess_d=d_tess_d,
        t_exp_tess_d=float(t_exp_tess_d),
    )
    eph_multisec = EphemerisMixture(
        modes=(EphemerisMode("P", t0_btjd, float(period_d), cov_m),),
        d_tess_d=d_tess_d,
        t_exp_tess_d=float(t_exp_tess_d),
    )
    return eph_1sec, eph_multisec


class _PartitionSiliconFilter:
    """Filtro espacial para `S_cal` o `S_dev` combinando Politica A vectorizada y `tess-point`."""

    def __init__(
        self,
        manifest: PartitionManifest,
        partition: str,
        *,
        use_tess_point: bool | None = None,
        require_tess_point: bool = False,
    ) -> None:
        if partition not in manifest.sectors_by_partition:
            raise ValueError(f"Particion desconocida: {partition!r}.")
        self.manifest: PartitionManifest = manifest
        self.partition: str = partition
        self.sectors: tuple[int, ...] = manifest.sectors_by_partition[partition]
        if len(self.sectors) == 0:
            raise ValueError(f"La particion {partition!r} no tiene sectores asignados.")

        has_tp = importlib.util.find_spec("tess_stars2px") is not None
        if require_tess_point and not has_tp:
            raise RuntimeError(
                f"Se requiere 'tess-point' para proyectar sectores reales en {partition}. "
                "Instalalo con: pip install -e \".[astro]\""
            )
        self.active_tess_point: bool = (
            has_tp if use_tess_point is None else (bool(use_tess_point) and has_tp)
        )
        if use_tess_point is True and not has_tp:
            raise RuntimeError("use_tess_point=True pero 'tess-point' no esta instalado.")

        self._tp_fn: Any = None
        self._scinfo: Any = None
        self._sector_mid_btjd: dict[int, float] = {
            sec: approximate_sector_mid_btjd(sec) for sec in self.sectors
        }

        if self.active_tess_point:
            from tess_stars2px import tess_stars2px_function_entry

            self._tp_fn = tess_stars2px_function_entry
            probe = tess_stars2px_function_entry(
                np.array([1], dtype=np.int64),
                np.array([0.0], dtype=np.float64),
                np.array([0.0], dtype=np.float64),
            )
            scinfo = probe[8]
            wanted = set(self.sectors)
            keep_idx = [i for i, s in enumerate(scinfo.sectors) if int(s) in wanted]
            if not keep_idx:
                raise ValueError(
                    f"Ningun sector de {partition} ({self.sectors}) existe en tess-point."
                )
            scinfo.sectors = scinfo.sectors[keep_idx]
            scinfo.ras = scinfo.ras[keep_idx]
            scinfo.decs = scinfo.decs[keep_idx]
            scinfo.rolls = scinfo.rolls[keep_idx]
            scinfo.midtimes = scinfo.midtimes[keep_idx]
            scinfo.camRa = scinfo.camRa[:, keep_idx]
            scinfo.camDec = scinfo.camDec[:, keep_idx]
            scinfo.fpgObjs = [scinfo.fpgObjs[i] for i in keep_idx]
            self._scinfo = scinfo
            for sec_val, mid_val in zip(scinfo.sectors.tolist(), scinfo.midtimes.tolist()):
                mid_f = float(mid_val)
                btjd_val = (mid_f - _BTJD_JD_OFFSET) if mid_f > 2_400_000.0 else mid_f
                self._sector_mid_btjd[int(sec_val)] = btjd_val

    def sector_mid_btjd(self, sector: int) -> float:
        return float(self._sector_mid_btjd[int(sector)])

    def corridor_mask(
        self,
        ra_deg: np.ndarray,
        dec_deg: np.ndarray,
        *,
        padding_deg: float = 0.0,
    ) -> np.ndarray:
        """Filtro vectorizado O(N) en NumPy del corredor ecliptico de la particion (Politica A)."""
        ra_arr = np.asarray(ra_deg, dtype=np.float64)
        dec_arr = np.asarray(dec_deg, dtype=np.float64)
        n_pts = ra_arr.size
        out = np.zeros(n_pts, dtype=bool)
        if n_pts == 0:
            return out

        finite = (
            np.isfinite(ra_arr)
            & np.isfinite(dec_arr)
            & (dec_arr >= -90.0)
            & (dec_arr <= 90.0)
        )
        if not np.any(finite):
            return out

        f_idx = np.flatnonzero(finite)
        ecl_lon, ecl_lat = icrs_to_ecliptic_lon_lat_deg(ra_arr[f_idx], dec_arr[f_idx])
        lon = np.mod(ecl_lon, 360.0)
        lon = np.where(lon >= 360.0, 0.0, lon)

        pad = max(0.0, float(padding_deg))
        g = max(0.0, float(self.manifest.cvz_wedge_guard_deg) - pad)
        lat_ok = np.abs(ecl_lat) <= (float(self.manifest.polar_cap_guard_lat_deg) + pad)

        if g == 0.0:
            if self.partition == "S_cal":
                lon_ok = lon < 120.0
            elif self.partition == "S_dev":
                lon_ok = (lon >= 120.0) & (lon < 240.0)
            else:
                lon_ok = lon >= 240.0
        else:
            if self.partition == "S_cal":
                lon_ok = (lon >= g) & (lon <= 120.0 - g)
            elif self.partition == "S_dev":
                lon_ok = (lon >= 120.0 + g) & (lon <= 240.0 - g)
            else:
                lon_ok = (lon >= 240.0 + g) & (lon <= 360.0 - g)

        out[f_idx[lat_ok & lon_ok]] = True
        return out

    def filter_points(
        self,
        ra_deg: np.ndarray,
        dec_deg: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve `(in_partition_mask, ref_sector_per_point)` verificando silicio y Politica A."""
        ra_arr = np.asarray(ra_deg, dtype=np.float64)
        dec_arr = np.asarray(dec_deg, dtype=np.float64)
        n_pts = ra_arr.size
        in_part = np.zeros(n_pts, dtype=bool)
        ref_sec = np.zeros(n_pts, dtype=np.int64)
        if n_pts == 0:
            return in_part, ref_sec

        corr_mask = self.corridor_mask(ra_arr, dec_arr)
        if not np.any(corr_mask):
            return in_part, ref_sec

        cand_idx = np.flatnonzero(corr_mask)

        if not self.active_tess_point:
            default_sec = int(self.sectors[len(self.sectors) // 2])
            for pt_i in cand_idx.tolist():
                assigned = assign_sky_partition(
                    float(ra_arr[pt_i]),
                    float(dec_arr[pt_i]),
                    default_sec,
                    self.manifest,
                )
                if assigned == self.partition:
                    in_part[pt_i] = True
                    ref_sec[pt_i] = default_sec
            return in_part, ref_sec

        hit_sectors: dict[int, list[int]] = {}
        chunk = 2048
        local_ids = np.arange(1, cand_idx.size + 1, dtype=np.int64)
        for start in range(0, cand_idx.size, chunk):
            stop = min(start + chunk, cand_idx.size)
            sub_global = cand_idx[start:stop]
            res = self._tp_fn(
                local_ids[start:stop],
                ra_arr[sub_global],
                dec_arr[sub_global],
                scInfo=self._scinfo,
            )
            out_id = np.asarray(res[0], dtype=np.int64)
            out_sec = np.asarray(res[3], dtype=np.int64)
            out_cam = np.asarray(res[4], dtype=np.int64)
            ok = (out_id >= 1) & (out_sec >= 1) & (out_cam >= 1) & (out_cam <= 4)
            for lid, sec_i in zip(out_id[ok].tolist(), out_sec[ok].tolist()):
                g_i = int(cand_idx[lid - 1])
                part_check = assign_sky_partition(
                    float(ra_arr[g_i]),
                    float(dec_arr[g_i]),
                    int(sec_i),
                    self.manifest,
                )
                if part_check == self.partition:
                    hit_sectors.setdefault(g_i, []).append(int(sec_i))

        for g_i, secs_list in hit_sectors.items():
            uniq_secs = sorted(set(secs_list))
            in_part[g_i] = True
            ref_sec[g_i] = int(uniq_secs[len(uniq_secs) // 2])
        return in_part, ref_sec


def _ecliptic_to_icrs_deg(
    ecl_lon_deg: np.ndarray,
    ecl_lat_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lon_r = np.deg2rad(ecl_lon_deg)
    lat_r = np.deg2rad(ecl_lat_deg)
    cos_b = np.cos(lat_r)
    x_e = cos_b * np.cos(lon_r)
    y_e = cos_b * np.sin(lon_r)
    z_e = np.sin(lat_r)

    cos_eps = np.cos(_OBLIQUITY_J2000_RAD)
    sin_eps = np.sin(_OBLIQUITY_J2000_RAD)
    ux = x_e
    uy = y_e * cos_eps - z_e * sin_eps
    uz = y_e * sin_eps + z_e * cos_eps

    ra_deg = np.mod(np.rad2deg(np.arctan2(uy, ux)), 360.0)
    dec_deg = np.rad2deg(np.arcsin(np.clip(uz, -1.0, 1.0)))
    return np.asarray(ra_deg, dtype=np.float64), np.asarray(dec_deg, dtype=np.float64)


def _probe_region_sample_radec(
    client: GaiaDR4VOParquetClient,
    region_prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Lee una muestra minima `(ra, dec)` o `(ra0, dec0)` del primer shard de una region."""
    keys = client.list_parquet_keys(region_prefix)
    if not keys:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    pf, rf = client.open_parquet_file(keys[0])
    try:
        schema_names = set(pf.schema_arrow.names)
        ra_col = "ra" if "ra" in schema_names else ("ra0" if "ra0" in schema_names else None)
        dec_col = "dec" if "dec" in schema_names else ("dec0" if "dec0" in schema_names else None)
        if ra_col is None or dec_col is None or int(pf.num_row_groups) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        t0 = pf.read_row_group(0, columns=[ra_col, dec_col]).slice(0, 32)
        if t0.num_rows == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        ra_s = _to_f64_clean(t0[ra_col])
        dec_s = _to_f64_clean(t0[dec_col])
        fin = np.isfinite(ra_s) & np.isfinite(dec_s)
        return ra_s[fin], dec_s[fin]
    finally:
        if rf is not None:
            client.total_bytes_downloaded += rf.bytes_downloaded
            client.total_range_requests += rf.num_range_requests
            rf.close()


def _hpx12_to_adaptive_key(h12: int) -> str:
    """Codifica un indice HEALPix NESTED nside=4096 como str(face) + 12 digitos base 4."""
    face = int(h12) >> 24
    rem = int(h12) & ((1 << 24) - 1)
    qdigits = "".join(str((rem >> (2 * (11 - k))) & 3) for k in range(12))
    return f"{face}{qdigits}"


def _spread_order_adaptive(items: list[tuple[bool, int, str, str]]) -> list[str]:
    """Ordena regiones no ambiguas primero con dispersion diadica determinista, luego ambiguas."""
    unambig = sorted([it for it in items if not it[0]], key=lambda x: x[2])
    ambig = sorted([it for it in items if it[0]], key=lambda x: (-x[1], x[2]))
    strong = [it for it in unambig if it[1] >= 2]
    weak = [it for it in unambig if it[1] < 2]

    def _van_der_corput_spread(seq: list[tuple[bool, int, str, str]]) -> list[str]:
        n = len(seq)
        if n <= 2:
            return [x[3] for x in seq]
        order: list[int] = []
        seen_i: set[int] = set()
        step = max(1, n // 2)
        while len(order) < n:
            for idx in range(0, n, step):
                if idx not in seen_i:
                    seen_i.add(idx)
                    order.append(idx)
            step = 1 if step <= 1 else step // 2
        return [seq[idx][3] for idx in order]

    return _van_der_corput_spread(strong) + _van_der_corput_spread(weak) + [x[3] for x in ambig]


def _partition_regions_by_strata(
    client: GaiaDR4VOParquetClient,
    product_prefix: str,
    silicon_filter: _PartitionSiliconFilter,
    *,
    stratify_by: str,
) -> tuple[list[str], list[str], list[str]]:
    """Clasifica regiones `region=<token>/` que intersectan silicio real en (estrato_A, estrato_B, otros)."""
    regions = client.list_product_regions(product_prefix)
    if not regions:
        return [], [], []

    reg_by_token: dict[str, str] = {}
    reg_by_id: dict[int, str] = {}
    for r_pref in regions:
        tok = r_pref.rstrip("/").rsplit("region=", 1)[-1]
        if tok.isdigit():
            reg_by_token[tok] = r_pref
            reg_by_id[int(tok)] = r_pref

    # Caso 1: conjunto pequeno/parcial (espejo local o pruebas sinteticas)
    is_full_healpix = any(len(reg_by_id) == 12 * (4 ** order) for order in range(0, 7))
    if not is_full_healpix and len(regions) <= 32:
        bucket_a_small: list[str] = []
        bucket_b_small: list[str] = []
        bucket_other_small: list[str] = []
        for r_pref in regions:
            ra_s, dec_s = _probe_region_sample_radec(client, r_pref)
            if ra_s.size > 0:
                corr_s = silicon_filter.corridor_mask(ra_s, dec_s)
                ra_s, dec_s = ra_s[corr_s], dec_s[corr_s]
            if ra_s.size == 0:
                bucket_other_small.append(r_pref)
                continue
            if stratify_by == "high_dec":
                if np.any(np.abs(dec_s) > 60.0):
                    bucket_a_small.append(r_pref)
                else:
                    bucket_b_small.append(r_pref)
            elif stratify_by == "galactic_b":
                abs_b = np.abs(icrs_to_galactic_lat_deg(ra_s, dec_s))
                if np.any(abs_b < 10.0):
                    bucket_a_small.append(r_pref)
                elif np.any(abs_b >= 20.0):
                    bucket_b_small.append(r_pref)
                else:
                    bucket_other_small.append(r_pref)
            else:
                bucket_a_small.append(r_pref)
        return bucket_a_small, bucket_b_small, bucket_other_small

    if not reg_by_token:
        return list(regions), [], []

    # Caso 2: quadtree adaptativo HEALPix (Gaia DR4 real: tokens numericos de longitud variable)
    token_lengths = sorted({len(t) for t in reg_by_token})
    is_adaptive_quadtree = (not is_full_healpix) and len(reg_by_token) > 32 and len(token_lengths) > 1

    if is_adaptive_quadtree:
        unambig_tokens = sorted(t for t in reg_by_token if t[0] in "023456789")
        if unambig_tokens:
            probe_tok = unambig_tokens[len(unambig_tokens) // 2]
            ra_p, dec_p = _probe_region_sample_radec(client, reg_by_token[probe_tok])
            if ra_p.size > 0:
                hpx_p = healpix_ang2pix_nest(4096, ra_p, dec_p)
                if not any(
                    _hpx12_to_adaptive_key(int(h)).startswith(probe_tok)
                    for h in hpx_p.tolist()
                ):
                    return list(regions), [], []

        part = silicon_filter.partition
        if part == "S_cal":
            lons = np.linspace(2.0, 118.0, 72, dtype=np.float64)
        elif part == "S_dev":
            lons = np.linspace(122.0, 238.0, 72, dtype=np.float64)
        else:
            lons = np.linspace(242.0, 358.0, 72, dtype=np.float64)
        lats = np.linspace(-87.5, 87.5, 64, dtype=np.float64)
        lon_g, lat_g = np.meshgrid(lons, lats)
        ra_grid, dec_grid = _ecliptic_to_icrs_deg(lon_g.ravel(), lat_g.ravel())

        in_mask, _ = silicon_filter.filter_points(ra_grid, dec_grid)
        if not np.any(in_mask):
            return list(regions), [], []

        ra_in = ra_grid[in_mask]
        dec_in = dec_grid[in_mask]
        gal_b_in = np.abs(icrs_to_galactic_lat_deg(ra_in, dec_in))
        hpx12_in = healpix_ang2pix_nest(4096, ra_in, dec_in)
        keys_in = [_hpx12_to_adaptive_key(int(h)) for h in hpx12_in.tolist()]

        hits_by_prefix: dict[str, list[int]] = {}
        for i_pt, k_str in enumerate(keys_in):
            for length in token_lengths:
                if len(k_str) >= length:
                    hits_by_prefix.setdefault(k_str[:length], []).append(i_pt)

        raw_a: list[tuple[bool, int, str, str]] = []
        raw_b: list[tuple[bool, int, str, str]] = []
        raw_other: list[tuple[bool, int, str, str]] = []

        for tok, r_pref in reg_by_token.items():
            idxs = hits_by_prefix.get(tok)
            if not idxs:
                continue
            is_ambig = tok.startswith(("10", "11"))
            if stratify_by == "high_dec":
                n_hi = int(np.sum(np.abs(dec_in[idxs]) > 60.0))
                n_lo = len(idxs) - n_hi
                if n_hi > 0 and n_hi >= n_lo:
                    raw_a.append((is_ambig, n_hi, tok, r_pref))
                else:
                    raw_b.append((is_ambig, n_lo, tok, r_pref))
            elif stratify_by == "galactic_b":
                b_sub = gal_b_in[idxs]
                n_low = int(np.sum(b_sub < 10.0))
                n_high = int(np.sum(b_sub >= 20.0))
                if n_low > 0 and n_low >= n_high:
                    raw_a.append((is_ambig, n_low, tok, r_pref))
                elif n_high > 0:
                    raw_b.append((is_ambig, n_high, tok, r_pref))
                else:
                    raw_other.append((is_ambig, len(idxs), tok, r_pref))
            else:
                raw_a.append((is_ambig, len(idxs), tok, r_pref))

        if raw_a or raw_b or raw_other:
            return (
                _spread_order_adaptive(raw_a),
                _spread_order_adaptive(raw_b),
                _spread_order_adaptive(raw_other),
            )
        return list(regions), [], []

    # Caso 3: malla HEALPix fija (12 * 4^order)
    detected_nside: int | None = None
    for order in range(0, 7):
        if len(reg_by_id) == 12 * (4 ** order):
            detected_nside = 1 << order
            break
    if detected_nside is None:
        max_id = max(reg_by_id.keys())
        for order in range(0, 7):
            if max_id < 12 * (4 ** order):
                detected_nside = 1 << order
                break
    if detected_nside is None:
        return list(regions), [], []

    probe_id = sorted(reg_by_id.keys())[len(reg_by_id) // 2]
    probe_pref = f"{GAIA_SOURCE_PREFIX}region={probe_id:03d}/"
    ra_p, dec_p = _probe_region_sample_radec(client, probe_pref)
    if ra_p.size == 0:
        ra_p, dec_p = _probe_region_sample_radec(client, reg_by_id[probe_id])
    if ra_p.size > 0:
        hpx_s = healpix_ang2pix_nest(detected_nside, ra_p, dec_p)
        if not np.any(hpx_s == probe_id):
            return list(regions), [], []

    part = silicon_filter.partition
    if part == "S_cal":
        lons = np.linspace(2.0, 118.0, 45, dtype=np.float64)
    elif part == "S_dev":
        lons = np.linspace(122.0, 238.0, 45, dtype=np.float64)
    else:
        lons = np.linspace(242.0, 358.0, 45, dtype=np.float64)
    lats = np.linspace(-87.5, 87.5, 40, dtype=np.float64)
    lon_g, lat_g = np.meshgrid(lons, lats)
    ra_grid, dec_grid = _ecliptic_to_icrs_deg(lon_g.ravel(), lat_g.ravel())

    in_mask, _ = silicon_filter.filter_points(ra_grid, dec_grid)
    if not np.any(in_mask):
        return list(regions), [], []

    ra_in = ra_grid[in_mask]
    dec_in = dec_grid[in_mask]
    reg_hits = healpix_ang2pix_nest(detected_nside, ra_in, dec_in)
    gal_b_in = icrs_to_galactic_lat_deg(ra_in, dec_in)

    bucket_a: list[str] = []
    bucket_b: list[str] = []
    bucket_other: list[str] = []

    for rid in sorted(set(int(x) for x in reg_hits.tolist())):
        if rid not in reg_by_id:
            continue
        pts_m = reg_hits == rid
        r_pref = reg_by_id[rid]
        if stratify_by == "high_dec":
            if np.any(np.abs(dec_in[pts_m]) > 60.0):
                bucket_a.append(r_pref)
            else:
                bucket_b.append(r_pref)
        elif stratify_by == "galactic_b":
            abs_b = np.abs(gal_b_in[pts_m])
            if np.any(abs_b < 10.0):
                bucket_a.append(r_pref)
            elif np.any(abs_b >= 20.0):
                bucket_b.append(r_pref)
            else:
                bucket_other.append(r_pref)
        else:
            bucket_a.append(r_pref)

    return bucket_a, bucket_b, bucket_other


def _lazy_region_shard_keys(
    client: GaiaDR4VOParquetClient,
    region_prefixes: Sequence[str],
) -> Iterator[str]:
    """Lista shards `.parquet` perezosamente region por region (sin pre-listar todas)."""
    for reg_pref in region_prefixes:
        for key in client.list_parquet_keys(reg_pref):
            yield key


def _iter_partition_shard_keys(
    client: GaiaDR4VOParquetClient,
    product_prefix: str,
    silicon_filter: _PartitionSiliconFilter,
    *,
    stratify_by: str,
) -> Iterator[str]:
    """Itera claves `.parquet` alternando round-robin (1 shard por turno) entre estratos A y B."""
    strata_a, strata_b, strata_other = _partition_regions_by_strata(
        client,
        product_prefix,
        silicon_filter,
        stratify_by=stratify_by,
    )
    if not strata_a and not strata_b and not strata_other:
        for k in client.list_parquet_keys(product_prefix):
            yield k
        return

    it_a = _lazy_region_shard_keys(client, strata_a)
    it_b = _lazy_region_shard_keys(client, strata_b)
    a_alive = len(strata_a) > 0
    b_alive = len(strata_b) > 0

    while a_alive or b_alive:
        if a_alive:
            nxt_a = next(it_a, None)
            if nxt_a is None:
                a_alive = False
            else:
                yield nxt_a
        if b_alive:
            nxt_b = next(it_b, None)
            if nxt_b is None:
                b_alive = False
            else:
                yield nxt_b

    for k_other in _lazy_region_shard_keys(client, strata_other):
        yield k_other


def _to_f64_clean(col: Any) -> np.ndarray:
    obj = col.to_numpy(zero_copy_only=False)
    if obj.dtype == object:
        return np.array([np.nan if v is None else float(v) for v in obj.tolist()], dtype=np.float64)
    return np.asarray(obj, dtype=np.float64)


def _to_bool_clean(col: Any) -> np.ndarray:
    py = col.to_pylist()
    return np.array([False if v is None else bool(v) for v in py], dtype=bool)


def _to_str_clean(col: Any) -> list[str]:
    out: list[str] = []
    for v in col.to_pylist():
        if v is None:
            out.append("")
        elif isinstance(v, bytes):
            out.append(v.decode("utf-8", errors="replace").strip())
        else:
            out.append(str(v).strip())
    return out


# ---------------------------------------------------------------------------
# 3. Carga de `Auxiliary/CommandedScanLaw` con verificacion N -> E y cache
# ---------------------------------------------------------------------------


def load_or_build_scan_law(
    client: GaiaDR4VOParquetClient,
    *,
    cache_path: Path | str | None = None,
    verify_ne: bool = True,
    max_verify_rows: int = 200_000,
) -> tuple[ScanLawIndex, dict[str, Any]]:
    """Construye o recupera de cache `ScanLawIndex` y ejecuta `verify_scan_law_ne_convention`."""
    cpath = Path(cache_path) if cache_path is not None else None
    keys = client.list_parquet_keys(COMMANDED_SCAN_LAW_PREFIX)
    if not keys and (cpath is None or not cpath.exists()):
        raise FileNotFoundError(
            f"No se encontraron archivos VOParquet bajo {COMMANDED_SCAN_LAW_PREFIX!r}."
        )

    ne_report: dict[str, Any] = {}
    cached_index: ScanLawIndex | None = None
    if cpath is not None and cpath.exists():
        cached_index = ScanLawIndex.load_cache(cpath)
        if not verify_ne or not keys:
            return cached_index, ne_report

    b1_parts: list[np.ndarray] = []
    r1_parts: list[np.ndarray] = []
    d1_parts: list[np.ndarray] = []
    s1_parts: list[np.ndarray] = []

    b2_parts: list[np.ndarray] = []
    r2_parts: list[np.ndarray] = []
    d2_parts: list[np.ndarray] = []
    s2_parts: list[np.ndarray] = []

    ne_done = not verify_ne

    for key in keys:
        schema_names, xml_desc = client.inspect_schema_and_xml(key)
        obmt_col = "obmt_time" if "obmt_time" in schema_names else (
            "obmt_time_ns" if "obmt_time_ns" in schema_names else None
        )
        req_cols = [
            "bjd_fov1",
            "bjd_fov2",
            "ra_fov1",
            "dec_fov1",
            "scan_angle_fov1",
            "ra_fov2",
            "dec_fov2",
            "scan_angle_fov2",
        ]
        opt_cols = [obmt_col] if (obmt_col is not None and not ne_done) else []

        if cached_index is not None and not ne_done:
            pf, rf = client.open_parquet_file(key)
            try:
                tbl = pf.read_row_group(0, columns=req_cols + opt_cols)
            finally:
                if rf is not None:
                    client.total_bytes_downloaded += rf.bytes_downloaded
                    client.total_range_requests += rf.num_range_requests
                    rf.close()
        else:
            tbl = client.read_key_columns(key, req_cols, optional_columns=opt_cols)

        ra_unit = xml_desc.get("ra_fov1", {}).get("unit", "").lower()
        sa_unit = xml_desc.get("scan_angle_fov1", {}).get("unit", "").lower()
        ra_in_rad = "rad" in ra_unit
        sa_in_rad = "rad" in sa_unit

        r1 = _to_f64_clean(tbl["ra_fov1"])
        d1 = _to_f64_clean(tbl["dec_fov1"])
        s1 = _to_f64_clean(tbl["scan_angle_fov1"])
        r2 = _to_f64_clean(tbl["ra_fov2"])
        d2 = _to_f64_clean(tbl["dec_fov2"])
        s2 = _to_f64_clean(tbl["scan_angle_fov2"])
        b1 = _to_f64_clean(tbl["bjd_fov1"])
        b2 = _to_f64_clean(tbl["bjd_fov2"])

        if ra_in_rad:
            r1, d1 = np.rad2deg(r1), np.rad2deg(d1)
            r2, d2 = np.rad2deg(r2), np.rad2deg(d2)
        if sa_in_rad:
            s1, s2 = np.rad2deg(s1), np.rad2deg(s2)

        if not ne_done and tbl.num_rows >= 2:
            n_v = min(int(max_verify_rows), int(tbl.num_rows))
            if obmt_col is not None and obmt_col in tbl.column_names:
                obmt_arr = tbl[obmt_col].slice(0, n_v).to_numpy(zero_copy_only=False)
                obmt_unit = xml_desc.get(obmt_col, {}).get("unit", "").lower()
                if "rev" in obmt_unit:
                    obmt_ns = np.asarray(obmt_arr, dtype=np.float64) * _GAIA_OBMT_REV_NS
                elif obmt_unit in ("s", "sec", "second", "seconds"):
                    obmt_ns = np.asarray(obmt_arr, dtype=np.float64) * 1.0e9
                else:
                    diffs = np.diff(np.asarray(obmt_arr, dtype=np.float64))
                    pos_d = diffs[np.isfinite(diffs) & (diffs > 0.0)]
                    med_step = float(np.median(pos_d)) if pos_d.size > 0 else 1.0e10
                    if med_step < 1.0:
                        obmt_ns = np.asarray(obmt_arr, dtype=np.float64) * _GAIA_OBMT_REV_NS
                    elif med_step < 1.0e5:
                        obmt_ns = np.asarray(obmt_arr, dtype=np.float64) * 1.0e9
                    else:
                        obmt_ns = obmt_arr
            else:
                obmt_ns = (b1[:n_v] - b1[0]) * 86_400.0e9

            ne_fov1 = verify_scan_law_ne_convention(r1[:n_v], d1[:n_v], s1[:n_v], obmt_ns)
            ne_fov2 = verify_scan_law_ne_convention(r2[:n_v], d2[:n_v], s2[:n_v], obmt_ns)
            ne_report = {
                "fov1": ne_fov1,
                "fov2": ne_fov2,
                "is_ne_convention": bool(
                    ne_fov1["is_ne_convention"] and ne_fov2["is_ne_convention"]
                ),
            }
            ne_done = True
            if cached_index is not None:
                del tbl
                return cached_index, ne_report

        m1 = np.isfinite(b1) & np.isfinite(r1) & np.isfinite(d1) & np.isfinite(s1)
        m2 = np.isfinite(b2) & np.isfinite(r2) & np.isfinite(d2) & np.isfinite(s2)
        b1_parts.append(b1[m1])
        r1_parts.append(r1[m1].astype(np.float32, copy=False))
        d1_parts.append(d1[m1].astype(np.float32, copy=False))
        s1_parts.append(s1[m1].astype(np.float32, copy=False))
        b2_parts.append(b2[m2])
        r2_parts.append(r2[m2].astype(np.float32, copy=False))
        d2_parts.append(d2[m2].astype(np.float32, copy=False))
        s2_parts.append(s2[m2].astype(np.float32, copy=False))
        del tbl

    index = ScanLawIndex(
        bjd_fov1=np.concatenate(b1_parts),
        ra_fov1_deg=np.concatenate(r1_parts),
        dec_fov1_deg=np.concatenate(d1_parts),
        scan_angle_fov1_deg=np.concatenate(s1_parts),
        bjd_fov2=np.concatenate(b2_parts),
        ra_fov2_deg=np.concatenate(r2_parts),
        dec_fov2_deg=np.concatenate(d2_parts),
        scan_angle_fov2_deg=np.concatenate(s2_parts),
    )
    if cpath is not None:
        index.save_cache(cpath)
    return index, ne_report


# ---------------------------------------------------------------------------
# 4. Acumuladores streaming exactos y Etapa B1 en `S_cal`
# ---------------------------------------------------------------------------


def _residual_summary_deg(dpsi_mod180_deg: np.ndarray) -> dict[str, Any]:
    if dpsi_mod180_deg.size == 0:
        return {
            "n_transits": 0,
            "median_abs_deg": None,
            "p99_abs_deg": None,
            "mean_bias_deg": None,
        }
    abs_v = np.abs(dpsi_mod180_deg)
    return {
        "n_transits": int(dpsi_mod180_deg.size),
        "median_abs_deg": float(np.median(abs_v)),
        "p99_abs_deg": float(np.percentile(abs_v, 99.0)),
        "mean_bias_deg": float(np.mean(dpsi_mod180_deg)),
    }


def _safe_ratio(num: float, den: float) -> float | None:
    if den <= 0.0:
        return None
    val = float(num) / float(den)
    return val if np.isfinite(val) else None


def _audit_bitmask_column(
    flags_arr: np.ndarray,
    hard_invalid: np.ndarray,
    is_constant_transit: np.ndarray,
    is_variable_transit: np.ndarray,
    is_eclipsing_transit: np.ndarray,
) -> list[dict[str, Any]]:
    """Auditoria bit a bit directa en memoria (implementacion de referencia independiente)."""
    flags_arr = np.asarray(flags_arr, dtype=np.int64)
    hard_invalid = np.asarray(hard_invalid, dtype=bool)
    is_constant_transit = np.asarray(is_constant_transit, dtype=bool)
    is_variable_transit = np.asarray(is_variable_transit, dtype=bool)
    is_eclipsing_transit = np.asarray(is_eclipsing_transit, dtype=bool)
    n_tot = int(flags_arr.size)
    n_hard = int(np.sum(hard_invalid))
    n_const = int(np.sum(is_constant_transit))
    n_var = int(np.sum(is_variable_transit))
    n_ecl = int(np.sum(is_eclipsing_transit))

    rows: list[dict[str, Any]] = []
    for bit in range(32):
        mask_val = 1 << bit
        active = (flags_arr & mask_val) != 0
        n_act = int(np.sum(active))
        co_inv = int(np.sum(active & hard_invalid))
        r_tot = (float(n_act) / float(n_tot)) if n_tot > 0 else 0.0
        r_const = (float(np.sum(active & is_constant_transit)) / float(n_const)) if n_const > 0 else 0.0
        r_var = (float(np.sum(active & is_variable_transit)) / float(n_var)) if n_var > 0 else 0.0
        r_ecl = (float(np.sum(active & is_eclipsing_transit)) / float(n_ecl)) if n_ecl > 0 else 0.0
        rows.append(
            {
                "bit": bit,
                "bitmask_int": mask_val,
                "n_active": n_act,
                "prevalence_total": r_tot,
                "n_co_hard_invalid": co_inv,
                "frac_hard_invalid_when_active": (float(co_inv) / float(n_act)) if n_act > 0 else 0.0,
                "frac_active_when_hard_invalid": (float(co_inv) / float(n_hard)) if n_hard > 0 else 0.0,
                "rate_constant": r_const,
                "rate_variable": r_var,
                "rate_eclipsing": r_ecl,
                "enrichment_var_over_const": _safe_ratio(r_var, r_const),
                "enrichment_ecl_over_const": _safe_ratio(r_ecl, r_const),
            }
        )
    return rows


def _accounting_stats(diffs_list: Sequence[int]) -> dict[str, Any]:
    if not diffs_list:
        return {"n_sources": 0, "exact_match_fraction": 0.0, "median_abs_diff": None}
    arr_d = np.asarray(diffs_list, dtype=np.float64)
    return {
        "n_sources": int(arr_d.size),
        "exact_match_fraction": float(np.mean(arr_d == 0.0)),
        "median_abs_diff": float(np.median(arr_d)),
        "max_abs_diff": float(np.max(arr_d)),
    }


def _compute_accounting_direct(
    all_ep_sid: np.ndarray,
    all_ep_nobs: np.ndarray,
    hard_invalid: np.ndarray,
    asp_by_sid: Mapping[Any, tuple[int, int, int, int, int, bool]],
    sources: Iterable[Any],
) -> dict[str, Any]:
    """Reconciliacion contable directa en memoria (referencia para pruebas de equivalencia)."""
    sum_gnobs_by_sid: dict[Any, int] = {}
    n_val_tr_by_sid: dict[Any, int] = {}
    for sid_item, gn_val, inv_val in zip(
        np.asarray(all_ep_sid).tolist(),
        np.asarray(all_ep_nobs).tolist(),
        np.asarray(hard_invalid, dtype=bool).tolist(),
    ):
        sum_gnobs_by_sid[sid_item] = sum_gnobs_by_sid.get(sid_item, 0) + max(0, int(gn_val))
        if not inv_val:
            n_val_tr_by_sid[sid_item] = n_val_tr_by_sid.get(sid_item, 0) + 1
        else:
            n_val_tr_by_sid.setdefault(sid_item, 0)

    d_sum: list[int] = []
    d_ntr: list[int] = []
    d_cu: list[int] = []
    d_cuo: list[int] = []
    for sid_item in sorted(sources):
        p_nobs, p_ncal, p_nunc, p_nout, _, _ = asp_by_sid[sid_item]
        d_sum.append(abs(sum_gnobs_by_sid.get(sid_item, 0) - p_nobs))
        d_ntr.append(abs(n_val_tr_by_sid.get(sid_item, 0) - p_nobs))
        d_cu.append(abs(p_nobs - (p_ncal + p_nunc)))
        d_cuo.append(abs(p_nobs - (p_ncal + p_nunc + p_nout)))
    return {
        "sum_g_n_obs_vs_phot_g_n_obs": _accounting_stats(d_sum),
        "n_valid_transits_vs_phot_g_n_obs": _accounting_stats(d_ntr),
        "phot_g_n_obs_vs_cal_plus_uncal": _accounting_stats(d_cu),
        "phot_g_n_obs_vs_cal_uncal_outlier": _accounting_stats(d_cuo),
    }


class _BitColumnStreamingAccumulator:
    """Acumulador incremental exacto O(1) en RAM para banderas de 32 bits (`0..31`)."""

    def __init__(self) -> None:
        self.n_total: int = 0
        self.n_hard_invalid: int = 0
        self.n_const: int = 0
        self.n_var: int = 0
        self.n_ecl: int = 0
        self.bit_active: np.ndarray = np.zeros(32, dtype=np.int64)
        self.bit_co_hard_invalid: np.ndarray = np.zeros(32, dtype=np.int64)
        self.bit_const: np.ndarray = np.zeros(32, dtype=np.int64)
        self.bit_var: np.ndarray = np.zeros(32, dtype=np.int64)
        self.bit_ecl: np.ndarray = np.zeros(32, dtype=np.int64)

    def update(
        self,
        flags_arr: np.ndarray,
        hard_invalid: np.ndarray,
        is_constant_transit: np.ndarray,
        is_variable_transit: np.ndarray,
        is_eclipsing_transit: np.ndarray,
    ) -> None:
        f_i64 = np.asarray(flags_arr, dtype=np.int64)
        if f_i64.size == 0:
            return
        inv_b = np.asarray(hard_invalid, dtype=bool)
        con_b = np.asarray(is_constant_transit, dtype=bool)
        var_b = np.asarray(is_variable_transit, dtype=bool)
        ecl_b = np.asarray(is_eclipsing_transit, dtype=bool)

        self.n_total += int(f_i64.size)
        self.n_hard_invalid += int(np.sum(inv_b))
        self.n_const += int(np.sum(con_b))
        self.n_var += int(np.sum(var_b))
        self.n_ecl += int(np.sum(ecl_b))

        active_mat = (f_i64[None, :] & _BIT_MASKS_32_COL) != 0  # (32, M)
        self.bit_active += np.sum(active_mat, axis=1, dtype=np.int64)
        if np.any(inv_b):
            self.bit_co_hard_invalid += np.sum(active_mat[:, inv_b], axis=1, dtype=np.int64)
        if np.any(con_b):
            self.bit_const += np.sum(active_mat[:, con_b], axis=1, dtype=np.int64)
        if np.any(var_b):
            self.bit_var += np.sum(active_mat[:, var_b], axis=1, dtype=np.int64)
        if np.any(ecl_b):
            self.bit_ecl += np.sum(active_mat[:, ecl_b], axis=1, dtype=np.int64)

    def finalize(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for bit in range(32):
            mask_val = 1 << bit
            n_act = int(self.bit_active[bit])
            co_inv = int(self.bit_co_hard_invalid[bit])
            r_tot = (float(n_act) / float(self.n_total)) if self.n_total > 0 else 0.0
            r_const = (
                float(self.bit_const[bit]) / float(self.n_const)
                if self.n_const > 0
                else 0.0
            )
            r_var = (
                float(self.bit_var[bit]) / float(self.n_var)
                if self.n_var > 0
                else 0.0
            )
            r_ecl = (
                float(self.bit_ecl[bit]) / float(self.n_ecl)
                if self.n_ecl > 0
                else 0.0
            )
            rows.append(
                {
                    "bit": bit,
                    "bitmask_int": mask_val,
                    "n_active": n_act,
                    "prevalence_total": r_tot,
                    "n_co_hard_invalid": co_inv,
                    "frac_hard_invalid_when_active": (
                        float(co_inv) / float(n_act) if n_act > 0 else 0.0
                    ),
                    "frac_active_when_hard_invalid": (
                        float(co_inv) / float(self.n_hard_invalid)
                        if self.n_hard_invalid > 0
                        else 0.0
                    ),
                    "rate_constant": r_const,
                    "rate_variable": r_var,
                    "rate_eclipsing": r_ecl,
                    "enrichment_var_over_const": _safe_ratio(r_var, r_const),
                    "enrichment_ecl_over_const": _safe_ratio(r_ecl, r_const),
                }
            )
        return rows


class B1bStreamingAccumulator:
    """Acumulador streaming completo para Etapa B1(b) (banderas `0..31` + contabilidad por fuente)."""

    def __init__(self) -> None:
        self.proc_acc = _BitColumnStreamingAccumulator()
        self.acq_acc = _BitColumnStreamingAccumulator()
        self.ccd_acc = _BitColumnStreamingAccumulator()
        self.diff_by_sid: dict[Any, tuple[int, int, int, int]] = {}
        self.n_sources_audited: int = 0

    def ingest_shard_epochs_and_finalize_sources(
        self,
        epoch_chunks: Iterable[Mapping[str, np.ndarray]],
        asp_by_sid: Mapping[Any, tuple[int, int, int, int, int, bool]],
        asf_by_sid: Mapping[Any, tuple[str, str]],
    ) -> set[Any]:
        """Procesa los chunks de `EpochPhotometry` de un shard y cierra su contabilidad."""
        sum_gnobs_by_sid: dict[Any, int] = {}
        n_val_tr_by_sid: dict[Any, int] = {}
        seen_ep_sids: set[Any] = set()

        for chunk in epoch_chunks:
            ep_sid = chunk["source_id"]
            if ep_sid.size == 0:
                continue
            # Conservar solo fuentes con registro simultaneo en AllSourcePhotometry y AllSourceFlags
            keep_mask = np.array(
                [(s in asp_by_sid) and (s in asf_by_sid) for s in ep_sid.tolist()],
                dtype=bool,
            )
            if not np.any(keep_mask):
                continue

            sub_sid = ep_sid[keep_mask]
            sub_time = chunk["g_obs_time"][keep_mask]
            sub_sig = chunk["g_flux_error"][keep_mask]
            sub_nobs = chunk["g_n_obs"][keep_mask]
            sub_acq = chunk["transit_acq_flags"][keep_mask]
            sub_proc = chunk["transit_proc_flags"][keep_mask]
            sub_ccd = (
                chunk["phot_ccd_proc_flags"][keep_mask]
                if "phot_ccd_proc_flags" in chunk
                else np.zeros(sub_sid.size, dtype=np.int64)
            )

            hard_inv = (
                (sub_nobs <= 0)
                | (~np.isfinite(sub_time))
                | (~np.isfinite(sub_sig))
                | (sub_sig <= 0.0)
            )

            n_m = sub_sid.size
            is_var = np.zeros(n_m, dtype=bool)
            is_const = np.zeros(n_m, dtype=bool)
            is_ecl = np.zeros(n_m, dtype=bool)

            for i_t, sid_item in enumerate(sub_sid.tolist()):
                vflag, vclass = asf_by_sid[sid_item]
                vf_up = vflag.strip().upper()
                if vf_up == "VARIABLE":
                    is_var[i_t] = True
                elif vf_up in ("NON_VARIABLE", "CONSTANT"):
                    is_const[i_t] = True
                if "ECL" in vclass.upper():
                    is_ecl[i_t] = True

            self.proc_acc.update(sub_proc, hard_inv, is_const, is_var, is_ecl)
            self.acq_acc.update(sub_acq, hard_inv, is_const, is_var, is_ecl)
            self.ccd_acc.update(sub_ccd, hard_inv, is_const, is_var, is_ecl)

            for sid_item, gn_val, inv_val in zip(
                sub_sid.tolist(), sub_nobs.tolist(), hard_inv.tolist()
            ):
                seen_ep_sids.add(sid_item)
                sum_gnobs_by_sid[sid_item] = sum_gnobs_by_sid.get(sid_item, 0) + max(
                    0, int(gn_val)
                )
                if not inv_val:
                    n_val_tr_by_sid[sid_item] = n_val_tr_by_sid.get(sid_item, 0) + 1
                else:
                    n_val_tr_by_sid.setdefault(sid_item, 0)

        for sid_item in sorted(seen_ep_sids):
            p_nobs, p_ncal, p_nunc, p_nout, _, _ = asp_by_sid[sid_item]
            self.diff_by_sid[sid_item] = (
                abs(sum_gnobs_by_sid.get(sid_item, 0) - p_nobs),
                abs(n_val_tr_by_sid.get(sid_item, 0) - p_nobs),
                abs(p_nobs - (p_ncal + p_nunc)),
                abs(p_nobs - (p_ncal + p_nunc + p_nout)),
            )

        self.n_sources_audited = len(self.diff_by_sid)
        return seen_ep_sids

    def accounting_summary(self) -> dict[str, Any]:
        # Orden global por source_id, identico al calculo directo en memoria
        ordered = [self.diff_by_sid[s] for s in sorted(self.diff_by_sid)]
        return {
            "sum_g_n_obs_vs_phot_g_n_obs": _accounting_stats([d[0] for d in ordered]),
            "n_valid_transits_vs_phot_g_n_obs": _accounting_stats([d[1] for d in ordered]),
            "phot_g_n_obs_vs_cal_plus_uncal": _accounting_stats([d[2] for d in ordered]),
            "phot_g_n_obs_vs_cal_uncal_outlier": _accounting_stats([d[3] for d in ordered]),
        }



def _confirm_bounded_unique_candidates(
    cand_sids: Sequence[Any],
    cand_ras: np.ndarray,
    cand_decs: np.ndarray,
    quota_remaining: int,
    silicon_filter: _PartitionSiliconFilter,
    rejected_sids: set[Any],
    *,
    min_batch: int = 32,
) -> list[Any]:
    """Valida en `tess-point` lotes acotados (`2 * cuota_restante`) de estrellas unicas."""
    if quota_remaining <= 0 or len(cand_sids) == 0:
        return []

    confirmed: list[Any] = []
    cursor = 0
    n_cands = len(cand_sids)

    while cursor < n_cands and len(confirmed) < quota_remaining:
        need = quota_remaining - len(confirmed)
        batch_len = max(int(min_batch), 2 * need)
        stop = min(n_cands, cursor + batch_len)
        in_part, _ = silicon_filter.filter_points(
            cand_ras[cursor:stop],
            cand_decs[cursor:stop],
        )
        for rel_i, ok in enumerate(in_part.tolist()):
            sid_item = cand_sids[cursor + rel_i]
            if ok:
                if len(confirmed) < quota_remaining:
                    confirmed.append(sid_item)
            else:
                rejected_sids.add(sid_item)
        cursor = stop

    return confirmed


def run_scal_b1_validation(
    manifest_path: Path | str | PartitionManifest,
    output_json_path: Path | str,
    *,
    client: GaiaDR4VOParquetClient | None = None,
    local_root: Path | str | None = None,
    cache_dir: Path | str | None = None,
    expected_manifest_sha256: str | None = EXPECTED_MANIFEST_SHA256,
    min_b1a_sources: int = 500,
    min_b1b_sources: int = 5000,
    use_tess_point: bool | None = None,
    max_scan_gap_s: float = 60.0,
    max_fov_sep_deg: float = 1.0,
    is_synthetic: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Ejecuta la validacion Etapa B1 en `S_cal` (B1a + B1b) estrictamente SIN leer flujos.

    Guarda `scal_validation_b1.json` con `proposed_rule.rule_status = "pending_human_review"`
    y `gate_b1_passed = False` (requiere congelamiento humano explicito antes de B2).
    """
    if min_b1a_sources < 1 or min_b1b_sources < 1:
        raise ValueError("min_b1a_sources y min_b1b_sources deben ser >= 1.")

    manifest = load_and_verify_partition_manifest(
        manifest_path,
        expected_sha256=expected_manifest_sha256,
    )
    out_path = Path(output_json_path)
    resolved_cache = Path(cache_dir) if cache_dir is not None else (out_path.parent / "cache")

    owns_client = client is None
    active_client = (
        GaiaDR4VOParquetClient(local_root=local_root, cache_dir=resolved_cache)
        if client is None
        else client
    )

    try:
        scal_filter = _PartitionSiliconFilter(
            manifest=manifest,
            partition="S_cal",
            use_tess_point=use_tess_point,
        )
        _log_progress(
            verbose,
            "B1-init",
            f"Filtro S_cal inicializado (active_tess_point={scal_filter.active_tess_point}).",
        )

        scan_cache_file = resolved_cache / "commanded_scan_law_index.npz"
        _log_progress(verbose, "ScanLaw", f"Cargando CommandedScanLaw (cache={scan_cache_file}).")
        scan_law_index, ne_report = load_or_build_scan_law(
            active_client,
            cache_path=scan_cache_file,
            verify_ne=True,
        )
        _log_progress(
            verbose,
            "ScanLaw",
            f"ScanLaw lista: N_fov1={scan_law_index.bjd_fov1.size}, "
            f"angles_dtype={scan_law_index.ra_fov1_deg.dtype}, "
            f"ne_ok={ne_report.get('is_ne_convention')}.",
        )

        # -------------------------------------------------------------------
        # B1(a): Cruce (source_id, transit_id) GoldenSample <-> EpochPhotometry
        # -------------------------------------------------------------------
        b1a_target_total = (
            int(min_b1a_sources)
            if is_synthetic
            else int(np.ceil(1.10 * float(min_b1a_sources)))
        )
        quota_high_dec = max(1, b1a_target_total // 2)
        quota_low_dec = max(1, b1a_target_total - quota_high_dec)

        golden_records: dict[tuple[Any, int], tuple[float, float, float, float, float]] = {}
        confirmed_high_sids: set[Any] = set()
        confirmed_low_sids: set[Any] = set()
        rejected_b1a_sids: set[Any] = set()
        golden_ref_keys_by_sid: dict[Any, str] = {}
        synthetic_overflow_pool: list[tuple[str, Any, float, float]] = []

        golden_cols = (
            "source_id",
            "transit_id",
            "ra0",
            "dec0",
            "obs_time_tcb",
            "obs_time_bary_corr",
            "scan_pos_angle",
        )

        def _store_golden_subset(sub_tbl: Any, psa_unit: str) -> None:
            if sub_tbl.num_rows == 0:
                return
            norm_g = normalize_golden_epoch_astrometry_table(
                sub_tbl,
                scan_pos_angle_unit=psa_unit,
            )
            for idx in range(norm_g["source_id"].size):
                sid_v = norm_g["source_id"][idx].item()
                tid_v = int(norm_g["transit_id"][idx])
                golden_records[(sid_v, tid_v)] = (
                    float(norm_g["ra0_deg"][idx]),
                    float(norm_g["dec0_deg"][idx]),
                    float(norm_g["obs_time_tcb_mean_ns"][idx]),
                    float(norm_g["obs_time_bary_corr_mean_ns"][idx]),
                    float(norm_g["scan_pos_angle_rad"][idx]),
                )
            del norm_g

        def _scan_golden_shard_for_quotas(
            g_key: str,
            target_high_total: int,
            target_low_total: int,
            record_overflow: bool,
        ) -> None:
            _, g_xml = active_client.inspect_schema_and_xml(g_key)
            psa_unit = g_xml.get("scan_pos_angle", {}).get("unit", "")
            shard_confirmed: set[Any] = set()
            last_rg = -1
            early_stopped = False

            rg_iter = active_client.iter_row_groups(g_key, golden_cols)
            try:
                for rg_idx, _, rg_tbl in rg_iter:
                    last_rg = rg_idx
                    if rg_tbl.num_rows == 0:
                        del rg_tbl
                        continue

                    sid_col_np = rg_tbl["source_id"].to_numpy(zero_copy_only=False)
                    ra_col_np = _to_f64_clean(rg_tbl["ra0"])
                    dec_col_np = _to_f64_clean(rg_tbl["dec0"])

                    rem_hi = target_high_total - len(confirmed_high_sids)
                    rem_lo = target_low_total - len(confirmed_low_sids)
                    hi_cands: list[Any] = []
                    lo_cands: list[Any] = []

                    if rem_hi > 0 or rem_lo > 0 or record_overflow:
                        corr_m = scal_filter.corridor_mask(ra_col_np, dec_col_np)
                        if np.any(corr_m):
                            c_sids = sid_col_np[corr_m]
                            c_ras = ra_col_np[corr_m]
                            c_decs = dec_col_np[corr_m]
                            _, first_idx = np.unique(c_sids, return_index=True)
                            first_idx = np.sort(first_idx)

                            hi_ras: list[float] = []
                            hi_decs: list[float] = []
                            lo_ras: list[float] = []
                            lo_decs: list[float] = []

                            known = confirmed_high_sids | confirmed_low_sids | rejected_b1a_sids
                            for u_i in first_idx.tolist():
                                sid_u = c_sids[u_i].item()
                                if sid_u in known:
                                    continue
                                ra_u = float(c_ras[u_i])
                                dec_u = float(c_decs[u_i])
                                if abs(dec_u) > 60.0:
                                    hi_cands.append(sid_u)
                                    hi_ras.append(ra_u)
                                    hi_decs.append(dec_u)
                                else:
                                    lo_cands.append(sid_u)
                                    lo_ras.append(ra_u)
                                    lo_decs.append(dec_u)

                            if rem_hi > 0 and hi_cands:
                                new_hi = _confirm_bounded_unique_candidates(
                                    hi_cands,
                                    np.asarray(hi_ras, dtype=np.float64),
                                    np.asarray(hi_decs, dtype=np.float64),
                                    rem_hi,
                                    scal_filter,
                                    rejected_b1a_sids,
                                )
                                confirmed_high_sids.update(new_hi)
                                shard_confirmed.update(new_hi)
                                for s_new in new_hi:
                                    golden_ref_keys_by_sid.setdefault(s_new, g_key)

                            if record_overflow and hi_cands:
                                for s_ov, r_ov, d_ov in zip(hi_cands, hi_ras, hi_decs):
                                    if (
                                        s_ov not in confirmed_high_sids
                                        and s_ov not in rejected_b1a_sids
                                    ):
                                        synthetic_overflow_pool.append((g_key, s_ov, r_ov, d_ov))

                            if rem_lo > 0 and lo_cands:
                                new_lo = _confirm_bounded_unique_candidates(
                                    lo_cands,
                                    np.asarray(lo_ras, dtype=np.float64),
                                    np.asarray(lo_decs, dtype=np.float64),
                                    rem_lo,
                                    scal_filter,
                                    rejected_b1a_sids,
                                )
                                confirmed_low_sids.update(new_lo)
                                shard_confirmed.update(new_lo)
                                for s_new in new_lo:
                                    golden_ref_keys_by_sid.setdefault(s_new, g_key)

                            if record_overflow and lo_cands:
                                for s_ov, r_ov, d_ov in zip(lo_cands, lo_ras, lo_decs):
                                    if (
                                        s_ov not in confirmed_low_sids
                                        and s_ov not in rejected_b1a_sids
                                    ):
                                        synthetic_overflow_pool.append((g_key, s_ov, r_ov, d_ov))

                    # Retener TODOS los transitos en este row-group de estrellas ya confirmadas
                    active_wanted = shard_confirmed | (
                        (confirmed_high_sids | confirmed_low_sids)
                        & set(np.unique(sid_col_np).tolist())
                    )
                    if active_wanted:
                        wanted_arr = np.asarray(sorted(active_wanted))
                        sub_rg = filter_table_by_source_ids(rg_tbl, wanted_arr)
                        _store_golden_subset(sub_rg, psa_unit)
                        del sub_rg
                    del rg_tbl

                    rem_hi_after = target_high_total - len(confirmed_high_sids)
                    rem_lo_after = target_low_total - len(confirmed_low_sids)
                    both_filled = rem_hi_after <= 0 and rem_lo_after <= 0
                    stratum_saturated = bool(shard_confirmed) and (
                        (rem_hi_after <= 0 and len(lo_cands) == 0)
                        or (rem_lo_after <= 0 and len(hi_cands) == 0)
                    )
                    if both_filled or (not record_overflow and stratum_saturated):
                        early_stopped = True
                        break
            finally:
                rg_iter.close()

            # Recoger transitos restantes de shard_confirmed en row-groups posteriores con poda min/max
            if early_stopped and shard_confirmed and last_rg >= 0:
                tail_arr = np.asarray(sorted(shard_confirmed))
                tail_iter = active_client.iter_row_groups(
                    g_key,
                    golden_cols,
                    target_source_ids=tail_arr,
                    start_row_group=last_rg + 1,
                )
                try:
                    for _, _, tail_tbl in tail_iter:
                        _store_golden_subset(tail_tbl, psa_unit)
                        del tail_tbl
                finally:
                    tail_iter.close()

        for g_key in _iter_partition_shard_keys(
            active_client,
            GOLDEN_EPOCH_ASTROMETRY_PREFIX,
            scal_filter,
            stratify_by="high_dec",
        ):
            if (
                len(confirmed_high_sids) >= quota_high_dec
                and len(confirmed_low_sids) >= quota_low_dec
            ):
                break
            _scan_golden_shard_for_quotas(
                g_key,
                quota_high_dec,
                quota_low_dec,
                record_overflow=bool(is_synthetic),
            )
            _log_progress(
                verbose,
                "B1a",
                f"Shard {Path(g_key).name}: high_dec={len(confirmed_high_sids)}/{quota_high_dec}, "
                f"low_dec={len(confirmed_low_sids)}/{quota_low_dec}, "
                f"transitos={len(golden_records)}.",
            )

        # En modo SINTETICO con un solo estrato poblado, completar min_b1a_sources sin exigir ambos
        total_b1a_selected = len(confirmed_high_sids) + len(confirmed_low_sids)
        if is_synthetic and total_b1a_selected < int(min_b1a_sources) and synthetic_overflow_pool:
            rem_syn = int(min_b1a_sources) - total_b1a_selected
            ov_by_key: dict[str, list[tuple[Any, float, float]]] = {}
            seen_ov: set[Any] = set()
            for gk_ov, s_ov, r_ov, d_ov in synthetic_overflow_pool:
                if (
                    s_ov in seen_ov
                    or s_ov in confirmed_high_sids
                    or s_ov in confirmed_low_sids
                    or s_ov in rejected_b1a_sids
                ):
                    continue
                seen_ov.add(s_ov)
                ov_by_key.setdefault(gk_ov, []).append((s_ov, r_ov, d_ov))

            for gk_ov, items_ov in ov_by_key.items():
                if rem_syn <= 0:
                    break
                c_sids_ov = [it[0] for it in items_ov]
                c_ras_ov = np.asarray([it[1] for it in items_ov], dtype=np.float64)
                c_decs_ov = np.asarray([it[2] for it in items_ov], dtype=np.float64)
                added_ov = _confirm_bounded_unique_candidates(
                    c_sids_ov,
                    c_ras_ov,
                    c_decs_ov,
                    rem_syn,
                    scal_filter,
                    rejected_b1a_sids,
                )
                if not added_ov:
                    continue
                rem_syn -= len(added_ov)
                for s_add in added_ov:
                    golden_ref_keys_by_sid.setdefault(s_add, gk_ov)
                    idx_add = c_sids_ov.index(s_add)
                    if abs(float(c_decs_ov[idx_add])) > 60.0:
                        confirmed_high_sids.add(s_add)
                    else:
                        confirmed_low_sids.add(s_add)
                _, g_xml_ov = active_client.inspect_schema_and_xml(gk_ov)
                psa_u_ov = g_xml_ov.get("scan_pos_angle", {}).get("unit", "")
                add_arr = np.asarray(sorted(added_ov))
                for _, _, rg_ov in active_client.iter_row_groups(
                    gk_ov, golden_cols, target_source_ids=add_arr
                ):
                    if rg_ov.num_rows > 0:
                        ng_ov = normalize_golden_epoch_astrometry_table(
                            rg_ov, scan_pos_angle_unit=psa_u_ov
                        )
                        for idx in range(ng_ov["source_id"].size):
                            golden_records[
                                (ng_ov["source_id"][idx].item(), int(ng_ov["transit_id"][idx]))
                            ] = (
                                float(ng_ov["ra0_deg"][idx]),
                                float(ng_ov["dec0_deg"][idx]),
                                float(ng_ov["obs_time_tcb_mean_ns"][idx]),
                                float(ng_ov["obs_time_bary_corr_mean_ns"][idx]),
                                float(ng_ov["scan_pos_angle_rad"][idx]),
                            )
                        del ng_ov
                    del rg_ov

        golden_sources_count = len(confirmed_high_sids) + len(confirmed_low_sids)
        del synthetic_overflow_pool, rejected_b1a_sids

        # Agrupar source_id de GoldenSample por shard de EpochPhotometry correspondiente
        ep_keys_to_sids: dict[str, list[Any]] = {}
        all_ep_regions = active_client.list_product_regions(EPOCH_PHOTOMETRY_PREFIX)
        ep_nside: int | None = None
        for order in range(0, 7):
            if len(all_ep_regions) == 12 * (4 ** order):
                ep_nside = 1 << order
                break

        for sid_v, ref_g_key in golden_ref_keys_by_sid.items():
            comp_keys = active_client.find_companion_keys(EPOCH_PHOTOMETRY_PREFIX, ref_g_key)
            if not comp_keys and ep_nside is not None and isinstance(sid_v, int):
                order_k = int(round(float(np.log2(ep_nside))))
                rid_guess = int(sid_v) >> (35 + 2 * (12 - order_k))
                comp_keys = active_client.list_parquet_keys(
                    f"{EPOCH_PHOTOMETRY_PREFIX}region={rid_guess:03d}/"
                )
            for ck in comp_keys:
                ep_keys_to_sids.setdefault(ck, []).append(sid_v)

        joined_sids: set[Any] = set()
        j_g_obs_time: list[float] = []
        j_ra0: list[float] = []
        j_dec0: list[float] = []
        j_tcb_ns: list[float] = []
        j_bary_ns: list[float] = []
        j_psa_rad: list[float] = []

        b1a_ep_cols = (
            "source_id",
            "transit_id",
            "g_obs_time",
            "g_flux_error",
            "g_n_obs",
            "transit_acq_flags",
            "transit_proc_flags",
        )
        seen_join_pairs: set[tuple[Any, int]] = set()
        for ep_key, sid_bucket in ep_keys_to_sids.items():
            target_arr = np.asarray(sorted(set(sid_bucket)))
            for _, _, ep_rg in active_client.iter_row_groups(
                ep_key, b1a_ep_cols, target_source_ids=target_arr
            ):
                if ep_rg.num_rows == 0:
                    del ep_rg
                    continue
                norm_ep = normalize_epoch_photometry_table(ep_rg, target_source_ids=target_arr)
                for s_v, tr_v, gt_v in zip(
                    norm_ep["source_id"].tolist(),
                    norm_ep["transit_id"].tolist(),
                    norm_ep["g_obs_time"].tolist(),
                ):
                    pair_k = (s_v, int(tr_v))
                    if pair_k in seen_join_pairs:
                        continue
                    g_match = golden_records.get(pair_k)
                    if g_match is None or not np.isfinite(float(gt_v)):
                        continue
                    seen_join_pairs.add(pair_k)
                    joined_sids.add(s_v)
                    j_g_obs_time.append(float(gt_v))
                    j_ra0.append(g_match[0])
                    j_dec0.append(g_match[1])
                    j_tcb_ns.append(g_match[2])
                    j_bary_ns.append(g_match[3])
                    j_psa_rad.append(g_match[4])
                del norm_ep, ep_rg

        n_joined_sources = len(joined_sids)
        g_time_arr = np.asarray(j_g_obs_time, dtype=np.float64)
        ra0_arr = np.asarray(j_ra0, dtype=np.float64)
        dec0_arr = np.asarray(j_dec0, dtype=np.float64)
        tcb_ns_arr = np.asarray(j_tcb_ns, dtype=np.float64)
        bary_ns_arr = np.asarray(j_bary_ns, dtype=np.float64)
        psa_gold_arr = np.asarray(j_psa_rad, dtype=np.float64)
        n_joined_transits = int(g_time_arr.size)

        if n_joined_transits > 0:
            t_with_bary_d = (tcb_ns_arr + bary_ns_arr) / 86_400.0e9
            t_no_bary_d = tcb_ns_arr / 86_400.0e9
            dt_bary_s = np.abs(g_time_arr - t_with_bary_d) * 86_400.0
            dt_nobary_s = np.abs(g_time_arr - t_no_bary_d) * 86_400.0

            recon_tp = reconstruct_scan_angle_rad(
                g_obs_time_tcb_d=g_time_arr,
                ra_star_deg=ra0_arr,
                dec_star_deg=dec0_arr,
                scan_law_index=scan_law_index,
                max_gap_s=max_scan_gap_s,
                max_fov_sep_deg=max_fov_sep_deg,
                apply_parallel_transport=True,
            )
            matched_mask = recon_tp.matched_fov > 0
            match_rate = float(np.mean(matched_mask))

            dpsi_tp = wrap_180_deg(
                np.rad2deg(recon_tp.psi_rad[matched_mask] - psa_gold_arr[matched_mask])
            )
            dpsi_untrans = wrap_180_deg(
                np.rad2deg(
                    recon_tp.psi_fov_untransported_rad[matched_mask]
                    - psa_gold_arr[matched_mask]
                )
            )
            high_dec_m = np.abs(dec0_arr[matched_mask]) > 60.0

            tp_global = _residual_summary_deg(dpsi_tp)
            untrans_global = _residual_summary_deg(dpsi_untrans)
            tp_high_dec = _residual_summary_deg(dpsi_tp[high_dec_m])
            untrans_high_dec = _residual_summary_deg(dpsi_untrans[high_dec_m])
            time_alignment = {
                "median_abs_dt_with_bary_corr_s": float(np.median(dt_bary_s)),
                "p99_abs_dt_with_bary_corr_s": float(np.percentile(dt_bary_s, 99.0)),
                "median_abs_dt_without_bary_corr_s": float(np.median(dt_nobary_s)),
                "p99_abs_dt_without_bary_corr_s": float(np.percentile(dt_nobary_s, 99.0)),
            }
            del recon_tp, dpsi_tp, dpsi_untrans
        else:
            match_rate = 0.0
            tp_global = _residual_summary_deg(np.empty(0, dtype=np.float64))
            untrans_global = _residual_summary_deg(np.empty(0, dtype=np.float64))
            tp_high_dec = _residual_summary_deg(np.empty(0, dtype=np.float64))
            untrans_high_dec = _residual_summary_deg(np.empty(0, dtype=np.float64))
            time_alignment = {
                "median_abs_dt_with_bary_corr_s": None,
                "p99_abs_dt_with_bary_corr_s": None,
                "median_abs_dt_without_bary_corr_s": None,
                "p99_abs_dt_without_bary_corr_s": None,
            }

        ne_verified = bool(ne_report.get("is_ne_convention", False))
        b1a_passed = bool(
            n_joined_sources >= int(min_b1a_sources)
            and ne_verified
            and match_rate >= 0.995
            and tp_global["median_abs_deg"] is not None
            and tp_global["median_abs_deg"] < 0.05
            and tp_global["p99_abs_deg"] is not None
            and tp_global["p99_abs_deg"] < 0.50
            and tp_global["mean_bias_deg"] is not None
            and abs(tp_global["mean_bias_deg"]) < 0.10
        )
        n_high_confirmed = len(confirmed_high_sids)
        n_low_confirmed = len(confirmed_low_sids)

        # Liberar explicitamente estructuras de B1(a) y ScanLawIndex antes de iniciar B1(b)
        del (
            golden_records,
            confirmed_high_sids,
            confirmed_low_sids,
            golden_ref_keys_by_sid,
            ep_keys_to_sids,
            joined_sids,
            seen_join_pairs,
            j_g_obs_time,
            j_ra0,
            j_dec0,
            j_tcb_ns,
            j_bary_ns,
            j_psa_rad,
            g_time_arr,
            ra0_arr,
            dec0_arr,
            tcb_ns_arr,
            bary_ns_arr,
            psa_gold_arr,
            scan_law_index,
        )
        gc.collect()
        _log_progress(
            verbose,
            "B1a-done",
            f"b1a_passed={b1a_passed} (fuentes={n_joined_sources}, high={n_high_confirmed}, "
            f"low={n_low_confirmed}, transitos={n_joined_transits}); memoria B1a/ScanLaw liberada.",
        )

        # -------------------------------------------------------------------
        # B1(b): Auditoria bit a bit streaming en S_cal (sin VariEpochFlags)
        # -------------------------------------------------------------------
        xml_descriptions: dict[str, dict[str, Any]] = {}
        b1b_sources_collected: set[Any] = set()
        b1b_rejected_sids: set[Any] = set()
        b1b_acc = B1bStreamingAccumulator()

        # Cuota maxima por shard cuando hay multiples regiones para garantizar mezcla round-robin
        gs_regions = active_client.list_product_regions(GAIA_SOURCE_PREFIX)
        per_shard_b1b_cap = (
            max(1024, (int(min_b1b_sources) + 1) // 2)
            if len(gs_regions) >= 2
            else int(min_b1b_sources)
        )

        for gs_key in _iter_partition_shard_keys(
            active_client,
            GAIA_SOURCE_PREFIX,
            scal_filter,
            stratify_by="galactic_b",
        ):
            rem_total = int(min_b1b_sources) - len(b1b_sources_collected)
            if rem_total <= 0:
                break

            shard_goal = min(rem_total, per_shard_b1b_cap)
            shard_confirmed_sids: list[Any] = []

            for _, _, gs_rg in active_client.iter_row_groups(
                gs_key, ("source_id", "ra", "dec")
            ):
                if gs_rg.num_rows == 0 or len(shard_confirmed_sids) >= shard_goal:
                    del gs_rg
                    if len(shard_confirmed_sids) >= shard_goal:
                        break
                    continue

                gs_sids = gs_rg["source_id"].to_numpy(zero_copy_only=False)
                gs_ra = _to_f64_clean(gs_rg["ra"])
                gs_dec = _to_f64_clean(gs_rg["dec"])
                corr_gs = scal_filter.corridor_mask(gs_ra, gs_dec)
                if np.any(corr_gs):
                    c_sids = gs_sids[corr_gs]
                    c_ras = gs_ra[corr_gs]
                    c_decs = gs_dec[corr_gs]
                    known_b1b = (
                        b1b_sources_collected
                        | b1b_rejected_sids
                        | set(shard_confirmed_sids)
                    )
                    u_sids: list[Any] = []
                    u_ras: list[float] = []
                    u_decs: list[float] = []
                    for s_i, r_i, d_i in zip(
                        c_sids.tolist(), c_ras.tolist(), c_decs.tolist()
                    ):
                        if s_i not in known_b1b:
                            known_b1b.add(s_i)
                            u_sids.append(s_i)
                            u_ras.append(float(r_i))
                            u_decs.append(float(d_i))

                    need_rg = shard_goal - len(shard_confirmed_sids)
                    if need_rg > 0 and u_sids:
                        added_gs = _confirm_bounded_unique_candidates(
                            u_sids,
                            np.asarray(u_ras, dtype=np.float64),
                            np.asarray(u_decs, dtype=np.float64),
                            need_rg,
                            scal_filter,
                            b1b_rejected_sids,
                            min_batch=min(1024, max(32, len(u_sids))),
                        )
                        shard_confirmed_sids.extend(added_gs)
                del gs_rg
                if len(shard_confirmed_sids) >= shard_goal:
                    break

            if not shard_confirmed_sids:
                continue

            ep_comp = active_client.find_companion_keys(EPOCH_PHOTOMETRY_PREFIX, gs_key)
            asp_comp = active_client.find_companion_keys(ALL_SOURCE_PHOTOMETRY_PREFIX, gs_key)
            asf_comp = active_client.find_companion_keys(ALL_SOURCE_FLAGS_PREFIX, gs_key)
            if not (ep_comp and asp_comp and asf_comp):
                continue

            if not xml_descriptions:
                _, full_xml = active_client.inspect_schema_and_xml(ep_comp[0])
                for col_interest in (
                    "transit_acq_flags",
                    "transit_proc_flags",
                    "phot_ccd_proc_flags",
                    "g_n_obs",
                    "g_obs_time",
                    "g_flux_error",
                ):
                    if col_interest in full_xml:
                        xml_descriptions[col_interest] = full_xml[col_interest]

            scal_sids_arr = np.asarray(sorted(set(shard_confirmed_sids)))
            shard_asp: dict[Any, tuple[int, int, int, int, int, bool]] = {}
            shard_asf: dict[Any, tuple[str, str]] = {}

            for asp_k in asp_comp:
                asp_names, _ = active_client.inspect_schema_and_xml(asp_k)
                unrel_col = (
                    "unreliable_g"
                    if "unreliable_g" in asp_names
                    else "unreliable_g_photometry"
                )
                req_asp = [
                    "source_id",
                    "phot_g_n_obs",
                    "phot_g_n_cal",
                    "phot_g_n_uncal",
                    "phot_g_n_outlier",
                ]
                opt_asp = [c for c in ("phot_g_proc_flags", unrel_col) if c in asp_names]
                asp_t = active_client.read_key_columns(
                    asp_k,
                    req_asp,
                    optional_columns=opt_asp,
                    target_source_ids=scal_sids_arr,
                )
                if asp_t.num_rows > 0:
                    a_sids = asp_t["source_id"].to_numpy(zero_copy_only=False)
                    n_obs_a = asp_t["phot_g_n_obs"].to_pylist()
                    n_cal_a = asp_t["phot_g_n_cal"].to_pylist()
                    n_unc_a = asp_t["phot_g_n_uncal"].to_pylist()
                    n_out_a = asp_t["phot_g_n_outlier"].to_pylist()
                    p_flg_a = (
                        asp_t["phot_g_proc_flags"].to_pylist()
                        if "phot_g_proc_flags" in asp_t.column_names
                        else [0] * asp_t.num_rows
                    )
                    unrel_a = (
                        _to_bool_clean(asp_t[unrel_col])
                        if unrel_col in asp_t.column_names
                        else np.zeros(asp_t.num_rows, dtype=bool)
                    )
                    for idx_a in range(asp_t.num_rows):
                        shard_asp[a_sids[idx_a].item()] = (
                            int(n_obs_a[idx_a] or 0),
                            int(n_cal_a[idx_a] or 0),
                            int(n_unc_a[idx_a] or 0),
                            int(n_out_a[idx_a] or 0),
                            int(p_flg_a[idx_a] or 0),
                            bool(unrel_a[idx_a]),
                        )
                del asp_t

            for asf_k in asf_comp:
                asf_t = active_client.read_key_columns(
                    asf_k,
                    ("source_id", "phot_variable_flag"),
                    optional_columns=("phot_variable_best_class",),
                    target_source_ids=scal_sids_arr,
                )
                if asf_t.num_rows > 0:
                    f_sids = asf_t["source_id"].to_numpy(zero_copy_only=False)
                    v_flg = _to_str_clean(asf_t["phot_variable_flag"])
                    v_cls = (
                        _to_str_clean(asf_t["phot_variable_best_class"])
                        if "phot_variable_best_class" in asf_t.column_names
                        else [""] * asf_t.num_rows
                    )
                    for idx_f in range(asf_t.num_rows):
                        shard_asf[f_sids[idx_f].item()] = (v_flg[idx_f], v_cls[idx_f])
                del asf_t

            eligible_sids = sorted(
                (set(shard_asp.keys()) & set(shard_asf.keys())) - b1b_sources_collected
            )
            if not eligible_sids:
                del shard_asp, shard_asf
                continue
            if len(eligible_sids) > rem_total:
                eligible_sids = eligible_sids[:rem_total]
            eligible_arr = np.asarray(eligible_sids)

            def _iter_shard_ep_chunks() -> Iterator[dict[str, np.ndarray]]:
                for ep_k in ep_comp:
                    for _, _, ep_rg in active_client.iter_row_groups(
                        ep_k,
                        (
                            "source_id",
                            "transit_id",
                            "g_obs_time",
                            "g_flux_error",
                            "g_n_obs",
                            "transit_acq_flags",
                            "transit_proc_flags",
                        ),
                        optional_columns=("phot_ccd_proc_flags",),
                        target_source_ids=eligible_arr,
                    ):
                        if ep_rg.num_rows > 0:
                            yield normalize_epoch_photometry_table(
                                ep_rg, target_source_ids=eligible_arr
                            )
                        del ep_rg

            audited_in_shard = b1b_acc.ingest_shard_epochs_and_finalize_sources(
                _iter_shard_ep_chunks(),
                shard_asp,
                shard_asf,
            )
            b1b_sources_collected.update(audited_in_shard)
            del shard_asp, shard_asf, shard_confirmed_sids
            gc.collect()

            _log_progress(
                verbose,
                "B1b",
                f"Shard {Path(gs_key).name}: fuentes={len(b1b_sources_collected)}/{min_b1b_sources}, "
                f"transitos={b1b_acc.proc_acc.n_total}.",
            )
            if len(b1b_sources_collected) >= int(min_b1b_sources):
                break

        proc_audit = b1b_acc.proc_acc.finalize()
        acq_audit = b1b_acc.acq_acc.finalize()
        ccd_audit = b1b_acc.ccd_acc.finalize()
        accounting = b1b_acc.accounting_summary()

        # Proponer PhotometryRejectionRule preliminar SIN congelar automaticamente
        cand_proc_mask = 0
        excl_var_proc: list[int] = []
        for row_p in proc_audit:
            enr_v = row_p["enrichment_var_over_const"]
            enr_e = row_p["enrichment_ecl_over_const"]
            is_var_enriched = (enr_v is not None and enr_v >= 3.0) or (
                enr_e is not None and enr_e >= 3.0
            )
            if (
                row_p["n_active"] >= 5
                and is_var_enriched
                and row_p["frac_hard_invalid_when_active"] < 0.50
            ):
                excl_var_proc.append(int(row_p["bit"]))
            elif (
                row_p["n_active"] >= 5
                and row_p["frac_hard_invalid_when_active"] >= 0.95
                and not is_var_enriched
            ):
                cand_proc_mask |= int(row_p["bitmask_int"])

        cand_acq_mask = 0
        excl_var_acq: list[int] = []
        for row_a in acq_audit:
            enr_v = row_a["enrichment_var_over_const"]
            enr_e = row_a["enrichment_ecl_over_const"]
            is_var_enriched = (enr_v is not None and enr_v >= 3.0) or (
                enr_e is not None and enr_e >= 3.0
            )
            if (
                row_a["n_active"] >= 5
                and is_var_enriched
                and row_a["frac_hard_invalid_when_active"] < 0.50
            ):
                excl_var_acq.append(int(row_a["bit"]))
            elif (
                row_a["n_active"] >= 5
                and row_a["frac_hard_invalid_when_active"] >= 0.95
                and not is_var_enriched
            ):
                cand_acq_mask |= int(row_a["bitmask_int"])

        proposed_rule = PhotometryRejectionRule(
            rule_status="pending_human_review",
            reject_transit_proc_bitmask=cand_proc_mask,
            reject_transit_acq_bitmask=cand_acq_mask,
            require_g_n_obs_gt_zero=True,
            require_finite_time_and_positive_sigma=True,
            excluded_variability_like_proc_bits=tuple(excl_var_proc),
            excluded_variability_like_acq_bits=tuple(excl_var_acq),
            notes=(
                "Propuesta automatica de Etapa B1(b) en S_cal. "
                "Requiere revision humana explicita antes de congelar rule_status='frozen'."
            ),
        )

        b1b_audit_complete = bool(len(b1b_sources_collected) >= int(min_b1b_sources))

        report: dict[str, Any] = {
            "manifest_version": manifest.version,
            "manifest_sha256": manifest.compute_sha256(),
            "partition": "S_cal",
            "is_synthetic": bool(is_synthetic),
            "b1a_passed": b1a_passed,
            "b1a_metrics": {
                "n_golden_scal_sources_found": golden_sources_count,
                "n_joined_sources": n_joined_sources,
                "n_joined_transits": n_joined_transits,
                "min_b1a_sources_required": int(min_b1a_sources),
                "match_rate": match_rate,
                "scan_law_ne_convention": ne_report,
                "time_alignment": time_alignment,
                "residuals_with_parallel_transport_global": tp_global,
                "residuals_without_parallel_transport_global": untrans_global,
                "residuals_with_parallel_transport_abs_dec_gt_60": tp_high_dec,
                "residuals_without_parallel_transport_abs_dec_gt_60": untrans_high_dec,
            },
            "b1b_audit_complete": b1b_audit_complete,
            "b1b_metrics": {
                "n_scal_sources_audited": len(b1b_sources_collected),
                "n_transits_audited": b1b_acc.proc_acc.n_total,
                "n_hard_invalid_transits": b1b_acc.proc_acc.n_hard_invalid,
                "n_constant_transits": b1b_acc.proc_acc.n_const,
                "n_variable_transits": b1b_acc.proc_acc.n_var,
                "n_eclipsing_transits": b1b_acc.proc_acc.n_ecl,
                "min_b1b_sources_required": int(min_b1b_sources),
                "voparquet_xml_descriptions": xml_descriptions,
                "accounting_reconciliation": accounting,
                "transit_proc_flags_bit_audit": proc_audit,
                "transit_acq_flags_bit_audit": acq_audit,
                "phot_ccd_proc_flags_bit_audit": ccd_audit,
            },
            "proposed_rule": proposed_rule.to_dict(),
            "frozen_rule": None,
            "gate_b1_passed": False,
            "io_stats": {
                "bytes_downloaded": int(active_client.total_bytes_downloaded),
                "range_requests": int(active_client.total_range_requests),
            },
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _log_progress(
            verbose,
            "B1-done",
            f"Reporte escrito en {out_path} (b1a_passed={b1a_passed}, "
            f"b1b_audit_complete={b1b_audit_complete}, "
            f"downloaded={active_client.total_bytes_downloaded / (1024.0 * 1024.0):.2f} MB).",
        )
        return report
    finally:
        if owns_client:
            active_client.close()


def freeze_b1_rejection_rule(
    b1_validation_json_path: Path | str,
    frozen_rule: PhotometryRejectionRule,
    *,
    output_json_path: Path | str | None = None,
) -> dict[str, Any]:
    """Registra una `PhotometryRejectionRule` con `rule_status == "frozen"` tras auditoria humana."""
    if not isinstance(frozen_rule, PhotometryRejectionRule):
        raise TypeError("frozen_rule debe ser instancia de PhotometryRejectionRule.")
    if frozen_rule.rule_status != "frozen":
        raise ValueError(
            "freeze_b1_rejection_rule exige frozen_rule.rule_status == 'frozen'."
        )

    in_path = Path(b1_validation_json_path)
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    if payload.get("b1a_passed") is not True:
        raise RuntimeError(
            "No es posible activar gate_b1_passed: b1a_passed no es True en scal_validation_b1.json."
        )
    if payload.get("b1b_audit_complete") is not True:
        raise RuntimeError(
            "No es posible activar gate_b1_passed: b1b_audit_complete no es True en scal_validation_b1.json."
        )

    payload["frozen_rule"] = frozen_rule.to_dict()
    payload["gate_b1_passed"] = True

    dest = Path(output_json_path) if output_json_path is not None else in_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


# ---------------------------------------------------------------------------
# 5. Ejecucion Etapa B2 (Pre-prueba S0) en `S_dev`: `run_sdev_pretest_s0`
# ---------------------------------------------------------------------------


def _verify_b1_gate_for_s0(
    b1_validation_json_path: Path | str,
    *,
    expected_manifest_sha256: str | None,
) -> tuple[dict[str, Any], PhotometryRejectionRule]:
    b1_path = Path(b1_validation_json_path)
    if not b1_path.exists():
        raise RuntimeError(
            f"Compuerta B1 bloqueada: no existe el archivo {b1_path}."
        )
    payload = json.loads(b1_path.read_text(encoding="utf-8"))

    if expected_manifest_sha256 is not None:
        b1_sha = payload.get("manifest_sha256")
        if b1_sha != expected_manifest_sha256:
            raise RuntimeError(
                f"Compuerta B1 bloqueada: manifest_sha256 en B1 ({b1_sha!r}) no coincide "
                f"con EXPECTED_MANIFEST_SHA256 ({expected_manifest_sha256!r})."
            )

    if payload.get("b1a_passed") is not True:
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'b1a_passed' debe ser True antes de ejecutar S0 en S_dev."
        )

    raw_rule = payload.get("frozen_rule")
    if raw_rule is None:
        raw_rule = payload.get("proposed_rule")
    if not isinstance(raw_rule, Mapping):
        raise RuntimeError(
            "Compuerta B1 bloqueada: scal_validation_b1.json no contiene regla de rechazo."
        )

    rule = PhotometryRejectionRule.from_dict(raw_rule)
    if rule.rule_status != "frozen":
        raise RuntimeError(
            f"Compuerta B1 bloqueada: PhotometryRejectionRule tiene rule_status={rule.rule_status!r} "
            "(se requiere 'frozen' tras auditoria humana)."
        )

    if payload.get("gate_b1_passed") is not True:
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'gate_b1_passed' es False en scal_validation_b1.json."
        )

    return payload, rule


def _unit_vectors_3d(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_r = np.deg2rad(ra_deg)
    dec_r = np.deg2rad(dec_deg)
    cos_d = np.cos(dec_r)
    return np.column_stack((cos_d * np.cos(ra_r), cos_d * np.sin(ra_r), np.sin(dec_r)))


def _summarize_subset_dict(
    records: Sequence[S0PairRecord],
    *,
    constants: C1Constants,
) -> dict[str, Any]:
    in_band = [r for r in records if r.in_target_sep_band]
    if len(in_band) == 0:
        return {
            "n_pairs_evaluated": 0,
            "n_pass_1sec": 0,
            "n_pass_multisec": 0,
            "frac_pass_1sec": None,
            "frac_pass_multisec": None,
            "scope_restricted_to_multisector_or_wide": None,
        }
    return asdict(summarize_pretest_s0(in_band, constants=constants))


def run_sdev_pretest_s0(
    manifest_path: Path | str | PartitionManifest,
    b1_validation_json_path: Path | str,
    output_pairs_parquet_path: Path | str | None,
    output_summary_json_path: Path | str,
    *,
    client: GaiaDR4VOParquetClient | None = None,
    local_root: Path | str | None = None,
    cache_dir: Path | str | None = None,
    expected_manifest_sha256: str | None = EXPECTED_MANIFEST_SHA256,
    noise_params: Level1NoiseParams = DEFAULT_PROVISIONAL_L1_NOISE,
    max_physical_pairs: int = 500,
    min_low_b_pairs: int = 50,
    min_high_b_pairs: int = 50,
    n_mc: int = 200,
    seed: int = 20260702,
    use_tess_point: bool | None = None,
    external_partition_records: Sequence[PartitionRecord] = (),
    constants: C1Constants = C1Constants(),
    is_synthetic: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Ejecuta Etapa B2 (Pre-prueba S0 sin flujos) en `S_dev` tras verificar la compuerta B1."""
    if max_physical_pairs < 1:
        raise ValueError("max_physical_pairs debe ser >= 1.")

    # 1. Compuerta dura B1 -> B2 y verificacion SHA-256 del manifiesto
    _, frozen_rule = _verify_b1_gate_for_s0(
        b1_validation_json_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    manifest = load_and_verify_partition_manifest(
        manifest_path,
        expected_sha256=expected_manifest_sha256,
    )

    if output_pairs_parquet_path is None and not is_synthetic:
        raise ValueError(
            "output_pairs_parquet_path es obligatorio para corridas reales (is_synthetic=False)."
        )
    pairs_parquet_path = (
        Path(output_pairs_parquet_path) if output_pairs_parquet_path is not None else None
    )
    summary_json_path = Path(output_summary_json_path)
    resolved_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else (summary_json_path.parent / "cache")
    )

    owns_client = client is None
    active_client = (
        GaiaDR4VOParquetClient(local_root=local_root, cache_dir=resolved_cache)
        if client is None
        else client
    )

    try:
        sdev_filter = _PartitionSiliconFilter(
            manifest=manifest,
            partition="S_dev",
            use_tess_point=use_tess_point,
            require_tess_point=False,
        )
        _log_progress(
            verbose,
            "S_dev-init",
            f"Compuerta B1 verificada; filtro S_dev activo (active_tess_point={sdev_filter.active_tess_point}).",
        )

        scan_cache_file = resolved_cache / "commanded_scan_law_index.npz"
        scan_law_index, _ = load_or_build_scan_law(
            active_client,
            cache_path=scan_cache_file,
            verify_ne=False,
        )
        _log_progress(
            verbose,
            "ScanLaw",
            f"ScanLaw cargada para S_dev (N_fov1={scan_law_index.bjd_fov1.size}, "
            f"dtype={scan_law_index.ra_fov1_deg.dtype}).",
        )

        max_sep_rad = np.deg2rad(constants.scan_mask_max_sep_arcsec / 3600.0)
        max_chord = float(2.0 * np.sin(0.5 * max_sep_rad))
        corridor_pad_deg = (constants.scan_mask_max_sep_arcsec + 0.5) / 3600.0

        # 2. Seleccion de pares reales [0.80", 2.5"] en S_dev:
        #    corredor ecliptico vectorizado -> cKDTree 3D -> tess-point SOLO en candidatos unicos
        physical_pairs: list[dict[str, Any]] = []
        seen_phys_keys: set[tuple[str, str]] = set()
        partition_records_by_sid: dict[str, PartitionRecord] = {}
        n_low_b_found = 0
        n_high_b_found = 0
        sdev_gs_regions = active_client.list_product_regions(GAIA_SOURCE_PREFIX)
        per_shard_pair_cap = (
            max(25, int(max_physical_pairs) // 10)
            if (not is_synthetic and len(sdev_gs_regions) >= 2)
            else int(max_physical_pairs)
        )
        low_b_cap = (
            max(int(min_low_b_pairs), int(max_physical_pairs) // 2)
            if not is_synthetic
            else int(max_physical_pairs)
        )
        high_b_cap = (
            max(int(min_high_b_pairs), int(max_physical_pairs) - low_b_cap)
            if not is_synthetic
            else int(max_physical_pairs)
        )

        s0_ep_cols = (
            "source_id",
            "transit_id",
            "g_obs_time",
            "g_flux_error",
            "g_n_obs",
            "transit_acq_flags",
            "transit_proc_flags",
        )

        sdev_strata_a, sdev_strata_b, sdev_strata_other = _partition_regions_by_strata(
            active_client,
            GAIA_SOURCE_PREFIX,
            sdev_filter,
            stratify_by="galactic_b",
        )
        if verbose:
            sa_ex = [r.rstrip("/").rsplit("region=", 1)[-1] for r in sdev_strata_a[:5]]
            sb_ex = [r.rstrip("/").rsplit("region=", 1)[-1] for r in sdev_strata_b[:5]]
            _log_progress(
                True,
                "Regions",
                f"S_dev (galactic_b): estrato_A(|b|<10)={len(sdev_strata_a)} ej={sa_ex}, "
                f"estrato_B(|b|>=20)={len(sdev_strata_b)} ej={sb_ex}, "
                f"otros={len(sdev_strata_other)}.",
            )

        def _iter_sdev_balanced_keys() -> Iterator[str]:
            if not sdev_strata_a and not sdev_strata_b and not sdev_strata_other:
                for k in active_client.list_parquet_keys(GAIA_SOURCE_PREFIX):
                    yield k
                return
            it_a = _lazy_region_shard_keys(active_client, sdev_strata_a)
            it_b = _lazy_region_shard_keys(active_client, sdev_strata_b)
            a_alive = len(sdev_strata_a) > 0
            b_alive = len(sdev_strata_b) > 0
            while a_alive or b_alive:
                progressed = False
                if a_alive and (is_synthetic or n_low_b_found < low_b_cap):
                    nxt_a = next(it_a, None)
                    if nxt_a is None:
                        a_alive = False
                    else:
                        progressed = True
                        yield nxt_a
                if b_alive and (is_synthetic or n_high_b_found < high_b_cap):
                    nxt_b = next(it_b, None)
                    if nxt_b is None:
                        b_alive = False
                    else:
                        progressed = True
                        yield nxt_b
                if not progressed:
                    break
            for k_o in _lazy_region_shard_keys(active_client, sdev_strata_other):
                yield k_o

        for gs_key in _iter_sdev_balanced_keys():
            gs_names, _ = active_client.inspect_schema_and_xml(gs_key)
            unrel_col = (
                "unreliable_g_photometry"
                if "unreliable_g_photometry" in gs_names
                else ("unreliable_g" if "unreliable_g" in gs_names else None)
            )
            opt_gs = ["phot_g_n_obs"] + ([unrel_col] if unrel_col is not None else [])
            gs_tbl = active_client.read_key_columns(
                gs_key,
                ("source_id", "ra", "dec", "phot_g_mean_mag", "phot_g_mean_flux"),
                optional_columns=opt_gs,
            )
            if gs_tbl.num_rows < 2:
                del gs_tbl
                continue

            raw_sid = gs_tbl["source_id"].to_numpy(zero_copy_only=False)
            ra_all = _to_f64_clean(gs_tbl["ra"])
            dec_all = _to_f64_clean(gs_tbl["dec"])
            gmag_all = _to_f64_clean(gs_tbl["phot_g_mean_mag"])
            gflux_all = _to_f64_clean(gs_tbl["phot_g_mean_flux"])
            unrel_all = (
                _to_bool_clean(gs_tbl[unrel_col])
                if (unrel_col is not None and unrel_col in gs_tbl.column_names)
                else np.zeros(gs_tbl.num_rows, dtype=bool)
            )
            gnobs_all = (
                _to_f64_clean(gs_tbl["phot_g_n_obs"])
                if "phot_g_n_obs" in gs_tbl.column_names
                else np.full(gs_tbl.num_rows, 20.0, dtype=np.float64)
            )
            del gs_tbl

            # 1) Pre-filtro vectorizado del corredor ecliptico S_dev (con margen de 3" para extra_neighbors)
            padded_corr = sdev_filter.corridor_mask(
                ra_all, dec_all, padding_deg=corridor_pad_deg
            )
            valid_cat = (
                padded_corr
                & np.isfinite(gmag_all)
                & np.isfinite(gflux_all)
                & (gflux_all > 0.0)
                & (~unrel_all)
                & np.isfinite(gnobs_all)
                & (gnobs_all > 0.0)
            )
            if int(np.sum(valid_cat)) < 2:
                continue

            sid_v = raw_sid[valid_cat]
            ra_v = ra_all[valid_cat]
            dec_v = dec_all[valid_cat]
            gmag_v = gmag_all[valid_cat]
            gflux_v = gflux_all[valid_cat]
            strict_corr_v = sdev_filter.corridor_mask(ra_v, dec_v, padding_deg=0.0)
            if int(np.sum(strict_corr_v)) < 2:
                continue

            # 2) cKDTree 3D sobre las fuentes del corredor antes de invocar tess-point
            xyz_v = _unit_vectors_3d(ra_v, dec_v)
            tree = cKDTree(xyz_v)
            cand_pairs = tree.query_pairs(r=max_chord * (1.0 + 1e-6), output_type="ndarray")
            if cand_pairs.size == 0:
                continue

            gal_b_pre = icrs_to_galactic_lat_deg(ra_v, dec_v)
            pre_pairs: list[tuple[int, int, float]] = []
            skipped_full_stratum = 0
            for i_a, i_b in cand_pairs.tolist():
                if not (strict_corr_v[i_a] and strict_corr_v[i_b]):
                    continue
                if (
                    abs(float(gmag_v[i_a]) - float(gmag_v[i_b]))
                    > constants.scan_mask_neighbor_delta_g_max
                ):
                    continue
                if not is_synthetic:
                    idx_br_p = (
                        i_a
                        if (float(gmag_v[i_a]), str(sid_v[i_a])) <= (float(gmag_v[i_b]), str(sid_v[i_b]))
                        else i_b
                    )
                    abs_b_p = abs(float(gal_b_pre[idx_br_p]))
                    if abs_b_p < 10.0 and n_low_b_found >= low_b_cap:
                        skipped_full_stratum += 1
                        continue
                    if abs_b_p >= 20.0 and n_high_b_found >= high_b_cap:
                        skipped_full_stratum += 1
                        continue
                    if 10.0 <= abs_b_p < 20.0 and len(physical_pairs) >= int(max_physical_pairs):
                        skipped_full_stratum += 1
                        continue
                sep_ab_arr, _ = compute_pair_sep_and_pa_rad(
                    ra_v[i_a], dec_v[i_a], ra_v[i_b], dec_v[i_b]
                )
                sep_ab = float(sep_ab_arr)
                if not (
                    constants.gaia_min_sep_arcsec
                    <= sep_ab
                    <= constants.scan_mask_max_sep_arcsec
                ):
                    continue
                pre_pairs.append((int(i_a), int(i_b), sep_ab))

            if not pre_pairs:
                _log_progress(
                    verbose,
                    "S_dev",
                    f"Shard {Path(gs_key).name}: 0 pre_pairs (omitidos_por_estrato={skipped_full_stratum}).",
                )
                continue

            # 3) Validar tess-point en lotes acotados de pre_pairs hasta cubrir per_shard_pair_cap
            tp_checked = np.zeros(ra_v.size, dtype=bool)
            in_sdev_v = np.zeros(ra_v.size, dtype=bool)
            sec_ref_v = np.zeros(ra_v.size, dtype=np.int64)
            gal_b_v = np.zeros(ra_v.size, dtype=np.float64)
            tp_unique_projected = 0

            def _ensure_tp_checked(indices: Sequence[int]) -> None:
                nonlocal tp_unique_projected
                todo = sorted({int(i) for i in indices if not tp_checked[int(i)]})
                if not todo:
                    return
                todo_arr = np.asarray(todo, dtype=np.int64)
                in_sub, sec_sub = sdev_filter.filter_points(ra_v[todo_arr], dec_v[todo_arr])
                in_sdev_v[todo_arr] = in_sub
                sec_ref_v[todo_arr] = sec_sub
                gal_b_v[todo_arr] = gal_b_pre[todo_arr]
                tp_checked[todo_arr] = True
                tp_unique_projected += int(todo_arr.size)

            shard_selected_sids: list[Any] = []
            shard_phys_entries: list[dict[str, Any]] = []
            shard_low_added = 0
            shard_high_added = 0
            tp_pair_batch = max(per_shard_pair_cap * 3, 64)

            for b_start in range(0, len(pre_pairs), tp_pair_batch):
                if len(shard_phys_entries) >= per_shard_pair_cap:
                    break
                batch_pairs = pre_pairs[b_start : b_start + tp_pair_batch]
                batch_star_idx = [idx_p for i_a, i_b, _ in batch_pairs for idx_p in (i_a, i_b)]
                _ensure_tp_checked(batch_star_idx)

                for i_a, i_b, sep_ab in batch_pairs:
                    if len(shard_phys_entries) >= per_shard_pair_cap:
                        break
                    if not (in_sdev_v[i_a] and in_sdev_v[i_b]):
                        continue

                    if (float(gmag_v[i_a]), str(sid_v[i_a])) <= (
                        float(gmag_v[i_b]),
                        str(sid_v[i_b]),
                    ):
                        idx_br, idx_fa = int(i_a), int(i_b)
                    else:
                        idx_br, idx_fa = int(i_b), int(i_a)

                    sid_br_str = str(sid_v[idx_br].item())
                    sid_fa_str = str(sid_v[idx_fa].item())
                    phys_key = (sid_br_str, sid_fa_str)
                    if phys_key in seen_phys_keys:
                        continue

                    b_pair = float(gal_b_v[idx_br])
                    is_low_b = abs(b_pair) < 10.0
                    is_high_b = abs(b_pair) >= 20.0

                    if not is_synthetic:
                        if is_low_b and (n_low_b_found + shard_low_added) >= low_b_cap:
                            continue
                        if is_high_b and (n_high_b_found + shard_high_added) >= high_b_cap:
                            continue

                    if len(physical_pairs) + len(shard_phys_entries) >= int(max_physical_pairs):
                        need_low = (not is_synthetic) and ((n_low_b_found + shard_low_added) < int(min_low_b_pairs))
                        need_high = (not is_synthetic) and ((n_high_b_found + shard_high_added) < int(min_high_b_pairs))
                        if not ((need_low and is_low_b) or (need_high and is_high_b)):
                            continue

                    nb_indices_br = tree.query_ball_point(
                        xyz_v[idx_br], r=max_chord * (1.0 + 1e-6)
                    )
                    nb_indices_fa = tree.query_ball_point(
                        xyz_v[idx_fa], r=max_chord * (1.0 + 1e-6)
                    )
                    _ensure_tp_checked([*nb_indices_br, *nb_indices_fa])

                    def _build_extra_nbs(
                        idx_self: int, idx_partner: int, ball: list[int]
                    ) -> tuple[GaiaNeighbor, ...]:
                        extras: list[GaiaNeighbor] = []
                        for idx_m in ball:
                            if idx_m == idx_self or idx_m == idx_partner:
                                continue
                            sep_m_arr, pa_m_arr = compute_pair_sep_and_pa_rad(
                                ra_v[idx_self], dec_v[idx_self], ra_v[idx_m], dec_v[idx_m]
                            )
                            sep_m = float(sep_m_arr)
                            if sep_m < constants.scan_mask_max_sep_arcsec and (
                                float(gmag_v[idx_m])
                                <= float(gmag_v[idx_self]) + constants.scan_mask_neighbor_delta_g_max
                            ):
                                extras.append(
                                    GaiaNeighbor(
                                        neighbor_id=str(sid_v[idx_m].item()),
                                        sep_arcsec=sep_m,
                                        pa_rad=float(pa_m_arr),
                                        g_mag=float(gmag_v[idx_m]),
                                        is_synthetic=bool(is_synthetic),
                                    )
                                )
                                if in_sdev_v[idx_m]:
                                    m_str = str(sid_v[idx_m].item())
                                    partition_records_by_sid.setdefault(
                                        m_str,
                                        PartitionRecord(
                                            partition="S_dev",
                                            source_id=m_str,
                                            ra_deg=float(ra_v[idx_m]),
                                            dec_deg=float(dec_v[idx_m]),
                                            role="k_neighbor",
                                        ),
                                    )
                        return tuple(extras)

                    _, pa_br_rad = compute_pair_sep_and_pa_rad(
                        ra_v[idx_br], dec_v[idx_br], ra_v[idx_fa], dec_v[idx_fa]
                    )
                    sep_fa_arr, pa_fa_rad = compute_pair_sep_and_pa_rad(
                        ra_v[idx_fa], dec_v[idx_fa], ra_v[idx_br], dec_v[idx_br]
                    )

                    seen_phys_keys.add(phys_key)
                    if is_low_b:
                        shard_low_added += 1
                    elif is_high_b:
                        shard_high_added += 1

                    partition_records_by_sid[sid_br_str] = PartitionRecord(
                        partition="S_dev",
                        source_id=sid_br_str,
                        ra_deg=float(ra_v[idx_br]),
                        dec_deg=float(dec_v[idx_br]),
                        role="target",
                    )
                    partition_records_by_sid[sid_fa_str] = PartitionRecord(
                        partition="S_dev",
                        source_id=sid_fa_str,
                        ra_deg=float(ra_v[idx_fa]),
                        dec_deg=float(dec_v[idx_fa]),
                        role="target",
                    )

                    shard_selected_sids.extend([sid_v[idx_br].item(), sid_v[idx_fa].item()])
                    shard_phys_entries.append(
                        {
                            "physical_pair_id": f"GDR4_S0_{sid_br_str}_{sid_fa_str}",
                            "gs_key": gs_key,
                            "brighter": {
                                "raw_sid": sid_v[idx_br].item(),
                                "source_id": sid_br_str,
                                "neighbor_id": sid_fa_str,
                                "ra_deg": float(ra_v[idx_br]),
                                "dec_deg": float(dec_v[idx_br]),
                                "galactic_b_deg": float(gal_b_v[idx_br]),
                                "sep_arcsec": sep_ab,
                                "pa_rad": float(pa_br_rad),
                                "g_mag_star": float(gmag_v[idx_br]),
                                "g_mag_neighbor": float(gmag_v[idx_fa]),
                                "f0_ref_e_s": float(gflux_v[idx_br]),
                                "sector_tess_ref": int(sec_ref_v[idx_br]),
                                "extra_neighbors": _build_extra_nbs(idx_br, idx_fa, nb_indices_br),
                            },
                            "fainter": {
                                "raw_sid": sid_v[idx_fa].item(),
                                "source_id": sid_fa_str,
                                "neighbor_id": sid_br_str,
                                "ra_deg": float(ra_v[idx_fa]),
                                "dec_deg": float(dec_v[idx_fa]),
                                "galactic_b_deg": float(gal_b_v[idx_fa]),
                                "sep_arcsec": float(sep_fa_arr),
                                "pa_rad": float(pa_fa_rad),
                                "g_mag_star": float(gmag_v[idx_fa]),
                                "g_mag_neighbor": float(gmag_v[idx_br]),
                                "f0_ref_e_s": float(gflux_v[idx_fa]),
                                "sector_tess_ref": int(sec_ref_v[idx_fa]),
                                "extra_neighbors": _build_extra_nbs(idx_fa, idx_br, nb_indices_fa),
                            },
                        }
                    )
            if not shard_phys_entries:
                _log_progress(
                    verbose,
                    "S_dev",
                    f"Shard {Path(gs_key).name}: 0 en silicio (pre_pairs={len(pre_pairs)}, "
                    f"tess_point_unique={tp_unique_projected}).",
                )
                continue

            ep_comp = active_client.find_companion_keys(EPOCH_PHOTOMETRY_PREFIX, gs_key)
            target_ep_sids = np.asarray(sorted(set(shard_selected_sids)))
            ep_by_sid: dict[Any, dict[str, np.ndarray]] = {}
            for ep_k in ep_comp:
                for _, _, ep_rg in active_client.iter_row_groups(
                    ep_k,
                    s0_ep_cols,
                    target_source_ids=target_ep_sids,
                ):
                    if ep_rg.num_rows == 0:
                        del ep_rg
                        continue
                    norm_e = normalize_epoch_photometry_table(
                        ep_rg, target_source_ids=target_ep_sids
                    )
                    for s_unique in np.unique(norm_e["source_id"]).tolist():
                        m_s = norm_e["source_id"] == s_unique
                        prev = ep_by_sid.get(s_unique)
                        if prev is None:
                            ep_by_sid[s_unique] = {k: v[m_s] for k, v in norm_e.items()}
                        else:
                            ep_by_sid[s_unique] = {
                                k: np.concatenate((prev[k], v[m_s]))
                                for k, v in norm_e.items()
                            }
                    del norm_e, ep_rg

            for entry in shard_phys_entries:
                if (
                    entry["brighter"]["raw_sid"] in ep_by_sid
                    and entry["fainter"]["raw_sid"] in ep_by_sid
                ):
                    entry["brighter"]["epochs"] = ep_by_sid[entry["brighter"]["raw_sid"]]
                    entry["fainter"]["epochs"] = ep_by_sid[entry["fainter"]["raw_sid"]]
                    physical_pairs.append(entry)
                    b_conf = abs(float(entry["brighter"]["galactic_b_deg"]))
                    if b_conf < 10.0:
                        n_low_b_found += 1
                    elif b_conf >= 20.0:
                        n_high_b_found += 1

            _log_progress(
                verbose,
                "S_dev",
                f"Shard {Path(gs_key).name}: pares={len(physical_pairs)}/{max_physical_pairs} "
                f"(|b|<10: {n_low_b_found}, |b|>=20: {n_high_b_found}, "
                f"tess_point_unique={tp_unique_projected}).",
            )

            strata_ok = is_synthetic or (
                n_low_b_found >= int(min_low_b_pairs)
                and n_high_b_found >= int(min_high_b_pairs)
            )
            if len(physical_pairs) >= int(max_physical_pairs) and strata_ok:
                break

        if not physical_pairs:
            raise RuntimeError(
                "No se encontraron pares validos en [0.80\", 2.5\"] con series de epocas en S_dev."
            )

        validate_partition_disjointness(
            [*partition_records_by_sid.values(), *external_partition_records],
            guard_radius_arcsec=manifest.guard_radius_arcsec,
        )

        # 3. Evaluacion de ambos componentes (brighter y fainter) con evaluate_pair_s0
        parquet_rows: list[dict[str, Any]] = []
        records_p3_all: list[S0PairRecord] = []
        records_p3_brighter: list[S0PairRecord] = []
        records_p3_fainter: list[S0PairRecord] = []
        records_p1p5_all: list[S0PairRecord] = []
        records_p7p0_all: list[S0PairRecord] = []
        gal_b_per_record: list[float] = []

        for pair_idx, phys in enumerate(physical_pairs):
            phys_id = str(phys["physical_pair_id"])
            for role_idx, role_name in enumerate(("brighter", "fainter")):
                comp = phys[role_name]
                ep_data = comp["epochs"]
                comp_pair_id = f"{phys_id}_{role_name}"

                sec_ref = int(comp["sector_tess_ref"])
                cad_label, t_exp_d = sector_ffi_cadence_and_texp_d(sec_ref)
                sec_mid_btjd = sdev_filter.sector_mid_btjd(sec_ref)

                g_obs_time = np.asarray(ep_data["g_obs_time"], dtype=np.float64)
                g_flux_err = np.asarray(ep_data["g_flux_error"], dtype=np.float64)
                g_n_obs = np.asarray(ep_data["g_n_obs"], dtype=np.int64)
                acq_flags = np.asarray(ep_data["transit_acq_flags"], dtype=np.int64)
                proc_flags = np.asarray(ep_data["transit_proc_flags"], dtype=np.int64)

                rej_phot = map_dr4_rejected_by_photometry(
                    g_n_obs=g_n_obs,
                    g_obs_time=g_obs_time,
                    g_flux_error=g_flux_err,
                    transit_acq_flags=acq_flags,
                    transit_proc_flags=proc_flags,
                    rule=frozen_rule,
                )
                recon = reconstruct_scan_angle_rad(
                    g_obs_time_tcb_d=g_obs_time,
                    ra_star_deg=comp["ra_deg"],
                    dec_star_deg=comp["dec_deg"],
                    scan_law_index=scan_law_index,
                    apply_parallel_transport=True,
                )

                t_tcb_safe = np.where(np.isfinite(g_obs_time), g_obs_time, 0.0)
                t_btjd_diag = np.asarray(gaia_tcb_to_btjd(t_tcb_safe), dtype=np.float64)

                geom = S0PairGeometry(
                    pair_id=comp_pair_id,
                    star_id=comp["source_id"],
                    neighbor_id=comp["neighbor_id"],
                    sep_arcsec=comp["sep_arcsec"],
                    pa_rad=comp["pa_rad"],
                    g_mag_star=comp["g_mag_star"],
                    g_mag_neighbor=comp["g_mag_neighbor"],
                    extra_neighbors=comp["extra_neighbors"],
                    is_synthetic=bool(is_synthetic),
                )

                primary_nb = GaiaNeighbor(
                    neighbor_id=geom.neighbor_id,
                    sep_arcsec=geom.sep_arcsec,
                    pa_rad=geom.pa_rad,
                    g_mag=geom.g_mag_neighbor,
                    is_synthetic=geom.is_synthetic,
                )
                scan_diag = compute_geometric_scan_mask(
                    time_d=t_btjd_diag,
                    sigma_e_s=g_flux_err,
                    scan_angle_rad=recon.psi_rad,
                    rejected_by_photometry=rej_phot,
                    g_mag_star=geom.g_mag_star,
                    neighbors=(primary_nb, *geom.extra_neighbors),
                    constants=constants,
                )

                base_seed = int(seed) + 10 * pair_idx + 5 * role_idx

                eph1_p3, ephm_p3 = build_canonical_s0_ephemeris_pair(
                    pair_id=comp_pair_id,
                    sector_mid_btjd=sec_mid_btjd,
                    t_exp_tess_d=t_exp_d,
                    period_d=CANONICAL_S0_PERIOD_D,
                )
                rec_p3 = evaluate_pair_s0(
                    pair_geometry=geom,
                    sigma_e_s=g_flux_err,
                    scan_angle_rad=recon.psi_rad,
                    rejected_by_photometry=rej_phot,
                    f0_ref_e_s=comp["f0_ref_e_s"],
                    eph_1sec=eph1_p3,
                    eph_multisec=ephm_p3,
                    noise_params=noise_params,
                    t_gaia_tcb_d=t_tcb_safe,
                    n_mc=n_mc,
                    seed=base_seed,
                    constants=constants,
                )

                eph1_p15, ephm_p15 = build_canonical_s0_ephemeris_pair(
                    pair_id=comp_pair_id,
                    sector_mid_btjd=sec_mid_btjd,
                    t_exp_tess_d=t_exp_d,
                    period_d=SENSITIVITY_S0_PERIODS_D[0],
                )
                rec_p15 = evaluate_pair_s0(
                    pair_geometry=geom,
                    sigma_e_s=g_flux_err,
                    scan_angle_rad=recon.psi_rad,
                    rejected_by_photometry=rej_phot,
                    f0_ref_e_s=comp["f0_ref_e_s"],
                    eph_1sec=eph1_p15,
                    eph_multisec=ephm_p15,
                    noise_params=noise_params,
                    t_gaia_tcb_d=t_tcb_safe,
                    n_mc=n_mc,
                    seed=base_seed + 2,
                    constants=constants,
                )

                eph1_p70, ephm_p70 = build_canonical_s0_ephemeris_pair(
                    pair_id=comp_pair_id,
                    sector_mid_btjd=sec_mid_btjd,
                    t_exp_tess_d=t_exp_d,
                    period_d=SENSITIVITY_S0_PERIODS_D[1],
                )
                rec_p70 = evaluate_pair_s0(
                    pair_geometry=geom,
                    sigma_e_s=g_flux_err,
                    scan_angle_rad=recon.psi_rad,
                    rejected_by_photometry=rej_phot,
                    f0_ref_e_s=comp["f0_ref_e_s"],
                    eph_1sec=eph1_p70,
                    eph_multisec=ephm_p70,
                    noise_params=noise_params,
                    t_gaia_tcb_d=t_tcb_safe,
                    n_mc=n_mc,
                    seed=base_seed + 4,
                    constants=constants,
                )

                records_p3_all.append(rec_p3)
                records_p1p5_all.append(rec_p15)
                records_p7p0_all.append(rec_p70)
                gal_b_per_record.append(comp["galactic_b_deg"])
                if role_name == "brighter":
                    records_p3_brighter.append(rec_p3)
                else:
                    records_p3_fainter.append(rec_p3)

                parquet_rows.append(
                    {
                        "pair_id": comp_pair_id,
                        "physical_pair_id": phys_id,
                        "component_role": role_name,
                        "source_id": comp["source_id"],
                        "neighbor_id": comp["neighbor_id"],
                        "sector_tess_ref": sec_ref,
                        "cadence_label": cad_label,
                        "galactic_b_deg": comp["galactic_b_deg"],
                        "sep_arcsec": comp["sep_arcsec"],
                        "pa_rad": comp["pa_rad"],
                        "g_mag_star": comp["g_mag_star"],
                        "g_mag_neighbor": comp["g_mag_neighbor"],
                        "f0_ref_e_s": comp["f0_ref_e_s"],
                        "n_extra_neighbors": len(comp["extra_neighbors"]),
                        "n_total": scan_diag.n_total,
                        "n_valid_photometry": scan_diag.n_valid_photometry,
                        "n_clean": rec_p3.n_clean,
                        "in_target_sep_band": rec_p3.in_target_sep_band,
                        "e_n_in_1sec": rec_p3.e_n_in_1sec,
                        "pi_det_1sec": rec_p3.pi_det_1sec,
                        "passes_1sec": rec_p3.passes_1sec,
                        "e_n_in_multisec": rec_p3.e_n_in_multisec,
                        "pi_det_multisec": rec_p3.pi_det_multisec,
                        "passes_multisec": rec_p3.passes_multisec,
                        "e_n_in_1sec_p1p5d": rec_p15.e_n_in_1sec,
                        "pi_det_1sec_p1p5d": rec_p15.pi_det_1sec,
                        "passes_1sec_p1p5d": rec_p15.passes_1sec,
                        "e_n_in_multisec_p1p5d": rec_p15.e_n_in_multisec,
                        "pi_det_multisec_p1p5d": rec_p15.pi_det_multisec,
                        "passes_multisec_p1p5d": rec_p15.passes_multisec,
                        "e_n_in_1sec_p7p0d": rec_p70.e_n_in_1sec,
                        "pi_det_1sec_p7p0d": rec_p70.pi_det_1sec,
                        "passes_1sec_p7p0d": rec_p70.passes_1sec,
                        "e_n_in_multisec_p7p0d": rec_p70.e_n_in_multisec,
                        "pi_det_multisec_p7p0d": rec_p70.pi_det_multisec,
                        "passes_multisec_p7p0d": rec_p70.passes_multisec,
                        "is_synthetic": bool(is_synthetic),
                    }
                )

            if ((pair_idx + 1) % 25 == 0) or ((pair_idx + 1) == len(physical_pairs)):
                _log_progress(
                    verbose,
                    "S_dev-eval",
                    f"Evaluados {pair_idx + 1}/{len(physical_pairs)} pares fisicos "
                    f"({len(records_p3_all)} componentes).",
                )

        # 4. Escribir s0_pairs_sdev.parquet (cuando se especifica ruta) y s0_summary.json
        if pairs_parquet_path is not None:
            pa, _, pq = _require_pyarrow()
            pairs_parquet_path.parent.mkdir(parents=True, exist_ok=True)
            out_table = pa.Table.from_pylist(parquet_rows)
            pq.write_table(out_table, pairs_parquet_path, compression="zstd")

        global_s0 = summarize_pretest_s0(records_p3_all, constants=constants)

        bin_08_12 = [r for r in records_p3_all if 0.80 <= r.sep_arcsec < 1.20]
        bin_12_18 = [r for r in records_p3_all if 1.20 <= r.sep_arcsec < 1.80]
        bin_18_25 = [r for r in records_p3_all if 1.80 <= r.sep_arcsec <= 2.50]

        rec_low_b = [
            r for r, b_val in zip(records_p3_all, gal_b_per_record) if abs(b_val) < 10.0
        ]
        rec_high_b = [
            r for r, b_val in zip(records_p3_all, gal_b_per_record) if abs(b_val) >= 20.0
        ]
        rec_mid_b = [
            r
            for r, b_val in zip(records_p3_all, gal_b_per_record)
            if 10.0 <= abs(b_val) < 20.0
        ]

        summary_payload: dict[str, Any] = {
            "manifest_version": manifest.version,
            "manifest_sha256": manifest.compute_sha256(),
            "partition": "S_dev",
            "is_synthetic": bool(is_synthetic),
            "n_physical_pairs": len(physical_pairs),
            "n_components_evaluated": len(records_p3_all),
            "noise_params": {
                "p_out": noise_params.p_out,
                "sigma_out": noise_params.sigma_out,
                "sigma_jit_inst": noise_params.sigma_jit_inst,
                "sigma_act": noise_params.sigma_act,
                "is_provisional": bool(noise_params.is_provisional),
            },
            "b1_frozen_rule": frozen_rule.to_dict(),
            "canonical_ephemeris_spec": {
                "period_d": CANONICAL_S0_PERIOD_D,
                "duty_cycle": CANONICAL_S0_DUTY_CYCLE,
                "d_tess_d": CANONICAL_S0_PERIOD_D * CANONICAL_S0_DUTY_CYCLE,
                "sigma_t0_d": CANONICAL_S0_SIGMA_T0_D,
                "sigma_p_1sec_d": CANONICAL_S0_SIGMA_P_1SEC_D,
                "sigma_p_multisec_d": CANONICAL_S0_SIGMA_P_MULTISEC_D,
                "rho": CANONICAL_S0_RHO,
                "sensitivity_periods_d": list(SENSITIVITY_S0_PERIODS_D),
            },
            "scope_restricted_to_multisector_or_wide": bool(
                global_s0.scope_restricted_to_multisector_or_wide
            ),
            "global": asdict(global_s0),
            "by_component_role": {
                "brighter": _summarize_subset_dict(records_p3_brighter, constants=constants),
                "fainter": _summarize_subset_dict(records_p3_fainter, constants=constants),
            },
            "by_separation_bin": {
                "[0.80, 1.20)": _summarize_subset_dict(bin_08_12, constants=constants),
                "[1.20, 1.80)": _summarize_subset_dict(bin_12_18, constants=constants),
                "[1.80, 2.50]": _summarize_subset_dict(bin_18_25, constants=constants),
            },
            "by_galactic_lat": {
                "abs_b_lt_10": _summarize_subset_dict(rec_low_b, constants=constants),
                "abs_b_10_to_20": _summarize_subset_dict(rec_mid_b, constants=constants),
                "abs_b_ge_20": _summarize_subset_dict(rec_high_b, constants=constants),
            },
            "sensitivity_by_period": {
                "P_1.5d": _summarize_subset_dict(records_p1p5_all, constants=constants),
                "P_7.0d": _summarize_subset_dict(records_p7p0_all, constants=constants),
            },
            "io_stats": {
                "bytes_downloaded": int(active_client.total_bytes_downloaded),
                "range_requests": int(active_client.total_range_requests),
            },
        }

        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(
            json.dumps(summary_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _log_progress(
            verbose,
            "S_dev-done",
            f"Resumen S0 escrito en {summary_json_path} "
            f"(pares={len(physical_pairs)}, frac_1sec={global_s0.frac_pass_1sec:.4f}, "
            f"frac_multisec={global_s0.frac_pass_multisec:.4f}).",
        )
        return summary_payload
    finally:
        if owns_client:
            active_client.close()
