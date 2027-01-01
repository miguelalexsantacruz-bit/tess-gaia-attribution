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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gc
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm as _scipy_norm

from .. import __version__ as PACKAGE_VERSION
from ..config import C1Constants, Level1NoiseParams
from ..data.gaia_dr4_voparquet import (
    ALL_SOURCE_FLAGS_PREFIX,
    ALL_SOURCE_PHOTOMETRY_PREFIX,
    COMMANDED_SCAN_LAW_PREFIX,
    EPOCH_PHOTOMETRY_PREFIX,
    GAIA_SOURCE_PREFIX,
    GOLDEN_EPOCH_ASTROMETRY_PREFIX,
    GaiaDR4VOParquetClient,
    HighBits15To31Accumulator,
    PhotometryRejectionRule,
    ScanLawIndex,
    _require_pyarrow,
    compute_pair_sep_and_pa_rad,
    concat_voparquet_tables,
    filter_table_by_source_ids,
    get_column_raw_dtype_str,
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
    S0PhysicalPairMultiPhaseRecord,
)
from .pretest_s0 import (
    evaluate_pair_s0,
    evaluate_physical_pair_multiphase_s0,
    evaluate_s0_scope_decision,
    summarize_pretest_s0,
    summarize_s0_multiphase_subset,
)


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
_Z_CI95: float = float(_scipy_norm.ppf(0.975))
_HEX64_RE = re.compile(r"[0-9a-fA-F]{64}")
_INT_OPT_DEC_RE = re.compile(r"[+-]?\d+")
_INT_OPT_HEX_RE = re.compile(r"[+-]?0[xX][0-9a-fA-F]+")
_XML_VAR_KEYWORD_RE = re.compile(
    r"\b(?:variab\w*|eclips\w*|astrophysical\s+var\w*)\b",
    flags=re.IGNORECASE,
)
_XML_NEGATED_VAR_RE = re.compile(
    r"\b(?:no|not|non|without|sin)\s*[-_]?\s*(?:variab\w*)\b",
    flags=re.IGNORECASE,
)
_XML_BIT_NUM_RE = re.compile(r"\bbit[s]?\s*(\d{1,2})\b", flags=re.IGNORECASE)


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


def _hpx12_to_face_and_qdigits(h12: int) -> tuple[int, str]:
    """Descompone un indice HEALPix NESTED nside=4096 en `(face, 12 digitos base 4)`."""
    face = int(h12) >> 24
    rem = int(h12) & ((1 << 24) - 1)
    qdigits = "".join(str((rem >> (2 * (11 - k))) & 3) for k in range(12))
    return face, qdigits


def _resolve_token_real_face(
    client: GaiaDR4VOParquetClient,
    region_prefix: str,
) -> int | None:
    """Resuelve la cara HEALPix real (0..11) de una region `10*`/`11*` via footer Parquet o muestra `(ra, dec)`."""
    keys = client.list_parquet_keys(region_prefix)
    if not keys:
        return None
    try:
        pf, rf = client.open_parquet_file(keys[0])
        try:
            meta = getattr(pf, "metadata", None)
            if meta is not None and int(meta.num_row_groups) > 0:
                rg0 = meta.row_group(0)
                for col_i in range(int(rg0.num_columns)):
                    col_meta = rg0.column(col_i)
                    if col_meta.path_in_schema == "source_id":
                        stats = col_meta.statistics
                        if stats is not None and getattr(stats, "has_min_max", False):
                            min_sid = stats.min
                            if min_sid is not None:
                                face = int(min_sid) >> 59
                                if 0 <= face <= 11:
                                    return face
                        break
        finally:
            if rf is not None:
                client.total_bytes_downloaded += rf.bytes_downloaded
                client.total_range_requests += rf.num_range_requests
                rf.close()
    except (AttributeError, TypeError, ValueError):
        pass

    ra_s, dec_s = _probe_region_sample_radec(client, region_prefix)
    if ra_s.size > 0:
        faces = healpix_ang2pix_nest(4096, ra_s, dec_s) >> 24
        vals, counts = np.unique(faces, return_counts=True)
        face = int(vals[int(np.argmax(counts))])
        if 0 <= face <= 11:
            return face
    return None


def _partition_sdev_regions_3strata(
    client: GaiaDR4VOParquetClient,
    product_prefix: str,
    silicon_filter: _PartitionSiliconFilter,
) -> tuple[list[str], list[str], list[str], dict[str, Any]]:
    """Clasifica regiones `GaiaSource` de `S_dev` en 3 estratos `|b|` resolviendo prefijos `10*`/`11*`."""
    trace: dict[str, Any] = {
        "n_regions_detected": 0,
        "n_regions_resolved": 0,
        "resolved_faces_by_token_sample": {},
        "n_shards_visited_10_11": 0,
        "n_pairs_found_in_10_11": 0,
    }
    regions = client.list_product_regions(product_prefix)
    if not regions:
        return [], [], [], trace

    reg_by_token: dict[str, str] = {}
    reg_by_id: dict[int, str] = {}
    for r_pref in regions:
        tok = r_pref.rstrip("/").rsplit("region=", 1)[-1]
        if tok.isdigit():
            reg_by_token[tok] = r_pref
            reg_by_id[int(tok)] = r_pref

    resolved_face_by_token: dict[str, int] = {}
    for tok, r_pref in sorted(reg_by_token.items()):
        if tok.startswith(("10", "11")):
            trace["n_regions_detected"] += 1
            face = _resolve_token_real_face(client, r_pref)
            if face is not None:
                resolved_face_by_token[tok] = face
                trace["n_regions_resolved"] += 1
                if len(trace["resolved_faces_by_token_sample"]) < 50:
                    trace["resolved_faces_by_token_sample"][tok] = face

    is_full_healpix = any(len(reg_by_id) == 12 * (4 ** order) for order in range(0, 7))

    # Caso 1: conjunto pequeno/parcial (espejo local o pruebas sinteticas)
    if not is_full_healpix and len(regions) <= 32:
        lt_10: list[str] = []
        b_10_20: list[str] = []
        ge_20: list[str] = []
        for r_pref in regions:
            ra_s, dec_s = _probe_region_sample_radec(client, r_pref)
            if ra_s.size > 0:
                corr_s = silicon_filter.corridor_mask(ra_s, dec_s)
                ra_s, dec_s = ra_s[corr_s], dec_s[corr_s]
            if ra_s.size == 0:
                continue
            abs_b = np.abs(icrs_to_galactic_lat_deg(ra_s, dec_s))
            n_lt = int(np.sum(abs_b < 10.0))
            n_mid = int(np.sum((abs_b >= 10.0) & (abs_b < 20.0)))
            n_ge = int(np.sum(abs_b >= 20.0))
            if n_lt >= n_mid and n_lt >= n_ge and n_lt > 0:
                lt_10.append(r_pref)
            elif n_mid >= n_ge and n_mid > 0:
                b_10_20.append(r_pref)
            elif n_ge > 0:
                ge_20.append(r_pref)
        return lt_10, b_10_20, ge_20, trace

    if not reg_by_token:
        return list(regions), [], [], trace

    # Caso 2: quadtree adaptativo HEALPix (Gaia DR4 real)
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
                    return list(regions), [], [], trace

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
            return list(regions), [], [], trace

        ra_in = ra_grid[in_mask]
        dec_in = dec_grid[in_mask]
        gal_b_in = np.abs(icrs_to_galactic_lat_deg(ra_in, dec_in))
        hpx12_in = healpix_ang2pix_nest(4096, ra_in, dec_in)

        qprefix_lengths = sorted({max(0, l - 1) for l in token_lengths} | {max(0, l - 2) for l in token_lengths})
        hits_by_face_qprefix: dict[tuple[int, str], list[int]] = {}
        hits_by_raw_prefix: dict[str, list[int]] = {}
        for i_pt, h12 in enumerate(hpx12_in.tolist()):
            face_i, qdig = _hpx12_to_face_and_qdigits(int(h12))
            k_str = f"{face_i}{qdig}"
            for qlen in qprefix_lengths:
                if qlen <= len(qdig):
                    hits_by_face_qprefix.setdefault((face_i, qdig[:qlen]), []).append(i_pt)
            for length in token_lengths:
                if len(k_str) >= length:
                    hits_by_raw_prefix.setdefault(k_str[:length], []).append(i_pt)

        raw_lt10: list[tuple[bool, int, str, str]] = []
        raw_mid: list[tuple[bool, int, str, str]] = []
        raw_ge20: list[tuple[bool, int, str, str]] = []

        for tok, r_pref in reg_by_token.items():
            is_ambig = False
            if tok.startswith(("10", "11")):
                r_face = resolved_face_by_token.get(tok)
                if r_face is not None:
                    qpref = tok[1:] if r_face == 1 else tok[2:]
                    idxs = hits_by_face_qprefix.get((r_face, qpref))
                else:
                    is_ambig = True
                    idxs = hits_by_raw_prefix.get(tok)
            else:
                r_face = int(tok[0])
                qpref = tok[1:]
                idxs = hits_by_face_qprefix.get((r_face, qpref))

            if not idxs:
                continue

            b_sub = gal_b_in[idxs]
            n_lt = int(np.sum(b_sub < 10.0))
            n_mid = int(np.sum((b_sub >= 10.0) & (b_sub < 20.0)))
            n_ge = int(np.sum(b_sub >= 20.0))
            if n_lt >= n_mid and n_lt >= n_ge and n_lt > 0:
                raw_lt10.append((is_ambig, n_lt, tok, r_pref))
            elif n_mid >= n_ge and n_mid > 0:
                raw_mid.append((is_ambig, n_mid, tok, r_pref))
            elif n_ge > 0:
                raw_ge20.append((is_ambig, n_ge, tok, r_pref))

        if raw_lt10 or raw_mid or raw_ge20:
            return (
                _spread_order_adaptive(raw_lt10),
                _spread_order_adaptive(raw_mid),
                _spread_order_adaptive(raw_ge20),
                trace,
            )
        return list(regions), [], [], trace

    # Caso 3: malla HEALPix fija (12 * 4^order)
    a_fixed, b_fixed, o_fixed = _partition_regions_by_strata(
        client,
        product_prefix,
        silicon_filter,
        stratify_by="galactic_b",
    )
    return a_fixed, o_fixed, b_fixed, trace


def _extract_boundary_star_mask(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    gs_key: str,
    buffer_arcsec: float,
    *,
    is_adaptive: bool = False,
    resolved_face_by_token: Mapping[str, int] | None = None,
) -> np.ndarray:
    """Devuelve mascara booleana de estrellas de frontera a `<= buffer_arcsec` del borde del shard."""
    n = int(ra_deg.size)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n <= 256:
        return np.ones(n, dtype=bool)

    buf_deg = float(buffer_arcsec) / 3600.0
    tok = ""
    if "region=" in gs_key:
        tok = gs_key.split("region=", 1)[1].split("/", 1)[0]

    if is_adaptive and tok.isdigit():
        if tok.startswith(("10", "11")) and resolved_face_by_token and tok in resolved_face_by_token:
            target_face = int(resolved_face_by_token[tok])
            target_qpref = tok[1:] if target_face == 1 else tok[2:]
        else:
            target_face = int(tok[0])
            target_qpref = tok[1:]
        qlen = len(target_qpref)

        cos_dec = np.maximum(np.cos(np.deg2rad(dec_deg)), 1.0e-6)
        boundary = np.zeros(n, dtype=bool)
        for ang_deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
            ang_r = np.deg2rad(ang_deg)
            d_dec = buf_deg * np.cos(ang_r)
            d_ra = (buf_deg * np.sin(ang_r)) / cos_dec
            ra_s = np.mod(ra_deg + d_ra, 360.0)
            dec_s = np.clip(dec_deg + d_dec, -90.0, 90.0)
            hpx_s = healpix_ang2pix_nest(4096, ra_s, dec_s)
            faces_s = hpx_s >> 24
            diff_face = faces_s != target_face
            if qlen == 0:
                boundary |= diff_face
            else:
                shift = 2 * (12 - qlen)
                q_int = (hpx_s & ((1 << 24) - 1)) >> shift
                target_q_int = int(target_qpref, 4)
                boundary |= diff_face | (q_int != target_q_int)
        return boundary

    # Shards no adaptativos: proximidad al rectangulo (ra, dec)
    dec_min = float(np.min(dec_deg))
    dec_max = float(np.max(dec_deg))
    ra_min = float(np.min(ra_deg))
    ra_max = float(np.max(ra_deg))
    cos_dec = np.maximum(np.cos(np.deg2rad(dec_deg)), 1.0e-6)
    ra_buf = buf_deg / cos_dec
    return (
        (dec_deg <= dec_min + buf_deg)
        | (dec_deg >= dec_max - buf_deg)
        | (ra_deg <= ra_min + ra_buf)
        | (ra_deg >= ra_max - ra_buf)
    )


def build_default_s0_sensitivity_specs(
    base_noise_params: Level1NoiseParams = DEFAULT_PROVISIONAL_L1_NOISE,
) -> list[dict[str, Any]]:
    """Devuelve exactamente las 18 configuraciones adicionales (15 OAT + 3 estres compuesto) de S0."""
    base = {
        "p_out": float(base_noise_params.p_out),
        "sigma_out": float(base_noise_params.sigma_out),
        "sigma_jit_inst": float(base_noise_params.sigma_jit_inst),
        "sigma_act": float(base_noise_params.sigma_act),
        "delta_g": 0.20,
        "rho": float(CANONICAL_S0_RHO),
        "sigma_p_1sec_d": float(CANONICAL_S0_SIGMA_P_1SEC_D),
        "period_d": float(CANONICAL_S0_PERIOD_D),
    }

    def _oat(name: str, axis: str, **overrides: float) -> dict[str, Any]:
        spec = dict(base)
        spec.update(overrides)
        spec["name"] = name
        spec["kind"] = "oat"
        spec["axis"] = axis
        return spec

    specs: list[dict[str, Any]] = [
        _oat("oat_p_out_0p03", "p_out", p_out=0.03),
        _oat("oat_p_out_0p05", "p_out", p_out=0.05),
        _oat("oat_sigma_out_0p05", "sigma_out", sigma_out=0.05),
        _oat("oat_sigma_out_0p20", "sigma_out", sigma_out=0.20),
        _oat("oat_sigma_jit_inst_0p002", "sigma_jit_inst", sigma_jit_inst=0.002),
        _oat("oat_sigma_jit_inst_0p005", "sigma_jit_inst", sigma_jit_inst=0.005),
        _oat("oat_sigma_jit_inst_0p010", "sigma_jit_inst", sigma_jit_inst=0.010),
        _oat("oat_sigma_act_0p005", "sigma_act", sigma_act=0.005),
        _oat("oat_sigma_act_0p010", "sigma_act", sigma_act=0.010),
        _oat("oat_delta_g_0p05", "delta_g", delta_g=0.05),
        _oat("oat_delta_g_0p10", "delta_g", delta_g=0.10),
        _oat("oat_rho_m0p7", "rho", rho=-0.7),
        _oat("oat_sigma_p_1sec_5em4", "sigma_p_1sec_d", sigma_p_1sec_d=5.0e-4),
        _oat("oat_period_1p5d", "period_d", period_d=1.5),
        _oat("oat_period_7p0d", "period_d", period_d=7.0),
    ]

    for dg_val, dg_tag in ((0.20, "0p20"), (0.10, "0p10"), (0.05, "0p05")):
        specs.append(
            {
                "name": f"stress_compound_delta_g_{dg_tag}",
                "kind": "stress_compound",
                "axis": "compound_stress",
                "p_out": 0.05,
                "sigma_out": 0.20,
                "sigma_jit_inst": 0.010,
                "sigma_act": 0.010,
                "delta_g": dg_val,
                "rho": -0.7,
                "sigma_p_1sec_d": 5.0e-4,
                "period_d": float(CANONICAL_S0_PERIOD_D),
            }
        )
    return specs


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


def _compute_rate_ratio_ci95(
    k_var: int,
    n_var: int,
    k_const: int,
    n_const: int,
) -> tuple[float | None, float | None, float | None]:
    """Calcula `(RR, ci95_low, ci95_high)` (`VAR / NON_VAR`) con IC 95% log-normal de Katz.

    Aplica correccion Haldane-Anscombe `+0.5` sobre la tabla 2x2 solo cuando `k_var == 0`
    o `k_const == 0` (con al menos un evento observado) y ambos denominadores `> 0`.
    Devuelve `(None, None, None)` si falta denominador o si `k_var == 0` y `k_const == 0`.
    """
    nv = int(n_var)
    nc = int(n_const)
    kv = int(k_var)
    kc = int(k_const)
    if nv <= 0 or nc <= 0:
        return None, None, None
    if kv < 0 or kv > nv or kc < 0 or kc > nc:
        raise ValueError(
            f"Conteos invalidos en _compute_rate_ratio_ci95: "
            f"k_var={kv}/{nv}, k_const={kc}/{nc}."
        )
    if kv == 0 and kc == 0:
        return None, None, None

    if kv == 0 or kc == 0:
        kv_eff = float(kv) + 0.5
        nv_eff = float(nv) + 1.0
        kc_eff = float(kc) + 0.5
        nc_eff = float(nc) + 1.0
    else:
        kv_eff = float(kv)
        nv_eff = float(nv)
        kc_eff = float(kc)
        nc_eff = float(nc)

    p_var = kv_eff / nv_eff
    p_const = kc_eff / nc_eff
    rr = float(p_var / p_const)
    var_log_rr = max(
        0.0,
        (1.0 / kv_eff - 1.0 / nv_eff) + (1.0 / kc_eff - 1.0 / nc_eff),
    )
    se_log_rr = float(np.sqrt(var_log_rr))
    ci_low = float(rr * np.exp(-_Z_CI95 * se_log_rr))
    ci_high = float(rr * np.exp(_Z_CI95 * se_log_rr))
    return rr, ci_low, ci_high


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
        k_const = int(np.sum(active & is_constant_transit))
        k_var = int(np.sum(active & is_variable_transit))
        k_ecl = int(np.sum(active & is_eclipsing_transit))
        r_tot = (float(n_act) / float(n_tot)) if n_tot > 0 else 0.0
        r_const = (float(k_const) / float(n_const)) if n_const > 0 else 0.0
        r_var = (float(k_var) / float(n_var)) if n_var > 0 else 0.0
        r_ecl = (float(k_ecl) / float(n_ecl)) if n_ecl > 0 else 0.0
        rr_vc, ci_low_vc, ci_high_vc = _compute_rate_ratio_ci95(
            k_var, n_var, k_const, n_const
        )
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
                "enrichment_var_over_const": rr_vc,
                "rr_var_over_const_ci95_low": ci_low_vc,
                "rr_var_over_const_ci95_high": ci_high_vc,
                "enrichment_ecl_over_const": _safe_ratio(r_ecl, r_const),
            }
        )
    return rows


def _accounting_stats(signed_diffs_list: Sequence[int]) -> dict[str, Any]:
    if not signed_diffs_list:
        return {
            "n_sources": 0,
            "exact_match_fraction": 0.0,
            "median_signed_diff": None,
            "min_signed_diff": None,
            "max_signed_diff": None,
            "median_abs_diff": None,
            "max_abs_diff": None,
        }
    arr_s = np.asarray(signed_diffs_list, dtype=np.float64)
    arr_abs = np.abs(arr_s)
    return {
        "n_sources": int(arr_s.size),
        "exact_match_fraction": float(np.mean(arr_s == 0.0)),
        "median_signed_diff": float(np.median(arr_s)),
        "min_signed_diff": float(np.min(arr_s)),
        "max_signed_diff": float(np.max(arr_s)),
        "median_abs_diff": float(np.median(arr_abs)),
        "max_abs_diff": float(np.max(arr_abs)),
    }


def _compute_accounting_direct(
    all_ep_sid: np.ndarray,
    all_ep_nobs: np.ndarray,
    hard_invalid: np.ndarray,
    asp_by_sid: Mapping[Any, tuple[int, int, int, int, int, bool]],
    sources: Iterable[Any],
) -> dict[str, Any]:
    """Reconciliacion contable directa en memoria con diferencias con signo."""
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

    d_cal: list[int] = []
    d_sum: list[int] = []
    d_ntr: list[int] = []
    d_cu: list[int] = []
    d_cuo: list[int] = []
    for sid_item in sorted(sources):
        p_nobs, p_ncal, p_nunc, p_nout, _, _ = asp_by_sid[sid_item]
        sum_gn = sum_gnobs_by_sid.get(sid_item, 0)
        n_vtr = n_val_tr_by_sid.get(sid_item, 0)
        d_cal.append(sum_gn - p_ncal)
        d_sum.append(sum_gn - p_nobs)
        d_ntr.append(n_vtr - p_nobs)
        d_cu.append(p_nobs - (p_ncal + p_nunc))
        d_cuo.append(p_nobs - (p_ncal + p_nunc + p_nout))
    return {
        "sum_g_n_obs_vs_phot_g_n_cal": _accounting_stats(d_cal),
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
            k_const = int(self.bit_const[bit])
            k_var = int(self.bit_var[bit])
            k_ecl = int(self.bit_ecl[bit])
            r_tot = (float(n_act) / float(self.n_total)) if self.n_total > 0 else 0.0
            r_const = (
                float(k_const) / float(self.n_const)
                if self.n_const > 0
                else 0.0
            )
            r_var = (
                float(k_var) / float(self.n_var)
                if self.n_var > 0
                else 0.0
            )
            r_ecl = (
                float(k_ecl) / float(self.n_ecl)
                if self.n_ecl > 0
                else 0.0
            )
            rr_vc, ci_low_vc, ci_high_vc = _compute_rate_ratio_ci95(
                k_var, self.n_var, k_const, self.n_const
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
                    "enrichment_var_over_const": rr_vc,
                    "rr_var_over_const_ci95_low": ci_low_vc,
                    "rr_var_over_const_ci95_high": ci_high_vc,
                    "enrichment_ecl_over_const": _safe_ratio(r_ecl, r_const),
                }
            )
        return rows


def _parse_int_opt(text: str) -> int | None:
    s = text.strip()
    if not s:
        return None
    if _INT_OPT_DEC_RE.fullmatch(s) is not None:
        return int(s, 10)
    if _INT_OPT_HEX_RE.fullmatch(s) is not None:
        return int(s, 16)
    return None


def _extract_xml_variability_bits(
    xml_descriptions: Mapping[str, Any] | None,
    col_name: str,
    audit_rows: Sequence[Mapping[str, Any]],
) -> set[int]:
    """Identifica bits 0..31 descritos explicitamente como variabilidad en XML ESA."""
    if not isinstance(xml_descriptions, Mapping):
        return set()
    field_meta = xml_descriptions.get(col_name)
    if not isinstance(field_meta, Mapping):
        ep_xml = xml_descriptions.get("EpochPhotometry")
        if isinstance(ep_xml, Mapping):
            field_meta = ep_xml.get(col_name)
    if not isinstance(field_meta, Mapping):
        return set()

    protected: set[int] = set()
    found_specific_bits = False

    raw_opts = field_meta.get("options", ())
    opts = (
        raw_opts
        if isinstance(raw_opts, Sequence) and not isinstance(raw_opts, (str, bytes))
        else ()
    )
    pos_opt_vals = [
        pv
        for opt in opts
        if isinstance(opt, Mapping)
        for pv in (_parse_int_opt(str(opt.get("value", ""))),)
        if pv is not None and pv > 0
    ]
    options_are_bitmasks = (
        len(pos_opt_vals) >= 2
        and all((v & (v - 1)) == 0 for v in pos_opt_vals)
        and max(pos_opt_vals) >= 32
    )

    for opt in opts:
        if not isinstance(opt, Mapping):
            continue
        opt_name = str(opt.get("name", ""))
        opt_val_s = str(opt.get("value", ""))
        if (
            _XML_VAR_KEYWORD_RE.search(opt_name) is None
            or _XML_NEGATED_VAR_RE.search(opt_name) is not None
        ):
            continue
        parsed_v = _parse_int_opt(opt_val_s)
        if parsed_v is not None and parsed_v >= 0:
            if options_are_bitmasks or (parsed_v >= 32 and (parsed_v & (parsed_v - 1)) == 0):
                if parsed_v > 0 and (parsed_v & (parsed_v - 1)) == 0:
                    b_idx = parsed_v.bit_length() - 1
                    if 0 <= b_idx <= 31:
                        protected.add(b_idx)
                        found_specific_bits = True
            elif 0 <= parsed_v <= 31:
                protected.add(parsed_v)
                found_specific_bits = True
        for m_str in _XML_BIT_NUM_RE.findall(opt_name):
            b_m = int(m_str)
            if 0 <= b_m <= 31:
                protected.add(b_m)
                found_specific_bits = True

    desc = str(field_meta.get("description", ""))
    for clause in re.split(r"[;.\n]", desc):
        if not clause.strip():
            continue
        for m_str in _XML_BIT_NUM_RE.findall(clause):
            if 0 <= int(m_str) <= 31:
                found_specific_bits = True
        if (
            _XML_VAR_KEYWORD_RE.search(clause) is not None
            and _XML_NEGATED_VAR_RE.search(clause) is None
        ):
            for m_str in _XML_BIT_NUM_RE.findall(clause):
                b_c = int(m_str)
                if 0 <= b_c <= 31:
                    protected.add(b_c)

    if (
        not protected
        and not found_specific_bits
        and _XML_VAR_KEYWORD_RE.search(desc) is not None
        and _XML_NEGATED_VAR_RE.search(desc) is None
    ):
        for row in audit_rows:
            if int(row.get("n_active", 0)) >= 1:
                protected.add(int(row["bit"]))

    return protected


def propose_b1_rejection_rule_from_audit(
    proc_audit: Sequence[Mapping[str, Any]],
    acq_audit: Sequence[Mapping[str, Any]],
    xml_descriptions: Mapping[str, Any] | None,
    high_bits_diagnostics: Mapping[str, Any],
) -> PhotometryRejectionRule:
    """Propone `PhotometryRejectionRule` cuantitativa segun la Enmienda 2026-12-28."""

    def _evaluate_column_audit(
        audit_rows: Sequence[Mapping[str, Any]],
        col_name: str,
    ) -> tuple[int, tuple[int, ...]]:
        xml_var_bits = _extract_xml_variability_bits(
            xml_descriptions, col_name, audit_rows
        )
        reject_mask = 0
        excluded_bits: list[int] = []
        for row in audit_rows:
            bit = int(row["bit"])
            mask_val = int(row.get("bitmask_int", 1 << bit))
            n_act = int(row.get("n_active", 0))
            frac_inv = float(row.get("frac_hard_invalid_when_active", 0.0))
            rr = row.get("enrichment_var_over_const")
            ci_low = row.get("rr_var_over_const_ci95_low")
            ci_high = row.get("rr_var_over_const_ci95_high")

            is_stat_var = (
                n_act >= 1
                and rr is not None
                and ci_low is not None
                and float(rr) > 1.5
                and float(ci_low) > 1.2
            )
            is_xml_var = bit in xml_var_bits
            if is_stat_var or is_xml_var:
                excluded_bits.append(bit)
            elif (
                n_act >= 1
                and frac_inv > 0.10
                and rr is not None
                and ci_high is not None
                and float(rr) <= 1.5
                and float(ci_high) <= 2.0
            ):
                reject_mask |= mask_val
        return reject_mask, tuple(sorted(set(excluded_bits)))

    cand_proc_mask, excl_var_proc = _evaluate_column_audit(
        proc_audit, "transit_proc_flags"
    )
    cand_acq_mask, excl_var_acq = _evaluate_column_audit(
        acq_audit, "transit_acq_flags"
    )
    recommended_policy = high_bits_diagnostics["recommended_policy"]

    return PhotometryRejectionRule(
        rule_status="pending_human_review",
        reject_transit_proc_bitmask=cand_proc_mask,
        reject_transit_acq_bitmask=cand_acq_mask,
        require_g_n_obs_gt_zero=True,
        require_finite_time_and_positive_sigma=True,
        excluded_variability_like_proc_bits=excl_var_proc,
        excluded_variability_like_acq_bits=excl_var_acq,
        notes=(
            "Propuesta cuantitativa de Etapa B1(b) en S_cal (Enmienda 2026-12-28). "
            "Requiere revision humana explicita antes de congelar."
        ),
        high_bits_15_31_policy=recommended_policy,
    )


class B1bStreamingAccumulator:
    """Acumulador streaming completo para Etapa B1(b) (banderas `0..31` + contabilidad por fuente)."""

    def __init__(
        self,
        *,
        xml_proc_field_meta: Mapping[str, Any] | str | None = None,
    ) -> None:
        self.proc_acc = _BitColumnStreamingAccumulator()
        self.acq_acc = _BitColumnStreamingAccumulator()
        self.ccd_acc = _BitColumnStreamingAccumulator()
        self.high_bits_acc = HighBits15To31Accumulator(xml_field_meta=xml_proc_field_meta)
        self.diff_by_sid: dict[Any, tuple[int, int, int, int, int]] = {}
        self.n_sources_audited: int = 0
        self._counted_var_sids: set[Any] = set()
        self._source_counts_by_phot_variable_flag: dict[str, int] = {}
        self._source_counts_by_phot_variable_best_class: dict[str, int] = {}
        self._transit_counts_by_phot_variable_flag: dict[str, int] = {}
        self._transit_counts_by_phot_variable_best_class: dict[str, int] = {}

    @property
    def source_counts_by_phot_variable_flag(self) -> dict[str, int]:
        return dict(sorted(self._source_counts_by_phot_variable_flag.items()))

    @property
    def source_counts_by_phot_variable_best_class(self) -> dict[str, int]:
        return dict(sorted(self._source_counts_by_phot_variable_best_class.items()))

    @property
    def transit_counts_by_phot_variable_flag(self) -> dict[str, int]:
        return dict(sorted(self._transit_counts_by_phot_variable_flag.items()))

    @property
    def transit_counts_by_phot_variable_best_class(self) -> dict[str, int]:
        return dict(sorted(self._transit_counts_by_phot_variable_best_class.items()))

    def ingest_shard_epochs_and_finalize_sources(
        self,
        epoch_chunks: Iterable[Mapping[str, np.ndarray] | tuple[Mapping[str, np.ndarray], str]],
        asp_by_sid: Mapping[Any, tuple[int, int, int, int, int, bool]],
        asf_by_sid: Mapping[Any, tuple[str, str]],
        *,
        proc_raw_dtype: str | None = None,
    ) -> set[Any]:
        """Procesa los chunks de `EpochPhotometry` de un shard y cierra su contabilidad."""
        sum_gnobs_by_sid: dict[Any, int] = {}
        n_val_tr_by_sid: dict[Any, int] = {}
        seen_ep_sids: set[Any] = set()

        for item in epoch_chunks:
            if isinstance(item, tuple) and len(item) == 2:
                chunk, chunk_proc_dtype = item
            else:
                chunk = item
                chunk_proc_dtype = (
                    proc_raw_dtype
                    if proc_raw_dtype is not None
                    else get_column_raw_dtype_str(chunk, "transit_proc_flags")
                )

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
            sub_proc_raw = chunk["transit_proc_flags"][keep_mask]
            sub_ccd = (
                chunk["phot_ccd_proc_flags"][keep_mask]
                if "phot_ccd_proc_flags" in chunk
                else np.zeros(sub_sid.size, dtype=np.int64)
            )

            self.high_bits_acc.update(sub_proc_raw, chunk_proc_dtype)
            sub_proc_i64 = np.asarray(sub_proc_raw, dtype=np.int64)
            if np.any(sub_proc_i64 < 0):
                sub_proc_bits = sub_proc_i64 & np.int64(0xFFFFFFFF)
            else:
                sub_proc_bits = sub_proc_i64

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
                self._transit_counts_by_phot_variable_flag[vflag] = (
                    self._transit_counts_by_phot_variable_flag.get(vflag, 0) + 1
                )
                self._transit_counts_by_phot_variable_best_class[vclass] = (
                    self._transit_counts_by_phot_variable_best_class.get(vclass, 0) + 1
                )
                vf_up = vflag.strip().upper()
                if vf_up == "VARIABLE":
                    is_var[i_t] = True
                elif vf_up in ("NON_VARIABLE", "CONSTANT"):
                    is_const[i_t] = True
                if "ECL" in vclass.upper():
                    is_ecl[i_t] = True

            self.proc_acc.update(sub_proc_bits, hard_inv, is_const, is_var, is_ecl)
            self.acq_acc.update(sub_acq, hard_inv, is_const, is_var, is_ecl)
            if "phot_ccd_proc_flags" in chunk:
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
            if sid_item not in self._counted_var_sids:
                self._counted_var_sids.add(sid_item)
                vflag_s, vclass_s = asf_by_sid[sid_item]
                self._source_counts_by_phot_variable_flag[vflag_s] = (
                    self._source_counts_by_phot_variable_flag.get(vflag_s, 0) + 1
                )
                self._source_counts_by_phot_variable_best_class[vclass_s] = (
                    self._source_counts_by_phot_variable_best_class.get(vclass_s, 0) + 1
                )
            p_nobs, p_ncal, p_nunc, p_nout, _, _ = asp_by_sid[sid_item]
            sum_gn = sum_gnobs_by_sid.get(sid_item, 0)
            n_vtr = n_val_tr_by_sid.get(sid_item, 0)
            self.diff_by_sid[sid_item] = (
                sum_gn - p_ncal,
                sum_gn - p_nobs,
                n_vtr - p_nobs,
                p_nobs - (p_ncal + p_nunc),
                p_nobs - (p_ncal + p_nunc + p_nout),
            )

        self.n_sources_audited = len(self.diff_by_sid)
        return seen_ep_sids

    def accounting_summary(self) -> dict[str, Any]:
        # Orden global por source_id, identico al calculo directo en memoria
        ordered = [self.diff_by_sid[s] for s in sorted(self.diff_by_sid)]
        return {
            "sum_g_n_obs_vs_phot_g_n_cal": _accounting_stats([d[0] for d in ordered]),
            "sum_g_n_obs_vs_phot_g_n_obs": _accounting_stats([d[1] for d in ordered]),
            "n_valid_transits_vs_phot_g_n_obs": _accounting_stats([d[2] for d in ordered]),
            "phot_g_n_obs_vs_cal_plus_uncal": _accounting_stats([d[3] for d in ordered]),
            "phot_g_n_obs_vs_cal_uncal_outlier": _accounting_stats([d[4] for d in ordered]),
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


def _detect_repo_git_provenance() -> tuple[str | None, bool | None]:
    """Obtiene `(git_commit, git_dirty)` del repositorio local sin silenciar errores."""
    repo_root = Path(__file__).resolve().parents[3]
    if not (repo_root / ".git").exists():
        return None, None
    git_bin = shutil.which("git")
    if git_bin is None:
        return None, None
    rev_proc = subprocess.run(
        [git_bin, "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    st_proc = subprocess.run(
        [git_bin, "status", "--porcelain"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    commit = rev_proc.stdout.strip() if rev_proc.returncode == 0 else ""
    if not commit or st_proc.returncode != 0:
        return None, None
    return commit, bool(st_proc.stdout.strip())


def _collect_runtime_provenance() -> dict[str, Any]:
    """Captura metadatos de trazabilidad dura (`git_commit`, `git_dirty`, `package_version`)."""
    git_commit, git_dirty = _detect_repo_git_provenance()
    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "package_version": PACKAGE_VERSION,
    }


def _compute_parallel_transport_improvement(
    untrans_summary: Mapping[str, Any],
    tp_summary: Mapping[str, Any],
) -> dict[str, float | None]:
    untrans_med = untrans_summary.get("median_abs_deg")
    tp_med = tp_summary.get("median_abs_deg")
    untrans_p99 = untrans_summary.get("p99_abs_deg")
    tp_p99 = tp_summary.get("p99_abs_deg")
    med_ratio = (
        _safe_ratio(float(untrans_med), float(tp_med))
        if (untrans_med is not None and tp_med is not None)
        else None
    )
    p99_ratio = (
        _safe_ratio(float(untrans_p99), float(tp_p99))
        if (untrans_p99 is not None and tp_p99 is not None)
        else None
    )
    return {
        "median_ratio": med_ratio,
        "p99_ratio": p99_ratio,
    }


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
    min_ccd_subsample_sources: int = 500,
    use_tess_point: bool | None = None,
    max_scan_gap_s: float = 60.0,
    max_fov_sep_deg: float = 1.0,
    b1a_linked_artifact_path: Path | str | None = None,
    is_synthetic: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Ejecuta la validacion Etapa B1 en `S_cal` (B1a + B1b) estrictamente SIN leer flujos.

    Guarda `scal_validation_b1.json` con `proposed_rule.rule_status = "pending_human_review"`
    y `gate_b1_passed = False` (requiere congelamiento humano explicito antes de B2).
    """
    if min_b1a_sources < 1 or min_b1b_sources < 1:
        raise ValueError("min_b1a_sources y min_b1b_sources deben ser >= 1.")
    if min_ccd_subsample_sources < 1:
        raise ValueError("min_ccd_subsample_sources debe ser >= 1.")

    manifest = load_and_verify_partition_manifest(
        manifest_path,
        expected_sha256=expected_manifest_sha256,
    )
    manifest_sha = manifest.compute_sha256()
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

        if b1a_linked_artifact_path is not None:
            linked_p = Path(b1a_linked_artifact_path)
            if not linked_p.exists():
                raise FileNotFoundError(
                    f"Artefacto B1(a) enlazado no existe: {linked_p}."
                )
            linked_bytes = linked_p.read_bytes()
            linked_payload = json.loads(linked_bytes.decode("utf-8"))
            if linked_payload.get("b1a_passed") is not True:
                raise ValueError(
                    "Artefacto B1(a) enlazado rechazado: se exige b1a_passed is True."
                )
            linked_msha = linked_payload.get("manifest_sha256")
            if linked_msha != manifest_sha:
                raise ValueError(
                    f"Artefacto B1(a) enlazado rechazado: manifest_sha256 ({linked_msha!r}) "
                    f"no coincide con el manifiesto activo ({manifest_sha!r})."
                )
            raw_b1a_metrics = linked_payload.get("b1a_metrics")
            if not isinstance(raw_b1a_metrics, Mapping):
                raise ValueError(
                    "Artefacto B1(a) enlazado rechazado: 'b1a_metrics' ausente o invalido."
                )
            b1a_source_mode = "linked_artifact"
            b1a_artifact_sha256: str | None = hashlib.sha256(linked_bytes).hexdigest()
            b1a_passed = True
            b1a_metrics_out: dict[str, Any] = dict(raw_b1a_metrics)
            _log_progress(
                verbose,
                "B1a-linked",
                f"Reutilizando artefacto B1(a) verificado ({linked_p.name}, sha256={b1a_artifact_sha256[:12]}...).",
            )
        else:
            b1a_source_mode = "rerun"
            b1a_artifact_sha256 = None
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
            tp_improvement_high_dec = _compute_parallel_transport_improvement(
                untrans_high_dec, tp_high_dec
            )
            b1a_metrics_out = {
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
                "parallel_transport_improvement_abs_dec_gt_60": tp_improvement_high_dec,
            }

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
        xml_descriptions: dict[str, dict[str, Any]] = {
            "EpochPhotometry": {},
            "AllSourcePhotometry": {},
            "AllSourceFlags": {},
        }
        b1b_sources_collected: set[Any] = set()
        b1b_rejected_sids: set[Any] = set()
        b1b_acc = B1bStreamingAccumulator()
        audited_stratum_by_sid: dict[Any, tuple[str, str, str]] = {}
        audited_ep_keys_by_sid: dict[Any, tuple[str, ...]] = {}
        audited_asf_by_sid: dict[Any, tuple[str, str]] = {}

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
            shard_ra_all: list[np.ndarray] = []
            shard_dec_all: list[np.ndarray] = []
            shard_confirmed_meta: dict[Any, tuple[float, float, float]] = {}

            for _, _, gs_rg in active_client.iter_row_groups(
                gs_key,
                ("source_id", "ra", "dec"),
                optional_columns=("phot_g_mean_mag",),
            ):
                if gs_rg.num_rows == 0 or len(shard_confirmed_sids) >= shard_goal:
                    del gs_rg
                    if len(shard_confirmed_sids) >= shard_goal:
                        break
                    continue

                gs_sids = gs_rg["source_id"].to_numpy(zero_copy_only=False)
                gs_ra = _to_f64_clean(gs_rg["ra"])
                gs_dec = _to_f64_clean(gs_rg["dec"])
                gs_gmag = (
                    _to_f64_clean(gs_rg["phot_g_mean_mag"])
                    if "phot_g_mean_mag" in gs_rg.column_names
                    else np.full(gs_rg.num_rows, np.nan, dtype=np.float64)
                )
                fin_gs = np.isfinite(gs_ra) & np.isfinite(gs_dec)
                if np.any(fin_gs):
                    shard_ra_all.append(gs_ra[fin_gs])
                    shard_dec_all.append(gs_dec[fin_gs])

                corr_gs = scal_filter.corridor_mask(gs_ra, gs_dec)
                if np.any(corr_gs):
                    c_sids = gs_sids[corr_gs]
                    c_ras = gs_ra[corr_gs]
                    c_decs = gs_dec[corr_gs]
                    c_gmags = gs_gmag[corr_gs]
                    known_b1b = (
                        b1b_sources_collected
                        | b1b_rejected_sids
                        | set(shard_confirmed_sids)
                    )
                    u_sids: list[Any] = []
                    u_ras: list[float] = []
                    u_decs: list[float] = []
                    u_meta: dict[Any, tuple[float, float, float]] = {}
                    for s_i, r_i, d_i, g_i in zip(
                        c_sids.tolist(), c_ras.tolist(), c_decs.tolist(), c_gmags.tolist()
                    ):
                        if s_i not in known_b1b:
                            known_b1b.add(s_i)
                            u_sids.append(s_i)
                            u_ras.append(float(r_i))
                            u_decs.append(float(d_i))
                            u_meta[s_i] = (float(r_i), float(d_i), float(g_i))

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
                        for s_add in added_gs:
                            shard_confirmed_meta[s_add] = u_meta[s_add]
                del gs_rg
                if len(shard_confirmed_sids) >= shard_goal:
                    break

            if not shard_confirmed_sids:
                continue

            # Calcular estrato (window_class, crowding, galactic_b_bin) de las fuentes confirmadas del shard
            shard_stratum_by_sid: dict[Any, tuple[str, str, str]] = {}
            conf_sids_list = list(shard_confirmed_meta.keys())
            conf_ras = np.array([shard_confirmed_meta[s][0] for s in conf_sids_list], dtype=np.float64)
            conf_decs = np.array([shard_confirmed_meta[s][1] for s in conf_sids_list], dtype=np.float64)
            conf_gmags = np.array([shard_confirmed_meta[s][2] for s in conf_sids_list], dtype=np.float64)
            conf_abs_b = np.abs(icrs_to_galactic_lat_deg(conf_ras, conf_decs))

            all_ra_cat = np.concatenate(shard_ra_all) if shard_ra_all else conf_ras
            all_dec_cat = np.concatenate(shard_dec_all) if shard_dec_all else conf_decs
            if all_ra_cat.size >= 2:
                tree_shard = cKDTree(_unit_vectors_3d(all_ra_cat, all_dec_cat))
                dists_chord, _ = tree_shard.query(_unit_vectors_3d(conf_ras, conf_decs), k=2)
                nn_chord = dists_chord[:, 1]
                nn_sep_arcsec = np.rad2deg(2.0 * np.arcsin(np.clip(0.5 * nn_chord, 0.0, 1.0))) * 3600.0
            else:
                nn_sep_arcsec = np.full(len(conf_sids_list), np.inf, dtype=np.float64)

            for idx_c, s_c in enumerate(conf_sids_list):
                g_val = float(conf_gmags[idx_c])
                win_cls = "2D_G_le_13" if (np.isfinite(g_val) and g_val <= 13.0) else "1D_G_gt_13"
                sep_nn = float(nn_sep_arcsec[idx_c])
                if sep_nn < 1.5:
                    crowd_cls = "dense"
                elif sep_nn <= 2.5:
                    crowd_cls = "moderate"
                else:
                    crowd_cls = "isolated"
                b_val = float(conf_abs_b[idx_c])
                if b_val < 10.0:
                    gb_bin = "lt10"
                elif b_val < 20.0:
                    gb_bin = "10_20"
                else:
                    gb_bin = "ge20"
                shard_stratum_by_sid[s_c] = (win_cls, crowd_cls, gb_bin)

            del shard_ra_all, shard_dec_all, shard_confirmed_meta

            ep_comp = active_client.find_companion_keys(EPOCH_PHOTOMETRY_PREFIX, gs_key)
            asp_comp = active_client.find_companion_keys(ALL_SOURCE_PHOTOMETRY_PREFIX, gs_key)
            asf_comp = active_client.find_companion_keys(ALL_SOURCE_FLAGS_PREFIX, gs_key)
            if not (ep_comp and asp_comp and asf_comp):
                continue

            if not xml_descriptions["EpochPhotometry"]:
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
                        xml_descriptions["EpochPhotometry"][col_interest] = full_xml[col_interest]
                b1b_acc.high_bits_acc.set_xml_field_meta(
                    xml_descriptions["EpochPhotometry"].get("transit_proc_flags")
                )

            scal_sids_arr = np.asarray(sorted(set(shard_confirmed_sids)))
            shard_asp: dict[Any, tuple[int, int, int, int, int, bool]] = {}
            shard_asf: dict[Any, tuple[str, str]] = {}

            for asp_k in asp_comp:
                asp_names, asp_xml = active_client.inspect_schema_and_xml(asp_k)
                if not xml_descriptions["AllSourcePhotometry"]:
                    for col_interest in (
                        "phot_g_n_obs",
                        "phot_g_n_cal",
                        "phot_g_n_uncal",
                        "phot_g_n_outlier",
                        "phot_g_proc_flags",
                        "unreliable_g",
                        "unreliable_g_photometry",
                    ):
                        if col_interest in asp_xml:
                            xml_descriptions["AllSourcePhotometry"][col_interest] = asp_xml[col_interest]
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
                if not xml_descriptions["AllSourceFlags"]:
                    _, asf_xml = active_client.inspect_schema_and_xml(asf_k)
                    for col_interest in (
                        "phot_variable_flag",
                        "phot_variable_best_class",
                    ):
                        if col_interest in asf_xml:
                            xml_descriptions["AllSourceFlags"][col_interest] = asf_xml[col_interest]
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

            def _iter_shard_ep_chunks() -> Iterator[tuple[dict[str, np.ndarray], str]]:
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
                        target_source_ids=eligible_arr,
                    ):
                        if ep_rg.num_rows > 0:
                            ep_proc_raw_dtype = get_column_raw_dtype_str(
                                ep_rg, "transit_proc_flags"
                            )
                            yield (
                                normalize_epoch_photometry_table(
                                    ep_rg, target_source_ids=eligible_arr
                                ),
                                ep_proc_raw_dtype,
                            )
                        del ep_rg

            audited_in_shard = b1b_acc.ingest_shard_epochs_and_finalize_sources(
                _iter_shard_ep_chunks(),
                shard_asp,
                shard_asf,
            )
            ep_comp_tuple = tuple(ep_comp)
            for s_aud in audited_in_shard:
                if s_aud in shard_stratum_by_sid:
                    audited_stratum_by_sid[s_aud] = shard_stratum_by_sid[s_aud]
                audited_ep_keys_by_sid[s_aud] = ep_comp_tuple
                audited_asf_by_sid[s_aud] = shard_asf[s_aud]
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

        # -------------------------------------------------------------------
        # B1(b) submuestra estratificada dedicada para `phot_ccd_proc_flags`
        # -------------------------------------------------------------------
        ccd_target = min(int(min_ccd_subsample_sources), len(b1b_sources_collected))
        by_stratum: dict[tuple[str, str, str], list[Any]] = {}
        for s_aud in sorted(b1b_sources_collected):
            st_key = audited_stratum_by_sid.get(s_aud, ("1D_G_gt_13", "isolated", "ge20"))
            by_stratum.setdefault(st_key, []).append(s_aud)

        ccd_selected_sids: list[Any] = []
        ccd_strata_counts: dict[str, int] = {}
        stratum_keys_sorted = sorted(by_stratum.keys())
        stratum_cursors = {k: 0 for k in stratum_keys_sorted}
        while len(ccd_selected_sids) < ccd_target and stratum_keys_sorted:
            progressed_ccd = False
            for st_key in stratum_keys_sorted:
                if len(ccd_selected_sids) >= ccd_target:
                    break
                cur_i = stratum_cursors[st_key]
                bucket = by_stratum[st_key]
                if cur_i < len(bucket):
                    ccd_selected_sids.append(bucket[cur_i])
                    stratum_cursors[st_key] = cur_i + 1
                    st_label = f"{st_key[0]}|{st_key[1]}|{st_key[2]}"
                    ccd_strata_counts[st_label] = ccd_strata_counts.get(st_label, 0) + 1
                    progressed_ccd = True
            if not progressed_ccd:
                break

        ccd_ep_buckets: dict[str, list[Any]] = {}
        for s_sel in ccd_selected_sids:
            for ep_k in audited_ep_keys_by_sid.get(s_sel, ()):
                ccd_ep_buckets.setdefault(ep_k, []).append(s_sel)

        ccd_sub_acc = _BitColumnStreamingAccumulator()
        uncovered_corruption_transits = 0
        ccd_base_cols = (
            "source_id",
            "transit_id",
            "g_obs_time",
            "g_flux_error",
            "g_n_obs",
        )
        for ep_k, sid_list in ccd_ep_buckets.items():
            ep_schema_names, _ = active_client.inspect_schema_and_xml(ep_k)
            if "phot_ccd_proc_flags" not in ep_schema_names:
                continue
            target_ccd_arr = np.asarray(sorted(set(sid_list)))
            for _, _, ep_rg in active_client.iter_row_groups(
                ep_k,
                (*ccd_base_cols, "phot_ccd_proc_flags"),
                target_source_ids=target_ccd_arr,
            ):
                if ep_rg.num_rows == 0:
                    del ep_rg
                    continue
                norm_ccd = normalize_epoch_photometry_table(
                    ep_rg, target_source_ids=target_ccd_arr
                )
                sub_sid_c = norm_ccd["source_id"]
                if sub_sid_c.size > 0:
                    sub_time_c = norm_ccd["g_obs_time"]
                    sub_sig_c = norm_ccd["g_flux_error"]
                    sub_nobs_c = norm_ccd["g_n_obs"]
                    sub_ccd_c = norm_ccd["phot_ccd_proc_flags"]
                    hard_inv_c = (
                        (sub_nobs_c <= 0)
                        | (~np.isfinite(sub_time_c))
                        | (~np.isfinite(sub_sig_c))
                        | (sub_sig_c <= 0.0)
                    )
                    n_mc = sub_sid_c.size
                    is_var_c = np.zeros(n_mc, dtype=bool)
                    is_const_c = np.zeros(n_mc, dtype=bool)
                    is_ecl_c = np.zeros(n_mc, dtype=bool)
                    for i_c, sid_c in enumerate(sub_sid_c.tolist()):
                        vf_c, vc_c = audited_asf_by_sid[sid_c]
                        vf_up_c = vf_c.strip().upper()
                        if vf_up_c == "VARIABLE":
                            is_var_c[i_c] = True
                        elif vf_up_c in ("NON_VARIABLE", "CONSTANT"):
                            is_const_c[i_c] = True
                        if "ECL" in vc_c.upper():
                            is_ecl_c[i_c] = True
                    ccd_sub_acc.update(
                        sub_ccd_c, hard_inv_c, is_const_c, is_var_c, is_ecl_c
                    )
                    uncovered_corruption_transits += int(
                        np.sum((sub_ccd_c != 0) & (~hard_inv_c))
                    )
                del norm_ccd, ep_rg

        proc_audit = b1b_acc.proc_acc.finalize()
        acq_audit = b1b_acc.acq_acc.finalize()
        ccd_audit = ccd_sub_acc.finalize()
        n_ccd_transits = int(ccd_sub_acc.n_total)
        uncovered_corruption_fraction = (
            float(uncovered_corruption_transits) / float(n_ccd_transits)
            if n_ccd_transits > 0
            else 0.0
        )
        alert_uncovered_corruption_gt_1pct = bool(uncovered_corruption_fraction > 0.01)
        ccd_subsample_summary: dict[str, Any] = {
            "n_sources": len(ccd_selected_sids),
            "n_transits": n_ccd_transits,
            "strata_counts": dict(sorted(ccd_strata_counts.items())),
            "uncovered_corruption_transits": int(uncovered_corruption_transits),
            "uncovered_corruption_fraction": float(uncovered_corruption_fraction),
            "alert_uncovered_corruption_gt_1pct": alert_uncovered_corruption_gt_1pct,
            "bit_audit": ccd_audit,
        }

        accounting = b1b_acc.accounting_summary()
        high_bits_diagnostics = b1b_acc.high_bits_acc.finalize()

        proposed_rule = propose_b1_rejection_rule_from_audit(
            proc_audit=proc_audit,
            acq_audit=acq_audit,
            xml_descriptions=xml_descriptions,
            high_bits_diagnostics=high_bits_diagnostics,
        )

        b1b_audit_complete = bool(len(b1b_sources_collected) >= int(min_b1b_sources))
        provenance = _collect_runtime_provenance()

        report: dict[str, Any] = {
            "manifest_version": manifest.version,
            "manifest_sha256": manifest_sha,
            "partition_manifest_sha256": manifest_sha,
            "partition": "S_cal",
            "is_synthetic": bool(is_synthetic),
            "package_version": provenance["package_version"],
            "git_commit": provenance["git_commit"],
            "git_dirty": provenance["git_dirty"],
            "b1a_source_mode": b1a_source_mode,
            "b1a_artifact_sha256": b1a_artifact_sha256,
            "b1a_passed": b1a_passed,
            "b1a_metrics": b1a_metrics_out,
            "b1b_audit_complete": b1b_audit_complete,
            "b1b_metrics": {
                "n_scal_sources_audited": len(b1b_sources_collected),
                "n_transits_audited": b1b_acc.proc_acc.n_total,
                "n_hard_invalid_transits": b1b_acc.proc_acc.n_hard_invalid,
                "n_constant_transits": b1b_acc.proc_acc.n_const,
                "n_variable_transits": b1b_acc.proc_acc.n_var,
                "n_eclipsing_transits": b1b_acc.proc_acc.n_ecl,
                "min_b1b_sources_required": int(min_b1b_sources),
                "source_counts_by_phot_variable_flag": b1b_acc.source_counts_by_phot_variable_flag,
                "source_counts_by_phot_variable_best_class": b1b_acc.source_counts_by_phot_variable_best_class,
                "transit_counts_by_phot_variable_flag": b1b_acc.transit_counts_by_phot_variable_flag,
                "transit_counts_by_phot_variable_best_class": b1b_acc.transit_counts_by_phot_variable_best_class,
                "voparquet_xml_descriptions": xml_descriptions,
                "high_bits_15_31_diagnostics": high_bits_diagnostics,
                "accounting_reconciliation": accounting,
                "transit_proc_flags_bit_audit": proc_audit,
                "transit_acq_flags_bit_audit": acq_audit,
                "phot_ccd_proc_flags_bit_audit": ccd_audit,
                "phot_ccd_proc_flags_subsample": ccd_subsample_summary,
            },
            "proposed_rule": proposed_rule.to_dict(),
            "frozen_rule": None,
            "b1_frozen_rule_sha256": None,
            "accounting_exception_justification": None,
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


def _verify_accounting_and_rule_congruence(
    payload: Mapping[str, Any],
    rule: PhotometryRejectionRule,
) -> None:
    """Valida reconciliacion contable `sum(g_n_obs) vs phot_g_n_cal` y congruencia de bits."""
    b1b_metrics = payload.get("b1b_metrics")
    if not isinstance(b1b_metrics, Mapping):
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'b1b_metrics' ausente o invalido en scal_validation_b1.json."
        )

    acc_rec = b1b_metrics.get("accounting_reconciliation")
    if not isinstance(acc_rec, Mapping):
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'accounting_reconciliation' ausente en b1b_metrics."
        )
    cal_rec = acc_rec.get("sum_g_n_obs_vs_phot_g_n_cal")
    if not isinstance(cal_rec, Mapping):
        raise RuntimeError(
            "Compuerta B1 bloqueada: falta reconciliacion 'sum_g_n_obs_vs_phot_g_n_cal' en b1b_metrics."
        )

    n_src_raw = cal_rec.get("n_sources", 0)
    if isinstance(n_src_raw, bool) or not isinstance(n_src_raw, (int, np.integer)) or int(n_src_raw) <= 0:
        raise RuntimeError(
            f"Compuerta B1 bloqueada: n_sources invalido en sum_g_n_obs_vs_phot_g_n_cal ({n_src_raw!r})."
        )

    exact_frac_raw = cal_rec.get("exact_match_fraction")
    if isinstance(exact_frac_raw, bool) or not isinstance(exact_frac_raw, (int, float, np.number)):
        raise RuntimeError(
            "Compuerta B1 bloqueada: exact_match_fraction ausente o invalido en sum_g_n_obs_vs_phot_g_n_cal."
        )
    exact_frac = float(exact_frac_raw)
    if not np.isfinite(exact_frac) or exact_frac < 0.999 or exact_frac > 1.0:
        raise RuntimeError(
            f"Compuerta B1 bloqueada: exact_match_fraction={exact_frac:.6f} en "
            "sum_g_n_obs_vs_phot_g_n_cal incumple el umbral >= 0.999."
        )

    med_signed_raw = cal_rec.get("median_signed_diff")
    if isinstance(med_signed_raw, bool) or not isinstance(med_signed_raw, (int, float, np.number)):
        raise RuntimeError(
            "Compuerta B1 bloqueada: median_signed_diff ausente o invalido en sum_g_n_obs_vs_phot_g_n_cal."
        )
    med_signed = float(med_signed_raw)
    if not np.isfinite(med_signed) or med_signed != 0.0:
        raise RuntimeError(
            f"Compuerta B1 bloqueada: median_signed_diff={med_signed!r} en "
            "sum_g_n_obs_vs_phot_g_n_cal debe ser exactamente 0.0."
        )

    if exact_frac < 1.0:
        just = payload.get("accounting_exception_justification")
        if not isinstance(just, str) or not just.strip():
            raise RuntimeError(
                "Compuerta B1 bloqueada: exact_match_fraction < 1.0 exige "
                "'accounting_exception_justification' no vacia."
            )

    n_const_tot = int(b1b_metrics.get("n_constant_transits", 0) or 0)
    n_var_tot = int(b1b_metrics.get("n_variable_transits", 0) or 0)
    raw_xml = b1b_metrics.get("voparquet_xml_descriptions")
    xml_desc = raw_xml if isinstance(raw_xml, Mapping) else None

    audit_specs = (
        (
            "transit_proc_flags_bit_audit",
            "transit_proc_flags",
            int(rule.reject_transit_proc_bitmask),
            set(rule.excluded_variability_like_proc_bits),
        ),
        (
            "transit_acq_flags_bit_audit",
            "transit_acq_flags",
            int(rule.reject_transit_acq_bitmask),
            set(rule.excluded_variability_like_acq_bits),
        ),
    )

    for audit_key, col_name, reject_mask, excluded_bits in audit_specs:
        if (reject_mask >> 32) != 0:
            raise RuntimeError(
                f"Compuerta B1 bloqueada: la mascara de {col_name} contiene bits >= 32 fuera de auditoria."
            )
        audit_rows = b1b_metrics.get(audit_key)
        if not isinstance(audit_rows, Sequence) or isinstance(audit_rows, (str, bytes)):
            raise RuntimeError(
                f"Compuerta B1 bloqueada: '{audit_key}' ausente o invalido en b1b_metrics."
            )
        rows_by_bit: dict[int, Mapping[str, Any]] = {}
        for row in audit_rows:
            if not isinstance(row, Mapping) or "bit" not in row:
                raise RuntimeError(
                    f"Compuerta B1 bloqueada: fila malformada en '{audit_key}'."
                )
            rows_by_bit[int(row["bit"])] = row
        if set(rows_by_bit.keys()) != set(range(32)):
            raise RuntimeError(
                f"Compuerta B1 bloqueada: '{audit_key}' debe cubrir exactamente los bits 0..31."
            )

        xml_var_bits = _extract_xml_variability_bits(xml_desc, col_name, audit_rows)

        for bit in range(32):
            row = rows_by_bit[bit]
            n_act = int(row.get("n_active", 0))

            if "n_co_hard_invalid" in row:
                co_inv = int(row["n_co_hard_invalid"])
                recalc_frac = (float(co_inv) / float(n_act)) if n_act > 0 else 0.0
                if row.get("frac_hard_invalid_when_active") is not None:
                    stored_frac = float(row["frac_hard_invalid_when_active"])
                    if abs(stored_frac - recalc_frac) > 1.0e-6:
                        raise RuntimeError(
                            f"Compuerta B1 bloqueada: frac_hard_invalid_when_active inconsistente "
                            f"en {col_name} bit {bit} ({stored_frac} vs {recalc_frac})."
                        )
                frac_inv = recalc_frac
            else:
                frac_inv = float(row.get("frac_hard_invalid_when_active", 0.0))

            if (
                "rate_variable" in row
                and "rate_constant" in row
                and n_var_tot > 0
                and n_const_tot > 0
            ):
                kv_rec = int(round(float(row["rate_variable"]) * float(n_var_tot)))
                kc_rec = int(round(float(row["rate_constant"]) * float(n_const_tot)))
                rr_rec, low_rec, high_rec = _compute_rate_ratio_ci95(
                    kv_rec, n_var_tot, kc_rec, n_const_tot
                )
                for key_f, expected_f in (
                    ("enrichment_var_over_const", rr_rec),
                    ("rr_var_over_const_ci95_low", low_rec),
                    ("rr_var_over_const_ci95_high", high_rec),
                ):
                    if key_f in row:
                        actual_v = row[key_f]
                        if (actual_v is None) != (expected_f is None):
                            raise RuntimeError(
                                f"Compuerta B1 bloqueada: '{key_f}' inconsistente en {col_name} bit {bit}."
                            )
                        if actual_v is not None and expected_f is not None:
                            if abs(float(actual_v) - float(expected_f)) > 1.0e-6 * max(
                                1.0, abs(float(expected_f))
                            ):
                                raise RuntimeError(
                                    f"Compuerta B1 bloqueada: '{key_f}' alterado en {col_name} bit {bit} "
                                    f"({actual_v} vs {expected_f})."
                                )
                rr, ci_low, ci_high = rr_rec, low_rec, high_rec
            else:
                rr = row.get("enrichment_var_over_const")
                ci_low = row.get("rr_var_over_const_ci95_low")
                ci_high = row.get("rr_var_over_const_ci95_high")

            bit_rejected = (reject_mask & (1 << bit)) != 0
            is_var_protected = (
                n_act >= 1
                and rr is not None
                and ci_low is not None
                and float(rr) > 1.5
                and float(ci_low) > 1.2
            ) or (bit in xml_var_bits)

            if is_var_protected:
                if bit not in excluded_bits:
                    raise RuntimeError(
                        f"Compuerta B1 bloqueada: bit {bit} de {col_name} enriquecido en "
                        "variabilidad debe constar en excluded_variability_like_*_bits."
                    )
                if bit_rejected:
                    raise RuntimeError(
                        f"Compuerta B1 bloqueada: bit {bit} de {col_name} protegido por "
                        "variabilidad no puede incluirse en reject_transit_*_bitmask."
                    )

            if bit_rejected:
                if n_act < 1 or frac_inv <= 0.10:
                    raise RuntimeError(
                        f"Compuerta B1 bloqueada: bit {bit} de {col_name} en "
                        f"reject_transit_*_bitmask incumple frac_hard_invalid_when_active > 0.10 ({frac_inv})."
                    )
                if rr is None or float(rr) > 1.5:
                    raise RuntimeError(
                        f"Compuerta B1 bloqueada: bit {bit} de {col_name} en "
                        f"reject_transit_*_bitmask incumple RR <= 1.5 ({rr})."
                    )
                if ci_high is None or float(ci_high) > 2.0:
                    raise RuntimeError(
                        f"Compuerta B1 bloqueada: bit {bit} de {col_name} en "
                        f"reject_transit_*_bitmask incumple ci95_high <= 2.0 ({ci_high})."
                    )


def _verify_b1_gate_payload(
    payload: Mapping[str, Any],
    *,
    expected_manifest_sha256: str | None,
) -> PhotometryRejectionRule:
    """Ejecuta las 8 verificaciones duras de la compuerta B1 -> S0 sin fallback a `proposed_rule`."""
    # 1. Exigir frozen_rule como Mapping no nulo (NUNCA caer a proposed_rule)
    raw_rule = payload.get("frozen_rule")
    if not isinstance(raw_rule, Mapping):
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'frozen_rule' ausente o nula en scal_validation_b1.json "
            "(prohibido fallback a 'proposed_rule'; regla sigue en pending_human_review)."
        )

    # 2. Exigir rule_status in ("provisional_pre_flux", "frozen")
    raw_status = raw_rule.get("rule_status")
    if raw_status not in ("provisional_pre_flux", "frozen"):
        raise RuntimeError(
            f"Compuerta B1 bloqueada: PhotometryRejectionRule tiene rule_status={raw_status!r} "
            "(se requiere 'provisional_pre_flux' o 'frozen')."
        )
    rule = PhotometryRejectionRule.from_dict(raw_rule)

    # 3. Exigir b1a_passed is True, b1b_audit_complete is True y gate_b1_passed is True
    if payload.get("b1a_passed") is not True:
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'b1a_passed' debe ser True antes de ejecutar S0 en S_dev."
        )
    if payload.get("b1b_audit_complete") is not True:
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'b1b_audit_complete' debe ser True antes de ejecutar S0 en S_dev."
        )
    if payload.get("gate_b1_passed") is not True:
        raise RuntimeError(
            "Compuerta B1 bloqueada: 'gate_b1_passed' debe ser True en scal_validation_b1.json."
        )

    # 4. Verificar manifest_sha256 (y partition_manifest_sha256 si existe)
    b1_sha = payload.get("manifest_sha256")
    part_sha = payload.get("partition_manifest_sha256")
    if part_sha is not None and b1_sha != part_sha:
        raise RuntimeError(
            f"Compuerta B1 bloqueada: manifest_sha256 ({b1_sha!r}) no coincide con "
            f"partition_manifest_sha256 ({part_sha!r})."
        )
    if expected_manifest_sha256 is not None:
        if b1_sha != expected_manifest_sha256:
            raise RuntimeError(
                f"Compuerta B1 bloqueada: manifest_sha256 en B1 ({b1_sha!r}) no coincide "
                f"con EXPECTED_MANIFEST_SHA256 ({expected_manifest_sha256!r})."
            )
        if part_sha is not None and part_sha != expected_manifest_sha256:
            raise RuntimeError(
                f"Compuerta B1 bloqueada: partition_manifest_sha256 en B1 ({part_sha!r}) no coincide "
                f"con EXPECTED_MANIFEST_SHA256 ({expected_manifest_sha256!r})."
            )

    # 5. Verificar b1_frozen_rule_sha256 == rule.compute_sha256()
    expected_rule_sha = rule.compute_sha256()
    actual_rule_sha = payload.get("b1_frozen_rule_sha256")
    if not isinstance(actual_rule_sha, str) or actual_rule_sha != expected_rule_sha:
        raise RuntimeError(
            f"Compuerta B1 bloqueada: 'b1_frozen_rule_sha256' ({actual_rule_sha!r}) "
            f"no coincide con el SHA-256 canonico de frozen_rule ({expected_rule_sha!r})."
        )

    # 6 y 7. Reconciliacion contable con signo y congruencia cuantitativa de bits
    _verify_accounting_and_rule_congruence(payload, rule)

    # 8. Metadatos obligatorios para corridas reales (is_synthetic is not True)
    if payload.get("is_synthetic") is not True:
        git_commit = payload.get("git_commit")
        if not isinstance(git_commit, str) or not git_commit.strip():
            raise RuntimeError(
                "Compuerta B1 bloqueada (corrida real): 'git_commit' ausente o vacio."
            )
        git_dirty = payload.get("git_dirty")
        if type(git_dirty) is not bool or git_dirty is not False:
            raise RuntimeError(
                f"Compuerta B1 bloqueada (corrida real): se exige git_dirty is False, recibido {git_dirty!r}."
            )
        pkg_ver = payload.get("package_version")
        if not isinstance(pkg_ver, str) or not pkg_ver.strip():
            raise RuntimeError(
                "Compuerta B1 bloqueada (corrida real): 'package_version' ausente o vacio."
            )
        b1a_mode = payload.get("b1a_source_mode")
        if b1a_mode not in ("rerun", "linked_artifact"):
            raise RuntimeError(
                f"Compuerta B1 bloqueada (corrida real): 'b1a_source_mode' invalido ({b1a_mode!r})."
            )
        if b1a_mode == "linked_artifact":
            art_sha = payload.get("b1a_artifact_sha256")
            if not isinstance(art_sha, str) or _HEX64_RE.fullmatch(art_sha) is None:
                raise RuntimeError(
                    "Compuerta B1 bloqueada (corrida real): 'linked_artifact' exige "
                    "'b1a_artifact_sha256' hexadecimal de 64 caracteres."
                )

    return rule


def freeze_b1_rejection_rule(
    b1_validation_json_path: Path | str,
    frozen_rule: PhotometryRejectionRule,
    *,
    output_json_path: Path | str | None = None,
    accounting_exception_justification: str | None = None,
) -> dict[str, Any]:
    """Valida y congela una `PhotometryRejectionRule` (`provisional_pre_flux` o `frozen`)."""
    if not isinstance(frozen_rule, PhotometryRejectionRule):
        raise TypeError("frozen_rule debe ser instancia de PhotometryRejectionRule.")
    if frozen_rule.rule_status not in ("provisional_pre_flux", "frozen"):
        raise ValueError(
            "freeze_b1_rejection_rule exige frozen_rule.rule_status in "
            "('provisional_pre_flux', 'frozen')."
        )
    if accounting_exception_justification is not None and not isinstance(
        accounting_exception_justification, str
    ):
        raise TypeError("accounting_exception_justification debe ser str o None.")

    in_path = Path(b1_validation_json_path)
    payload: dict[str, Any] = json.loads(in_path.read_text(encoding="utf-8"))

    candidate = dict(payload)
    candidate["frozen_rule"] = frozen_rule.to_dict()
    candidate["b1_frozen_rule_sha256"] = frozen_rule.compute_sha256()
    if accounting_exception_justification is not None:
        candidate["accounting_exception_justification"] = accounting_exception_justification
    candidate["gate_b1_passed"] = True

    _verify_b1_gate_payload(candidate, expected_manifest_sha256=None)

    dest = Path(output_json_path) if output_json_path is not None else in_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(candidate, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return candidate


# ---------------------------------------------------------------------------
# 5. Ejecucion Etapa B2 (Pre-prueba S0) en `S_dev`: `run_sdev_pretest_s0`
# ---------------------------------------------------------------------------


def _verify_b1_gate_for_s0(
    b1_validation_json_path: Path | str,
    *,
    expected_manifest_sha256: str | None = EXPECTED_MANIFEST_SHA256,
) -> tuple[dict[str, Any], PhotometryRejectionRule]:
    b1_path = Path(b1_validation_json_path)
    if not b1_path.exists():
        raise RuntimeError(
            f"Compuerta B1 bloqueada: no existe el archivo {b1_path}."
        )
    payload: dict[str, Any] = json.loads(b1_path.read_text(encoding="utf-8"))
    rule = _verify_b1_gate_payload(
        payload,
        expected_manifest_sha256=expected_manifest_sha256,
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


def _galactic_b_stratum(galactic_b_deg: float) -> str:
    abs_b = abs(float(galactic_b_deg))
    if abs_b < 10.0:
        return "abs_b_lt_10"
    if abs_b < 20.0:
        return "abs_b_10_to_20"
    return "abs_b_ge_20"


def _ecliptic_lat_bin(ecliptic_lat_deg: float) -> str:
    abs_beta = abs(float(ecliptic_lat_deg))
    if abs_beta < 30.0:
        return "abs_beta_lt_30"
    if abs_beta < 60.0:
        return "abs_beta_30_to_60"
    return "abs_beta_ge_60"


def _is_critical_cell_pair(sep_arcsec: float, galactic_b_deg: float) -> bool:
    return bool((0.80 <= float(sep_arcsec) < 1.20) and (abs(float(galactic_b_deg)) >= 20.0))


def _gs_key_region_token(gs_key: str) -> str:
    if "region=" in gs_key:
        return gs_key.split("region=", 1)[1].split("/", 1)[0]
    return ""


_BLAS_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
_FORBIDDEN_CKPT_SUBSTRINGS: tuple[str, ...] = (
    "g_flux",
    "bp_flux",
    "rp_flux",
    "variepochflags",
)
_S0_WORKER_STATE: dict[str, Any] | None = None


def _init_s0_worker_pool(
    worker_pairs: list[dict[str, Any]],
    constants: C1Constants,
    m_t0: int,
    m_phase: int,
    n_mc: int,
    base_seed: int,
) -> None:
    """Inicializa el contexto sin flujos en cada subproceso worker (`spawn`)."""
    global _S0_WORKER_STATE
    _S0_WORKER_STATE = {
        "worker_pairs": worker_pairs,
        "constants": constants,
        "m_t0": int(m_t0),
        "m_phase": int(m_phase),
        "n_mc": int(n_mc),
        "base_seed": int(base_seed),
    }


def _evaluate_s0_worker_chunk(
    task: tuple[int, int, Level1NoiseParams, float, float, float, float, int],
) -> tuple[int, list[S0PhysicalPairMultiPhaseRecord]]:
    """Evalua un chunk contiguo `[start_idx, stop_idx)` de pares preparados en un worker `spawn`."""
    if _S0_WORKER_STATE is None:
        raise RuntimeError("Contexto _S0_WORKER_STATE no inicializado en worker S0.")
    (
        start_idx,
        stop_idx,
        spec_noise,
        spec_period_d,
        spec_delta_g,
        spec_rho,
        spec_sigma_p_1sec_d,
        seed_offset,
    ) = task
    worker_pairs: list[dict[str, Any]] = _S0_WORKER_STATE["worker_pairs"]
    constants: C1Constants = _S0_WORKER_STATE["constants"]
    m_t0_val: int = _S0_WORKER_STATE["m_t0"]
    m_phase_val: int = _S0_WORKER_STATE["m_phase"]
    n_mc_val: int = _S0_WORKER_STATE["n_mc"]
    base_seed: int = _S0_WORKER_STATE["base_seed"]

    out_chunk: list[S0PhysicalPairMultiPhaseRecord] = []
    for pair_idx in range(int(start_idx), int(stop_idx)):
        wp = worker_pairs[pair_idx]
        rec = evaluate_physical_pair_multiphase_s0(
            physical_pair_id=wp["physical_pair_id"],
            brighter_geometry=wp["br_geom"],
            brighter_sigma_e_s=wp["br_sigma_e_s"],
            brighter_scan_angle_rad=wp["br_psi_rad"],
            brighter_rejected_by_photometry=wp["br_rej_phot"],
            brighter_f0_ref_e_s=wp["br_f0_ref_e_s"],
            fainter_geometry=wp["fa_geom"],
            fainter_sigma_e_s=wp["fa_sigma_e_s"],
            fainter_scan_angle_rad=wp["fa_psi_rad"],
            fainter_rejected_by_photometry=wp["fa_rej_phot"],
            fainter_f0_ref_e_s=wp["fa_f0_ref_e_s"],
            noise_params=spec_noise,
            brighter_t_gaia_tcb_d=wp["br_t_tcb_safe"],
            fainter_t_gaia_tcb_d=wp["fa_t_tcb_safe"],
            sector_mid_btjd=wp["br_sec_mid_btjd"],
            t_exp_tess_d=wp["br_t_exp_d"],
            period_d=float(spec_period_d),
            duty_cycle=CANONICAL_S0_DUTY_CYCLE,
            sigma_t0_d=CANONICAL_S0_SIGMA_T0_D,
            sigma_p_1sec_d=float(spec_sigma_p_1sec_d),
            sigma_p_multisec_d=CANONICAL_S0_SIGMA_P_MULTISEC_D,
            rho=float(spec_rho),
            delta_g=float(spec_delta_g),
            m_t0=m_t0_val,
            m_phase=m_phase_val,
            n_mc=n_mc_val,
            seed=base_seed + int(seed_offset) + 100 * pair_idx,
            constants=constants,
        )
        out_chunk.append(rec)
    return int(start_idx), out_chunk


def _build_s0_worker_pair_inputs(prepared_pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extrae los insumos estrictamente sin flujos por par para el pool `ProcessPoolExecutor`."""
    out: list[dict[str, Any]] = []
    for prep in prepared_pairs:
        phys = prep["phys"]
        br = prep["brighter"]
        fa = prep["fainter"]
        out.append(
            {
                "physical_pair_id": str(phys["physical_pair_id"]),
                "br_geom": br["geom"],
                "br_sigma_e_s": br["g_flux_err"],
                "br_psi_rad": br["psi_rad"],
                "br_rej_phot": br["rej_phot"],
                "br_f0_ref_e_s": float(br["comp"]["f0_ref_e_s"]),
                "br_t_tcb_safe": br["t_tcb_safe"],
                "br_sec_mid_btjd": float(br["sec_mid_btjd"]),
                "br_t_exp_d": float(br["t_exp_d"]),
                "fa_geom": fa["geom"],
                "fa_sigma_e_s": fa["g_flux_err"],
                "fa_psi_rad": fa["psi_rad"],
                "fa_rej_phot": fa["rej_phot"],
                "fa_f0_ref_e_s": float(fa["comp"]["f0_ref_e_s"]),
                "fa_t_tcb_safe": fa["t_tcb_safe"],
            }
        )
    return out


def _assert_no_forbidden_flux_keys_in_ckpt(obj: Any) -> None:
    """Bloquea cualquier clave de flujo de epoca (`g_flux`, `bp_flux`, `rp_flux`) en checkpoints S0."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_low = str(k).lower()
            for bad in _FORBIDDEN_CKPT_SUBSTRINGS:
                if bad in k_low:
                    raise ValueError(
                        f"Guardia anti-flujos S0: clave prohibida {k!r} en checkpoint."
                    )
            _assert_no_forbidden_flux_keys_in_ckpt(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_forbidden_flux_keys_in_ckpt(item)


def _atomic_write_json(dest_path: Path, payload: Mapping[str, Any]) -> None:
    """Escribe un archivo JSON de forma atomica (archivo temporal + `os.replace`), 100% sin `pickle`."""
    _assert_no_forbidden_flux_keys_in_ckpt(payload)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.tmp")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_npz(dest_path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Escribe un archivo `.npz` de forma atomica sin `pickle` (`dtype != object`)."""
    _assert_no_forbidden_flux_keys_in_ckpt({k: 0 for k in arrays.keys()})
    for k, arr in arrays.items():
        if np.asarray(arr).dtype == object:
            raise ValueError(f"Checkpoint NPZ prohibe arrays object/pickle (clave {k!r}).")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _compute_s0_run_fingerprint(
    *,
    manifest_sha: str,
    frozen_rule_sha: str,
    max_physical_pairs: int,
    min_low_b_pairs: int,
    min_mid_b_pairs: int,
    min_high_b_pairs: int,
    eff_min_critical_cell_pairs: int,
    m_t0: int,
    m_phase: int,
    n_mc: int,
    n_boot: int,
    seed: int,
    noise_params: Level1NoiseParams,
) -> str:
    """Calcula el `run_fingerprint` SHA-256 determinista para los checkpoints S0."""
    payload = {
        "manifest_sha": str(manifest_sha),
        "frozen_rule_sha": str(frozen_rule_sha),
        "max_physical_pairs": int(max_physical_pairs),
        "min_low_b_pairs": int(min_low_b_pairs),
        "min_mid_b_pairs": int(min_mid_b_pairs),
        "min_high_b_pairs": int(min_high_b_pairs),
        "eff_min_critical_cell_pairs": int(eff_min_critical_cell_pairs),
        "m_t0": int(m_t0),
        "m_phase": int(m_phase),
        "n_mc": int(n_mc),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "noise_params": {
            "p_out": float(noise_params.p_out),
            "sigma_out": float(noise_params.sigma_out),
            "sigma_jit_inst": float(noise_params.sigma_jit_inst),
            "sigma_act": float(noise_params.sigma_act),
            "is_provisional": bool(noise_params.is_provisional),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _save_s0_checkpoint_a(
    ckpt_dir: Path,
    *,
    run_fingerprint: str,
    is_synthetic: bool,
    prepared_pairs: Sequence[Mapping[str, Any]],
    selection_attrition: Mapping[str, Any],
    prefix_10_11_trace: Mapping[str, Any],
    poststratification_weights: Mapping[str, float],
    ipw_metadata: Mapping[str, Any],
    sampling_weights: np.ndarray,
    pair_strata: Sequence[str],
    io_stats_selection: Mapping[str, int],
    partition_records: Sequence[PartitionRecord],
) -> None:
    """Guarda Checkpoint A (`prepared_bundle.json` + `prepared_arrays.npz`) 100% sin flujos ni pickle."""
    pairs_meta: list[dict[str, Any]] = []
    br_offsets: list[int] = [0]
    fa_offsets: list[int] = [0]
    br_sig_parts: list[np.ndarray] = []
    br_psi_parts: list[np.ndarray] = []
    br_rej_parts: list[np.ndarray] = []
    br_tcb_parts: list[np.ndarray] = []
    fa_sig_parts: list[np.ndarray] = []
    fa_psi_parts: list[np.ndarray] = []
    fa_rej_parts: list[np.ndarray] = []
    fa_tcb_parts: list[np.ndarray] = []

    for prep in prepared_pairs:
        phys = prep["phys"]
        comp_meta_by_role: dict[str, dict[str, Any]] = {}
        for role_name in ("brighter", "fainter"):
            c_prep = prep[role_name]
            comp = c_prep["comp"]
            comp_meta_by_role[role_name] = {
                "source_id": str(comp["source_id"]),
                "neighbor_id": str(comp["neighbor_id"]),
                "ra_deg": float(comp["ra_deg"]),
                "dec_deg": float(comp["dec_deg"]),
                "galactic_b_deg": float(comp["galactic_b_deg"]),
                "ecliptic_lat_deg": float(comp["ecliptic_lat_deg"]),
                "sep_arcsec": float(comp["sep_arcsec"]),
                "pa_rad": float(comp["pa_rad"]),
                "g_mag_star": float(comp["g_mag_star"]),
                "g_mag_neighbor": float(comp["g_mag_neighbor"]),
                "f0_ref_e_s": float(comp["f0_ref_e_s"]),
                "sector_tess_ref": int(c_prep["sec_ref"]),
                "cad_label": str(c_prep["cad_label"]),
                "t_exp_d": float(c_prep["t_exp_d"]),
                "sec_mid_btjd": float(c_prep["sec_mid_btjd"]),
                "extra_neighbors": [
                    {
                        "neighbor_id": str(nb.neighbor_id),
                        "sep_arcsec": float(nb.sep_arcsec),
                        "pa_rad": float(nb.pa_rad),
                        "g_mag": float(nb.g_mag),
                        "is_synthetic": bool(nb.is_synthetic),
                    }
                    for nb in comp["extra_neighbors"]
                ],
            }

        br_sig = np.asarray(prep["brighter"]["g_flux_err"], dtype=np.float64)
        br_sig_parts.append(br_sig)
        br_psi_parts.append(np.asarray(prep["brighter"]["psi_rad"], dtype=np.float64))
        br_rej_parts.append(np.asarray(prep["brighter"]["rej_phot"], dtype=bool))
        br_tcb_parts.append(np.asarray(prep["brighter"]["t_tcb_safe"], dtype=np.float64))
        br_offsets.append(br_offsets[-1] + int(br_sig.size))

        fa_sig = np.asarray(prep["fainter"]["g_flux_err"], dtype=np.float64)
        fa_sig_parts.append(fa_sig)
        fa_psi_parts.append(np.asarray(prep["fainter"]["psi_rad"], dtype=np.float64))
        fa_rej_parts.append(np.asarray(prep["fainter"]["rej_phot"], dtype=bool))
        fa_tcb_parts.append(np.asarray(prep["fainter"]["t_tcb_safe"], dtype=np.float64))
        fa_offsets.append(fa_offsets[-1] + int(fa_sig.size))

        pairs_meta.append(
            {
                "physical_pair_id": str(phys["physical_pair_id"]),
                "gs_key": str(phys["gs_key"]),
                "is_cross_shard_pair": bool(phys["is_cross_shard_pair"]),
                "is_oversampled_critical_cell": bool(phys["is_oversampled_critical_cell"]),
                "is_from_10_11": bool(phys["is_from_10_11"]),
                "sampling_weight": float(phys["sampling_weight"]),
                "brighter": comp_meta_by_role["brighter"],
                "fainter": comp_meta_by_role["fainter"],
            }
        )

    npz_arrays = {
        "sampling_weights": np.asarray(sampling_weights, dtype=np.float64),
        "br_offsets": np.asarray(br_offsets, dtype=np.int64),
        "br_sigma_e_s": (
            np.concatenate(br_sig_parts) if br_sig_parts else np.empty(0, dtype=np.float64)
        ),
        "br_psi_rad": (
            np.concatenate(br_psi_parts) if br_psi_parts else np.empty(0, dtype=np.float64)
        ),
        "br_rej_phot": (
            np.concatenate(br_rej_parts) if br_rej_parts else np.empty(0, dtype=bool)
        ),
        "br_t_tcb_safe": (
            np.concatenate(br_tcb_parts) if br_tcb_parts else np.empty(0, dtype=np.float64)
        ),
        "fa_offsets": np.asarray(fa_offsets, dtype=np.int64),
        "fa_sigma_e_s": (
            np.concatenate(fa_sig_parts) if fa_sig_parts else np.empty(0, dtype=np.float64)
        ),
        "fa_psi_rad": (
            np.concatenate(fa_psi_parts) if fa_psi_parts else np.empty(0, dtype=np.float64)
        ),
        "fa_rej_phot": (
            np.concatenate(fa_rej_parts) if fa_rej_parts else np.empty(0, dtype=bool)
        ),
        "fa_t_tcb_safe": (
            np.concatenate(fa_tcb_parts) if fa_tcb_parts else np.empty(0, dtype=np.float64)
        ),
    }
    bundle_payload = {
        "checkpoint_schema": "s0_prepared_v1",
        "run_fingerprint": str(run_fingerprint),
        "is_synthetic": bool(is_synthetic),
        "selection_attrition": dict(selection_attrition),
        "prefix_10_11_trace": dict(prefix_10_11_trace),
        "poststratification_weights": {
            str(k): float(v) for k, v in poststratification_weights.items()
        },
        "ipw_metadata": dict(ipw_metadata),
        "pair_strata": [str(s) for s in pair_strata],
        "io_stats_selection": {
            "bytes_downloaded": int(io_stats_selection["bytes_downloaded"]),
            "range_requests": int(io_stats_selection["range_requests"]),
        },
        "partition_records": [
            {
                "partition": str(r.partition),
                "source_id": str(r.source_id),
                "ra_deg": float(r.ra_deg),
                "dec_deg": float(r.dec_deg),
                "role": str(r.role),
            }
            for r in partition_records
        ],
        "pairs_meta": pairs_meta,
    }
    # Escribir primero NPZ y luego el JSON centinela de forma atomica
    _atomic_write_npz(ckpt_dir / "prepared_arrays.npz", npz_arrays)
    _atomic_write_json(ckpt_dir / "prepared_bundle.json", bundle_payload)


def _try_load_s0_checkpoint_a(
    ckpt_dir: Path,
    *,
    run_fingerprint: str,
) -> dict[str, Any] | None:
    """Carga Checkpoint A si existe e iguala `run_fingerprint`; devuelve `None` en caso contrario."""
    bundle_path = ckpt_dir / "prepared_bundle.json"
    npz_path = ckpt_dir / "prepared_arrays.npz"
    if not (bundle_path.exists() and npz_path.exists()):
        return None
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("run_fingerprint") != run_fingerprint:
        return None
    _assert_no_forbidden_flux_keys_in_ckpt(bundle)

    with np.load(npz_path, allow_pickle=False) as npz_data:
        _assert_no_forbidden_flux_keys_in_ckpt({k: 0 for k in npz_data.files})
        sampling_weights = np.asarray(npz_data["sampling_weights"], dtype=np.float64).copy()
        br_offsets = np.asarray(npz_data["br_offsets"], dtype=np.int64)
        br_sigma_all = np.asarray(npz_data["br_sigma_e_s"], dtype=np.float64)
        br_psi_all = np.asarray(npz_data["br_psi_rad"], dtype=np.float64)
        br_rej_all = np.asarray(npz_data["br_rej_phot"], dtype=bool)
        br_tcb_all = np.asarray(npz_data["br_t_tcb_safe"], dtype=np.float64)
        fa_offsets = np.asarray(npz_data["fa_offsets"], dtype=np.int64)
        fa_sigma_all = np.asarray(npz_data["fa_sigma_e_s"], dtype=np.float64)
        fa_psi_all = np.asarray(npz_data["fa_psi_rad"], dtype=np.float64)
        fa_rej_all = np.asarray(npz_data["fa_rej_phot"], dtype=bool)
        fa_tcb_all = np.asarray(npz_data["fa_t_tcb_safe"], dtype=np.float64)

    is_synth = bool(bundle.get("is_synthetic", False))
    physical_pairs: list[dict[str, Any]] = []
    prepared_pairs: list[dict[str, Any]] = []

    for idx_p, p_meta in enumerate(bundle["pairs_meta"]):
        phys_id = str(p_meta["physical_pair_id"])
        phys_entry: dict[str, Any] = {
            "physical_pair_id": phys_id,
            "gs_key": str(p_meta["gs_key"]),
            "is_cross_shard_pair": bool(p_meta["is_cross_shard_pair"]),
            "is_oversampled_critical_cell": bool(p_meta["is_oversampled_critical_cell"]),
            "is_from_10_11": bool(p_meta["is_from_10_11"]),
            "sampling_weight": float(p_meta["sampling_weight"]),
        }
        comp_prepped: dict[str, dict[str, Any]] = {}
        for role_name in ("brighter", "fainter"):
            cm = p_meta[role_name]
            extra_nbs = tuple(
                GaiaNeighbor(
                    neighbor_id=str(nb["neighbor_id"]),
                    sep_arcsec=float(nb["sep_arcsec"]),
                    pa_rad=float(nb["pa_rad"]),
                    g_mag=float(nb["g_mag"]),
                    is_synthetic=bool(nb["is_synthetic"]),
                )
                for nb in cm["extra_neighbors"]
            )
            comp_dict: dict[str, Any] = {
                "source_id": str(cm["source_id"]),
                "neighbor_id": str(cm["neighbor_id"]),
                "ra_deg": float(cm["ra_deg"]),
                "dec_deg": float(cm["dec_deg"]),
                "galactic_b_deg": float(cm["galactic_b_deg"]),
                "ecliptic_lat_deg": float(cm["ecliptic_lat_deg"]),
                "sep_arcsec": float(cm["sep_arcsec"]),
                "pa_rad": float(cm["pa_rad"]),
                "g_mag_star": float(cm["g_mag_star"]),
                "g_mag_neighbor": float(cm["g_mag_neighbor"]),
                "f0_ref_e_s": float(cm["f0_ref_e_s"]),
                "sector_tess_ref": int(cm["sector_tess_ref"]),
                "extra_neighbors": extra_nbs,
            }
            phys_entry[role_name] = comp_dict

            if role_name == "brighter":
                a0, a1 = int(br_offsets[idx_p]), int(br_offsets[idx_p + 1])
                sig_e = br_sigma_all[a0:a1].copy()
                psi_e = br_psi_all[a0:a1].copy()
                rej_e = br_rej_all[a0:a1].copy()
                tcb_e = br_tcb_all[a0:a1].copy()
            else:
                a0, a1 = int(fa_offsets[idx_p]), int(fa_offsets[idx_p + 1])
                sig_e = fa_sigma_all[a0:a1].copy()
                psi_e = fa_psi_all[a0:a1].copy()
                rej_e = fa_rej_all[a0:a1].copy()
                tcb_e = fa_tcb_all[a0:a1].copy()

            geom = S0PairGeometry(
                pair_id=f"{phys_id}_{role_name}",
                star_id=comp_dict["source_id"],
                neighbor_id=comp_dict["neighbor_id"],
                sep_arcsec=comp_dict["sep_arcsec"],
                pa_rad=comp_dict["pa_rad"],
                g_mag_star=comp_dict["g_mag_star"],
                g_mag_neighbor=comp_dict["g_mag_neighbor"],
                extra_neighbors=extra_nbs,
                is_synthetic=is_synth,
            )
            comp_prepped[role_name] = {
                "comp": comp_dict,
                "geom": geom,
                "g_flux_err": sig_e,
                "psi_rad": psi_e,
                "rej_phot": rej_e,
                "t_tcb_safe": tcb_e,
                "sec_ref": int(cm["sector_tess_ref"]),
                "cad_label": str(cm["cad_label"]),
                "t_exp_d": float(cm["t_exp_d"]),
                "sec_mid_btjd": float(cm["sec_mid_btjd"]),
            }

        physical_pairs.append(phys_entry)
        prepared_pairs.append(
            {
                "phys": phys_entry,
                "brighter": comp_prepped["brighter"],
                "fainter": comp_prepped["fainter"],
            }
        )

    part_records = [
        PartitionRecord(
            partition=str(r["partition"]),
            source_id=str(r["source_id"]),
            ra_deg=float(r["ra_deg"]),
            dec_deg=float(r["dec_deg"]),
            role=str(r["role"]),  # type: ignore[arg-type]
        )
        for r in bundle.get("partition_records", [])
    ]

    return {
        "physical_pairs": physical_pairs,
        "prepared_pairs": prepared_pairs,
        "selection_attrition": dict(bundle["selection_attrition"]),
        "prefix_10_11_trace": dict(bundle["prefix_10_11_trace"]),
        "poststratification_weights": {
            str(k): float(v) for k, v in bundle["poststratification_weights"].items()
        },
        "ipw_metadata": dict(bundle["ipw_metadata"]),
        "sampling_weights": sampling_weights,
        "pair_strata": [str(s) for s in bundle["pair_strata"]],
        "io_stats_selection": {
            "bytes_downloaded": int(bundle["io_stats_selection"]["bytes_downloaded"]),
            "range_requests": int(bundle["io_stats_selection"]["range_requests"]),
        },
        "partition_records": part_records,
    }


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
    min_mid_b_pairs: int = 50,
    min_high_b_pairs: int = 50,
    min_critical_cell_pairs: int | None = None,
    m_t0: int = 16,
    m_phase: int = 50,
    n_mc: int = 200,
    n_boot: int = 2000,
    run_sensitivity_matrix: bool = True,
    sensitivity_specs: Sequence[Mapping[str, Any]] | None = None,
    stratum_population_weights: Mapping[str, float] | None = None,
    seed: int = 20260702,
    use_tess_point: bool | None = None,
    external_partition_records: Sequence[PartitionRecord] = (),
    constants: C1Constants = C1Constants(),
    is_synthetic: bool = False,
    verbose: bool = True,
    n_workers: int = 1,
    checkpoint_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Ejecuta Etapa B2 (Pre-prueba S0 sin flujos) en `S_dev` tras verificar la compuerta B1."""
    if max_physical_pairs < 1:
        raise ValueError("max_physical_pairs debe ser >= 1.")
    if (
        isinstance(n_workers, bool)
        or not isinstance(n_workers, (int, np.integer))
        or int(n_workers) < 1
    ):
        raise ValueError("n_workers debe ser un entero >= 1.")
    n_workers_int = int(n_workers)
    t0_run = time.perf_counter()

    eff_min_critical_cell_pairs = (
        0
        if (min_critical_cell_pairs is None and is_synthetic)
        else int(
            constants.s0_critical_cell_min_pairs
            if min_critical_cell_pairs is None
            else min_critical_cell_pairs
        )
    )

    # 1. Compuerta dura B1 -> B2 y verificacion SHA-256 del manifiesto
    _, frozen_rule = _verify_b1_gate_for_s0(
        b1_validation_json_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    manifest = load_and_verify_partition_manifest(
        manifest_path,
        expected_sha256=expected_manifest_sha256,
    )
    manifest_sha_s0 = manifest.compute_sha256()
    frozen_rule_sha_s0 = frozen_rule.compute_sha256()
    run_fingerprint = _compute_s0_run_fingerprint(
        manifest_sha=manifest_sha_s0,
        frozen_rule_sha=frozen_rule_sha_s0,
        max_physical_pairs=int(max_physical_pairs),
        min_low_b_pairs=int(min_low_b_pairs),
        min_mid_b_pairs=int(min_mid_b_pairs),
        min_high_b_pairs=int(min_high_b_pairs),
        eff_min_critical_cell_pairs=int(eff_min_critical_cell_pairs),
        m_t0=int(m_t0),
        m_phase=int(m_phase),
        n_mc=int(n_mc),
        n_boot=int(n_boot),
        seed=int(seed),
        noise_params=noise_params,
    )
    ckpt_run_dir: Path | None = (
        Path(checkpoint_dir) / f"s0_ckpt_{run_fingerprint[:16]}"
        if checkpoint_dir is not None
        else None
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
        ckpt_a = (
            _try_load_s0_checkpoint_a(ckpt_run_dir, run_fingerprint=run_fingerprint)
            if ckpt_run_dir is not None
            else None
        )

        if ckpt_a is not None:
            if external_partition_records:
                validate_partition_disjointness(
                    [*ckpt_a["partition_records"], *external_partition_records],
                    guard_radius_arcsec=manifest.guard_radius_arcsec,
                )
            physical_pairs = ckpt_a["physical_pairs"]
            prepared_pairs = ckpt_a["prepared_pairs"]
            selection_attrition = ckpt_a["selection_attrition"]
            prefix_10_11_trace = ckpt_a["prefix_10_11_trace"]
            poststratification_weights = ckpt_a["poststratification_weights"]
            if stratum_population_weights is not None:
                raw_post_override = {
                    str(k): float(v)
                    for k, v in stratum_population_weights.items()
                    if float(v) > 0.0
                }
                post_sum_override = float(sum(raw_post_override.values()))
                poststratification_weights = {
                    h: float(v) / post_sum_override
                    for h, v in sorted(raw_post_override.items())
                }
            ipw_metadata = ckpt_a["ipw_metadata"]
            sampling_weights = ckpt_a["sampling_weights"]
            pair_strata = ckpt_a["pair_strata"]
            io_stats_selection = ckpt_a["io_stats_selection"]
        else:
            sdev_filter = _PartitionSiliconFilter(
                manifest=manifest,
                partition="S_dev",
                use_tess_point=use_tess_point,
                require_tess_point=False,
            )
            _log_progress(
                verbose,
                "S_dev-init",
                f"Compuerta B1 verificada; filtro S_dev activo "
                f"(active_tess_point={sdev_filter.active_tess_point}) "
                f"| elapsed={time.perf_counter() - t0_run:.1f}s.",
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
                f"dtype={scan_law_index.ra_fov1_deg.dtype}) "
                f"| elapsed={time.perf_counter() - t0_run:.1f}s.",
            )

            max_sep_rad = np.deg2rad(constants.scan_mask_max_sep_arcsec / 3600.0)
            max_chord = float(2.0 * np.sin(0.5 * max_sep_rad))
            buffer_arcsec = max(3.0, float(constants.s0_cross_shard_buffer_arcsec))
            buffer_rad = np.deg2rad(buffer_arcsec / 3600.0)
            buffer_chord = float(2.0 * np.sin(0.5 * buffer_rad))
            corridor_pad_deg = (
                max(buffer_arcsec, constants.scan_mask_max_sep_arcsec) + 0.5
            ) / 3600.0

            # 2. Clasificacion de regiones en 3 estratos |b| y trazabilidad de prefijos 10*/11*
            sdev_gs_regions = active_client.list_product_regions(GAIA_SOURCE_PREFIX)
            tok_lens = {
                len(r.rstrip("/").rsplit("region=", 1)[-1])
                for r in sdev_gs_regions
                if r.rstrip("/").rsplit("region=", 1)[-1].isdigit()
            }
            is_adaptive_quadtree = len(sdev_gs_regions) > 32 and len(tok_lens) > 1

            (
                sdev_strata_lt10,
                sdev_strata_mid,
                sdev_strata_ge20,
                prefix_10_11_trace,
            ) = _partition_sdev_regions_3strata(
                active_client,
                GAIA_SOURCE_PREFIX,
                sdev_filter,
            )
            resolved_face_map: dict[str, int] = dict(
                prefix_10_11_trace.get("resolved_faces_by_token_sample", {})
            )

            if verbose:
                _log_progress(
                    True,
                    "Regions",
                    f"S_dev (3 estratos |b|): |b|<10={len(sdev_strata_lt10)}, "
                    f"10<=|b|<20={len(sdev_strata_mid)}, |b|>=20={len(sdev_strata_ge20)}, "
                    f"10*/11* detectadas={prefix_10_11_trace['n_regions_detected']} "
                    f"| elapsed={time.perf_counter() - t0_run:.1f}s.",
                )

            # Estado global de seleccion, attrition y buffer cross-shard
            selection_attrition = {
                "n_gaia_source_rows_scanned": 0,
                "n_in_sdev_corridor_padded": 0,
                "n_dropped_nonfinite_or_nonpositive_g": 0,
                "n_dropped_unreliable_g": 0,
                "n_dropped_phot_g_n_obs_le_0": 0,
                "n_candidate_pairs_in_sep_and_dg": 0,
                "n_pairs_dropped_not_on_tess_silicon": 0,
                "n_pairs_dropped_missing_epoch_photometry": {
                    "total": 0,
                    "missing_brighter": 0,
                    "missing_fainter": 0,
                    "missing_both": 0,
                },
                "n_cross_shard_pairs_found": 0,
                "n_cross_shard_pairs_deduplicated": 0,
                "n_pairs_retained_base": 0,
                "n_pairs_retained_oversampled_critical_cell": 0,
            }

            pop_counts_by_stratum: dict[str, int] = {
                "abs_b_lt_10": 0,
                "abs_b_10_to_20": 0,
                "abs_b_ge_20": 0,
            }
            pop_crit_in_high_b = 0

            physical_pairs = []
            seen_phys_ids: set[str] = set()
            partition_records_by_sid: dict[str, PartitionRecord] = {}
            n_low_b_found = 0
            n_mid_b_found = 0
            n_high_b_found = 0
            n_crit_found = 0
            n_shards_visited = 0

            per_shard_pair_cap = (
                max(25, int(max_physical_pairs) // 10)
                if (not is_synthetic and len(sdev_gs_regions) >= 2)
                else int(max_physical_pairs)
            )
            low_b_cap = (
                max(int(min_low_b_pairs), int(max_physical_pairs) // 3)
                if not is_synthetic
                else int(max_physical_pairs)
            )
            mid_b_cap = (
                max(int(min_mid_b_pairs), int(max_physical_pairs) // 3)
                if not is_synthetic
                else int(max_physical_pairs)
            )
            high_b_cap = (
                max(int(min_high_b_pairs), int(max_physical_pairs) - low_b_cap - mid_b_cap)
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

            # Buffer acumulado de estrellas de frontera para busqueda cross-shard
            buf_sid: list[np.ndarray] = []
            buf_ra: list[np.ndarray] = []
            buf_dec: list[np.ndarray] = []
            buf_gmag: list[np.ndarray] = []
            buf_gflux: list[np.ndarray] = []
            buf_strict_corr: list[np.ndarray] = []
            buf_xyz: list[np.ndarray] = []
            buf_gal_b: list[np.ndarray] = []
            buf_gs_key: list[list[str]] = []

            buf_tree_cache: cKDTree | None = None
            buf_arrays_cache: dict[str, Any] | None = None

            def _get_buffer_state() -> tuple[cKDTree | None, dict[str, Any] | None]:
                nonlocal buf_tree_cache, buf_arrays_cache
                if not buf_sid:
                    return None, None
                if buf_tree_cache is None or buf_arrays_cache is None:
                    all_xyz = np.vstack(buf_xyz)
                    buf_tree_cache = cKDTree(all_xyz)
                    buf_arrays_cache = {
                        "sid": np.concatenate(buf_sid),
                        "ra": np.concatenate(buf_ra),
                        "dec": np.concatenate(buf_dec),
                        "gmag": np.concatenate(buf_gmag),
                        "gflux": np.concatenate(buf_gflux),
                        "strict_corr": np.concatenate(buf_strict_corr),
                        "xyz": all_xyz,
                        "gal_b": np.concatenate(buf_gal_b),
                        "gs_key": [k for sub in buf_gs_key for k in sub],
                    }
                return buf_tree_cache, buf_arrays_cache

            def _maybe_log_shard_progress(
                oversample_critical_only: bool,
                pairs_added: int,
            ) -> None:
                if pairs_added <= 0 and (n_shards_visited % 5 != 0):
                    return
                mb_down = float(active_client.total_bytes_downloaded) / (1024.0 * 1024.0)
                phase_lbl = "S0-oversample" if oversample_critical_only else "S0-select"
                _log_progress(
                    verbose,
                    phase_lbl,
                    f"shards={n_shards_visited} (+{pairs_added}) | pairs={len(physical_pairs)} "
                    f"| low/mid/high/crit={n_low_b_found}/{n_mid_b_found}/{n_high_b_found}/{n_crit_found} "
                    f"| downloaded={mb_down:.2f} MB "
                    f"| elapsed={time.perf_counter() - t0_run:.1f}s",
                )

            def _process_gaia_source_shard(
                gs_key: str,
                *,
                oversample_critical_only: bool,
            ) -> None:
                nonlocal buf_tree_cache, buf_arrays_cache
                nonlocal n_low_b_found, n_mid_b_found, n_high_b_found, n_crit_found
                nonlocal pop_crit_in_high_b, n_shards_visited

                n_shards_visited += 1
                pairs_before_shard = len(physical_pairs)

                tok_gs = _gs_key_region_token(gs_key)
                is_10_11_shard = tok_gs.startswith(("10", "11"))
                if is_10_11_shard:
                    prefix_10_11_trace["n_shards_visited_10_11"] += 1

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
                n_rows_shard = int(gs_tbl.num_rows)
                selection_attrition["n_gaia_source_rows_scanned"] += n_rows_shard
                if n_rows_shard == 0:
                    del gs_tbl
                    _maybe_log_shard_progress(oversample_critical_only, 0)
                    return

                raw_sid = gs_tbl["source_id"].to_numpy(zero_copy_only=False)
                ra_all = _to_f64_clean(gs_tbl["ra"])
                dec_all = _to_f64_clean(gs_tbl["dec"])
                gmag_all = _to_f64_clean(gs_tbl["phot_g_mean_mag"])
                gflux_all = _to_f64_clean(gs_tbl["phot_g_mean_flux"])
                unrel_all = (
                    _to_bool_clean(gs_tbl[unrel_col])
                    if (unrel_col is not None and unrel_col in gs_tbl.column_names)
                    else np.zeros(n_rows_shard, dtype=bool)
                )
                gnobs_all = (
                    _to_f64_clean(gs_tbl["phot_g_n_obs"])
                    if "phot_g_n_obs" in gs_tbl.column_names
                    else np.full(n_rows_shard, 20.0, dtype=np.float64)
                )
                del gs_tbl

                padded_corr = sdev_filter.corridor_mask(
                    ra_all, dec_all, padding_deg=corridor_pad_deg
                )
                selection_attrition["n_in_sdev_corridor_padded"] += int(np.sum(padded_corr))

                finite_pos_g = (
                    np.isfinite(gmag_all) & np.isfinite(gflux_all) & (gflux_all > 0.0)
                )
                m_after_pad = padded_corr
                selection_attrition["n_dropped_nonfinite_or_nonpositive_g"] += int(
                    np.sum(m_after_pad & (~finite_pos_g))
                )
                m_after_g = m_after_pad & finite_pos_g
                selection_attrition["n_dropped_unreliable_g"] += int(
                    np.sum(m_after_g & unrel_all)
                )
                m_after_unrel = m_after_g & (~unrel_all)
                nobs_ok = np.isfinite(gnobs_all) & (gnobs_all > 0.0)
                selection_attrition["n_dropped_phot_g_n_obs_le_0"] += int(
                    np.sum(m_after_unrel & (~nobs_ok))
                )
                valid_cat = m_after_unrel & nobs_ok
                n_valid = int(np.sum(valid_cat))
                if n_valid == 0:
                    _maybe_log_shard_progress(oversample_critical_only, 0)
                    return

                sid_v = raw_sid[valid_cat]
                ra_v = ra_all[valid_cat]
                dec_v = dec_all[valid_cat]
                gmag_v = gmag_all[valid_cat]
                gflux_v = gflux_all[valid_cat]
                strict_corr_v = sdev_filter.corridor_mask(ra_v, dec_v, padding_deg=0.0)
                xyz_v = _unit_vectors_3d(ra_v, dec_v)
                gal_b_pre = icrs_to_galactic_lat_deg(ra_v, dec_v)
                tree = cKDTree(xyz_v)

                # Candidatos intra-shard y cross-shard en formato unificado:
                # (is_cross, idx_a, idx_b, sep_ab)
                # donde idx_a es siempre en shard actual; si is_cross=False idx_b es en shard actual,
                # si is_cross=True idx_b es en buf_arrays_cache.
                pre_pairs: list[tuple[bool, int, int, float]] = []

                if n_valid >= 2 and int(np.sum(strict_corr_v)) >= 2:
                    cand_intra = tree.query_pairs(
                        r=max_chord * (1.0 + 1e-6), output_type="ndarray"
                    )
                    for i_a, i_b in cand_intra.tolist():
                        if not (strict_corr_v[i_a] and strict_corr_v[i_b]):
                            continue
                        if (
                            abs(float(gmag_v[i_a]) - float(gmag_v[i_b]))
                            > constants.scan_mask_neighbor_delta_g_max
                        ):
                            continue
                        sep_ab_arr, _ = compute_pair_sep_and_pa_rad(
                            ra_v[i_a], dec_v[i_a], ra_v[i_b], dec_v[i_b]
                        )
                        sep_ab = float(sep_ab_arr)
                        if (
                            constants.gaia_min_sep_arcsec
                            <= sep_ab
                            <= constants.scan_mask_max_sep_arcsec
                        ):
                            pre_pairs.append((False, int(i_a), int(i_b), sep_ab))

                buf_tree, buf_arrs = _get_buffer_state()
                if buf_tree is not None and buf_arrs is not None:
                    cross_matches = tree.query_ball_tree(
                        buf_tree, r=buffer_chord * (1.0 + 1e-6)
                    )
                    for i_curr, j_list in enumerate(cross_matches):
                        if not j_list or not strict_corr_v[i_curr]:
                            continue
                        for j_buf in j_list:
                            if not buf_arrs["strict_corr"][j_buf]:
                                continue
                            if str(sid_v[i_curr].item()) == str(buf_arrs["sid"][j_buf].item()):
                                continue
                            if (
                                abs(float(gmag_v[i_curr]) - float(buf_arrs["gmag"][j_buf]))
                                > constants.scan_mask_neighbor_delta_g_max
                            ):
                                continue
                            sep_ab_arr, _ = compute_pair_sep_and_pa_rad(
                                ra_v[i_curr],
                                dec_v[i_curr],
                                buf_arrs["ra"][j_buf],
                                buf_arrs["dec"][j_buf],
                            )
                            sep_ab = float(sep_ab_arr)
                            if (
                                constants.gaia_min_sep_arcsec
                                <= sep_ab
                                <= constants.scan_mask_max_sep_arcsec
                            ):
                                pre_pairs.append((True, int(i_curr), int(j_buf), sep_ab))

                selection_attrition["n_candidate_pairs_in_sep_and_dg"] += len(pre_pairs)

                # Poda temprana en sobremuestreo de celda critica ANTES de tess-point
                if oversample_critical_only and pre_pairs:
                    pruned_pre_pairs: list[tuple[bool, int, int, float]] = []
                    for is_cross, i_a, i_b, sep_ab in pre_pairs:
                        if sep_ab >= 1.20:
                            continue
                        gmag_a = float(gmag_v[i_a])
                        sid_a_s = str(sid_v[i_a].item())
                        if is_cross:
                            assert buf_arrs is not None
                            gmag_b = float(buf_arrs["gmag"][i_b])
                            sid_b_s = str(buf_arrs["sid"][i_b].item())
                            gal_b_b = float(buf_arrs["gal_b"][i_b])
                        else:
                            gmag_b = float(gmag_v[i_b])
                            sid_b_s = str(sid_v[i_b].item())
                            gal_b_b = float(gal_b_pre[i_b])
                        br_gal_b = (
                            float(gal_b_pre[i_a])
                            if (gmag_a, sid_a_s) <= (gmag_b, sid_b_s)
                            else gal_b_b
                        )
                        if abs(br_gal_b) < 20.0:
                            continue
                        pruned_pre_pairs.append((is_cross, i_a, i_b, sep_ab))
                    pre_pairs = pruned_pre_pairs

                shard_phys_entries: list[dict[str, Any]] = []
                sids_by_gs_key: dict[str, list[Any]] = {}

                if pre_pairs:
                    tp_checked = np.zeros(n_valid, dtype=bool)
                    in_sdev_v = np.zeros(n_valid, dtype=bool)
                    sec_ref_v = np.zeros(n_valid, dtype=np.int64)

                    n_buf = int(buf_arrs["ra"].size) if buf_arrs is not None else 0
                    buf_tp_checked = np.zeros(n_buf, dtype=bool)
                    buf_in_sdev = np.zeros(n_buf, dtype=bool)
                    buf_sec_ref = np.zeros(n_buf, dtype=np.int64)

                    def _ensure_tp_curr(indices: Sequence[int]) -> None:
                        todo = sorted({int(i) for i in indices if not tp_checked[int(i)]})
                        if not todo:
                            return
                        todo_arr = np.asarray(todo, dtype=np.int64)
                        in_sub, sec_sub = sdev_filter.filter_points(
                            ra_v[todo_arr], dec_v[todo_arr]
                        )
                        in_sdev_v[todo_arr] = in_sub
                        sec_ref_v[todo_arr] = sec_sub
                        tp_checked[todo_arr] = True

                    def _ensure_tp_buf(indices: Sequence[int]) -> None:
                        if buf_arrs is None:
                            return
                        todo = sorted({int(j) for j in indices if not buf_tp_checked[int(j)]})
                        if not todo:
                            return
                        todo_arr = np.asarray(todo, dtype=np.int64)
                        in_sub, sec_sub = sdev_filter.filter_points(
                            buf_arrs["ra"][todo_arr], buf_arrs["dec"][todo_arr]
                        )
                        buf_in_sdev[todo_arr] = in_sub
                        buf_sec_ref[todo_arr] = sec_sub
                        buf_tp_checked[todo_arr] = True

                    shard_low_added = 0
                    shard_mid_added = 0
                    shard_high_added = 0
                    shard_crit_added = 0
                    tp_pair_batch = max(per_shard_pair_cap * 3, 64)

                    for b_start in range(0, len(pre_pairs), tp_pair_batch):
                        if (not oversample_critical_only) and len(shard_phys_entries) >= per_shard_pair_cap:
                            break
                        batch_pairs = pre_pairs[b_start : b_start + tp_pair_batch]
                        curr_idxs = [
                            i_a for _, i_a, _, _ in batch_pairs
                        ] + [
                            i_b for is_c, _, i_b, _ in batch_pairs if not is_c
                        ]
                        buf_idxs = [i_b for is_c, _, i_b, _ in batch_pairs if is_c]
                        _ensure_tp_curr(curr_idxs)
                        if buf_idxs:
                            _ensure_tp_buf(buf_idxs)

                        for is_cross, i_a, i_b, sep_ab in batch_pairs:
                            if (not oversample_critical_only) and len(shard_phys_entries) >= per_shard_pair_cap:
                                break

                            on_silicon = (
                                bool(in_sdev_v[i_a] and buf_in_sdev[i_b])
                                if is_cross
                                else bool(in_sdev_v[i_a] and in_sdev_v[i_b])
                            )
                            if not on_silicon:
                                selection_attrition["n_pairs_dropped_not_on_tess_silicon"] += 1
                                continue

                            def _star_dict(from_buf: bool, idx: int) -> dict[str, Any]:
                                if from_buf:
                                    assert buf_arrs is not None
                                    return {
                                        "raw_sid": buf_arrs["sid"][idx].item(),
                                        "sid_str": str(buf_arrs["sid"][idx].item()),
                                        "ra": float(buf_arrs["ra"][idx]),
                                        "dec": float(buf_arrs["dec"][idx]),
                                        "gmag": float(buf_arrs["gmag"][idx]),
                                        "gflux": float(buf_arrs["gflux"][idx]),
                                        "gal_b": float(buf_arrs["gal_b"][idx]),
                                        "sec_ref": int(buf_sec_ref[idx]),
                                        "xyz": buf_arrs["xyz"][idx],
                                        "gs_key": buf_arrs["gs_key"][idx],
                                    }
                                return {
                                    "raw_sid": sid_v[idx].item(),
                                    "sid_str": str(sid_v[idx].item()),
                                    "ra": float(ra_v[idx]),
                                    "dec": float(dec_v[idx]),
                                    "gmag": float(gmag_v[idx]),
                                    "gflux": float(gflux_v[idx]),
                                    "gal_b": float(gal_b_pre[idx]),
                                    "sec_ref": int(sec_ref_v[idx]),
                                    "xyz": xyz_v[idx],
                                    "gs_key": gs_key,
                                }

                            st_a = _star_dict(False, i_a)
                            st_b = _star_dict(is_cross, i_b)
                            if (st_a["gmag"], st_a["sid_str"]) <= (st_b["gmag"], st_b["sid_str"]):
                                st_br, st_fa = st_a, st_b
                            else:
                                st_br, st_fa = st_b, st_a

                            phys_id = f"GDR4_S0_{st_br['sid_str']}_{st_fa['sid_str']}"
                            if phys_id in seen_phys_ids:
                                if is_cross:
                                    selection_attrition["n_cross_shard_pairs_deduplicated"] += 1
                                continue

                            b_pair = float(st_br["gal_b"])
                            b_stratum = _galactic_b_stratum(b_pair)
                            is_crit = _is_critical_cell_pair(sep_ab, b_pair)

                            if not oversample_critical_only:
                                pop_counts_by_stratum[b_stratum] += 1
                                if is_crit:
                                    pop_crit_in_high_b += 1

                            if oversample_critical_only:
                                if not is_crit:
                                    continue
                                if (n_crit_found + shard_crit_added) >= eff_min_critical_cell_pairs:
                                    continue
                            else:
                                if not is_synthetic:
                                    if b_stratum == "abs_b_lt_10" and (n_low_b_found + shard_low_added) >= low_b_cap:
                                        continue
                                    if b_stratum == "abs_b_10_to_20" and (n_mid_b_found + shard_mid_added) >= mid_b_cap:
                                        continue
                                    if b_stratum == "abs_b_ge_20" and (n_high_b_found + shard_high_added) >= high_b_cap:
                                        continue
                                if len(physical_pairs) + len(shard_phys_entries) >= int(max_physical_pairs):
                                    need_low = (not is_synthetic) and ((n_low_b_found + shard_low_added) < int(min_low_b_pairs))
                                    need_mid = (not is_synthetic) and ((n_mid_b_found + shard_mid_added) < int(min_mid_b_pairs))
                                    need_high = (not is_synthetic) and ((n_high_b_found + shard_high_added) < int(min_high_b_pairs))
                                    if not (
                                        (need_low and b_stratum == "abs_b_lt_10")
                                        or (need_mid and b_stratum == "abs_b_10_to_20")
                                        or (need_high and b_stratum == "abs_b_ge_20")
                                    ):
                                        continue

                            def _build_extra_nbs_for(
                                st_self: dict[str, Any], st_partner: dict[str, Any]
                            ) -> tuple[GaiaNeighbor, ...]:
                                extras: list[GaiaNeighbor] = []
                                seen_nb_ids: set[str] = {st_self["sid_str"], st_partner["sid_str"]}

                                ball_curr = tree.query_ball_point(
                                    st_self["xyz"], r=max_chord * (1.0 + 1e-6)
                                )
                                _ensure_tp_curr(ball_curr)
                                for idx_m in ball_curr:
                                    m_str = str(sid_v[idx_m].item())
                                    if m_str in seen_nb_ids:
                                        continue
                                    sep_m_arr, pa_m_arr = compute_pair_sep_and_pa_rad(
                                        st_self["ra"], st_self["dec"], ra_v[idx_m], dec_v[idx_m]
                                    )
                                    sep_m = float(sep_m_arr)
                                    if sep_m < constants.scan_mask_max_sep_arcsec and (
                                        float(gmag_v[idx_m])
                                        <= float(st_self["gmag"]) + constants.scan_mask_neighbor_delta_g_max
                                    ):
                                        seen_nb_ids.add(m_str)
                                        extras.append(
                                            GaiaNeighbor(
                                                neighbor_id=m_str,
                                                sep_arcsec=sep_m,
                                                pa_rad=float(pa_m_arr),
                                                g_mag=float(gmag_v[idx_m]),
                                                is_synthetic=bool(is_synthetic),
                                            )
                                        )
                                        if in_sdev_v[idx_m]:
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

                                if buf_tree is not None and buf_arrs is not None:
                                    ball_buf = buf_tree.query_ball_point(
                                        st_self["xyz"], r=max_chord * (1.0 + 1e-6)
                                    )
                                    _ensure_tp_buf(ball_buf)
                                    for idx_m in ball_buf:
                                        m_str = str(buf_arrs["sid"][idx_m].item())
                                        if m_str in seen_nb_ids:
                                            continue
                                        sep_m_arr, pa_m_arr = compute_pair_sep_and_pa_rad(
                                            st_self["ra"],
                                            st_self["dec"],
                                            buf_arrs["ra"][idx_m],
                                            buf_arrs["dec"][idx_m],
                                        )
                                        sep_m = float(sep_m_arr)
                                        if sep_m < constants.scan_mask_max_sep_arcsec and (
                                            float(buf_arrs["gmag"][idx_m])
                                            <= float(st_self["gmag"]) + constants.scan_mask_neighbor_delta_g_max
                                        ):
                                            seen_nb_ids.add(m_str)
                                            extras.append(
                                                GaiaNeighbor(
                                                    neighbor_id=m_str,
                                                    sep_arcsec=sep_m,
                                                    pa_rad=float(pa_m_arr),
                                                    g_mag=float(buf_arrs["gmag"][idx_m]),
                                                    is_synthetic=bool(is_synthetic),
                                                )
                                            )
                                            if buf_in_sdev[idx_m]:
                                                partition_records_by_sid.setdefault(
                                                    m_str,
                                                    PartitionRecord(
                                                        partition="S_dev",
                                                        source_id=m_str,
                                                        ra_deg=float(buf_arrs["ra"][idx_m]),
                                                        dec_deg=float(buf_arrs["dec"][idx_m]),
                                                        role="k_neighbor",
                                                    ),
                                                )
                                return tuple(extras)

                            _, pa_br_rad = compute_pair_sep_and_pa_rad(
                                st_br["ra"], st_br["dec"], st_fa["ra"], st_fa["dec"]
                            )
                            sep_fa_arr, pa_fa_rad = compute_pair_sep_and_pa_rad(
                                st_fa["ra"], st_fa["dec"], st_br["ra"], st_br["dec"]
                            )

                            seen_phys_ids.add(phys_id)
                            if b_stratum == "abs_b_lt_10":
                                shard_low_added += 1
                            elif b_stratum == "abs_b_10_to_20":
                                shard_mid_added += 1
                            else:
                                shard_high_added += 1
                            if is_crit:
                                shard_crit_added += 1

                            partition_records_by_sid[st_br["sid_str"]] = PartitionRecord(
                                partition="S_dev",
                                source_id=st_br["sid_str"],
                                ra_deg=st_br["ra"],
                                dec_deg=st_br["dec"],
                                role="target",
                            )
                            partition_records_by_sid[st_fa["sid_str"]] = PartitionRecord(
                                partition="S_dev",
                                source_id=st_fa["sid_str"],
                                ra_deg=st_fa["ra"],
                                dec_deg=st_fa["dec"],
                                role="target",
                            )

                            sids_by_gs_key.setdefault(st_br["gs_key"], []).append(st_br["raw_sid"])
                            sids_by_gs_key.setdefault(st_fa["gs_key"], []).append(st_fa["raw_sid"])

                            _, ecl_lat_br = icrs_to_ecliptic_lon_lat_deg(
                                np.array([st_br["ra"]], dtype=np.float64),
                                np.array([st_br["dec"]], dtype=np.float64),
                            )
                            _, ecl_lat_fa = icrs_to_ecliptic_lon_lat_deg(
                                np.array([st_fa["ra"]], dtype=np.float64),
                                np.array([st_fa["dec"]], dtype=np.float64),
                            )

                            shard_phys_entries.append(
                                {
                                    "physical_pair_id": phys_id,
                                    "gs_key": gs_key,
                                    "is_cross_shard_pair": bool(is_cross),
                                    "is_oversampled_critical_cell": bool(oversample_critical_only),
                                    "is_from_10_11": bool(
                                        _gs_key_region_token(st_br["gs_key"]).startswith(("10", "11"))
                                        or _gs_key_region_token(st_fa["gs_key"]).startswith(("10", "11"))
                                    ),
                                    "brighter": {
                                        "raw_sid": st_br["raw_sid"],
                                        "source_id": st_br["sid_str"],
                                        "neighbor_id": st_fa["sid_str"],
                                        "ra_deg": st_br["ra"],
                                        "dec_deg": st_br["dec"],
                                        "galactic_b_deg": st_br["gal_b"],
                                        "ecliptic_lat_deg": float(ecl_lat_br[0]),
                                        "sep_arcsec": sep_ab,
                                        "pa_rad": float(pa_br_rad),
                                        "g_mag_star": st_br["gmag"],
                                        "g_mag_neighbor": st_fa["gmag"],
                                        "f0_ref_e_s": st_br["gflux"],
                                        "sector_tess_ref": st_br["sec_ref"],
                                        "extra_neighbors": _build_extra_nbs_for(st_br, st_fa),
                                    },
                                    "fainter": {
                                        "raw_sid": st_fa["raw_sid"],
                                        "source_id": st_fa["sid_str"],
                                        "neighbor_id": st_br["sid_str"],
                                        "ra_deg": st_fa["ra"],
                                        "dec_deg": st_fa["dec"],
                                        "galactic_b_deg": st_fa["gal_b"],
                                        "ecliptic_lat_deg": float(ecl_lat_fa[0]),
                                        "sep_arcsec": float(sep_fa_arr),
                                        "pa_rad": float(pa_fa_rad),
                                        "g_mag_star": st_fa["gmag"],
                                        "g_mag_neighbor": st_br["gmag"],
                                        "f0_ref_e_s": st_fa["gflux"],
                                        "sector_tess_ref": st_fa["sec_ref"],
                                        "extra_neighbors": _build_extra_nbs_for(st_fa, st_br),
                                    },
                                }
                            )

                    if shard_phys_entries:
                        ep_by_sid: dict[Any, dict[str, np.ndarray]] = {}
                        for k_gs, sids_list in sids_by_gs_key.items():
                            ep_comp = active_client.find_companion_keys(
                                EPOCH_PHOTOMETRY_PREFIX, k_gs
                            )
                            target_ep_sids = np.asarray(sorted(set(sids_list)))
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
                                            ep_by_sid[s_unique] = {
                                                k: v[m_s] for k, v in norm_e.items()
                                            }
                                        else:
                                            ep_by_sid[s_unique] = {
                                                k: np.concatenate((prev[k], v[m_s]))
                                                for k, v in norm_e.items()
                                            }
                                    del norm_e, ep_rg

                        miss_dict = selection_attrition["n_pairs_dropped_missing_epoch_photometry"]
                        for entry in shard_phys_entries:
                            has_br = entry["brighter"]["raw_sid"] in ep_by_sid
                            has_fa = entry["fainter"]["raw_sid"] in ep_by_sid
                            if has_br and has_fa:
                                entry["brighter"]["epochs"] = ep_by_sid[entry["brighter"]["raw_sid"]]
                                entry["fainter"]["epochs"] = ep_by_sid[entry["fainter"]["raw_sid"]]
                                physical_pairs.append(entry)
                                b_str = _galactic_b_stratum(entry["brighter"]["galactic_b_deg"])
                                if b_str == "abs_b_lt_10":
                                    n_low_b_found += 1
                                elif b_str == "abs_b_10_to_20":
                                    n_mid_b_found += 1
                                else:
                                    n_high_b_found += 1
                                if _is_critical_cell_pair(
                                    entry["brighter"]["sep_arcsec"],
                                    entry["brighter"]["galactic_b_deg"],
                                ):
                                    n_crit_found += 1
                                if entry["is_cross_shard_pair"]:
                                    selection_attrition["n_cross_shard_pairs_found"] += 1
                                if entry["is_from_10_11"]:
                                    prefix_10_11_trace["n_pairs_found_in_10_11"] += 1
                                if entry["is_oversampled_critical_cell"]:
                                    selection_attrition["n_pairs_retained_oversampled_critical_cell"] += 1
                                else:
                                    selection_attrition["n_pairs_retained_base"] += 1
                            else:
                                miss_dict["total"] += 1
                                if (not has_br) and (not has_fa):
                                    miss_dict["missing_both"] += 1
                                elif not has_br:
                                    miss_dict["missing_brighter"] += 1
                                else:
                                    miss_dict["missing_fainter"] += 1

                # Retener estrellas de frontera del shard actual en el buffer cross-shard
                b_mask = _extract_boundary_star_mask(
                    ra_v,
                    dec_v,
                    gs_key,
                    buffer_arcsec,
                    is_adaptive=is_adaptive_quadtree,
                    resolved_face_by_token=resolved_face_map,
                )
                if np.any(b_mask):
                    buf_sid.append(sid_v[b_mask])
                    buf_ra.append(ra_v[b_mask])
                    buf_dec.append(dec_v[b_mask])
                    buf_gmag.append(gmag_v[b_mask])
                    buf_gflux.append(gflux_v[b_mask])
                    buf_strict_corr.append(strict_corr_v[b_mask])
                    buf_xyz.append(xyz_v[b_mask])
                    buf_gal_b.append(gal_b_pre[b_mask])
                    buf_gs_key.append([gs_key] * int(np.sum(b_mask)))
                    buf_tree_cache = None
                    buf_arrays_cache = None

                _maybe_log_shard_progress(
                    oversample_critical_only,
                    len(physical_pairs) - pairs_before_shard,
                )

            # Iterador round-robin sobre los 3 estratos |b|
            it_lt10 = _lazy_region_shard_keys(active_client, sdev_strata_lt10)
            it_mid = _lazy_region_shard_keys(active_client, sdev_strata_mid)
            it_ge20 = _lazy_region_shard_keys(active_client, sdev_strata_ge20)
            has_any_strata = bool(sdev_strata_lt10 or sdev_strata_mid or sdev_strata_ge20)

            if not has_any_strata:
                for gs_key in active_client.list_parquet_keys(GAIA_SOURCE_PREFIX):
                    _process_gaia_source_shard(gs_key, oversample_critical_only=False)
                    if len(physical_pairs) >= int(max_physical_pairs):
                        break
            else:
                lt_alive = len(sdev_strata_lt10) > 0
                mid_alive = len(sdev_strata_mid) > 0
                ge_alive = len(sdev_strata_ge20) > 0
                while lt_alive or mid_alive or ge_alive:
                    progressed = False
                    if lt_alive and (is_synthetic or n_low_b_found < low_b_cap):
                        nxt = next(it_lt10, None)
                        if nxt is None:
                            lt_alive = False
                        else:
                            progressed = True
                            _process_gaia_source_shard(nxt, oversample_critical_only=False)
                    if mid_alive and (is_synthetic or n_mid_b_found < mid_b_cap):
                        nxt = next(it_mid, None)
                        if nxt is None:
                            mid_alive = False
                        else:
                            progressed = True
                            _process_gaia_source_shard(nxt, oversample_critical_only=False)
                    if ge_alive and (is_synthetic or n_high_b_found < high_b_cap):
                        nxt = next(it_ge20, None)
                        if nxt is None:
                            ge_alive = False
                        else:
                            progressed = True
                            _process_gaia_source_shard(nxt, oversample_critical_only=False)

                    strata_ok = is_synthetic or (
                        n_low_b_found >= int(min_low_b_pairs)
                        and n_mid_b_found >= int(min_mid_b_pairs)
                        and n_high_b_found >= int(min_high_b_pairs)
                    )
                    if len(physical_pairs) >= int(max_physical_pairs) and strata_ok:
                        break
                    if not progressed:
                        break

                # Fase de sobremuestreo estratificado de la celda critica [0.80", 1.20") x |b| >= 20 deg
                if eff_min_critical_cell_pairs > 0 and n_crit_found < eff_min_critical_cell_pairs:
                    while ge_alive and n_crit_found < eff_min_critical_cell_pairs:
                        nxt = next(it_ge20, None)
                        if nxt is None:
                            ge_alive = False
                            break
                        _process_gaia_source_shard(nxt, oversample_critical_only=True)

            if not physical_pairs:
                raise RuntimeError(
                    "No se encontraron pares validos en [0.80\", 2.5\"] con series de epocas en S_dev."
                )

            validate_partition_disjointness(
                [*partition_records_by_sid.values(), *external_partition_records],
                guard_radius_arcsec=manifest.guard_radius_arcsec,
            )

            # 3. Pesos inversos (IPW) para celda critica y pesos de post-estratificacion
            n_base_crit = sum(
                1
                for p in physical_pairs
                if (not p["is_oversampled_critical_cell"])
                and _is_critical_cell_pair(
                    p["brighter"]["sep_arcsec"], p["brighter"]["galactic_b_deg"]
                )
            )
            n_over_crit = sum(1 for p in physical_pairs if p["is_oversampled_critical_cell"])
            n_tot_crit = n_base_crit + n_over_crit
            ipw_fallback_used = False
            if n_over_crit > 0:
                if n_base_crit > 0:
                    crit_ipw = float(n_base_crit) / float(n_tot_crit)
                else:
                    ipw_fallback_used = True
                    pop_hi = max(int(pop_counts_by_stratum["abs_b_ge_20"]), 1)
                    crit_ipw = (
                        float(pop_crit_in_high_b) / float(pop_hi)
                        if pop_crit_in_high_b > 0
                        else (1.0 / float(n_tot_crit))
                    )
            else:
                crit_ipw = 1.0

            ipw_metadata = {
                "ipw_fallback_used": ipw_fallback_used,
                "n_base_critical_cell": n_base_crit,
                "n_oversampled_critical_cell": n_over_crit,
                "critical_cell_sampling_weight": float(crit_ipw),
            }

            sampling_weights = np.ones(len(physical_pairs), dtype=np.float64)
            pair_strata = []
            for idx_p, phys in enumerate(physical_pairs):
                is_crit = _is_critical_cell_pair(
                    phys["brighter"]["sep_arcsec"], phys["brighter"]["galactic_b_deg"]
                )
                w_p = crit_ipw if (n_over_crit > 0 and is_crit) else 1.0
                phys["sampling_weight"] = float(w_p)
                sampling_weights[idx_p] = float(w_p)
                pair_strata.append(_galactic_b_stratum(phys["brighter"]["galactic_b_deg"]))

            if stratum_population_weights is not None:
                raw_post = {
                    str(k): float(v)
                    for k, v in stratum_population_weights.items()
                    if float(v) > 0.0
                }
            else:
                present_s = sorted(set(pair_strata))
                raw_post = {
                    h: float(pop_counts_by_stratum.get(h, 0))
                    for h in present_s
                    if pop_counts_by_stratum.get(h, 0) > 0
                }
                if not raw_post:
                    raw_post = {
                        h: float(sum(1 for s in pair_strata if s == h)) for h in present_s
                    }
            post_sum = float(sum(raw_post.values()))
            poststratification_weights = {
                h: float(v) / post_sum for h, v in sorted(raw_post.items())
            }

            # 4. Pre-computar insumos geometricos y de epocas por par fisico (SIN flujos)
            prepared_pairs = []
            for phys in physical_pairs:
                phys_id = str(phys["physical_pair_id"])
                comp_prepped: dict[str, dict[str, Any]] = {}
                for role_name in ("brighter", "fainter"):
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
                    comp_prepped[role_name] = {
                        "comp": comp,
                        "geom": geom,
                        "g_flux_err": g_flux_err,
                        "psi_rad": recon.psi_rad,
                        "rej_phot": rej_phot,
                        "t_tcb_safe": t_tcb_safe,
                        "sec_ref": sec_ref,
                        "cad_label": cad_label,
                        "t_exp_d": t_exp_d,
                        "sec_mid_btjd": sec_mid_btjd,
                    }
                prepared_pairs.append(
                    {
                        "phys": phys,
                        "brighter": comp_prepped["brighter"],
                        "fainter": comp_prepped["fainter"],
                    }
                )

            io_stats_selection = {
                "bytes_downloaded": int(active_client.total_bytes_downloaded),
                "range_requests": int(active_client.total_range_requests),
            }

            if ckpt_run_dir is not None:
                _save_s0_checkpoint_a(
                    ckpt_run_dir,
                    run_fingerprint=run_fingerprint,
                    is_synthetic=bool(is_synthetic),
                    prepared_pairs=prepared_pairs,
                    selection_attrition=selection_attrition,
                    prefix_10_11_trace=prefix_10_11_trace,
                    poststratification_weights=poststratification_weights,
                    ipw_metadata=ipw_metadata,
                    sampling_weights=sampling_weights,
                    pair_strata=pair_strata,
                    io_stats_selection=io_stats_selection,
                    partition_records=list(partition_records_by_sid.values()),
                )

        use_worker_pool = (n_workers_int > 1) and (len(prepared_pairs) > 1)
        eff_workers = min(n_workers_int, len(prepared_pairs)) if use_worker_pool else 1
        _log_progress(
            verbose,
            "S0-prep",
            f"Preparacion lista: pairs={len(prepared_pairs)}, workers={eff_workers}, "
            f"ckpt_a={'hit' if ckpt_a is not None else ('saved' if ckpt_run_dir is not None else 'off')} "
            f"| downloaded={float(io_stats_selection['bytes_downloaded']) / (1024.0 * 1024.0):.2f} MB "
            f"| elapsed={time.perf_counter() - t0_run:.1f}s",
        )

        worker_pool: ProcessPoolExecutor | None = None
        prev_blas_env: dict[str, str | None] | None = None

        def _get_worker_pool() -> ProcessPoolExecutor:
            nonlocal worker_pool, prev_blas_env
            if worker_pool is None:
                prev_blas_env = {k: os.environ.get(k) for k in _BLAS_THREAD_ENV_VARS}
                for env_k in _BLAS_THREAD_ENV_VARS:
                    os.environ[env_k] = "1"
                worker_inputs = _build_s0_worker_pair_inputs(prepared_pairs)
                mp_ctx = multiprocessing.get_context("spawn")
                worker_pool = ProcessPoolExecutor(
                    max_workers=eff_workers,
                    mp_context=mp_ctx,
                    initializer=_init_s0_worker_pool,
                    initargs=(
                        worker_inputs,
                        constants,
                        int(m_t0),
                        int(m_phase),
                        int(n_mc),
                        int(seed),
                    ),
                )
            return worker_pool

        def _evaluate_all_pairs_for_spec(
            *,
            spec_noise: Level1NoiseParams,
            spec_period_d: float,
            spec_delta_g: float,
            spec_rho: float,
            spec_sigma_p_1sec_d: float,
            seed_offset: int,
        ) -> list[S0PhysicalPairMultiPhaseRecord]:
            if use_worker_pool:
                pool = _get_worker_pool()
                n_p = len(prepared_pairs)
                chunk_sz = max(
                    1, min(16, (n_p + 2 * eff_workers - 1) // (2 * eff_workers))
                )
                tasks = [
                    (
                        c_start,
                        min(n_p, c_start + chunk_sz),
                        spec_noise,
                        float(spec_period_d),
                        float(spec_delta_g),
                        float(spec_rho),
                        float(spec_sigma_p_1sec_d),
                        int(seed_offset),
                    )
                    for c_start in range(0, n_p, chunk_sz)
                ]
                ordered_recs: list[S0PhysicalPairMultiPhaseRecord | None] = [None] * n_p
                for c_start_ret, chunk_recs in pool.map(_evaluate_s0_worker_chunk, tasks):
                    for off_i, rec_i in enumerate(chunk_recs):
                        ordered_recs[c_start_ret + off_i] = rec_i
                out_parallel = [r for r in ordered_recs if r is not None]
                if len(out_parallel) != n_p:
                    raise RuntimeError(
                        f"Evaluacion paralela S0 incompleta ({len(out_parallel)}/{n_p})."
                    )
                return out_parallel

            out_recs: list[S0PhysicalPairMultiPhaseRecord] = []
            for pair_idx, prep in enumerate(prepared_pairs):
                phys = prep["phys"]
                br = prep["brighter"]
                fa = prep["fainter"]
                rec = evaluate_physical_pair_multiphase_s0(
                    physical_pair_id=str(phys["physical_pair_id"]),
                    brighter_geometry=br["geom"],
                    brighter_sigma_e_s=br["g_flux_err"],
                    brighter_scan_angle_rad=br["psi_rad"],
                    brighter_rejected_by_photometry=br["rej_phot"],
                    brighter_f0_ref_e_s=float(br["comp"]["f0_ref_e_s"]),
                    fainter_geometry=fa["geom"],
                    fainter_sigma_e_s=fa["g_flux_err"],
                    fainter_scan_angle_rad=fa["psi_rad"],
                    fainter_rejected_by_photometry=fa["rej_phot"],
                    fainter_f0_ref_e_s=float(fa["comp"]["f0_ref_e_s"]),
                    noise_params=spec_noise,
                    brighter_t_gaia_tcb_d=br["t_tcb_safe"],
                    fainter_t_gaia_tcb_d=fa["t_tcb_safe"],
                    sector_mid_btjd=float(br["sec_mid_btjd"]),
                    t_exp_tess_d=float(br["t_exp_d"]),
                    period_d=float(spec_period_d),
                    duty_cycle=CANONICAL_S0_DUTY_CYCLE,
                    sigma_t0_d=CANONICAL_S0_SIGMA_T0_D,
                    sigma_p_1sec_d=float(spec_sigma_p_1sec_d),
                    sigma_p_multisec_d=CANONICAL_S0_SIGMA_P_MULTISEC_D,
                    rho=float(spec_rho),
                    delta_g=float(spec_delta_g),
                    m_t0=int(m_t0),
                    m_phase=int(m_phase),
                    n_mc=int(n_mc),
                    seed=int(seed) + int(seed_offset) + 100 * pair_idx,
                    constants=constants,
                )
                out_recs.append(rec)
            return out_recs

        try:
            ckpt_b_path = (
                ckpt_run_dir / "canonical_summary.json"
                if ckpt_run_dir is not None
                else None
            )
            ckpt_b_data: dict[str, Any] | None = None
            parquet_ready = (pairs_parquet_path is None) or pairs_parquet_path.exists()
            if ckpt_b_path is not None and ckpt_b_path.exists() and parquet_ready:
                raw_b = json.loads(ckpt_b_path.read_text(encoding="utf-8"))
                if raw_b.get("run_fingerprint") == run_fingerprint:
                    _assert_no_forbidden_flux_keys_in_ckpt(raw_b)
                    ckpt_b_data = raw_b

            if ckpt_b_data is not None:
                global_poststrat = ckpt_b_data["global_poststrat"]
                scope_decision = ckpt_b_data["scope_decision"]
                by_separation_bin = ckpt_b_data["by_separation_bin"]
                by_galactic_lat = ckpt_b_data["by_galactic_lat"]
                critical_cell_summary = ckpt_b_data["critical_cell_summary"]
                by_sector = ckpt_b_data["by_sector"]
                by_cadence = ckpt_b_data["by_cadence"]
                by_ecliptic_lat_bin = ckpt_b_data["by_ecliptic_lat_bin"]
                by_window_class_pair = ckpt_b_data["by_window_class_pair"]
                idx_08_12 = [int(i) for i in ckpt_b_data["idx_08_12"]]
                _log_progress(
                    verbose,
                    "S0-canon",
                    f"Reanudado desde checkpoint canonico (pairs={len(prepared_pairs)}, "
                    f"pair_pass_any_1sec={scope_decision['global_pair_pass_any_1sec_point']:.4f}) "
                    f"| elapsed={time.perf_counter() - t0_run:.1f}s",
                )
            else:
                t0_canon = time.perf_counter()
                _log_progress(
                    verbose,
                    "S0-canon",
                    f"Iniciando spec canonica (pairs={len(prepared_pairs)}, m_t0={int(m_t0)}, "
                    f"n_mc={int(n_mc)}, workers={eff_workers}) "
                    f"| elapsed={t0_canon - t0_run:.1f}s",
                )
                # 5. Evaluacion canonica multi-fase (M_T0 fases estratificadas pareadas)
                canonical_records = _evaluate_all_pairs_for_spec(
                    spec_noise=noise_params,
                    spec_period_d=CANONICAL_S0_PERIOD_D,
                    spec_delta_g=constants.s0_ref_depth,
                    spec_rho=CANONICAL_S0_RHO,
                    spec_sigma_p_1sec_d=CANONICAL_S0_SIGMA_P_1SEC_D,
                    seed_offset=0,
                )

                # 6. Construir filas de s0_pairs_sdev.parquet (1 fila por componente)
                parquet_rows: list[dict[str, Any]] = []
                for prep, rec in zip(prepared_pairs, canonical_records):
                    phys = prep["phys"]
                    phys_id = str(phys["physical_pair_id"])
                    for role_name in ("brighter", "fainter"):
                        c_prep = prep[role_name]
                        comp = c_prep["comp"]
                        c_rec = rec.brighter if role_name == "brighter" else rec.fainter
                        f1 = c_rec.failure_fractions_1sec
                        fm = c_rec.failure_fractions_multisec
                        parquet_rows.append(
                            {
                                "pair_id": c_rec.pair_id,
                                "physical_pair_id": phys_id,
                                "component_role": role_name,
                                "source_id": comp["source_id"],
                                "neighbor_id": comp["neighbor_id"],
                                "sector_tess_ref": c_prep["sec_ref"],
                                "cadence_label": c_prep["cad_label"],
                                "galactic_b_deg": comp["galactic_b_deg"],
                                "ecliptic_lat_deg": comp["ecliptic_lat_deg"],
                                "sep_arcsec": comp["sep_arcsec"],
                                "pa_rad": comp["pa_rad"],
                                "g_mag_star": comp["g_mag_star"],
                                "g_mag_neighbor": comp["g_mag_neighbor"],
                                "f0_ref_e_s": comp["f0_ref_e_s"],
                                "n_extra_neighbors": len(comp["extra_neighbors"]),
                                "window_class": c_rec.window_class,
                                "sampling_weight": float(phys["sampling_weight"]),
                                "is_oversampled_critical_cell": bool(phys["is_oversampled_critical_cell"]),
                                "is_cross_shard_pair": bool(phys["is_cross_shard_pair"]),
                                "n_total": c_rec.n_total,
                                "n_valid_photometry": c_rec.n_valid_photometry,
                                "n_clean": c_rec.n_clean,
                                "in_target_sep_band": rec.in_target_sep_band,
                                "p_phase_ge_2": c_rec.p_phase_ge_2,
                                "rate_pass_1sec": c_rec.pass_rate_1sec,
                                "rate_pass_multisec": c_rec.pass_rate_multisec,
                                "rate_pair_pass_any_1sec": rec.pair_pass_any_1sec,
                                "rate_pair_pass_any_multisec": rec.pair_pass_any_multisec,
                                "rate_pair_pass_both_1sec": rec.pair_pass_both_1sec,
                                "rate_pair_pass_both_multisec": rec.pair_pass_both_multisec,
                                "e_n_in_1sec_median": c_rec.e_n_in_1sec_median,
                                "pi_det_1sec_median": c_rec.pi_det_1sec_median,
                                "e_n_in_multisec_median": c_rec.e_n_in_multisec_median,
                                "pi_det_multisec_median": c_rec.pi_det_multisec_median,
                                "fail_frac_n_clean_1sec": float(f1.get("n_clean_lt_10", 0.0)),
                                "fail_frac_b3_1sec": float(f1.get("regime_b3", 0.0)),
                                "fail_frac_enin_1sec": float(f1.get("e_n_in_lt_2", 0.0)),
                                "fail_frac_pidet_1sec": float(f1.get("pi_det_lt_0p5", 0.0)),
                                "fail_frac_n_clean_multisec": float(fm.get("n_clean_lt_10", 0.0)),
                                "fail_frac_b3_multisec": float(fm.get("regime_b3", 0.0)),
                                "fail_frac_enin_multisec": float(fm.get("e_n_in_lt_2", 0.0)),
                                "fail_frac_pidet_multisec": float(fm.get("pi_det_lt_0p5", 0.0)),
                                "is_synthetic": bool(is_synthetic),
                            }
                        )

                if pairs_parquet_path is not None:
                    pa, _, pq = _require_pyarrow()
                    pairs_parquet_path.parent.mkdir(parents=True, exist_ok=True)
                    out_table = pa.Table.from_pylist(parquet_rows)
                    tmp_pq = pairs_parquet_path.with_name(
                        f".{pairs_parquet_path.name}.{os.getpid()}.tmp"
                    )
                    try:
                        pq.write_table(out_table, tmp_pq, compression="zstd")
                        os.replace(tmp_pq, pairs_parquet_path)
                    except BaseException:
                        if tmp_pq.exists():
                            tmp_pq.unlink()
                        raise

                # 7. Resumenes post-estratificados, desgloses y matriz de sensibilidad
                def _summarize_indices(
                    indices: Sequence[int],
                    *,
                    use_poststrat: bool = False,
                    boot_seed_offset: int = 0,
                ) -> dict[str, Any]:
                    sub_recs = [canonical_records[i] for i in indices]
                    sub_w = (
                        sampling_weights[list(indices)]
                        if indices
                        else np.empty(0, dtype=np.float64)
                    )
                    sub_strata = [pair_strata[i] for i in indices] if use_poststrat else None
                    sub_pop = poststratification_weights if use_poststrat else None
                    return summarize_s0_multiphase_subset(
                        sub_recs,
                        weights=sub_w,
                        strata=sub_strata,
                        stratum_population_weights=sub_pop,
                        n_boot=int(n_boot),
                        seed=int(seed) + boot_seed_offset,
                        constants=constants,
                    )

                all_idx = list(range(len(canonical_records)))
                global_poststrat = _summarize_indices(
                    all_idx, use_poststrat=True, boot_seed_offset=1000
                )

                idx_08_12 = [
                    i for i, r in enumerate(canonical_records) if 0.80 <= r.sep_arcsec < 1.20
                ]
                idx_12_18 = [
                    i for i, r in enumerate(canonical_records) if 1.20 <= r.sep_arcsec < 1.80
                ]
                idx_18_25 = [
                    i for i, r in enumerate(canonical_records) if 1.80 <= r.sep_arcsec <= 2.50
                ]

                sum_08_12 = _summarize_indices(idx_08_12, boot_seed_offset=1100)
                scope_decision = evaluate_s0_scope_decision(
                    global_poststrat,
                    bin_08_12_summary=sum_08_12,
                    constants=constants,
                )

                by_separation_bin = {
                    "[0.80, 1.20)": sum_08_12,
                    "[1.20, 1.80)": _summarize_indices(idx_12_18, boot_seed_offset=1200),
                    "[1.80, 2.50]": _summarize_indices(idx_18_25, boot_seed_offset=1300),
                }

                by_galactic_lat = {
                    s_name: _summarize_indices(
                        [i for i, s in enumerate(pair_strata) if s == s_name],
                        boot_seed_offset=1400 + 10 * s_i,
                    )
                    for s_i, s_name in enumerate(
                        ("abs_b_lt_10", "abs_b_10_to_20", "abs_b_ge_20")
                    )
                }

                idx_crit_cell = [
                    i
                    for i, p in enumerate(physical_pairs)
                    if _is_critical_cell_pair(
                        p["brighter"]["sep_arcsec"], p["brighter"]["galactic_b_deg"]
                    )
                ]
                critical_cell_summary = _summarize_indices(idx_crit_cell, boot_seed_offset=1500)

                sectors_present = sorted(
                    {int(p["brighter"]["sector_tess_ref"]) for p in physical_pairs}
                )
                by_sector = {
                    str(sec): _summarize_indices(
                        [
                            i
                            for i, p in enumerate(physical_pairs)
                            if int(p["brighter"]["sector_tess_ref"]) == sec
                        ],
                        boot_seed_offset=1600 + sec,
                    )
                    for sec in sectors_present
                }

                cadences_present = sorted(
                    {str(p["brighter"]["cad_label"]) for p in prepared_pairs}
                )
                by_cadence = {
                    cad: _summarize_indices(
                        [
                            i
                            for i, p in enumerate(prepared_pairs)
                            if str(p["brighter"]["cad_label"]) == cad
                        ],
                        boot_seed_offset=1700 + c_i,
                    )
                    for c_i, cad in enumerate(cadences_present)
                }

                ecl_bins = [
                    _ecliptic_lat_bin(p["brighter"]["ecliptic_lat_deg"])
                    for p in physical_pairs
                ]
                by_ecliptic_lat_bin = {
                    b_name: _summarize_indices(
                        [i for i, eb in enumerate(ecl_bins) if eb == b_name],
                        boot_seed_offset=1800 + 10 * e_i,
                    )
                    for e_i, b_name in enumerate(
                        ("abs_beta_lt_30", "abs_beta_30_to_60", "abs_beta_ge_60")
                    )
                }

                wclass_pairs = [
                    f"{r.brighter.window_class}__{r.fainter.window_class}"
                    for r in canonical_records
                ]
                by_window_class_pair = {
                    wc: _summarize_indices(
                        [i for i, w in enumerate(wclass_pairs) if w == wc],
                        boot_seed_offset=1900 + 10 * w_i,
                    )
                    for w_i, wc in enumerate(sorted(set(wclass_pairs)))
                }

                if ckpt_b_path is not None:
                    _atomic_write_json(
                        ckpt_b_path,
                        {
                            "checkpoint_schema": "s0_canonical_v1",
                            "run_fingerprint": run_fingerprint,
                            "global_poststrat": global_poststrat,
                            "scope_decision": scope_decision,
                            "by_separation_bin": by_separation_bin,
                            "by_galactic_lat": by_galactic_lat,
                            "critical_cell_summary": critical_cell_summary,
                            "by_sector": by_sector,
                            "by_cadence": by_cadence,
                            "by_ecliptic_lat_bin": by_ecliptic_lat_bin,
                            "by_window_class_pair": by_window_class_pair,
                            "idx_08_12": [int(i) for i in idx_08_12],
                        },
                    )
                dt_canon = time.perf_counter() - t0_canon
                _log_progress(
                    verbose,
                    "S0-canon",
                    f"Spec canonica completada en {dt_canon:.1f}s "
                    f"(pair_pass_any_1sec={scope_decision['global_pair_pass_any_1sec_point']:.4f}) "
                    f"| elapsed={time.perf_counter() - t0_run:.1f}s",
                )

            # Matriz de sensibilidad
            sensitivity_matrix: dict[str, Any] = {}
            if run_sensitivity_matrix:
                active_specs = (
                    list(sensitivity_specs)
                    if sensitivity_specs is not None
                    else build_default_s0_sensitivity_specs(noise_params)
                )
                n_specs_tot = len(active_specs)

                def _sens_ckpt_file(sp_name: str) -> Path | None:
                    if ckpt_run_dir is None:
                        return None
                    safe_sp = re.sub(r"[^A-Za-z0-9._-]", "_", sp_name)
                    return ckpt_run_dir / f"sens_{safe_sp}.json"

                cached_sens: dict[int, dict[str, Any]] = {}
                if ckpt_run_dir is not None:
                    for s_i_pre, sp_pre in enumerate(active_specs):
                        c_file_pre = _sens_ckpt_file(str(sp_pre["name"]))
                        if c_file_pre is not None and c_file_pre.exists():
                            raw_c = json.loads(c_file_pre.read_text(encoding="utf-8"))
                            if (
                                raw_c.get("run_fingerprint") == run_fingerprint
                                and raw_c.get("s_idx") == int(s_i_pre)
                                and isinstance(raw_c.get("entry"), Mapping)
                                and raw_c["entry"].get("spec") == dict(sp_pre)
                            ):
                                _assert_no_forbidden_flux_keys_in_ckpt(raw_c)
                                cached_sens[s_i_pre] = dict(raw_c["entry"])

                n_sens_executed = 0
                sens_exec_seconds = 0.0

                for s_idx, sp in enumerate(active_specs):
                    sp_name = str(sp["name"])
                    phase_tag = f"S0-sens {s_idx + 1}/{n_specs_tot}"

                    if s_idx in cached_sens:
                        sensitivity_matrix[sp_name] = cached_sens[s_idx]
                        rem_cached = sum(
                            1
                            for j in range(s_idx + 1, n_specs_tot)
                            if j not in cached_sens
                        )
                        eta_cached = (
                            "0.0s"
                            if rem_cached == 0
                            else (
                                f"{(sens_exec_seconds / n_sens_executed) * rem_cached:.1f}s"
                                if n_sens_executed > 0
                                else "n/a"
                            )
                        )
                        _log_progress(
                            verbose,
                            phase_tag,
                            f"{sp_name} (checkpoint) | elapsed={time.perf_counter() - t0_run:.1f}s "
                            f"| ETA={eta_cached}",
                        )
                        continue

                    rem_before = sum(
                        1 for j in range(s_idx, n_specs_tot) if j not in cached_sens
                    )
                    eta_start = (
                        f"{(sens_exec_seconds / n_sens_executed) * rem_before:.1f}s"
                        if n_sens_executed > 0
                        else "n/a"
                    )
                    t0_sp = time.perf_counter()
                    _log_progress(
                        verbose,
                        phase_tag,
                        f"{sp_name} start | elapsed={t0_sp - t0_run:.1f}s | ETA={eta_start}",
                    )

                    sp_noise = Level1NoiseParams(
                        p_out=float(sp.get("p_out", noise_params.p_out)),
                        sigma_out=float(sp.get("sigma_out", noise_params.sigma_out)),
                        sigma_jit_inst=float(
                            sp.get("sigma_jit_inst", noise_params.sigma_jit_inst)
                        ),
                        sigma_act=float(sp.get("sigma_act", noise_params.sigma_act)),
                        is_provisional=bool(noise_params.is_provisional),
                    )
                    sp_recs = _evaluate_all_pairs_for_spec(
                        spec_noise=sp_noise,
                        spec_period_d=float(sp.get("period_d", CANONICAL_S0_PERIOD_D)),
                        spec_delta_g=float(sp.get("delta_g", constants.s0_ref_depth)),
                        spec_rho=float(sp.get("rho", CANONICAL_S0_RHO)),
                        spec_sigma_p_1sec_d=float(
                            sp.get("sigma_p_1sec_d", CANONICAL_S0_SIGMA_P_1SEC_D)
                        ),
                        seed_offset=100_000 * (s_idx + 1),
                    )
                    sp_global = summarize_s0_multiphase_subset(
                        sp_recs,
                        weights=sampling_weights,
                        strata=pair_strata,
                        stratum_population_weights=poststratification_weights,
                        n_boot=int(n_boot),
                        seed=int(seed) + 50_000 + 100 * s_idx,
                        constants=constants,
                    )
                    sp_bin08 = summarize_s0_multiphase_subset(
                        [sp_recs[i] for i in idx_08_12],
                        weights=(
                            sampling_weights[idx_08_12]
                            if idx_08_12
                            else np.empty(0, dtype=np.float64)
                        ),
                        n_boot=int(n_boot),
                        seed=int(seed) + 60_000 + 100 * s_idx,
                        constants=constants,
                    )
                    sp_decision = evaluate_s0_scope_decision(
                        sp_global,
                        bin_08_12_summary=sp_bin08,
                        constants=constants,
                    )
                    sp_entry = {
                        "spec": dict(sp),
                        "global_poststratified": sp_global,
                        "scope_decision": sp_decision,
                    }
                    sensitivity_matrix[sp_name] = sp_entry

                    c_file = _sens_ckpt_file(sp_name)
                    if c_file is not None:
                        _atomic_write_json(
                            c_file,
                            {
                                "checkpoint_schema": "s0_sens_v1",
                                "run_fingerprint": run_fingerprint,
                                "s_idx": int(s_idx),
                                "spec_name": sp_name,
                                "entry": sp_entry,
                            },
                        )

                    dt_sp = time.perf_counter() - t0_sp
                    n_sens_executed += 1
                    sens_exec_seconds += dt_sp
                    rem_after = sum(
                        1
                        for j in range(s_idx + 1, n_specs_tot)
                        if j not in cached_sens
                    )
                    eta_end = f"{(sens_exec_seconds / n_sens_executed) * rem_after:.1f}s"
                    _log_progress(
                        verbose,
                        phase_tag,
                        f"{sp_name} done ({dt_sp:.1f}s) "
                        f"| elapsed={time.perf_counter() - t0_run:.1f}s | ETA={eta_end}",
                    )
        finally:
            try:
                if worker_pool is not None:
                    worker_pool.shutdown(wait=True)
            finally:
                if prev_blas_env is not None:
                    for env_k, prev_v in prev_blas_env.items():
                        if prev_v is None:
                            os.environ.pop(env_k, None)
                        else:
                            os.environ[env_k] = prev_v

        provenance_s0 = _collect_runtime_provenance()
        summary_payload: dict[str, Any] = {
            "manifest_version": manifest.version,
            "manifest_sha256": manifest_sha_s0,
            "partition_manifest_sha256": manifest_sha_s0,
            "partition": "S_dev",
            "is_synthetic": bool(is_synthetic),
            "package_version": provenance_s0["package_version"],
            "git_commit": provenance_s0["git_commit"],
            "git_dirty": provenance_s0["git_dirty"],
            "n_physical_pairs": len(physical_pairs),
            "n_components_evaluated": 2 * len(physical_pairs),
            "noise_params": {
                "p_out": noise_params.p_out,
                "sigma_out": noise_params.sigma_out,
                "sigma_jit_inst": noise_params.sigma_jit_inst,
                "sigma_act": noise_params.sigma_act,
                "is_provisional": bool(noise_params.is_provisional),
            },
            "b1_frozen_rule": frozen_rule.to_dict(),
            "b1_frozen_rule_sha256": frozen_rule_sha_s0,
            "b1_rule_status": frozen_rule.rule_status,
            "canonical_ephemeris_spec": {
                "period_d": CANONICAL_S0_PERIOD_D,
                "duty_cycle": CANONICAL_S0_DUTY_CYCLE,
                "d_tess_d": CANONICAL_S0_PERIOD_D * CANONICAL_S0_DUTY_CYCLE,
                "delta_g": constants.s0_ref_depth,
                "sigma_t0_d": CANONICAL_S0_SIGMA_T0_D,
                "sigma_p_1sec_d": CANONICAL_S0_SIGMA_P_1SEC_D,
                "sigma_p_multisec_d": CANONICAL_S0_SIGMA_P_MULTISEC_D,
                "rho": CANONICAL_S0_RHO,
                "m_t0": int(m_t0),
                "m_phase": int(m_phase),
                "n_mc": int(n_mc),
                "n_boot": int(n_boot),
            },
            "scope_restricted_to_multisector_or_wide": bool(
                scope_decision["scope_restricted_to_multisector_or_wide"]
            ),
            "scope_decision": scope_decision,
            "global_poststratified": global_poststrat,
            "by_separation_bin": by_separation_bin,
            "by_galactic_lat": by_galactic_lat,
            "critical_cell_0p80_1p20_fainter_abs_b_ge_20": critical_cell_summary,
            "by_sector": by_sector,
            "by_cadence": by_cadence,
            "by_ecliptic_lat_bin": by_ecliptic_lat_bin,
            "by_window_class_pair": by_window_class_pair,
            "selection_attrition": selection_attrition,
            "prefix_10_11_traceability": prefix_10_11_trace,
            "poststratification_weights": poststratification_weights,
            "ipw_metadata": ipw_metadata,
            "sensitivity_matrix": sensitivity_matrix,
            "io_stats": {
                "bytes_downloaded": int(io_stats_selection["bytes_downloaded"]),
                "range_requests": int(io_stats_selection["range_requests"]),
            },
        }

        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_text = json.dumps(summary_payload, indent=2, sort_keys=True) + "\n"
        summary_json_path.write_text(summary_text, encoding="utf-8")
        _log_progress(
            verbose,
            "S_dev-done",
            f"Resumen S0 escrito en {summary_json_path} "
            f"(pares={len(physical_pairs)}, pair_pass_any_1sec={scope_decision['global_pair_pass_any_1sec_point']:.4f}) "
            f"| elapsed={time.perf_counter() - t0_run:.1f}s.",
        )
        return json.loads(summary_text)
    finally:
        if owns_client:
            active_client.close()
