"""Contrato estricto de particion celeste y por sectores (S_cal / S_dev / S_test).

Garantiza aislamiento espacial (>= 180 arcsec), disjuncion de sectores y cunas
azimutales en las zonas de vision continua (CVZ, |beta| >= 72 deg) con bandas
de guarda de +-1 deg alrededor de 0, 120 y 240 deg de longitud ecliptica.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

CVZ_ECL_LAT_MIN_DEG: float = 72.0
CVZ_WEDGE_GUARD_DEG: float = 1.0
POLAR_CAP_GUARD_LAT_DEG: float = 88.0
GUARD_RADIUS_ARCSEC: float = 180.0
GAIA_DR4_MID_YEAR: float = 2017.3

VALID_PARTITIONS: tuple[str, ...] = ("S_cal", "S_dev", "S_test")
VALID_PARTITION_ROLES: tuple[str, ...] = (
    "target",
    "k_neighbor",
    "isolated_cal",
    "clean_sky",
)

# Constantes congeladas para la particion interna estratificada de S_cal (Seccion 7.1)
SCAL_SPLIT_NSIDE: int = 16
SCAL_SPLIT_FIT_FRACTION: float = 0.70
SCAL_SPLIT_GUARD_RADIUS_ARCSEC: float = 180.0
SCAL_SPLIT_BOUNDARY_HALF_GUARD_ARCSEC: float = 90.0
VALID_SCAL_SPLITS: tuple[str, ...] = ("S_cal_fit", "S_cal_holdout")
VALID_GALACTIC_B_STRATA: tuple[str, ...] = (
    "abs_b_lt_10",
    "abs_b_10_to_20",
    "abs_b_ge_20",
)

# Oblicuidad media J2000 IAU 2006: eps_0 = 84381.406 arcsec
_OBLIQUITY_J2000_RAD: float = float(np.deg2rad(84381.406 / 3600.0))
_COS_EPS: float = float(np.cos(_OBLIQUITY_J2000_RAD))
_SIN_EPS: float = float(np.sin(_OBLIQUITY_J2000_RAD))

# Polo Norte Galactico IAU/Hipparcos J2000 en ICRS (Liu et al. 2011; Astropy Galactic):
# alpha_NGP = 192.85948 deg, delta_NGP = +27.12825 deg
_ALPHA_NGP_RAD: float = float(np.deg2rad(192.85948))
_DELTA_NGP_RAD: float = float(np.deg2rad(27.12825))
_NGP_UNIT_ICRS: np.ndarray = np.array(
    [
        np.cos(_DELTA_NGP_RAD) * np.cos(_ALPHA_NGP_RAD),
        np.cos(_DELTA_NGP_RAD) * np.sin(_ALPHA_NGP_RAD),
        np.sin(_DELTA_NGP_RAD),
    ],
    dtype=np.float64,
)


def _normalize_sector_tuple(sectors: Iterable[int], field_name: str) -> tuple[int, ...]:
    cleaned: list[int] = []
    for sec in sectors:
        if isinstance(sec, bool) or not isinstance(sec, (int, np.integer)):
            raise TypeError(f"{field_name} debe contener enteros de sector, recibido {sec!r}.")
        sec_int = int(sec)
        if sec_int <= 0:
            raise ValueError(f"{field_name} requiere sectores positivos (> 0), recibido {sec_int}.")
        cleaned.append(sec_int)
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"{field_name} contiene sectores duplicados: {cleaned!r}.")
    return tuple(sorted(cleaned))


@dataclass(frozen=True)
class PartitionRecord:
    """Registro individual sujeto a auditoria de aislamiento entre particiones."""

    partition: str
    source_id: str | int
    ra_deg: float
    dec_deg: float
    role: str


@dataclass(frozen=True)
class PartitionManifest:
    """Manifiesto inmutable y sellable por SHA-256 para S_cal / S_dev / S_test."""

    version: str
    sectors_by_partition: dict[str, tuple[int, ...]]
    buffer_sectors: tuple[int, ...]
    banned_from_test: tuple[int, ...]
    cvz_ecl_lat_min_deg: float = CVZ_ECL_LAT_MIN_DEG
    cvz_wedge_guard_deg: float = CVZ_WEDGE_GUARD_DEG
    polar_cap_guard_lat_deg: float = POLAR_CAP_GUARD_LAT_DEG
    guard_radius_arcsec: float = GUARD_RADIUS_ARCSEC
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version debe ser un string no vacio.")
        if not isinstance(self.sectors_by_partition, Mapping):
            raise TypeError("sectors_by_partition debe ser un mapeo.")
        keys = set(self.sectors_by_partition.keys())
        expected_keys = set(VALID_PARTITIONS)
        if keys != expected_keys:
            raise ValueError(
                f"sectors_by_partition debe tener exactamente las claves {VALID_PARTITIONS}, recibido {sorted(keys)!r}."
            )

        norm_by_part: dict[str, tuple[int, ...]] = {}
        for part in VALID_PARTITIONS:
            norm_by_part[part] = _normalize_sector_tuple(
                self.sectors_by_partition[part], f"sectors_by_partition[{part!r}]"
            )

        norm_buffers = _normalize_sector_tuple(self.buffer_sectors, "buffer_sectors")
        norm_banned = _normalize_sector_tuple(self.banned_from_test, "banned_from_test")

        # Verificar disjuncion estricta entre particiones y sectores colchon
        for i, p_a in enumerate(VALID_PARTITIONS):
            set_a = set(norm_by_part[p_a])
            for p_b in VALID_PARTITIONS[i + 1 :]:
                overlap = set_a & set(norm_by_part[p_b])
                if overlap:
                    raise ValueError(
                        f"Solapamiento prohibido de sectores entre {p_a} y {p_b}: {sorted(overlap)}."
                    )
            buf_overlap = set_a & set(norm_buffers)
            if buf_overlap:
                raise ValueError(
                    f"Solapamiento prohibido entre {p_a} y buffer_sectors: {sorted(buf_overlap)}."
                )

        banned_in_test = set(norm_by_part["S_test"]) & set(norm_banned)
        if banned_in_test:
            raise ValueError(
                f"S_test contiene sectores vetados en banned_from_test: {sorted(banned_in_test)}."
            )

        ecl_min = float(self.cvz_ecl_lat_min_deg)
        wedge_guard = float(self.cvz_wedge_guard_deg)
        polar_cap = float(self.polar_cap_guard_lat_deg)
        guard_rad = float(self.guard_radius_arcsec)
        if not np.isfinite(ecl_min) or not (0.0 < ecl_min < 90.0):
            raise ValueError(
                f"cvz_ecl_lat_min_deg debe estar en (0, 90), recibido {self.cvz_ecl_lat_min_deg!r}."
            )
        if not np.isfinite(polar_cap) or not (ecl_min < polar_cap < 90.0):
            raise ValueError(
                "polar_cap_guard_lat_deg debe cumplir cvz_ecl_lat_min_deg < polar_cap_guard_lat_deg < 90.0, "
                f"recibido {self.polar_cap_guard_lat_deg!r} (cvz_ecl_lat_min_deg={ecl_min})."
            )
        if not np.isfinite(wedge_guard) or not (0.0 <= wedge_guard < 60.0):
            raise ValueError(
                f"cvz_wedge_guard_deg debe estar en [0, 60), recibido {self.cvz_wedge_guard_deg!r}."
            )
        if not np.isfinite(guard_rad) or guard_rad <= 0.0:
            raise ValueError(
                f"guard_radius_arcsec debe ser finito y > 0, recibido {self.guard_radius_arcsec!r}."
            )

        object.__setattr__(self, "sectors_by_partition", norm_by_part)
        object.__setattr__(self, "buffer_sectors", norm_buffers)
        object.__setattr__(self, "banned_from_test", norm_banned)
        object.__setattr__(self, "cvz_ecl_lat_min_deg", ecl_min)
        object.__setattr__(self, "cvz_wedge_guard_deg", wedge_guard)
        object.__setattr__(self, "polar_cap_guard_lat_deg", polar_cap)
        object.__setattr__(self, "guard_radius_arcsec", guard_rad)

        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or self.sha256 != self.compute_sha256():
                raise ValueError(
                    "sha256 provisto no coincide con el hash canonico del manifiesto."
                )

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "banned_from_test": list(self.banned_from_test),
            "buffer_sectors": list(self.buffer_sectors),
            "cvz_ecl_lat_min_deg": self.cvz_ecl_lat_min_deg,
            "cvz_wedge_guard_deg": self.cvz_wedge_guard_deg,
            "guard_radius_arcsec": self.guard_radius_arcsec,
            "polar_cap_guard_lat_deg": self.polar_cap_guard_lat_deg,
            "sectors_by_partition": {
                part: list(self.sectors_by_partition[part]) for part in VALID_PARTITIONS
            },
            "version": self.version,
        }

    def canonical_json(self) -> str:
        """Serializacion JSON determinista y ordenada excluyendo `sha256`."""
        return json.dumps(
            self._canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def compute_sha256(self) -> str:
        """Calcula el hash SHA-256 hexadecimal sobre `canonical_json()`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def sealed(self) -> PartitionManifest:
        """Devuelve una copia del manifiesto sellada con su `sha256`."""
        return PartitionManifest(
            version=self.version,
            sectors_by_partition=dict(self.sectors_by_partition),
            buffer_sectors=self.buffer_sectors,
            banned_from_test=self.banned_from_test,
            cvz_ecl_lat_min_deg=self.cvz_ecl_lat_min_deg,
            cvz_wedge_guard_deg=self.cvz_wedge_guard_deg,
            polar_cap_guard_lat_deg=self.polar_cap_guard_lat_deg,
            guard_radius_arcsec=self.guard_radius_arcsec,
            sha256=self.compute_sha256(),
        )

    def to_dict(self, include_sha256: bool = True) -> dict[str, Any]:
        """Convierte el manifiesto a diccionario serializable a JSON."""
        payload = self._canonical_payload()
        if include_sha256:
            payload["sha256"] = self.sha256 if self.sha256 is not None else self.compute_sha256()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PartitionManifest:
        """Reconstruye y valida un `PartitionManifest` desde un diccionario."""
        sectors_raw = data["sectors_by_partition"]
        return cls(
            version=str(data["version"]),
            sectors_by_partition={k: tuple(sectors_raw[k]) for k in sectors_raw},
            buffer_sectors=tuple(data["buffer_sectors"]),
            banned_from_test=tuple(data["banned_from_test"]),
            cvz_ecl_lat_min_deg=float(data["cvz_ecl_lat_min_deg"]),
            cvz_wedge_guard_deg=float(data["cvz_wedge_guard_deg"]),
            polar_cap_guard_lat_deg=float(data["polar_cap_guard_lat_deg"]),
            guard_radius_arcsec=float(data["guard_radius_arcsec"]),
            sha256=data.get("sha256"),
        )


def _icrs_unit_vectors(
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ra_arr = np.asarray(ra_deg, dtype=np.float64)
    dec_arr = np.asarray(dec_deg, dtype=np.float64)
    if ra_arr.shape != dec_arr.shape:
        raise ValueError(
            f"ra_deg y dec_deg deben tener la misma forma, recibido {ra_arr.shape} vs {dec_arr.shape}."
        )
    if not (np.all(np.isfinite(ra_arr)) and np.all(np.isfinite(dec_arr))):
        raise ValueError("ra_deg y dec_deg deben ser finitos.")
    if np.any((dec_arr < -90.0) | (dec_arr > 90.0)):
        raise ValueError("dec_deg debe pertenecer a [-90, 90] deg.")

    ra_rad = np.deg2rad(ra_arr)
    dec_rad = np.deg2rad(dec_arr)
    cos_dec = np.cos(dec_rad)
    ux = cos_dec * np.cos(ra_rad)
    uy = cos_dec * np.sin(ra_rad)
    uz = np.sin(dec_rad)
    return ux, uy, uz


def icrs_to_ecliptic_lon_lat_deg(
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transforma coordenadas ICRS (RA, Dec) [deg] a eclipticas J2000 (lambda, beta) [deg]."""
    ux, uy, uz = _icrs_unit_vectors(ra_deg, dec_deg)
    x_ecl = ux
    y_ecl = uy * _COS_EPS + uz * _SIN_EPS
    z_ecl = -uy * _SIN_EPS + uz * _COS_EPS

    lon_deg = np.mod(np.rad2deg(np.arctan2(y_ecl, x_ecl)), 360.0)
    lon_deg = np.where(lon_deg >= 360.0, 0.0, lon_deg)
    lat_deg = np.rad2deg(np.arcsin(np.clip(z_ecl, -1.0, 1.0)))

    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    if not (np.all(np.isfinite(lon_arr)) and np.all(np.isfinite(lat_arr))):
        raise ValueError("Resultado no finito en icrs_to_ecliptic_lon_lat_deg.")
    return lon_arr, lat_arr


def icrs_to_galactic_lat_deg(
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
) -> np.ndarray:
    """Transforma coordenadas ICRS (RA, Dec) [deg] a latitud galactica J2000 `b` [deg]."""
    ux, uy, uz = _icrs_unit_vectors(ra_deg, dec_deg)
    sin_b = (
        _NGP_UNIT_ICRS[0] * ux
        + _NGP_UNIT_ICRS[1] * uy
        + _NGP_UNIT_ICRS[2] * uz
    )
    b_deg = np.asarray(np.rad2deg(np.arcsin(np.clip(sin_b, -1.0, 1.0))), dtype=np.float64)
    if not np.all(np.isfinite(b_deg)):
        raise ValueError("Resultado no finito en icrs_to_galactic_lat_deg.")
    return b_deg


def assign_cvz_wedge(
    ecl_lon_deg: float,
    guard_deg: float = CVZ_WEDGE_GUARD_DEG,
) -> str | None:
    """Asigna cuna azimutal CVZ en longitud ecliptica con zonas muertas +-guard_deg.

    Con `guard_deg = 1.0`:
    - `S_cal`:  `[1.0, 119.0]`
    - `S_dev`:  `[121.0, 239.0]`
    - `S_test`: `[241.0, 359.0]`
    - Bandas `(-1, 1)` mod 360, `(119, 121)` y `(239, 241)` -> `None`.
    """
    lon_val = float(ecl_lon_deg)
    guard_val = float(guard_deg)
    if not np.isfinite(lon_val):
        raise ValueError(f"ecl_lon_deg debe ser finito, recibido {ecl_lon_deg!r}.")
    if not np.isfinite(guard_val) or not (0.0 <= guard_val < 60.0):
        raise ValueError(f"guard_deg debe estar en [0, 60), recibido {guard_deg!r}.")

    lon = lon_val % 360.0
    if guard_val == 0.0:
        if lon < 120.0:
            return "S_cal"
        if lon < 240.0:
            return "S_dev"
        return "S_test"

    if guard_val <= lon <= 120.0 - guard_val:
        return "S_cal"
    if 120.0 + guard_val <= lon <= 240.0 - guard_val:
        return "S_dev"
    if 240.0 + guard_val <= lon <= 360.0 - guard_val:
        return "S_test"
    return None


def assign_sky_partition(
    ra_deg: float,
    dec_deg: float,
    sector: int,
    manifest: PartitionManifest,
) -> str | None:
    """Asigna particion celeste para `(ra_deg, dec_deg)` observado en `sector` (Politica A).

    - Si `sector` no pertenece a ninguna particion del manifiesto -> `None`.
    - Si `|beta| > manifest.polar_cap_guard_lat_deg` -> `None` (casquete polar excluido).
    - Aplica `assign_cvz_wedge(lambda, guard_deg=manifest.cvz_wedge_guard_deg)`
      globalmente para toda latitud ecliptica `beta`: si la cuna no coincide con la
      particion del sector (o cae en banda de guarda +-1 deg) -> `None`.
    """
    if not isinstance(manifest, PartitionManifest):
        raise TypeError("manifest debe ser instancia de PartitionManifest.")
    if isinstance(sector, bool) or not isinstance(sector, (int, np.integer)):
        raise TypeError(f"sector debe ser un entero, recibido {sector!r}.")
    sec_int = int(sector)

    sector_partition: str | None = None
    for part in VALID_PARTITIONS:
        if sec_int in manifest.sectors_by_partition[part]:
            sector_partition = part
            break
    if sector_partition is None:
        return None

    ecl_lon, ecl_lat = icrs_to_ecliptic_lon_lat_deg(float(ra_deg), float(dec_deg))
    if abs(float(ecl_lat)) > manifest.polar_cap_guard_lat_deg:
        return None

    wedge = assign_cvz_wedge(float(ecl_lon), guard_deg=manifest.cvz_wedge_guard_deg)
    if wedge != sector_partition:
        return None
    return sector_partition


def _unpack_partition_record(rec: Any) -> tuple[str, str, float, float, str]:
    if isinstance(rec, PartitionRecord):
        part = rec.partition
        source_id = rec.source_id
        ra_deg = rec.ra_deg
        dec_deg = rec.dec_deg
        role = rec.role
    elif isinstance(rec, Mapping):
        part = rec["partition"]
        source_id = rec["source_id"]
        ra_deg = rec["ra_deg"]
        dec_deg = rec["dec_deg"]
        role = rec["role"]
    elif isinstance(rec, (tuple, list)) and len(rec) == 5:
        part, source_id, ra_deg, dec_deg, role = rec
    else:
        raise TypeError(
            "Cada registro debe ser PartitionRecord, mapeo o tupla de 5 elementos "
            "(partition, source_id, ra_deg, dec_deg, role)."
        )

    if part not in VALID_PARTITIONS:
        raise ValueError(f"Particion invalida {part!r}; se esperaba una de {VALID_PARTITIONS}.")
    if role not in VALID_PARTITION_ROLES:
        raise ValueError(f"Rol invalido {role!r}; se esperaba uno de {VALID_PARTITION_ROLES}.")
    if source_id is None or isinstance(source_id, bool):
        raise ValueError(f"source_id invalido: {source_id!r}.")
    sid_str = str(source_id).strip()
    if not sid_str:
        raise ValueError("source_id no puede ser vacio.")

    ra_f = float(ra_deg)
    dec_f = float(dec_deg)
    if not (np.isfinite(ra_f) and np.isfinite(dec_f)):
        raise ValueError(f"Coordenadas no finitas para source_id={sid_str!r}: ({ra_deg!r}, {dec_deg!r}).")
    if dec_f < -90.0 or dec_f > 90.0:
        raise ValueError(f"dec_deg fuera de [-90, 90] para source_id={sid_str!r}: {dec_f}.")
    return str(part), sid_str, ra_f, dec_f, str(role)


def validate_partition_disjointness(
    records: Iterable[PartitionRecord | tuple[str, str | int, float, float, str] | Mapping[str, Any]],
    guard_radius_arcsec: float = GUARD_RADIUS_ARCSEC,
) -> None:
    """Verifica aislamiento estricto de `source_id` y barrera angular entre particiones.

    Lanza `ValueError` si:
    1. Un mismo `source_id` aparece en mas de una particion.
    2. Cualquier par de puntos pertenecientes a particiones distintas (sin importar
       su `role` en `{"target", "k_neighbor", "isolated_cal", "clean_sky"}`) tiene
       separacion angular estrictamente menor a `guard_radius_arcsec`.
    """
    guard_arcsec = float(guard_radius_arcsec)
    if not np.isfinite(guard_arcsec) or guard_arcsec <= 0.0:
        raise ValueError(
            f"guard_radius_arcsec debe ser finito y > 0, recibido {guard_radius_arcsec!r}."
        )

    partitions: list[str] = []
    source_ids: list[str] = []
    roles: list[str] = []
    ras: list[float] = []
    decs: list[float] = []

    seen_source_partition: dict[str, str] = {}
    for rec in records:
        part, sid, ra_f, dec_f, role = _unpack_partition_record(rec)
        prev_part = seen_source_partition.get(sid)
        if prev_part is not None and prev_part != part:
            raise ValueError(
                f"Fuga de source_id={sid!r}: aparece simultaneamente en {prev_part} y {part}."
            )
        seen_source_partition[sid] = part
        partitions.append(part)
        source_ids.append(sid)
        roles.append(role)
        ras.append(ra_f)
        decs.append(dec_f)

    n_rec = len(partitions)
    if n_rec < 2:
        return

    ux, uy, uz = _icrs_unit_vectors(np.asarray(ras, dtype=np.float64), np.asarray(decs, dtype=np.float64))
    xyz = np.column_stack((ux, uy, uz))

    theta_guard_rad = np.deg2rad(guard_arcsec / 3600.0)
    r_chord = float(2.0 * np.sin(0.5 * theta_guard_rad))

    tree = cKDTree(xyz)
    pairs = tree.query_pairs(r=r_chord * (1.0 + 1e-7), output_type="ndarray")
    if pairs.size == 0:
        return

    part_arr = np.asarray(partitions, dtype=object)
    cross_mask = part_arr[pairs[:, 0]] != part_arr[pairs[:, 1]]
    if not np.any(cross_mask):
        return

    cross_pairs = pairs[cross_mask]
    diffs = xyz[cross_pairs[:, 0]] - xyz[cross_pairs[:, 1]]
    chord_dists = np.linalg.norm(diffs, axis=1)
    sep_arcsec = np.rad2deg(2.0 * np.arcsin(np.clip(0.5 * chord_dists, 0.0, 1.0))) * 3600.0

    # Tolerancia numerica sub-microarcsec para no rechazar pares exactamente en la frontera
    viol_mask = sep_arcsec < (guard_arcsec - 1e-9)
    if np.any(viol_mask):
        viol_indices = np.flatnonzero(viol_mask)
        worst_rel = int(viol_indices[int(np.argmin(sep_arcsec[viol_indices]))])
        idx_a = int(cross_pairs[worst_rel, 0])
        idx_b = int(cross_pairs[worst_rel, 1])
        min_sep = float(sep_arcsec[worst_rel])
        raise ValueError(
            f"Violacion de barrera angular (< {guard_arcsec:.3f}\"): "
            f"{partitions[idx_a]} ({roles[idx_a]}, source_id={source_ids[idx_a]!r}) y "
            f"{partitions[idx_b]} ({roles[idx_b]}, source_id={source_ids[idx_b]!r}) "
            f"separados por {min_sep:.4f}\"."
        )


# ---------------------------------------------------------------------------
# Primitivas HEALPix NESTED exactas en NumPy puro (Gorski et al. 2005)
# y sub-particion interna estratificada de S_cal (Seccion 7.1)
# ---------------------------------------------------------------------------

_JRLL: np.ndarray = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL: np.ndarray = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BOUNDARY_PROBE_DELTA_RAD: float = 1.0e-4
_BOUNDARY_DEFAULT_SUBSEGMENTS: int = 32
_EDGE_SAGITTA_TOL_ARCSEC_AT_32: float = 0.15


def _validate_nside(nside: int) -> int:
    if isinstance(nside, bool) or not isinstance(nside, (int, np.integer)):
        raise TypeError(f"nside debe ser un entero potencia de 2 >= 1, recibido {nside!r}.")
    ns = int(nside)
    if ns < 1 or (ns & (ns - 1)) != 0:
        raise ValueError(f"nside debe ser potencia de 2 >= 1, recibido {nside!r}.")
    return ns


def _compact_even_bits_64(x: np.ndarray) -> np.ndarray:
    """Extrae los bits en posiciones pares (0, 2, 4, ...) de enteros int64 (decodificacion Morton)."""
    v = x & np.int64(0x5555555555555555)
    v = (v | (v >> 1)) & np.int64(0x3333333333333333)
    v = (v | (v >> 2)) & np.int64(0x0F0F0F0F0F0F0F0F)
    v = (v | (v >> 4)) & np.int64(0x00FF00FF00FF00FF)
    v = (v | (v >> 8)) & np.int64(0x0000FFFF0000FFFF)
    v = (v | (v >> 16)) & np.int64(0x00000000FFFFFFFF)
    return v


def healpix_ang2pix_nest(
    nside: int,
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
) -> np.ndarray:
    """Calcula el indice HEALPix NESTED ICRS (Gorski et al. 2005) en NumPy puro."""
    ns = _validate_nside(nside)

    ra_arr = np.asarray(ra_deg, dtype=np.float64)
    dec_arr = np.asarray(dec_deg, dtype=np.float64)
    if ra_arr.shape != dec_arr.shape:
        raise ValueError("ra_deg y dec_deg deben tener la misma forma.")
    if not (np.all(np.isfinite(ra_arr)) and np.all(np.isfinite(dec_arr))):
        raise ValueError("ra_deg y dec_deg deben ser finitos.")
    if np.any((dec_arr < -90.0) | (dec_arr > 90.0)):
        raise ValueError("dec_deg debe pertenecer a [-90, 90] deg.")

    dec_rad = np.deg2rad(dec_arr)
    z = np.sin(dec_rad)
    abs_z = np.abs(z)
    phi = np.mod(np.deg2rad(ra_arr), 2.0 * np.pi)
    tt = phi / (0.5 * np.pi)  # [0, 4)

    face_num = np.zeros(z.shape, dtype=np.int64)
    ix = np.zeros(z.shape, dtype=np.int64)
    iy = np.zeros(z.shape, dtype=np.int64)

    eq_mask = abs_z <= (2.0 / 3.0)
    if np.any(eq_mask):
        tt_eq = tt[eq_mask]
        z_eq = z[eq_mask]
        temp1 = ns * (0.5 + tt_eq)
        temp2 = ns * (0.75 * z_eq)
        jp = np.floor(temp1 - temp2).astype(np.int64)
        jm = np.floor(temp1 + temp2).astype(np.int64)
        ifp = jp // ns
        ifm = jm // ns
        face_eq = np.where(
            ifp == ifm,
            ifp | 4,
            np.where(ifp < ifm, ifp, ifm + 8),
        )
        face_num[eq_mask] = face_eq
        ix[eq_mask] = jm & (ns - 1)
        iy[eq_mask] = ns - (jp & (ns - 1)) - 1

    pol_mask = ~eq_mask
    if np.any(pol_mask):
        tt_p = tt[pol_mask]
        z_p = z[pol_mask]
        dec_p = dec_rad[pol_mask]
        ntt = np.minimum(np.floor(tt_p).astype(np.int64), 3)
        tp = tt_p - ntt
        # 1 - |sin(dec)| = cos^2(dec) / (1 + |sin(dec)|) evita cancelacion cerca de |dec|=90 deg
        one_minus_abs_z = (np.cos(dec_p) ** 2) / (1.0 + np.abs(z_p))
        tmp = ns * np.sqrt(3.0 * np.maximum(0.0, one_minus_abs_z))
        jp_p = np.minimum(np.floor(tp * tmp).astype(np.int64), ns - 1)
        jm_p = np.minimum(np.floor((1.0 - tp) * tmp).astype(np.int64), ns - 1)

        north = z_p > 0.0
        face_num[pol_mask] = np.where(north, ntt, ntt + 8)
        ix[pol_mask] = np.where(north, ns - jm_p - 1, jp_p)
        iy[pol_mask] = np.where(north, ns - jp_p - 1, jm_p)

    ipf = np.zeros(z.shape, dtype=np.int64)
    order = int(round(float(np.log2(ns))))
    for b in range(order):
        ipf |= (((ix >> b) & 1) << (2 * b)) | (((iy >> b) & 1) << (2 * b + 1))

    return face_num * (ns * ns) + ipf


def healpix_nest_pix2xyf(
    nside: int,
    pix: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decodifica `(face, ix, iy)` desde indices HEALPix NESTED en `[0, 12 * nside^2)`."""
    ns = _validate_nside(nside)
    if isinstance(pix, bool):
        raise TypeError("pix debe ser entero o arreglo entero, no bool.")
    raw_arr = np.asarray(pix)
    if raw_arr.dtype == bool or not np.issubdtype(raw_arr.dtype, np.integer):
        raise TypeError(f"pix debe tener dtype entero, recibido {raw_arr.dtype}.")

    pix_arr = np.asarray(raw_arr, dtype=np.int64)
    npface = ns * ns
    npix = 12 * npface
    if np.any((pix_arr < 0) | (pix_arr >= npix)):
        raise ValueError(f"Indice HEALPix NESTED fuera de rango [0, {npix}): {pix!r}.")

    face = pix_arr // npface
    ipf = pix_arr - face * npface
    ix = _compact_even_bits_64(ipf)
    iy = _compact_even_bits_64(ipf >> 1)
    return face, ix, iy


def healpix_xyf_to_icrs_deg(
    face: int | np.ndarray,
    x_f: float | np.ndarray,
    y_f: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Proyecta coordenadas fraccionales de cara `(face, x_f, y_f)` con `(x_f, y_f) in [0, 1]^2` a `(ra_deg, dec_deg)` ICRS."""
    if isinstance(face, bool):
        raise TypeError("face debe ser entero o arreglo entero, no bool.")
    face_raw = np.asarray(face)
    if face_raw.dtype == bool or not np.issubdtype(face_raw.dtype, np.integer):
        raise TypeError(f"face debe tener dtype entero, recibido {face_raw.dtype}.")
    if np.any((face_raw < 0) | (face_raw > 11)):
        raise ValueError(f"face debe pertenecer a [0, 11], recibido {face!r}.")

    xf_raw = np.asarray(x_f, dtype=np.float64)
    yf_raw = np.asarray(y_f, dtype=np.float64)
    if not (np.all(np.isfinite(xf_raw)) and np.all(np.isfinite(yf_raw))):
        raise ValueError("x_f y y_f deben ser finitos.")
    if np.any((xf_raw < 0.0) | (xf_raw > 1.0) | (yf_raw < 0.0) | (yf_raw > 1.0)):
        raise ValueError("x_f y y_f deben pertenecer a [0, 1].")

    face_b, xf_b, yf_b = np.broadcast_arrays(
        np.asarray(face_raw, dtype=np.int64),
        xf_raw,
        yf_raw,
    )
    out_shape = face_b.shape

    jr = _JRLL[face_b] - xf_b - yf_b
    jpll = _JPLL[face_b].astype(np.float64)

    nr = np.ones(out_shape, dtype=np.float64)
    z = (2.0 - jr) * (2.0 / 3.0)
    cos_dec = np.sqrt(np.maximum(0.0, 1.0 - z * z))

    north_mask = jr < 1.0
    if np.any(north_mask):
        nr_n = np.maximum(0.0, jr[north_mask])
        nr2_n = nr_n * nr_n
        nr[north_mask] = nr_n
        z[north_mask] = 1.0 - nr2_n / 3.0
        cos_dec[north_mask] = nr_n * np.sqrt(np.maximum(0.0, (2.0 - nr2_n / 3.0) / 3.0))

    south_mask = jr > 3.0
    if np.any(south_mask):
        nr_s = np.maximum(0.0, 4.0 - jr[south_mask])
        nr2_s = nr_s * nr_s
        nr[south_mask] = nr_s
        z[south_mask] = -1.0 + nr2_s / 3.0
        cos_dec[south_mask] = nr_s * np.sqrt(np.maximum(0.0, (2.0 - nr2_s / 3.0) / 3.0))

    # Evitar division por cero en los polos exactos jr == 0 (polo norte) y jr == 4 (polo sur)
    non_pole = nr > 1.0e-15
    safe_nr = np.where(non_pole, nr, 1.0)
    ratio = np.where(non_pole, (xf_b - yf_b) / safe_nr, 0.0)

    phi = (0.25 * np.pi) * (jpll + ratio)
    ra_deg = np.mod(np.rad2deg(phi), 360.0)
    ra_deg = np.where(ra_deg >= 360.0, 0.0, ra_deg)
    dec_deg = np.rad2deg(np.arctan2(z, cos_dec))

    return np.asarray(ra_deg, dtype=np.float64), np.asarray(dec_deg, dtype=np.float64)


def healpix_pix2ang_nest(
    nside: int,
    pix: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula `(ra_deg, dec_deg)` ICRS de los centros `(ix + 0.5)/nside, (iy + 0.5)/nside` en esquema NESTED."""
    ns = _validate_nside(nside)
    face, ix, iy = healpix_nest_pix2xyf(ns, pix)
    inv_ns = 1.0 / float(ns)
    x_f = (ix.astype(np.float64) + 0.5) * inv_ns
    y_f = (iy.astype(np.float64) + 0.5) * inv_ns
    return healpix_xyf_to_icrs_deg(face, x_f, y_f)


def _unit_vectors_to_icrs_deg(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_xy = np.hypot(xyz[..., 0], xyz[..., 1])
    ra_deg = np.mod(np.rad2deg(np.arctan2(xyz[..., 1], xyz[..., 0])), 360.0)
    ra_deg = np.where(ra_deg >= 360.0, 0.0, ra_deg)
    dec_deg = np.rad2deg(np.arctan2(xyz[..., 2], r_xy))
    return ra_deg, dec_deg


@dataclass(frozen=True)
class _CellBoundaryGeometry:
    """Geometria exacta en S^2 y vecindad topologica de una celda HEALPix NESTED."""

    nside: int
    pix: int
    face: int
    ix: int
    iy: int
    edge_points_xyz: np.ndarray  # shape (4, n_subsegments + 1, 3)
    vertices_xyz: np.ndarray  # shape (4, 3)
    edge_neighbor: tuple[int, int, int, int]
    vertex_neighbors: tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]


_CELL_GEOMETRY_CACHE: dict[tuple[int, int, int], _CellBoundaryGeometry] = {}
_CELL_GEOMETRY_CACHE_MAX: int = 8192


def _compute_cell_boundary_geometry(
    nside: int,
    pix: int,
    n_subsegments: int = _BOUNDARY_DEFAULT_SUBSEGMENTS,
) -> _CellBoundaryGeometry:
    """Construye los 4 bordes y 4 vertices de `pix` en `S^2` y descubre vecinos por arista y vertice."""
    ns = _validate_nside(nside)
    if isinstance(pix, bool) or not isinstance(pix, (int, np.integer)):
        raise TypeError(f"pix debe ser entero, recibido {pix!r}.")
    if isinstance(n_subsegments, bool) or not isinstance(n_subsegments, (int, np.integer)):
        raise TypeError(f"n_subsegments debe ser entero >= 1, recibido {n_subsegments!r}.")
    n_sub = int(n_subsegments)
    if n_sub < 1:
        raise ValueError(f"n_subsegments debe ser >= 1, recibido {n_sub}.")

    pix_i = int(pix)
    cache_key = (ns, pix_i, n_sub)
    cached = _CELL_GEOMETRY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    face_arr, ix_arr, iy_arr = healpix_nest_pix2xyf(ns, pix_i)
    face_i = int(face_arr)
    ix_i = int(ix_arr)
    iy_i = int(iy_arr)

    inv_ns = 1.0 / float(ns)
    x0 = ix_i * inv_ns
    x1 = (ix_i + 1) * inv_ns
    y0 = iy_i * inv_ns
    y1 = (iy_i + 1) * inv_ns
    xc = (ix_i + 0.5) * inv_ns
    yc = (iy_i + 0.5) * inv_ns

    # Parametrizacion ciclica de las 4 aristas:
    # e=0: (x0,y0)->(x1,y0); e=1: (x1,y0)->(x1,y1); e=2: (x1,y1)->(x0,y1); e=3: (x0,y1)->(x0,y0)
    t = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)
    edges_xf = np.stack(
        (
            x0 + t * (x1 - x0),
            np.full_like(t, x1),
            x1 - t * (x1 - x0),
            np.full_like(t, x0),
        ),
        axis=0,
    )
    edges_yf = np.stack(
        (
            np.full_like(t, y0),
            y0 + t * (y1 - y0),
            np.full_like(t, y1),
            y1 - t * (y1 - y0),
        ),
        axis=0,
    )
    edges_xf = np.clip(edges_xf, 0.0, 1.0)
    edges_yf = np.clip(edges_yf, 0.0, 1.0)

    # Puntos auxiliares en (x_f, y_f) para tangente en el punto medio y orientacion interior
    dt_xy = 1.0e-3 * inv_ns
    din_xy = 1.0e-2 * inv_ns
    aux_xf = np.array(
        [
            # midpoints e=0..3
            xc, x1, xc, x0,
            # minus-tangent e=0..3
            xc - dt_xy, x1, xc + dt_xy, x0,
            # plus-tangent e=0..3
            xc + dt_xy, x1, xc - dt_xy, x0,
            # interior points e=0..3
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

    n_edge_pts = 4 * (n_sub + 1)
    all_xf = np.concatenate((edges_xf.ravel(), aux_xf))
    all_yf = np.concatenate((edges_yf.ravel(), aux_yf))
    all_faces = np.full(all_xf.shape, face_i, dtype=np.int64)

    ra_all, dec_all = healpix_xyf_to_icrs_deg(all_faces, all_xf, all_yf)
    ux_all, uy_all, uz_all = _icrs_unit_vectors(ra_all, dec_all)
    xyz_all = np.column_stack((ux_all, uy_all, uz_all))

    edge_points_xyz = xyz_all[:n_edge_pts].reshape(4, n_sub + 1, 3)
    vertices_xyz = edge_points_xyz[:, 0, :].copy()  # v0=(x0,y0), v1=(x1,y0), v2=(x1,y1), v3=(x0,y1)

    aux_xyz = xyz_all[n_edge_pts:]
    u_mid = aux_xyz[0:4]
    u_minus = aux_xyz[4:8]
    u_plus = aux_xyz[8:12]
    u_in = aux_xyz[12:16]

    delta_rad = min(_BOUNDARY_PROBE_DELTA_RAD, 0.01 * inv_ns)
    cos_d = float(np.cos(delta_rad))
    sin_d = float(np.sin(delta_rad))

    # 4 sondeos perpendiculares hacia afuera desde los puntos medios de cada arista
    edge_probes = np.empty((4, 3), dtype=np.float64)
    for e_idx in range(4):
        um = u_mid[e_idx]
        t_raw = u_plus[e_idx] - u_minus[e_idx]
        t_perp = t_raw - float(np.dot(t_raw, um)) * um
        t_hat = t_perp / float(np.linalg.norm(t_perp))
        n_hat = np.cross(um, t_hat)
        n_hat = n_hat / float(np.linalg.norm(n_hat))
        if float(np.dot(n_hat, u_in[e_idx] - um)) > 0.0:
            n_hat = -n_hat
        edge_probes[e_idx] = cos_d * um + sin_d * n_hat

    # Anillo de 12 puntos a radio delta_rad alrededor de cada uno de los 4 vertices
    ring_angles = (np.arange(12, dtype=np.float64) + 0.5) * (2.0 * np.pi / 12.0)
    cos_ring = np.cos(ring_angles)[:, None]
    sin_ring = np.sin(ring_angles)[:, None]
    vertex_probes = np.empty((4, 12, 3), dtype=np.float64)
    for v_idx in range(4):
        uv = vertices_xyz[v_idx]
        ref = np.array([0.0, 0.0, 1.0]) if abs(float(uv[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(ref, uv)
        e1 = e1 / float(np.linalg.norm(e1))
        e2 = np.cross(uv, e1)
        vertex_probes[v_idx] = cos_d * uv[None, :] + sin_d * (cos_ring * e1[None, :] + sin_ring * e2[None, :])

    all_probes = np.vstack((edge_probes, vertex_probes.reshape(48, 3)))
    probe_ra, probe_dec = _unit_vectors_to_icrs_deg(all_probes)
    probe_pix = healpix_ang2pix_nest(ns, probe_ra, probe_dec)

    edge_neighbor = (
        int(probe_pix[0]),
        int(probe_pix[1]),
        int(probe_pix[2]),
        int(probe_pix[3]),
    )
    ring_pix = probe_pix[4:].reshape(4, 12)
    vertex_neighbors = (
        frozenset(int(p) for p in ring_pix[0]),
        frozenset(int(p) for p in ring_pix[1]),
        frozenset(int(p) for p in ring_pix[2]),
        frozenset(int(p) for p in ring_pix[3]),
    )

    geom = _CellBoundaryGeometry(
        nside=ns,
        pix=pix_i,
        face=face_i,
        ix=ix_i,
        iy=iy_i,
        edge_points_xyz=edge_points_xyz,
        vertices_xyz=vertices_xyz,
        edge_neighbor=edge_neighbor,
        vertex_neighbors=vertex_neighbors,
    )
    if len(_CELL_GEOMETRY_CACHE) >= _CELL_GEOMETRY_CACHE_MAX:
        _CELL_GEOMETRY_CACHE.clear()
    _CELL_GEOMETRY_CACHE[cache_key] = geom
    return geom


def _classify_galactic_b_stratum(galactic_b_deg: float) -> str:
    b_val = float(galactic_b_deg)
    if not np.isfinite(b_val) or b_val < -90.0 or b_val > 90.0:
        raise ValueError(
            f"galactic_b_deg debe ser finito en [-90, 90], recibido {galactic_b_deg!r}."
        )
    abs_b = abs(b_val)
    if abs_b < 10.0:
        return "abs_b_lt_10"
    if abs_b < 20.0:
        return "abs_b_10_to_20"
    return "abs_b_ge_20"


def galactic_b_stratum(galactic_b_deg: float) -> str:
    """Clasifica `|b|` galactica [deg] en `abs_b_lt_10`, `abs_b_10_to_20` o `abs_b_ge_20`."""
    return _classify_galactic_b_stratum(galactic_b_deg)


@dataclass(frozen=True)
class ScalCellInfo:
    """Metadatos de una celda HEALPix NESTED candidata dentro de `S_cal` (Seccion 7.1)."""

    pix: int
    nside: int
    ra_center_deg: float
    dec_center_deg: float
    galactic_b_deg: float
    density_proxy: float
    n_silicon_points: int
    sectors: tuple[int, ...]

    def __post_init__(self) -> None:
        ns = _validate_nside(self.nside)
        if isinstance(self.pix, bool) or not isinstance(self.pix, (int, np.integer)):
            raise TypeError(f"pix debe ser entero, recibido {self.pix!r}.")
        pix_i = int(self.pix)
        npix = 12 * ns * ns
        if pix_i < 0 or pix_i >= npix:
            raise ValueError(f"pix fuera de rango [0, {npix}): {pix_i}.")

        ra_f = float(self.ra_center_deg)
        dec_f = float(self.dec_center_deg)
        b_f = float(self.galactic_b_deg)
        dens_f = float(self.density_proxy)
        if not (np.isfinite(ra_f) and np.isfinite(dec_f)):
            raise ValueError("ra_center_deg y dec_center_deg deben ser finitos.")
        if dec_f < -90.0 or dec_f > 90.0:
            raise ValueError(f"dec_center_deg fuera de [-90, 90]: {dec_f}.")
        _classify_galactic_b_stratum(b_f)
        if not np.isfinite(dens_f) or dens_f < 0.0:
            raise ValueError(
                f"density_proxy debe ser finito y >= 0, recibido {self.density_proxy!r}."
            )

        if isinstance(self.n_silicon_points, bool) or not isinstance(
            self.n_silicon_points, (int, np.integer)
        ):
            raise TypeError(
                f"n_silicon_points debe ser entero >= 0, recibido {self.n_silicon_points!r}."
            )
        n_pts = int(self.n_silicon_points)
        if n_pts < 0:
            raise ValueError(f"n_silicon_points debe ser >= 0, recibido {n_pts}.")

        norm_sectors = _normalize_sector_tuple(self.sectors, "sectors")

        object.__setattr__(self, "pix", pix_i)
        object.__setattr__(self, "nside", ns)
        object.__setattr__(self, "ra_center_deg", ra_f)
        object.__setattr__(self, "dec_center_deg", dec_f)
        object.__setattr__(self, "galactic_b_deg", b_f)
        object.__setattr__(self, "density_proxy", dens_f)
        object.__setattr__(self, "n_silicon_points", n_pts)
        object.__setattr__(self, "sectors", norm_sectors)

    @property
    def galactic_b_stratum(self) -> str:
        """Estrato de latitud galactica `|b|` de la celda (`abs_b_lt_10`, `abs_b_10_to_20`, `abs_b_ge_20`)."""
        return _classify_galactic_b_stratum(self.galactic_b_deg)


def _normalize_healpix_cell_tuple(
    cells: Iterable[int],
    nside: int,
    field_name: str,
) -> tuple[int, ...]:
    if isinstance(cells, (str, bytes)):
        raise TypeError(f"{field_name} debe ser una secuencia de enteros, recibido {cells!r}.")
    npix = 12 * nside * nside
    cleaned: list[int] = []
    for c in cells:
        if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
            raise TypeError(f"{field_name} debe contener enteros HEALPix, recibido {c!r}.")
        ci = int(c)
        if ci < 0 or ci >= npix:
            raise ValueError(f"{field_name} fuera de rango [0, {npix}): {ci}.")
        cleaned.append(ci)
    if len(cleaned) == 0:
        raise ValueError(f"{field_name} no puede ser vacia.")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"{field_name} contiene celdas duplicadas: {cleaned!r}.")
    return tuple(sorted(cleaned))


@dataclass(frozen=True)
class ScalSplitManifest:
    """Manifiesto inmutable y sellable por SHA-256 para `S_cal_fit` / `S_cal_holdout` (Seccion 7.1)."""

    version: str
    parent_manifest_version: str
    parent_manifest_sha256: str
    nside: int = SCAL_SPLIT_NSIDE
    fit_fraction_target: float = SCAL_SPLIT_FIT_FRACTION
    guard_radius_arcsec: float = SCAL_SPLIT_GUARD_RADIUS_ARCSEC
    seed: int = 20261228
    density_source: str = "analytic_galactic_disk_proxy"
    fit_cells: tuple[int, ...] = ()
    holdout_cells: tuple[int, ...] = ()
    strata_summary: dict[str, dict[str, int]] = field(default_factory=dict)
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version debe ser un string no vacio.")
        if not isinstance(self.parent_manifest_version, str) or not self.parent_manifest_version.strip():
            raise ValueError("parent_manifest_version debe ser un string no vacio.")
        if (
            not isinstance(self.parent_manifest_sha256, str)
            or _HEX64_RE.fullmatch(self.parent_manifest_sha256) is None
        ):
            raise ValueError(
                "parent_manifest_sha256 debe ser un string hexadecimal de 64 caracteres."
            )

        ns = _validate_nside(self.nside)
        fit_frac = float(self.fit_fraction_target)
        if not np.isfinite(fit_frac) or not (0.0 < fit_frac < 1.0):
            raise ValueError(
                f"fit_fraction_target debe cumplir 0.0 < fit_fraction_target < 1.0, recibido {self.fit_fraction_target!r}."
            )
        guard_rad = float(self.guard_radius_arcsec)
        if not np.isfinite(guard_rad) or guard_rad <= 0.0:
            raise ValueError(
                f"guard_radius_arcsec debe ser finito y > 0, recibido {self.guard_radius_arcsec!r}."
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError(f"seed debe ser un entero, recibido {self.seed!r}.")
        seed_i = int(self.seed)
        if not isinstance(self.density_source, str) or not self.density_source.strip():
            raise ValueError("density_source debe ser un string no vacio.")

        norm_fit = _normalize_healpix_cell_tuple(self.fit_cells, ns, "fit_cells")
        norm_holdout = _normalize_healpix_cell_tuple(self.holdout_cells, ns, "holdout_cells")

        overlap = set(norm_fit) & set(norm_holdout)
        if overlap:
            raise ValueError(
                f"Solapamiento prohibido entre fit_cells y holdout_cells: {sorted(overlap)}."
            )

        if not isinstance(self.strata_summary, Mapping):
            raise TypeError("strata_summary debe ser un mapeo.")
        norm_strata: dict[str, dict[str, int]] = {}
        for k_raw in sorted(self.strata_summary.keys(), key=str):
            if not isinstance(k_raw, str) or not k_raw.strip():
                raise ValueError(f"Clave invalida en strata_summary: {k_raw!r}.")
            sub_map = self.strata_summary[k_raw]
            if not isinstance(sub_map, Mapping):
                raise TypeError(f"strata_summary[{k_raw!r}] debe ser un mapeo.")
            norm_sub: dict[str, int] = {}
            for sk, sv in sorted(sub_map.items(), key=lambda item: str(item[0])):
                if isinstance(sv, bool) or not isinstance(sv, (int, np.integer)):
                    raise TypeError(
                        f"strata_summary[{k_raw!r}][{sk!r}] debe ser entero, recibido {sv!r}."
                    )
                sv_i = int(sv)
                if sv_i < 0:
                    raise ValueError(
                        f"strata_summary[{k_raw!r}][{sk!r}] debe ser >= 0, recibido {sv_i}."
                    )
                norm_sub[str(sk)] = sv_i
            if {"n_total", "n_fit", "n_holdout"} <= set(norm_sub.keys()):
                if norm_sub["n_fit"] + norm_sub["n_holdout"] != norm_sub["n_total"]:
                    raise ValueError(
                        f"Inconsistencia de conteos en strata_summary[{k_raw!r}]: {norm_sub!r}."
                    )
            norm_strata[k_raw] = norm_sub

        object.__setattr__(self, "parent_manifest_sha256", self.parent_manifest_sha256.lower())
        object.__setattr__(self, "nside", ns)
        object.__setattr__(self, "fit_fraction_target", fit_frac)
        object.__setattr__(self, "guard_radius_arcsec", guard_rad)
        object.__setattr__(self, "seed", seed_i)
        object.__setattr__(self, "fit_cells", norm_fit)
        object.__setattr__(self, "holdout_cells", norm_holdout)
        object.__setattr__(self, "strata_summary", norm_strata)

        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or self.sha256 != self.compute_sha256():
                raise ValueError(
                    "sha256 provisto no coincide con el hash canonico de ScalSplitManifest."
                )

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "density_source": self.density_source,
            "fit_cells": list(self.fit_cells),
            "fit_fraction_target": self.fit_fraction_target,
            "guard_radius_arcsec": self.guard_radius_arcsec,
            "holdout_cells": list(self.holdout_cells),
            "nside": self.nside,
            "parent_manifest_sha256": self.parent_manifest_sha256,
            "parent_manifest_version": self.parent_manifest_version,
            "seed": self.seed,
            "strata_summary": {
                k: dict(self.strata_summary[k]) for k in sorted(self.strata_summary.keys())
            },
            "version": self.version,
        }

    def canonical_json(self) -> str:
        """Serializacion JSON determinista y ordenada excluyendo `sha256`."""
        return json.dumps(
            self._canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def compute_sha256(self) -> str:
        """Calcula el hash SHA-256 hexadecimal sobre `canonical_json()`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def sealed(self) -> ScalSplitManifest:
        """Devuelve una copia del manifiesto sellada con su `sha256`."""
        return ScalSplitManifest(
            version=self.version,
            parent_manifest_version=self.parent_manifest_version,
            parent_manifest_sha256=self.parent_manifest_sha256,
            nside=self.nside,
            fit_fraction_target=self.fit_fraction_target,
            guard_radius_arcsec=self.guard_radius_arcsec,
            seed=self.seed,
            density_source=self.density_source,
            fit_cells=self.fit_cells,
            holdout_cells=self.holdout_cells,
            strata_summary={k: dict(v) for k, v in self.strata_summary.items()},
            sha256=self.compute_sha256(),
        )

    def to_dict(self, include_sha256: bool = True) -> dict[str, Any]:
        """Convierte el manifiesto a diccionario serializable a JSON."""
        payload = self._canonical_payload()
        if include_sha256:
            payload["sha256"] = self.sha256 if self.sha256 is not None else self.compute_sha256()
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScalSplitManifest:
        """Reconstruye y valida un `ScalSplitManifest` desde un diccionario."""
        raw_strata = data.get("strata_summary", {})
        return cls(
            version=str(data["version"]),
            parent_manifest_version=str(data["parent_manifest_version"]),
            parent_manifest_sha256=str(data["parent_manifest_sha256"]),
            nside=int(data["nside"]),
            fit_fraction_target=float(data["fit_fraction_target"]),
            guard_radius_arcsec=float(data["guard_radius_arcsec"]),
            seed=int(data["seed"]),
            density_source=str(data["density_source"]),
            fit_cells=tuple(data["fit_cells"]),
            holdout_cells=tuple(data["holdout_cells"]),
            strata_summary={str(k): dict(raw_strata[k]) for k in raw_strata},
            sha256=data.get("sha256"),
        )


def build_scal_split_manifest(
    parent_manifest: PartitionManifest,
    cell_infos: Sequence[ScalCellInfo],
    *,
    version: str = "c1-scal-split-nside16-v1",
    fit_fraction: float = SCAL_SPLIT_FIT_FRACTION,
    guard_radius_arcsec: float = SCAL_SPLIT_GUARD_RADIUS_ARCSEC,
    seed: int = 20261228,
    density_source: str = "analytic_galactic_disk_proxy",
) -> ScalSplitManifest:
    """Construye un `ScalSplitManifest` estratificado por `|b|` y cuartiles de densidad `Q1..Q4`."""
    if not isinstance(parent_manifest, PartitionManifest):
        raise TypeError("parent_manifest debe ser instancia de PartitionManifest.")
    infos = list(cell_infos)
    if len(infos) < 2:
        raise ValueError(
            "cell_infos debe contener al menos 2 celdas para poblar S_cal_fit y S_cal_holdout."
        )
    for item in infos:
        if not isinstance(item, ScalCellInfo):
            raise TypeError(
                f"Cada elemento de cell_infos debe ser ScalCellInfo, recibido {type(item).__name__}."
            )

    fit_frac = float(fit_fraction)
    if not np.isfinite(fit_frac) or not (0.0 < fit_frac < 1.0):
        raise ValueError(
            f"fit_fraction debe cumplir 0.0 < fit_fraction < 1.0, recibido {fit_fraction!r}."
        )
    guard_rad = float(guard_radius_arcsec)
    if not np.isfinite(guard_rad) or guard_rad <= 0.0:
        raise ValueError(
            f"guard_radius_arcsec debe ser finito y > 0, recibido {guard_radius_arcsec!r}."
        )
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed debe ser un entero, recibido {seed!r}.")
    seed_i = int(seed)

    nside_common = infos[0].nside
    seen_pix: set[int] = set()
    by_b_stratum: dict[str, list[ScalCellInfo]] = {s: [] for s in VALID_GALACTIC_B_STRATA}

    for info in infos:
        if info.nside != nside_common:
            raise ValueError(
                f"Todas las celdas deben compartir el mismo nside ({nside_common}), recibido {info.nside}."
            )
        if not np.isfinite(info.density_proxy) or info.density_proxy < 0.0:
            raise ValueError(
                f"density_proxy invalido en pix={info.pix}: {info.density_proxy!r}."
            )
        if info.pix in seen_pix:
            raise ValueError(f"Celda HEALPix duplicada en cell_infos: pix={info.pix}.")
        seen_pix.add(info.pix)
        by_b_stratum[info.galactic_b_stratum].append(info)

    # Asignar cuartiles Q1..Q4 dentro de cada estrato |b| ordenando por (density_proxy, pix)
    sub_strata_pix: dict[tuple[str, int], list[int]] = {}
    for b_stratum in VALID_GALACTIC_B_STRATA:
        cells_b = sorted(
            by_b_stratum[b_stratum],
            key=lambda c: (float(c.density_proxy), int(c.pix)),
        )
        n_stratum = len(cells_b)
        for q in (1, 2, 3, 4):
            sub_strata_pix[(b_stratum, q)] = []
        for rank, cell in enumerate(cells_b):
            q = 1 + (4 * rank) // n_stratum
            sub_strata_pix[(b_stratum, q)].append(cell.pix)

    rng = np.random.default_rng(seed_i)
    residual_acc: float = 0.0
    fit_list: list[int] = []
    holdout_list: list[int] = []
    strata_summary: dict[str, dict[str, int]] = {}
    last_populated_key: str | None = None

    for b_stratum in VALID_GALACTIC_B_STRATA:
        for q in (1, 2, 3, 4):
            pix_group = sub_strata_pix[(b_stratum, q)]
            n_sub = len(pix_group)
            if n_sub == 0:
                continue

            ideal_fit = n_sub * fit_frac + residual_acc
            n_fit = int(np.floor(ideal_fit + 0.5))
            if n_sub >= 2:
                n_fit = min(max(n_fit, 1), n_sub - 1)
            else:
                n_fit = min(max(n_fit, 0), n_sub)
            residual_acc = ideal_fit - float(n_fit)

            shuffled = rng.permutation(np.asarray(pix_group, dtype=np.int64))
            fit_list.extend(int(p) for p in shuffled[:n_fit])
            holdout_list.extend(int(p) for p in shuffled[n_fit:])

            summary_key = f"{b_stratum}|Q{q}"
            strata_summary[summary_key] = {
                "n_total": int(n_sub),
                "n_fit": int(n_fit),
                "n_holdout": int(n_sub - n_fit),
            }
            last_populated_key = summary_key

    # Caso degenerado extremo: todos los sub-estratos tenian n_sub == 1 y redondearon al mismo lado
    if len(holdout_list) == 0 and len(fit_list) >= 2 and last_populated_key is not None:
        moved = fit_list.pop()
        holdout_list.append(moved)
        strata_summary[last_populated_key]["n_fit"] -= 1
        strata_summary[last_populated_key]["n_holdout"] += 1
    elif len(fit_list) == 0 and len(holdout_list) >= 2 and last_populated_key is not None:
        moved = holdout_list.pop()
        fit_list.append(moved)
        strata_summary[last_populated_key]["n_holdout"] -= 1
        strata_summary[last_populated_key]["n_fit"] += 1

    manifest = ScalSplitManifest(
        version=version,
        parent_manifest_version=parent_manifest.version,
        parent_manifest_sha256=parent_manifest.compute_sha256(),
        nside=nside_common,
        fit_fraction_target=fit_frac,
        guard_radius_arcsec=guard_rad,
        seed=seed_i,
        density_source=density_source,
        fit_cells=tuple(sorted(fit_list)),
        holdout_cells=tuple(sorted(holdout_list)),
        strata_summary=strata_summary,
    )
    return manifest.sealed()


@dataclass(frozen=True)
class _CachedCellOppositeBoundary:
    """Segmentos de cuerda 3D y vertices de `pix` que colindan con el split opuesto."""

    split_label: str
    is_interior: bool
    seg_a: np.ndarray  # shape (M, 3)
    seg_ab: np.ndarray  # shape (M, 3)
    seg_ab_norm2: np.ndarray  # shape (M,)
    opp_vertices: np.ndarray  # shape (K, 3)
    sagitta_tol_arcsec: float


_SPLIT_SETS_CACHE: dict[str, tuple[frozenset[int], frozenset[int]]] = {}
_SPLIT_SETS_CACHE_MAX: int = 32
_SPLIT_CELL_BOUNDARY_CACHE: dict[tuple[str, int], _CachedCellOppositeBoundary] = {}
_SPLIT_CELL_BOUNDARY_CACHE_MAX: int = 16384


def _get_split_sets(split_manifest: ScalSplitManifest) -> tuple[str, frozenset[int], frozenset[int]]:
    split_sha = (
        split_manifest.sha256
        if split_manifest.sha256 is not None
        else split_manifest.compute_sha256()
    )
    cached = _SPLIT_SETS_CACHE.get(split_sha)
    if cached is not None:
        return split_sha, cached[0], cached[1]
    fit_set = frozenset(split_manifest.fit_cells)
    holdout_set = frozenset(split_manifest.holdout_cells)
    if len(_SPLIT_SETS_CACHE) >= _SPLIT_SETS_CACHE_MAX:
        _SPLIT_SETS_CACHE.clear()
    _SPLIT_SETS_CACHE[split_sha] = (fit_set, holdout_set)
    return split_sha, fit_set, holdout_set


def _get_cell_opposite_boundary(
    split_sha: str,
    nside: int,
    pix: int,
    fit_set: frozenset[int],
    holdout_set: frozenset[int],
    n_subsegments: int = _BOUNDARY_DEFAULT_SUBSEGMENTS,
) -> _CachedCellOppositeBoundary | None:
    if pix in fit_set:
        split_label = "S_cal_fit"
        opposite_set = holdout_set
    elif pix in holdout_set:
        split_label = "S_cal_holdout"
        opposite_set = fit_set
    else:
        return None

    cache_key = (split_sha, pix)
    cached = _SPLIT_CELL_BOUNDARY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    geom = _compute_cell_boundary_geometry(nside, pix, n_subsegments=n_subsegments)
    opp_edges = [e for e in range(4) if geom.edge_neighbor[e] in opposite_set]
    opp_verts = [v for v in range(4) if bool(geom.vertex_neighbors[v] & opposite_set)]

    if not opp_edges and not opp_verts:
        empty_3 = np.empty((0, 3), dtype=np.float64)
        entry = _CachedCellOppositeBoundary(
            split_label=split_label,
            is_interior=True,
            seg_a=empty_3,
            seg_ab=empty_3,
            seg_ab_norm2=np.empty((0,), dtype=np.float64),
            opp_vertices=empty_3,
            sagitta_tol_arcsec=0.0,
        )
    else:
        if opp_edges:
            sel_edges = geom.edge_points_xyz[opp_edges]  # (E, n_sub + 1, 3)
            seg_a = sel_edges[:, :-1, :].reshape(-1, 3)
            seg_b = sel_edges[:, 1:, :].reshape(-1, 3)
            seg_ab = seg_b - seg_a
            seg_ab_norm2 = np.sum(seg_ab * seg_ab, axis=1)
        else:
            seg_a = np.empty((0, 3), dtype=np.float64)
            seg_ab = np.empty((0, 3), dtype=np.float64)
            seg_ab_norm2 = np.empty((0,), dtype=np.float64)

        if opp_verts:
            vert_xyz = geom.vertices_xyz[opp_verts]
        else:
            vert_xyz = np.empty((0, 3), dtype=np.float64)

        sagitta_tol = _EDGE_SAGITTA_TOL_ARCSEC_AT_32 * ((32.0 / float(n_subsegments)) ** 2)
        entry = _CachedCellOppositeBoundary(
            split_label=split_label,
            is_interior=False,
            seg_a=seg_a,
            seg_ab=seg_ab,
            seg_ab_norm2=seg_ab_norm2,
            opp_vertices=vert_xyz,
            sagitta_tol_arcsec=sagitta_tol,
        )

    if len(_SPLIT_CELL_BOUNDARY_CACHE) >= _SPLIT_CELL_BOUNDARY_CACHE_MAX:
        _SPLIT_CELL_BOUNDARY_CACHE.clear()
    _SPLIT_CELL_BOUNDARY_CACHE[cache_key] = entry
    return entry


def _min_dist_to_opposite_boundary_arcsec(
    u_xyz: np.ndarray,
    entry: _CachedCellOppositeBoundary,
) -> np.ndarray:
    """Distancia angular conservadora [arcsec] desde vectores unitarios `u_xyz` `(N, 3)` a la frontera opuesta."""
    n_pts = u_xyz.shape[0]
    min_dist = np.full(n_pts, np.inf, dtype=np.float64)

    if entry.seg_a.shape[0] > 0:
        # Proyeccion exacta sobre cada segmento de cuerda 3D a -> b
        diff_a = u_xyz[:, None, :] - entry.seg_a[None, :, :]  # (N, M, 3)
        safe_norm2 = np.where(entry.seg_ab_norm2 > 0.0, entry.seg_ab_norm2, 1.0)
        t_proj = np.sum(diff_a * entry.seg_ab[None, :, :], axis=2) / safe_norm2[None, :]
        t_proj = np.where(entry.seg_ab_norm2[None, :] > 0.0, np.clip(t_proj, 0.0, 1.0), 0.0)
        proj = entry.seg_a[None, :, :] + t_proj[:, :, None] * entry.seg_ab[None, :, :]
        chord_d = np.linalg.norm(u_xyz[:, None, :] - proj, axis=2)
        arc_arcsec = np.rad2deg(2.0 * np.arcsin(np.clip(0.5 * chord_d, 0.0, 1.0))) * 3600.0
        conservative_arcsec = np.maximum(0.0, arc_arcsec - entry.sagitta_tol_arcsec)
        min_dist = np.minimum(min_dist, np.min(conservative_arcsec, axis=1))

    if entry.opp_vertices.shape[0] > 0:
        v_chord = np.linalg.norm(u_xyz[:, None, :] - entry.opp_vertices[None, :, :], axis=2)
        v_arc_arcsec = np.rad2deg(2.0 * np.arcsin(np.clip(0.5 * v_chord, 0.0, 1.0))) * 3600.0
        min_dist = np.minimum(min_dist, np.min(v_arc_arcsec, axis=1))

    return min_dist


def _verify_parent_and_split_manifests(
    parent_manifest: PartitionManifest,
    split_manifest: ScalSplitManifest,
) -> None:
    if not isinstance(parent_manifest, PartitionManifest):
        raise TypeError("parent_manifest debe ser instancia de PartitionManifest.")
    if not isinstance(split_manifest, ScalSplitManifest):
        raise TypeError("split_manifest debe ser instancia de ScalSplitManifest.")
    if parent_manifest.compute_sha256() != split_manifest.parent_manifest_sha256:
        raise ValueError(
            "El SHA-256 de parent_manifest no coincide con split_manifest.parent_manifest_sha256."
        )


def assign_scal_split(
    ra_deg: float,
    dec_deg: float,
    sector: int,
    parent_manifest: PartitionManifest,
    split_manifest: ScalSplitManifest,
) -> str | None:
    """Asigna `"S_cal_fit"`, `"S_cal_holdout"` o `None` con banda de guarda `>= guard_radius_arcsec`."""
    _verify_parent_and_split_manifests(parent_manifest, split_manifest)

    if assign_sky_partition(ra_deg, dec_deg, sector, parent_manifest) != "S_cal":
        return None

    ra_f = float(ra_deg)
    dec_f = float(dec_deg)
    pix = int(healpix_ang2pix_nest(split_manifest.nside, ra_f, dec_f))
    split_sha, fit_set, holdout_set = _get_split_sets(split_manifest)
    entry = _get_cell_opposite_boundary(
        split_sha,
        split_manifest.nside,
        pix,
        fit_set,
        holdout_set,
    )
    if entry is None:
        return None
    if entry.is_interior:
        return entry.split_label

    ux, uy, uz = _icrs_unit_vectors(ra_f, dec_f)
    u_xyz = np.array([[float(ux), float(uy), float(uz)]], dtype=np.float64)
    min_dist_arcsec = float(_min_dist_to_opposite_boundary_arcsec(u_xyz, entry)[0])
    half_guard_arcsec = 0.5 * split_manifest.guard_radius_arcsec
    if min_dist_arcsec < half_guard_arcsec:
        return None
    return entry.split_label


def assign_scal_split_batch(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    sectors: np.ndarray | int,
    parent_manifest: PartitionManifest,
    split_manifest: ScalSplitManifest,
) -> np.ndarray:
    """Version vectorizada de `assign_scal_split`; devuelve arreglo `dtype=object` con `"S_cal_fit"`, `"S_cal_holdout"` o `None`."""
    _verify_parent_and_split_manifests(parent_manifest, split_manifest)

    ra_arr = np.asarray(ra_deg, dtype=np.float64)
    dec_arr = np.asarray(dec_deg, dtype=np.float64)
    if ra_arr.shape != dec_arr.shape:
        raise ValueError(
            f"ra_deg y dec_deg deben tener la misma forma, recibido {ra_arr.shape} vs {dec_arr.shape}."
        )

    if isinstance(sectors, bool):
        raise TypeError(f"sectors debe ser entero o arreglo entero, recibido {sectors!r}.")
    sec_raw = np.asarray(sectors)
    if sec_raw.dtype == bool or not np.issubdtype(sec_raw.dtype, np.integer):
        raise TypeError(f"sectors debe tener dtype entero, recibido {sec_raw.dtype}.")
    sec_arr = np.broadcast_to(np.asarray(sec_raw, dtype=np.int64), ra_arr.shape)

    out = np.full(ra_arr.shape, None, dtype=object)
    if ra_arr.size == 0:
        return out

    ecl_lon, ecl_lat = icrs_to_ecliptic_lon_lat_deg(ra_arr, dec_arr)
    scal_sectors = np.asarray(parent_manifest.sectors_by_partition["S_cal"], dtype=np.int64)
    in_scal_sector = np.isin(sec_arr, scal_sectors)
    not_polar = np.abs(ecl_lat) <= parent_manifest.polar_cap_guard_lat_deg

    lon_mod = np.mod(ecl_lon, 360.0)
    guard_deg = parent_manifest.cvz_wedge_guard_deg
    if guard_deg == 0.0:
        in_scal_wedge = lon_mod < 120.0
    else:
        in_scal_wedge = (lon_mod >= guard_deg) & (lon_mod <= (120.0 - guard_deg))

    in_scal = in_scal_sector & not_polar & in_scal_wedge
    if not np.any(in_scal):
        return out

    flat_out = out.ravel()
    valid_flat_idx = np.flatnonzero(in_scal.ravel())
    ra_valid = ra_arr.ravel()[valid_flat_idx]
    dec_valid = dec_arr.ravel()[valid_flat_idx]

    pix_valid = healpix_ang2pix_nest(split_manifest.nside, ra_valid, dec_valid)
    split_sha, fit_set, holdout_set = _get_split_sets(split_manifest)
    half_guard_arcsec = 0.5 * split_manifest.guard_radius_arcsec

    uniq_pix, inv = np.unique(pix_valid, return_inverse=True)
    ux_v: np.ndarray | None = None
    uy_v: np.ndarray | None = None
    uz_v: np.ndarray | None = None

    for u_idx, p_val in enumerate(uniq_pix.tolist()):
        entry = _get_cell_opposite_boundary(
            split_sha,
            split_manifest.nside,
            int(p_val),
            fit_set,
            holdout_set,
        )
        if entry is None:
            continue
        group_rel = np.flatnonzero(inv == u_idx)
        if entry.is_interior:
            flat_out[valid_flat_idx[group_rel]] = entry.split_label
            continue

        if ux_v is None:
            ux_v, uy_v, uz_v = _icrs_unit_vectors(ra_valid, dec_valid)
        assert uy_v is not None and uz_v is not None
        u_xyz = np.column_stack((ux_v[group_rel], uy_v[group_rel], uz_v[group_rel]))
        min_dist = _min_dist_to_opposite_boundary_arcsec(u_xyz, entry)
        keep_rel = group_rel[min_dist >= half_guard_arcsec]
        if keep_rel.size > 0:
            flat_out[valid_flat_idx[keep_rel]] = entry.split_label

    return out


def _unpack_scal_split_record(rec: Any) -> tuple[str, str, float, float, str]:
    if isinstance(rec, PartitionRecord):
        part = rec.partition
        source_id = rec.source_id
        ra_deg = rec.ra_deg
        dec_deg = rec.dec_deg
        role = rec.role
    elif isinstance(rec, Mapping):
        part = rec["partition"]
        source_id = rec["source_id"]
        ra_deg = rec["ra_deg"]
        dec_deg = rec["dec_deg"]
        role = rec["role"]
    elif isinstance(rec, (tuple, list)) and len(rec) == 5:
        part, source_id, ra_deg, dec_deg, role = rec
    else:
        raise TypeError(
            "Cada registro debe ser PartitionRecord, mapeo o tupla de 5 elementos "
            "(partition, source_id, ra_deg, dec_deg, role)."
        )

    if part not in VALID_SCAL_SPLITS:
        raise ValueError(f"Sub-particion invalida {part!r}; se esperaba una de {VALID_SCAL_SPLITS}.")
    if role not in VALID_PARTITION_ROLES:
        raise ValueError(f"Rol invalido {role!r}; se esperaba uno de {VALID_PARTITION_ROLES}.")
    if source_id is None or isinstance(source_id, bool):
        raise ValueError(f"source_id invalido: {source_id!r}.")
    sid_str = str(source_id).strip()
    if not sid_str:
        raise ValueError("source_id no puede ser vacio.")

    ra_f = float(ra_deg)
    dec_f = float(dec_deg)
    if not (np.isfinite(ra_f) and np.isfinite(dec_f)):
        raise ValueError(
            f"Coordenadas no finitas para source_id={sid_str!r}: ({ra_deg!r}, {dec_deg!r})."
        )
    if dec_f < -90.0 or dec_f > 90.0:
        raise ValueError(f"dec_deg fuera de [-90, 90] para source_id={sid_str!r}: {dec_f}.")
    return str(part), sid_str, ra_f, dec_f, str(role)


def validate_scal_split_disjointness(
    records: Iterable[PartitionRecord | tuple[str, str | int, float, float, str] | Mapping[str, Any]],
    guard_radius_arcsec: float = SCAL_SPLIT_GUARD_RADIUS_ARCSEC,
) -> None:
    """Verifica aislamiento estricto de `source_id` y barrera angular entre `S_cal_fit` y `S_cal_holdout`."""
    guard_arcsec = float(guard_radius_arcsec)
    if not np.isfinite(guard_arcsec) or guard_arcsec <= 0.0:
        raise ValueError(
            f"guard_radius_arcsec debe ser finito y > 0, recibido {guard_radius_arcsec!r}."
        )

    partitions: list[str] = []
    source_ids: list[str] = []
    roles: list[str] = []
    ras: list[float] = []
    decs: list[float] = []

    seen_source_split: dict[str, str] = {}
    for rec in records:
        part, sid, ra_f, dec_f, role = _unpack_scal_split_record(rec)
        prev_part = seen_source_split.get(sid)
        if prev_part is not None and prev_part != part:
            raise ValueError(
                f"Fuga de source_id={sid!r}: aparece simultaneamente en {prev_part} y {part}."
            )
        seen_source_split[sid] = part
        partitions.append(part)
        source_ids.append(sid)
        roles.append(role)
        ras.append(ra_f)
        decs.append(dec_f)

    if len(partitions) < 2:
        return

    ux, uy, uz = _icrs_unit_vectors(
        np.asarray(ras, dtype=np.float64),
        np.asarray(decs, dtype=np.float64),
    )
    xyz = np.column_stack((ux, uy, uz))

    theta_guard_rad = np.deg2rad(guard_arcsec / 3600.0)
    r_chord = float(2.0 * np.sin(0.5 * theta_guard_rad))

    tree = cKDTree(xyz)
    pairs = tree.query_pairs(r=r_chord * (1.0 + 1e-7), output_type="ndarray")
    if pairs.size == 0:
        return

    part_arr = np.asarray(partitions, dtype=object)
    cross_mask = part_arr[pairs[:, 0]] != part_arr[pairs[:, 1]]
    if not np.any(cross_mask):
        return

    cross_pairs = pairs[cross_mask]
    diffs = xyz[cross_pairs[:, 0]] - xyz[cross_pairs[:, 1]]
    chord_dists = np.linalg.norm(diffs, axis=1)
    sep_arcsec = np.rad2deg(2.0 * np.arcsin(np.clip(0.5 * chord_dists, 0.0, 1.0))) * 3600.0

    viol_mask = sep_arcsec < (guard_arcsec - 1e-9)
    if np.any(viol_mask):
        viol_indices = np.flatnonzero(viol_mask)
        worst_rel = int(viol_indices[int(np.argmin(sep_arcsec[viol_indices]))])
        idx_a = int(cross_pairs[worst_rel, 0])
        idx_b = int(cross_pairs[worst_rel, 1])
        min_sep = float(sep_arcsec[worst_rel])
        raise ValueError(
            f"Violacion de barrera angular en S_cal (< {guard_arcsec:.3f}\"): "
            f"{partitions[idx_a]} ({roles[idx_a]}, source_id={source_ids[idx_a]!r}) y "
            f"{partitions[idx_b]} ({roles[idx_b]}, source_id={source_ids[idx_b]!r}) "
            f"separados por {min_sep:.4f}\"."
        )
