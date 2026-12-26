"""Contrato estricto de particion celeste y por sectores (S_cal / S_dev / S_test).

Garantiza aislamiento espacial (>= 180 arcsec), disjuncion de sectores y cunas
azimutales en las zonas de vision continua (CVZ, |beta| >= 72 deg) con bandas
de guarda de +-1 deg alrededor de 0, 120 y 240 deg de longitud ecliptica.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping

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
