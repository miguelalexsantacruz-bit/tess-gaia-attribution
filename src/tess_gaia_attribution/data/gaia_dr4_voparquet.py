"""Cliente VOParquet selectivo para el CDN de Gaia DR4 de ESA (Etapa B1 y Pre-prueba S0).

REGLAS ESTRICTAS (Decisiones 002, 004, 005 y 006 / AGENTS.md):
1. Prohibido abrir o listar `Variability/VariEpochFlags` (`FORBIDDEN_PRODUCT_TOKENS`).
2. Prohibido leer cualquier columna de flujo/magnitud de epoca o bandas BP/RP
   (`FORBIDDEN_EPOCH_COLUMNS`) en productos de epocas.
3. En `Auxiliary/CommandedScanLaw`, usar exclusivamente `bjd_fov1` y `bjd_fov2`
   (TCB baricentrico en dias desde `JD 2455197.5`), NUNCA `jd_time` de la nave.
4. En `GaiaSource/data` solo se permiten columnas estaticas medias de banda G,
   coordenadas/astrometria y banderas de calidad para geometria `S0PairGeometry`
   (`G_j <= G_k + 3.0`) y `f0_ref_e_s` [`e- s-1`], sin colores ni flujos BP/RP.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Literal
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

import numpy as np


# ---------------------------------------------------------------------------
# 1. Constantes verificadas del CDN de Gaia DR4 y guardias duras anti-flujos
# ---------------------------------------------------------------------------

GAIA_DR4_S3_LIST_BASE: str = "https://gaia-dr4.eu-1.cdn77-storage.com/"
GAIA_DR4_CDN_FILE_BASE: str = "https://cdn.gea.esac.esa.int/"

GAIA_SOURCE_PREFIX: str = "Gaia/gdr4/GaiaSource/data/"
EPOCH_PHOTOMETRY_PREFIX: str = "Gaia/gdr4/Photometry/EpochPhotometry/data/"
ALL_SOURCE_PHOTOMETRY_PREFIX: str = "Gaia/gdr4/All-source/AllSourcePhotometry/data/"
ALL_SOURCE_FLAGS_PREFIX: str = "Gaia/gdr4/All-source/AllSourceFlags/data/"
COMMANDED_SCAN_LAW_PREFIX: str = "Gaia/gdr4/Auxiliary/CommandedScanLaw/data/"
GOLDEN_EPOCH_ASTROMETRY_PREFIX: str = (
    "Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/"
)

GAIA_DR4_PRODUCT_PREFIXES: dict[str, str] = {
    "gaia_source": GAIA_SOURCE_PREFIX,
    "epoch_photometry": EPOCH_PHOTOMETRY_PREFIX,
    "all_source_photometry": ALL_SOURCE_PHOTOMETRY_PREFIX,
    "all_source_flags": ALL_SOURCE_FLAGS_PREFIX,
    "commanded_scan_law": COMMANDED_SCAN_LAW_PREFIX,
    "golden_epoch_astrometry": GOLDEN_EPOCH_ASTROMETRY_PREFIX,
}

FORBIDDEN_PRODUCT_TOKENS: tuple[str, ...] = ("VariEpochFlags",)

FORBIDDEN_EPOCH_COLUMNS: frozenset[str] = frozenset(
    {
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
)

FORBIDDEN_STATIC_BPRP_COLUMNS: frozenset[str] = frozenset(
    {
        "phot_bp_mean_flux",
        "phot_bp_mean_flux_error",
        "phot_bp_mean_flux_over_error",
        "phot_bp_mean_mag",
        "phot_rp_mean_flux",
        "phot_rp_mean_flux_error",
        "phot_rp_mean_flux_over_error",
        "phot_rp_mean_mag",
        "bp_rp",
        "bp_g",
        "g_rp",
        "phot_bp_rp_excess_factor",
    }
)

FORBIDDEN_SCAN_LAW_COLUMNS: frozenset[str] = frozenset({"jd_time"})

ALLOWED_GAIA_SOURCE_S0_COLUMNS: frozenset[str] = frozenset(
    {
        "source_id",
        "ra",
        "dec",
        "ra_error",
        "dec_error",
        "parallax",
        "pmra",
        "pmdec",
        "ref_epoch",
        "ruwe",
        "l",
        "b",
        "ecl_lon",
        "ecl_lat",
        "phot_g_mean_mag",
        "phot_g_mean_flux",
        "phot_g_n_obs",
        "unreliable_g_photometry",
        "unreliable_g",
    }
)

ALLOWED_EPOCH_PHOTOMETRY_S0_COLUMNS: frozenset[str] = frozenset(
    {
        "source_id",
        "transit_id",
        "g_obs_time",
        "g_flux_error",
        "g_n_obs",
        "transit_acq_flags",
        "transit_proc_flags",
        "phot_ccd_proc_flags",
    }
)

ALLOWED_ALL_SOURCE_PHOTOMETRY_B1_COLUMNS: frozenset[str] = frozenset(
    {
        "source_id",
        "phot_g_n_obs",
        "phot_g_n_cal",
        "phot_g_n_uncal",
        "phot_g_n_outlier",
        "phot_g_proc_flags",
        "unreliable_g",
        "unreliable_g_photometry",
    }
)

ALLOWED_ALL_SOURCE_FLAGS_B1_COLUMNS: frozenset[str] = frozenset(
    {
        "source_id",
        "phot_variable_flag",
        "phot_variable_best_class",
    }
)

ALLOWED_COMMANDED_SCAN_LAW_COLUMNS: frozenset[str] = frozenset(
    {
        "obmt_time",
        "obmt_time_ns",
        "bjd_fov1",
        "bjd_fov2",
        "ra_fov1",
        "dec_fov1",
        "scan_angle_fov1",
        "ra_fov2",
        "dec_fov2",
        "scan_angle_fov2",
    }
)

ALLOWED_GOLDEN_ASTROMETRY_B1_COLUMNS: frozenset[str] = frozenset(
    {
        "source_id",
        "transit_id",
        "ra0",
        "dec0",
        "obs_time_tcb",
        "obs_time_bary_corr",
        "scan_pos_angle",
    }
)

_PRODUCT_WHITELISTS: tuple[tuple[str, frozenset[str]], ...] = (
    ("GaiaSource", ALLOWED_GAIA_SOURCE_S0_COLUMNS),
    ("EpochPhotometry", ALLOWED_EPOCH_PHOTOMETRY_S0_COLUMNS),
    ("AllSourcePhotometry", ALLOWED_ALL_SOURCE_PHOTOMETRY_B1_COLUMNS),
    ("AllSourceFlags", ALLOWED_ALL_SOURCE_FLAGS_B1_COLUMNS),
    ("CommandedScanLaw", ALLOWED_COMMANDED_SCAN_LAW_COLUMNS),
    ("EpochAstrometryGoldenSample", ALLOWED_GOLDEN_ASTROMETRY_B1_COLUMNS),
)

_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_REGION_RE = re.compile(r"region=(\d+)")
_SECTOR_RE = re.compile(r"(sector[_=]\d+|_\d{3}_\d{3})")


def _require_pyarrow() -> tuple[Any, Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Se requiere 'pyarrow>=15.0' para leer archivos VOParquet de Gaia DR4. "
            "Instalalo con: pip install -e \".[io]\""
        ) from exc
    return pa, pc, pq


def _require_requests() -> Any:
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "Se requiere 'requests>=2.31' para consultar el CDN HTTP Range de Gaia DR4. "
            "Instalalo con: pip install -e \".[io]\""
        ) from exc
    return requests


def _check_forbidden_path(path_or_key: str) -> None:
    if not isinstance(path_or_key, str):
        raise TypeError(f"path_or_key debe ser str, recibido {type(path_or_key).__name__}.")
    norm = path_or_key.replace("\\", "/")
    lower_norm = norm.lower()
    for token in FORBIDDEN_PRODUCT_TOKENS:
        if token.lower() in lower_norm:
            raise ValueError(
                f"Acceso bloqueado por guardia C1/S0: producto prohibido {token!r} en {path_or_key!r}."
            )


def validate_voparquet_access(
    path_or_key: str,
    columns: Sequence[str] | None,
) -> tuple[str, ...]:
    """Valida ruta y columnas solicitadas ANTES de ejecutar cualquier I/O sobre VOParquet.

    Lanza `ValueError` si:
    - `path_or_key` contiene cualquier token de `FORBIDDEN_PRODUCT_TOKENS` (`VariEpochFlags`).
    - `columns` es `None`, vacio o no es secuencia explicita de nombres de columna.
    - `columns` incluye cualquier columna de flujo/magnitud de epoca o BP/RP en
      `FORBIDDEN_EPOCH_COLUMNS`, `FORBIDDEN_STATIC_BPRP_COLUMNS` o `jd_time`.
    - `path_or_key` corresponde a un producto conocido de Gaia DR4 y alguna columna
      queda fuera de su whitelist estricta para Etapa B / S0.
    """
    _check_forbidden_path(path_or_key)

    if columns is None or isinstance(columns, (str, bytes)):
        raise ValueError(
            "Lectura VOParquet sin lista explicita de columnas esta prohibida; especifique columns=[...]."
        )

    cleaned: list[str] = []
    forbidden_lower = {c.lower(): c for c in FORBIDDEN_EPOCH_COLUMNS}
    forbidden_bprp_lower = {c.lower(): c for c in FORBIDDEN_STATIC_BPRP_COLUMNS}
    forbidden_scan_lower = {c.lower(): c for c in FORBIDDEN_SCAN_LAW_COLUMNS}

    for col in columns:
        if not isinstance(col, str) or not col.strip():
            raise ValueError(f"Nombre de columna invalido: {col!r}.")
        col_s = col.strip()
        col_low = col_s.lower()
        if col_low in forbidden_lower:
            raise ValueError(
                f"Columna de flujo/epoca/BP-RP prohibida por guardia dura S0: {col_s!r}."
            )
        if col_low in forbidden_bprp_lower:
            raise ValueError(
                f"Columna BP/RP prohibida por guardia dura C1/S0: {col_s!r}."
            )
        if col_low in forbidden_scan_lower:
            raise ValueError(
                f"Columna de tiempo de nave prohibida en CommandedScanLaw (usar bjd_fov1/bjd_fov2): {col_s!r}."
            )
        cleaned.append(col_s)

    if len(cleaned) == 0:
        raise ValueError("Debe solicitarse al menos una columna permitida en VOParquet.")

    norm_path = path_or_key.replace("\\", "/").lower()
    for prod_token, whitelist in _PRODUCT_WHITELISTS:
        if prod_token.lower() in norm_path:
            disallowed = [c for c in cleaned if c not in whitelist]
            if disallowed:
                raise ValueError(
                    f"Columnas fuera de la whitelist S0/B1 para {prod_token}: {disallowed!r}."
                )
            break

    return tuple(dict.fromkeys(cleaned))


# ---------------------------------------------------------------------------
# 2. Lector HTTP Range selectivo, listado S3 paginado y metadatos XML VOParquet
# ---------------------------------------------------------------------------


class HTTPRangeFile(io.RawIOBase):
    """Archivo binario solo-lectura sobre HTTP `Range: bytes=a-b` para `pyarrow.parquet.ParquetFile`.

    Realiza `HEAD` inicial (con respaldo `Range: bytes=0-0` si el servidor omite
    `Content-Length` en `HEAD`), precarga opcionalmente un buffer final pequeno para el
    footer Parquet y contabiliza exactamente `bytes_downloaded` y `num_range_requests`.
    """

    def __init__(
        self,
        url: str,
        *,
        session: Any | None = None,
        tail_buffer_bytes: int = 65_536,
        timeout_s: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        super().__init__()
        _check_forbidden_path(url)
        if tail_buffer_bytes < 0:
            raise ValueError("tail_buffer_bytes debe ser >= 0.")
        if timeout_s <= 0.0:
            raise ValueError("timeout_s debe ser > 0.")
        if max_retries < 1:
            raise ValueError("max_retries debe ser >= 1.")

        self.url: str = url
        self._owns_session: bool = session is None
        if session is None:
            requests = _require_requests()
            self._session = requests.Session()
        else:
            self._session = session

        self._timeout_s: float = float(timeout_s)
        self._max_retries: int = int(max_retries)
        self._pos: int = 0
        self.bytes_downloaded: int = 0
        self.num_range_requests: int = 0

        self.size: int = self._probe_content_length()
        self._tail_start: int = self.size
        self._tail_bytes: bytes = b""
        self._prefetched_ranges: list[tuple[int, int, bytes]] = []
        if tail_buffer_bytes > 0 and self.size > 0:
            fetch_len = min(int(tail_buffer_bytes), self.size)
            self._tail_start = self.size - fetch_len
            self._tail_bytes = self._fetch_range(self._tail_start, self.size - 1)

    def _request_with_retry(
        self,
        method: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        last_status: int | None = None
        for attempt in range(self._max_retries):
            resp = (
                self._session.head(self.url, headers=headers, timeout=self._timeout_s, allow_redirects=True)
                if method == "HEAD"
                else self._session.get(self.url, headers=headers, timeout=self._timeout_s, allow_redirects=True)
            )
            last_status = int(resp.status_code)
            if last_status not in _TRANSIENT_HTTP_CODES:
                return resp
            if attempt + 1 < self._max_retries:
                time.sleep(0.5 * (2 ** attempt))
        raise RuntimeError(
            f"Fallo HTTP {last_status} tras {self._max_retries} intentos sobre {self.url!r}."
        )

    def _probe_content_length(self) -> int:
        resp = self._request_with_retry("HEAD")
        if resp.status_code == 200:
            cl_raw = resp.headers.get("Content-Length") or resp.headers.get("content-length")
            if cl_raw is not None and str(cl_raw).strip().isdigit():
                size_val = int(cl_raw)
                if size_val >= 0:
                    return size_val

        # Respaldo estandar: Range bytes=0-0 extrae el tamano total de Content-Range
        probe = self._request_with_retry("GET", headers={"Range": "bytes=0-0"})
        if probe.status_code == 206:
            self.bytes_downloaded += len(probe.content)
            self.num_range_requests += 1
            cr = probe.headers.get("Content-Range") or probe.headers.get("content-range") or ""
            if "/" in cr:
                total_str = cr.rsplit("/", 1)[-1].strip()
                if total_str.isdigit():
                    return int(total_str)
        raise RuntimeError(
            f"No fue posible determinar Content-Length mediante HEAD/Range para {self.url!r} "
            f"(HEAD={resp.status_code}, Range={probe.status_code})."
        )

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        if end_inclusive < start:
            return b""
        headers = {"Range": f"bytes={start}-{end_inclusive}"}
        resp = self._request_with_retry("GET", headers=headers)
        expected_len = end_inclusive - start + 1
        if resp.status_code == 206:
            data = bytes(resp.content)
        elif resp.status_code == 200 and start == 0 and end_inclusive == self.size - 1:
            data = bytes(resp.content)
        else:
            raise RuntimeError(
                f"Respuesta inesperada a solicitud HTTP Range {headers['Range']!r} en {self.url!r}: "
                f"status={resp.status_code} (se esperaba 206 Partial Content)."
            )
        if len(data) != expected_len:
            raise RuntimeError(
                f"Longitud HTTP Range inconsistente en {self.url!r}: "
                f"recibidos {len(data)} bytes, esperados {expected_len}."
            )
        self.bytes_downloaded += len(data)
        self.num_range_requests += 1
        return data

    def prefetch_byte_ranges(
        self,
        ranges: Sequence[tuple[int, int]],
        max_gap_bytes: int = 65_536,
    ) -> None:
        """Precarga rangos `(start, end_inclusive)` fusionando huecos `<= max_gap_bytes`."""
        if self.closed:
            raise ValueError("Operacion sobre HTTPRangeFile cerrado.")
        gap = int(max_gap_bytes)
        if gap < 0:
            raise ValueError("max_gap_bytes debe ser >= 0.")
        if self.size <= 0 or not ranges:
            self._prefetched_ranges = []
            return

        cleaned: list[tuple[int, int]] = []
        for s_raw, e_raw in ranges:
            s = max(0, int(s_raw))
            e = min(self.size - 1, int(e_raw))
            if e >= s:
                cleaned.append((s, e))
        if not cleaned:
            self._prefetched_ranges = []
            return

        cleaned.sort(key=lambda pair: (pair[0], pair[1]))
        merged: list[tuple[int, int]] = [cleaned[0]]
        for s, e in cleaned[1:]:
            cur_s, cur_e = merged[-1]
            if s <= cur_e + 1 + gap:
                merged[-1] = (cur_s, max(cur_e, e))
            else:
                merged.append((s, e))

        prefetched: list[tuple[int, int, bytes]] = []
        for ms, me in merged:
            if ms >= self._tail_start and me < self.size and self._tail_bytes:
                rel_a = ms - self._tail_start
                rel_b = me + 1 - self._tail_start
                prefetched.append((ms, me, self._tail_bytes[rel_a:rel_b]))
            else:
                data = self._fetch_range(ms, me)
                prefetched.append((ms, me, data))
        self._prefetched_ranges = prefetched

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        if self.closed:
            raise ValueError("Operacion sobre HTTPRangeFile cerrado.")
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("Operacion sobre HTTPRangeFile cerrado.")
        off = int(offset)
        if whence == os.SEEK_SET:
            new_pos = off
        elif whence == os.SEEK_CUR:
            new_pos = self._pos + off
        elif whence == os.SEEK_END:
            new_pos = self.size + off
        else:
            raise ValueError(f"whence invalido en HTTPRangeFile.seek: {whence!r}.")
        if new_pos < 0:
            raise ValueError(f"Posicion seek negativa invalida: {new_pos}.")
        self._pos = new_pos
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("Operacion sobre HTTPRangeFile cerrado.")
        if self._pos >= self.size or size == 0:
            return b""
        if size is None or size < 0:
            end_excl = self.size
        else:
            end_excl = min(self.size, self._pos + int(size))

        start = self._pos
        if start >= self._tail_start and end_excl <= self.size and self._tail_bytes:
            rel_a = start - self._tail_start
            rel_b = end_excl - self._tail_start
            chunk = self._tail_bytes[rel_a:rel_b]
            self._pos = end_excl
            return chunk

        end_incl = end_excl - 1
        for ps, pe, pdata in self._prefetched_ranges:
            if start >= ps and end_incl <= pe:
                rel_a = start - ps
                rel_b = end_excl - ps
                chunk = pdata[rel_a:rel_b]
                self._pos = end_excl
                return chunk

        chunk = self._fetch_range(start, end_incl)
        self._pos = end_excl
        return chunk

    def readinto(self, b: Any) -> int:
        mv = memoryview(b)
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self) -> None:
        if not self.closed and self._owns_session:
            self._session.close()
        super().close()


def _strip_xml_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def list_s3_prefix(
    prefix: str,
    delimiter: str = "/",
    *,
    base_url: str = GAIA_DR4_S3_LIST_BASE,
    session: Any | None = None,
    cache_dir: Path | str | None = None,
    max_keys: int = 1000,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Consulta paginada `ListObjectsV2` (`list-type=2`) sobre `GAIA_DR4_S3_LIST_BASE`.

    Soporta cache JSON opcional en disco y bloquea cualquier prefijo con `VariEpochFlags`.
    """
    _check_forbidden_path(prefix)
    if max_keys < 1:
        raise ValueError("max_keys debe ser >= 1.")

    cache_file: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha256(
            f"{base_url}|{prefix}|{delimiter}".encode("utf-8")
        ).hexdigest()[:24]
        cache_file = cdir / f"s3_list_{cache_key}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            for key_item in cached.get("keys", ()):
                _check_forbidden_path(str(key_item))
            return cached

    owns_session = session is None
    if session is None:
        requests = _require_requests()
        sess = requests.Session()
    else:
        sess = session

    base_clean = base_url.rstrip("/") + "/"
    common_prefixes: list[str] = []
    objects: list[dict[str, Any]] = []
    continuation_token: str | None = None

    try:
        while True:
            params: dict[str, str] = {
                "list-type": "2",
                "prefix": prefix,
                "max-keys": str(int(max_keys)),
            }
            if delimiter:
                params["delimiter"] = delimiter
            if continuation_token:
                params["continuation-token"] = continuation_token

            url = f"{base_clean}?{urlencode(params)}"
            resp = sess.get(url, timeout=float(timeout_s))
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Error HTTP {resp.status_code} listando S3 prefix={prefix!r} en {base_clean!r}."
                )

            root = ET.fromstring(resp.text)
            is_truncated = False
            next_token: str | None = None

            for child in root:
                tag = _strip_xml_ns(child.tag)
                if tag == "CommonPrefixes":
                    for sub in child:
                        if _strip_xml_ns(sub.tag) == "Prefix" and sub.text:
                            _check_forbidden_path(sub.text)
                            common_prefixes.append(sub.text)
                elif tag == "Contents":
                    obj_key: str | None = None
                    obj_size: int = 0
                    for sub in child:
                        stag = _strip_xml_ns(sub.tag)
                        if stag == "Key" and sub.text:
                            obj_key = sub.text
                        elif stag == "Size" and sub.text and sub.text.strip().isdigit():
                            obj_size = int(sub.text.strip())
                    if obj_key is not None:
                        _check_forbidden_path(obj_key)
                        objects.append({"key": obj_key, "size": obj_size})
                elif tag == "IsTruncated" and child.text:
                    is_truncated = child.text.strip().lower() == "true"
                elif tag == "NextContinuationToken" and child.text:
                    next_token = child.text.strip()

            if is_truncated:
                if not next_token:
                    raise RuntimeError(
                        f"Respuesta S3 truncada sin NextContinuationToken para prefix={prefix!r}."
                    )
                continuation_token = next_token
            else:
                break
    finally:
        if owns_session:
            sess.close()

    result: dict[str, Any] = {
        "prefix": prefix,
        "delimiter": delimiter,
        "common_prefixes": sorted(dict.fromkeys(common_prefixes)),
        "objects": sorted(objects, key=lambda d: str(d["key"])),
        "keys": sorted(str(d["key"]) for d in objects),
    }
    if cache_file is not None:
        cache_file.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return result


class _SyntheticSchemaField:
    """Campo de esquema para tablas VOParquet SINTETICAS en memoria (sin pyarrow)."""

    def __init__(self, name: str, dtype_name: str = "scalar") -> None:
        self.name = name
        self.type = dtype_name
        self.metadata: dict[bytes, bytes] = {}


class _SyntheticArrowSchema:
    """Esquema liviano con metadata XML VOParquet para pruebas SINTETICAS offline."""

    def __init__(
        self,
        names: Sequence[str],
        metadata: Mapping[bytes, bytes] | None = None,
        dtypes: Mapping[str, str] | None = None,
    ) -> None:
        self.names = list(names)
        self.metadata: dict[bytes, bytes] = dict(metadata or {})
        dtype_map = dict(dtypes or {})
        self._fields = {
            n: _SyntheticSchemaField(n, dtype_map.get(n, "scalar")) for n in self.names
        }

    def __iter__(self) -> Iterable[_SyntheticSchemaField]:
        return iter(self._fields.values())

    def field(self, name: str) -> _SyntheticSchemaField:
        return self._fields[name]


class _SyntheticColumnView:
    """Vista 1D de columna para `SyntheticVOParquetTable`."""

    def __init__(self, values: np.ndarray | Sequence[Any]) -> None:
        if isinstance(values, np.ndarray):
            self._arr = values
            self._list = values.tolist()
        else:
            self._list = list(values)
            self._arr = np.asarray(self._list)
        self.type = str(self._arr.dtype)
        self.null_count = sum(1 for v in self._list if v is None)
        self.is_null = self.null_count > 0

    def to_numpy(self, zero_copy_only: bool = False) -> np.ndarray:
        _ = zero_copy_only
        return self._arr

    def to_pylist(self) -> list[Any]:
        return list(self._list)

    def slice(self, offset: int, length: int | None = None) -> _SyntheticColumnView:
        start = int(offset)
        stop = len(self._list) if length is None else min(len(self._list), start + int(length))
        if self._arr.dtype != object:
            return _SyntheticColumnView(self._arr[start:stop])
        return _SyntheticColumnView(self._list[start:stop])


class SyntheticVOParquetTable:
    """Tabla VOParquet SINTETICA en memoria para pruebas unitarias offline sin `pyarrow`.

    NOTA: Exclusiva para pruebas unitarias SINTETICAS (`is_synthetic = True`).
    """

    is_synthetic: bool = True

    def __init__(
        self,
        columns_data: Mapping[str, np.ndarray | Sequence[Any]],
        *,
        xml_metadata: bytes | None = None,
        extra_metadata: Mapping[bytes, bytes] | None = None,
        row_group_size: int | None = None,
    ) -> None:
        self._cols: dict[str, _SyntheticColumnView] = {
            str(k): _SyntheticColumnView(v) for k, v in columns_data.items()
        }
        lengths = {len(col.to_pylist()) for col in self._cols.values()}
        if len(lengths) > 1:
            raise ValueError(
                f"Columnas con longitudes distintas en SyntheticVOParquetTable: {lengths!r}."
            )
        self.num_rows: int = next(iter(lengths), 0)
        if row_group_size is not None and int(row_group_size) < 1:
            raise ValueError("row_group_size debe ser >= 1.")
        self._rg_size: int = (
            int(row_group_size) if row_group_size is not None else max(1, self.num_rows)
        )
        self.num_row_groups: int = (
            0 if self.num_rows == 0 else -(-self.num_rows // self._rg_size)
        )
        self.column_names: list[str] = list(self._cols.keys())

        meta: dict[bytes, bytes] = dict(extra_metadata or {})
        if xml_metadata is not None:
            meta[b"IVOA.VOTable-Parquet.content"] = bytes(xml_metadata)
        self.schema_arrow = _SyntheticArrowSchema(
            self.column_names,
            meta,
            dtypes={k: col.type for k, col in self._cols.items()},
        )
        self.schema = self.schema_arrow

    def __getitem__(self, col_name: str) -> _SyntheticColumnView:
        return self._cols[col_name]

    def slice(self, offset: int, length: int | None = None) -> SyntheticVOParquetTable:
        sliced_cols: dict[str, np.ndarray | Sequence[Any]] = {}
        for k, v in self._cols.items():
            sub = v.slice(offset, length)
            sliced_cols[k] = sub.to_numpy() if sub.to_numpy().dtype != object else sub.to_pylist()
        return SyntheticVOParquetTable(
            sliced_cols,
            extra_metadata=self.schema_arrow.metadata,
        )

    def filter_mask(self, mask: np.ndarray) -> SyntheticVOParquetTable:
        m_arr = np.asarray(mask, dtype=bool)
        m_list = m_arr.tolist()
        filtered_cols: dict[str, np.ndarray | Sequence[Any]] = {}
        for k, v in self._cols.items():
            if v.to_numpy().dtype != object:
                filtered_cols[k] = v.to_numpy()[m_arr]
            else:
                filtered_cols[k] = [val for val, keep in zip(v.to_pylist(), m_list) if keep]
        return SyntheticVOParquetTable(
            filtered_cols,
            extra_metadata=self.schema_arrow.metadata,
        )

    def select_columns(self, columns: Sequence[str]) -> SyntheticVOParquetTable:
        selected_cols: dict[str, np.ndarray | Sequence[Any]] = {}
        for c in columns:
            col_v = self._cols[c]
            selected_cols[c] = (
                col_v.to_numpy() if col_v.to_numpy().dtype != object else col_v.to_pylist()
            )
        return SyntheticVOParquetTable(
            selected_cols,
            extra_metadata=self.schema_arrow.metadata,
        )

    def read_row_group(
        self,
        index: int,
        columns: Sequence[str] | None = None,
    ) -> SyntheticVOParquetTable:
        """Devuelve el row-group SINTETICO `index` (emula `pyarrow.parquet.ParquetFile`)."""
        idx = int(index)
        if idx < 0 or idx >= self.num_row_groups:
            raise IndexError(
                f"row-group {idx} fuera de rango [0, {self.num_row_groups}) en tabla sintetica."
            )
        piece = self.slice(idx * self._rg_size, self._rg_size)
        return piece if columns is None else piece.select_columns(list(columns))

    @classmethod
    def concat(cls, tables: Sequence[SyntheticVOParquetTable]) -> SyntheticVOParquetTable:
        """Concatena tablas SINTETICAS con identicas columnas."""
        tbl_list = list(tables)
        if not tbl_list:
            raise ValueError("concat requiere al menos una tabla sintetica.")
        names = tbl_list[0].column_names
        for t in tbl_list[1:]:
            if t.column_names != names:
                raise ValueError("Columnas incompatibles al concatenar tablas sinteticas.")
        merged_cols: dict[str, np.ndarray | Sequence[Any]] = {}
        for n in names:
            dtypes_n = {t[n].to_numpy().dtype for t in tbl_list}
            if object not in dtypes_n and len(dtypes_n) == 1:
                merged_cols[n] = np.concatenate([t[n].to_numpy() for t in tbl_list])
            else:
                merged_cols[n] = [v for t in tbl_list for v in t[n].to_pylist()]
        return cls(
            merged_cols,
            extra_metadata=tbl_list[0].schema_arrow.metadata,
        )


def filter_table_by_source_ids(table: Any, target_source_ids: np.ndarray) -> Any:
    """Filtra una tabla (Arrow o SINTETICA) por `source_id` ANTES de materializar listas.

    En tablas Arrow usa `pyarrow.compute.is_in` sobre la columna escalar `source_id`, de modo
    que columnas anidadas (`phot_ccd_proc_flags`, `obs_time_tcb`, `scan_pos_angle`) nunca se
    convierten a objetos Python para filas descartadas.
    """
    target_arr = np.asarray(target_source_ids)
    if target_arr.size == 0:
        return table.slice(0, 0)
    if isinstance(table, SyntheticVOParquetTable):
        sid_arr = table["source_id"].to_numpy(zero_copy_only=False)
        return table.filter_mask(np.isin(sid_arr, target_arr))

    pa, pc, _ = _require_pyarrow()
    sid_col = table.column("source_id")
    value_set = pa.array(target_arr)
    if value_set.type != sid_col.type:
        value_set = value_set.cast(sid_col.type)
    mask = pc.is_in(sid_col, value_set=value_set)
    return table.filter(mask)


def concat_voparquet_tables(tables: Sequence[Any]) -> Any:
    """Concatena piezas de row-groups (Arrow o SINTETICAS) de un mismo esquema."""
    tbl_list = list(tables)
    if not tbl_list:
        raise ValueError("concat_voparquet_tables requiere al menos una tabla.")
    if isinstance(tbl_list[0], SyntheticVOParquetTable):
        return SyntheticVOParquetTable.concat(tbl_list)
    if len(tbl_list) == 1:
        return tbl_list[0]
    pa, _, _ = _require_pyarrow()
    return pa.concat_tables(tbl_list)


def extract_voparquet_xml_descriptions(parquet_file: Any) -> dict[str, dict[str, Any]]:
    """Extrae metadatos y descripciones completas de columnas del esquema XML VOParquet.

    Inspecciona `b"IVOA.VOTable-Parquet.content"` (o clave VOTable XML equivalente) en
    `pf.schema_arrow.metadata`, devolviendo para cada `<FIELD>` su `description`,
    `unit`, `datatype`, `ucd`, `arraysize` y `values_options`.
    """
    if hasattr(parquet_file, "schema_arrow"):
        schema = parquet_file.schema_arrow
    elif hasattr(parquet_file, "metadata") and hasattr(parquet_file, "names"):
        schema = parquet_file
    else:
        _, _, pq = _require_pyarrow()
        pf = pq.ParquetFile(parquet_file)
        schema = pf.schema_arrow

    meta = schema.metadata or {}
    xml_bytes: bytes | None = meta.get(b"IVOA.VOTable-Parquet.content")
    if xml_bytes is None:
        for k_bytes, v_bytes in meta.items():
            k_low = k_bytes.decode("utf-8", errors="ignore").lower()
            if "votable" in k_low or b"<VOTABLE" in v_bytes or b"<TABLE" in v_bytes:
                xml_bytes = v_bytes
                break

    descriptions: dict[str, dict[str, Any]] = {}
    if xml_bytes is not None:
        xml_text = xml_bytes.decode("utf-8", errors="replace").strip()
        if xml_text:
            root = ET.fromstring(xml_text)
            for elem in root.iter():
                if _strip_xml_ns(elem.tag) != "FIELD":
                    continue
                name = elem.attrib.get("name") or elem.attrib.get("ID")
                if not name:
                    continue
                desc_text = ""
                null_attr = ""
                options: list[dict[str, str]] = []
                for child in elem:
                    ctag = _strip_xml_ns(child.tag)
                    if ctag == "DESCRIPTION" and child.text:
                        desc_text = " ".join(child.text.split())
                    elif ctag == "VALUES":
                        null_attr = child.attrib.get("null", "").strip()
                        for opt in child:
                            if _strip_xml_ns(opt.tag) == "OPTION":
                                options.append(
                                    {
                                        "name": opt.attrib.get("name", ""),
                                        "value": opt.attrib.get("value", ""),
                                    }
                                )
                field_entry: dict[str, Any] = {
                    "description": desc_text,
                    "unit": elem.attrib.get("unit", ""),
                    "datatype": elem.attrib.get("datatype", ""),
                    "ucd": elem.attrib.get("ucd", ""),
                    "arraysize": elem.attrib.get("arraysize", ""),
                    "options": options,
                }
                if null_attr:
                    field_entry["null_value"] = null_attr
                descriptions[name] = field_entry

    # Respaldo sobre metadata individual de campos Arrow si alguna columna no estaba en XML
    for field in schema:
        if field.name in descriptions:
            continue
        fmeta = field.metadata or {}
        desc_b = fmeta.get(b"description") or fmeta.get(b"DESCRIPTION") or b""
        unit_b = fmeta.get(b"unit") or fmeta.get(b"UNIT") or b""
        if desc_b or unit_b:
            descriptions[field.name] = {
                "description": desc_b.decode("utf-8", errors="replace").strip(),
                "unit": unit_b.decode("utf-8", errors="replace").strip(),
                "datatype": str(field.type),
                "ucd": "",
                "arraysize": "",
                "options": [],
            }
    return descriptions


def read_voparquet_columns(
    source: Any,
    columns: Sequence[str],
    *,
    path_hint: str = "",
    row_groups: Sequence[int] | None = None,
) -> Any:
    """Lee unicamente columnas permitidas de un archivo VOParquet tras pasar la guardia dura."""
    hint = path_hint
    if not hint:
        if isinstance(source, (str, Path)):
            hint = str(source)
        elif hasattr(source, "url"):
            hint = str(source.url)

    valid_cols = list(validate_voparquet_access(hint, columns))
    if isinstance(source, SyntheticVOParquetTable):
        available_s = set(source.column_names)
        missing_s = [c for c in valid_cols if c not in available_s]
        if missing_s:
            raise KeyError(
                f"Columnas solicitadas ausentes en SyntheticVOParquetTable ({hint!r}): {missing_s!r}."
            )
        if row_groups is None:
            return source.select_columns(valid_cols)
        rg_sel = [int(rg) for rg in row_groups]
        if len(rg_sel) == 0:
            return source.slice(0, 0).select_columns(valid_cols)
        return SyntheticVOParquetTable.concat(
            [source.read_row_group(rg, valid_cols) for rg in rg_sel]
        )

    _, _, pq = _require_pyarrow()

    pf = source if isinstance(source, pq.ParquetFile) else pq.ParquetFile(source)
    available = set(pf.schema_arrow.names)
    missing = [c for c in valid_cols if c not in available]
    if missing:
        raise KeyError(
            f"Columnas solicitadas ausentes en esquema Parquet ({hint!r}): {missing!r}. "
            f"Disponibles: {sorted(available)!r}."
        )

    if row_groups is None:
        return pf.read(columns=valid_cols)
    rg_list = [int(rg) for rg in row_groups]
    if len(rg_list) == 0:
        return pf.schema_arrow.empty_table().select(valid_cols)
    if len(rg_list) == 1:
        return pf.read_row_group(rg_list[0], columns=valid_cols)
    return pf.read_row_groups(rg_list, columns=valid_cols)


# ---------------------------------------------------------------------------
# 3. HEALPix NESTED exacto en NumPy puro y cliente VOParquet CDN / Local
# ---------------------------------------------------------------------------


def healpix_ang2pix_nest(
    nside: int,
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
) -> np.ndarray:
    """Calcula el indice HEALPix NESTED ICRS (Gorski et al. 2005) en NumPy puro."""
    ns = int(nside)
    if ns < 1 or (ns & (ns - 1)) != 0:
        raise ValueError(f"nside debe ser potencia de 2 >= 1, recibido {nside!r}.")

    ra_arr = np.asarray(ra_deg, dtype=np.float64)
    dec_arr = np.asarray(dec_deg, dtype=np.float64)
    if ra_arr.shape != dec_arr.shape:
        raise ValueError("ra_deg y dec_deg deben tener la misma forma.")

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


def _select_overlapping_row_groups_by_source_id(
    pf: Any,
    target_source_ids: np.ndarray | None,
) -> list[int]:
    """Filtra row-groups usando estadisticas `[min, max]` de `source_id` en el footer Parquet."""
    if isinstance(pf, SyntheticVOParquetTable):
        if target_source_ids is not None and target_source_ids.size == 0:
            return []
        return list(range(pf.num_row_groups))
    n_rg = int(pf.num_row_groups)
    if target_source_ids is None:
        return list(range(n_rg))
    if target_source_ids.size == 0:
        return []

    schema_names = pf.schema_arrow.names
    if "source_id" not in schema_names:
        return list(range(n_rg))

    # Encontrar indice fisico de la hoja source_id en Parquet metadata
    sid_col_idx: int | None = None
    meta = pf.metadata
    if n_rg > 0:
        rg0 = meta.row_group(0)
        for c_idx in range(rg0.num_columns):
            path_in_schema = rg0.column(c_idx).path_in_schema
            if path_in_schema == "source_id" or path_in_schema.startswith("source_id."):
                sid_col_idx = c_idx
                break
    if sid_col_idx is None:
        return list(range(n_rg))

    sorted_targets = np.sort(target_source_ids)
    t_min = sorted_targets[0]
    t_max = sorted_targets[-1]

    selected: list[int] = []
    for rg_idx in range(n_rg):
        col_meta = meta.row_group(rg_idx).column(sid_col_idx)
        stats = col_meta.statistics
        if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
            selected.append(rg_idx)
            continue
        try:
            raw_min = stats.min
            raw_max = stats.max
            sample_item = t_min.item()
            if isinstance(sample_item, str):
                rg_min = raw_min.decode("utf-8") if isinstance(raw_min, bytes) else str(raw_min)
                rg_max = raw_max.decode("utf-8") if isinstance(raw_max, bytes) else str(raw_max)
            elif isinstance(sample_item, int):
                rg_min = int(raw_min)
                rg_max = int(raw_max)
            else:
                rg_min = float(raw_min)
                rg_max = float(raw_max)
        except (TypeError, ValueError, UnicodeDecodeError):
            selected.append(rg_idx)
            continue
        if rg_max < t_min or rg_min > t_max:
            continue
        pos = int(np.searchsorted(sorted_targets, rg_min, side="left"))
        if pos < sorted_targets.size and sorted_targets[pos] <= rg_max:
            selected.append(rg_idx)
    return selected


def _is_arrow_list_type(pa_mod: Any, dtype: Any) -> bool:
    return bool(
        pa_mod.types.is_list(dtype)
        or pa_mod.types.is_large_list(dtype)
        or pa_mod.types.is_fixed_size_list(dtype)
    )


def normalize_epoch_photometry_table(
    table: Any,
    *,
    target_source_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Normaliza `EpochPhotometry` (tanto 1 fila=1 fuente con listas como 1 fila=1 transito).

    Nunca acepta ni procesa columnas de flujo (`g_flux`, `bp_*`, `rp_*`).
    """
    col_names = set(table.column_names)
    for bad in col_names & set(FORBIDDEN_EPOCH_COLUMNS):
        raise ValueError(f"Columna prohibida detectada en tabla EpochPhotometry: {bad!r}.")

    if table.num_rows == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        out_empty: dict[str, np.ndarray] = {
            "source_id": empty_i64,
            "transit_id": empty_i64,
            "g_obs_time": empty_f64,
            "g_flux_error": empty_f64,
            "g_n_obs": empty_i64,
            "transit_acq_flags": empty_i64,
            "transit_proc_flags": empty_i64,
        }
        if "phot_ccd_proc_flags" in col_names:
            out_empty["phot_ccd_proc_flags"] = empty_i64
        return out_empty

    if isinstance(table, SyntheticVOParquetTable):
        sid_raw_s = table["source_id"].to_numpy(zero_copy_only=False)
        if target_source_ids is not None:
            keep_s = np.isin(sid_raw_s, target_source_ids)
            if not np.any(keep_s):
                return normalize_epoch_photometry_table(table.slice(0, 0))
            table = table.filter_mask(keep_s)
            sid_raw_s = table["source_id"].to_numpy(zero_copy_only=False)
        n_rows_s = table.num_rows
        out_synth: dict[str, np.ndarray] = {
            "source_id": sid_raw_s,
            "transit_id": np.asarray(table["transit_id"].to_numpy(), dtype=np.int64)
            if "transit_id" in col_names
            else np.arange(n_rows_s, dtype=np.int64),
            "g_obs_time": _to_float64_with_nan(table["g_obs_time"]),
            "g_flux_error": _to_float64_with_nan(table["g_flux_error"]),
            "g_n_obs": _to_int64_with_sentinel(table["g_n_obs"], null_sentinel=-1),
            "transit_acq_flags": _to_int64_with_sentinel(
                table["transit_acq_flags"], null_sentinel=0
            )
            if "transit_acq_flags" in col_names
            else np.zeros(n_rows_s, dtype=np.int64),
            "transit_proc_flags": _to_int64_with_sentinel(
                table["transit_proc_flags"], null_sentinel=0
            )
            if "transit_proc_flags" in col_names
            else np.zeros(n_rows_s, dtype=np.int64),
        }
        if "phot_ccd_proc_flags" in col_names:
            out_synth["phot_ccd_proc_flags"] = _to_int64_with_sentinel(
                table["phot_ccd_proc_flags"], null_sentinel=0
            )
        return out_synth

    pa, pc, _ = _require_pyarrow()

    # Filtrar por source_id primero a nivel de tabla
    sid_raw = table["source_id"].to_numpy(zero_copy_only=False)
    if target_source_ids is not None:
        keep_mask = np.isin(sid_raw, target_source_ids)
        if not np.any(keep_mask):
            return normalize_epoch_photometry_table(table.slice(0, 0))
        table = table.filter(pa.array(keep_mask, type=pa.bool_()))
        sid_raw = table["source_id"].to_numpy(zero_copy_only=False)

    time_field = table.schema.field("g_obs_time")
    is_nested = _is_arrow_list_type(pa, time_field.type)

    if not is_nested:
        n_rows = table.num_rows
        out_flat: dict[str, np.ndarray] = {
            "source_id": sid_raw,
            "transit_id": np.asarray(
                table["transit_id"].to_numpy(zero_copy_only=False), dtype=np.int64
            )
            if "transit_id" in col_names
            else np.arange(n_rows, dtype=np.int64),
            "g_obs_time": _to_float64_with_nan(table["g_obs_time"]),
            "g_flux_error": _to_float64_with_nan(table["g_flux_error"]),
            "g_n_obs": _to_int64_with_sentinel(table["g_n_obs"], null_sentinel=-1),
            "transit_acq_flags": _to_int64_with_sentinel(
                table["transit_acq_flags"], null_sentinel=0
            )
            if "transit_acq_flags" in col_names
            else np.zeros(n_rows, dtype=np.int64),
            "transit_proc_flags": _to_int64_with_sentinel(
                table["transit_proc_flags"], null_sentinel=0
            )
            if "transit_proc_flags" in col_names
            else np.zeros(n_rows, dtype=np.int64),
        }
        if "phot_ccd_proc_flags" in col_names:
            ccd_col = table["phot_ccd_proc_flags"]
            if _is_arrow_list_type(pa, ccd_col.type):
                out_flat["phot_ccd_proc_flags"] = _bitwise_or_list_column(ccd_col, n_rows)
            else:
                out_flat["phot_ccd_proc_flags"] = _to_int64_with_sentinel(
                    ccd_col, null_sentinel=0
                )
        return out_flat

    # Layout anidado: 1 fila = 1 source_id, listas de longitud N_transits por fuente
    t_chunked = table["g_obs_time"].combine_chunks()
    parent_idx = pc.list_parent_indices(t_chunked).to_numpy(zero_copy_only=False)
    n_transits_total = int(parent_idx.size)
    if n_transits_total == 0:
        return normalize_epoch_photometry_table(table.slice(0, 0))

    counts_per_source = np.bincount(parent_idx, minlength=table.num_rows)

    def _flatten_1d(col_name: str) -> Any:
        col_c = table[col_name].combine_chunks()
        return pc.list_flatten(col_c)

    out_nested: dict[str, np.ndarray] = {
        "source_id": sid_raw[parent_idx],
        "transit_id": _to_int64_with_sentinel(_flatten_1d("transit_id"), null_sentinel=-1)
        if "transit_id" in col_names
        else np.arange(n_transits_total, dtype=np.int64),
        "g_obs_time": _to_float64_with_nan(_flatten_1d("g_obs_time")),
        "g_flux_error": _to_float64_with_nan(_flatten_1d("g_flux_error")),
        "g_n_obs": _to_int64_with_sentinel(_flatten_1d("g_n_obs"), null_sentinel=-1),
        "transit_acq_flags": _to_int64_with_sentinel(
            _flatten_1d("transit_acq_flags"), null_sentinel=0
        )
        if "transit_acq_flags" in col_names
        else np.zeros(n_transits_total, dtype=np.int64),
        "transit_proc_flags": _to_int64_with_sentinel(
            _flatten_1d("transit_proc_flags"), null_sentinel=0
        )
        if "transit_proc_flags" in col_names
        else np.zeros(n_transits_total, dtype=np.int64),
    }

    if "phot_ccd_proc_flags" in col_names:
        ccd_chunked = table["phot_ccd_proc_flags"].combine_chunks()
        val_type = ccd_chunked.type.value_type
        if _is_arrow_list_type(pa, val_type):
            flat_transits = pc.list_flatten(ccd_chunked)
            out_nested["phot_ccd_proc_flags"] = _bitwise_or_list_column(
                flat_transits, n_transits_total
            )
        else:
            flat_ccd = _to_int64_with_sentinel(
                pc.list_flatten(ccd_chunked), null_sentinel=0
            )
            if flat_ccd.size == n_transits_total:
                out_nested["phot_ccd_proc_flags"] = flat_ccd
            elif n_transits_total > 0 and (flat_ccd.size % n_transits_total) == 0:
                k_ccds = flat_ccd.size // n_transits_total
                out_nested["phot_ccd_proc_flags"] = np.bitwise_or.reduce(
                    flat_ccd.reshape(n_transits_total, k_ccds), axis=1
                )
            else:
                # Reduccion por fuente/transito cuando cada fuente tiene k*n_tr elementos
                ccd_parent = pc.list_parent_indices(ccd_chunked).to_numpy(zero_copy_only=False)
                ccd_counts = np.bincount(ccd_parent, minlength=table.num_rows)
                agg = np.zeros(n_transits_total, dtype=np.int64)
                tr_cursor = 0
                ccd_cursor = 0
                for n_tr_s, n_ccd_s in zip(counts_per_source.tolist(), ccd_counts.tolist()):
                    if n_tr_s > 0 and n_ccd_s > 0:
                        if n_ccd_s % n_tr_s == 0:
                            k_s = n_ccd_s // n_tr_s
                            sub = flat_ccd[ccd_cursor : ccd_cursor + n_ccd_s].reshape(
                                n_tr_s, k_s
                            )
                            agg[tr_cursor : tr_cursor + n_tr_s] = np.bitwise_or.reduce(
                                sub, axis=1
                            )
                        else:
                            agg[tr_cursor : tr_cursor + n_tr_s] = int(
                                np.bitwise_or.reduce(
                                    flat_ccd[ccd_cursor : ccd_cursor + n_ccd_s]
                                )
                            )
                    tr_cursor += n_tr_s
                    ccd_cursor += n_ccd_s
                out_nested["phot_ccd_proc_flags"] = agg

    return out_nested


def _to_float64_with_nan(arr_like: Any) -> np.ndarray:
    if hasattr(arr_like, "to_numpy"):
        obj = arr_like.to_numpy(zero_copy_only=False)
    else:
        obj = np.asarray(arr_like)
    if obj.dtype == object:
        return np.array(
            [np.nan if v is None else float(v) for v in obj.tolist()],
            dtype=np.float64,
        )
    return np.asarray(obj, dtype=np.float64)


def _to_int64_with_sentinel(arr_like: Any, *, null_sentinel: int) -> np.ndarray:
    if hasattr(arr_like, "is_null") and hasattr(arr_like, "to_numpy"):
        null_count = int(arr_like.null_count)
        if null_count == 0:
            return np.asarray(arr_like.to_numpy(zero_copy_only=False), dtype=np.int64)
        py_list = arr_like.to_pylist()
        return np.array(
            [null_sentinel if v is None else int(v) for v in py_list],
            dtype=np.int64,
        )
    arr = np.asarray(arr_like)
    if arr.dtype == object or np.issubdtype(arr.dtype, np.floating):
        out = np.empty(arr.shape[0], dtype=np.int64)
        for idx, val in enumerate(arr.tolist()):
            if val is None or (isinstance(val, float) and not np.isfinite(val)):
                out[idx] = null_sentinel
            else:
                out[idx] = int(val)
        return out
    return np.asarray(arr, dtype=np.int64)


def _bitwise_or_list_column(list_col: Any, expected_len: int) -> np.ndarray:
    out = np.zeros(expected_len, dtype=np.int64)
    for idx, item in enumerate(list_col.to_pylist()):
        if item:
            acc = 0
            for v in item:
                if v is not None:
                    acc |= int(v)
            out[idx] = acc
    return out


def normalize_golden_epoch_astrometry_table(
    table: Any,
    *,
    scan_pos_angle_unit: str = "",
) -> dict[str, np.ndarray]:
    """Agrega `EpochAstrometryGoldenSample` por `(source_id, transit_id)` sin leer flujos.

    Calcula la media circular de `scan_pos_angle` [`rad`] sobre los CCDs validos de cada
    transito y los promedios `obs_time_tcb_mean_ns` y `obs_time_bary_corr_mean_ns`.
    """
    col_names = set(table.column_names)
    for bad in col_names & set(FORBIDDEN_EPOCH_COLUMNS):
        raise ValueError(
            f"Columna prohibida detectada en EpochAstrometryGoldenSample: {bad!r}."
        )

    if table.num_rows == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        return {
            "source_id": empty_i64,
            "transit_id": empty_i64,
            "ra0_deg": empty_f64,
            "dec0_deg": empty_f64,
            "obs_time_tcb_mean_ns": empty_f64,
            "obs_time_bary_corr_mean_ns": empty_f64,
            "scan_pos_angle_rad": empty_f64,
        }

    # Soportar layout plano por CCD, layout por transito (listas de CCDs) o layout por fuente
    sid_py = table["source_id"].to_pylist()
    tid_py = table["transit_id"].to_pylist()
    ra0_py = table["ra0"].to_pylist()
    dec0_py = table["dec0"].to_pylist()
    tcb_py = table["obs_time_tcb"].to_pylist()
    bary_py = table["obs_time_bary_corr"].to_pylist()
    psa_py = table["scan_pos_angle"].to_pylist()

    unit_low = scan_pos_angle_unit.strip().lower()
    # Detectar si scan_pos_angle esta en grados o radianes (XML unit tiene prioridad)
    sample_vals: list[float] = []
    for item in psa_py[: min(256, len(psa_py))]:
        if isinstance(item, list):
            for sub in item:
                if isinstance(sub, list):
                    sample_vals.extend(float(x) for x in sub if x is not None and np.isfinite(x))
                elif sub is not None and np.isfinite(sub):
                    sample_vals.append(float(sub))
        elif item is not None and np.isfinite(item):
            sample_vals.append(float(item))

    if "deg" in unit_low:
        psa_in_deg = True
    elif "rad" in unit_low:
        psa_in_deg = False
    else:
        max_abs = max((abs(v) for v in sample_vals), default=0.0)
        psa_in_deg = bool(max_abs > (2.0 * np.pi + 0.05))

    # Acumular por (source_id, transit_id): [ra0, dec0, sum_tcb, n_tcb, sum_bary, n_bary, sum_sin, sum_cos, n_psa]
    grouped: dict[tuple[Any, int], list[float]] = {}

    def _add_ccd_obs(
        sid_v: Any,
        tid_v: Any,
        ra_v: Any,
        dec_v: Any,
        tcb_v: Any,
        bary_v: Any,
        psa_v: Any,
    ) -> None:
        if sid_v is None or tid_v is None or ra_v is None or dec_v is None:
            return
        key = (sid_v, int(tid_v))
        acc = grouped.get(key)
        if acc is None:
            acc = [float(ra_v), float(dec_v), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            grouped[key] = acc
        if tcb_v is not None and np.isfinite(float(tcb_v)):
            acc[2] += float(tcb_v)
            acc[3] += 1.0
        if bary_v is not None and np.isfinite(float(bary_v)):
            acc[4] += float(bary_v)
            acc[5] += 1.0
        if psa_v is not None and np.isfinite(float(psa_v)):
            ang_rad = float(np.deg2rad(float(psa_v))) if psa_in_deg else float(psa_v)
            acc[6] += float(np.sin(ang_rad))
            acc[7] += float(np.cos(ang_rad))
            acc[8] += 1.0

    for sid_v, tid_v, ra_v, dec_v, tcb_v, bary_v, psa_v in zip(
        sid_py, tid_py, ra0_py, dec0_py, tcb_py, bary_py, psa_py
    ):
        if isinstance(tid_v, list):
            # 1 fila = 1 fuente
            n_tr = len(tid_v)
            for j_tr in range(n_tr):
                t_j = tcb_v[j_tr] if isinstance(tcb_v, list) and j_tr < len(tcb_v) else tcb_v
                b_j = bary_v[j_tr] if isinstance(bary_v, list) and j_tr < len(bary_v) else bary_v
                p_j = psa_v[j_tr] if isinstance(psa_v, list) and j_tr < len(psa_v) else psa_v
                if isinstance(t_j, list):
                    for k_c in range(len(t_j)):
                        bk = b_j[k_c] if isinstance(b_j, list) and k_c < len(b_j) else b_j
                        pk = p_j[k_c] if isinstance(p_j, list) and k_c < len(p_j) else p_j
                        _add_ccd_obs(sid_v, tid_v[j_tr], ra_v, dec_v, t_j[k_c], bk, pk)
                else:
                    _add_ccd_obs(sid_v, tid_v[j_tr], ra_v, dec_v, t_j, b_j, p_j)
        elif isinstance(tcb_v, list) or isinstance(psa_v, list):
            # 1 fila = 1 transito con lista de CCDs
            t_list = tcb_v if isinstance(tcb_v, list) else [tcb_v]
            p_list = psa_v if isinstance(psa_v, list) else [psa_v]
            n_c = max(len(t_list), len(p_list))
            for k_c in range(n_c):
                tk = t_list[k_c] if k_c < len(t_list) else t_list[-1]
                bk = bary_v[k_c] if isinstance(bary_v, list) and k_c < len(bary_v) else bary_v
                pk = p_list[k_c] if k_c < len(p_list) else p_list[-1]
                _add_ccd_obs(sid_v, tid_v, ra_v, dec_v, tk, bk, pk)
        else:
            # 1 fila = 1 CCD individual
            _add_ccd_obs(sid_v, tid_v, ra_v, dec_v, tcb_v, bary_v, psa_v)

    sids_out: list[Any] = []
    tids_out: list[int] = []
    ra_out: list[float] = []
    dec_out: list[float] = []
    tcb_out: list[float] = []
    bary_out: list[float] = []
    psa_out: list[float] = []

    for (sid_k, tid_k), acc in grouped.items():
        if acc[3] <= 0.0 or acc[8] <= 0.0:
            continue
        sids_out.append(sid_k)
        tids_out.append(tid_k)
        ra_out.append(acc[0])
        dec_out.append(acc[1])
        tcb_out.append(acc[2] / acc[3])
        bary_out.append((acc[4] / acc[5]) if acc[5] > 0.0 else 0.0)
        psa_out.append(float(np.arctan2(acc[6] / acc[8], acc[7] / acc[8])))

    return {
        "source_id": np.asarray(sids_out),
        "transit_id": np.asarray(tids_out, dtype=np.int64),
        "ra0_deg": np.asarray(ra_out, dtype=np.float64),
        "dec0_deg": np.asarray(dec_out, dtype=np.float64),
        "obs_time_tcb_mean_ns": np.asarray(tcb_out, dtype=np.float64),
        "obs_time_bary_corr_mean_ns": np.asarray(bary_out, dtype=np.float64),
        "scan_pos_angle_rad": np.asarray(psa_out, dtype=np.float64),
    }


class GaiaDR4VOParquetClient:
    """Cliente selectivo unificado para el CDN VOParquet de Gaia DR4 o espejo local en disco.

    Si `local_root` es `None`, lista objetos con `list_s3_prefix` sobre
    `GAIA_DR4_S3_LIST_BASE` y abre archivos Parquet remotos mediante `HTTPRangeFile`
    sobre `GAIA_DR4_CDN_FILE_BASE`. Si `local_root` se provee (p. ej. pruebas offline
    sinteticas o cache local), lee los `.parquet` desde `local_root / prefix` aplicando
    exactamente las mismas guardias duras anti-flujos y anti-`VariEpochFlags`.
    """

    def __init__(
        self,
        *,
        local_root: Path | str | None = None,
        synthetic_tables: Mapping[str, SyntheticVOParquetTable] | None = None,
        cache_dir: Path | str | None = None,
        s3_list_base: str = GAIA_DR4_S3_LIST_BASE,
        cdn_file_base: str = GAIA_DR4_CDN_FILE_BASE,
        session: Any | None = None,
        tail_buffer_bytes: int = 65_536,
        timeout_s: float = 60.0,
    ) -> None:
        self.local_root: Path | None = Path(local_root) if local_root is not None else None
        self._synthetic_tables: dict[str, SyntheticVOParquetTable] | None = None
        if synthetic_tables is not None:
            cleaned_synth: dict[str, SyntheticVOParquetTable] = {}
            for k_syn, tbl_syn in synthetic_tables.items():
                _check_forbidden_path(k_syn)
                if not isinstance(tbl_syn, SyntheticVOParquetTable):
                    raise TypeError(
                        "synthetic_tables debe contener instancias de SyntheticVOParquetTable."
                    )
                cleaned_synth[k_syn.lstrip("/")] = tbl_syn
            self._synthetic_tables = cleaned_synth

        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self.s3_list_base: str = s3_list_base.rstrip("/") + "/"
        self.cdn_file_base: str = cdn_file_base.rstrip("/") + "/"
        is_offline = (self.local_root is not None) or (self._synthetic_tables is not None)
        self._owns_session: bool = (session is None) and (not is_offline)
        if not is_offline and session is None:
            requests = _require_requests()
            self._session: Any = requests.Session()
        else:
            self._session = session
        self.tail_buffer_bytes: int = int(tail_buffer_bytes)
        self.timeout_s: float = float(timeout_s)
        self.total_bytes_downloaded: int = 0
        self.total_range_requests: int = 0
        self._listing_memo: dict[tuple[str, str], dict[str, Any]] = {}
        self._schema_xml_memo: dict[str, tuple[tuple[str, ...], dict[str, dict[str, Any]]]] = {}

    def close(self) -> None:
        if self._owns_session and self._session is not None:
            self._session.close()

    def __enter__(self) -> GaiaDR4VOParquetClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def list_prefix(self, prefix: str, delimiter: str = "/") -> dict[str, Any]:
        """Lista prefijos y objetos `.parquet` bajo `prefix` (CDN S3 o `local_root`)."""
        _check_forbidden_path(prefix)
        memo_key = (prefix, delimiter)
        if memo_key in self._listing_memo:
            return self._listing_memo[memo_key]

        if self._synthetic_tables is not None:
            norm_pref = prefix.lstrip("/")
            common_prefixes_s: set[str] = set()
            objects_s: list[dict[str, Any]] = []
            for k_syn, tbl_syn in sorted(self._synthetic_tables.items()):
                if not k_syn.startswith(norm_pref):
                    continue
                rem = k_syn[len(norm_pref) :]
                if delimiter == "/" and "/" in rem:
                    sub_dir = norm_pref + rem.split("/", 1)[0] + "/"
                    common_prefixes_s.add(sub_dir)
                else:
                    objects_s.append({"key": k_syn, "size": tbl_syn.num_rows})
            res_s = {
                "prefix": prefix,
                "delimiter": delimiter,
                "common_prefixes": sorted(common_prefixes_s),
                "objects": objects_s,
                "keys": [str(o["key"]) for o in objects_s],
            }
            self._listing_memo[memo_key] = res_s
            return res_s

        if self.local_root is not None:
            rel = prefix.strip("/").replace("/", os.sep)
            target_dir = self.local_root / rel if rel else self.local_root
            common_prefixes: list[str] = []
            objects: list[dict[str, Any]] = []
            if target_dir.exists():
                if delimiter == "/":
                    for entry in sorted(target_dir.iterdir(), key=lambda p: p.name):
                        rel_posix = entry.relative_to(self.local_root).as_posix()
                        _check_forbidden_path(rel_posix)
                        if entry.is_dir():
                            common_prefixes.append(rel_posix.rstrip("/") + "/")
                        elif entry.is_file() and entry.name.endswith(".parquet"):
                            objects.append({"key": rel_posix, "size": entry.stat().st_size})
                else:
                    for fp in sorted(target_dir.rglob("*.parquet")):
                        rel_posix = fp.relative_to(self.local_root).as_posix()
                        _check_forbidden_path(rel_posix)
                        objects.append({"key": rel_posix, "size": fp.stat().st_size})
            res = {
                "prefix": prefix,
                "delimiter": delimiter,
                "common_prefixes": common_prefixes,
                "objects": objects,
                "keys": [str(o["key"]) for o in objects],
            }
            self._listing_memo[memo_key] = res
            return res

        s3_cache = (self.cache_dir / "s3_listings") if self.cache_dir is not None else None
        res = list_s3_prefix(
            prefix=prefix,
            delimiter=delimiter,
            base_url=self.s3_list_base,
            session=self._session,
            cache_dir=s3_cache,
            timeout_s=self.timeout_s,
        )
        self._listing_memo[memo_key] = res
        return res

    def list_product_regions(self, product_prefix: str) -> list[str]:
        """Devuelve sub-prefijos `region=RRR/` si el producto esta particionado, o `[]`."""
        _check_forbidden_path(product_prefix)
        listing = self.list_prefix(product_prefix, delimiter="/")
        return [
            p
            for p in listing["common_prefixes"]
            if _REGION_RE.search(p) is not None
        ]

    def list_parquet_keys(self, prefix: str) -> list[str]:
        """Devuelve todas las claves `.parquet` bajo `prefix`."""
        _check_forbidden_path(prefix)
        listing = self.list_prefix(prefix, delimiter="")
        return [
            str(k)
            for k in listing["keys"]
            if str(k).endswith(".parquet") and not str(k).endswith(".parquet.md5")
        ]

    def open_parquet_file(self, key: str) -> tuple[Any, Any]:
        """Abre un `pyarrow.parquet.ParquetFile` sobre `key` sin descargar datos de columnas."""
        _check_forbidden_path(key)
        if self._synthetic_tables is not None:
            clean_k = key.lstrip("/")
            if clean_k not in self._synthetic_tables:
                raise FileNotFoundError(f"Tabla sintetica no encontrada: {clean_k!r}.")
            return self._synthetic_tables[clean_k], None
        _, _, pq = _require_pyarrow()
        if self.local_root is not None:
            local_path = self.local_root / key.lstrip("/")
            pf = pq.ParquetFile(local_path)
            return pf, None

        url = self.cdn_file_base + key.lstrip("/")
        rf = HTTPRangeFile(
            url,
            session=self._session,
            tail_buffer_bytes=self.tail_buffer_bytes,
            timeout_s=self.timeout_s,
        )
        pf = pq.ParquetFile(rf)
        return pf, rf

    def inspect_schema_and_xml(
        self,
        key: str,
    ) -> tuple[tuple[str, ...], dict[str, dict[str, Any]]]:
        """Lee unicamente el footer Parquet de `key` y devuelve nombres de columna y XML."""
        _check_forbidden_path(key)
        memo_key = key.lstrip("/")
        if memo_key in self._schema_xml_memo:
            return self._schema_xml_memo[memo_key]
        pf, rf = self.open_parquet_file(key)
        try:
            names = tuple(pf.schema_arrow.names)
            xml_desc = extract_voparquet_xml_descriptions(pf)
            result = (names, xml_desc)
            self._schema_xml_memo[memo_key] = result
            return result
        finally:
            if rf is not None:
                self.total_bytes_downloaded += rf.bytes_downloaded
                self.total_range_requests += rf.num_range_requests
                rf.close()

    @staticmethod
    def _prefetch_row_group_columns(
        pf: Any,
        rf: HTTPRangeFile | None,
        rg_idx: int,
        final_cols: Sequence[str],
    ) -> None:
        """Precarga los byte ranges de `final_cols` en `rg_idx` cuando `rf` es remoto."""
        if rf is None or isinstance(pf, SyntheticVOParquetTable) or not hasattr(pf, "metadata"):
            return
        rg_meta = pf.metadata.row_group(int(rg_idx))
        wanted_set = set(final_cols)
        ranges: list[tuple[int, int]] = []
        for c_idx in range(rg_meta.num_columns):
            col_meta = rg_meta.column(c_idx)
            path = str(col_meta.path_in_schema)
            root_col = path.split(".", 1)[0]
            if path not in wanted_set and root_col not in wanted_set:
                continue
            offsets: list[int] = []
            if (
                getattr(col_meta, "has_dictionary_page", False)
                and col_meta.dictionary_page_offset is not None
            ):
                offsets.append(int(col_meta.dictionary_page_offset))
            if col_meta.data_page_offset is not None:
                offsets.append(int(col_meta.data_page_offset))
            if not offsets and col_meta.file_offset is not None:
                offsets.append(int(col_meta.file_offset))
            if offsets:
                start_off = min(offsets)
                comp_size = int(col_meta.total_compressed_size)
                if comp_size > 0:
                    ranges.append((start_off, start_off + comp_size - 1))
        if ranges:
            rf.prefetch_byte_ranges(ranges)

    def read_key_columns(
        self,
        key: str,
        columns: Sequence[str],
        *,
        target_source_ids: np.ndarray | None = None,
        optional_columns: Sequence[str] = (),
    ) -> Any:
        """Lee columnas permitidas de `key`, podando row-groups por `source_id` si aplica.

        Con `target_source_ids`, lee row-group por row-group, omite row-groups cuyas
        estadisticas `min`/`max` de `source_id` son disjuntas y filtra cada pieza en Arrow
        (`pyarrow.compute.is_in`) antes de materializar cualquier columna anidada.
        """
        req_cols = list(validate_voparquet_access(key, columns))
        opt_cols = (
            list(validate_voparquet_access(key, optional_columns))
            if len(optional_columns) > 0
            else []
        )

        pf, rf = self.open_parquet_file(key)
        try:
            final_cols = self._final_columns(pf, key, req_cols, opt_cols)
            if target_source_ids is None:
                return read_voparquet_columns(pf, final_cols, path_hint=key)

            target_arr = np.asarray(target_source_ids)
            rgs = _select_overlapping_row_groups_by_source_id(pf, target_arr)
            pieces: list[Any] = []
            for rg_idx in rgs:
                self._prefetch_row_group_columns(pf, rf, rg_idx, final_cols)
                piece = filter_table_by_source_ids(
                    pf.read_row_group(rg_idx, columns=final_cols),
                    target_arr,
                )
                if piece.num_rows > 0:
                    pieces.append(piece)
            if pieces:
                return concat_voparquet_tables(pieces)
            return read_voparquet_columns(pf, final_cols, path_hint=key, row_groups=[])
        finally:
            if rf is not None:
                self.total_bytes_downloaded += rf.bytes_downloaded
                self.total_range_requests += rf.num_range_requests
                rf.close()

    @staticmethod
    def _final_columns(
        pf: Any,
        key: str,
        req_cols: Sequence[str],
        opt_cols: Sequence[str],
    ) -> list[str]:
        avail = set(pf.schema_arrow.names)
        missing = [c for c in req_cols if c not in avail]
        if missing:
            raise KeyError(
                f"Columnas solicitadas ausentes en esquema Parquet ({key!r}): {missing!r}."
            )
        final_cols = list(req_cols) + [c for c in opt_cols if c in avail and c not in req_cols]
        validate_voparquet_access(key, final_cols)
        return final_cols

    def iter_row_groups(
        self,
        key: str,
        columns: Sequence[str],
        *,
        optional_columns: Sequence[str] = (),
        target_source_ids: np.ndarray | None = None,
        start_row_group: int = 0,
    ) -> Iterator[tuple[int, int, Any]]:
        """Itera `(rg_idx, n_row_groups, tabla)` row-group por row-group sobre `key`.

        La guardia dura anti-flujos / anti-`VariEpochFlags` se evalua de forma inmediata
        (antes de abrir el archivo). Con `target_source_ids` se omiten row-groups disjuntos
        por estadisticas y cada pieza se filtra por `source_id` antes de devolverla.
        """
        req_cols = list(validate_voparquet_access(key, columns))
        opt_cols = (
            list(validate_voparquet_access(key, optional_columns))
            if len(optional_columns) > 0
            else []
        )
        target_arr = None if target_source_ids is None else np.asarray(target_source_ids)
        return self._iter_row_groups_impl(
            key, req_cols, opt_cols, target_arr, int(start_row_group)
        )

    def _iter_row_groups_impl(
        self,
        key: str,
        req_cols: list[str],
        opt_cols: list[str],
        target_arr: np.ndarray | None,
        start_row_group: int,
    ) -> Iterator[tuple[int, int, Any]]:
        pf, rf = self.open_parquet_file(key)
        try:
            final_cols = self._final_columns(pf, key, req_cols, opt_cols)
            n_rg = int(pf.num_row_groups)
            if target_arr is None:
                rg_list = list(range(n_rg))
            else:
                rg_list = _select_overlapping_row_groups_by_source_id(pf, target_arr)
            for rg_idx in rg_list:
                if rg_idx < start_row_group:
                    continue
                self._prefetch_row_group_columns(pf, rf, rg_idx, final_cols)
                tbl = pf.read_row_group(rg_idx, columns=final_cols)
                if target_arr is not None:
                    tbl = filter_table_by_source_ids(tbl, target_arr)
                yield rg_idx, n_rg, tbl
        finally:
            if rf is not None:
                self.total_bytes_downloaded += rf.bytes_downloaded
                self.total_range_requests += rf.num_range_requests
                rf.close()

    def find_companion_keys(
        self,
        product_prefix: str,
        reference_key: str,
    ) -> list[str]:
        """Localiza los shards espaciales correspondientes en otro producto co-particionado."""
        _check_forbidden_path(product_prefix)
        reg_match = _REGION_RE.search(reference_key)
        if reg_match is not None:
            reg_token = f"region={reg_match.group(1)}/"
            candidates = self.list_parquet_keys(product_prefix + reg_token)
        else:
            candidates = self.list_parquet_keys(product_prefix)

        if len(candidates) <= 1:
            return candidates

        sec_match = _SECTOR_RE.search(Path(reference_key).stem)
        if sec_match is not None:
            sec_tok = sec_match.group(1)
            exact = [k for k in candidates if sec_tok in Path(k).stem or sec_tok in k]
            if exact:
                rest = [k for k in candidates if k not in exact]
                return exact + rest
        return candidates


# ---------------------------------------------------------------------------
# 4. Geometria celeste, verificacion N->E y reconstruccion de `scan_angle_rad`
# ---------------------------------------------------------------------------


def wrap_180_deg(angle_deg: float | np.ndarray) -> np.ndarray:
    """Envuelve un angulo o residuo angular `[deg]` al intervalo `[-90, +90)` (modulo `180 deg`)."""
    arr = np.asarray(angle_deg, dtype=np.float64)
    return np.mod(arr + 90.0, 180.0) - 90.0


def wrap_pi_rad(angle_rad: float | np.ndarray) -> np.ndarray:
    """Envuelve un angulo o residuo angular `[rad]` al intervalo `[-pi/2, +pi/2)` (modulo `pi`)."""
    arr = np.asarray(angle_rad, dtype=np.float64)
    return np.mod(arr + 0.5 * np.pi, np.pi) - 0.5 * np.pi


def _radec_deg_to_unit_and_tangent(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve `(u, e, n)` ortonormales en ICRS con convencion `N -> E` (`0=N, +pi/2=E`)."""
    ra_rad = np.deg2rad(ra_deg)
    dec_rad = np.deg2rad(dec_deg)
    cos_ra = np.cos(ra_rad)
    sin_ra = np.sin(ra_rad)
    cos_dec = np.cos(dec_rad)
    sin_dec = np.sin(dec_rad)

    u = np.stack((cos_dec * cos_ra, cos_dec * sin_ra, sin_dec), axis=-1)
    e = np.stack((-sin_ra, cos_ra, np.zeros_like(ra_rad)), axis=-1)
    n = np.stack((-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec), axis=-1)
    return u, e, n


def _unit_to_tangent_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construye la base tangente local `(e, n)` (`N -> E`) a partir de vectores unitarios `u`."""
    ra_rad = np.arctan2(u[..., 1], u[..., 0])
    dec_rad = np.arcsin(np.clip(u[..., 2], -1.0, 1.0))
    cos_ra = np.cos(ra_rad)
    sin_ra = np.sin(ra_rad)
    cos_dec = np.cos(dec_rad)
    sin_dec = np.sin(dec_rad)

    e = np.stack((-sin_ra, cos_ra, np.zeros_like(ra_rad)), axis=-1)
    n = np.stack((-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec), axis=-1)
    return e, n


def _normalize_vec3(v: np.ndarray, *, eps: float = 1e-15) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    ok = norms[..., 0] > eps
    safe_norms = np.where(norms > eps, norms, 1.0)
    return v / safe_norms, ok


def compute_pair_sep_and_pa_rad(
    ra_star_deg: float | np.ndarray,
    dec_star_deg: float | np.ndarray,
    ra_nb_deg: float | np.ndarray,
    dec_nb_deg: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Separacion ortodromica [`arcsec`] y angulo de posicion `PA_jk` [`rad`] en convencion `N -> E`.

    Formula exacta de Vincenty y posicion `N -> E` (`0` = Norte, `+pi/2` = Este,
    `pi` = Sur, `-pi/2` = Oeste):
    `PA = atan2(sin(d_ra)*cos(dec_j), cos(dec_k)*sin(dec_j) - sin(dec_k)*cos(dec_j)*cos(d_ra))`.
    """
    ra_k, dec_k, ra_j, dec_j = np.broadcast_arrays(
        np.asarray(ra_star_deg, dtype=np.float64),
        np.asarray(dec_star_deg, dtype=np.float64),
        np.asarray(ra_nb_deg, dtype=np.float64),
        np.asarray(dec_nb_deg, dtype=np.float64),
    )
    if not (
        np.all(np.isfinite(ra_k))
        and np.all(np.isfinite(dec_k))
        and np.all(np.isfinite(ra_j))
        and np.all(np.isfinite(dec_j))
    ):
        raise ValueError("Coordenadas no finitas en compute_pair_sep_and_pa_rad.")

    ra_k_rad = np.deg2rad(ra_k)
    dec_k_rad = np.deg2rad(dec_k)
    ra_j_rad = np.deg2rad(ra_j)
    dec_j_rad = np.deg2rad(dec_j)

    d_ra = ra_j_rad - ra_k_rad
    sin_dra = np.sin(d_ra)
    cos_dra = np.cos(d_ra)
    sin_dk = np.sin(dec_k_rad)
    cos_dk = np.cos(dec_k_rad)
    sin_dj = np.sin(dec_j_rad)
    cos_dj = np.cos(dec_j_rad)

    y = sin_dra * cos_dj
    x = cos_dk * sin_dj - sin_dk * cos_dj * cos_dra
    # Evitar -0.0 IEEE en y para que el rumbo Sur exacto (d_ra == 0, x < 0) devuelva +pi
    y_clean = np.where(y == 0.0, 0.0, y)

    num = np.hypot(x, y_clean)
    den = sin_dk * sin_dj + cos_dk * cos_dj * cos_dra
    sep_rad = np.arctan2(num, den)
    sep_arcsec = np.asarray(np.rad2deg(sep_rad) * 3600.0, dtype=np.float64)
    pa_rad = np.asarray(np.arctan2(y_clean, x), dtype=np.float64)
    return sep_arcsec, pa_rad


def verify_scan_law_ne_convention(
    ra_fov_deg: np.ndarray,
    dec_fov_deg: np.ndarray,
    scan_angle_fov_deg: np.ndarray,
    obmt_time_ns: np.ndarray,
) -> dict[str, Any]:
    """Verifica intrinsecamente sobre `CommandedScanLaw` que `scan_angle_fov` sigue `N -> E`.

    Evalua pares consecutivos con paso nominal (`0 < dt <= 60 s`), proyectando el vector
    tangente de velocidad del apuntado `Delta u_fov = u_{i+1} - u_i` en el punto medio
    esferico `u_mid` contra el vector comandado transportado en convencion `N -> E`
    (invariante modulo `180 deg` en `scan_mask.py`), descartando `N -> W` y `+90 deg`.
    """
    ra_arr = np.asarray(ra_fov_deg, dtype=np.float64)
    dec_arr = np.asarray(dec_fov_deg, dtype=np.float64)
    psi_deg_arr = np.asarray(scan_angle_fov_deg, dtype=np.float64)
    obmt_raw = np.asarray(obmt_time_ns)

    if ra_arr.ndim != 1 or ra_arr.size < 2:
        raise ValueError("verify_scan_law_ne_convention requiere vectores 1D con >= 2 filas.")
    n_rows = ra_arr.size
    if (
        dec_arr.shape != (n_rows,)
        or psi_deg_arr.shape != (n_rows,)
        or obmt_raw.shape != (n_rows,)
    ):
        raise ValueError(
            "ra_fov_deg, dec_fov_deg, scan_angle_fov_deg y obmt_time_ns deben tener igual forma."
        )

    # Diferencia entera antes de escalar por 1e-9 para conservar precision de 1 ns en int64
    if np.issubdtype(obmt_raw.dtype, np.integer):
        dt_s = np.asarray(np.diff(obmt_raw), dtype=np.float64) * 1.0e-9
        obmt_finite = np.ones(n_rows, dtype=bool)
    else:
        obmt_f = np.asarray(obmt_raw, dtype=np.float64)
        dt_s = np.diff(obmt_f) * 1.0e-9
        obmt_finite = np.isfinite(obmt_f)

    row_finite = (
        np.isfinite(ra_arr)
        & np.isfinite(dec_arr)
        & np.isfinite(psi_deg_arr)
        & obmt_finite
    )
    valid_step = row_finite[:-1] & row_finite[1:] & (dt_s > 0.0) & (dt_s <= 60.0)
    if not np.any(valid_step):
        raise ValueError(
            "No hay pares consecutivos validos con 0 < dt <= 60 s en CommandedScanLaw."
        )

    idx0 = np.flatnonzero(valid_step)
    idx1 = idx0 + 1

    u0, e0, n0 = _radec_deg_to_unit_and_tangent(ra_arr[idx0], dec_arr[idx0])
    u1, e1, n1 = _radec_deg_to_unit_and_tangent(ra_arr[idx1], dec_arr[idx1])

    du = u1 - u0
    du_norm = np.linalg.norm(du, axis=-1)
    u_mid, mid_ok = _normalize_vec3(u0 + u1)
    motion_ok = mid_ok & (du_norm > 1e-12)
    if not np.any(motion_ok):
        raise ValueError("Desplazamiento angular nulo en todos los pasos de CommandedScanLaw.")

    u0 = u0[motion_ok]
    e0 = e0[motion_ok]
    n0 = n0[motion_ok]
    u1 = u1[motion_ok]
    e1 = e1[motion_ok]
    n1 = n1[motion_ok]
    du = du[motion_ok]
    u_mid = u_mid[motion_ok]
    dt_valid_s = dt_s[valid_step][motion_ok]

    e_mid, n_mid = _unit_to_tangent_basis(u_mid)
    psi_vel_ne_deg = np.rad2deg(
        np.arctan2(np.sum(du * e_mid, axis=-1), np.sum(du * n_mid, axis=-1))
    )

    # Vector AL comandado bajo convencion N -> E en extremos i, i+1 transportado a u_mid
    psi0_rad = np.deg2rad(psi_deg_arr[idx0][motion_ok])
    psi1_rad = np.deg2rad(psi_deg_arr[idx1][motion_ok])
    v0_ne = np.sin(psi0_rad)[:, None] * e0 + np.cos(psi0_rad)[:, None] * n0
    v1_ne = np.sin(psi1_rad)[:, None] * e1 + np.cos(psi1_rad)[:, None] * n1
    flip = np.sum(v0_ne * v1_ne, axis=-1) < 0.0
    v1_ne = np.where(flip[:, None], -v1_ne, v1_ne)

    v_sum = v0_ne + v1_ne
    v_mid_tan = v_sum - np.sum(v_sum * u_mid, axis=-1, keepdims=True) * u_mid
    psi_cmd_ne_deg = np.rad2deg(
        np.arctan2(
            np.sum(v_mid_tan * e_mid, axis=-1),
            np.sum(v_mid_tan * n_mid, axis=-1),
        )
    )

    res_ne_deg = wrap_180_deg(psi_cmd_ne_deg - psi_vel_ne_deg)
    abs_res_ne_deg = np.abs(res_ne_deg)

    # Diagnostico comparativo frente a convenciones erroneas N->W (-psi) y +90 deg
    v0_nw = -np.sin(psi0_rad)[:, None] * e0 + np.cos(psi0_rad)[:, None] * n0
    v1_nw = -np.sin(psi1_rad)[:, None] * e1 + np.cos(psi1_rad)[:, None] * n1
    v1_nw = np.where((np.sum(v0_nw * v1_nw, axis=-1) < 0.0)[:, None], -v1_nw, v1_nw)
    v_nw_tan = (v0_nw + v1_nw) - np.sum((v0_nw + v1_nw) * u_mid, axis=-1, keepdims=True) * u_mid
    psi_cmd_nw_deg = np.rad2deg(
        np.arctan2(np.sum(v_nw_tan * e_mid, axis=-1), np.sum(v_nw_tan * n_mid, axis=-1))
    )
    abs_res_nw_deg = np.abs(wrap_180_deg(psi_cmd_nw_deg - psi_vel_ne_deg))
    abs_res_plus90_deg = np.abs(wrap_180_deg((psi_cmd_ne_deg + 90.0) - psi_vel_ne_deg))

    med_abs = float(np.median(abs_res_ne_deg))
    p99_abs = float(np.percentile(abs_res_ne_deg, 99.0))
    mean_bias = float(np.mean(res_ne_deg))
    frac_1deg = float(np.mean(abs_res_ne_deg <= 1.0))
    med_plus90 = float(np.median(abs_res_plus90_deg))

    is_ne = bool(
        med_abs < 0.05
        and p99_abs < 0.50
        and abs(mean_bias) < 0.10
        and frac_1deg >= 0.99
        and med_plus90 > 45.0
    )

    return {
        "n_valid_steps": int(abs_res_ne_deg.size),
        "median_dt_s": float(np.median(dt_valid_s)),
        "median_abs_residual_deg": med_abs,
        "p99_abs_residual_deg": p99_abs,
        "mean_bias_deg": mean_bias,
        "frac_within_1deg": frac_1deg,
        "median_abs_residual_nw_deg": float(np.median(abs_res_nw_deg)),
        "median_abs_residual_plus90_deg": med_plus90,
        "is_ne_convention": is_ne,
    }


@dataclass(frozen=True)
class ScanAngleReconstruction:
    """Resultado de la reconstruccion de `scan_angle_rad` desde `CommandedScanLaw`."""

    psi_rad: np.ndarray
    matched_fov: np.ndarray
    fov_sep_deg: np.ndarray
    psi_fov_untransported_rad: np.ndarray


@dataclass(frozen=True)
class ScanLawIndex:
    """Indice liviano de `CommandedScanLaw` ordenado independientemente por `bjd_fov1` y `bjd_fov2`.

    Las marcas de tiempo `bjd_fov1` y `bjd_fov2` estan en dias TCB baricentricos desde
    `JD 2455197.5` (misma escala que `g_obs_time`), NUNCA en `jd_time` de la nave, y se
    conservan en `float64` (tipo nativo `double` en ESA).
    Los angulos `ra_fov*`, `dec_fov*` y `scan_angle_fov*` se almacenan en `[deg]` con su
    tipo nativo ESA `float32`; `reconstruct_scan_angle_rad` promueve a `float64` solo los
    slices indexados antes de interpolar y aplicar transporte paralelo.
    """

    bjd_fov1: np.ndarray
    ra_fov1_deg: np.ndarray
    dec_fov1_deg: np.ndarray
    scan_angle_fov1_deg: np.ndarray
    bjd_fov2: np.ndarray
    ra_fov2_deg: np.ndarray
    dec_fov2_deg: np.ndarray
    scan_angle_fov2_deg: np.ndarray

    def __post_init__(self) -> None:
        b1 = np.asarray(self.bjd_fov1, dtype=np.float64)
        r1 = np.asarray(self.ra_fov1_deg).astype(np.float32, copy=False)
        d1 = np.asarray(self.dec_fov1_deg).astype(np.float32, copy=False)
        s1 = np.asarray(self.scan_angle_fov1_deg).astype(np.float32, copy=False)

        b2 = np.asarray(self.bjd_fov2, dtype=np.float64)
        r2 = np.asarray(self.ra_fov2_deg).astype(np.float32, copy=False)
        d2 = np.asarray(self.dec_fov2_deg).astype(np.float32, copy=False)
        s2 = np.asarray(self.scan_angle_fov2_deg).astype(np.float32, copy=False)

        if b1.ndim != 1 or b1.size < 2:
            raise ValueError("ScanLawIndex.bjd_fov1 debe ser 1D con >= 2 muestras.")
        if r1.shape != b1.shape or d1.shape != b1.shape or s1.shape != b1.shape:
            raise ValueError("Tablas FOV1 en ScanLawIndex deben tener la misma forma.")
        if b2.ndim != 1 or b2.size < 2:
            raise ValueError("ScanLawIndex.bjd_fov2 debe ser 1D con >= 2 muestras.")
        if r2.shape != b2.shape or d2.shape != b2.shape or s2.shape != b2.shape:
            raise ValueError("Tablas FOV2 en ScanLawIndex deben tener la misma forma.")

        if not (
            np.all(np.isfinite(b1))
            and np.all(np.isfinite(r1))
            and np.all(np.isfinite(d1))
            and np.all(np.isfinite(s1))
            and np.all(np.isfinite(b2))
            and np.all(np.isfinite(r2))
            and np.all(np.isfinite(d2))
            and np.all(np.isfinite(s2))
        ):
            raise ValueError("ScanLawIndex contiene valores no finitos.")

        if np.any(np.diff(b1) < 0.0):
            o1 = np.argsort(b1, kind="mergesort")
            b1, r1, d1, s1 = b1[o1], r1[o1], d1[o1], s1[o1]
        if np.any(np.diff(b2) < 0.0):
            o2 = np.argsort(b2, kind="mergesort")
            b2, r2, d2, s2 = b2[o2], r2[o2], d2[o2], s2[o2]

        object.__setattr__(self, "bjd_fov1", b1)
        object.__setattr__(self, "ra_fov1_deg", r1)
        object.__setattr__(self, "dec_fov1_deg", d1)
        object.__setattr__(self, "scan_angle_fov1_deg", s1)
        object.__setattr__(self, "bjd_fov2", b2)
        object.__setattr__(self, "ra_fov2_deg", r2)
        object.__setattr__(self, "dec_fov2_deg", d2)
        object.__setattr__(self, "scan_angle_fov2_deg", s2)

    @classmethod
    def from_raw_columns(
        cls,
        *,
        bjd_fov1: np.ndarray,
        ra_fov1: np.ndarray,
        dec_fov1: np.ndarray,
        scan_angle_fov1: np.ndarray,
        bjd_fov2: np.ndarray,
        ra_fov2: np.ndarray,
        dec_fov2: np.ndarray,
        scan_angle_fov2: np.ndarray,
        angles_in_radians: bool = False,
        scan_angles_in_radians: bool = False,
    ) -> ScanLawIndex:
        """Filtra filas no finitas, convierte unidades si es necesario y ordena por FOV."""
        b1 = np.asarray(bjd_fov1, dtype=np.float64)
        r1 = np.asarray(ra_fov1, dtype=np.float64)
        d1 = np.asarray(dec_fov1, dtype=np.float64)
        s1 = np.asarray(scan_angle_fov1, dtype=np.float64)

        b2 = np.asarray(bjd_fov2, dtype=np.float64)
        r2 = np.asarray(ra_fov2, dtype=np.float64)
        d2 = np.asarray(dec_fov2, dtype=np.float64)
        s2 = np.asarray(scan_angle_fov2, dtype=np.float64)

        if angles_in_radians:
            r1, d1 = np.rad2deg(r1), np.rad2deg(d1)
            r2, d2 = np.rad2deg(r2), np.rad2deg(d2)
        if scan_angles_in_radians:
            s1, s2 = np.rad2deg(s1), np.rad2deg(s2)

        m1 = np.isfinite(b1) & np.isfinite(r1) & np.isfinite(d1) & np.isfinite(s1)
        m2 = np.isfinite(b2) & np.isfinite(r2) & np.isfinite(d2) & np.isfinite(s2)

        return cls(
            bjd_fov1=b1[m1],
            ra_fov1_deg=r1[m1],
            dec_fov1_deg=d1[m1],
            scan_angle_fov1_deg=s1[m1],
            bjd_fov2=b2[m2],
            ra_fov2_deg=r2[m2],
            dec_fov2_deg=d2[m2],
            scan_angle_fov2_deg=s2[m2],
        )

    def save_cache(self, path: Path | str) -> Path:
        """Guarda cache compacta de `ScanLawIndex` en formato `.npz` o `.parquet`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        if suffix == ".npz":
            np.savez_compressed(
                out_path,
                bjd_fov1=self.bjd_fov1,
                ra_fov1_deg=self.ra_fov1_deg,
                dec_fov1_deg=self.dec_fov1_deg,
                scan_angle_fov1_deg=self.scan_angle_fov1_deg,
                bjd_fov2=self.bjd_fov2,
                ra_fov2_deg=self.ra_fov2_deg,
                dec_fov2_deg=self.dec_fov2_deg,
                scan_angle_fov2_deg=self.scan_angle_fov2_deg,
            )
            return out_path
        if suffix == ".parquet":
            if self.bjd_fov1.size != self.bjd_fov2.size:
                raise ValueError(
                    "Para longitudes distintas entre FOV1 y FOV2 use formato de cache '.npz'."
                )
            pa, _, pq = _require_pyarrow()
            tbl = pa.table(
                {
                    "bjd_fov1": self.bjd_fov1,
                    "ra_fov1_deg": self.ra_fov1_deg,
                    "dec_fov1_deg": self.dec_fov1_deg,
                    "scan_angle_fov1_deg": self.scan_angle_fov1_deg,
                    "bjd_fov2": self.bjd_fov2,
                    "ra_fov2_deg": self.ra_fov2_deg,
                    "dec_fov2_deg": self.dec_fov2_deg,
                    "scan_angle_fov2_deg": self.scan_angle_fov2_deg,
                }
            )
            pq.write_table(tbl, out_path, compression="zstd")
            return out_path
        raise ValueError(
            f"Formato de cache no soportado para ScanLawIndex ({out_path.suffix!r}); use '.npz' o '.parquet'."
        )

    @classmethod
    def load_cache(cls, path: Path | str) -> ScanLawIndex:
        """Carga `ScanLawIndex` desde un archivo `.npz` o `.parquet`."""
        in_path = Path(path)
        suffix = in_path.suffix.lower()
        if suffix == ".npz":
            # Carga secuencial: cada columna angular se convierte a float32 antes de leer la
            # siguiente, evitando duplicar en RAM caches legados guardados en float64.
            with np.load(in_path, allow_pickle=False) as data:
                b1 = np.asarray(data["bjd_fov1"], dtype=np.float64)
                r1 = data["ra_fov1_deg"].astype(np.float32, copy=False)
                d1 = data["dec_fov1_deg"].astype(np.float32, copy=False)
                s1 = data["scan_angle_fov1_deg"].astype(np.float32, copy=False)
                b2 = np.asarray(data["bjd_fov2"], dtype=np.float64)
                r2 = data["ra_fov2_deg"].astype(np.float32, copy=False)
                d2 = data["dec_fov2_deg"].astype(np.float32, copy=False)
                s2 = data["scan_angle_fov2_deg"].astype(np.float32, copy=False)
            return cls(
                bjd_fov1=b1,
                ra_fov1_deg=r1,
                dec_fov1_deg=d1,
                scan_angle_fov1_deg=s1,
                bjd_fov2=b2,
                ra_fov2_deg=r2,
                dec_fov2_deg=d2,
                scan_angle_fov2_deg=s2,
            )
        if suffix == ".parquet":
            _, _, pq = _require_pyarrow()
            tbl = pq.read_table(
                in_path,
                columns=[
                    "bjd_fov1",
                    "ra_fov1_deg",
                    "dec_fov1_deg",
                    "scan_angle_fov1_deg",
                    "bjd_fov2",
                    "ra_fov2_deg",
                    "dec_fov2_deg",
                    "scan_angle_fov2_deg",
                ],
            )
            return cls(
                bjd_fov1=np.asarray(tbl["bjd_fov1"].to_numpy(zero_copy_only=False), dtype=np.float64),
                ra_fov1_deg=tbl["ra_fov1_deg"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
                dec_fov1_deg=tbl["dec_fov1_deg"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
                scan_angle_fov1_deg=tbl["scan_angle_fov1_deg"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
                bjd_fov2=np.asarray(tbl["bjd_fov2"].to_numpy(zero_copy_only=False), dtype=np.float64),
                ra_fov2_deg=tbl["ra_fov2_deg"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
                dec_fov2_deg=tbl["dec_fov2_deg"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
                scan_angle_fov2_deg=tbl["scan_angle_fov2_deg"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
            )
        raise ValueError(
            f"Formato de cache no soportado para ScanLawIndex ({in_path.suffix!r}); use '.npz' o '.parquet'."
        )


def _interpolate_single_fov(
    t_query_d: np.ndarray,
    t_finite_mask: np.ndarray,
    bjd_fov: np.ndarray,
    ra_fov_deg: np.ndarray,
    dec_fov_deg: np.ndarray,
    scan_angle_fov_deg: np.ndarray,
    u_star: np.ndarray,
    max_gap_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpola apuntado `u_fov`, direccion AL `v_fov`, `sep_deg` y `psi_fov_untransported`."""
    n_q = t_query_d.size
    m_fov = bjd_fov.size

    u_fov = np.zeros((n_q, 3), dtype=np.float64)
    v_fov = np.zeros((n_q, 3), dtype=np.float64)
    sep_deg = np.full(n_q, np.inf, dtype=np.float64)
    psi_untrans = np.full(n_q, np.nan, dtype=np.float64)
    valid = np.zeros(n_q, dtype=bool)

    if not np.any(t_finite_mask):
        return valid, sep_deg, u_fov, v_fov, psi_untrans

    t_sub = t_query_d[t_finite_mask]
    in_bounds = (t_sub >= bjd_fov[0]) & (t_sub <= bjd_fov[-1])
    if not np.any(in_bounds):
        return valid, sep_deg, u_fov, v_fov, psi_untrans

    idx_hi = np.clip(np.searchsorted(bjd_fov, t_sub, side="right"), 1, m_fov - 1)
    idx_lo = idx_hi - 1

    t_lo = bjd_fov[idx_lo]
    t_hi = bjd_fov[idx_hi]
    dt_d = t_hi - t_lo
    gap_s = dt_d * 86_400.0
    step_ok = in_bounds & (gap_s >= 0.0) & (gap_s <= max_gap_s)
    if not np.any(step_ok):
        return valid, sep_deg, u_fov, v_fov, psi_untrans

    q_indices = np.flatnonzero(t_finite_mask)[step_ok]
    lo_ok = idx_lo[step_ok]
    hi_ok = idx_hi[step_ok]
    dt_ok = dt_d[step_ok]
    w = np.where(dt_ok > 0.0, (t_sub[step_ok] - bjd_fov[lo_ok]) / np.where(dt_ok > 0.0, dt_ok, 1.0), 0.0)
    w = np.clip(w, 0.0, 1.0)

    # Promocion a float64 unicamente de los slices indexados idx0 (lo_ok) / idx1 (hi_ok):
    # las tablas angulares completas permanecen en su tipo nativo ESA float32.
    ra0_d = ra_fov_deg[lo_ok].astype(np.float64)
    dec0_d = dec_fov_deg[lo_ok].astype(np.float64)
    ra1_d = ra_fov_deg[hi_ok].astype(np.float64)
    dec1_d = dec_fov_deg[hi_ok].astype(np.float64)
    u0, e0, n0 = _radec_deg_to_unit_and_tangent(ra0_d, dec0_d)
    u1, e1, n1 = _radec_deg_to_unit_and_tangent(ra1_d, dec1_d)

    u_interp_raw = (1.0 - w)[:, None] * u0 + w[:, None] * u1
    u_interp, u_ok = _normalize_vec3(u_interp_raw)

    # Interpolacion circular intrinseca sobre el fibrado tangente de S^2 (libre de singularidad polar)
    psi0_r = np.deg2rad(scan_angle_fov_deg[lo_ok].astype(np.float64))
    psi1_r = np.deg2rad(scan_angle_fov_deg[hi_ok].astype(np.float64))
    v0 = np.sin(psi0_r)[:, None] * e0 + np.cos(psi0_r)[:, None] * n0
    v1 = np.sin(psi1_r)[:, None] * e1 + np.cos(psi1_r)[:, None] * n1
    flip = np.sum(v0 * v1, axis=-1) < 0.0
    v1 = np.where(flip[:, None], -v1, v1)

    v_raw = (1.0 - w)[:, None] * v0 + w[:, None] * v1
    v_tan = v_raw - np.sum(v_raw * u_interp, axis=-1, keepdims=True) * u_interp
    v_interp, v_ok = _normalize_vec3(v_tan)

    e_fov, n_fov = _unit_to_tangent_basis(u_interp)
    psi_fov_rad = np.arctan2(
        np.sum(v_interp * e_fov, axis=-1),
        np.sum(v_interp * n_fov, axis=-1),
    )

    # Distancia angular exacta por cuerda entre u_interp y u_star
    u_st_sub = u_star[q_indices]
    chord = np.linalg.norm(u_interp - u_st_sub, axis=-1)
    ang_sep_deg = np.rad2deg(2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)))

    both_ok = u_ok & v_ok
    good_q = q_indices[both_ok]
    valid[good_q] = True
    sep_deg[good_q] = ang_sep_deg[both_ok]
    u_fov[good_q] = u_interp[both_ok]
    v_fov[good_q] = v_interp[both_ok]
    psi_untrans[good_q] = psi_fov_rad[both_ok]
    return valid, sep_deg, u_fov, v_fov, psi_untrans


def reconstruct_scan_angle_rad(
    g_obs_time_tcb_d: np.ndarray,
    ra_star_deg: float | np.ndarray,
    dec_star_deg: float | np.ndarray,
    scan_law_index: ScanLawIndex,
    *,
    max_gap_s: float = 60.0,
    max_fov_sep_deg: float = 1.0,
    apply_parallel_transport: bool = True,
) -> ScanAngleReconstruction:
    """Reconstruye `scan_angle_rad` [`rad`, `N -> E`] para epocas `g_obs_time` [`d TCB`].

    1. Interpola con `np.searchsorted` en `bjd_fov1` y `bjd_fov2` (rechazando saltos `> max_gap_s`).
    2. Desambigua FOV1 vs FOV2 por distancia angular minima a `(ra_star_deg, dec_star_deg)`,
       marcando `matched_fov = 0` (`psi_rad = NaN`) si `min_sep_deg > max_fov_sep_deg`.
    3. Con `apply_parallel_transport=True`, transporta paralelamente la direccion AL desde
       el centro del FOV hasta la estrella mediante el polo instantaneo `z_hat = normalize(u_fov x v_fov)`
       y `v_star = normalize(z_hat x u_star)`.
    """
    if max_gap_s <= 0.0:
        raise ValueError("max_gap_s debe ser > 0.")
    if max_fov_sep_deg <= 0.0:
        raise ValueError("max_fov_sep_deg debe ser > 0.")

    t_arr = np.asarray(g_obs_time_tcb_d, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError("g_obs_time_tcb_d debe ser un vector 1D.")
    n_ep = t_arr.size

    ra_st = np.broadcast_to(np.asarray(ra_star_deg, dtype=np.float64), (n_ep,))
    dec_st = np.broadcast_to(np.asarray(dec_star_deg, dtype=np.float64), (n_ep,))
    if not (np.all(np.isfinite(ra_st)) and np.all(np.isfinite(dec_st))):
        raise ValueError("ra_star_deg y dec_star_deg deben ser finitos.")

    u_star, e_star, n_star = _radec_deg_to_unit_and_tangent(ra_st, dec_st)
    t_finite = np.isfinite(t_arr)

    val1, sep1, u1, v1, psi1_untrans = _interpolate_single_fov(
        t_query_d=t_arr,
        t_finite_mask=t_finite,
        bjd_fov=scan_law_index.bjd_fov1,
        ra_fov_deg=scan_law_index.ra_fov1_deg,
        dec_fov_deg=scan_law_index.dec_fov1_deg,
        scan_angle_fov_deg=scan_law_index.scan_angle_fov1_deg,
        u_star=u_star,
        max_gap_s=float(max_gap_s),
    )
    val2, sep2, u2, v2, psi2_untrans = _interpolate_single_fov(
        t_query_d=t_arr,
        t_finite_mask=t_finite,
        bjd_fov=scan_law_index.bjd_fov2,
        ra_fov_deg=scan_law_index.ra_fov2_deg,
        dec_fov_deg=scan_law_index.dec_fov2_deg,
        scan_angle_fov_deg=scan_law_index.scan_angle_fov2_deg,
        u_star=u_star,
        max_gap_s=float(max_gap_s),
    )

    choose_1 = sep1 <= sep2
    min_sep = np.where(choose_1, sep1, sep2)
    any_valid_bracket = val1 | val2
    fov_sep_out = np.where(any_valid_bracket, min_sep, np.nan)

    matched = any_valid_bracket & (min_sep <= float(max_fov_sep_deg))
    matched_fov = np.where(~matched, 0, np.where(choose_1, 1, 2)).astype(np.int8)

    psi_untrans_out = np.full(n_ep, np.nan, dtype=np.float64)
    psi_out = np.full(n_ep, np.nan, dtype=np.float64)

    if np.any(matched):
        m_idx = np.flatnonzero(matched)
        c1_m = choose_1[m_idx]
        u_fov_m = np.where(c1_m[:, None], u1[m_idx], u2[m_idx])
        v_fov_m = np.where(c1_m[:, None], v1[m_idx], v2[m_idx])
        untrans_m = np.where(c1_m, psi1_untrans[m_idx], psi2_untrans[m_idx])
        psi_untrans_out[m_idx] = untrans_m

        if apply_parallel_transport:
            z_raw = np.cross(u_fov_m, v_fov_m)
            z_hat, z_ok = _normalize_vec3(z_raw)
            v_star_raw = np.cross(z_hat, u_star[m_idx])
            v_star, vs_ok = _normalize_vec3(v_star_raw)
            psi_tp = np.arctan2(
                np.sum(v_star * e_star[m_idx], axis=-1),
                np.sum(v_star * n_star[m_idx], axis=-1),
            )
            psi_out[m_idx] = np.where(z_ok & vs_ok, psi_tp, untrans_m)
        else:
            psi_out[m_idx] = untrans_m

    return ScanAngleReconstruction(
        psi_rad=psi_out,
        matched_fov=matched_fov,
        fov_sep_deg=fov_sep_out,
        psi_fov_untransported_rad=psi_untrans_out,
    )


# ---------------------------------------------------------------------------
# 5. Regla serializable, diagnostico de bits altos 15-31 y mapeo a `rejected_by_photometry`
# ---------------------------------------------------------------------------

_VALID_RULE_STATUSES: tuple[str, ...] = (
    "pending_human_review",
    "provisional_pre_flux",
    "frozen",
)
_VALID_HIGH_BITS_POLICIES: tuple[str, ...] = (
    "none",
    "unsigned_32bit_mask",
    "hard_invalid",
)
_HIGH_BITS_15_31_MASK_I64: np.int64 = np.int64(0xFFFF8000)
_HIGH_BITS_15_31_MASK_U64: np.uint64 = np.uint64(0xFFFF8000)
_UNSIGNED_32BIT_MASK_I64: np.int64 = np.int64(0xFFFFFFFF)
_INT_DECIMAL_RE = re.compile(r"[+-]?\d+")
_INT_HEX_RE = re.compile(r"[+-]?0[xX][0-9a-fA-F]+")
_XML_HIGH_BIT_MENTION_RE = re.compile(
    r"\bbit[s]?\s*(?:1[5-9]|2[0-9]|3[01])\b"
    r"|\bbit[s]?\s*\d{1,2}\s*(?:\.\.|-|to|a)\s*(?:1[5-9]|2[0-9]|3[01])\b",
    flags=re.IGNORECASE,
)
_XML_SENTINEL_MENTION_RE = re.compile(
    r"\b(?:sentinel|centinela|null\s+value|missing\s+value)\b",
    flags=re.IGNORECASE,
)
_SIGNED_32_OR_NARROWER_DTYPES: frozenset[str] = frozenset(
    {"int32", "int16", "int8", "int", "short", "i4", "<i4", ">i4", "i2", "<i2", ">i2"}
)


def _parse_optional_int_literal(text: str) -> int | None:
    s = text.strip()
    if not s:
        return None
    if _INT_DECIMAL_RE.fullmatch(s) is not None:
        return int(s, 10)
    if _INT_HEX_RE.fullmatch(s) is not None:
        return int(s, 16)
    return None


def get_column_raw_dtype_str(table: Any, col_name: str) -> str:
    """Captura el dtype crudo (`int32`, `int64`, `uint64`, etc.) antes de castear a `int64`."""
    if not isinstance(col_name, str) or not col_name.strip():
        raise ValueError("col_name debe ser un string no vacio.")

    if isinstance(table, SyntheticVOParquetTable):
        if col_name not in table.column_names:
            raise KeyError(f"Columna {col_name!r} no existe en SyntheticVOParquetTable.")
        arr_s = table[col_name].to_numpy(zero_copy_only=False)
        if arr_s.dtype != object:
            return str(arr_s.dtype)
        for item in table[col_name].to_pylist():
            if isinstance(item, np.ndarray) and item.dtype != object:
                return str(item.dtype)
            if isinstance(item, np.generic):
                return str(item.dtype)
        return "object"

    if isinstance(table, Mapping):
        if col_name not in table:
            raise KeyError(f"Columna {col_name!r} no existe en mapping.")
        return str(np.asarray(table[col_name]).dtype)

    schema_obj = (
        table.schema_arrow
        if hasattr(table, "schema_arrow")
        else (table.schema if hasattr(table, "schema") else None)
    )
    if schema_obj is not None and hasattr(schema_obj, "field"):
        names_seq = list(schema_obj.names) if hasattr(schema_obj, "names") else []
        if names_seq and col_name not in names_seq:
            raise KeyError(f"Columna {col_name!r} no existe en esquema ({names_seq!r}).")
        field = schema_obj.field(col_name)
        dtype = field.type
        while hasattr(dtype, "value_type"):
            dtype = dtype.value_type
        dtype_str = str(dtype)
        if dtype_str != "scalar":
            return dtype_str

    if hasattr(table, "__getitem__"):
        col = table[col_name]
        if hasattr(col, "type"):
            dtype_c = col.type
            while hasattr(dtype_c, "value_type"):
                dtype_c = dtype_c.value_type
            if str(dtype_c) != "scalar":
                return str(dtype_c)
        if hasattr(col, "to_numpy"):
            return str(col.to_numpy(zero_copy_only=False).dtype)
        return str(np.asarray(col).dtype)

    raise TypeError(
        f"No fue posible extraer dtype crudo de {col_name!r} en objeto {type(table).__name__}."
    )


def _parse_xml_high_bits_info(
    xml_field_meta: Mapping[str, Any] | str | None,
) -> tuple[bool, bool]:
    """Devuelve `(xml_documents_high_bits, xml_documents_sentinel)` desde metadatos XML ESA."""
    if xml_field_meta is None:
        return False, False
    if isinstance(xml_field_meta, str):
        desc = xml_field_meta
        options: Sequence[Any] = ()
        null_val = ""
    elif isinstance(xml_field_meta, Mapping):
        desc = str(xml_field_meta.get("description", ""))
        raw_opts = xml_field_meta.get("options", ())
        options = raw_opts if isinstance(raw_opts, Sequence) and not isinstance(raw_opts, (str, bytes)) else ()
        null_val = str(
            xml_field_meta.get("null_value", xml_field_meta.get("null", ""))
        ).strip()
    else:
        return False, False

    docs_high = False
    docs_sentinel = bool(null_val)

    if _XML_HIGH_BIT_MENTION_RE.search(desc) is not None:
        docs_high = True
    for hex_tok in _INT_HEX_RE.findall(desc):
        parsed_h = _parse_optional_int_literal(hex_tok)
        if parsed_h is not None and parsed_h > 0 and (parsed_h & 0xFFFF8000) != 0:
            docs_high = True
    if _XML_SENTINEL_MENTION_RE.search(desc) is not None:
        docs_sentinel = True

    for opt in options:
        if not isinstance(opt, Mapping):
            continue
        opt_name = str(opt.get("name", ""))
        opt_val_str = str(opt.get("value", ""))
        if _XML_HIGH_BIT_MENTION_RE.search(opt_name) is not None:
            docs_high = True
        if (
            _XML_SENTINEL_MENTION_RE.search(opt_name) is not None
            or opt_name.strip().lower() in ("sentinel", "centinela", "null", "missing")
        ):
            docs_sentinel = True
        parsed_v = _parse_optional_int_literal(opt_val_str)
        if parsed_v is not None:
            if parsed_v < 0:
                docs_sentinel = True
            elif (15 <= parsed_v <= 31) or ((parsed_v & 0xFFFF8000) != 0):
                docs_high = True

    return docs_high, docs_sentinel


class HighBits15To31Accumulator:
    """Acumulador streaming O(1) en RAM para inspeccionar bits 15-31 y signo crudo."""

    def __init__(
        self,
        *,
        xml_field_meta: Mapping[str, Any] | str | None = None,
    ) -> None:
        self._xml_field_meta: Mapping[str, Any] | str | None = (
            dict(xml_field_meta)
            if isinstance(xml_field_meta, Mapping)
            else xml_field_meta
        )
        self._raw_dtypes_seen: list[str] = []
        self.n_total: int = 0
        self.n_negative: int = 0
        self.n_any_bit_15_31: int = 0
        self.n_all_bits_15_31_set: int = 0
        self._n_neg_sign_ext_compatible: int = 0
        self._n_pos_any_bit_15_31: int = 0
        self._sample_unique: list[int] = []

    def set_xml_field_meta(
        self,
        xml_field_meta: Mapping[str, Any] | str | None,
    ) -> None:
        self._xml_field_meta = (
            dict(xml_field_meta)
            if isinstance(xml_field_meta, Mapping)
            else xml_field_meta
        )

    def update(self, raw_flags: Any, raw_dtype_str: str) -> None:
        dtype_s = str(raw_dtype_str).strip() if raw_dtype_str is not None else ""
        if not dtype_s:
            dtype_s = "unknown"
        if dtype_s not in self._raw_dtypes_seen:
            self._raw_dtypes_seen.append(dtype_s)

        dtype_low = dtype_s.lower()
        is_unsigned = dtype_low.startswith("u") or (
            isinstance(raw_flags, np.ndarray)
            and np.issubdtype(raw_flags.dtype, np.unsignedinteger)
        )

        if is_unsigned:
            if hasattr(raw_flags, "to_pylist"):
                u_arr = np.array(
                    [0 if v is None else int(v) for v in raw_flags.to_pylist()],
                    dtype=np.uint64,
                )
            else:
                arr_raw = np.asarray(raw_flags)
                if arr_raw.ndim != 1:
                    raise ValueError(
                        f"Se esperaba vector 1D de banderas, recibido shape={arr_raw.shape}."
                    )
                if arr_raw.dtype == object:
                    u_arr = np.array(
                        [0 if v is None else int(v) for v in arr_raw.tolist()],
                        dtype=np.uint64,
                    )
                else:
                    u_arr = np.asarray(arr_raw, dtype=np.uint64)
            if u_arr.size == 0:
                return
            self.n_total += int(u_arr.size)
            high_u = u_arr & _HIGH_BITS_15_31_MASK_U64
            any_m = high_u != np.uint64(0)
            all_m = high_u == _HIGH_BITS_15_31_MASK_U64
            n_any_u = int(np.sum(any_m))
            self.n_any_bit_15_31 += n_any_u
            self._n_pos_any_bit_15_31 += n_any_u
            self.n_all_bits_15_31_set += int(np.sum(all_m))
            uniq_u = np.unique(u_arr)[:10]
            self._sample_unique = sorted(
                set(self._sample_unique) | {int(x) for x in uniq_u.tolist()}
            )[:10]
            return

        i_arr = _extract_1d_bitflags(raw_flags)
        if i_arr.size == 0:
            return

        self.n_total += int(i_arr.size)
        neg_m = i_arr < 0
        n_neg = int(np.sum(neg_m))
        self.n_negative += n_neg

        high_i = i_arr & _HIGH_BITS_15_31_MASK_I64
        any_m = high_i != 0
        all_m = high_i == _HIGH_BITS_15_31_MASK_I64
        self.n_any_bit_15_31 += int(np.sum(any_m))
        self.n_all_bits_15_31_set += int(np.sum(all_m))
        self._n_pos_any_bit_15_31 += int(np.sum((~neg_m) & any_m))

        if n_neg > 0:
            neg_vals = i_arr[neg_m]
            in_i32_range = neg_vals >= -(np.int64(1) << 31)
            if dtype_low in _SIGNED_32_OR_NARROWER_DTYPES:
                compat = in_i32_range
            else:
                compat = in_i32_range & ((neg_vals >> 15) == -1)
            self._n_neg_sign_ext_compatible += int(np.sum(compat))

        uniq_i = np.unique(i_arr)[:10]
        self._sample_unique = sorted(
            set(self._sample_unique) | {int(x) for x in uniq_i.tolist()}
        )[:10]

    def finalize(self) -> dict[str, Any]:
        if len(self._raw_dtypes_seen) == 0:
            raw_dtype_out = "unknown"
        elif len(self._raw_dtypes_seen) == 1:
            raw_dtype_out = self._raw_dtypes_seen[0]
        else:
            raw_dtype_out = ",".join(self._raw_dtypes_seen)

        xml_docs_high, xml_docs_sentinel = _parse_xml_high_bits_info(self._xml_field_meta)

        if self.n_negative == 0 and self.n_any_bit_15_31 == 0:
            detected_pattern = "clean"
        elif self.n_negative > 0:
            all_neg_compat = self._n_neg_sign_ext_compatible == self.n_negative
            pos_high_ok = (self._n_pos_any_bit_15_31 == 0) or xml_docs_high
            if all_neg_compat and pos_high_ok and (not xml_docs_sentinel):
                detected_pattern = "sign_extension_int32_to_int64"
            else:
                detected_pattern = "sentinel_or_undocumented"
        else:
            if xml_docs_high and (not xml_docs_sentinel):
                detected_pattern = "clean"
            else:
                detected_pattern = "sentinel_or_undocumented"

        if detected_pattern == "clean":
            recommended_policy = "none"
        elif detected_pattern == "sign_extension_int32_to_int64":
            recommended_policy = "unsigned_32bit_mask"
        else:
            recommended_policy = "hard_invalid"

        return {
            "raw_dtype": raw_dtype_out,
            "n_total": int(self.n_total),
            "n_negative": int(self.n_negative),
            "n_any_bit_15_31": int(self.n_any_bit_15_31),
            "n_all_bits_15_31_set": int(self.n_all_bits_15_31_set),
            "sample_unique_raw_values": list(self._sample_unique),
            "xml_documents_high_bits": bool(xml_docs_high),
            "detected_pattern": detected_pattern,
            "recommended_policy": recommended_policy,
        }


def inspect_high_bits_15_31(
    raw_flags: Any,
    raw_dtype_str: str,
    xml_field_meta: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Inspecciona directamente bits altos 15-31 y extension de signo en un vector de banderas."""
    acc = HighBits15To31Accumulator(xml_field_meta=xml_field_meta)
    acc.update(raw_flags, raw_dtype_str)
    return acc.finalize()


@dataclass(frozen=True)
class PhotometryRejectionRule:
    """Regla auditable y serializable para mapear banderas de epoca DR4 a `rejected_by_photometry`.

    Prohibido incluir bits asociados a variabilidad astrofisica o `VariEpochFlags`.
    """

    rule_status: Literal["pending_human_review", "provisional_pre_flux", "frozen"]
    reject_transit_proc_bitmask: int
    reject_transit_acq_bitmask: int
    require_g_n_obs_gt_zero: bool = True
    require_finite_time_and_positive_sigma: bool = True
    excluded_variability_like_proc_bits: tuple[int, ...] = ()
    excluded_variability_like_acq_bits: tuple[int, ...] = ()
    notes: str = ""
    high_bits_15_31_policy: Literal["none", "unsigned_32bit_mask", "hard_invalid"] = "none"

    def __post_init__(self) -> None:
        if self.rule_status not in _VALID_RULE_STATUSES:
            raise ValueError(
                f"rule_status invalido: {self.rule_status!r} "
                f"(se esperaba uno de {_VALID_RULE_STATUSES!r})."
            )
        if self.high_bits_15_31_policy not in _VALID_HIGH_BITS_POLICIES:
            raise ValueError(
                f"high_bits_15_31_policy invalida: {self.high_bits_15_31_policy!r} "
                f"(se esperaba una de {_VALID_HIGH_BITS_POLICIES!r})."
            )
        if isinstance(self.reject_transit_proc_bitmask, bool) or not isinstance(
            self.reject_transit_proc_bitmask, (int, np.integer)
        ):
            raise TypeError("reject_transit_proc_bitmask debe ser entero >= 0.")
        if isinstance(self.reject_transit_acq_bitmask, bool) or not isinstance(
            self.reject_transit_acq_bitmask, (int, np.integer)
        ):
            raise TypeError("reject_transit_acq_bitmask debe ser entero >= 0.")

        proc_mask = int(self.reject_transit_proc_bitmask)
        acq_mask = int(self.reject_transit_acq_bitmask)
        if proc_mask < 0 or acq_mask < 0:
            raise ValueError("Las mascaras de bits de rechazo deben ser >= 0.")

        excl_proc = tuple(sorted({int(b) for b in self.excluded_variability_like_proc_bits}))
        excl_acq = tuple(sorted({int(b) for b in self.excluded_variability_like_acq_bits}))

        for b in excl_proc:
            if b < 0 or b > 62:
                raise ValueError(f"Indice de bit proc fuera de rango [0, 62]: {b}.")
            if (proc_mask & (1 << b)) != 0:
                raise ValueError(
                    f"El bit {b} de transit_proc_flags esta marcado como variabilidad "
                    "y NO puede incluirse en reject_transit_proc_bitmask."
                )
        for b in excl_acq:
            if b < 0 or b > 62:
                raise ValueError(f"Indice de bit acq fuera de rango [0, 62]: {b}.")
            if (acq_mask & (1 << b)) != 0:
                raise ValueError(
                    f"El bit {b} de transit_acq_flags esta marcado como variabilidad "
                    "y NO puede incluirse en reject_transit_acq_bitmask."
                )

        object.__setattr__(self, "reject_transit_proc_bitmask", proc_mask)
        object.__setattr__(self, "reject_transit_acq_bitmask", acq_mask)
        object.__setattr__(self, "require_g_n_obs_gt_zero", bool(self.require_g_n_obs_gt_zero))
        object.__setattr__(
            self,
            "require_finite_time_and_positive_sigma",
            bool(self.require_finite_time_and_positive_sigma),
        )
        object.__setattr__(self, "excluded_variability_like_proc_bits", excl_proc)
        object.__setattr__(self, "excluded_variability_like_acq_bits", excl_acq)
        object.__setattr__(self, "notes", str(self.notes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_status": self.rule_status,
            "reject_transit_proc_bitmask": self.reject_transit_proc_bitmask,
            "reject_transit_acq_bitmask": self.reject_transit_acq_bitmask,
            "require_g_n_obs_gt_zero": self.require_g_n_obs_gt_zero,
            "require_finite_time_and_positive_sigma": self.require_finite_time_and_positive_sigma,
            "excluded_variability_like_proc_bits": list(self.excluded_variability_like_proc_bits),
            "excluded_variability_like_acq_bits": list(self.excluded_variability_like_acq_bits),
            "high_bits_15_31_policy": self.high_bits_15_31_policy,
            "notes": self.notes,
        }

    def canonical_json(self) -> str:
        """Serializacion JSON canonica y determinista de la regla."""
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def compute_sha256(self) -> str:
        """Hash SHA-256 hexadecimal (64 chars) sobre `canonical_json()`."""
        return hashlib.sha256(self.canonical_json().encode("ascii")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhotometryRejectionRule:
        high_policy = (
            data["high_bits_15_31_policy"]
            if "high_bits_15_31_policy" in data
            else "none"
        )
        return cls(
            rule_status=data["rule_status"],
            reject_transit_proc_bitmask=int(data["reject_transit_proc_bitmask"]),
            reject_transit_acq_bitmask=int(data["reject_transit_acq_bitmask"]),
            require_g_n_obs_gt_zero=bool(data.get("require_g_n_obs_gt_zero", True)),
            require_finite_time_and_positive_sigma=bool(
                data.get("require_finite_time_and_positive_sigma", True)
            ),
            excluded_variability_like_proc_bits=tuple(
                int(b) for b in data.get("excluded_variability_like_proc_bits", ())
            ),
            excluded_variability_like_acq_bits=tuple(
                int(b) for b in data.get("excluded_variability_like_acq_bits", ())
            ),
            notes=str(data.get("notes", "")),
            high_bits_15_31_policy=high_policy,
        )


def _extract_1d_numeric_and_null_mask(values: Iterable[Any] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(values, "to_pylist"):
        raw_list = values.to_pylist()
        vals = np.empty(len(raw_list), dtype=np.float64)
        is_null = np.zeros(len(raw_list), dtype=bool)
        for i, item in enumerate(raw_list):
            if item is None:
                vals[i] = np.nan
                is_null[i] = True
            else:
                fval = float(item)
                vals[i] = fval
                if not np.isfinite(fval):
                    is_null[i] = True
        return vals, is_null

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"Se esperaba vector 1D, recibido shape={arr.shape}.")
    if arr.dtype == object:
        vals = np.empty(arr.size, dtype=np.float64)
        is_null = np.zeros(arr.size, dtype=bool)
        for i, item in enumerate(arr.tolist()):
            if item is None:
                vals[i] = np.nan
                is_null[i] = True
            else:
                fval = float(item)
                vals[i] = fval
                if not np.isfinite(fval):
                    is_null[i] = True
        return vals, is_null

    vals = np.asarray(arr, dtype=np.float64)
    return vals, ~np.isfinite(vals)


def _extract_1d_bitflags(values: Iterable[Any] | np.ndarray) -> np.ndarray:
    if hasattr(values, "to_pylist"):
        raw_list = values.to_pylist()
        return np.array([0 if v is None else int(v) for v in raw_list], dtype=np.int64)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"Se esperaba vector 1D de banderas, recibido shape={arr.shape}.")
    if arr.dtype == object or np.issubdtype(arr.dtype, np.floating):
        out = np.zeros(arr.size, dtype=np.int64)
        for i, item in enumerate(arr.tolist()):
            if item is not None and not (isinstance(item, float) and not np.isfinite(item)):
                out[i] = int(item)
        return out
    return np.asarray(arr, dtype=np.int64)


def map_dr4_rejected_by_photometry(
    g_n_obs: np.ndarray | Sequence[Any],
    g_obs_time: np.ndarray | Sequence[Any],
    g_flux_error: np.ndarray | Sequence[Any],
    transit_acq_flags: np.ndarray | Sequence[Any],
    transit_proc_flags: np.ndarray | Sequence[Any],
    rule: PhotometryRejectionRule,
) -> np.ndarray:
    """Mapea columnas de calidad de epoca DR4 a `rejected_by_photometry` `(N_ep,)` SIN flujos.

    Nunca acepta `VariEpochFlags` ni flujos `g_flux`.
    """
    if not isinstance(rule, PhotometryRejectionRule):
        raise TypeError("rule debe ser instancia de PhotometryRejectionRule.")

    n_obs_f, n_obs_null = _extract_1d_numeric_and_null_mask(g_n_obs)
    t_f, t_null = _extract_1d_numeric_and_null_mask(g_obs_time)
    sig_f, sig_null = _extract_1d_numeric_and_null_mask(g_flux_error)
    acq_i = _extract_1d_bitflags(transit_acq_flags)
    proc_i = _extract_1d_bitflags(transit_proc_flags)

    n_ep = n_obs_f.size
    if (
        t_f.size != n_ep
        or sig_f.size != n_ep
        or acq_i.size != n_ep
        or proc_i.size != n_ep
    ):
        raise ValueError(
            "g_n_obs, g_obs_time, g_flux_error, transit_acq_flags y transit_proc_flags "
            "deben tener la misma longitud (N_ep,)."
        )

    rejected = np.zeros(n_ep, dtype=bool)
    if rule.require_g_n_obs_gt_zero:
        rejected |= n_obs_null | (n_obs_f <= 0.0)
    if rule.require_finite_time_and_positive_sigma:
        rejected |= t_null | sig_null | (sig_f <= 0.0)

    proc_eval = proc_i
    acq_eval = acq_i
    if rule.high_bits_15_31_policy == "unsigned_32bit_mask":
        proc_eval = proc_i & _UNSIGNED_32BIT_MASK_I64
        acq_eval = acq_i & _UNSIGNED_32BIT_MASK_I64
    elif rule.high_bits_15_31_policy == "hard_invalid":
        rejected |= (proc_i < 0) | ((proc_i & _HIGH_BITS_15_31_MASK_I64) != 0)

    if rule.reject_transit_proc_bitmask != 0:
        rejected |= (proc_eval & int(rule.reject_transit_proc_bitmask)) != 0
    if rule.reject_transit_acq_bitmask != 0:
        rejected |= (acq_eval & int(rule.reject_transit_acq_bitmask)) != 0

    return rejected
