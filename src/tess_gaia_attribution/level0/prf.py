"""Protocolo PRFModel y PRF gaussiana analitica integrada por pixel (Seccion 3.2).

ADVERTENCIA: `AnalyticGaussianPRF` existe exclusivamente para pruebas unitarias
sinteticas y validacion matematica de invariantes de C1. Nunca debe sustituir a la
PRF empirica oficial de TESS `(sector, camara, CCD)` sobre datos reales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol, runtime_checkable
import numpy as np
from scipy.special import ndtr


@runtime_checkable
class PRFModel(Protocol):
    """Protocolo de modelo de Pixel Response Function (PRF) normalizada en `Omega_tot`."""

    def evaluate(
        self,
        r_k: np.ndarray,
        pixel_coords: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evalua la PRF y su jacobiano respecto de la posicion estelar `r_k`.

        Parameters
        ----------
        r_k : np.ndarray, shape (2,)
            Coordenadas sub-pixel continuas `(x_k, y_k)` de la estrella [`px`].
        pixel_coords : np.ndarray, shape (N_pix, 2)
            Coordenadas de los centros de pixel `(u_p, v_p) in Omega` [`px`].

        Returns
        -------
        p_k : np.ndarray, shape (N_pix,)
            Fraccion de flujo por pixel normalizada a suma unitaria sobre `Omega_tot`
            (sin renormalizar dentro del recorte finito `Omega`) [adimensional].
        j_k : np.ndarray, shape (N_pix, 2)
            Jacobiano `[dp_k/dx_k, dp_k/dy_k]` [`px^-1`].
        """
        ...


@dataclass(frozen=True)
class AnalyticGaussianPRF:
    """PRF gaussiana 2D integrada exactamente por pixel para PRUEBAS SINTETICAS.

    Integra la densidad gaussiana continua sobre el dominio `[u_p - 1/2, u_p + 1/2] x
    [v_p - 1/2, v_p + 1/2]` de cada pixel `(u_p, v_p)`. Como la teselacion entera `Z^2`
    cubre `R^2` sin solapamientos, `sum_{(u,v) in Omega_tot} p_k(u, v) == 1` exactamente
    para cualquier fase sub-pixel `(x_k, y_k)`, sin renormalizar en recortes finitos.

    Attributes
    ----------
    sigma_px : float
        Dispersion gaussiana en eje x (e isotropa si `sigma_y_px` es `None`) [`px`].
    sigma_y_px : float | None
        Dispersion gaussiana opcional en eje y [`px`].
    is_synthetic : bool
        Marcador de instancia que identifica explicitamente este modelo como sintetico.
    """

    is_synthetic_only: ClassVar[bool] = True

    sigma_px: float = 0.75
    sigma_y_px: float | None = None
    is_synthetic: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.sigma_px) or self.sigma_px <= 0.0:
            raise ValueError("AnalyticGaussianPRF.sigma_px debe ser finito y > 0.")
        if self.sigma_y_px is not None and (
            not np.isfinite(self.sigma_y_px) or self.sigma_y_px <= 0.0
        ):
            raise ValueError("AnalyticGaussianPRF.sigma_y_px debe ser finito y > 0.")
        if not self.is_synthetic:
            raise ValueError(
                "AnalyticGaussianPRF es exclusivamente para pruebas sinteticas "
                "(is_synthetic debe permanecer True)."
            )

    def evaluate(
        self,
        r_k: np.ndarray,
        pixel_coords: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evalua `p_k` [adimensional] y el jacobiano analitico exacto `J_k` [`px^-1`]."""
        r = np.asarray(r_k, dtype=np.float64)
        coords = np.asarray(pixel_coords, dtype=np.float64)

        if r.shape != (2,) or not np.all(np.isfinite(r)):
            raise ValueError("r_k debe ser un vector finito de forma (2,).")
        if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
            raise ValueError("pixel_coords debe tener forma (N_pix, 2) con N_pix >= 1.")
        if not np.all(np.isfinite(coords)):
            raise ValueError("pixel_coords contiene valores no finitos.")

        sx = float(self.sigma_px)
        sy = float(self.sigma_px if self.sigma_y_px is None else self.sigma_y_px)

        du = coords[:, 0] - r[0]
        dv = coords[:, 1] - r[1]

        zu_plus = (du + 0.5) / sx
        zu_minus = (du - 0.5) / sx
        zv_plus = (dv + 0.5) / sy
        zv_minus = (dv - 0.5) / sy

        ix = ndtr(zu_plus) - ndtr(zu_minus)
        iy = ndtr(zv_plus) - ndtr(zv_minus)
        p_k = ix * iy

        inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
        # d/dx_k [Phi((u_p - x_k + 1/2)/sx) - Phi((u_p - x_k - 1/2)/sx)]
        # = (1/sx) * [phi(zu_minus) - phi(zu_plus)]
        dix_dx = (inv_sqrt_2pi / sx) * (
            np.exp(-0.5 * (zu_minus * zu_minus)) - np.exp(-0.5 * (zu_plus * zu_plus))
        )
        diy_dy = (inv_sqrt_2pi / sy) * (
            np.exp(-0.5 * (zv_minus * zv_minus)) - np.exp(-0.5 * (zv_plus * zv_plus))
        )

        j_k = np.column_stack((dix_dx * iy, ix * diy_dy))
        return p_k, j_k

    def evaluate_batch(
        self,
        r_batch: np.ndarray,
        pixel_coords: np.ndarray,
        *,
        need_jacobian: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluacion vectorizada de `p_k` `(M, N_pix)` y `J_k` `(M, N_pix, 2)` sobre `M` posiciones."""
        rb = np.asarray(r_batch, dtype=np.float64)
        coords = np.asarray(pixel_coords, dtype=np.float64)
        if rb.ndim != 2 or rb.shape[1] != 2 or rb.shape[0] == 0 or not np.all(np.isfinite(rb)):
            raise ValueError("r_batch debe ser una matriz finita de forma (M, 2) con M >= 1.")
        if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
            raise ValueError("pixel_coords debe tener forma (N_pix, 2) con N_pix >= 1.")

        sx = float(self.sigma_px)
        sy = float(self.sigma_px if self.sigma_y_px is None else self.sigma_y_px)

        du = coords[None, :, 0] - rb[:, None, 0]  # (M, N_pix)
        dv = coords[None, :, 1] - rb[:, None, 1]  # (M, N_pix)

        zu_plus = (du + 0.5) / sx
        zu_minus = (du - 0.5) / sx
        zv_plus = (dv + 0.5) / sy
        zv_minus = (dv - 0.5) / sy

        ix = ndtr(zu_plus) - ndtr(zu_minus)
        iy = ndtr(zv_plus) - ndtr(zv_minus)
        p_batch = ix * iy

        if not need_jacobian:
            return p_batch, None

        inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
        dix_dx = (inv_sqrt_2pi / sx) * (
            np.exp(-0.5 * (zu_minus * zu_minus)) - np.exp(-0.5 * (zu_plus * zu_plus))
        )
        diy_dy = (inv_sqrt_2pi / sy) * (
            np.exp(-0.5 * (zv_minus * zv_minus)) - np.exp(-0.5 * (zv_plus * zv_plus))
        )
        j_batch = np.stack((dix_dx * iy, ix * diy_dy), axis=-1)
        return p_batch, j_batch
