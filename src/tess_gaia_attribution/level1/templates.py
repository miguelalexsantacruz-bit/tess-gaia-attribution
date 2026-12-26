"""Plantillas temporales de eclipse normalizadas a [0, 1] para Nivel 1 (Seccion 4.2).

- `m < 0.5`: perfil trapezoidal en `[0, 1]` con `D_eff = max(D_min, D_TESS - 0.5*t_exp)`
  y rampa `tau = max(0.15*D_eff, 0.5*t_exp)`.
- `m >= 0.5`: plantilla empirica plegada de TESS normalizada a `[0, 1]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class EclipseTemplate(Protocol):
    """Protocolo de plantilla temporal de eclipse normalizada en `[0, 1]`."""

    @property
    def d_eff_d(self) -> float: ...

    def evaluate(
        self,
        t_btjd: np.ndarray,
        t_mid_btjd: float | np.ndarray,
        period_d: float | np.ndarray,
    ) -> np.ndarray:
        """Evalua `s(t; T_mid, P) in [0, 1]`.

        Si `t_mid_btjd` y `period_d` son escalares, devuelve `(N_ep,)`.
        Si son vectores 1D de longitud `N_grid`, devuelve `(N_grid, N_ep)`.
        """
        ...


def compute_effective_trapezoid_params(
    d_tess_d: float,
    t_exp_d: float = 0.0,
    d_min_d: float = 5.0 / 1440.0,
) -> tuple[float, float]:
    """Calcula `D_eff = max(D_min, D_TESS - 0.5*t_exp)` y `tau = max(0.15*D_eff, 0.5*t_exp)` [`d`]."""
    if not np.isfinite(d_tess_d) or d_tess_d <= 0.0:
        raise ValueError("d_tess_d debe ser finito y > 0.")
    if not np.isfinite(t_exp_d) or t_exp_d < 0.0:
        raise ValueError("t_exp_d debe ser finito y >= 0.")
    if not np.isfinite(d_min_d) or d_min_d <= 0.0:
        raise ValueError("d_min_d debe ser finito y > 0.")

    d_eff = float(max(d_min_d, d_tess_d - 0.5 * t_exp_d))
    tau = float(max(0.15 * d_eff, 0.5 * t_exp_d))
    return d_eff, tau


@dataclass(frozen=True)
class TrapezoidalTemplate:
    """Plantilla trapezoidal simetrica en `[0, 1]` para sistemas separados (`m < 0.5`, Ec. 4.2).

    Garantiza soporte compacto estricto: `s(t) == 0.0` siempre que `|Delta t| >= D_eff / 2`.
    """

    d_eff_d: float
    tau_d: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.d_eff_d) or self.d_eff_d <= 0.0:
            raise ValueError("TrapezoidalTemplate.d_eff_d debe ser finito y > 0.")
        if not np.isfinite(self.tau_d) or self.tau_d <= 0.0:
            raise ValueError("TrapezoidalTemplate.tau_d debe ser finito y > 0.")

    def evaluate(
        self,
        t_btjd: np.ndarray,
        t_mid_btjd: float | np.ndarray,
        period_d: float | np.ndarray,
    ) -> np.ndarray:
        t_arr = np.asarray(t_btjd, dtype=np.float64)
        scalar_eph = np.ndim(t_mid_btjd) == 0 and np.ndim(period_d) == 0

        tm = np.atleast_1d(np.asarray(t_mid_btjd, dtype=np.float64))
        per = np.atleast_1d(np.asarray(period_d, dtype=np.float64))
        if tm.shape != per.shape or tm.ndim != 1:
            raise ValueError("t_mid_btjd y period_d deben ser escalares o vectores 1D iguales.")
        if np.any(per <= 0.0):
            raise ValueError("period_d debe ser > 0.")

        # (N_grid, N_ep)
        half_p = 0.5 * per[:, None]
        dt = np.mod(t_arr[None, :] - tm[:, None] + half_p, per[:, None]) - half_p
        u = np.abs(dt)

        half_d = 0.5 * self.d_eff_d
        tau_eff = min(self.tau_d, half_d)
        half_flat = max(0.0, half_d - tau_eff)

        out = np.zeros_like(u)
        in_flat = u <= half_flat
        out[in_flat] = 1.0
        if tau_eff > 0.0:
            in_ramp = (u > half_flat) & (u < half_d)
            out[in_ramp] = (half_d - u[in_ramp]) / tau_eff

        return out[0] if scalar_eph else out


@dataclass(frozen=True)
class EmpiricalFoldedTemplate:
    """Plantilla empirica plegada en fase `[0, 1)` y normalizada a `[0, 1]` (`m >= 0.5`, Ec. 4.2).

    Convencion de fase: `phase == 0.0` corresponde al minimo de flujo (centro del eclipse, `s = 1`).
    """

    phase_knots: np.ndarray
    profile_knots: np.ndarray
    d_eff_d: float

    def __post_init__(self) -> None:
        ph = np.asarray(self.phase_knots, dtype=np.float64)
        pr = np.asarray(self.profile_knots, dtype=np.float64)
        if ph.ndim != 1 or ph.size < 3 or pr.shape != ph.shape:
            raise ValueError("phase_knots y profile_knots deben ser vectores 1D con >= 3 nodos.")
        if not (np.all(np.isfinite(ph)) and np.all(np.isfinite(pr))):
            raise ValueError("Los nodos de EmpiricalFoldedTemplate deben ser finitos.")
        if np.any(np.diff(ph) <= 0.0) or ph[0] < 0.0 or ph[-1] > 1.0:
            raise ValueError("phase_knots debe ser estrictamente creciente en [0, 1].")
        if np.any(pr < -1e-12) or np.any(pr > 1.0 + 1e-12):
            raise ValueError("profile_knots debe estar normalizado en [0, 1].")
        if not np.isfinite(self.d_eff_d) or self.d_eff_d <= 0.0:
            raise ValueError("d_eff_d debe ser finito y > 0.")

        object.__setattr__(self, "phase_knots", ph)
        object.__setattr__(self, "profile_knots", np.clip(pr, 0.0, 1.0))

    @classmethod
    def from_folded_flux(
        cls,
        folded_phase: np.ndarray,
        folded_flux: np.ndarray,
        d_eff_d: float,
    ) -> EmpiricalFoldedTemplate:
        """Construye y normaliza `s = (F_max - F) / (F_max - F_min) in [0, 1]` con cierre periodico."""
        ph = np.mod(np.asarray(folded_phase, dtype=np.float64), 1.0)
        fl = np.asarray(folded_flux, dtype=np.float64)
        if ph.ndim != 1 or ph.size < 3 or fl.shape != ph.shape:
            raise ValueError("folded_phase y folded_flux deben ser vectores 1D con >= 3 puntos.")
        if not (np.all(np.isfinite(ph)) and np.all(np.isfinite(fl))):
            raise ValueError("folded_phase y folded_flux deben ser finitos.")

        order = np.argsort(ph)
        ph_sorted = ph[order]
        fl_sorted = fl[order]

        # Consolidar posibles fases duplicadas
        uniq_ph, inv_idx = np.unique(ph_sorted, return_inverse=True)
        if uniq_ph.size < 3:
            raise ValueError("Se requieren al menos 3 fases distintas para la plantilla empirica.")
        sum_fl = np.bincount(inv_idx, weights=fl_sorted)
        cnt_fl = np.bincount(inv_idx)
        uniq_fl = sum_fl / cnt_fl

        f_min = float(np.min(uniq_fl))
        f_max = float(np.max(uniq_fl))
        if f_max <= f_min:
            raise ValueError("folded_flux es constante; no puede normalizarse a [0, 1].")

        s_norm = (f_max - uniq_fl) / (f_max - f_min)

        # Cerrar periodicamente en 0.0 y 1.0 para interpolacion continua en la frontera
        if uniq_ph[0] > 0.0 or uniq_ph[-1] < 1.0:
            span_wrap = (1.0 - uniq_ph[-1]) + uniq_ph[0]
            w0 = (1.0 - uniq_ph[-1]) / span_wrap if span_wrap > 0.0 else 0.5
            s_boundary = (1.0 - w0) * s_norm[-1] + w0 * s_norm[0]
            if uniq_ph[0] > 0.0:
                uniq_ph = np.concatenate(([0.0], uniq_ph))
                s_norm = np.concatenate(([s_boundary], s_norm))
            if uniq_ph[-1] < 1.0:
                uniq_ph = np.concatenate((uniq_ph, [1.0]))
                s_norm = np.concatenate((s_norm, [s_boundary]))

        return cls(phase_knots=uniq_ph, profile_knots=s_norm, d_eff_d=d_eff_d)

    @classmethod
    def from_normalized_profile(
        cls,
        folded_phase: np.ndarray,
        folded_profile: np.ndarray,
        d_eff_d: float,
    ) -> EmpiricalFoldedTemplate:
        """Construye plantilla desde perfil de eclipse `s(phase)` (`s=1` en minimo, `s=0` fuera)."""
        ph = np.mod(np.asarray(folded_phase, dtype=np.float64), 1.0)
        pr = np.asarray(folded_profile, dtype=np.float64)
        if ph.ndim != 1 or ph.size < 3 or pr.shape != ph.shape:
            raise ValueError("folded_phase y folded_profile deben ser vectores 1D con >= 3 puntos.")
        if not (np.all(np.isfinite(ph)) and np.all(np.isfinite(pr))):
            raise ValueError("folded_phase y folded_profile deben ser finitos.")

        order = np.argsort(ph)
        uniq_ph, inv_idx = np.unique(ph[order], return_inverse=True)
        if uniq_ph.size < 3:
            raise ValueError("Se requieren al menos 3 fases distintas para la plantilla empirica.")
        uniq_pr = np.bincount(inv_idx, weights=pr[order]) / np.bincount(inv_idx)

        p_min = float(np.min(uniq_pr))
        p_max = float(np.max(uniq_pr))
        if p_max <= p_min:
            raise ValueError("folded_profile es constante; no puede normalizarse a [0, 1].")
        s_norm = (uniq_pr - p_min) / (p_max - p_min)

        if uniq_ph[0] > 0.0 or uniq_ph[-1] < 1.0:
            span_wrap = (1.0 - uniq_ph[-1]) + uniq_ph[0]
            w0 = (1.0 - uniq_ph[-1]) / span_wrap if span_wrap > 0.0 else 0.5
            s_boundary = (1.0 - w0) * s_norm[-1] + w0 * s_norm[0]
            if uniq_ph[0] > 0.0:
                uniq_ph = np.concatenate(([0.0], uniq_ph))
                s_norm = np.concatenate(([s_boundary], s_norm))
            if uniq_ph[-1] < 1.0:
                uniq_ph = np.concatenate((uniq_ph, [1.0]))
                s_norm = np.concatenate((s_norm, [s_boundary]))

        return cls(phase_knots=uniq_ph, profile_knots=s_norm, d_eff_d=d_eff_d)

    def evaluate(
        self,
        t_btjd: np.ndarray,
        t_mid_btjd: float | np.ndarray,
        period_d: float | np.ndarray,
    ) -> np.ndarray:
        t_arr = np.asarray(t_btjd, dtype=np.float64)
        scalar_eph = np.ndim(t_mid_btjd) == 0 and np.ndim(period_d) == 0
        tm = np.atleast_1d(np.asarray(t_mid_btjd, dtype=np.float64))
        per = np.atleast_1d(np.asarray(period_d, dtype=np.float64))
        if tm.shape != per.shape or tm.ndim != 1:
            raise ValueError("t_mid_btjd y period_d deben ser escalares o vectores 1D iguales.")
        if np.any(per <= 0.0):
            raise ValueError("period_d debe ser > 0.")

        phases = np.mod((t_arr[None, :] - tm[:, None]) / per[:, None], 1.0)
        vals = np.interp(phases.ravel(), self.phase_knots, self.profile_knots).reshape(
            phases.shape
        )
        return vals[0] if scalar_eph else vals


def build_eclipse_template(
    morphology_m: float,
    d_tess_d: float,
    *,
    t_exp_d: float = 0.0,
    d_min_d: float = 5.0 / 1440.0,
    folded_phase: np.ndarray | None = None,
    folded_flux: np.ndarray | None = None,
    folded_profile: np.ndarray | None = None,
) -> EclipseTemplate:
    """Construye la plantilla temporal de Nivel 1 segun el parametro morfologico `m` (Ec. 4.2)."""
    if not np.isfinite(morphology_m) or morphology_m < 0.0:
        raise ValueError("morphology_m debe ser finito y >= 0.")

    d_eff, tau = compute_effective_trapezoid_params(
        d_tess_d=d_tess_d,
        t_exp_d=t_exp_d,
        d_min_d=d_min_d,
    )
    if morphology_m < 0.5:
        return TrapezoidalTemplate(d_eff_d=d_eff, tau_d=tau)

    if folded_phase is not None and folded_profile is not None:
        return EmpiricalFoldedTemplate.from_normalized_profile(
            folded_phase=folded_phase,
            folded_profile=folded_profile,
            d_eff_d=d_eff,
        )
    if folded_phase is None or folded_flux is None:
        raise ValueError(
            "Para morphology_m >= 0.5 debe proveerse folded_phase junto con folded_profile o folded_flux."
        )
    return EmpiricalFoldedTemplate.from_folded_flux(
        folded_phase=folded_phase,
        folded_flux=folded_flux,
        d_eff_d=d_eff,
    )
