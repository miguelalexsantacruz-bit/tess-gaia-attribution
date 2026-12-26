"""Verosimilitud en flujo bruto y factor de Bayes `BF_{1,k}(alpha_k)` de Nivel 1 (Secciones 4.2-4.3).

Reglas criticas (Decision 004 y Caso borde A de Seccion 6.2):
1. Prohibido estimar `sigma_{jit,k}` por MAD/IQR sobre la serie completa:
   `sigma_{jit,k}^2 = sigma_{jit,inst}^2 + sigma_{jit,astro}^2` con `sigma_{jit,astro} ~ N_+(0, sigma_act^2)`,
   marginalizado conservando `-(1/2) sum_i ln v_{k,i}`.
2. `L_{1,var}` y `L_{1,const}` comparten EXACTAMENTE los mismos nodos y pesos de cuadratura
   sobre `(f_0, sigma_{jit,astro})`, garantizando `ln BF_{1,k} == 0.0` (`|ln BF| < 1e-12`)
   cuando `s(t) == 0` en todo el soporte de la grilla (Caso borde A).
3. Neutralizacion estricta (`ln_bf = 0.0`) si `unresolved_gaia_pair`, `scan_angle_contaminated`
   o `gaia_phase_lost`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, ndtr

from ..config import C1Constants, Level1NoiseParams
from ..types import (
    EphemerisGrid,
    GaiaEpochSeries,
    Level1BFResult,
    ScanMaskResult,
    StarFluxBounds,
)
from .depth_prior import build_depth_prior, depth_prior_quadrature
from .templates import EclipseTemplate
from .time_scale import resolve_series_btjd

_LOG_2PI: float = float(np.log(2.0 * np.pi))
_GL_5_X, _GL_5_W = leggauss(5)


def _build_half_normal_quadrature(
    sigma_act: float,
    n_nodes: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Nodos `sigma_{jit,astro}` y pesos `w` (`sum == 1`) para `N_+(0, sigma_act^2)`."""
    if not np.isfinite(sigma_act) or sigma_act < 0.0:
        raise ValueError("sigma_act debe ser finito y >= 0.")
    if sigma_act == 0.0:
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)

    xi, wi = leggauss(n_nodes)
    # Integrar z in [0, 5.5] con densidad sqrt(2/pi) * exp(-z^2 / 2)
    z_max = 5.5
    z_nodes = 0.5 * z_max * (xi + 1.0)
    raw_w = wi * np.exp(-0.5 * (z_nodes * z_nodes))
    weights = raw_w / float(np.sum(raw_w))
    return sigma_act * z_nodes, weights


def _build_shared_f0_quadrature(
    flux_clean: np.ndarray,
    sigma_clean: np.ndarray,
    sigma_jit_inst: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construye nodos y pesos compartidos en `f_0 > 0` bajo prior log-uniforme `p(f_0) propto 1/f_0`.

    Nota: Solo usa `sigma_clean` y `sigma_jit_inst` para fijar la resolucion fina de malla
    (jamás estima jitter a partir de MAD/IQR de los flujos). Los mismos nodos y pesos se
    utilizan en `L_{1,var}` y `L_{1,const}`.
    """
    pos_flux = flux_clean[flux_clean > 0.0]
    if pos_flux.size == 0:
        f_scale = max(1.0, float(np.max(sigma_clean)))
        f_min = 0.1 * f_scale
        f_max = 10.0 * f_scale
        f_anchors = [f_scale]
    else:
        f_med = float(np.median(pos_flux))
        f_q85 = float(np.quantile(pos_flux, 0.85))
        var_inst = (sigma_clean ** 2) + ((f_med * sigma_jit_inst) ** 2)
        w_inst = 1.0 / np.maximum(var_inst, 1e-30)
        f_wmean = float(max(1e-12, np.sum(w_inst * flux_clean) / np.sum(w_inst)))
        f_min = max(1e-12, 0.35 * float(np.min(pos_flux)))
        f_max = max(f_min * 2.0, 2.5 * float(np.max(pos_flux)))
        f_anchors = sorted({f_wmean, f_med, f_q85})

    u_min = float(np.log(f_min))
    u_max = float(np.log(f_max))
    span_u = u_max - u_min

    f_ref = f_anchors[len(f_anchors) // 2]
    var_ref = (sigma_clean ** 2) + ((f_ref * sigma_jit_inst) ** 2)
    sigma_f0_min = float((np.sum(1.0 / np.maximum(var_ref, 1e-30))) ** (-0.5))
    du = max(1e-4, min(0.15 * span_u, sigma_f0_min / max(f_ref, 1e-12)))

    raw_breaks = [u_min, u_max]
    merged_anchors: list[float] = []
    for f_a in f_anchors:
        ua = float(np.clip(np.log(max(f_a, 1e-12)), u_min, u_max))
        if not merged_anchors or abs(ua - merged_anchors[-1]) > 3.0 * du:
            merged_anchors.append(ua)
    for ua in merged_anchors:
        raw_breaks.extend([ua - 8.0 * du, ua - 2.0 * du, ua + 2.0 * du, ua + 8.0 * du])

    clipped = sorted({float(np.clip(b, u_min, u_max)) for b in raw_breaks})
    breaks = [clipped[0]]
    for b in clipped[1:]:
        if b - breaks[-1] > 1e-10 * max(1.0, span_u):
            breaks.append(b)
    if len(breaks) < 2:
        breaks = [u_min, u_max]

    u_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        u_list.append(mid + half * _GL_5_X)
        w_list.append(half * _GL_5_W)

    u_all = np.concatenate(u_list)
    w_all = np.concatenate(w_list) / span_u
    return np.exp(u_all), w_all


def _epoch_mixture_logpdf(
    flux: np.ndarray,
    mu: np.ndarray,
    var_in: np.ndarray,
    f0: np.ndarray,
    p_out: float,
    sigma_out: float,
) -> np.ndarray:
    """Evalua `ln [(1 - p_out) N(f; mu, v) + p_out N(f; f0, (f0*sigma_out)^2)]` conservando `ln v`."""
    res_in = flux - mu
    ll_in = -0.5 * ((res_in * res_in) / var_in + np.log(var_in) + _LOG_2PI)
    if p_out <= 0.0:
        return ll_in

    var_out = np.maximum((f0 * sigma_out) ** 2, 1e-30)
    res_out = flux - f0
    ll_out = -0.5 * ((res_out * res_out) / var_out + np.log(var_out) + _LOG_2PI)
    return np.logaddexp(np.log(1.0 - p_out) + ll_in, np.log(p_out) + ll_out)


@dataclass(frozen=True)
class Level1PrecomputedCurve:
    """ Perfil precalculado `ln L_{1,var}(delta_G)` y `ln L_{1,const}` independiente de `alpha_k`.

    Permite evaluar `BF_{1,k}(alpha_k)` para decenas de nodos `alpha_k` durante la fusion
    acoplada (Seccion 5.1) e inspeccionar la CDF predictiva PIT (Seccion 5.2) sin recalcular
    la integral 3D sobre `(f_0, sigma_{jit,astro}, phi)`.
    """

    ln_l1_const: float
    delta_knots: np.ndarray  # (N_d,), incluye 0.0 en el primer nodo
    ln_l1_by_delta: np.ndarray  # (N_d,), con ln_l1_by_delta[0] == ln_l1_const exactamente
    neutralized: bool
    neutralization_reason: str | None
    unresolved_gaia_pair: bool
    scan_angle_contaminated: bool
    gaia_phase_lost: bool
    flux_clean: np.ndarray
    sigma_clean: np.ndarray
    t_clean_btjd: np.ndarray

    def evaluate_for_alpha(
        self,
        alpha_k: float,
        star_bounds: StarFluxBounds,
        *,
        delta_min: float = 1e-4,
        constants: C1Constants = C1Constants(),
    ) -> Level1BFResult:
        """Evalua `Level1BFResult` integrando `exp(ln_l1(delta))` contra `p(delta_G | H_k, alpha_k)`."""
        if self.neutralized:
            return Level1BFResult(
                ln_bf=0.0,
                ln_l1_var=self.ln_l1_const,
                ln_l1_const=self.ln_l1_const,
                alpha_e_s=float(alpha_k),
                neutralized=True,
                neutralization_reason=self.neutralization_reason,
                unresolved_gaia_pair=self.unresolved_gaia_pair,
                scan_angle_contaminated=self.scan_angle_contaminated,
                gaia_phase_lost=self.gaia_phase_lost,
                excluded_by_depth_prior=False,
            )

        prior = build_depth_prior(
            alpha_k=alpha_k,
            star_bounds=star_bounds,
            delta_min=delta_min,
            constants=constants,
        )
        if not prior.is_valid:
            return Level1BFResult(
                ln_bf=-np.inf,
                ln_l1_var=-np.inf,
                ln_l1_const=self.ln_l1_const,
                alpha_e_s=float(alpha_k),
                neutralized=False,
                neutralization_reason=None,
                unresolved_gaia_pair=False,
                scan_angle_contaminated=False,
                gaia_phase_lost=False,
                excluded_by_depth_prior=True,
            )

        # Caso borde A: si la curva es identicamente plana igual a ln_l1_const, devolver 0.0 exacto
        if np.all(self.ln_l1_by_delta == self.ln_l1_const):
            return Level1BFResult(
                ln_bf=0.0,
                ln_l1_var=self.ln_l1_const,
                ln_l1_const=self.ln_l1_const,
                alpha_e_s=float(alpha_k),
                neutralized=False,
                neutralization_reason=None,
            )

        d_nodes, d_weights = depth_prior_quadrature(prior, n_nodes=15)
        ll_interp = np.interp(d_nodes, self.delta_knots, self.ln_l1_by_delta)
        ln_l1_var = float(logsumexp(ll_interp + np.log(d_weights)))
        return Level1BFResult(
            ln_bf=float(ln_l1_var - self.ln_l1_const),
            ln_l1_var=ln_l1_var,
            ln_l1_const=self.ln_l1_const,
            alpha_e_s=float(alpha_k),
            neutralized=False,
            neutralization_reason=None,
        )


def _evaluate_marginal_ln_l1_for_depths(
    flux_clean: np.ndarray,
    sigma_clean: np.ndarray,
    t_clean_btjd: np.ndarray,
    ephemeris_grid: EphemerisGrid,
    template: EclipseTemplate,
    noise_params: Level1NoiseParams,
    delta_values: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Evalua `ln L_{1,const}` y `ln L_{1,var}(delta)` compartiendo nodos `(f_0, sigma_{jit,astro})`."""
    if not (0.0 <= noise_params.p_out < 1.0):
        raise ValueError("noise_params.p_out debe pertenecer a [0, 1).")
    if noise_params.p_out > 0.0 and noise_params.sigma_out <= 0.0:
        raise ValueError("noise_params.sigma_out debe ser > 0 cuando p_out > 0.")
    if noise_params.sigma_jit_inst < 0.0 or noise_params.sigma_act < 0.0:
        raise ValueError("sigma_jit_inst y sigma_act deben ser >= 0.")

    f0_nodes, f0_weights = _build_shared_f0_quadrature(
        flux_clean, sigma_clean, noise_params.sigma_jit_inst
    )
    jit_astro_nodes, jit_weights = _build_half_normal_quadrature(
        noise_params.sigma_act, n_nodes=7
    )

    # Producto tensorial compartido de parametros de molestia (K_nuis = N_f0 * N_jit)
    ff0, jja = np.meshgrid(f0_nodes, jit_astro_nodes, indexing="ij")
    ww_nuis = (f0_weights[:, None] * jit_weights[None, :]).ravel()
    ww_nuis = ww_nuis / float(np.sum(ww_nuis))
    log_w_nuis = np.log(ww_nuis)

    f0_vec = ff0.ravel()  # (K_nuis,)
    jit_tot_sq = (noise_params.sigma_jit_inst ** 2) + (jja.ravel() ** 2)  # (K_nuis,)

    # Varianza por nodo de molestia y epoca: (K_nuis, N_clean)
    var_kn = (sigma_clean[None, :] ** 2) + ((f0_vec[:, None] ** 2) * jit_tot_sq[:, None])
    ll_const_epoch = _epoch_mixture_logpdf(
        flux=flux_clean[None, :],
        mu=f0_vec[:, None],
        var_in=var_kn,
        f0=f0_vec[:, None],
        p_out=noise_params.p_out,
        sigma_out=noise_params.sigma_out,
    )  # (K_nuis, N_clean)

    ll_const_by_nuis = np.sum(ll_const_epoch, axis=1)  # (K_nuis,)
    ln_l1_const = float(logsumexp(ll_const_by_nuis + log_w_nuis))

    # Evaluar plantilla s(t_i; phi_g) -> (N_grid, N_clean)
    s_mat = np.atleast_2d(
        template.evaluate(
            t_clean_btjd,
            ephemeris_grid.t_mid_nodes_btjd,
            ephemeris_grid.period_nodes_d,
        )
    )
    row_has_transit = np.any(s_mat > 0.0, axis=1)

    # Caso borde A exacto: ninguna visita cae en transito en todo el soporte de efemerides
    if not np.any(row_has_transit):
        return ln_l1_const, np.full(delta_values.shape, ln_l1_const, dtype=np.float64)

    hit_rows = np.where(row_has_transit)[0]
    s_hit = s_mat[hit_rows]  # (G_hit, N_clean)
    local_g, col_e = np.nonzero(s_hit > 0.0)
    s_nz = s_hit[local_g, col_e]  # (N_nz,)
    n_nz = s_nz.size
    g_hit_count = hit_rows.size

    inc_mat_t = csr_matrix(
        (np.ones(n_nz, dtype=np.float64), (local_g, np.arange(n_nz, dtype=np.int64))),
        shape=(g_hit_count, n_nz),
    )

    w_hit = ephemeris_grid.weights[hit_rows]
    log_w_hit = np.log(w_hit)
    w_empty = float(np.sum(ephemeris_grid.weights[~row_has_transit]))

    f_nz = flux_clean[col_e]  # (N_nz,)
    var_nz_T = np.ascontiguousarray(var_kn[:, col_e].T)  # (N_nz, K_nuis)
    ll_const_nz_T = np.ascontiguousarray(ll_const_epoch[:, col_e].T)  # (N_nz, K_nuis)

    n_depths = delta_values.size
    out_ln_l1 = np.empty(n_depths, dtype=np.float64)

    for d_idx, delta_val in enumerate(delta_values):
        d_f = float(delta_val)
        if d_f <= 0.0:
            out_ln_l1[d_idx] = ln_l1_const
            continue

        # mu_nzk: (N_nz, K_nuis) contiguo en K_nuis para CSR * denso directo en C++
        mu_nzk = (1.0 - d_f * s_nz[:, None]) * f0_vec[None, :]
        ll_var_nzk = _epoch_mixture_logpdf(
            flux=f_nz[:, None],
            mu=mu_nzk,
            var_in=var_nz_T,
            f0=f0_vec[None, :],
            p_out=noise_params.p_out,
            sigma_out=noise_params.sigma_out,
        )
        diff_nzk = np.ascontiguousarray(ll_var_nzk - ll_const_nz_T)
        delta_ll_gk = inc_mat_t.dot(diff_nzk)  # (G_hit, K_nuis)
        weighted_gk = delta_ll_gk + log_w_hit[:, None]
        max_k = np.max(weighted_gk, axis=0)  # (K_nuis,)
        ll_hit_by_nuis = (
            ll_const_by_nuis
            + max_k
            + np.log(np.sum(np.exp(weighted_gk - max_k[None, :]), axis=0))
        )

        if w_empty > 0.0:
            ll_total_by_nuis = np.logaddexp(
                np.log(w_empty) + ll_const_by_nuis,
                ll_hit_by_nuis,
            )
        else:
            ll_total_by_nuis = ll_hit_by_nuis

        out_ln_l1[d_idx] = float(logsumexp(ll_total_by_nuis + log_w_nuis))

    return ln_l1_const, out_ln_l1


def precompute_level1_depth_curve(
    series: GaiaEpochSeries,
    scan_mask: ScanMaskResult,
    ephemeris_grid: EphemerisGrid,
    template: EclipseTemplate,
    noise_params: Level1NoiseParams,
    *,
    delta_min: float = 1e-4,
    n_depth_knots: int = 25,
    gaia_phase_lost_override: bool = False,
) -> Level1PrecomputedCurve:
    """Precalcula `ln L_{1,var}(delta_G)` sobre nudos en `[0, 1]` para fusion y PIT."""
    t_all = resolve_series_btjd(series)
    phase_lost = bool(ephemeris_grid.gaia_phase_lost or gaia_phase_lost_override)

    reason: str | None = None
    if scan_mask.unresolved_gaia_pair:
        reason = "unresolved_gaia_pair"
    elif scan_mask.scan_angle_contaminated:
        reason = "scan_angle_contaminated"
    elif phase_lost:
        reason = "gaia_phase_lost"

    f_clean = series.flux[scan_mask.clean_mask]
    s_clean = series.sigma_flux[scan_mask.clean_mask]
    t_clean = t_all[scan_mask.clean_mask]

    if reason is not None:
        knots = np.array([0.0, 1.0], dtype=np.float64)
        return Level1PrecomputedCurve(
            ln_l1_const=0.0,
            delta_knots=knots,
            ln_l1_by_delta=np.zeros(2, dtype=np.float64),
            neutralized=True,
            neutralization_reason=reason,
            unresolved_gaia_pair=scan_mask.unresolved_gaia_pair,
            scan_angle_contaminated=scan_mask.scan_angle_contaminated,
            gaia_phase_lost=phase_lost,
            flux_clean=f_clean,
            sigma_clean=s_clean,
            t_clean_btjd=t_clean,
        )

    geom_knots = np.geomspace(delta_min, 1.0, max(32, n_depth_knots))
    lin_knots = np.linspace(max(delta_min, 0.01), 0.99, 49)
    # Anadir anclas empiricas de caida fraccional para no perder picos estrechos a alto SNR
    pos_f = f_clean[f_clean > 0.0]
    if pos_f.size >= 3:
        f_hi = float(np.quantile(pos_f, 0.85))
        emp_drops = np.clip(1.0 - pos_f / max(f_hi, 1e-12), delta_min, 1.0)
        emp_drops = emp_drops[emp_drops > delta_min]
        extra_list = [geom_knots, lin_knots, np.array([0.0, 1.0])]
        for ed in emp_drops[:20]:
            extra_list.append(
                np.clip(ed * np.array([0.92, 0.97, 0.99, 1.0, 1.01, 1.03, 1.08]), delta_min, 1.0)
            )
        delta_knots = np.unique(np.concatenate(extra_list))
    else:
        delta_knots = np.unique(np.concatenate(([0.0], geom_knots, lin_knots, [1.0])))

    ln_const, ln_by_d = _evaluate_marginal_ln_l1_for_depths(
        flux_clean=f_clean,
        sigma_clean=s_clean,
        t_clean_btjd=t_clean,
        ephemeris_grid=ephemeris_grid,
        template=template,
        noise_params=noise_params,
        delta_values=delta_knots,
    )
    return Level1PrecomputedCurve(
        ln_l1_const=ln_const,
        delta_knots=delta_knots,
        ln_l1_by_delta=ln_by_d,
        neutralized=False,
        neutralization_reason=None,
        unresolved_gaia_pair=False,
        scan_angle_contaminated=False,
        gaia_phase_lost=False,
        flux_clean=f_clean,
        sigma_clean=s_clean,
        t_clean_btjd=t_clean,
    )


def evaluate_level1_bf(
    series: GaiaEpochSeries,
    scan_mask: ScanMaskResult,
    ephemeris_grid: EphemerisGrid,
    template: EclipseTemplate,
    alpha_k: float,
    star_bounds: StarFluxBounds,
    noise_params: Level1NoiseParams,
    *,
    delta_min: float = 1e-4,
    n_depth_nodes: int = 11,
    gaia_phase_lost_override: bool = False,
    constants: C1Constants = C1Constants(),
) -> Level1BFResult:
    """Evalua exactamente `BF_{1,k}(alpha_k) = L_{1,var}(D_{G,k} | alpha_k) / L_{1,const}(D_{G,k})`."""
    phase_lost = bool(ephemeris_grid.gaia_phase_lost or gaia_phase_lost_override)

    if scan_mask.unresolved_gaia_pair:
        return Level1BFResult(
            ln_bf=0.0,
            ln_l1_var=0.0,
            ln_l1_const=0.0,
            alpha_e_s=float(alpha_k),
            neutralized=True,
            neutralization_reason="unresolved_gaia_pair",
            unresolved_gaia_pair=True,
            scan_angle_contaminated=scan_mask.scan_angle_contaminated,
            gaia_phase_lost=phase_lost,
        )
    if scan_mask.scan_angle_contaminated:
        return Level1BFResult(
            ln_bf=0.0,
            ln_l1_var=0.0,
            ln_l1_const=0.0,
            alpha_e_s=float(alpha_k),
            neutralized=True,
            neutralization_reason="scan_angle_contaminated",
            unresolved_gaia_pair=False,
            scan_angle_contaminated=True,
            gaia_phase_lost=phase_lost,
        )
    if phase_lost:
        return Level1BFResult(
            ln_bf=0.0,
            ln_l1_var=0.0,
            ln_l1_const=0.0,
            alpha_e_s=float(alpha_k),
            neutralized=True,
            neutralization_reason="gaia_phase_lost",
            unresolved_gaia_pair=False,
            scan_angle_contaminated=False,
            gaia_phase_lost=True,
        )

    prior = build_depth_prior(
        alpha_k=alpha_k,
        star_bounds=star_bounds,
        delta_min=delta_min,
        constants=constants,
    )
    if not prior.is_valid:
        t_all = resolve_series_btjd(series)
        f_clean = series.flux[scan_mask.clean_mask]
        s_clean = series.sigma_flux[scan_mask.clean_mask]
        t_clean = t_all[scan_mask.clean_mask]
        ln_const, _ = _evaluate_marginal_ln_l1_for_depths(
            flux_clean=f_clean,
            sigma_clean=s_clean,
            t_clean_btjd=t_clean,
            ephemeris_grid=ephemeris_grid,
            template=template,
            noise_params=noise_params,
            delta_values=np.array([0.0], dtype=np.float64),
        )
        return Level1BFResult(
            ln_bf=-np.inf,
            ln_l1_var=-np.inf,
            ln_l1_const=ln_const,
            alpha_e_s=float(alpha_k),
            neutralized=False,
            neutralization_reason=None,
            excluded_by_depth_prior=True,
        )

    t_all = resolve_series_btjd(series)
    f_clean = series.flux[scan_mask.clean_mask]
    s_clean = series.sigma_flux[scan_mask.clean_mask]
    t_clean = t_all[scan_mask.clean_mask]

    # Integrar sobre p(delta_G | H_k, alpha_k) refinando localmente alrededor del pico de L1(delta)
    if prior.delta_high <= prior.delta_low * (1.0 + 1e-13):
        d_nodes, d_weights = depth_prior_quadrature(prior, n_nodes=1)
        ln_const, ln_by_d = _evaluate_marginal_ln_l1_for_depths(
            flux_clean=f_clean,
            sigma_clean=s_clean,
            t_clean_btjd=t_clean,
            ephemeris_grid=ephemeris_grid,
            template=template,
            noise_params=noise_params,
            delta_values=d_nodes,
        )
    else:
        # Sondeo inicial + cuadratura compuesta de Gauss-Legendre centrada en el pico empirico
        u_low = float(np.log(prior.delta_low))
        u_high = float(np.log(prior.delta_high))
        probe_u = np.linspace(u_low, u_high, 25)
        pos_f = f_clean[f_clean > 0.0]
        if pos_f.size >= 3:
            f_hi = float(np.quantile(pos_f, 0.85))
            emp_d = np.clip(1.0 - pos_f / max(f_hi, 1e-12), prior.delta_low, prior.delta_high)
            emp_u = np.log(emp_d[(emp_d > prior.delta_low) & (emp_d < prior.delta_high)])
            if emp_u.size > 0:
                probe_u = np.unique(np.concatenate((probe_u, emp_u[:16])))

        ln_const, probe_ll = _evaluate_marginal_ln_l1_for_depths(
            flux_clean=f_clean,
            sigma_clean=s_clean,
            t_clean_btjd=t_clean,
            ephemeris_grid=ephemeris_grid,
            template=template,
            noise_params=noise_params,
            delta_values=np.exp(probe_u),
        )
        if np.all(probe_ll == ln_const):
            return Level1BFResult(
                ln_bf=0.0,
                ln_l1_var=ln_const,
                ln_l1_const=ln_const,
                alpha_e_s=float(alpha_k),
                neutralized=False,
                neutralization_reason=None,
            )

        u_peak = float(probe_u[int(np.argmax(probe_ll))])
        span_u = u_high - u_low
        du_fine = max(2e-3, min(0.15 * span_u, 0.03))
        raw_b = sorted(
            {
                u_low,
                float(np.clip(u_peak - 5.0 * du_fine, u_low, u_high)),
                float(np.clip(u_peak - du_fine, u_low, u_high)),
                float(np.clip(u_peak + du_fine, u_low, u_high)),
                float(np.clip(u_peak + 5.0 * du_fine, u_low, u_high)),
                u_high,
            }
        )
        breaks = [raw_b[0]]
        for b_val in raw_b[1:]:
            if b_val - breaks[-1] > 1e-10 * max(1.0, span_u):
                breaks.append(b_val)
        if len(breaks) < 2:
            breaks = [u_low, u_high]

        xi, wi = leggauss(max(7, n_depth_nodes))
        u_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        for a_u, b_u in zip(breaks[:-1], breaks[1:]):
            half = 0.5 * (b_u - a_u)
            mid = 0.5 * (a_u + b_u)
            u_parts.append(mid + half * xi)
            w_parts.append(half * wi)
        u_quad = np.concatenate(u_parts)
        du_weights = np.concatenate(w_parts)
        d_nodes = np.exp(u_quad)

        if prior.kind == "log_uniform":
            raw_dw = du_weights
        else:
            assert prior.mu_ln_delta is not None and prior.sigma_ln_delta is not None
            z_u = (u_quad - prior.mu_ln_delta) / prior.sigma_ln_delta
            raw_dw = du_weights * np.exp(-0.5 * (z_u * z_u))
        d_weights = raw_dw / float(np.sum(raw_dw))

        _, ln_by_d = _evaluate_marginal_ln_l1_for_depths(
            flux_clean=f_clean,
            sigma_clean=s_clean,
            t_clean_btjd=t_clean,
            ephemeris_grid=ephemeris_grid,
            template=template,
            noise_params=noise_params,
            delta_values=d_nodes,
        )
    if np.all(ln_by_d == ln_const):
        return Level1BFResult(
            ln_bf=0.0,
            ln_l1_var=ln_const,
            ln_l1_const=ln_const,
            alpha_e_s=float(alpha_k),
            neutralized=False,
            neutralization_reason=None,
        )

    ln_var = float(logsumexp(ln_by_d + np.log(d_weights)))
    return Level1BFResult(
        ln_bf=float(ln_var - ln_const),
        ln_l1_var=ln_var,
        ln_l1_const=ln_const,
        alpha_e_s=float(alpha_k),
        neutralized=False,
        neutralization_reason=None,
    )


def compute_level1_loo_pit(
    series: GaiaEpochSeries,
    scan_mask: ScanMaskResult,
    ephemeris_grid: EphemerisGrid,
    template: EclipseTemplate,
    alpha_hat: float,
    star_bounds: StarFluxBounds,
    noise_params: Level1NoiseParams,
    *,
    delta_min: float = 1e-4,
    grid_chunk_size: int = 64,
    constants: C1Constants = C1Constants(),
) -> np.ndarray:
    """Calcula los valores PIT predictivos leave-one-out `u_i = F_pred(f_i | D_{G,-i}, H_k)` (Ec. 5.2).

    Implementa marginalizacion exacta en 2 pasadas por bloques sobre la grilla completa de
    efemerides (`grid_chunk_size`, por defecto 64 nodos `g`), sin truncar modos ni construir
    un tensor 4D gigante en memoria:
    - Pasada 1: acumula `log_z_loo[i]` por epoca `i` con `np.logaddexp`.
    - Pasada 2: acumula `u_pit[i] = sum_q exp(log_post_q - ll_{q,i} - log_z_loo[i]) * cdf_{q,i}`.
    """
    if scan_mask.n_clean == 0:
        return np.empty(0, dtype=np.float64)
    if grid_chunk_size < 1:
        raise ValueError("grid_chunk_size debe ser >= 1.")

    t_all = resolve_series_btjd(series)
    f_clean = series.flux[scan_mask.clean_mask]
    s_clean = series.sigma_flux[scan_mask.clean_mask]
    t_clean = t_all[scan_mask.clean_mask]
    n_clean = f_clean.size

    f0_nodes, f0_weights = _build_shared_f0_quadrature(
        f_clean, s_clean, noise_params.sigma_jit_inst
    )
    jit_nodes, jit_weights = _build_half_normal_quadrature(noise_params.sigma_act, n_nodes=5)

    ff0, jja = np.meshgrid(f0_nodes, jit_nodes, indexing="ij")
    w_nuis = (f0_weights[:, None] * jit_weights[None, :]).ravel()
    keep_nuis = w_nuis > 0.0
    f0_vec = ff0.ravel()[keep_nuis]  # (K_nuis,)
    jit_sq_vec = (noise_params.sigma_jit_inst ** 2) + (jja.ravel()[keep_nuis] ** 2)  # (K_nuis,)
    log_w_nuis = np.log(w_nuis[keep_nuis] / float(np.sum(w_nuis[keep_nuis])))

    # Varianza y desviacion estandar por nodo de molestia y epoca: (K_nuis, N_clean)
    var_ke = (s_clean[None, :] ** 2) + ((f0_vec[:, None] ** 2) * jit_sq_vec[:, None])
    sqrt_var_ke = np.sqrt(var_ke)
    sd_out_k = (
        np.maximum(f0_vec * noise_params.sigma_out, 1e-15)
        if noise_params.p_out > 0.0
        else None
    )
    cdf_out_ke = (
        ndtr((f_clean[None, :] - f0_vec[:, None]) / sd_out_k[:, None])
        if sd_out_k is not None
        else None
    )

    neutralized = (
        scan_mask.unresolved_gaia_pair
        or scan_mask.scan_angle_contaminated
        or ephemeris_grid.gaia_phase_lost
    )

    if neutralized:
        d_nodes = np.array([0.0], dtype=np.float64)
        d_weights = np.array([1.0], dtype=np.float64)
        s_mat = np.zeros((1, n_clean), dtype=np.float64)
        eph_weights = np.array([1.0], dtype=np.float64)
    else:
        prior = build_depth_prior(
            alpha_k=alpha_hat,
            star_bounds=star_bounds,
            delta_min=delta_min,
            constants=constants,
        )
        if not prior.is_valid:
            d_nodes = np.array([0.0], dtype=np.float64)
            d_weights = np.array([1.0], dtype=np.float64)
        else:
            d_nodes, d_weights = depth_prior_quadrature(prior, n_nodes=7)
        keep_eph = ephemeris_grid.weights > 0.0
        s_mat = np.atleast_2d(
            template.evaluate(
                t_clean,
                ephemeris_grid.t_mid_nodes_btjd[keep_eph],
                ephemeris_grid.period_nodes_d[keep_eph],
            )
        )
        eph_weights = ephemeris_grid.weights[keep_eph]
        eph_weights = eph_weights / float(np.sum(eph_weights))

    keep_d = d_weights > 0.0
    d_nodes = d_nodes[keep_d]
    d_weights = d_weights[keep_d] / float(np.sum(d_weights[keep_d]))
    log_w_d = np.log(d_weights)

    # Precalcular terminos constantes fuera de transito (s == 0): (K_nuis, N_clean)
    ll_const_ke = _epoch_mixture_logpdf(
        flux=f_clean[None, :],
        mu=f0_vec[:, None],
        var_in=var_ke,
        f0=f0_vec[:, None],
        p_out=noise_params.p_out,
        sigma_out=noise_params.sigma_out,
    )
    tot_ll_const_k = np.sum(ll_const_ke, axis=1)  # (K_nuis,)
    cdf_in_const_ke = ndtr((f_clean[None, :] - f0_vec[:, None]) / sqrt_var_ke)
    if cdf_out_ke is not None:
        cdf_const_ke = (
            (1.0 - noise_params.p_out) * cdf_in_const_ke
            + noise_params.p_out * cdf_out_ke
        )
    else:
        cdf_const_ke = cdf_in_const_ke

    # Separar nodos de grilla sin transito (su suma sobre d_nodes es exacta con sum(d_weights)==1)
    row_has_transit = np.any(s_mat > 0.0, axis=1)
    w_empty = float(np.sum(eph_weights[~row_has_transit]))
    hit_rows = np.where(row_has_transit)[0]
    s_hit = s_mat[hit_rows]
    log_w_hit = (
        np.log(eph_weights[hit_rows]) if hit_rows.size > 0 else np.empty(0, dtype=np.float64)
    )
    g_hit_count = hit_rows.size

    # Pasada 1: acumular normalizador log_z_loo[i] exacto sin truncar ningun nodo
    log_z_loo = np.full(n_clean, -np.inf, dtype=np.float64)
    if w_empty > 0.0:
        loo_empty_ke = (
            log_w_nuis[:, None]
            + np.log(w_empty)
            + tot_ll_const_k[:, None]
            - ll_const_ke
        )
        log_z_loo = np.logaddexp(log_z_loo, logsumexp(loo_empty_ke, axis=0))

    if g_hit_count > 0:
        for d_idx, d_val in enumerate(d_nodes):
            lw_d = float(log_w_d[d_idx])
            df = float(d_val)
            for g0 in range(0, g_hit_count, grid_chunk_size):
                g1 = min(g_hit_count, g0 + grid_chunk_size)
                s_chunk = s_hit[g0:g1]  # (G_c, N_clean)
                lw_kg = log_w_nuis[:, None] + log_w_hit[None, g0:g1] + lw_d  # (K_nuis, G_c)

                active_cols = np.where(np.any(s_chunk > 0.0, axis=0))[0]
                s_act = s_chunk[:, active_cols]  # (G_c, E_act)
                mu_act = f0_vec[:, None, None] * (1.0 - df * s_act[None, :, :])
                ll_act = _epoch_mixture_logpdf(
                    flux=f_clean[None, None, active_cols],
                    mu=mu_act,
                    var_in=var_ke[:, None, active_cols],
                    f0=f0_vec[:, None, None],
                    p_out=noise_params.p_out,
                    sigma_out=noise_params.sigma_out,
                )  # (K_nuis, G_c, E_act)
                delta_act = ll_act - ll_const_ke[:, None, active_cols]
                tot_post_kg = (
                    lw_kg + tot_ll_const_k[:, None] + np.sum(delta_act, axis=2)
                )  # (K_nuis, G_c)

                loo_log_kge = tot_post_kg[:, :, None] - ll_const_ke[:, None, :]
                loo_log_kge[:, :, active_cols] = tot_post_kg[:, :, None] - ll_act
                block_lse = logsumexp(loo_log_kge.reshape(-1, n_clean), axis=0)
                log_z_loo = np.logaddexp(log_z_loo, block_lse)

    # Pasada 2: acumular u_pit[i] exacto sin truncamiento
    u_pit = np.zeros(n_clean, dtype=np.float64)
    if w_empty > 0.0:
        loo_empty_ke = (
            log_w_nuis[:, None]
            + np.log(w_empty)
            + tot_ll_const_k[:, None]
            - ll_const_ke
        )
        w_empty_ke = np.exp(loo_empty_ke - log_z_loo[None, :])
        u_pit = u_pit + np.sum(w_empty_ke * cdf_const_ke, axis=0)

    if g_hit_count > 0:
        for d_idx, d_val in enumerate(d_nodes):
            lw_d = float(log_w_d[d_idx])
            df = float(d_val)
            for g0 in range(0, g_hit_count, grid_chunk_size):
                g1 = min(g_hit_count, g0 + grid_chunk_size)
                s_chunk = s_hit[g0:g1]
                lw_kg = log_w_nuis[:, None] + log_w_hit[None, g0:g1] + lw_d

                active_cols = np.where(np.any(s_chunk > 0.0, axis=0))[0]
                s_act = s_chunk[:, active_cols]
                mu_act = f0_vec[:, None, None] * (1.0 - df * s_act[None, :, :])
                ll_act = _epoch_mixture_logpdf(
                    flux=f_clean[None, None, active_cols],
                    mu=mu_act,
                    var_in=var_ke[:, None, active_cols],
                    f0=f0_vec[:, None, None],
                    p_out=noise_params.p_out,
                    sigma_out=noise_params.sigma_out,
                )
                delta_act = ll_act - ll_const_ke[:, None, active_cols]
                tot_post_kg = lw_kg + tot_ll_const_k[:, None] + np.sum(delta_act, axis=2)

                loo_log_kge = tot_post_kg[:, :, None] - ll_const_ke[:, None, :]
                loo_log_kge[:, :, active_cols] = tot_post_kg[:, :, None] - ll_act
                weights_kge = np.exp(loo_log_kge - log_z_loo[None, None, :])

                u_pit = u_pit + np.sum(
                    np.sum(weights_kge, axis=1) * cdf_const_ke, axis=0
                )
                cdf_in_act = ndtr(
                    (f_clean[None, None, active_cols] - mu_act)
                    / sqrt_var_ke[:, None, active_cols]
                )
                if cdf_out_ke is not None:
                    cdf_act = (
                        (1.0 - noise_params.p_out) * cdf_in_act
                        + noise_params.p_out * cdf_out_ke[:, None, active_cols]
                    )
                else:
                    cdf_act = cdf_in_act

                u_pit[active_cols] = u_pit[active_cols] + np.sum(
                    weights_kge[:, :, active_cols]
                    * (cdf_act - cdf_const_ke[:, None, active_cols]),
                    axis=(0, 1),
                )

    return np.clip(u_pit, 1e-15, 1.0 - 1e-15)
