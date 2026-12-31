"""Fusion bayesiana acoplada Nivel 0 + Nivel 1 sobre `alpha_k` (Seccion 5.1).

Integra de forma acoplada:
`L_{01}(H_k) = int_{alpha_min}^{F_{T,k}^max} L_0(d | H_k, alpha_k) * BF_{1,k}(alpha_k) * p(alpha_k | H_k) d alpha_k`,
calcula posteriores `P_{01}(H_k)`, pesos `w_tilde_k`, amplitudes MAP acopladas `alpha_hat_k`,
probabilidad agregada `P_{01}(H_j U H_k)` para pares `unresolved_gaia_pair`, entropia `H_1` [nats]
y banderas obligatorias (`high_ruwe`, `scan_angle_contaminated`, `unresolved_gaia_pair`, `gaia_phase_lost`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

from ..config import C1Constants
from ..level0.flux_bounds import TESS_DEFAULT_ZP_MAG, compute_star_flux_bounds
from ..level0.likelihood import (
    _PreparedStarSpectralModel,
    _integrate_prepared_marginal_loglik,
    _prepare_star_spectral_model,
    compute_level0_posteriors_and_entropy,
    estimate_level0_alpha_mle,
    evaluate_level0_null_loglik,
)
from ..level0.prf import PRFModel
from ..level1.likelihood import Level1PrecomputedCurve
from ..level1.scan_mask import resolve_af_window_thresholds
from ..types import (
    CandidateStar,
    DifferentialImage,
    FusionResult,
    ScanMaskResult,
    StarFluxBounds,
)

_GL_16_X, _GL_16_W = leggauss(16)


def _eval_ln_bf1_on_alphas(
    curve: Level1PrecomputedCurve,
    alphas: np.ndarray,
    bounds: StarFluxBounds,
    delta_min: float,
    constants: C1Constants,
) -> np.ndarray:
    out = np.empty(alphas.size, dtype=np.float64)
    for idx, a_val in enumerate(alphas):
        res = curve.evaluate_for_alpha(
            float(a_val),
            bounds,
            delta_min=delta_min,
            constants=constants,
        )
        out[idx] = res.ln_bf
    return out


def _integrate_and_map_coupled_star(
    prep: _PreparedStarSpectralModel,
    d_arr: np.ndarray,
    bounds: StarFluxBounds,
    curve: Level1PrecomputedCurve | None,
    delta_min: float,
    constants: C1Constants,
) -> tuple[float, float, float]:
    """Devuelve `(ln_l0, ln_l01, alpha_hat_01)` para una estrella miembro de `K`."""
    ln_l0 = _integrate_prepared_marginal_loglik(
        prep, d_arr, bounds.alpha_min, bounds.f_t_max
    )

    is_trivial_l1 = (
        curve is None
        or curve.neutralized
        or bool(np.all(curve.ln_l1_by_delta == curve.ln_l1_const))
    )
    if is_trivial_l1:
        # Identidad exacta Caso borde A: cuando BF_{1,k} == 1, L_{01}(H_k) == L_0(H_k)
        d_tilde = prep.transform_data(d_arr)
        u_min = float(np.log(bounds.alpha_min))
        u_max = float(np.log(bounds.f_t_max))
        grid_u = np.linspace(u_min, u_max, 65)
        wls_a = float(np.clip(prep.wls_alpha_guess(d_arr), bounds.alpha_min, bounds.f_t_max))
        grid_u = np.unique(np.append(grid_u, np.log(wls_a)))
        ll_u = prep.eval_loglik_batch(d_tilde, np.exp(grid_u)) - grid_u
        best_i = int(np.argmax(ll_u))
        ul = float(grid_u[max(0, best_i - 1)])
        ur = float(grid_u[min(grid_u.size - 1, best_i + 1)])
        fine_u = np.linspace(ul, ur, 33) if ur > ul else np.array([grid_u[best_i]])
        fine_ll = prep.eval_loglik_batch(d_tilde, np.exp(fine_u)) - fine_u
        alpha_hat = float(np.exp(fine_u[int(np.argmax(fine_ll))]))
        return ln_l0, ln_l0, alpha_hat

    assert curve is not None
    d_tilde = prep.transform_data(d_arr)
    u_min = float(np.log(bounds.alpha_min))
    u_max = float(np.log(bounds.f_t_max))

    # Restringir el soporte superior efectivo si el prior de profundidad excluye 0.6*alpha/F_max > 1
    if bounds.bprp_forbidden or bounds.f_t_tic is None:
        alpha_cap = float(bounds.f_t_max) / 0.6
        u_eff_max = min(u_max, float(np.log(alpha_cap)))
    else:
        u_eff_max = u_max

    span_u_prior = u_max - u_min
    if u_eff_max <= u_min:
        return ln_l0, -np.inf, float(bounds.alpha_min)

    wls_a = float(np.clip(prep.wls_alpha_guess(d_arr), bounds.alpha_min, np.exp(u_eff_max)))
    coarse_u = np.unique(
        np.append(np.linspace(u_min, u_eff_max, 29), float(np.log(wls_a)))
    )
    coarse_a = np.exp(coarse_u)
    coarse_joint = prep.eval_loglik_batch(d_tilde, coarse_a) + _eval_ln_bf1_on_alphas(
        curve, coarse_a, bounds, delta_min, constants
    )
    finite_mask = np.isfinite(coarse_joint)
    if not np.any(finite_mask):
        return ln_l0, -np.inf, float(bounds.alpha_min)

    idx_peak = int(np.argmax(np.where(finite_mask, coarse_joint, -np.inf)))
    ul = float(coarse_u[max(0, idx_peak - 1)])
    ur = float(coarse_u[min(coarse_u.size - 1, idx_peak + 1)])
    u_star = float(coarse_u[idx_peak])

    for _ in range(2):
        if ur <= ul:
            break
        zoom_u = np.linspace(ul, ur, 17)
        zoom_a = np.exp(zoom_u)
        zoom_joint = prep.eval_loglik_batch(d_tilde, zoom_a) + _eval_ln_bf1_on_alphas(
            curve, zoom_a, bounds, delta_min, constants
        )
        if not np.any(np.isfinite(zoom_joint)):
            break
        z_idx = int(np.argmax(np.where(np.isfinite(zoom_joint), zoom_joint, -np.inf)))
        u_star = float(zoom_u[z_idx])
        ul = float(zoom_u[max(0, z_idx - 1)])
        ur = float(zoom_u[min(zoom_u.size - 1, z_idx + 1)])

    # Estimar MAP acoplado (incluyendo jacobiano del prior -u en escala de alpha)
    map_grid_u = np.unique(
        np.concatenate(
            [
                coarse_u[finite_mask],
                np.linspace(max(u_min, u_star - 0.1), min(u_eff_max, u_star + 0.1), 33),
            ]
        )
    )
    map_a = np.exp(map_grid_u)
    map_post_a = (
        prep.eval_loglik_batch(d_tilde, map_a)
        + _eval_ln_bf1_on_alphas(curve, map_a, bounds, delta_min, constants)
        - map_grid_u
    )
    alpha_hat_01 = float(
        np.exp(map_grid_u[int(np.argmax(np.where(np.isfinite(map_post_a), map_post_a, -np.inf)))])
    )

    # Ancho local por curvatura de la log-verosimilitud acoplada en u_star
    alpha_star = float(np.exp(u_star))
    span_eff = u_eff_max - u_min
    du_floor = max(1e-6, prep.sigma_phot_eff / max(alpha_star, bounds.alpha_min))
    h = min(0.25 * span_eff, max(1e-4, 0.25 * min(du_floor, 0.05)))
    sigma_u = du_floor
    if h > 0.0:
        uc = float(np.clip(u_star, u_min + h, u_eff_max - h))
        u3 = np.array([uc - h, uc, uc + h], dtype=np.float64)
        a3 = np.exp(u3)
        j3 = prep.eval_loglik_batch(d_tilde, a3) + _eval_ln_bf1_on_alphas(
            curve, a3, bounds, delta_min, constants
        )
        if np.all(np.isfinite(j3)):
            d2 = float(j3[2] - 2.0 * j3[1] + j3[0]) / (h * h)
            if d2 < 0.0:
                sigma_u = float((-d2) ** (-0.5))
            else:
                sigma_u = 0.25 * span_eff

    du = min(0.5 * span_eff, max(du_floor, sigma_u))
    raw_breaks = [
        u_min,
        u_star - 16.0 * du,
        u_star - 6.0 * du,
        u_star - 2.0 * du,
        u_star + 2.0 * du,
        u_star + 6.0 * du,
        u_star + 16.0 * du,
        u_eff_max,
    ]
    clipped = sorted({float(np.clip(b, u_min, u_eff_max)) for b in raw_breaks})
    breaks = [clipped[0]]
    for b in clipped[1:]:
        if b - breaks[-1] > 1e-12 * max(1.0, span_eff):
            breaks.append(b)
    if len(breaks) < 2:
        breaks = [u_min, u_eff_max]

    u_nodes_list: list[np.ndarray] = []
    w_nodes_list: list[np.ndarray] = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        u_nodes_list.append(mid + half * _GL_16_X)
        w_nodes_list.append(half * _GL_16_W)

    u_all = np.concatenate(u_nodes_list)
    w_all = np.concatenate(w_nodes_list)
    a_all = np.exp(u_all)
    joint_all = prep.eval_loglik_batch(d_tilde, a_all) + _eval_ln_bf1_on_alphas(
        curve, a_all, bounds, delta_min, constants
    )
    ok = np.isfinite(joint_all)
    if not np.any(ok):
        return ln_l0, -np.inf, alpha_hat_01

    ln_l01 = float(logsumexp(joint_all[ok] + np.log(w_all[ok])) - np.log(span_u_prior))
    return ln_l0, ln_l01, alpha_hat_01


def fuse_level0_level1(
    diff_image: DifferentialImage,
    stars: Sequence[CandidateStar],
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    *,
    level1_curves: Mapping[str, Level1PrecomputedCurve] | None = None,
    scan_masks: Mapping[str, ScanMaskResult] | None = None,
    star_bounds_map: Mapping[str, StarFluxBounds] | None = None,
    c_prf_provider: Callable[[np.ndarray], np.ndarray] | None = None,
    pi_0: float = 0.5,
    zp_t_mag: float = TESS_DEFAULT_ZP_MAG,
    delta_min: float = 1e-4,
    constants: C1Constants = C1Constants(),
) -> FusionResult:
    """Ejecuta la fusion bayesiana acoplada Nivel 0 + Nivel 1 sobre el conjunto candidato `K`."""
    if len(stars) == 0:
        raise ValueError("Se requiere al menos una estrella candidata en stars.")
    if not (0.0 <= pi_0 < 1.0):
        raise ValueError("pi_0 debe pertenecer a [0.0, 1.0).")

    ln_l0_null = evaluate_level0_null_loglik(diff_image.d, sigma_phot)

    k_count = len(stars)
    star_ids = tuple(s.star_id for s in stars)
    star_id_set = set(star_ids)

    ln_l0_stars = np.empty(k_count, dtype=np.float64)
    ln_l01_stars = np.empty(k_count, dtype=np.float64)
    alpha_hats = np.empty(k_count, dtype=np.float64)

    high_ruwe: dict[str, bool] = {}
    scan_contaminated: dict[str, bool] = {}
    unresolved_pair: dict[str, bool] = {}
    phase_lost: dict[str, bool] = {}

    for idx, star in enumerate(stars):
        c_prf = None if c_prf_provider is None else c_prf_provider(star.pos_px)
        if star_bounds_map is not None and star.star_id in star_bounds_map:
            b_k = star_bounds_map[star.star_id]
        else:
            b_k = compute_star_flux_bounds(
                star=star,
                prf_model=prf_model,
                pixel_coords=diff_image.pixel_coords,
                sigma_phot=sigma_phot,
                zp_t_mag=zp_t_mag,
                constants=constants,
            )

        if not b_k.is_member:
            raise ValueError(
                f"La estrella {star.star_id!r} no pertenece al conjunto activo K "
                "(use select_candidate_members antes de fusionar)."
            )

        prep = _prepare_star_spectral_model(
            r_k=star.pos_px,
            pixel_coords=diff_image.pixel_coords,
            prf_model=prf_model,
            sigma_phot=sigma_phot,
            sigma_wcs_tot=sigma_wcs_tot,
            c_prf=c_prf,
            constants=constants,
        )
        curve = None if level1_curves is None else level1_curves.get(star.star_id)
        smask = None if scan_masks is None else scan_masks.get(star.star_id)

        ll0, ll01, a_hat = _integrate_and_map_coupled_star(
            prep=prep,
            d_arr=diff_image.d,
            bounds=b_k,
            curve=curve,
            delta_min=delta_min,
            constants=constants,
        )
        ln_l0_stars[idx] = ll0
        ln_l01_stars[idx] = ll01
        alpha_hats[idx] = a_hat

        high_ruwe[star.star_id] = bool(star.ruwe > constants.high_ruwe_threshold)
        scan_contaminated[star.star_id] = bool(
            (curve is not None and curve.scan_angle_contaminated)
            or (smask is not None and smask.scan_angle_contaminated)
        )
        unresolved_pair[star.star_id] = bool(
            (curve is not None and curve.unresolved_gaia_pair)
            or (smask is not None and smask.unresolved_gaia_pair)
            or (star.min_sep_arcsec < resolve_af_window_thresholds(star.g_mag, constants)[3])
        )
        phase_lost[star.star_id] = bool(curve is not None and curve.gaia_phase_lost)

    p0_all, _ = compute_level0_posteriors_and_entropy(ln_l0_null, ln_l0_stars, pi_0=pi_0)

    # Posteriores fusionados P_{01} admitiendo posibles estrellas excluidas (-inf)
    pi_k = (1.0 - pi_0) / float(k_count)
    log_terms_01 = np.empty(k_count + 1, dtype=np.float64)
    log_terms_01[0] = (-np.inf) if pi_0 == 0.0 else (np.log(pi_0) + float(ln_l0_null))
    log_terms_01[1:] = np.log(pi_k) + ln_l01_stars
    log_norm_01 = float(logsumexp(log_terms_01))
    log_post_01 = log_terms_01 - log_norm_01
    p01_all = np.exp(log_post_01)
    p01_all = p01_all / float(np.sum(p01_all))

    pos_01 = p01_all > 0.0
    h1_nats = max(0.0, float(-np.sum(p01_all[pos_01] * log_post_01[pos_01])))

    p01_stars = p01_all[1:]
    star_mass = float(np.sum(p01_stars))
    if star_mass > 0.0:
        weights_tilde = p01_stars / star_mass
    else:
        weights_tilde = np.full(k_count, 1.0 / float(k_count), dtype=np.float64)

    leader_index = int(np.argmax(p01_stars))
    leader_star_id = star_ids[leader_index]

    # Probabilidad agregada P_{01}(H_j U H_k) para pares no resueltos en Gaia
    p01_by_id = {sid: float(p01_stars[i]) for i, sid in enumerate(star_ids)}
    aggregated_pairs: dict[tuple[str, str], float] = {}

    if scan_masks is not None:
        for sid, sm in scan_masks.items():
            if sid not in star_id_set or not sm.unresolved_gaia_pair:
                continue
            linked = set(sm.unresolved_neighbor_ids)
            if not linked and sm.n_clean < constants.min_clean_epochs:
                linked.update(sm.relevant_neighbor_ids)
            for nb_id in linked:
                if nb_id in star_id_set and nb_id != sid:
                    pair_key = (sid, nb_id) if sid < nb_id else (nb_id, sid)
                    aggregated_pairs[pair_key] = p01_by_id[pair_key[0]] + p01_by_id[pair_key[1]]

    # Respaldo cuando un par < 0.80" se fusiona sin pasar diccionario scan_masks explicito
    unresolved_ids = [sid for sid, flag in unresolved_pair.items() if flag]
    if len(unresolved_ids) == 2 and not aggregated_pairs:
        a_id, b_id = sorted(unresolved_ids)
        aggregated_pairs[(a_id, b_id)] = p01_by_id[a_id] + p01_by_id[b_id]

    return FusionResult(
        star_ids=star_ids,
        ln_l0_null=ln_l0_null,
        ln_l0_stars=ln_l0_stars,
        ln_l01_stars=ln_l01_stars,
        p0_all=p0_all,
        p01_all=p01_all,
        weights_tilde=weights_tilde,
        leader_index=leader_index,
        leader_star_id=leader_star_id,
        alpha_hat_stars=alpha_hats,
        aggregated_pair_probs=aggregated_pairs,
        high_ruwe=high_ruwe,
        scan_angle_contaminated=scan_contaminated,
        unresolved_gaia_pair=unresolved_pair,
        gaia_phase_lost=phase_lost,
        h1_nats=h1_nats,
    )
