"""Compuerta de mundo abierto contra fuentes fuera de catalogo o mezclas dobles (Seccion 5.1).

Compara `k_hat_01` frente a:
(i) Una PRF de posicion continua libre `r_hat_free in Omega` con `alpha >= 0`.
(ii) Un ajuste simultaneo de 2 fuentes con amplitudes no negativas `(alpha_1, alpha_2)`.

Activa `model_rejected = True` si `p_emp(Q_1^{esp}) < 0.005` y
`Delta ln L_0(libre o doble vs. k_hat_01) > 10`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear, minimize

from ..config import C1Constants
from ..level0.flux_bounds import TESS_DEFAULT_ZP_MAG, compute_star_flux_bounds
from ..level0.likelihood import estimate_level0_alpha_mle, evaluate_level0_loglik
from ..level0.prf import PRFModel
from ..types import CandidateStar, DifferentialImage, OpenWorldResult, StarFluxBounds

_LOG_2PI: float = float(np.log(2.0 * np.pi))


def _profile_free_position_loglik(
    r_xy: np.ndarray,
    d_arr: np.ndarray,
    coords: np.ndarray,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    alpha_upper: float,
    c_prf_provider: Callable[[np.ndarray], np.ndarray] | None,
    constants: C1Constants,
) -> tuple[float, float]:
    c_prf = None if c_prf_provider is None else c_prf_provider(r_xy)
    a_hat = estimate_level0_alpha_mle(
        d=d_arr,
        r_k=r_xy,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        alpha_low=0.0,
        alpha_high=alpha_upper,
        include_log_prior=False,
        c_prf=c_prf,
        constants=constants,
    )
    ev = evaluate_level0_loglik(
        d=d_arr,
        alpha=a_hat,
        r_k=r_xy,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf,
        constants=constants,
    )
    return ev.log_lik, a_hat


def _fit_two_sources_loglik(
    d_arr: np.ndarray,
    r_1: np.ndarray,
    r_2: np.ndarray,
    f_max_1: float,
    f_max_2: float,
    coords: np.ndarray,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    chol_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    c_prf_1: np.ndarray | None,
    c_prf_2: np.ndarray | None,
    constants: C1Constants,
) -> tuple[float, float, float]:
    """Ajusta 2 fuentes simultaneas `(alpha_1, alpha_2) >= 0` anidando exactamente el caso 1-fuente."""
    n_pix = d_arr.size
    zero_d = np.zeros(n_pix, dtype=np.float64)
    ev1_unit = evaluate_level0_loglik(
        d=zero_d,
        alpha=1.0,
        r_k=r_1,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf_1,
        constants=constants,
    )
    ev2_unit = evaluate_level0_loglik(
        d=zero_d,
        alpha=1.0,
        r_k=r_2,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_prf_2,
        constants=constants,
    )
    p1 = ev1_unit.p_bar
    p2 = ev2_unit.p_bar
    # Delta_Sigma_c(1) = Sigma_c^{eff}(1) - Sigma_phot >= 0
    m1 = 0.5 * ((ev1_unit.sigma_eff - sigma_phot) + (ev1_unit.sigma_eff - sigma_phot).T)
    m2 = 0.5 * ((ev2_unit.sigma_eff - sigma_phot) + (ev2_unit.sigma_eff - sigma_phot).T)

    # Inicializacion WLS con cotas [0, f_max]
    design = np.column_stack((p1, p2))
    w_design = solve_triangular(chol_phot, design, lower=True, check_finite=True)
    w_d = solve_triangular(chol_phot, d_arr, lower=True, check_finite=True)
    lsq = lsq_linear(w_design, w_d, bounds=([0.0, 0.0], [f_max_1, f_max_2]))
    x0 = np.clip(lsq.x, [0.0, 0.0], [f_max_1, f_max_2])

    def neg_ll(x: np.ndarray) -> float:
        a1 = float(np.clip(x[0], 0.0, f_max_1))
        a2 = float(np.clip(x[1], 0.0, f_max_2))
        cov = sigma_phot + (a1 * a1) * m1 + (a2 * a2) * m2
        cov = 0.5 * (cov + cov.T)
        chol = np.linalg.cholesky(cov)
        res = d_arr - (a1 * p1 + a2 * p2)
        z = solve_triangular(chol, res, lower=True, check_finite=True)
        quad = float(np.dot(z, z))
        logdet = n_pix * _LOG_2PI + 2.0 * float(np.sum(np.log(np.diag(chol))))
        return 0.5 * (quad + logdet)

    opt = minimize(
        neg_ll,
        x0=x0,
        method="L-BFGS-B",
        bounds=[(0.0, f_max_1), (0.0, f_max_2)],
    )
    best_x = np.clip(opt.x, [0.0, 0.0], [f_max_1, f_max_2])
    best_ll = -float(neg_ll(best_x))
    return best_ll, float(best_x[0]), float(best_x[1])


def evaluate_open_world_gate(
    diff_image: DifferentialImage,
    stars: Sequence[CandidateStar],
    leader_star_id: str,
    prf_model: PRFModel,
    sigma_phot: np.ndarray,
    sigma_wcs_tot: np.ndarray,
    p_emp_q1: float,
    *,
    star_bounds_map: Mapping[str, StarFluxBounds] | None = None,
    c_prf_provider: Callable[[np.ndarray], np.ndarray] | None = None,
    zp_t_mag: float = TESS_DEFAULT_ZP_MAG,
    constants: C1Constants = C1Constants(),
) -> OpenWorldResult:
    """Evalua la compuerta de mundo abierto libre y doble frente a `leader_star_id` (Ec. 5.1)."""
    if len(stars) == 0:
        raise ValueError("stars no puede ser vacio.")
    if not np.isfinite(p_emp_q1) or not (0.0 <= p_emp_q1 <= 1.0):
        raise ValueError("p_emp_q1 debe pertenecer a [0.0, 1.0].")

    star_by_id = {s.star_id: s for s in stars}
    if leader_star_id not in star_by_id:
        raise ValueError(f"leader_star_id={leader_star_id!r} no se encuentra en stars.")

    coords = diff_image.pixel_coords
    d_arr = diff_image.d
    chol_phot = np.linalg.cholesky(sigma_phot)
    w_d = solve_triangular(chol_phot, d_arr, lower=True, check_finite=True)

    bounds_by_id: dict[str, StarFluxBounds] = {}
    for s in stars:
        if star_bounds_map is not None and s.star_id in star_bounds_map:
            bounds_by_id[s.star_id] = star_bounds_map[s.star_id]
        else:
            bounds_by_id[s.star_id] = compute_star_flux_bounds(
                star=s,
                prf_model=prf_model,
                pixel_coords=coords,
                sigma_phot=sigma_phot,
                zp_t_mag=zp_t_mag,
                constants=constants,
            )

    lead_star = star_by_id[leader_star_id]
    lead_bounds = bounds_by_id[leader_star_id]
    c_lead = None if c_prf_provider is None else c_prf_provider(lead_star.pos_px)
    alpha_lead = estimate_level0_alpha_mle(
        d=d_arr,
        r_k=lead_star.pos_px,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        alpha_low=0.0,
        alpha_high=lead_bounds.f_t_max,
        include_log_prior=False,
        c_prf=c_lead,
        constants=constants,
    )
    ev_lead = evaluate_level0_loglik(
        d=d_arr,
        alpha=alpha_lead,
        r_k=lead_star.pos_px,
        pixel_coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf=c_lead,
        constants=constants,
    )
    ln_l0_leader_max = ev_lead.log_lik

    # (i) Ajuste de PRF continua libre r_hat_free in Omega
    u_min = float(np.min(coords[:, 0])) - 0.5
    u_max = float(np.max(coords[:, 0])) + 0.5
    v_min = float(np.min(coords[:, 1])) - 0.5
    v_max = float(np.max(coords[:, 1])) + 0.5

    # Escala superior amplia para fuente no catalogada
    max_cat_flux = max(b.f_t_max for b in bounds_by_id.values())
    free_alpha_upper = max(10.0 * max_cat_flux, 20.0 * float(np.sum(np.maximum(d_arr, 0.0))) + 100.0)

    gx = np.arange(u_min + 0.25, u_max, 0.5)
    gy = np.arange(v_min + 0.25, v_max, 0.5)
    gxx, gyy = np.meshgrid(gx, gy, indexing="xy")
    grid_pts = np.column_stack((gxx.ravel(), gyy.ravel()))
    cat_pts = np.vstack([s.pos_px for s in stars])
    search_pts = np.vstack((cat_pts, grid_pts))

    scores = np.empty(search_pts.shape[0], dtype=np.float64)
    for idx_pt, pt in enumerate(search_pts):
        p_pt, _ = prf_model.evaluate(pt, coords)
        wp = solve_triangular(chol_phot, p_pt, lower=True, check_finite=True)
        norm_wp = float(np.linalg.norm(wp))
        proj = max(0.0, float(np.dot(wp, w_d)))
        scores[idx_pt] = (proj / norm_wp) ** 2 if norm_wp > 0.0 else 0.0

    top_indices = np.argsort(scores)[-3:][::-1]
    best_r_free = lead_star.pos_px.copy()
    best_alpha_free = alpha_lead
    best_ll_free = ln_l0_leader_max

    for idx_start in top_indices:
        r_init = np.clip(search_pts[idx_start], [u_min, v_min], [u_max, v_max])

        def neg_free_obj(xy: np.ndarray) -> float:
            if xy[0] < u_min or xy[0] > u_max or xy[1] < v_min or xy[1] > v_max:
                pen = (
                    max(0.0, u_min - xy[0], xy[0] - u_max) ** 2
                    + max(0.0, v_min - xy[1], xy[1] - v_max) ** 2
                )
                return 1e12 * (1.0 + pen)
            ll_val, _ = _profile_free_position_loglik(
                r_xy=xy,
                d_arr=d_arr,
                coords=coords,
                prf_model=prf_model,
                sigma_phot=sigma_phot,
                sigma_wcs_tot=sigma_wcs_tot,
                alpha_upper=free_alpha_upper,
                c_prf_provider=c_prf_provider,
                constants=constants,
            )
            return -ll_val

        opt_r = minimize(
            neg_free_obj,
            x0=r_init,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 80},
        )
        r_cand = np.clip(opt_r.x, [u_min, v_min], [u_max, v_max])
        ll_cand, a_cand = _profile_free_position_loglik(
            r_xy=r_cand,
            d_arr=d_arr,
            coords=coords,
            prf_model=prf_model,
            sigma_phot=sigma_phot,
            sigma_wcs_tot=sigma_wcs_tot,
            alpha_upper=free_alpha_upper,
            c_prf_provider=c_prf_provider,
            constants=constants,
        )
        if ll_cand > best_ll_free:
            best_ll_free = ll_cand
            best_r_free = r_cand
            best_alpha_free = a_cand

    delta_ln_l0_free = max(0.0, float(best_ll_free - ln_l0_leader_max))

    # (ii) Ajuste de 2 fuentes simultaneas (entre pares del catalogo y/o lider + residuo libre)
    best_ll_double = ln_l0_leader_max
    best_double_ids: tuple[str, str] | None = None
    best_double_alphas: tuple[float, float] | None = None

    n_stars = len(stars)
    for i in range(n_stars):
        for j in range(i + 1, n_stars):
            si = stars[i]
            sj = stars[j]
            ci = None if c_prf_provider is None else c_prf_provider(si.pos_px)
            cj = None if c_prf_provider is None else c_prf_provider(sj.pos_px)
            ll_2, a_i, a_j = _fit_two_sources_loglik(
                d_arr=d_arr,
                r_1=si.pos_px,
                r_2=sj.pos_px,
                f_max_1=bounds_by_id[si.star_id].f_t_max,
                f_max_2=bounds_by_id[sj.star_id].f_t_max,
                coords=coords,
                prf_model=prf_model,
                sigma_phot=sigma_phot,
                chol_phot=chol_phot,
                sigma_wcs_tot=sigma_wcs_tot,
                c_prf_1=ci,
                c_prf_2=cj,
                constants=constants,
            )
            if ll_2 > best_ll_double:
                best_ll_double = ll_2
                best_double_ids = (si.star_id, sj.star_id)
                best_double_alphas = (a_i, a_j)

    # Considerar tambien mezcla de lider catalogada + fuente secundaria en pico residual de Omega
    res_lead = d_arr - alpha_lead * ev_lead.p_bar
    w_res = solve_triangular(chol_phot, res_lead, lower=True, check_finite=True)
    res_scores = np.empty(grid_pts.shape[0], dtype=np.float64)
    for idx_pt, pt in enumerate(grid_pts):
        p_pt, _ = prf_model.evaluate(pt, coords)
        wp = solve_triangular(chol_phot, p_pt, lower=True, check_finite=True)
        norm_wp = float(np.linalg.norm(wp))
        proj = max(0.0, float(np.dot(wp, w_res)))
        res_scores[idx_pt] = (proj / norm_wp) ** 2 if norm_wp > 0.0 else 0.0

    r_sec_grid = grid_pts[int(np.argmax(res_scores))]
    c_sec = None if c_prf_provider is None else c_prf_provider(r_sec_grid)
    ll_2_free, a_lead_2, a_sec_2 = _fit_two_sources_loglik(
        d_arr=d_arr,
        r_1=lead_star.pos_px,
        r_2=r_sec_grid,
        f_max_1=lead_bounds.f_t_max,
        f_max_2=free_alpha_upper,
        coords=coords,
        prf_model=prf_model,
        sigma_phot=sigma_phot,
        chol_phot=chol_phot,
        sigma_wcs_tot=sigma_wcs_tot,
        c_prf_1=c_lead,
        c_prf_2=c_sec,
        constants=constants,
    )
    if ll_2_free > best_ll_double:
        best_ll_double = ll_2_free
        best_double_ids = (leader_star_id, "__UNCATALOGUED_SECONDARY__")
        best_double_alphas = (a_lead_2, a_sec_2)

    delta_ln_l0_double = max(0.0, float(best_ll_double - ln_l0_leader_max))
    max_delta = max(delta_ln_l0_free, delta_ln_l0_double)
    model_rejected = bool(
        (p_emp_q1 < constants.open_world_p_emp_max)
        and (max_delta > constants.open_world_delta_ln_l_min)
    )

    return OpenWorldResult(
        leader_star_id=leader_star_id,
        ln_l0_leader_max=ln_l0_leader_max,
        r_hat_free_px=best_r_free,
        alpha_hat_free=best_alpha_free,
        ln_l0_free=best_ll_free,
        delta_ln_l0_free=delta_ln_l0_free,
        double_pair_ids=best_double_ids,
        alpha_hat_double=best_double_alphas,
        ln_l0_double=best_ll_double,
        delta_ln_l0_double=delta_ln_l0_double,
        max_delta_ln_l0=max_delta,
        p_emp_q1=float(p_emp_q1),
        model_rejected=model_rejected,
    )
