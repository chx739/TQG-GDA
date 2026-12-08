"""E0-a, E1 opponent search, E2 interventions and E3 blind training."""
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
import torch

from scda_core import (
    ce, central, cosine, discrepancy, discrepancy_terms, effective, feasible, pair_scores,
    rms, responses, seeded, shuffled, tensor, var_loss, variance,
)


E3_METHODS = tuple(f"B{i}" for i in range(8))
E2_METHODS = (
    "source_ce", "scda_auxiliary", "scda_full", "global_perturbation",
    "random_feasible", "shuffled_size", "ce_diagnostic_oracle", "ranking_diagnostic_oracle",
)


def rademacher(shape, seed, radius):
    signs = 2 * np.random.default_rng(seed).integers(0, 2, shape) - 1
    return tensor(signs) * (radius / np.sqrt(signs.size))


def opponent_summary(graphs, s, u, b, a, pairs, cfg):
    m = responses(graphs, s, u, b, a)
    gaps = pair_scores(m, pairs)
    actual = a.norm().item() if a.ndim == 1 else (graphs.q @ a.T).norm(dim=1).mean().item()
    return {
        "norm": a.norm().item(),
        "mean_direction_offset": actual,
        "margin_rms": rms(m[1] - m[0]).item(),
        "dt": discrepancy_terms(m, pairs, cfg).mean().item(),
        "strict_flip_rate": ((gaps[1:] * gaps[0]) < 0).double().mean().item(),
        "order_change_rate": (gaps[1:].sign() != gaps[0].sign()).double().mean().item(),
        "std_central_plus_minus": [variance(row).sqrt().item() for row in m],
    }


def radial(a, unit, source, u, b, cfg, constrained=True):
    a, harm, gamma = feasible(a, source, unit.y, unit.s, u, b, cfg, constrained)
    return a, {
        "source_harm": harm.max().item(),
        "group_harm_plus_minus_by_class": harm.tolist(),
        "gamma": gamma,
        "source_scaled": gamma < 1,
        "source_at_budget": harm.max().item() >= cfg["source_budget"] - 1e-10,
    }


def search(initial, unit, source, pool, pairs, u, b, cfg, constrained=True):
    u, b = u.detach(), b.detach()
    a = initial.detach()
    records = []
    best = None
    for step in range(cfg["inner_steps"] + 1):
        a, record = radial(a, unit, source, u, b, cfg, constrained)
        a = a.requires_grad_(True)
        value = discrepancy(pool, unit.s, u, b, a, pairs, cfg)
        record.update(dt=value.item(), norm=a.norm().item())
        if not np.isfinite(record["dt"]):
            raise ArithmeticError("nonfinite opponent discrepancy")
        records.append(record)
        if best is None or record["dt"] > best[1]["dt"]:
            best = a.detach(), record
        if step < cfg["inner_steps"]:
            grad, = torch.autograd.grad(value, a)
            a = (a + cfg["inner_step_radius"] * cfg["rho"] * grad / (grad.norm() + cfg["eps"])).detach()
    return best[0], {**best[1], "candidates": records}


def e1(unit, plan, identity):
    cfg = plan["algorithm"]
    out = {}
    d = len(unit.u)
    u, b = unit.u, unit.b
    source, target, pairs = unit.source, unit.target, unit.target_pairs
    reference = unit.equivalence["verified_target_reference_variance"]
    activation = int(var_loss(central(target, unit.s, u, b), reference, cfg).item() > 0)
    for repeat in range(2):
        seed = seeded(plan, "init", identity, repeat)
        for name, shape in (("scale", (d, 2)), ("global", (d,))):
            a, record = search(rademacher(shape, seed, cfg["init_radius"]), unit, source,
                               target, pairs, u, b, cfg)
            out[f"{name}_{repeat}"] = {
                "seed": seed, "a": a,
                "summary": {**record, **opponent_summary(target, unit.s, u, b, a, pairs, cfg),
                            "var_protection_activation_rate": activation},
                "responses": responses(target, unit.s, u, b, a),
            }
        seed = seeded(plan, "e1_random", identity, repeat)
        a, record = radial(rademacher((d, 2), seed, cfg["rho"]), unit, source, u, b, cfg)
        out[f"random_{repeat}"] = {
            "seed": seed, "a": a,
            "summary": {**record, **opponent_summary(target, unit.s, u, b, a, pairs, cfg),
                        "var_protection_activation_rate": activation},
            "responses": responses(target, unit.s, u, b, a),
        }
    return out


def check_e0(unit, opponents, plan, identity):
    out = dict(unit.equivalence)
    if unit.fallback:
        return {**out, "status": "fallback", "reason": unit.fallback}
    cfg, pool, pairs = plan["algorithm"], unit.target, unit.target_pairs
    u, b, s = unit.u.clone().requires_grad_(), unit.b.clone().requires_grad_(), unit.s
    a = opponents["scale_0"]["a"]
    m = responses(pool, s, u, b, a)
    dt = discrepancy_terms(m, pairs, cfg).mean()
    # The numerical floor changes under rescaling. Check its predicted effect,
    # and check invariance with the floor expressed in the new units as well.
    transformed = 2 * m + 0.25
    affine_error = abs((discrepancy_terms(transformed, pairs, cfg).mean() - dt).item())
    eps_scaled = abs((discrepancy_terms(transformed, pairs, {**cfg, "eps": 4 * cfg["eps"]}).mean()
                      - dt).item())
    minimum_variance = min(variance(row).item() for row in m)
    affine_tolerance = 1e-11 + 2 * cfg["eps"] / (minimum_variance + cfg["eps"])
    direction = rademacher(tuple(u.shape), seeded(plan, "e0_gradient", identity), 1)
    step = 1e-5
    high = discrepancy(pool, s, u + step * direction, b, a, pairs, cfg)
    low = discrepancy(pool, s, u - step * direction, b, a, pairs, cfg)
    du, db = torch.autograd.grad(dt, (u, b), retain_graph=True)
    finite_diff = ((high - low) / (2 * step)).item()
    ad = (du @ direction).item()
    reference = variance(m[0]).detach()
    # Deliberately activate the guard to check its graph without changing training.
    active_reference = 2 * reference / cfg["kappa"]
    _, var_db = torch.autograd.grad(var_loss(m[0], active_reference, cfg), (u, b))
    zero, zero_record = search(torch.zeros_like(a), unit, unit.source, pool, pairs, u, b, cfg)
    nonzero_records = [result["summary"] for result in opponents.values()]
    if (affine_error > affine_tolerance or eps_scaled > 1e-10 or abs(db.item()) > 1e-9
            or abs(var_db.item()) > 1e-9 or not np.isclose(finite_diff, ad, atol=1e-8, rtol=5e-4)
            or a.norm().item() == 0 or zero.norm().item() != 0 or zero_record["dt"] != 0
            or any(r["norm"] > cfg["rho"] + 1e-10
                   or r["source_harm"] > cfg["source_budget"] + 1e-10 for r in nonzero_records)):
        raise ArithmeticError(
            f"E0-a numerical check failed for {identity}: affine={affine_error:.3g}, "
            f"scaled_affine={eps_scaled:.3g}, grad_b={db.item():.3g}, var_grad_b={var_db.item():.3g}, "
            f"directional_grad={ad:.3g}, finite_difference={finite_diff:.3g}, "
            f"zero_norm={zero.norm().item():.3g}, zero_dt={zero_record['dt']:.3g}"
        )
    return {
        **out, "status": "passed", "affine_error": affine_error, "affine_tolerance": affine_tolerance,
        "affine_error_scaled_floor": eps_scaled, "dt_grad_b": db.item(), "var_grad_b": var_db.item(),
        "dt_gradient_autograd": ad, "dt_gradient_finite_difference": finite_diff,
        "max_opponent_norm": max(r["norm"] for r in nonzero_records),
        "max_opponent_source_harm": max(r["source_harm"] for r in nonzero_records),
        "nonzero_init_norm": a.norm().item(), "zero_init_norm": zero.norm().item(),
        "zero_init_dt": zero_record["dt"],
    }


def budgets_for_gradient(unit, grad, cfg):
    """Find the first RMS crossing along the bounded retracted tangent path."""
    u, b, target = unit.u, unit.b, unit.target
    gu, gb = grad[:-1], grad[-1]
    norm = gu.norm().item()
    total = grad.norm().item()
    maximum = cfg["e2_max_effective_step"] / total if total > cfg["eps"] else 0.0

    def parameters(step):
        new_u = u - step * gu
        return new_u / new_u.norm(), b - step * gb

    # Use the central forward pass for RMS. Relative to its initial value,
    # the exact path has a rational representation in tan(theta / 2).
    initial = central(target, unit.s, u, b)
    z_u = unit.s * (target.z @ u)
    end_x, numerator, denominator, boundaries = 0.0, None, None, None
    if maximum and norm:
        end_t = maximum * norm
        end_x = end_t / (1 + np.hypot(1, end_t))
        z_dir = unit.s * (target.z @ (gu / norm))
        # x = end_x*r, r in [0,1]. Denominator is 1-x^4.
        bias_x = maximum * gb * (1 - end_x**2) / 2
        coefficients = torch.stack((
            torch.zeros_like(z_u), -2 * (end_x * z_dir + bias_x), -2 * end_x**2 * z_u,
            2 * end_x**2 * (end_x * z_dir - bias_x), 2 * end_x**4 * z_u,
        )).numpy()
        gram = coefficients @ coefficients.T / len(z_u)
        numerator = np.array([sum(gram[i, k - i] for i in range(5) if 0 <= k - i < 5)
                              for k in range(9)])
        denominator = np.array([1, 0, 0, 0, -(end_x**4)])
        poly = np.polynomial.polynomial
        derivative = poly.polysub(poly.polymul(poly.polyder(numerator), denominator),
                                  2 * poly.polymul(numerator, poly.polyder(denominator)))
        # The derivative denominator is strictly positive in [0,1].
        extrema = sorted(v.real for v in poly.polyroots(poly.polytrim(derivative))
                         if abs(v.imag) <= 1e-9 and 0 < v.real < 1)
        boundaries = [0, *extrema, 1]
    results = []
    for budget in cfg["budgets"]:
        step = None
        if maximum and not norm:
            candidate = budget / abs(gb.item())
            step = candidate if candidate <= maximum else None
        elif numerator is not None:
            def residual(r):
                p = np.polynomial.polynomial.polyval
                return p(r, numerator) - budget**2 * p(r, denominator)**2

            for left, right in zip(boundaries, boundaries[1:]):
                start, stop = residual(left), residual(right)
                if start * stop < 0:
                    r = brentq(residual, left, right, xtol=1e-15)
                elif abs(stop) <= 1e-13 * budget**2:
                    r = right
                else:
                    continue
                x = end_x * r
                step = 2 * x / ((1 - x**2) * norm)
                break
        if step is None:
            results.append({"budget": budget, "status": "zero_gradient" if not maximum else "unreachable",
                            "maximum_step": maximum,
                            "endpoint_rms": rms(central(target, unit.s, *parameters(maximum)) - initial).item()})
            continue
        step = float(step)
        new_u, new_b = parameters(step)
        prediction = central(target, unit.s, new_u, new_b)
        actual = rms(prediction - target.source_margin).item()
        if not np.isfinite(actual) or abs(actual - budget) > 2e-8:
            results.append({"budget": budget, "status": "numerically_unreachable",
                            "eta": step, "margin_rms": actual if np.isfinite(actual) else None})
            continue
        x = target.source_margin - target.source_margin.mean()
        slope = ((x @ (prediction - prediction.mean())) / (x @ x)).clamp_min(0).item()
        intercept = (prediction.mean() - slope * target.source_margin.mean()).item()
        affine = slope * target.source_margin + intercept
        results.append({
            "budget": budget, "status": "matched", "eta": step, "margin_rms": actual,
            "nonaffine_fraction": rms(prediction - affine).item() / (actual + cfg["eps"]),
            "affine_slope": slope, "affine_intercept": intercept, "affine_degenerate": slope == 0,
            "prediction": prediction, "affine_prediction": affine,
        })
    return results


def loss_grad(loss, u, b):
    gu, gb = torch.autograd.grad(loss, (u, b), retain_graph=True, allow_unused=True)
    return effective((gu, gb if gb is not None else torch.zeros_like(b)), u).detach()


def shuffled_graphs(unit, plan, identity):
    return (shuffled(unit.source, seeded(plan, "shuffle_source", identity)),
            shuffled(unit.target, seeded(plan, "shuffle_target", identity)))


def e2(unit, opponents, plan, identity):
    cfg = plan["algorithm"]
    u, b = unit.u.clone().requires_grad_(), unit.b.clone().requires_grad_()
    s = unit.s
    g_source = loss_grad(ce(central(unit.source, s, u, b), unit.y).mean(), u, b)
    reference = unit.equivalence["verified_target_reference_variance"]
    protect = var_loss(central(unit.target, s, u, b), reference, cfg)
    shuffled_source, shuffled_target = shuffled_graphs(unit, plan, identity)
    init = rademacher((len(u), 2), seeded(plan, "init", identity, 0), cfg["init_radius"])
    a_shuffled, _ = search(init, unit, shuffled_source, shuffled_target, unit.target_pairs, u, b, cfg)
    gradients = {"source_ce": g_source}
    for name, pool, a in (
        ("scda_full", unit.target, opponents["scale_0"]["a"]),
        ("global_perturbation", unit.target, opponents["global_0"]["a"]),
        ("random_feasible", unit.target, opponents["random_0"]["a"]),
        ("shuffled_size", shuffled_target, a_shuffled),
    ):
        dt = discrepancy(pool, s, u, b, a, unit.target_pairs, cfg)
        aux = loss_grad(cfg["lambda_dt"] * dt + protect, u, b)
        gradients[name] = g_source + aux
        if name == "scda_full":
            gradients["scda_auxiliary"] = aux
            source_dt_cosine = cosine(g_source, loss_grad(dt, u, b), cfg["eps"])
    return {
        "source_dt_effective_cosine": source_dt_cosine,
        "directions": {name: {"gradient": g, "updates": budgets_for_gradient(unit, g, cfg)}
                       for name, g in gradients.items()},
        "shuffled_opponent": a_shuffled,
    }


def state_predictions(unit, u, b):
    return {"target": central(unit.target, unit.s, u, b).detach(),
            "validation": central(unit.validation, unit.s, u, b).detach()}


def baseline(unit, status="original", reason=None):
    return {"status": status, "reason": reason, "prediction": {
        "target": unit.target.source_margin, "validation": unit.validation.source_margin},
        "snapshots": {}, "trajectory": [], "var_activated": False,
        "inner_seconds": 0.0, "total_seconds": 0.0}


def train(unit, method, plan, identity):
    started = perf_counter()
    cfg = plan["algorithm"]
    s = unit.s
    source = unit.source
    u, b = unit.u.clone().requires_grad_(), unit.b.clone().requires_grad_()
    optimizer = torch.optim.Adam((u, b), lr=cfg["lr"], weight_decay=0)
    a = None
    reference = None
    pool, pairs = None, None
    if method != "B1":
        if method == "B5":
            pool, pairs = source, unit.source_pairs
        elif method == "B4":
            source, pool = shuffled_graphs(unit, plan, identity)
            pairs = unit.target_pairs
        else:
            pool, pairs = unit.target, unit.target_pairs
        reference = (variance(central(pool, s, unit.u, unit.b)).item() if method == "B5"
                     else unit.equivalence["verified_target_reference_variance"])
        if reference <= 100 * cfg["eps"]:
            return baseline(unit, "fallback", "training_pool_reference_variance")
    use_opponent = method in E3_METHODS[2:]
    if use_opponent and method != "B2":
        shape = (len(u),) if method == "B3" else (len(u), 2)
        init_identity = identity[:2] if method == "B5" else identity
        a = rademacher(shape, seeded(plan, "init", init_identity, 0), cfg["init_radius"])
    random = np.random.default_rng(seeded(plan, "train_random", identity)) if method == "B2" else None
    trajectory, snapshots = [], {}
    inner_seconds = 0.0
    var_activated = False
    failed = None
    for step in range(cfg["outer_steps"]):
        optimizer.zero_grad(set_to_none=True)
        loss_s = ce(central(unit.source, s, u, b), unit.y).mean()
        dt = u.new_zeros(())
        guard = u.new_zeros(())
        diagnostic = {}
        try:
            if use_opponent:
                inner_started = perf_counter()
                if method == "B2":
                    a = rademacher((len(u), 2), int(random.integers(2**32)), cfg["rho"])
                    a, diagnostic = radial(a, unit, source, u, b, cfg)
                else:
                    a, diagnostic = search(a, unit, source, pool, pairs, u, b, cfg, method != "B6")
                inner_seconds += perf_counter() - inner_started
                dt = discrepancy(pool, s, u, b, a.detach(), pairs, cfg)
                with torch.no_grad():
                    diagnostic = {**diagnostic, **opponent_summary(pool, s, u, b, a, pairs, cfg)}
            pool_variance = None
            if reference is not None:
                m = central(pool, s, u, b)
                pool_variance = variance(m).item()
                if pool_variance <= 0 or not np.isfinite(pool_variance):
                    raise ArithmeticError("collapsed/nonfinite central margin variance")
                guard = var_loss(m, reference, cfg)
            var_activated |= guard.item() > 0
            outer = loss_s + cfg["lambda_dt"] * dt + guard
            if not torch.isfinite(outer):
                raise ArithmeticError("nonfinite outer loss")
            record = {"step": step, "source_ce": loss_s.item(), "dt": dt.item(),
                      "var_loss": guard.item(), "pool_variance": pool_variance,
                      "opponent": diagnostic}
            if step in cfg["snapshots"]:
                record["source_dt_effective_cosine"] = (
                    cosine(loss_grad(loss_s, u, b), loss_grad(dt, u, b), cfg["eps"])
                    if use_opponent else None)
                snapshots[str(step)] = {**record,
                                        "prediction": (baseline(unit)["prediction"] if step == 0
                                                       else state_predictions(unit, u, b)),
                                        "opponent_origin": ("random_draw" if method == "B2" else
                                                            "searched" if use_opponent else None),
                                        "u": u.detach().clone(), "b": b.detach().clone()}
            old_u, old_b = u.detach().clone(), b.detach().clone()
            outer.backward()
            if not torch.isfinite(u.grad).all() or not torch.isfinite(b.grad):
                raise ArithmeticError("nonfinite outer gradient")
            optimizer.step()
            with torch.no_grad():
                n = u.norm().item()
                if not np.isfinite(n) or n <= 0 or not torch.isfinite(b):
                    raise ArithmeticError("nonfinite/zero updated head")
                u.div_(n)
                record["head_step_norm"] = torch.cat((u - old_u, (b - old_b).reshape(1))).norm().item()
            trajectory.append(record)
        except ArithmeticError as err:
            failed = {"step": step, "reason": str(err)}
            break
    if failed is None:
        try:
            # Reuse the last opponent at the final head, rechecking feasibility.
            # This read-only snapshot introduces no extra search or random draw.
            final_step = cfg["outer_steps"]
            loss_s = ce(central(unit.source, s, u, b), unit.y).mean()
            pool_variance, guard = None, 0.0
            if reference is not None:
                m = central(pool, s, u, b)
                pool_variance = variance(m).item()
                if pool_variance <= 0 or not np.isfinite(pool_variance):
                    raise ArithmeticError("collapsed/nonfinite final central margin variance")
                guard = var_loss(m, reference, cfg).item()
            final = {"step": final_step, "source_ce": loss_s.item(), "dt": 0.0, "var_loss": guard,
                     "pool_variance": pool_variance, "opponent": {}, "source_dt_effective_cosine": None,
                     "opponent_origin": "last_opponent_rechecked_at_final_head" if use_opponent else None,
                     "prediction": state_predictions(unit, u, b),
                     "u": u.detach().clone(), "b": b.detach().clone()}
            if use_opponent:
                a, record = radial(a, unit, source, u, b, cfg, method != "B6")
                with torch.no_grad():
                    final["opponent"] = {**record, **opponent_summary(pool, s, u, b, a, pairs, cfg)}
                dt = discrepancy(pool, s, u, b, a, pairs, cfg)
                final["dt"] = dt.item()
                final["source_dt_effective_cosine"] = cosine(
                    loss_grad(loss_s, u, b), loss_grad(dt, u, b), cfg["eps"])
            snapshots[str(final_step)] = final
        except ArithmeticError as err:
            failed = {"step": cfg["outer_steps"], "reason": str(err)}
    prediction = (snapshots[str(cfg["outer_steps"])]["prediction"] if failed is None
                  else baseline(unit)["prediction"])
    return {"status": "trained" if failed is None else "failed", "failure": failed,
            "prediction": prediction, "snapshots": snapshots, "trajectory": trajectory,
            "var_activated": var_activated, "inner_seconds": inner_seconds,
            "total_seconds": perf_counter() - started}


def run_blind_unit(unit, plan, identity):
    if unit.fallback:
        methods = {name: baseline(unit, "original" if name == "B0" else "fallback", unit.fallback)
                   for name in E3_METHODS}
        if unit.fallback.startswith("target_"):
            for method in ("B1", "B5"):
                methods[method] = train(unit, method, plan, identity)
        return {
            "e0a": check_e0(unit, {}, plan, identity), "e1": {}, "e2": {},
            "e3": methods,
        }
    opponents = e1(unit, plan, identity)
    result = {"e0a": check_e0(unit, opponents, plan, identity), "e1": opponents,
              "e2": e2(unit, opponents, plan, identity), "e3": {"B0": baseline(unit)}}
    for method in E3_METHODS[1:]:
        result["e3"][method] = train(unit, method, plan, identity)
    if result["e3"]["B7"]["var_activated"]:
        result["e3"]["B1_var"] = train(unit, "B1_var", plan, identity)
    return result
