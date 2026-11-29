"""Binary L=1 oracle with frozen source parameters and eight posterior-averaged orders."""

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp, softmax

from cela.adaptation import N_TOKENS, _helmert


N_ORDERS = 8
BASIS = _helmert(N_TOKENS)


def freeze_order(trace):
    """Return source log(P1/P0) and per-step log token probabilities [step,class,token]."""
    prior, scores, masses, observed_group = (
        tensor.detach().cpu().numpy()
        for tensor in (trace.prior_logits, trace.a, trace.log_w, trace.true_k)
    )
    prior, scores, masses = (np.asarray(a, dtype=np.float64) for a in (prior, scores, masses))
    if (prior.shape != (2,) or masses.ndim != 3 or masses.shape[2] != N_TOKENS
            or scores.shape != (*masses.shape[:2], 2) or observed_group.shape != masses.shape[:1]):
        raise ValueError("Expected two classes and ten tokens in a frozen trace")
    # The observed-edge log mass is class independent. Centering the class
    # scores on the observed group cancels the remaining observed-edge term.
    time = np.arange(len(scores))
    scores = scores - scores[time, observed_group, None, :]
    token = logsumexp(masses[..., None] + scores[:, :, None, :], axis=1)
    normalizer = logsumexp(token, axis=1)
    zero = prior[1] - prior[0] + (normalizer[:, 0] - normalizer[:, 1]).sum()
    log_rho = (token - normalizer[:, None, :]).transpose(0, 2, 1)
    return float(zero), np.ascontiguousarray(log_rho)


def _eta_array(eta):
    eta = np.asarray(eta, dtype=np.float64)
    if eta.shape != (N_TOKENS,) or not np.isfinite(eta).all():
        raise ValueError("Expected ten finite shared token offsets")
    return eta


class PackedOrders:
    """One frozen graph panel. The step array is packed in graph/order/time order."""

    def __init__(self, zero_log_odds, log_rho, lengths):
        self.zero = np.asarray(zero_log_odds, dtype=np.float64)
        self.log_rho = np.ascontiguousarray(log_rho, dtype=np.float64)
        lengths = np.asarray(lengths)
        if (self.zero.ndim != 2 or self.zero.shape[0] == 0 or self.zero.shape[1] != N_ORDERS
                or not np.isfinite(self.zero).all() or lengths.shape != self.zero.shape
                or not np.issubdtype(lengths.dtype, np.integer) or (lengths < 0).any()
                or (lengths != lengths[:, :1]).any()):
            raise ValueError("Each graph requires eight finite source odds and matching order lengths")
        if self.log_rho.shape != (lengths.sum(), 2, N_TOKENS):
            raise ValueError("Packed step array disagrees with order lengths or class/token dimension")
        if not np.allclose(logsumexp(self.log_rho, axis=2), 0., rtol=0., atol=1e-9):
            raise ValueError("Each class requires a normalized log token distribution at each step")
        self.rho = np.exp(self.log_rho)
        self.step_order = np.repeat(np.arange(self.zero.size), lengths.ravel())

    def _odds(self, eta, *, gradient):
        eta = _eta_array(eta)
        # Common tilts cancel between both classes. At ordinary parameter
        # scales the two scans avoid materializing a [step,class,token] softmax.
        tilt = np.exp(eta - eta.max())
        moments = np.einsum("sck,k->sc", self.rho, tilt)
        if np.all(moments > 1e-260):
            change = np.log(moments[:, 0]) - np.log(moments[:, 1])
            derivative = (moments, tilt) if gradient else None
        else:
            # A global maximum can belong to a token absent at this step. Use
            # the largest supported tilt as a common origin for the two log-Ms.
            present = np.isfinite(self.log_rho).any(axis=1)
            origin = np.where(present, eta, -np.inf).max(axis=1)
            tilted = self.log_rho + (eta[None, :] - origin[:, None])[:, None, :]
            norm = logsumexp(tilted, axis=2)
            change = norm[:, 0] - norm[:, 1]
            derivative = (softmax(tilted, axis=2) if gradient else None)
        summed = np.bincount(self.step_order, weights=change, minlength=self.zero.size)
        return self.zero + summed.reshape(self.zero.shape), derivative

    def log_probs(self, eta):
        """Return both graph log posteriors, including representable saturated tails."""
        odds, _ = self._odds(eta, gradient=False)
        order_logp = np.stack([log_expit(-odds), log_expit(odds)], axis=2)
        logits = logsumexp(order_logp, axis=1)
        graph_odds = logits[:, 1] - logits[:, 0]
        return np.column_stack([log_expit(-graph_odds), log_expit(graph_odds)])

    def nll_grad(self, eta, labels):
        """Exact graph-mean supervised NLL and its ten-dimensional analytic derivative."""
        labels = np.asarray(labels)
        if labels.shape != (len(self.zero),) or not np.isin(labels, (0, 1)).all():
            raise ValueError("Expected one binary fit label per graph")
        sign = 2. * labels - 1.
        odds, derivative = self._odds(eta, gradient=True)
        signed = sign[:, None] * odds
        label_logp = log_expit(signed)
        error_prob = expit(-signed)
        graph_nll = math.log(N_ORDERS) - logsumexp(label_logp, axis=1)
        # Recover tiny positive NLLs when mean_o p_o(y) rounds to one.
        error_mean = error_prob.mean(axis=1)
        confident = error_mean < .5
        graph_nll[confident] = -np.log1p(-error_mean[confident])
        # d[-log mean_o p_o(y)]/d odds_o. The softmax across orders also
        # handles a graph for which every observed-label probability underflows.
        order_weight = (softmax(label_logp, axis=1) * error_prob
                        * (-sign[:, None] / len(labels)))
        weight = order_weight.ravel()[self.step_order]
        if isinstance(derivative, tuple):
            moments, tilt = derivative
            coeff = weight[:, None] / moments
            coeff[:, 1] *= -1
            grad = tilt * np.einsum("sc,sck->k", coeff, self.rho)
        else:
            grad = np.einsum("s,sk->k", weight, derivative[:, 0] - derivative[:, 1])
        return float(graph_nll.mean()), grad - grad.mean()


def fit_oracles(fit_cache, fit_labels, hat_eta, *, seed, max_iter=250):
    """Select local solutions using only supervised fit-panel NLL in each domain."""
    if max_iter < 1:
        raise ValueError("Expected a positive optimizer iteration budget")
    labels = np.asarray(fit_labels)
    hat = _eta_array(hat_eta)
    hat = hat - hat.mean()
    radius = float(np.linalg.norm(hat))
    zero = np.zeros(N_TOKENS)
    _, grad0 = fit_cache.nll_grad(zero, labels)
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(2, BASIS.shape[1])) @ BASIS.T
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def solve(starts, sphere):
        records = []
        for name, initial in starts:
            initial_value, _ = fit_cache.nll_grad(initial, labels)
            result = None
            if sphere and radius == 0.:
                candidate = zero
            else:
                scale = radius if sphere else 1.

                def objective(coord):
                    nll, grad = fit_cache.nll_grad(scale * (BASIS @ coord), labels)
                    return nll, scale * (grad @ BASIS)

                coord = (initial @ BASIS) / scale
                if sphere:
                    result = minimize(
                        objective, coord, jac=True, method="SLSQP",
                        constraints=[dict(type="eq", fun=lambda x: float(x @ x - 1.),
                                          jac=lambda x: 2. * x)],
                        options=dict(maxiter=max_iter, ftol=1e-13),
                    )
                else:
                    result = minimize(
                        objective, coord, jac=True, method="L-BFGS-B",
                        options=dict(maxiter=max_iter, gtol=1e-9, ftol=1e-14, maxls=40),
                    )
                candidate = scale * (BASIS @ result.x)
                if sphere and np.isfinite(candidate).all() and np.linalg.norm(candidate) > 0.:
                    candidate *= radius / np.linalg.norm(candidate)
            # Include the feasible initialization in the comparison, including
            # when a local solver terminates with a line-search or budget error.
            feasible = (np.isfinite(candidate).all()
                        and (not sphere or radius == 0. or np.linalg.norm(candidate) > 0.))
            value = fit_cache.nll_grad(candidate, labels)[0] if feasible else math.inf
            use_initial = not np.isfinite(value) or initial_value < value
            eta = initial if use_initial else candidate
            value, grad = fit_cache.nll_grad(eta, labels)
            norm = float(np.linalg.norm(eta))
            stationary = grad.copy()
            if sphere:
                if radius:
                    unit = eta / norm
                    stationary -= (grad @ unit) * unit
                else:
                    stationary[:] = 0.
            accuracy = float(np.mean(fit_cache.log_probs(eta).argmax(axis=1) == labels))
            records.append(dict(
                start=name, initial_eta=initial.tolist(), initial_fit_nll=initial_value,
                eta=eta.tolist(), eta_norm=norm, fit_nll=value, fit_accuracy=accuracy,
                selected_point="initial" if use_initial else "endpoint",
                iterations=int(result.nit) if result is not None else 0,
                objective_evaluations=int(result.nfev) if result is not None else 0,
                solver_success=bool(result.success) if result is not None else True,
                status_code=int(result.status) if result is not None else 0,
                stop=str(result.message) if result is not None else "singleton feasible set",
                grad_norm=float(np.linalg.norm(grad)),
                stationary_grad_norm=float(np.linalg.norm(stationary)),
                radius_error=abs(norm - radius) if sphere else None,
                center_error=float(abs(eta.mean())),
            ))
        best = min(records, key=lambda row: row["fit_nll"])
        return dict(**best, starts=records)

    if radius:
        sphere_starts = [("hat", hat), ("minus_hat", -hat)]
        if np.linalg.norm(grad0) > 0.:
            descent = -radius * (grad0 / np.linalg.norm(grad0))
            sphere_starts.extend([("zero_descent", descent), ("minus_zero_descent", -descent)])
        sphere_starts.append(("random", radius * directions[0]))
    else:
        sphere_starts = [("zero_radius", zero)]
    sphere = solve(sphere_starts, sphere=True)
    free_starts = [("zero", zero), ("hat", hat), ("best_sphere", np.array(sphere["eta"])),
                   ("random", max(1., radius) * directions[1])]
    free = solve(free_starts, sphere=False)
    return dict(sphere=sphere, unrestricted=free)
