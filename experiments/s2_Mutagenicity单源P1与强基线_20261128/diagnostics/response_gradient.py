"""Label-free structural response of the binary P1 posterior to its token offsets."""

import math

import numpy as np
import torch
from scipy.special import logsumexp, softmax

from cela.adaptation import _fixed_parameters, _order_response
from cela.model import order_logits


def _metrics(b, eta, eta_norm, zero, adapted):
    b_norm = math.hypot(*b)
    linear = float(b @ eta)
    cosine = None
    if b_norm and eta_norm:
        cosine = float(np.clip((b / b_norm) @ (eta / eta_norm), -1., 1.))
    zero_log_odds = float(zero[1] - zero[0])
    adapted_log_odds = float(adapted[1] - adapted[0])
    return dict(b=b.tolist(), b_norm=b_norm, cosine=cosine, linear=linear,
                local_max=b_norm * eta_norm, actual=adapted_log_odds - zero_log_odds,
                zero_log_odds=zero_log_odds, adapted_log_odds=adapted_log_odds)


@torch.no_grad()
def analyze_traces(traces, eta, components):
    """Return graph and per-order derivatives at zero and changes at the supplied fit.

    Odds always mean log P(class 1) - log P(class 0). Graph odds use the
    arithmetic mean of the per-order posterior probabilities at each endpoint.
    Both outputs use the Euclidean norm in the supplied token coordinates.
    """
    traces = tuple(traces)
    if not traces:
        raise ValueError('Expected at least one order for this graph')
    if any(len(tr.prior_logits) != 2 for tr in traces):
        raise ValueError('Expected two classes for the P1 binary log odds')
    if any(len(tr.true_j) != len(traces[0].true_j) for tr in traces):
        raise ValueError('All orders of a graph must have the same edge count')
    eta, ids = _fixed_parameters(torch.as_tensor(eta, dtype=torch.float64),
                                 torch.as_tensor(components))
    zero_eta = np.zeros_like(eta)
    eta_norm = math.hypot(*eta)
    rows, before, after, gradients = [], [], [], []
    for tr in traces:
        source, _, pair_response = _order_response(tr, zero_eta, ids)
        # The core returns the gradient of log(P0/P1) for the ordered pair (0,1).
        b = -pair_response[0]
        fitted = (order_logits(tr, eta, ids).log_softmax(0).cpu().numpy()
                  if eta_norm else source)
        before.append(source)
        after.append(fitted)
        gradients.append(b)
        rows.append(_metrics(b, eta, eta_norm, source, fitted))

    before = np.stack(before)
    log_sums = logsumexp(before, axis=0)
    # With q_c = mean_i p_ic, differentiating log(q1/q0) gives weight
    # p_i0*p_i1/(K*q0*q1) for the order gradient. These weights need not sum to one.
    # Each column softmax subtracts its largest log probability before summing.
    # This preserves the relative order weights even when log(K) is below an
    # ulp of a saturated class tail. Split 1/q0/q1 using q0 + q1 = 1.
    by_order = softmax(before, axis=0)
    probabilities = np.exp(before)
    weights = probabilities[:, 0] * by_order[:, 1] + probabilities[:, 1] * by_order[:, 0]
    b_graph = weights @ np.stack(gradients)
    graph = _metrics(b_graph, eta, eta_norm, log_sums, logsumexp(after, axis=0))
    return graph, rows
