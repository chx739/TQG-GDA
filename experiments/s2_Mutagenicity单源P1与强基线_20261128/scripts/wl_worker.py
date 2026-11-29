"""Isolated sklearn source trainer. Only its serialized source request is an input."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import scipy
from scipy.optimize import least_squares, minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

# -I intentionally excludes the script directory from the search path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wl import MODEL_VERSION, WLFeatures, _logp, project_counts


def _matrix(counts, sizes, normalization):
    columns, values, offsets = [], [], [0]
    for row in counts:
        idx, vals = project_counts(row, sizes, normalization)
        columns.extend(idx)
        values.extend(vals)
        offsets.append(len(values))
    return csr_matrix((values, columns, offsets), shape=(len(counts), sum(sizes)), dtype=np.float64)


def platt(margins, y):
    """Fit positive-class sigmoid with Platt's binary target smoothing."""
    npos = int(np.sum(y))
    nneg = len(y) - npos
    targets = np.where(y == 1, (npos + 1.) / (npos + 2.), 1. / (nneg + 2.))
    bias = np.log(targets.mean() / (1. - targets.mean()))
    if np.all(margins == margins[0]):
        return dict(slope=0., intercept=float(bias))
    center = float(margins.mean())
    spread = float(margins.std()) or 1.
    x = (margins - center) / spread

    def objective(theta):
        z = theta[0] * x + theta[1]
        residual = expit(z) - targets
        nll = np.mean(targets * np.logaddexp(0., -z) + (1. - targets) * np.logaddexp(0., z))
        return nll, np.array([np.mean(residual * x), np.mean(residual)])

    solution = minimize(objective, np.array([0., bias]), method="L-BFGS-B", jac=True,
                        options=dict(gtol=1e-10, ftol=1e-14, maxiter=300))
    theta = solution.x
    # Finite smoothed targets yield a convex, differentiable NLL. A line search
    # can stop at machine precision; verify stationarity in standardized units.
    if np.linalg.norm(objective(theta)[1], ord=np.inf) > 1e-8:
        design = np.column_stack((x, np.ones_like(x)))

        def hessian(t):
            z = design @ t
            return design.T @ ((expit(z) * expit(-z))[:, None] * design) / len(y)

        theta = least_squares(lambda t: objective(t)[1], theta, jac=hessian,
                              gtol=1e-14, ftol=1e-14, xtol=1e-14).x
    if not np.isfinite(theta).all() or np.linalg.norm(objective(theta)[1], ord=np.inf) > 1e-8:
        raise RuntimeError("source OOF Platt fit did not reach a stationary point")
    slope = float(theta[0] / spread)
    return dict(slope=slope, intercept=float(theta[1] - slope * center))


def _candidates(cfg):
    if (cfg["classifier"] != "binary_linear_kernel_c_svm" or cfg["class_weight"] is not None
            or cfg["calibration"] != "source_training_oof_platt" or cfg["folds"] != 5
            or not cfg["use_bond_types"] or sorted(cfg["heights"]) != [1, 2, 3, 4]
            or sorted(cfg["C"]) != [0.1, 1, 10] or sorted(cfg["normalizations"]) != ["l2", "raw"]
            or cfg["l2_norm_scope"] != "full_signature_counts_before_source_projection"
            or cfg["selection"] != "min_source_validation_nll"
            or cfg["tie_order"] != ["lower_height", "lower_C", "l2_first"]):
        raise ValueError("WL configuration differs from the registered P1 protocol")
    return [(h, c, norm) for h in sorted(cfg["heights"]) for c in sorted(cfg["C"])
            for norm in ("l2", "raw")]


def params(key):
    h, c, norm = key
    return dict(height=h, C=c, normalization=norm)


def _fits(features, train_counts, query_counts, y, candidates):
    for h in sorted({h for h, _, _ in candidates}):
        sizes = features.sizes(h)
        for norm in ("l2", "raw"):
            train = _matrix(train_counts, sizes, norm)
            query = _matrix(query_counts, sizes, norm)
            # The explicit feature dot product is the bond-aware WL subtree kernel.
            gram = (train @ train.T).toarray()
            for key in (key for key in candidates if (key[0], key[2]) == (h, norm)):
                clf = SVC(kernel="precomputed", C=key[1], class_weight=None).fit(gram, y)
                if clf.classes_.tolist() != [0, 1] or clf.fit_status_ != 0:
                    raise RuntimeError("SVM solver failed or changed binary margin orientation")
                # Binary SVC exports signed coefficients for its classes_[1] direction.
                weights = np.asarray(train[clf.support_].T @ clf.dual_coef_[0]).ravel()
                intercept = float(clf.intercept_[0])
                yield key, weights, intercept, np.asarray(query @ weights).ravel() + intercept


def _write(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def fit(request, root):
    start = monotonic()
    cfg, seed = request["config"], request["seed"]
    pre, roles = request["preprocessing"], request["roles"]
    candidates = _candidates(cfg)
    hmax = max(cfg["heights"])
    train, val = roles["train"]["graphs"], roles["val"]["graphs"]
    y = np.asarray(roles["train"]["labels"], dtype=np.int64)
    yval = np.asarray(roles["val"]["labels"], dtype=np.int64)
    if np.bincount(y, minlength=2).min() < cfg["folds"]:
        raise ValueError("each source-training class needs at least five graphs for P1 OOF calibration")
    folds = StratifiedKFold(n_splits=cfg["folds"], shuffle=True, random_state=seed)
    fold_audit = []
    oof = {key: np.full(len(y), np.nan) for key in candidates}
    for fit_ix, test_ix in folds.split(np.zeros(len(y)), y):
        fold_train = [train[i] for i in fit_ix]
        features, fit_counts = WLFeatures.fit(fold_train, hmax)
        test_counts = [features.count(train[i]) for i in test_ix]
        for key, _, _, margins in _fits(features, fit_counts, test_counts, y[fit_ix], candidates):
            oof[key][test_ix] = margins
        fold_audit.append(dict(train_ids=[train[i]["id"] for i in fit_ix],
                               heldout_ids=[train[i]["id"] for i in test_ix],
                               atom_values=features.atom_values, feature_counts_by_round=features.sizes(hmax),
                               observed_bond_values=sorted({b for g in fold_train for _, _, b in g["bonds"]})))

    if any(not np.isfinite(m).all() for m in oof.values()):
        raise RuntimeError("a source OOF margin is missing or nonfinite")
    calibrators = {key: platt(oof[key], y) for key in candidates}
    features, fit_counts = WLFeatures.fit(train, hmax)
    if features.atom_values != pre["node_values"]:
        raise ValueError("full-source WL atom vocabulary differs from the source checkpoint")
    val_counts = [features.count(graph) for graph in val]
    best, best_order = None, None
    records = {}
    for key, weights, intercept, margins in _fits(features, fit_counts, val_counts, y, candidates):
        sigmoid = calibrators[key]
        val_logp = _logp(sigmoid["slope"] * margins + sigmoid["intercept"])
        nll = float(-val_logp[np.arange(len(yval)), yval].mean())
        if not np.isfinite(nll):
            raise RuntimeError("WL validation NLL is nonfinite")
        records[key] = dict(**params(key), validation_nll=nll, platt=sigmoid, oof_margins=oof[key].tolist())
        order = (nll, key[0], key[1], key[2] != "l2")
        if best_order is None or order < best_order:
            best_order = order
            best = dict(version=MODEL_VERSION, preprocessing=pre, selected=params(key), seed=seed,
                        features=features.state(key[0]), weights=weights.tolist(), intercept=intercept,
                        platt=sigmoid, validation_nll=nll)

    path = root / "wl_model.json"
    _write(path, best)
    audit = dict(version=MODEL_VERSION, seed=seed, config=cfg,
                 sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
                 train_ids=[g["id"] for g in train], validation_ids=[g["id"] for g in val],
                 positive_margin_class=pre["class_values"][1], class_values=pre["class_values"],
                 bond_index_to_tu_value=pre["edge_values"], fold_splitter="StratifiedKFold(shuffle=True)",
                 platt_targets="(n_pos+1)/(n_pos+2) for positive, 1/(n_neg+2) for negative",
                 folds=fold_audit, candidates=[records[key] for key in candidates],
                 selected=best["selected"], validation_nll=best["validation_nll"],
                 feature_counts_by_round=features.sizes(best["selected"]["height"]),
                 calibrator_fit_role="source_train_oof", selection_role="source_validation",
                 checkpoint_sha256=sha256(path.read_bytes()).hexdigest(), training_seconds=monotonic()-start)
    _write(root / "wl_audit.json", audit)


if __name__ == "__main__":
    fit(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2]))
