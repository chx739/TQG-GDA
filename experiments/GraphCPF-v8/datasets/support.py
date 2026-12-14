"""Authenticate NCI1 sparse edge lists, and construct a matching fresh support for PROTEINS."""

from types import SimpleNamespace
from scipy.sparse import csr_matrix
from registry import P, WORK, np, old_key, source_key, require, regular, sha
from common import error, json, OLD
from network import candidates, affinity, absorption, fuse
from transfer import cross, expit, pair_key
from scipy.special import logit


def archived_json(key):
    data = regular(WORK / key).read_bytes()
    require(sha(data) == P["assets"][key], key)
    return json.loads(data)


def checked_row(i, s, t, src, tgt):
    key = old_key(i, s, t)
    row = archived_json(key)
    require(
        [row[k] for k in ("seed", "source", "target", "source_ids", "ids", "source_model_sha256")]
        == [i, s, t, src, tgt, P["assets"][source_key(i, s)]],
        "blind identity",
    )
    require(s != t and not set(src) & set(tgt))
    m = np.array(row["margin"]["C"])
    temp = m / row["temperature"]
    d = row["delta"]
    require(d == row["diagnostics"]["prior"]["delta"] and abs(d) <= np.log(3) / 2 + 1e-15)
    for name, margin in (("C", m), ("C_T", temp), ("Prior-D", temp + d)):
        require(margin.shape == (len(tgt),) and np.isfinite(margin).all())
        error(expit(margin), row["prob"][name], 1e-12, True)
    lp = archived_json(key[:-4] + "lp")
    require(len(lp) == row["diagnostics"]["lp_pairs"] and np.isfinite(np.asarray(lp)).all())
    quality = {}
    for a, b, q, mass, cap, v, gap in lp:
        require(a < b and (a, b) not in quality and 0 <= q <= 1 + 1e-10 and max(v, gap) <= 1e-8)
        quality[a, b] = SimpleNamespace(quality=q)
    return row, quality


def matrix(rows, shape, symmetric):
    a = np.asarray(rows, float).reshape(-1, 3)
    u, v = a[:, :2].astype(int).T
    require(
        np.array_equal(a[:, :2], np.column_stack((u, v))) and ((a[:, 2] > 0) & (a[:, 2] <= 1 + 1e-10)).all()
    )
    mat = csr_matrix((a[:, 2], (u, v)), shape=shape)
    require(mat.nnz == len(rows))
    if symmetric:
        require(not mat.diagonal().any() and not mat.multiply(mat.T).nnz)
        mat = mat + mat.T
    return mat


def restore_support(i, s, t, h, g, sc, base, fwd, fixture=None):
    row, q = checked_row(i, s, t, h.ids, g.ids) if fixture is None else fixture
    geo = candidates(h.ids, g.ids, h.evidence, g.evidence, sc[:2])[0][0]
    require(
        set(geo.keys()) == set(q) and row["temperature"] == base.temperature,
        "candidate or temperature drift",
    )
    error(sc, row["diagnostics"]["scales"], absolute=True)
    m = np.array(row["margin"]["C"])
    d = row["delta"]
    audit = {"C_forward": error(m, fwd.m, 1e-6, True)}
    if fwd.d is not None:
        audit["prior_replay"] = error(d, fwd.d, 1e-12, True)
    A = []
    for j, (name, k) in enumerate(zip(("ts", "tt"), affinity(geo, q))):
        a = matrix(row[name], k.shape, j == 1)
        diff = k - a
        audit["QK_" + name] = error(diff.data, np.zeros(diff.nnz), 1e-12, True)
        A.append(a)
    if fixture is None:
        prior = row["diagnostics"]["prior"]
        delta = 0.0
        if not prior["fallback"]:
            pi = np.clip(
                (np.mean(row["prob"]["C_T"]) - prior["f"]) / (prior["r"] - prior["f"]), 1e-4, 1 - 1e-4
            )
            delta = 0.5 * np.clip(logit(pi) - logit(prior["pi_s"]), -np.log(3), np.log(3))
        audit["half_prior"] = error(d, delta, 1e-12, True)
        # No label access: remove TT continuation from archived total absorption.
        c = np.asarray(row["prob"]["C"])
        h0, z = np.asarray(row["h"]), np.asarray(row["z"])
        s_mass = A[0].sum(1).A1
        alpha = 0.9 / (1 + s_mass + A[1].sum(1).A1)
        one = fuse(c, alpha * s_mass, z - alpha * (A[1] @ z))
        audit["OneHop_blind"] = error(one, row["prob"]["OneHop"], 1e-10, True)
        audit["Damp_blind"] = error(fuse(c, h0, z, 0.5), row["prob"]["Damp"], 1e-10, True)
    return SimpleNamespace(
        m=m,
        temp=m / base.temperature,
        d=d,
        relation=np.array(row["margin"]["Relation"]),
        p={k: np.asarray(row["prob"][k]) for k in OLD},
        h=np.array(row["h"]),
        z=np.array(row["z"]),
        K=affinity(geo),
        Q=affinity(geo, q, q_only=True),
        A=A,
        audit=audit,
    )


def fresh_support(pool, h, g, sc, fwd, y):
    # Solve every primary pair. V8 cross() subsequently checks the sealed geometry
    # against a separate canonical 32+32 LP replay, then solves only the TS fill.
    r, _, _ = cross(pool, g, h, sc, None)
    r.audit = {"construction": r.audit}
    r.m, r.temp, r.d, r.relation = fwd.m, fwd.temp, fwd.d, g.margin
    a = absorption(*r.A, y, cross_check=True)
    r.h, r.z = a.h, a.z
    c = expit(r.m)
    r.p = {
        "C": c,
        "OneHop": fuse(c, a.one_h, a.one_z),
        "Damp": fuse(c, a.h, a.z, 0.5),
        "Prior-D": expit(r.temp + r.d),
    }
    for k, q, a in zip(r.K, r.Q, r.A):
        diff = k.multiply(q) - a
        error(diff.data, np.zeros(diff.nnz), 1e-12, True)
    return r


def fixture_archive(r, h, g, sc, base):
    """Generate a historical-format blind record from synthetic predictions only."""
    geo = candidates(h.ids, g.ids, h.evidence, g.evidence, sc[:2])[0][0]
    row = dict(
        margin=dict(C=r.m, Relation=g.margin),
        prob=r.p,
        temperature=base.temperature,
        delta=r.d,
        h=r.h,
        z=r.z,
        diagnostics=dict(scales=sc),
    )
    q = {}
    for j, (name, edges, domain) in enumerate((("ts", geo.ts, h), ("tt", geo.tt, g))):
        row[name] = []
        for u, v, _ in edges:
            q[pair_key(g.ids[u], domain.ids[v])] = SimpleNamespace(quality=float(r.Q[j][u, v]))
            a = float(r.A[j][u, v])
            if a > 0:
                row[name].append([u, v, a])
    return json.loads(json.dumps(row, default=lambda a: a.tolist(), allow_nan=False)), q
