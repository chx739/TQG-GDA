"""Post-freeze diagnostics for one ordered target. No persistence or label loading.

Unless suffixed _pp, all gains, masses and rates in this module are fractions.
Undefined conditional ratios are None. Their integer or mass denominators are
retained alongside them. Fine-grained rows belong to the private score ledger.
"""

from collections import Counter
from math import fsum, isfinite

import numpy as np


def require(condition, what):
    if not condition:
        raise ValueError(what)


def close(x, y, what):
    require(abs(x - y) <= 1e-8, what)


def ratio(num, den):
    return num / den if den else None


def count(mask):
    return int(np.count_nonzero(mask))


def changes(y, before, after, mask):
    """Exact binary changes. The additive contribution always uses all graphs."""
    changed = mask & (before != after)
    c, d = count(changed & (after == y)), count(changed & (before == y))
    require(c + d == count(changed), "nonbinary change")
    return dict(n_subset=count(mask), flips=c + d, corrected=c, damaged=d,
                net=c - d, within=ratio(c - d, count(mask)),
                flip_rate=ratio(c + d, count(mask)), contribution=(c - d) / len(y))


def _matched(action, q, correct, mass):
    """Reconstruct target effects from row masses, never from a source class."""
    ng = len(q)
    require(mass.shape == (ng, 3) and np.isfinite(mass).all() and (mass >= 0).all(),
            "bad matched rows")
    # Caller has multiplied rows by n. The three columns are real -, real +, null.
    require(np.max(abs(mass.sum(axis=1) - (q != 0))) <= 1e-8, "non-unit target row")
    real, null = mass[:, :2].sum(axis=1), mass[:, 2]
    r, u = float(real.mean()), float(null.mean())
    close(r, action["R"], "real matched mass")
    close(u, action["U"], "null matched mass")
    gs = action["Wpos"]
    gt, gd = real[correct].sum() / ng, null[correct].sum() / ng
    real_error = 2 * (gt - gs)
    close(action["delta"] - action["B"], real_error + 2 * gd, "gain decomposition")
    close(action["delta"] - action["S"], real_error + 2 * gd + 2 * action["mpos"],
          "deduction decomposition")
    row = dict(R=r, U=u, source_correct_mass=gs, target_correct_mass=gt,
               null_correct_mass=gd, p_source=ratio(gs, r), p_target=ratio(gt, r),
               p_null=ratio(gd, u), real_error=real_error, null_cost=2 * gd,
               deduction=2 * action["mpos"], sign_error_B=action["B"] * action["delta"] < 0,
               sign_error_S=action["S"] * action["delta"] < 0)
    # Use separate tests for each sign so subnormal products cannot vanish.
    s_sign, t_sign = np.sign(2 * gs - r), np.sign(2 * gt - r)
    row.update(reversal=r > 0 and s_sign * t_sign < 0,
               neutral=r > 0 and s_sign * t_sign == 0)
    R, S, T = (np.zeros((2, 2)) for _ in range(3))
    for b, direction in enumerate((-1, 1)):
        hit = q == direction
        suffix = "mp"[b]
        row["flips_" + suffix] = count(hit)
        row["corrected_" + suffix] = count(hit & correct)
        row["null_" + suffix] = null[hit].sum() / ng
        row["null_correct_" + suffix] = null[hit & correct].sum() / ng
        for a in range(2):
            cell = "mp"[a] + suffix
            R[a, b] = mass[hit, a].sum() / ng
            S[a, b] = action["Gs_" + cell]
            T[a, b] = 2 * mass[hit & correct, a].sum() / ng - R[a, b]
            row["R_" + cell] = R[a, b]
            row["Gs_" + cell] = S[a, b]
            row["Gt_" + cell] = T[a, b]
            row["source_rate_" + cell] = ratio(S[a, b], R[a, b])
            row["target_rate_" + cell] = ratio(T[a, b], R[a, b])
            row["error_" + cell] = T[a, b] - S[a, b]
    close((T - S).sum(), real_error, "quadrant error")
    for name, mask in (("same", np.eye(2, dtype=bool)), ("opposite", ~np.eye(2, dtype=bool))):
        row[name + "_mass"] = R[mask].sum()
        row[name + "_source"] = S[mask].sum()
        row[name + "_target"] = T[mask].sum()
    row["opposite_share"] = ratio(row["opposite_mass"], r)
    close(action["B"] - action["B_label"], 2 * row["opposite_source"], "label transfer")
    if not row["opposite_mass"]:
        close(action["S"], action["S_label"], "same-direction transfer")
    source, target = R.sum(1), R.sum(0)
    missing = target[source == 0].sum()
    row.update(missing_share=ratio(missing, r), composition=None, conditional=None)
    for j in range(2):
        row["missing_" + "mp"[j]] = ratio(target[j] if not source[j] else 0, r)
    if r and not missing:
        u_rate = np.divide(S.sum(1), source, out=np.zeros(2), where=source > 0)
        v_rate = np.divide(T.sum(0), target, out=np.zeros(2), where=target > 0)
        row["composition"] = ((target - source) / r) @ u_rate
        row["conditional"] = (target / r) @ (v_rate - u_rate)
        close((row["composition"] + row["conditional"]) * r, real_error, "direction split")
    return row


def _candidate_errors(groups, emit):
    """Average within each eligible group first. Keep sign table denominators."""
    filters = dict(all=lambda a: True, flips=lambda a: a["F"] > 0,
                   possible=lambda a: a["H"] > 0, positive=lambda a: a["S"] > 0,
                   selected=lambda a: a["chosen"])
    for name, include in filters.items():
        for field in ("B", "S"):
            sums = Counter()
            for pi, actions in groups:
                candidates = [a for a in actions[1:] if include(a)]
                if not candidates:
                    continue
                sums["groups"] += 1
                sums["group_mass"] += pi
                weight = pi / len(candidates)
                for a in candidates:
                    err = a[field] - a["delta"]
                    sums["count"] += 1
                    sums["error"] += weight * err
                    sums["absolute"] += weight * abs(err)
                    sums["flip_mass"] += weight * a["F"]
                    cell = "mzp"[int(np.sign(a[field])) + 1] + "mzp"[int(np.sign(a["delta"])) + 1]
                    sums["n_" + cell] += 1
                    sums["pi_" + cell] += weight
                    sums["piF_" + cell] += weight * a["F"]
            data = {k: sums[k] for k in ("groups", "group_mass", "count", "flip_mass")}
            for key in ("error", "absolute"):
                data["sum_" + key] = sums[key]
                data[key] = ratio(sums[key], sums["group_mass"])
            for prefix in ("n_", "pi_", "piF_"):
                for i in "mzp":
                    for j in "mzp":
                        data[prefix + i + j] = sums[prefix + i + j]
            emit("candidate_errors", subset=name, estimator=field, **data)


def _support(fold, emit):
    records = fold["support"]
    require(sorted(a["k"] for a in records) == list(range(7)), "source support keys")
    for a in records:
        n, e, i, c, d = (a[key] for key in ("ns", "E", "I", "C", "D"))
        require(n > 0 and 0 <= c <= e <= n and 0 <= d <= n - e and i == c + d
                and i == a["I_minus"] + a["I_plus"] and a["J"] == a["J_minus"] + a["J_plus"],
                "source support counts")
        keys = ("k", "ns", "E", "I", "C", "D", "I_minus", "I_plus", "J", "J_minus", "J_plus",
                "target_gap_pp", "source_gap_pp", "coef", "endpoint_rms")
        emit("source_support", **{k: a.get(k) for k in keys}, net=c - d, flip_rate=i / n,
             repair_among_flips=ratio(c, i), repair_among_errors=ratio(c, e),
             damage_among_correct=ratio(d, n - e), empty_I=not i, empty_J=not a["J"])
        if a["k"] == 0 and "union_count" in a:
            emit("source_overlap", **{k: v for k, v in a.items()
                                      if k.startswith(("hist", "jaccard_", "union_"))})


def _reason(actions, tie):
    for field, reason in (("F", "no_flip"), ("H", "unsupported"), ("B", "weak"),
                          ("S", "deducted")):
        if max(a[field] for a in actions) <= 0:
            return reason
    return "tie" if max(a["S"] for a in actions) <= tie else "accepted"


def _fold(y, key, fold, reference, label_fold, tie, emit):
    n = len(y)
    z = np.asarray(fold["logits"], dtype=float)
    group, selected = np.asarray(fold["group"]), np.asarray(fold["selected"])
    require(z.shape == (n, 7) and np.isfinite(z).all() and group.shape == selected.shape == (n,)
            and np.isin(group, [0, 1, 2]).all() and np.isin(selected, np.arange(7)).all(),
            "fold structure")
    zero = z[:, 0]
    final = z[np.arange(n), selected]
    proposal = (zero >= 0) != (final >= 0)
    require(np.array_equal(proposal, fold["proposal"]), "proposal disagrees with action")
    _support(fold, emit)
    default = key == "S01"
    standard = key not in {"S07", "S08", "S11", "S13", "S14", "S15", "S18", "S19"}
    groups, totals = [], Counter()
    if default:
        mass = np.asarray(fold["matched"], dtype=float) * n
        require(mass.shape == (n, 7, 3), "matched shape")
        individual = mass[np.arange(n), selected, 2][proposal]
        quantiles = np.quantile(individual, [0, .1, .5, .9, 1]) if individual.size else [None] * 5
        emit("proposal_null", count=len(individual), minimum=quantiles[0], p10=quantiles[1],
             p50=quantiles[2], p90=quantiles[3], maximum=quantiles[4])
    by_group = {(a["g"], a["k"]): a for a in fold["actions"]}
    active_groups = sorted(set(group.tolist()))
    require(len(by_group) == len(fold["actions"]) and
            set(by_group) == {(g, k) for g in active_groups for k in range(7)}, "group action keys")
    for g in range(3):
        hit = group == g
        ng, pi = count(hit), count(hit) / n
        emit("group_sizes", g=g, ng=ng, pi=pi)
        if not ng:
            continue
        base = z[hit, 0] >= 0
        choice = int(selected[hit][0])
        require((selected[hit] == choice).all(), "multiple choices in one group")
        rows = []
        reverse = 0.
        for k in range(7):
            a = by_group[g, k]
            require(ng == a["ng"] and bool(a["chosen"]) == (choice == k), "chosen action")
            after = z[hit, k] >= 0
            q = after.astype(int) - base.astype(int)
            correct = (q != 0) & (after == y[hit])
            c, d = count(correct), count(q) - count(correct)
            close((c + d) / ng, a["F"], "flip rate")
            row = dict(a, C_target=c, D_target=d, delta=(c - d) / ng, net=c - d, pi=pi,
                       p_target=ratio(c, c + d))
            if standard:
                F, U, R, wp, mp, mw = (a[f] for f in ("F", "U", "R", "Wpos", "mpos", "mW"))
                require(all(isfinite(v) and v >= 0 for v in (U, R, wp, mp, mw)), "negative mass")
                close(U + R, F, "group budget")
                close(2 * wp - F, a["B"], "source gain")
                close(a["B"] - 2 * mp, a["S"], "maximum deduction")
                close(F - 2 * U - 2 * mw, a["H"], "feasibility bound")
                require(a["S"] <= a["H"] + 1e-8, "score exceeds bound")
                if not a["I"]:
                    close(U, F, "no source support")
            if default and k:
                part = _matched(row, q, correct, mass[hit, k])
                emit("matched_mass", g=g, k=k, ng=ng, pi=pi, **part)
                reverse += part["opposite_mass"]
                totals["real_mass"] += pi * part["R"] / 6
                totals["opposite_mass"] += pi * part["opposite_mass"] / 6
                totals["real_cells"] += int(part["R"] > 0)
                for tag in ("reversal", "neutral"):
                    totals[tag + "_cells"] += int(part[tag])
                    totals[tag + "_mass"] += pi * part["R"] * part[tag] / 6
                if label_fold is not None:
                    other = next(b for b in label_fold["actions"] if (b["g"], b["k"]) == (g, k))
                    close(a["B_label"], other["B"], "same-plan label B")
                    close(a["S_label"], other["S"], "same-plan label S")
            fields = ("g", "k", "ng", "pi", "F", "U", "R", "Wpos", "mW", "mpos", "neff",
                      "neff_pos", "H", "B", "S", "score", "rank", "chosen", "gap_zero",
                      "gap_next", "I", "J", "iterations", "residual", "hard_error", "branch",
                      "C_target", "D_target", "net", "delta", "p_target", "B_label", "S_label")
            extra = {k: None for k in ("null_rate", "max_fraction", "max_positive_fraction",
                                        "positive_fraction", "all_null")}
            if a.get("U") is not None and a.get("R") is not None:
                extra.update(null_rate=ratio(a["U"], a["F"]), all_null=a["F"] > 0 and a["R"] == 0)
                if a.get("Wpos") is not None and a.get("mW") is not None:
                    extra.update(max_fraction=ratio(a["mW"], a["R"]),
                                 max_positive_fraction=ratio(a["mpos"], a["Wpos"]),
                                 positive_fraction=ratio(a["Wpos"], a["R"]))
                if k:
                    totals["null"] += pi * a["U"] / 6
            if k:
                totals["flip"] += pi * a["F"] / 6
            emit("group_actions", **{f: row.get(f) for f in fields}, **extra)
            rows.append(row)
        chosen = rows[choice]
        best = max(a["net"] for a in rows)
        pos = [a for a in rows[1:] if a["S"] > 0]
        reason, reachable = None, None
        if standard:
            expected = next(a["k"] for a in rows if max(b["S"] for b in rows) - a["S"] <= tie)
            require(choice == expected, "action order or tie mismatch")
            reason = _reason(rows, tie)
            totals[reason + "_groups"] += 1
            totals[reason + "_mass"] += pi
            reachable = max([0] + [a["net"] for a in pos])
            totals["reachable"] += reachable
            totals["possible"] += pi * max([0.] + [a["F"] for a in rows if a["H"] > 0])
        if default:
            groups.append((pi, rows))
            totals["no_reverse"] += int(not reverse)
            if label_fold is not None:
                different = int(choice != label_fold["selected"][hit][0])
                totals["label_changed"] += different
                if not reverse:
                    require(not different, "same-direction label choice")
            for family, candidates in (("all", rows[1:]), ("selected", [chosen] if choice else [])):
                totals[family + "_b_positive"] += sum(a["B"] > 0 for a in candidates)
                totals[family + "_deducted"] += sum(a["B"] > 0 >= a["S"] for a in candidates)
            totals["positive_" + str(len(pos))] += 1
            if len(pos) >= 2:
                totals["competition_groups"] += 1
                totals["competition_mass"] += pi
                for field in ("B", "S"):
                    err = fsum(a[field] - a["delta"] for a in pos) / len(pos)
                    totals[field + "_optimism"] += pi * (chosen[field] - chosen["delta"] - err)
        emit("group_policy", g=g, ng=ng, pi=pi, choice=choice, reason=reason,
             n_positive=len(pos), oracle_net=best, chosen_net=chosen["net"],
             positive_oracle_net=reachable, optimal=chosen["net"] == best)
        totals["all"] += pi * max(a["F"] for a in rows)
        totals["predicted"] += pi * chosen["S"]
        totals["oracle"] += best
        totals["optimal"] += int(chosen["net"] == best)
        if choice:
            totals["adopted_groups"] += 1
            totals["adopted_mass"] += pi
            totals[("loss", "tie", "win")[int(np.sign(chosen["net"])) + 1] + "_chosen"] += pi
        elif best > 0:
            totals["missed_groups"] += 1
            totals["missed_mass"] += pi
            totals["missed_net"] += best
    if default:
        _candidate_errors(groups, emit)
        extra = {k: totals[k] for k in ("real_mass", "real_cells", "opposite_mass", "reversal_mass",
                                        "reversal_cells", "neutral_mass", "neutral_cells", "no_reverse",
                                        "label_changed", "competition_mass", "competition_groups")}
        for j in range(7):
            extra["positive_" + str(j)] = totals["positive_" + str(j)]
        for field in ("B", "S"):
            extra[field + "_optimism"] = ratio(totals[field + "_optimism"], totals["competition_mass"])
        for family in ("all", "selected"):
            d, b = totals[family + "_deducted"], totals[family + "_b_positive"]
            extra.update({family + "_deducted": d, family + "_b_positive": b,
                          family + "_rate": ratio(d, b)})
        emit("selection_bias", **extra, groups=len(groups),
             changed_with_reverse=ratio(totals["label_changed"], len(groups) - totals["no_reverse"]),
             reversal_fraction=ratio(totals["reversal_cells"], totals["real_cells"]),
             reversal_mass_fraction=ratio(totals["reversal_mass"], totals["real_mass"]))
    c, d = count(proposal & ((final >= 0) == y)), count(proposal & ((final >= 0) != y))
    oracle, value, upper = totals["oracle"] / n, (c - d) / n, totals["all"]
    require(value <= oracle <= upper + 1e-8 and (c + d) / n <= upper + 1e-8
            and upper <= 1 + 1e-8, "oracle or coverage bound")
    if standard:
        require(c - d <= totals["reachable"] <= totals["oracle"]
                and max(totals["reachable"], c + d) / n <= totals["possible"] + 1e-8
                and totals["possible"] <= upper + 1e-8, "positive oracle bound")
    orig = reference["selected"]
    ref_proposal = np.asarray(reference["proposal"])
    ref_end = reference["logits"][np.arange(n), orig]
    comparable = key != "S12"
    diffs = selected != orig
    row = dict(V=value, V_star=oracle, V_plus=totals["reachable"] / n if standard else None,
               L_all=upper, L_possible=totals["possible"] if standard else None, L_chosen=(c + d) / n,
               groups=len(active_groups), predicted=totals["predicted"], corrected=c, damaged=d,
               regret=oracle - value, optimal_rate=totals["optimal"] / len(active_groups),
               exclusion_loss=(totals["oracle"] - totals["reachable"]) / n if standard else None,
               ordering_loss=(totals["reachable"] - c + d) / n if standard else None,
               selected_sum=fold["selected_sum"], selected_sq=fold["selected_sq"],
               selected_neff=fold["selected_neff"], null_rate=ratio(totals["null"], totals["flip"]),
               null_mass=totals["null"], flip_mass=totals["flip"],
               action_diff=count(diffs) / n if comparable else None,
               proposal_diff=count(proposal != ref_proposal) / n,
               class_diff=count((final >= 0) != (ref_end >= 0)) / n,
               extra_C=count(proposal & ~ref_proposal & ((final >= 0) == y)),
               extra_D=count(proposal & ~ref_proposal & ((final >= 0) != y)))
    if key in ("S18", "S19"):
        row["null_rate"] = row["null_mass"] = None
    if row["selected_sum"] is not None and row["selected_sq"] is not None:
        close(row["selected_neff"], ratio(row["selected_sum"] ** 2, row["selected_sq"]) or 0.,
              "pooled effective source count")
    for name in ("missed_groups", "missed_mass", "missed_net", "adopted_groups", "adopted_mass",
                 "loss_chosen", "tie_chosen", "win_chosen", "optimal"):
        row[name] = totals[name]
    for reason in ("no_flip", "unsupported", "weak", "deducted", "tie", "accepted"):
        for suffix in ("_groups", "_mass"):
            row[reason + suffix] = totals[reason + suffix] if standard else None
    emit("fold_policy", n=n, **row)
    return row, zero, final, proposal


def _auxiliary(seed, aux, w, t, raw, proposals, emit):
    n = len(t)
    original = np.where(proposals, raw, 0.).sum(axis=0) / np.maximum(1, proposals.sum(axis=0))
    index = np.arange(n)
    rng = np.random.default_rng([seed, 24, 6, 0])
    shuffled = index
    while n > 1 and np.any(shuffled == index):
        shuffled = rng.permutation(n)
    expected = {"S04": (w, np.where(w > 0, original, 0.)),
                "S05": (np.ones(n), raw.mean(axis=0)), "S06": (w[shuffled], t[shuffled]),
                "S10": (w, np.where(w > 0, np.where(t >= 0, 1., -1.), 0.))}
    for method, item in aux.items():
        weight, target = expected[method]
        require(np.array_equal(item["w"], weight) and np.array_equal(item["t"], target),
                "auxiliary endpoint pairing")
        both, either = count((w > 0) & (weight > 0)), count((w > 0) | (weight > 0))
        emit("auxiliary", method=method, overlap=both, union=either, jaccard=ratio(both, either),
             weight_sum=weight.sum(), endpoint_mse=ratio(weight @ (target ** 2), weight.sum()),
             default_mse=ratio(w @ (t ** 2), w.sum()))


def _default_subsets(y, pred, mask, b, cover, agree, none, conflict, zero_groups, emit):
    z0, z1 = pred["S00"].astype(float), pred["S01"].astype(float)
    h0, h1 = z0 >= 0, z1 >= 0
    different = mask & (h0 != b)
    subsets = {"selected": mask, "outside": ~mask, "no_proposal": none, "conflict": conflict,
               "both_groups_zero": none & zero_groups, "active_no_flip": none & ~zero_groups,
               "already_agree": mask & (h0 == b), "helpful": different & (b == y),
               "harmful": different & (b != y)}
    for subset, hit in subsets.items():
        row = changes(y, h0, h1, hit)
        emit("student_subsets", subset=subset, **row, sum_shift=(z1 - z0)[hit].sum(),
             mean_shift=ratio((z1 - z0)[hit].sum(), count(hit)),
             mean_abs_shift=ratio(abs(z1 - z0)[hit].sum(), count(hit)),
             follows=count(hit & (h1 == b)) if subset in ("helpful", "harmful") else None,
             follows_rate=ratio(count(hit & (h1 == b)), count(hit))
             if subset in ("helpful", "harmful") else None)
    for subset, hit in (("single", mask & ~agree), ("both", agree)):
        for same in (False, True):
            for good in (False, True):
                part = hit & ((h0 == b) == same) & ((b == y) == good)
                emit("cover_cells", subset=subset, same=same, beneficial=good, **changes(y, h0, cover, part))
    if "S04" in pred:
        h4 = pred["S04"] >= 0
        for subset in ("selected", "outside"):
            hit = subsets[subset]
            a, d = changes(y, h0, h4, hit), changes(y, h4, h1, hit)
            require(a["net"] + d["net"] == changes(y, h0, h1, hit)["net"], "distillation sum")
            emit("distillation", subset=subset, pair="S04-S00", **a)
            emit("distillation", subset=subset, pair="S01-S04", **d)


def diagnose(y, seed, pred, policies, aux, tie, emit):
    """Independently reconstruct both proposals, the continuous teacher and hard cover."""
    n = len(y)
    h0 = pred["S00"] >= 0
    result = {}
    for key, item in sorted(policies.items()):
        require(len(item["folds"]) == 2, "two probes required")
        folds = []
        for j, fold in enumerate(item["folds"]):
            reference = policies["S01"]["folds"][j]
            label = policies["S15"]["folds"][j] if "S15" in policies else None

            def write(table, **data):
                emit(table, policy=key, fold=j + 1, **data)

            folds.append(_fold(y, key, fold, reference, label, tie, write))
        data, raw, chosen, proposals = zip(*folds)
        raw, chosen, proposals = np.stack(raw), np.stack(chosen), np.stack(proposals)
        nums = proposals.sum(axis=0)
        conflict = (nums == 2) & ((chosen[0] >= 0) != (chosen[1] >= 0))
        agree, none = (nums == 2) & ~conflict, nums == 0
        mask = ~(none | conflict)
        w = np.where(mask, .5 * nums, 0.)
        t = np.where(proposals & mask, chosen, 0.).sum(axis=0) / np.maximum(1, nums)
        t00 = raw.mean(axis=0)
        t01 = np.where(proposals & mask, chosen, raw).mean(axis=0)
        require(np.array_equal(item["w"], w) and np.array_equal(item["t"], t)
                and np.array_equal(pred["T00"], t00) and np.array_equal(pred["T01:" + key], t01)
                and np.array_equal(item["teacher"], t01), "teacher fusion mismatch")
        b, q = t >= 0, (t01 >= 0) != (t00 >= 0)
        require((~q | (mask & ((t01 >= 0) == b))).all(), "teacher flip outside proposal")
        e = np.where(b == y, 1, -1)
        p0 = mask & (h0 != b)
        cover = np.where(mask, b, h0)
        value2 = sum(a["corrected"] - a["damaged"] for a in data)
        delta = count((t01 >= 0) == y) - count((t00 >= 0) == y)
        gain = count(cover == y) - count(h0 == y)
        require(value2 == int((2 * w) @ e) and delta == e[q].sum() and gain == e[p0].sum(),
                "net teacher or cover corrections")
        require(2 * delta - value2 == ((2 * q - 2 * w) @ e)
                and 2 * gain - value2 == ((2 * p0 - 2 * w) @ e), "teacher transfer identities")
        row = {k: None if any(d[k] is None for d in data) else (data[0][k] + data[1][k]) / 2
               for k in data[0]}
        row.update(n=n, V_bar=value2 / (2 * n), V_cover=gain / n, cover_net=gain,
                   cover_changes=count(p0), cover_correct=count(p0 & (b == y)),
                   cover_damage=count(p0 & (b != y)), cover_ACC=100 * count(cover == y) / n,
                   T00_ACC=100 * count((t00 >= 0) == y) / n, T01_ACC=100 * count((t01 >= 0) == y) / n,
                   T_gain=delta / n, T_changes=count(q), double=count(nums == 2), any_count=count(nums),
                   conflict_rate=ratio(count(conflict), count(nums == 2)),
                   jaccard=ratio(count(nums == 2), count(nums)), coverage=count(mask) / n,
                   active=count(mask), weight_sum=w.sum(), weight=w.mean(), zero_weight=not mask.any(),
                   weighted_correct=w[b == y].sum(), accuracy_w=ratio(w[b == y].sum(), w.sum()),
                   mask_diff=np.mean(mask != (policies["S01"]["w"] > 0)),
                   teacher_class_diff=np.mean((t01 >= 0) != (pred["T01:S01"] >= 0)),
                   max_gap_pp=max((abs(a["target_gap_pp"]) for f in item["folds"]
                                   for a in f["support"] if a.get("target_gap_pp") is not None),
                                  default=None))
        for name, hit in (("none", none), ("single", nums == 1), ("agreed", agree), ("conflicts", conflict)):
            row[name] = count(hit)
            row[name + "_rate"] = count(hit) / n
        for name, hit in (("T_agrees", mask & ((t00 >= 0) == b)),
                          ("T_no_change", mask & ((t00 >= 0) != b) & ~q), ("T_changed", q)):
            row[name] = count(hit)
            row[name + "_net"] = e[hit].sum()
            row[name + "_weighted_net"] = w[hit] @ e[hit]
        if key == "S01":
            _auxiliary(seed, aux, w, t, raw, proposals, emit)
            zero_groups = np.all([f["selected"] == 0 for f in item["folds"]], axis=0)
            _default_subsets(y, pred, mask, b, cover, agree, none, conflict, zero_groups, emit)
        result[key] = row
    for key, row in result.items():
        row["dV_S01"] = row["V_bar"] - result["S01"]["V_bar"]
        emit("teacher_policy", policy=key, **row)
    return result


def transfer(y, z0, z, item, proposal=None):
    """The hard counterfactual never acquires logits or a continuous score."""
    w, t = item["w"], item["t"]
    mask = w > 0
    h0, h = z0 >= 0, z >= 0
    # S04 replaces the regression target only. Counterfactual decisions still
    # refer to the proposing S01 teachers, as do the per-seed policy columns.
    cover = np.where(mask, (t if proposal is None else proposal) >= 0, h0)
    if not mask.any():
        require(z.dtype == z0.dtype and z.tobytes() == z0.tobytes(), "non-identical fallback")
    a, b, c = changes(y, h0, h, mask), changes(y, h0, h, ~mask), changes(y, cover, h, mask)
    gain = count(cover == y) - count(h0 == y)
    require(a["net"] == gain + c["net"] and a["net"] + b["net"] == count(h == y) - count(h0 == y),
            "student subset decomposition")
    row = dict(weight_sum=w.sum(), V_cover=gain / len(y), active=count(mask), n=len(y),
               coverage=count(mask) / len(y), zero_weight=not mask.any())
    for name, subset in (("selected", a), ("outside", b), ("vs_cover", c)):
        row.update({name + "_" + key: val for key, val in subset.items()})
    for name, logits in (("source", z0), ("student", z)):
        numerator = w @ ((logits.astype(float) - t) ** 2)
        row[name + "_sse"] = numerator
        row[name + "_mse"] = ratio(numerator, w.sum())
    return row
