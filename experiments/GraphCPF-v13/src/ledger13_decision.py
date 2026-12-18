"""Ordered gates for one track. Never pool datasets or substitute S for U."""
from fractions import Fraction
from math import isfinite
from stats13 import METRICS, require

PRIMARY = ("NCI1", "PROTEINS")


def qualify(pairs, fallback, search_fallback):
    def exact(key, m, field, index=None):
        r = pairs[key][m]
        if r[field] is None:
            return None
        val, frac = r[field], r["exact_"+field]
        if index is not None:
            val, frac = val[index], frac[index]
        require(float(Fraction(frac)) == val, "inconsistent exact evidence")
        return Fraction(frac)

    def evidence(key):
        return [(exact(key, m, "delta"), exact(key, m, "ci", 0), exact(key, m, "ci", 1))
                for m in METRICS[:3]]

    def gate(key, rule):
        data = evidence(key)
        if any(v is None for row in data for v in row):
            return None
        return not fallback and rule(*data)

    def improving(other, bound=True):
        return not fallback and exact("Full-"+other, METRICS[0], "ci" if bound else "delta",
                                      0 if bound else None) > 0

    core = "Full-E4"
    influence = pairs[core][METRICS[0]]["influence"]
    robust = Fraction(influence["exact_without_best"])
    require(float(robust) == influence["without_best"], "inconsistent deleted direction")
    basic = gate(core, lambda a, b, c: a[0] > 0 and b[2] >= 0 and c[2] >= 0)
    strong = gate(core, lambda a, b, c: a[1] > 0 and robust > 0 and b[0] > 0 and c[0] > 0)
    target = all([improving("Single", False), improving("Single"), improving("WrongAvg", False)])
    response = all([improving("Passive", False), improving("DomainPassive", False),
                    improving("DomainPassive")])
    ops = {k: improving(k) for k in ("Simple", "Matched", "OnlyR", "OnlyD", "Constant")}
    margin = Fraction(-1, 4)
    quality = {k: gate("Full-"+k, lambda a, b, c: min(a[1], b[0], c[0]) >= margin)
               for k in ("E28", "E36")}
    e36 = evidence("Full-E36")
    dominated = None if any(r[0] is None for r in e36) else max(r[0] for r in e36) < 0
    tuned = [gate(k, lambda a, b, c: a[0] > 0 and b[2] >= 0 and c[2] >= 0)
             for k in ("Tuned-Full", "Tuned-E4")]
    return dict(performance=basic, strong=strong, target=target, response=response,
                operations=ops, quality=quality, dominated_by_E36=dominated,
                tuned=None if None in tuned else not search_fallback and all(tuned),
                fallback=fallback, search_fallback=search_fallback)


def decide(records):
    main = {k: records[k] for k in PRIMARY}
    paused = any(r["performance"] is None or r["strong"] is None for r in main.values())
    eligible = [] if paused or not all(r["performance"] for r in main.values()) else [
        k for k, r in main.items() if r["strong"]]
    target = [k for k in eligible if main[k]["target"]]
    response = [k for k in target if main[k]["response"]]
    def passed(*ops):
        return [k for k in response if all(main[k]["operations"][op] for op in ops)]
    def both(field):
        values = [r[field] for r in main.values()]
        return None if None in values else all(values)
    return dict(status="paused" if paused else ("advance" if response else "stop"),
                performance=eligible, target=target, response=response,
                replicated=len(response) == 2, specific=passed("Simple", "Matched"),
                adaptive_dual=passed("OnlyR", "OnlyD", "Constant"),
                dominated_by_E36=both("dominated_by_E36"), retest_selection=both("tuned"))


def cross_dataset(aggregates, costs=None):
    require(set(PRIMARY) <= set(aggregates) <= {*PRIMARY, "Mutagenicity"}, "dataset coverage")
    require(len({a["synthetic"] for a in aggregates.values()}) == 1, "mixed evidence")
    out = {}
    for tr in "U":
        records, tradeoff, summary = {}, {}, {}
        for dataset, agg in aggregates.items():
            require(dataset == agg["dataset"], "dataset mismatch")
            info = agg["tracks"][tr]
            macro = info["strata"]["macro"]
            q = records[dataset] = qualify(macro["pairs"], bool(info["fallbacks"]),
                                            bool(info["search_fallbacks"]))
            summary[dataset] = {k: macro["methods"][k]["ACC_pct"] for k in
                                "E1 E4 Full Single DomainPassive WrongAvg Matched E36 Tuned".split()}
            summary[dataset]["DisRFM-H"] = macro["public"]["DisRFM-H"]
            times = (costs or {}).get(dataset, {}).get(tr, {})
            comparisons = tradeoff[dataset] = {}
            for k, ok in q["quality"].items():
                saved = passed = None
                if "Full" in times and k in times:
                    require(all(isfinite(times[m]) and times[m] > 0 for m in ("Full", k)), "cost")
                    ratio = Fraction(str(times["Full"]))/Fraction(str(times[k]))
                    saved = float(1-ratio)
                    passed = ok and ratio <= Fraction(3, 4)
                comparisons[k] = dict(quality=ok, saved=saved, tradeoff=passed,
                                      full_seconds=times.get("Full"), reference_seconds=times.get(k))
        out[tr] = dict(decision=decide(records), datasets=records, deployment=tradeoff, ACC_pct=summary)
    return out
