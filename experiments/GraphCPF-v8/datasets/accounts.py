"""V8 ledger with registered external directions and joint correction/breakdown counts."""

from registry import ID, PREFIX, P, np, require, encode, sha
import ledger
from ledger import score_unit, relations, aggregate, report

ledger.BANDS = {key.replace("M", PREFIX): directions for key, directions in ledger.BANDS.items()}


def overlap(row, y):
    c, f, d = [np.array(row["prob"][k]) > 0.5 for k in ("C", "Full", "Damp")]
    return {
        event: {
            key: int(np.count_nonzero(mask & which))
            for key, mask in (
                ("both", (c != f) & (c != d)),
                ("Full_only", (c != f) & (c == d)),
                ("Damp_only", (c == f) & (c != d)),
            )
        }
        for event, which in (("corrected", c != y), ("broken", c == y))
    }


def render(payloads, labels, expected, pairs, synthetic):
    units = {}
    diagnostics = {}
    for name, row in payloads.items():
        y = labels(name, "target", row["ids"])
        units[name], slices = score_unit(row, y)
        joint = overlap(row, y)
        for event, count in joint.items():
            for key in ("Full", "Damp"):
                require(count[key + "_only"] + count["both"] == units[name]["effects"][key][event])
        diagnostics[name] = dict(
            slices=slices,
            joint=joint,
            relations=relations(pairs(name), y, labels(name, "source", row["source_ids"])),
        )
    # The original historical table is for Mutagenicity only. These comparisons
    # rescore all four baselines on the present roster, never importing old scores.
    agg = aggregate(units, synthetic=True)
    agg.update(dataset=ID, reference=P["reference"])
    text = (
        report(agg)
        .decode()
        .replace("Mutagenicity", ID)
        .replace("Table 22", P["reference"].split(" ", 1)[1])
    )
    text = text.replace(
        "该数据用于多轮开发。",
        "本机已有同数据集历史探索，复用封存盲载荷。" if ID == "NCI1" else "本轮从头构建本集合源底座。",
    )
    files = {
        "results_units.json": encode(units),
        "results_aggregate.json": encode(agg),
        "REPORT.md": text.encode(),
        "scored_diagnostics.json": encode(diagnostics),
    }
    files["diagnostic_manifest.json"] = encode(
        dict(blind_sha256=expected, units=36, predictions=540, files={k: sha(v) for k, v in files.items()})
    )
    return files
