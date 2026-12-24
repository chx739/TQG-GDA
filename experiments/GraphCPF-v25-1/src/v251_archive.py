"""Small, post-verify projection only. Private graph-level evidence stays on its producer."""
import csv
import re

from v251_design import ROOT, REPO, need, read, put, sha, digest, encode
from v251_evidence import compare_outputs

PUBLIC = ("summary", "directions", "per_seed", "source_curves", "adapt_curves",
          "mechanisms", "grid_summary", "grid_directions", "grid_per_seed")


def baseline(reg):
    ref = reg["reference"]
    raw = (REPO / ref["document"]).read_text(encoding="utf8")
    section = raw.split(f"## Table {ref['table']}：", 1)[1].split("\n## ", 1)[0]
    rows = [[v.strip() for v in line.strip("|").split("|")]
            for line in section.splitlines() if line.startswith("|")]
    directions = []
    for header in rows[0][1:13]:
        hit = re.fullmatch(r"[A-Z]([0-3])->[A-Z]([0-3])", header)
        need(hit, "unregistered baseline direction")
        directions.append(tuple(map(int, hit.groups())))
    need(set(directions) == {(s, t) for s in range(4) for t in range(4) if s != t}, "directions")
    result = {}
    for key in ref["rows"]:
        row, = [r for r in rows if r[0] == key]
        result[key] = dict(zip(directions, [float(v.split("±")[0]) for v in row[1:13]], strict=True))
        result[key][None] = float(row[13])
    need(result["DisRFM-H"][None] == ref["H_avg"], "baseline table")
    return result


def rows(folder, stem):
    with (folder / (stem + ".csv")).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def report_text(reg, folder):
    summary = {r["method"]: r for r in rows(folder, "summary")}
    primary = summary["S01"]
    ref = baseline(reg)
    directions = rows(folder, "directions")
    values = {(int(r["source"]), int(r["target"]), r["method"]): float(r["ACC"])
              for r in directions}
    lines = [f"# GraphCPF V25.1 · {reg['dataset']}", "",
             "开发划分。主比较为同方向同种子的 S01 减 S00，12 个方向等权。",
             f"主方法 ACC {float(primary['ACC']):.3f}%，"
             f"相对纯源 {float(primary['dS00_pp']):+.3f} pp，"
             f"最差方向 {float(primary['worst_pp']):+.3f} pp。", "",
             f"DisRFM 表 {reg['reference']['table']} 的 E、S、H 仅作跨协议点差参照。", "",
             "| 方向 | 强源 S00 | S01 | 原 GIN | 同预算纯源 | Δ强源 | ΔE | ΔS | ΔH |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in sorted((s, t) for s, t, k in values if k == "S01") + [None]:
        def acc(k):
            return float(summary[k]["ACC"]) if d is None else values[d[0], d[1], k]
        label = f"{d[0]}→{d[1]}" if d else "均值"
        a = acc("S01")
        vals = [f"{acc(k):.3f}" for k in ("S00", "S01", "S02", "S03")]
        vals += [f"{a-acc('S00'):+.3f}"] + [f"{a-x[d]:+.3f}" for x in ref.values()]
        lines.append("| " + " | ".join([label, *vals]) + " |")
    lines += ["", "消融见 summary.csv 与 directions.csv。全量搜索见 grid_summary.csv 与 "
              "grid_directions.csv。事后峰值仅用于诊断，不替换默认配置。"]
    return "\n".join(lines) + "\n", summary


def archive(job, spec, record, destination):
    pin = digest(encode(record))
    checked = read(job.base / "verify.json")
    unit = job.base / "unit.json"
    need(sha(unit) == record["original_seals"][job.d], "changed unit seal")
    for name, expected in read(unit)["receipts"].items():
        need(sha(job.receipts / name) == expected, f"changed archived receipt {name}")
    need(checked["freeze"] == pin and checked["binding"] == job.binding, "verification identity")
    src = job.base / "score"
    need(checked["files"] == compare_outputs(job.base / "verify", src), "changed score files")
    need(len(rows(src, "grid_summary")) == 135 and len(rows(src, "grid_directions")) == 1620
         and len(rows(src, "grid_per_seed")) == 8100, "incomplete score outputs")
    text, summary = report_text(job.reg, src)
    out = ROOT / "reports" / job.d
    logs = ROOT / "logs" / job.d
    need(not any(p.exists() for p in (out, logs, destination)), "preserve existing handoff")
    for path in (destination, out, logs):
        path.mkdir(mode=0o700, parents=True)
    put(destination / "verified.json", checked)
    put(out / "blind_manifest.json", record)
    put(out / "verify.json", checked)
    (out / "REPORT.md").write_text(text, encoding="utf8")
    put(out / "results_aggregate.json", dict(primary_key="S01", methods=summary))
    for stem in PUBLIC:
        file = src / (stem + ".csv")
        need(file.name in checked["files"], f"missing report {stem}")
        if file.stat().st_size <= 8 * 1024**2:
            (out / file.name).write_bytes(file.read_bytes())
    for name in checked["files"]:
        file = src / name
        if name.endswith(".csv") and not (out / name).exists() and file.stat().st_size <= 8 * 1024**2:
            (out / name).write_bytes(file.read_bytes())
    tables = {}
    for name, checksum in checked["files"].items():
        file = src / name
        with file.open("rb") as stream:
            rows_written = sum(1 for _ in stream) - 1
        tables[name] = dict(sha256=checksum, bytes=file.stat().st_size,
                            rows=rows_written, location=f"{job.d}/score/{name}")
    put(out / "verified_tables.json", dict(run_id=job.binding["run_id"], tables=tables))
    # Only job metadata travel with the report. No graph IDs, category digests
    # or drill-down rows are included in this lightweight accounting table.
    with (out / "jobs.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        fields = ("started", "ended", "seconds", "peak_rss_kib", "output_bytes", "exit_code")
        writer.writerow(["role", "source", "seed", "target", "pid", "gpu", "pci", "uuid", *fields])
        records = [("source" if len(a) == 2 else "adapt", a, job.record(*a))
                   for a in job.fit_jobs + job.jobs]
        records.extend(("wrong", a, job.neg_record(*a)) for a in job.jobs)
        for role, args, rec in records:
            card = rec["card"]
            writer.writerow([role, *args[:2], rec["identity"]["t"], rec["audit"]["pid"],
                             card["name"], card["pci"], card["uuid"], *[rec[f] for f in fields]])
    count = job.reg["expected_vector_keys"]
    units = job.reg["units"]
    diag = dict(blind_sha256=pin, units=units, predictions=count,
                files={p.name: sha(p) for p in out.iterdir() if p.name != "blind_manifest.json"})
    put(out / "diagnostic_manifest.json", diag)
    tail = f"{pin} units={units} predictions={count}"
    log = logs / "run.log"
    log.write_text("# Post-verify milestone summary. Preserve original process logs separately.\n"
                   f"SOURCE READY {record['original_seals'][job.d]}\nBLIND FREEZE {pin}\n"
                   f"SCORED {tail}\nINDEPENDENT VERIFY {tail} rescored=True\n", encoding="utf8")
    put(out / "archive.json", dict(reports=str(out.relative_to(ROOT)), log=str(log.relative_to(ROOT)),
        snapshot=spec["snapshot"], blind_sha256=pin, diagnostic_sha256=digest(encode(diag)),
        files={str(log.relative_to(ROOT)): sha(log)}, approval_sha256=record["approval_sha256"]))
