# V22.1 distributed closeout

Development only. The parent snapshot is `88138cfa79756c424273af880d74c2f9508fe31e3e37925e277461fe815f8dc2`. Keep the three closeout files beside src in their own closeout directory. The only additional executable in production is closeout.py. Require new independent Tier-1 review and controller authorization for its exact SHA256, authenticated sessions and controller-held read-only inputs. The parent review alone does not cover this protocol. Neither this document nor any synthetic fixture authorizes a run.

Science stays in the parent. All six use the same three-layer 128-wide sum GIN and shared graph feature rules, source-training-only vocabularies and normalization, no cross-domain vocabulary, no dataset or size routing of architecture or features, K=0. Preserve the registered CV diagnostic, aliases and matched C minus A analysis. Dataset names below identify custody and historical launch records only. No cross-dataset score averaging.

## Controller launch records

The two four-worker jobs were already in flight when the user authorized escalation. Preserve their original sealed units and provenance. These counts describe workers per card at production launch and never select scientific behavior.

| Origin | Dataset ID | workers |
| --- | --- | ---: |
| dual | PROTEINS_node | 4 |
| dual | NCI1_edge | 4 |
| dual | NCI1_node | 12 |
| dual | PROTEINS_edge | 12 |
| single | Mutagenicity_edge | 12 |
| single | Mutagenicity_node | 12 |

## Trust and commands

Use the reviewed copy on each Linux origin and a controller session on a reviewed remote copy for join and merge. Preserve the original absolute producer paths. Do not invoke legacy global or automatic entries for this run. This release never writes inside v221-runs. Check the executable hash against the independent approval before launching it.

```bash
cd experiments/GraphCPF-v22-1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run_closeout() {
  /root/miniconda3/envs/gda/bin/python -IBu closeout/closeout.py "$@"
}
```

For each uppercase input X export X as the absolute path under /root/autodl-tmp outside the repo, read-only without symlinks, and X_SHA256 as its SHA256 from independent controller custody. Export V221_SESSION for the authenticated role. Use canonical UTF-8 JSON with sorted keys, compact separators, no ASCII escaping, NaN, duplicate keys or trailing newline. APPROVAL_JSON alone retains its original bytes. The controller must bind digests from separate authenticated origin sessions before accepting transferred files. A digest accompanying a candidate or an environment supplied by its author is insufficient. The launch environment is trusted, as in the parent. Landlock cannot authenticate container root.

1. All steps require CLOSEOUT and ORIGINALS. CLOSEOUT fields are code (closeout.py SHA256), snapshot, review (independent report SHA256), authors (session list), reviewer, controller, verdict (PASS), authorized (true) and origins. The latter maps single and dual to host, run, approval (original approval SHA256), runner, scorer and verifier. Use distinct role sessions, runs, hosts and approvals. Include every closeout author. The new approval explicitly covers the listed host-local closeout roles. The original production approval supplies identity and blind production authority only. ORIGINALS contains approval (CLOSEOUT digest) and units mapping each of the six exact dataset IDs to seal, pilot and ready digests independently captured from UNIT SEALED, PILOT SEALED and SOURCE READY. Include the integer workers from the controller launch record alongside those three digests in every ORIGINALS.units[dataset] object. Pin the entire ORIGINALS document before either local freeze. Its digest binds the schedule into both host attestations, the joint freeze and the separate release.
2. All local commands also require the unchanged host APPROVAL_JSON. The original runner executes `run_closeout freeze single` for Mutagenicity_edge and Mutagenicity_node, or `run_closeout freeze dual` for NCI1_edge, NCI1_node, PROTEINS_edge and PROTEINS_node. The local audit checks workers against the independently pinned original unit.json on each origin. Missing, swapped or changed widths fail closed. Never rewrite or reseal a producer unit. Allow only the resulting side/freeze.json (fixed IDs and hashes) to leave each origin. Parent GLOBAL FREEZE log lines refer only to local subsets. They cannot release scores.
3. Controller pins both freeze.json files independently as SINGLE and DUAL. HOST_PINS maps single and dual to those two controller-recorded file digests. Run `run_closeout join`. Only joint.json is the global freeze of six units and twelve families. Pin it as JOINT. Keep HOST_PINS and JOINT for every later step.
4. Only after checking the joint freeze, controller separately issues RELEASE with global_sha256 (JOINT digest), authorize (literal score+verify) and controller (approved session). Require RELEASE throughout the remaining steps. On each origin the approved scorer runs `run_closeout score "$SIDE"` and a distinct verifier runs `run_closeout verify "$SIDE"` in another invocation with SIDE set to single or dual. Require rescored=True. Pin only side/verify.json as SINGLE_REPORT or DUAL_REPORT respectively. These contain archive and release commitments, three accuracy aggregates and the ordered vector of registered grid accuracy deltas per dataset. Never move raw reports, logs, private receipts, per-graph data, labels, weights, H or unvalidated JSON.
5. Controller supplies both pinned reports and runs `run_closeout merge`. Retain merged/archive.json with both source report pins, per-dataset primary values and hashes of the reconstructed grid_deltas.csv and common_improvement.json. Do not use the host-local common counts for six-way conclusions.
6. Outputs are exclusive under /root/autodl-tmp/v221-closeout/$ORIGINALS_SHA256. On each origin use side/score/out/DATASET, frozen diagnostics and original local costs and curves for authorized analysis. Keep side/analysis/DATASET/ANALYSIS.md locally for every assigned dataset. With the corresponding pinned report the verifier runs `run_closeout archive "$SIDE"`. Controller pins side/archive.json as SINGLE_ARCHIVE or DUAL_ARCHIVE locally. Revalidate with `run_closeout check "$SIDE"` on both hosts, retaining both archive pins. Check the merged files against the independently retained merged/archive.json hash. Preserve failed slots for investigation. Never manufacture common single-host bindings.

## CPU reproduction

From the method directory with single-thread exports above and CUDA_VISIBLE_DEVICES empty, use gda Python with `-B -m unittest discover -s tests -v` and `-B -u closeout/test_closeout.py -v`. Synthetic tests use six named fixtures in two temporary origins with mocked CPU hardware, hostnames and registration, one seed and a reduced grid. The deliberately swapped widths and the appended byte must each cause a child failure while the suite succeeds. The parent GPU test requires explicit hardware and is skipped.
