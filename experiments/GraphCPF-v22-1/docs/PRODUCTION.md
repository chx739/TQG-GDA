# V22.1 local production and closeout

## Scope and trust

Use one Linux host with two idle RTX 4080 SUPER GPUs and one local filesystem for the entire approved run. Schedule one dataset × shift per GPU job. All six units, both families, scoring and independent verification stay on this host. **No inter-host transfer of models, blind blocks, predictions, caches, shards or per-graph records.** The directory named exports is local seal staging only. Keep all artifacts under /root/autodl-tmp and preserve failed attempts.

The launcher is trusted to schedule roles and inspect receipt metadata. Fresh single-threaded children restrict access with Landlock before reading inputs. The trusted class splitter scans delimiters and decodes only the authorized graph IDs. The source role has one source shard, and its direction role adds only the current unlabeled target. Private H and checkpoints remain within the same source scope. The seal and freeze roles have no label access. The independent scorer and verifier each validate complete frozen evidence before decoding any labels. Landlock ABI 1 provides basic read and write restrictions. It cannot protect controller credentials against container root. Keep approval, original seals, release and launch environment under independent controller custody, inaccessible for modification by authors and workers. No command here issues approval.

## Controller inputs

Run from the method directory. Use `bash scripts/pipeline.sh snapshot` to collect the Linux file map, snapshot digest and versions. Compare against the independently reviewed bytes and keep the checkout immutable. Supply external read-only JSON files outside the repository under /root/autodl-tmp and independently trusted SHA-256 values over their exact bytes. Each file variable has a companion variable ending in _SHA256.

| Input | Required contents |
|---|---|
| APPROVAL_JSON | Exact snapshot, versions, datasets and primary_key from snapshot output. Fresh approval_id and run_id. host equals the local hostname. authorized is true and user_run_auth references the explicit user authorization. allowed_actions includes pilot, blind, freeze, score, verify and automatic. |
| Approval identities | Nonempty author_sessions list of all authors, reviewer_session, runner_session, scorer_session and coordinator_signoff. All distinct. verdict must be PASS. review_evidence is a string containing the independent file:line findings. synthetic_tests references the test evidence. For approved retries include prior_run_id referencing the retained local run. |
| ORIGINALS_JSON | Before freeze, the controller independently records exactly run_id, snapshot, approval_sha256, coordinator_signoff and freezes. The latter maps all six IDs to their original UNIT SEALED digests captured from producer logs. Compare the original log and local unit.json for each. |
| RELEASE_JSON | After complete global freeze only, the same five fields and global_sha256 equal to the independently checked freeze/blind/freeze.json digest. Check both family manifests per unit and the full roster before release. |

Set RUN_ID, SNAPSHOT, APPROVAL_JSON, APPROVAL_JSON_SHA256 and V221_SESSION in the trusted environment. Use the runner session through freeze. Use the separate scorer session for score, verify and automatic. The local root is B=/root/autodl-tmp/v221-runs/$RUN_ID. Never reuse a failed directory or overwrite a phase. A fresh authorization with prior_run_id links corresponding attempt IDs for failure accounting.

## Pilot and bulk

Before each GPU command run nvidia-smi, select a free card (no compute process and below 512 MiB), and bind GPU to its physical index. The 16 GiB check allows 8 MiB reserved by the driver. Select D from the six registered IDs. Run in tmux with a fresh external log. Observe startup for 1–2 minutes, then inspect at 15–20 minute intervals. First run the pilot on its own.

```bash
export PYTHON=/root/miniconda3/envs/gda/bin/python
B=/root/autodl-tmp/v221-runs/$RUN_ID
bash scripts/run.sh preflight --dataset "$D"
bash scripts/pipeline.sh pilot --dataset "$D" --snapshot "$SNAPSHOT" --gpu-index "$GPU"
```

The pilot stops at PILOT SEALED. It covers partition reads and splitting, source 0, seed 3405, target 1, four folds, the default trajectory, H, A–J, registered CV arms and 3 × (192 + 1) grid rows. The controller reads timings from this log or the timings field of private/$D/pilot.json. Preparation covers graph and source splits. Fit and direction elapsed times include restricted child setup and I/O. Nested fold, fit, checkpoint, H, family and write timings separate compute from serialization. Write wall time excludes nested prediction families. Seal time covers readback, exact coverage and alias checks. Retain the printed digest as PILOT. Use measured elapsed time, peak allocation and bytes to choose concurrency before scaling. Start at four workers per card within the host CPU budget. Run the following on the same card.

```bash
bash scripts/pipeline.sh blind --dataset "$D" --snapshot "$SNAPSHOT" \
  --gpu-index "$GPU" --workers 4 --pilot-sha256 "$PILOT"
```

Callable equivalent is `v221_pipeline.run_blind(D, SNAPSHOT, GPU, workers=4, pilot_sha256=PILOT)`. It checks the same approval. The bulk phase checks the pilot, copies the exact default weights and private H within the source role and consumes the sealed pilot fragment once. Only remaining recipes run for that fit and direction. It prints the original SOURCE READY digest and stops at UNIT SEALED. Repeat this two-phase process for each unit. Independent jobs may run concurrently on separate GPUs. Finish every unit before freeze.

Each local compute directory retains an exclusive ledger/<attempt_id>.jsonl. Attempt IDs hash run, dataset, source, seed, target and pilot flag. Preserve failed or open stages for separate post-run reconciliation. A hard kill can leave counters incomplete. The successful aggregate costs.json counts H once per source and seed. It records actual minibatch forwards, solves, reuse, disk bytes, peak allocation and inclusive elapsed stages. CUDA events measure elapsed stream time, including host gaps. Avoid adding overlapping stages or counting adapt_costs.csv a second time.

## Global barrier and verification

Set ORIGINALS_JSON and ORIGINALS_JSON_SHA256. Choose any registered D for global commands. The reader checks local host, card identity, original receipts, exact unit and file rosters, preparation and role probes, checkpoint links, source milestones, both families and the trusted six seals.

```bash
bash scripts/pipeline.sh freeze --dataset "$D" --snapshot "$SNAPSHOT"
```

After the controller checks GLOBAL FREEZE, switch to the scorer session and supply RELEASE_JSON and RELEASE_JSON_SHA256. Execute sequentially as fresh processes.

```bash
bash scripts/pipeline.sh score --dataset "$D" --snapshot "$SNAPSHOT"
bash scripts/pipeline.sh verify --dataset "$D" --snapshot "$SNAPSHOT"
```

Require successful exits, rescored=True and twelve matching family receipts. Preserve freeze/, score/out/ and verify/. Prepare an external REVIEW JSON keyed by dataset with snapshot and digest_dir equal to the absolute $B/common/$D. The automatic handoff projects verified reports. For an additional common verification add blind_sha256 for the core manifest and select one dataset. This reruns the complete independent check into a fresh recheck directory.

```bash
mkdir -p -m 700 "$B/common"
bash scripts/formal.sh --all --review "$REVIEW"
bash scripts/run.sh verify --dataset "$D" --review "$REVIEW"
```

After independent post-run analysis and archive authorization, the controller supplies reports/$D/ANALYSIS.md and invokes `v221_archive.create(root, dataset)` with the absolute method Path. The common check validates the resulting archive against both manifests, both receipts, score and freeze digests, the approval, snapshot and original SOURCE READY identity. Keep large files and private artifacts off Git.

## Synthetic validation

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  /root/miniconda3/envs/gda/bin/python -B -m unittest discover -s tests -p 'test_v221*.py' -v
```

The reduced CPU fixture substitutes synthetic inputs, one seed and two recipes, with separate pilot and bulk roles. Hardware and external approval are mocked only in tests. It exercises both families, cost accounting, H reuse, negative producer cases, byte verification and projection. It does not establish GPU readiness or production authorization.
