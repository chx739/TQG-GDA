#!/usr/bin/env bash
# Materialize the reviewed parent dependencies only in a fresh staging checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
test ! -e src/v27_pipeline.py
echo 'b946253e1c1272ac631d9ae748d1c6971195393601b7d00b6f7057956c25eceb  configs/parent-rc02.json' | sha256sum -c -
/root/miniconda3/envs/gda/bin/python -B - <<'PY'
from pathlib import Path
import hashlib, json
parent = 'experiments/GraphCPF-v27/'
p = json.loads(Path('configs/parent-rc02.json').read_bytes())
for name, pin in p['files'].items():
    raw = (Path('../..') / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('parent drift ' + name)
    rel = name.removeprefix(parent)
    if rel in ('src/v27_source.py', 'tests/test_v27_source.py',
               'src/v27_score.py', 'tests/test_v27_score.py'):
        continue
    if name.startswith(parent) and (rel.startswith(('src/', 'tests/')) or rel.endswith('.csv')):
        with Path(rel).open('xb') as f:
            f.write(raw)
print('STAGED', p['snapshot'])
PY
