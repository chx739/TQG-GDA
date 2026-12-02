"""Read-only snapshot checks for the published S6B run."""
from pathlib import Path
from hashlib import sha256
import json
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
WARN = "DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION"
FREEZE = 'cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5'
SCORES = '5b5fb235426d92844d684c5b493a499ad28c84d202bf2cf4df8010bf4247f094'


def hashfile(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def snapshot():
    paths = set()
    for folder in (EXP/'results/a-3405-native', EXP/'results/b-3405-native',
                   EXP/'scripts', EXP/'configs', ROOT/'cela'):
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                paths.add(p)
    paths.add(EXP/'run.sh')
    return {str(p.relative_to(ROOT)):hashfile(p) for p in sorted(paths)}


def verify():
    before = json.loads((HERE/'integrity-before.json').read_text())['files']
    after = snapshot()
    if before != after:
        raise RuntimeError('Source or formal archive changed: '+str([s for s in before.keys()|after.keys() if before.get(s)!=after.get(s)]))
    return len(before)


if __name__ == '__main__':
    assert hashfile(EXP/'results/b-3405-native/FROZEN.json') == FREEZE
    assert hashfile(EXP/'results/b-3405-native/scores.json') == SCORES
    if sys.argv[1] == 'before':
        out=HERE/'integrity-before.json'
        with out.open('x') as f:
            json.dump(dict(warning=WARN, files=snapshot()),f)
    else:
        print('unchanged files', verify())
