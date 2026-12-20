"""The sole command dispatch. No standalone preparation, train or score subprocess flags."""
import argparse
import json
import os
import sys
import time

from config import Plan, ROOT, require


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('plan', 'check', 'smoke', 'preflight', 'all', 'run', 'score', 'verify'))
    parser.add_argument('--gpu-index', default=os.getenv('GPU', '0'))
    args = parser.parse_args()
    os.environ['GPU'] = args.gpu_index
    os.umask(0o077)
    require(sys.version_info >= (3, 10), 'Python 3.10+ required')
    start = time.monotonic()
    if args.command in ('check', 'smoke'):
        import pytest
        flags = ['-q', '-s', '-p', 'no:cacheprovider', '--confcutdir', str(ROOT / 'tests'),
                 str(ROOT / 'tests/test_v18.py')]
        if args.command == 'check':
            flags.extend(['-k', 'not smoke'])
        result = pytest.main(flags)
        if result:
            raise SystemExit(result)
        print(f'{args.command} PASS seconds={time.monotonic() - start:.3f}')
        return
    plan = Plan.current()
    if args.command == 'plan':
        print(json.dumps(plan.specification(), indent=2))
        print('plan PASS')
        return
    from approval import snapshot
    from pipeline import execute
    execute(plan, snapshot(plan), args.command)


if __name__ == '__main__':
    main()
