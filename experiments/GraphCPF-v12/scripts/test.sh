#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
dest=$1
shift
[[ "$dest" = /* && "$(realpath -m "$dest")" = "$dest" && "$dest" != "$(realpath ../..)"/* ]]
mkdir "$dest"
export TMPDIR=$dest PYTHONPATH=$PWD/src
if (($# == 0)); then set -- "$PWD/tests"; fi
echo "GRAPHCPF_DEVICE=${GRAPHCPF_DEVICE:-cpu} GRAPHCPF_DATASET=${GRAPHCPF_DATASET:-Mutagenicity} pytest -v -s -p no:cacheprovider $*" > "$dest/command.log"
export CUDA_VISIBLE_DEVICES="" GRAPHCPF_DEVICE=${GRAPHCPF_DEVICE:-cpu}
root=$PWD
cd "$dest"
unset PYTEST_ADDOPTS PYTEST_PLUGINS
status=0
start=$SECONDS
cat command.log >unit_tests.log
echo "$PYTHON -B pytest=7.4.4" >>unit_tests.log
"$PYTHON" -B -c 'import sys; sys.path.append("/home/hxchen/anaconda3/lib/python3.12/site-packages"); import pytest; sys.path.pop(); assert pytest.__version__=="7.4.4"; sys.exit(pytest.main())' -v -s -p no:cacheprovider --rootdir="$root" --basetemp="$dest/temp" "$@" >>unit_tests.log 2>&1 || status=$?
echo "elapsed=$((SECONDS-start))" >>unit_tests.log
echo "exit=$status" >>unit_tests.log
tail -15 unit_tests.log
((status==0)) && ! grep -Ei 'SKIPPED|XFAIL|XPASS|deselected|[0-9]+ skipped' unit_tests.log
