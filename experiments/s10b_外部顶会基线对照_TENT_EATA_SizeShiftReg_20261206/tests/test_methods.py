from pathlib import Path
import os
import subprocess

from s10b_io import EXP,TORCH_PYTHON


def test_bfn4jet_methods_and_gradients(tmp_path):
    env={**os.environ,'PYTHONPATH':str(EXP/'scripts'),'CUDA_VISIBLE_DEVICES':''}
    done=subprocess.run([TORCH_PYTHON,'-B',str(Path(__file__).with_name('method_cases.py'))],
                        cwd=tmp_path,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    assert done.returncode==0,done.stdout
    assert {'CHECK '+k for k in ('affine','fisher','eata','sar','coarse')}<=set(done.stdout.splitlines())
