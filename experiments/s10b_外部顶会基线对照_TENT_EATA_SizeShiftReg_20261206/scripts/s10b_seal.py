"""Blind receipt and independent semantic verification before any H grant."""
import hashlib
from io import BytesIO

import numpy as np

from s10b_blind import assemble
from s10b_io import (checkpoint,encode,groups,load,prediction,prepared,publish,read_npz,sha,source_receipt)


def digests(folder,paths):
    root=folder.resolve()
    results={}
    for path in sorted(set(paths)):
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise PermissionError(f'Missing or unsafe registered artifact {path}')
        results[path.relative_to(folder).as_posix()]=sha(path)
    return results


def code_hashes(folder):
    paths=[folder/x for x in ('EXPERIMENT_DESIGN.md','README.md','configs/plan.json','run.sh','.gitignore')]
    for kind in ('scripts','tests'):
        paths.extend((folder/kind).glob('*.py'))
    return digests(folder,paths)


def receipt(folder,n,transcript):
    return dict(n=n,transcript=transcript,code_sha256=hashlib.sha256(encode(code_hashes(folder))).hexdigest())


def bound(path,payload,verify):
    serialized=encode(payload)
    if verify:
        if not path.is_file() or path.is_symlink():
            raise PermissionError(f'Invalid or changed {path.name}')
        current=path.read_bytes()
        if current!=serialized:
            raise PermissionError(f'Invalid or changed {path.name}')
        return hashlib.sha256(current).hexdigest()
    else:
        publish(path,serialized)
        return hashlib.sha256(serialized).hexdigest()


def official_blind(folder):
    return folder/'results/blind_artifacts.json',folder/'results/blind_predictions.npz'


def paths_for(folder,plan):
    paths=[folder/'unit_tests.log',*official_blind(folder)]
    for key in groups(plan):
        p=prepared(folder,key,'source')
        q=prediction(folder,key,'all')
        paths += [p,p.with_suffix('.pt'),p.with_suffix('.json'),prepared(folder,key,'target'),q,q.with_suffix('.json')]
        for lam in plan['regularize']['lambda']:
            paths.extend((checkpoint(folder,key,lam),source_receipt(folder,key,lam)))
    return paths


def current_bytes(folder,path,files):
    bytes_=path.read_bytes()
    if hashlib.sha256(bytes_).hexdigest()!=files[path.relative_to(folder).as_posix()]:
        raise PermissionError(f'Artifact changed while acquiring verified snapshot at {path}')
    return bytes_


def blind_manifest(folder,plan,assets,*,verify=False,return_snapshot=False):
    path=folder/'blind_manifest.json'
    if verify and not path.is_file():
        raise PermissionError('The complete S10b blind manifest is required')
    try:
        log=load(folder/'unit_tests.log')
        if (load(folder/'configs/plan.json')!=plan or not log['n']>0
                or log!=receipt(folder,log['n'],log['transcript'])
                or not log['transcript'].endswith(f'{log["n"]} passed\n')):
            raise PermissionError('Test or plan binding changed')
        payload=dict(schema=1,independent_test=False,code=code_hashes(folder),files=digests(folder,paths_for(folder,plan)),
                     upstream=assets.pins,mol_raw_label_sha256=assets.label_digest)
        digest=bound(path,payload,True) if verify else None
        metap,arrayp=official_blind(folder)
        meta,arrays=assemble(folder,assets,plan)
        if current_bytes(folder,metap,payload['files'])!=encode(meta):
            raise PermissionError('Compiled blind metadata does not reflect the registered predictions')
        saved=read_npz(BytesIO(current_bytes(folder,arrayp,payload['files'])))
        if (saved.keys()!=arrays.keys() or any(
                saved[k].dtype!=v.dtype or not np.array_equal(saved[k],v) for k,v in arrays.items())):
            raise PermissionError('Compiled blind arrays do not reflect the registered predictions')
        if return_snapshot:
            if not verify:
                raise PermissionError('A reader snapshot requires an existing blind seal')
            return digest,(meta,saved)
        return digest if verify else bound(path,payload,False)
    except (OSError,ValueError,KeyError,TypeError) as e:
        raise PermissionError(f'Invalid S10b blind seal: {e}') from e


def diagnostic_manifest(folder,token,*,verify=False,return_snapshot=False):
    import json

    expected=[folder/p for p in ('results/scored.json','results_summary.json','results_aggregate.json','REPORT.md')]
    files=digests(folder,expected)
    digest=bound(folder/'diagnostic_manifest.json',dict(schema=1,blind_sha256=token,files=files),verify)
    if return_snapshot:
        if not verify:
            raise PermissionError('A reader snapshot requires an existing diagnostic seal')
        return digest,json.loads(current_bytes(folder,expected[0],files))
    return digest
