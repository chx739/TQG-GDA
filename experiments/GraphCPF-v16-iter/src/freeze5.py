from banks5 import *
def freeze():
    files=['PRIMARY.md','declared.txt','seals/rule.sha256','environment.sh','launch.sh','prep.sh','chem5.py','train5.py','banks5.py',
           'inputs5.py','preflight5.py','initial/rule.sha256','initial/policy5.py','fuse5.py','policy5.py','freeze5.py','score5.py','audit5.py','checkviews5.py','references5.py',
           'seals/banks.json','seals/banks.sha256','../round4/seals/fuse4.json','../round4/seals/freeze.sha256',
           '../round3/sandbox3.py','../common.py','../decision_opt.py',*[f'../round2/seals/fusion_{ds}.json' for ds in datasets],
           *[f'../ref_trackA/{key}.py' for key in ['train','wl','chem','features']],
           str(D/'TQG-GDA/docs/disrfm_baseline.md'),str(R/'GraphCPF-sota-v3/src/methods_v3.py')]
    inputs=json.loads(checked(T/'seals/banks.json',(T/'seals/banks.sha256').read_text().split()[0]))['inputs']
    allow=[T/f for f in files+list(inputs)]+[T/'fuse5',T/'logs',B/'replay',R4/'fuse4',B/'round2/gpu']
    restrict_self(allow,[T/'seals'],all_denied(),'freeze5')
    for line in (T/'seals/rule.sha256').read_text().splitlines():
        digest,file=line.split();checked(T/file,digest)
    code={p:sha((T/p).read_bytes()) for p in files}
    c4=load_cert(R4,'fuse4')
    for path,digest in inputs.items():checked(T/path,digest)
    vectors={};keys=None
    for ds in datasets:
        p=f'../round2/seals/fusion_{ds}.json'
        c2=json.loads(checked(R4/p,c4['code'][p]))
        for sh in ROOT:
            for s in range(4):
                prior=f'logs/preflight5_{sh}_{ds}_{s}'
                inputs[prior]=sha((T/prior).read_bytes())
                log=f'logs/fuse5_{sh}_{ds}_{s}'
                text=(T/log).read_text()
                assert 'Landlock EACCES 9 paths' in text and text.count('completed ')==3 and 'Traceback' not in text
                inputs[log]=sha((T/log).read_bytes())
                for t in range(4):
                    if s==t:continue
                    rel=f'{sh}/{ds}/{s}/{t}'
                    for folder,key,digest in [('round4',f'fuse4/{rel}.npz',c4['vectors'][f'fuse4/{rel}.npz']),
                                              ('round4',f'fuse4/{rel}.proof.npz',c4['extra'][f'fuse4/{rel}.proof.npz']),
                                              ('round2',f'gpu/{rel}.npz',c2['extra'][f'gpu/{rel}.npz'])]:
                        checked(B/folder/key,digest);inputs[f'../{folder}/{key}']=digest
                    path=f'../replay/{rel}.npz'
                    inputs[path]=c4['extra'][path]
                    n=len(np.load(io.BytesIO(checked(T/path,inputs[path])))['tt'])
                    proof=f'fuse5/{rel}.proof.npz'
                    inputs[proof]=sha((T/proof).read_bytes())
                    name=f'fuse5/{rel}.npz'
                    b=(T/name).read_bytes();a=dict(np.load(io.BytesIO(b)))
                    methods=sorted(k for k in a if not k.startswith('_'))
                    if keys is None:keys=methods
                    assert keys==methods and all(np.isfinite(v).all() for v in a.values())
                    for k in keys:assert a[k].shape==(5,n) and a[k].min()>=0 and a[k].max()<=1
                    vectors[name]=sha(b)
    assert len(vectors)==72 and {'Round5','R5_RawClosed','R5_AnchorClosed','Round4','Round3_NewMean','V3','V16'}<=set(keys)
    record('freeze',dict(inputs=inputs,code=code,vectors=vectors,methods=keys,primary='Round5'))
if __name__=='__main__':freeze()
