from inputs5 import *
import datetime
def record(name,data):
    data['time']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    dest=T/f'seals/{name}.json'
    with dest.open('x') as fp:json.dump(data,fp,sort_keys=True,indent=2)
    digest=sha(dest.read_bytes())
    with (T/f'seals/{name}.sha256').open('x') as fp:fp.write(f'{digest}  seals/{name}.json\n')
    print('BLIND FREEZE',name,data['time'],digest)
def banks():
    allow=[T/'PRIMARY.md',T/'prep',T/'train5',T/'logs',T/'seals/rule.sha256',T/'declared.txt']
    allow.extend(T/p for p in ['train5.py','inputs5.py','policy5.py','chem5.py','fuse5.py'])
    allow.extend(p for ds in datasets for p in rawfiles(ds))
    allow.extend(p for ds in datasets for sh in ROOT for p in shards(sh,ds))
    restrict_self(allow,[T/'seals'],all_denied(),'banks5')
    for line in (T/'seals/rule.sha256').read_text().splitlines():
        digest,file=line.split();checked(T/file,digest)
    checked(T/'PRIMARY.md',(T/'declared.txt').read_text().splitlines()[1].split()[0])
    inputs={}
    for ds in datasets:
        meta=json.loads((T/f'prep/{ds}/meta.json').read_bytes())
        for file,digest in meta['raw'].items():checked(Path(file),digest);inputs[file]=digest
        checked(T/f'prep/{ds}/features.npz',meta['digest'])
        for name in [f'logs/chem5_{ds}',f'prep/{ds}/features.npz',f'prep/{ds}/meta.json']:
            inputs[name]=sha((T/name).read_bytes())
        assert 'Landlock EACCES 27 paths' in (T/f'logs/chem5_{ds}').read_text()
        for sh in ROOT:
            for p in shards(sh,ds):inputs[str(p)]=sha(p.read_bytes())
            for s in range(4):
                log=f'logs/train5_{sh}_{ds}_{s}'
                text=(T/log).read_text()
                assert 'Landlock EACCES 9 paths' in text and text.count('NormWL fit ')==10 and 'RingGINE epoch 100' in text
                assert 'completed ' in text and 'Traceback' not in text
                inputs[log]=sha((T/log).read_bytes())
                name=f'train5/{sh}/{ds}/{s}/bank.npz'
                b=(T/name).read_bytes()
                bank=dict(np.load(io.BytesIO(b)))
                assert all(np.isfinite(v).all() for v in bank.values())
                assert np.array_equal(bank['trainmask'],bank['fold'][None]!=np.arange(10)[:,None])
                inputs[name]=sha(b)
    record('banks',dict(inputs=inputs))
if __name__=='__main__':banks()
