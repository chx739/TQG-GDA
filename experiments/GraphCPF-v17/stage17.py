from pathlib import Path
import sys, hashlib, json, shutil, ast
repo, root, script = (Path(v).resolve() for v in sys.argv[1:4])
profile,ttl,mode,shift,scope = sys.argv[4:]
src=root/'src'
v3=repo/'experiments'/'GraphCPF-sota-v3'
pins={
 'src/backbone_v3.py':'7250bffea1e8d7aaed51e372aaec6a3bac1f99fb5e21d84a5e60d0d32159cabd',
 'src/methods_v3.py':'7fbdd31336eb1f5f662a1f9770cd49c0053e28cc184eed3a7b2e9b0152437158',
 'src/landlock.py':'3c25c7132c1600ec8d95321ecf409cdc7f2870309f41c82c700a014eca7d2fa4',
 'src/pipeline_v3.py':'ef4c430b9a7236b0bd55ac7525b82c9bc6fca149207794ac8971084b463b8684'}
for name,digest in pins.items():
    blob=(v3/name).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=digest:
        raise SystemExit("V3 source mismatch: "+name+"; use GraphCPF c5fe9dd8f63a74848417450e6162fc395a7a21f8 (LF)")
    (root/name).write_bytes(blob)
shutil.copyfile(script,root/'run.sh')
def sub(body,old,new,count=1):
    if body.count(old)!=count:
        raise RuntimeError('unexpected V3 interface: '+old[:90])
    return body.replace(old,new)
q=src/'settings17.py'
q.write_text(q.read_text().replace('__PROFILE__',profile).replace('__SHIFT__',shift).replace('__SCOPE__',scope))
sys.path.insert(0,str(root))
from src.settings17 import GRID,PRIMARY,DATASETS
(root/'grid.json').write_text(json.dumps(dict(profile=profile,shift=shift,datasets=DATASETS,
                  primary=PRIMARY,grid=GRID),indent=2)+'\n')
p=src/'backbone_v3.py'
s=sub(p.read_text(),'    X, h, U = encode(net, graphs, stats, device)','''    return refit(config, device, key, graphs, y, net, stats)


def refit(config, device, key, graphs, y, net, stats):
    n=len(y)
    X, h, U = encode(net, graphs, stats, device)''')
p.write_text(s)
p=src/'methods_v3.py'
s=sub(p.read_text(),'        delta = shift(z, prior)','''        if name==STACK:
            predictions["v3_direct/fixed"]=probability(b).tolist()
            predictions["v3_pre/fixed"]=probability(z).tolist()
        delta = shift(z, prior)''')
p.write_text(s)
p=src/'pipeline_v3.py'
s=p.read_text()
s=sub(s,'from . import methods_v3 as methods','from . import methods_v3 as methods\nfrom . import adapt17 as ad\nfrom .settings17 import DATASETS,GRID,PRIMARY,SHIFT')
s=sub(s,'PINS = {ds:', 'DATA = {ds: DATA[ds] for ds in DATASETS}\nPINS = {ds:')
s=sub(s,'CODE.append(ROOT / "run.sh")','CODE.extend([ROOT/"run.sh",SRC/"settings17.py",SRC/"adapt17.py",SRC/"model17.py",ROOT/"grid.json",ROOT/"summary17.py"])')
s=sub(s,'for policy in ("fixed",))','for policy in ("fixed",)) + ad.EXTRA')
s=sub(s,'for j, pred, diagnostics in bank.deploy(', 'for j, pred, diagnostics in ad.deploy(')
s=sub(s,'and proof["outputs"] == 120','and proof["outputs"] == 60 * len(METHODS)')
s=sub(s,'and len(set(freezes.values())) == 3','and len(set(freezes.values())) == len(DATA)')
s=sub(s,'three blind freezes required','all configured blind freezes required')
s=sub(s,'nargs=3, metavar=("M_SHA", "N_SHA", "P_SHA")','nargs=len(DATA), metavar="SHA"')
s=sub(s,'        "RTX 4080 SUPER" in model','        bool(model)')
s=sub(s,'                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)','''                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)
                require(set(diag['v17'])==set(GRID),'V17 grid coverage')
                def check_shift(record,pre,post):
                    pr=np.asarray(obj["probabilities"][pre+"/fixed"])
                    po=np.asarray(obj["probabilities"][post+"/fixed"])
                    dc=record["changes"][methods.STACK]
                    require(int(np.sum((pr>=.5)!=(po>=.5)))==dc["flips"],"flip count")
                    expected=pr*np.exp(dc['delta'])/(1-pr+pr*np.exp(dc['delta']))
                    require(np.allclose(expected,po,atol=2e-12,rtol=0),"score replay")
                check_shift(diag,'v3_pre',methods.STACK)
                extra_shared={}
                for model,dd in diag['v17'].items():
                    rr=dd['ranks']
                    require(set(rr)==groups and all(0<=v<=6 for v in rr.values()),'rank count')
                    require(len(dd['temperatures'])==3 and all(.1<=a<=3 for a in dd['temperatures']),'V17 temperatures')
                    validate_diagnostics(dd,bank,k,len(ids[t]),rr)
                    check_shift(dd,model+'_pre',model)
                    extra_shared[model]={u:dd[u] for u in ('temperatures','weights','standard_errors','prior','oof_solvers','ranks')}
                if not k:
                    locked_extra=extra_shared
                require(locked_extra==extra_shared,'V17 shared OOF')''')
s=sub(s,'    result["prior"] = {}','''    result["prior"] = {}
    result["v17"]=dict(primary=PRIMARY,grid=GRID,shift=SHIFT)''')
s=sub(s,'# GraphCPF SOTA v3 ·','# GraphCPF V17 ·')
s=sub(s,'K=0 uses one fixed policy. Track 1 is v15_sota_v3 and Track 2 is stacked_sota_v3.',
        'K=0. Primary "+PRIMARY+". Track 1 in legacy columns is v15_sota_v3. Use summary/ for paired comparisons vs stacked_sota_v3. Prior table applies to legacy V3.')
s=s.replace('4500',ttl)
if shift=='node':
    node_map = {
        "idx_Mutagenicity_0.npy": ("node_Mutagenicity_0.npy", "b6804472907b37e130d0cbedc77de605318c33eee5db5195bb57c7133c75d3f1"),
        "idx_Mutagenicity_1.npy": ("node_Mutagenicity_1.npy", "3a5569c89e03b9ecb6f4be3bd1bc3b3f1750b40c8c09a4140adb5f10580e3733"),
        "idx_Mutagenicity_2.npy": ("node_Mutagenicity_2.npy", "b156a351074c0abd60dd4b7783ecc078ff6f243a61c5c64f63c481d718b2ddf9"),
        "idx_Mutagenicity_3.npy": ("node_Mutagenicity_3.npy", "6b2eded025bbc59a8f34943778266a7e023cc5d5257dfae74e2efa881e681af8"),
        "idx_NCI1_0.npy": ("node_NCI1_0.npy", "d7796128611b8ebec101e17ab38abe7f37d08db7ecea421276a31d8a7efd10c7"),
        "idx_NCI1_1.npy": ("node_NCI1_1.npy", "7427819476f78b84c3328eac5eb7d7d06c1e4750bdb3ea72ebef50e8012ac220"),
        "idx_NCI1_2.npy": ("node_NCI1_2.npy", "e4421d525fd3da5ab2932e60c313cc9af4705fc627aa35cc2c1490efe2068281"),
        "idx_NCI1_3.npy": ("node_NCI1_3.npy", "a7ca85c587b65a84588369d2f8b0b28c49689fda160819203c3cd22dfa14262d"),
        "idx_PROTEINS_0.npy": ("node_PROTEINS_0.npy", "fb97b2096be5a6fa9bd3834fc69d3b8f35cc0fc8107ceb3bcb8a9ef440e29182"),
        "idx_PROTEINS_1.npy": ("node_PROTEINS_1.npy", "db95f774f5470ac491d00c4c37941466ed9640529c12c0a904efc184a07f0e70"),
        "idx_PROTEINS_2.npy": ("node_PROTEINS_2.npy", "e5b33272dbb957eb206361460b3b2de7c21500c769249c236903350f2d46b183"),
        "idx_PROTEINS_3.npy": ("node_PROTEINS_3.npy", "fc225a2b964b703df9ee38720b61ced68a0186e88e0e2b0f7590ba93448fc349"),
    }
    import re
    for k, (nk, nh) in node_map.items():
        s, cnt = re.subn(rf'"{k}": "[0-9a-f]{{64}}"', f'"{nk}": "{nh}"', s)
        assert cnt == 1, (k, cnt)
    s = sub(s, '{"table": 22, "S": 74.68, "H": 74.32}', '{"table": 21, "S": 74.75, "H": 74.73}')
    s = sub(s, '{"table": 20, "S": 68.99, "H": 69.7}', '{"table": 19, "S": 69.82, "H": 70.49}')
    s = sub(s, '{"table": 18, "S": 73.73, "H": 75.38}', '{"table": 17, "S": 74.83, "H": 75.68}')
    s = sub(s, 'name.startswith("idx_")', 'name.startswith("node_")')
    s = sub(s, 'f"idx_{ds}_{s}.npy"', 'f"node_{ds}_{s}.npy"')
    s = sub(s, 'Edge Shift', 'Node Shift', s.count('Edge Shift'))
p.write_text(s)
for f in [*src.glob("*.py"),root/"summary17.py",root/"check.py"]:
    compile(f.read_text(),str(f),"exec")
def plans(z):
    return ast.literal_eval(next(n.value for n in ast.parse(z).body if isinstance(n,ast.Assign)
                       and getattr(n.targets[0],'id','')=='DATA'))
table=plans(s)
old=plans((v3/'src/pipeline_v3.py').read_text())
for ds in table:
    for f,d in old[ds]['pins'].items():
        if not f.startswith('idx_') or shift=='edge':
            assert table[ds]['pins'][f]==d
if mode=='run':
    folder=root.parents[1]/'data'
    folder.mkdir()
    for ds in DATASETS:
        for f,h in table[ds]['pins'].items():
            if f.endswith('.npy'):
                blob=(repo/'data'/f).read_bytes()
                if hashlib.sha256(blob).hexdigest()!=h:
                    raise ValueError("bad index "+f)
                (folder/f).write_bytes(blob)
print("V3 pins verified. Staged",shift, DATASETS, len(GRID),"adaptation arms, primary",PRIMARY,flush=True)
