from pathlib import Path
import sys, hashlib, json, shutil, ast
repo, root, script = (Path(v).resolve() for v in sys.argv[1:4])
profile,ttl,mode = sys.argv[4:]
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
r=src/'rank16.py'
r.write_text(sub(r.read_text(),'__PROFILE__',profile))
p=src/'backbone_v3.py'
s=sub(p.read_text(),'from . import methods_v3 as m','from . import methods_v3 as m\nfrom . import rank16 as rk')
s=sub(s,'    def raw(role, j, statuses):','    def raw(role, j, statuses, extra_status):')
s=sub(s,'        if not np.isfinite(result).all():','''        srcop=rk.source_operator(m,members,y[R],extra_status)
        result=np.column_stack((result,srcop))
        if not np.isfinite(result).all():''')
s=sub(s,'    oof = np.empty((len(y), 6))','    extra_status=[]\n    oof = np.empty((len(y), 7))')
s=sub(s,'raw("oof", j, statuses)','raw("oof", j, statuses, extra_status)')
s=sub(s,'m.design(oof[V], scales, omitted)','m.design(oof[V,:6].copy(), scales, omitted)')
s=sub(s,'''    for j in range(5):
        final = []
        _, rows = raw("final", j, final)''','''    omitted_folds=[bank["plan"][f"oof-{j}"]["local"]["beta"] is None for j in range(5)]
    model=rk.fit(m,oof,y,folds,scales,omitted_folds,extra_status)
    common=dict(weights=model["full"].tolist(),pure=model["pure"].tolist(),
                center=model["center"].tolist(),held=model["held"].tolist(),
                solvers=extra_status,uncertainty=rk.uncertainty(prior))
    for j in range(5):
        final = []
        more=[]
        _, rows = raw("final", j, final, more)''')
s=sub(s,'        pred, changes = m.predict(rows, scales, weights, prior, omitted)','''        pred, changes = m.predict(rows[:,:6].copy(), scales, weights, prior, omitted)
        add,trace=rk.extra(m,model,y,folds,rows,scales,omitted,prior,weights[m.STACK])
        pred.update(add)''')
s=sub(s,'                changes=changes,','''                changes=changes,
                r16_common=common, r16_trace=trace, r16_solvers=more,''')
p.write_text(s)
p=src/'pipeline_v3.py'
s=p.read_text()
s=sub(s,'from . import methods_v3 as methods','from . import methods_v3 as methods\nfrom . import rank16 as rk')
s=sub(s,'CODE.append(ROOT / "run.sh")','CODE.extend([ROOT / "run.sh", SRC / "rank16.py", ROOT / "grid.json", ROOT / "summary16.py"])')
s=sub(s,'for policy in ("fixed",))','for policy in ("fixed",)) + rk.EXTRA')
s=sub(s,'and proof["outputs"] == 120','and proof["outputs"] == 60 * len(METHODS)')
s=sub(s,'                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)','''                validate_diagnostics(diag, bank, k, len(ids[t]), ranks)
                n_t=len(ids[t])
                common=diag["r16_common"]
                validate_solvers(common["solvers"],7+sum(ranks[f"oof-{j}"] for j in SEEDS))
                validate_solvers(diag["r16_solvers"],ranks[f"final-{k}"])
                for key,sh in (("weights",(4,)),("pure",(4,)),("held",(5,4))):
                    x=np.array(common[key])
                    require(x.shape==sh and ((x>=0)&(x<=1)).all(),"rank weights")
                info=diag["r16_trace"]
                require(set(info)==set(rk.GRID),"grid coverage")
                before=np.array(obj["probabilities"]["r16_zero/fixed"])>=.5
                for key,(a,u,l,c) in rk.GRID.items():
                    v=info[key]
                    z=np.array(obj["probabilities"][key+"/fixed"])>=.5
                    diff=int((z!=before).sum())
                    require(len(z)==n_t and v["k"]==int(z.sum()) and
                            v["flips"]==diff and diff<=n_t*c+1e-9 and
                            abs(v["shift"])<=np.log(8.)+1e-12 and
                            0<=v["gain"]<=diff/n_t+1e-10 and
                            v["move"] in {name for name,_ in rk.moves(a)},
                            "V16 decision record")
                    if diag["prior"]["Q"] is None or not diff:
                        require(obj["probabilities"][key+"/fixed"]==obj["probabilities"]["r16_zero/fixed"],"V16 fallback")''')
s=sub(s,'("weights", "standard_errors", "prior", "oof_solvers")','("weights", "standard_errors", "prior", "oof_solvers","r16_common")')
s=sub(s,'    result["prior"] = {}','''    result["prior"] = {}
    result["v16"]=dict(primary=rk.PRIMARY,grid=rk.GRID,records={})''')
s=sub(s,'                units_data[s, t, k] = unit["probabilities"]','''                units_data[s, t, k] = unit["probabilities"]
                result["v16"]["records"][f"{s}->{t}:{k}"]=unit["diagnostics"]["r16_trace"]''')
s=sub(s,'# GraphCPF SOTA v3 ·','# GraphCPF V16 ·')
s=sub(s,'K=0 uses one fixed policy. Track 1 is v15_sota_v3 and Track 2 is stacked_sota_v3.',
        'K=0; fixed V16 primary: "+rk.PRIMARY+". V3 Track 1 is the legacy comparator for the paired columns. The prior.q and abstention fields describe V3 only.')
s=sub(s,'Prior diagnostics','Legacy V3 prior diagnostics',s.count('Prior diagnostics'))
s=s.replace('4500',ttl) if all('4500' not in line or len(line)<125 and 'pins' not in line for line in s.splitlines()) else s
if 'DEADLINE = campaign_start + '+ttl not in s:
    raise ValueError("unexpected timer")
p.write_text(s)
# Verify that extending the global watchdog cannot change an input hash.
def data(t):
    return ast.literal_eval(next(n.value for n in ast.parse(t).body
                       if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='DATA'))
plans=data(s)
if plans!=data((v3/'src/pipeline_v3.py').read_text()):
    raise RuntimeError("asset table must be unchanged")
if mode=='run':
    target=root.parents[1]/'data'
    target.mkdir()
    for plan in plans.values():
        for name,d in plan['pins'].items():
            if name.startswith('idx_'):
                x=(repo/'data'/name).read_bytes()
                if hashlib.sha256(x).hexdigest()!=d:
                    raise ValueError('Bad index '+name)
                (target/name).write_bytes(x)
for file in [*src.glob('*.py'),root/'summary16.py']:
    compile(file.read_bytes(),str(file),'exec')
print("V3 content pins and staged syntax OK",flush=True)
