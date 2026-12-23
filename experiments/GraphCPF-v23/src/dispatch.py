"""Linux execution envelope. Load the vendor's exact definitions, never rewrite them."""
import os, sys, json, hashlib, subprocess, socket, time, itertools, importlib.metadata
from pathlib import Path
from types import ModuleType
os.umask(0o077)
HERE=Path(__file__).resolve()
REPO=HERE.parents[3]
D=REPO.parent
V=HERE.parents[1]
BASE=REPO/'experiments/GraphCPF-v22-1'
SCRIPT=V/'scripts/run_graphcpf_v23.sh'
SYS=D/'deps'
sys.path[:0]=[str(BASE/'src'),str(SYS)]
import v221_role as tu
tu.DEPS=SYS
need=tu.need
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def record(p,obj):
    with p.open('x') as f:json.dump(obj,f,sort_keys=True,allow_nan=False)
    return sha(p)
def snapshot():
    files=sorted(x for x in REPO.rglob('*') if x.is_file())
    return hashlib.sha256(''.join(f'{sha(p)}  ./{p.relative_to(REPO)}\n' for p in files).encode()).hexdigest()
def packages():
    return dict(python=sys.version.split()[0],**{x:importlib.metadata.version(x) for x in ('torch','numpy','scikit-learn','scipy','joblib','threadpoolctl')})
def cards():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,pci.bus_id,uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [dict(zip(('index','name','pci','uuid','total','used','util'),r.split(', '))) for r in out.splitlines()]
def idle(card):
    need(int(card['used'])<100 and int(card['util'])<5 and int(card['total'])>=22000,'card not idle')
    need(card['uuid'] not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True),'active GPU process')
def init_env(card,tmp):
    tmp.mkdir()
    for k in ('CONFIGS','SEEDS','CONTROLS','SOURCES','TARGETS','SHARD','DEPS','GPU','PROFILE','INPUT','PYTHONPATH'):
        os.environ.pop(k,None)
    os.environ.update(REPO=str(REPO),DATA=str((D/'datasets').resolve()),INPUT='raw',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        CUDA_VISIBLE_DEVICES=card['uuid'] if card else '',DEVICE='cuda:0' if card else 'cpu',
        CUDA_CACHE_DISABLE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HOME=str(tmp),TMPDIR=str(tmp),XDG_CACHE_HOME=str(tmp))
def original(code,unit,profile,mode,out):
    ds,sh=unit.split('_')
    os.environ.update(DATASETS=ds,SHIFTS=sh,PROFILE=profile,OUT=str(out))
    m=ModuleType('original23')
    sys.argv=[sys.executable,str(SCRIPT),mode]
    exec(compile(code,str(SCRIPT),'exec'),m.__dict__)
    return m
def definitions():
    need(sha(SCRIPT)=='ce7126f40548bf091205a7b548a517d5b08e4ab21e6dde39f6e94cd39705cc46','script')
    return SCRIPT.read_text().split("<<'PY_V23'\n")[1].split("\nif MODE=='preflight':fit();sys.exit()")[0]
def inputs(unit):
    reg=read(BASE/'datasets'/unit/'plan.json')
    ds=reg['inputs']['tu_dataset']
    root=(D/'datasets'/ds).resolve(strict=True)
    spec=dict(reg['inputs'],raw_root=str(root))
    raw=[root/f for f in spec['raw_sha256']]
    idx=[REPO/f for f in reg['pins'] if f.endswith('.npy')]
    return reg,spec,raw,idx,tu.label_path(spec)
def lock(folder,allowed,denied,card=None):
    tmp=folder/'tmp'
    init_env(card,tmp)
    if sys.version_info.minor==12:
        import ctypes
        lib=ctypes.CDLL(str(Path(sys.prefix)/'lib/libiomp5.so'))
        lib.omp_get_max_threads()
    audit=tu.restrict([SCRIPT,BASE/'datasets',*allowed],[folder,tmp],denied,card,folder)
    record(folder/'landlock.json',dict(audit,card=card))
    print('Landlock PASS',folder,len(denied),flush=True)
def demo(code,folder,card):
    _,_,raw,_,label=inputs('NCI1_node')
    lock(folder,[],[label,*raw],card)
    m=original(code,'NCI1_node','main','fit',folder)
    m.smoke()
    equivalence(code,folder)
    g=m.toy(36)
    s=m.encoder(g)
    def signature(rows):
        return [(t.tobytes(),v.tobytes(),src.tobytes(),deg.tobytes()) for t,v,src,deg in m.enc(rows,s)]
    saved=signature(g)
    def trial(domains):
        train=domains[0]
        stat=m.encoder(train)
        x=m.enc(train,stat); target=m.enc(domains[1],stat)
        y=m.torch.arange(len(x),device=m.device).remainder(2).float()
        rec=(4,1,.0005,.15)
        st,w=m.startstate(x,y,stat,3405,rec)
        src,_=m.resume(st,x,y,w,3405,rec,'src',None,None)
        blind,_=m.resume(st,x,y,w,3405,rec,'target',m.CFG['main'],target)
        return (stat,signature(train),[tuple(p.shape) for p in src.parameters()],
                m.predict(src,x).tolist(),m.predict(src,target).tolist(),m.predict(blind,target).tolist())
    domains={0:g,1:m.toy(12,2),2:m.toy(11)}
    control=trial(domains)
    domains[2][0][0][0]=999
    domains[2].extend(m.toy(6,1))
    need(trial(domains)==control,'third domain changes')
    del domains[2]
    need(trial(domains)==control and signature(g)==saved,'third domain omitted')
    print('THIRD DOMAIN TRAIN + BLIND PASS',flush=True)
    rename=dict(zip(sorted(s[0]),m.np.random.default_rng(3405).permutation(list(s[0]))))
    renamed=[([rename[t] for t in x],*rest) for x,*rest in g]
    remap=({rename[k]:v for k,v in s[0].items()},*s[1:])
    toy=dict(nodes=[0,1],edges=[(0,1)],attr=[None,None])
    need(signature(m.rawgraphs([toy]))==signature(m.rawgraphs([dict(toy,edge_labels=[999])])),'edge isolation')
    need(signature(g)==[(t.tobytes(),v.tobytes(),src.tobytes(),deg.tobytes()) for t,v,src,deg in m.enc(renamed,remap)],'mapped categories')
    m.torch.manual_seed(3405)
    model=m.Model(len(s[0]),2,.15).to(m.device).eval()
    a=m.enc(g,s)
    with m.torch.no_grad():
        z=model(m.pack(a))
        need(m.torch.equal(z,model(m.pack(m.enc(renamed,remap)))),'same output on remapped ID')
        unknown=m.enc([([999]*len(x),*rest) for x,*rest in g],s)
        need(not unknown[0][0].any() and m.torch.isfinite(model(m.pack(unknown))).all(),'OOV')
        g[0][1][0]=1.
        need(m.torch.isfinite(model(m.pack(m.enc(g,s)))).all(),'continuous')
        need(m.torch.equal(z,model(m.pack(a))),'invariance')
        print('BOUNDARY PASS',m.torch.__version__,model.head.weight.shape,flush=True)
def pre(unit,folder,real=False):
    reg,spec,raw,idx,label=inputs(unit)
    lock(folder,raw+idx,[label])
    rows=tu.split_graphs(spec,tu.indices(reg))
    if real:
        record(folder/'receipt',{f'g{i}':record(folder/f'g{i}',g) for i,g in rows.items()})
    print('PREFLIGHT PASS',unit,[len(g) for g in rows.values()],flush=True)

def source(m,job,gs,label,stat,path):
    ds,sh,s,se,r=job
    torch=m.torch
    y=torch.tensor(label['y'],dtype=torch.float32,device=m.device)
    st,w=m.startstate(gs,y,stat,se,m.REC[r])
    data={'warm':[x.state_dict() for x in st],'w':w,'controls':{},'info':{}}
    for name,a in m.arms(r):
        if a not in ('src','proxy'):continue
        model,info=m.resume(st,gs,y,w,se,m.REC[r],a,m.CFG.get(name),gs if a=='proxy' else None)
        data['controls'][name,a]=model.state_dict()
        data['info'][name,a]=info
    torch.save(data,path)
    print('SOURCE',job,'vocab',len(stat[0]),'params',sum(p.numel() for p in st[0].parameters()),
          'views',len(data['controls']),flush=True)
def direction(m,job,gs,label,stat,path,target):
    ds,sh,s,se,r=job
    torch=m.torch
    y=torch.tensor(label['y'],dtype=torch.float32,device=m.device)
    data=torch.load(path,weights_only=True,map_location='cpu')
    st=m.newmodel(len(stat[0]),gs[0][1].shape[1],m.REC[r][-1])
    for x,sd in zip(st,data['warm'],strict=True):x.load_state_dict(sd)
    for name,a in m.arms(r):
        if a in ('src','proxy'):
            model=m.newmodel(len(stat[0]),gs[0][1].shape[1],m.REC[r][-1])[2]
            model.load_state_dict(data['controls'][name,a])
            info=data['info'][name,a]
        else:
            model,info=m.resume(st,gs,y,data['w'].to(m.device),se,m.REC[r],a,m.CFG[name],target)
        yield name,a,m.predict(model,target).cpu().tolist(),info
def equivalence(code,folder):
    for profile in ['main','sweep']:
        m=original(code,'NCI1_node',profile,'fit',folder)
        g=m.toy(36); stat=m.encoder(g);gs=m.enc(g,stat); target=m.enc(m.toy(12,2),stat)
        label=dict(y=[i%2 for i in range(len(gs))])
        for r in m.recipes:
            job=('NCI1','node',0,3405,r)
            path=folder/(profile+r)
            source(m,job,gs,label,stat,path)
            y=m.torch.tensor(label['y'],dtype=m.torch.float32,device=m.device)
            st,w=m.startstate(gs,y,stat,3405,m.REC[r])
            for name,a,z,info in direction(m,job,gs,label,stat,path,target):
                pool=None if a=='src' else (gs if a=='proxy' else target)
                model,info0=m.resume(st,gs,y,w,3405,m.REC[r],a,m.CFG.get(name),pool)
                need(m.predict(model,target).cpu().tolist()==z and info==info0,'split mismatch '+profile+name+a)
            print('EQUIVALENCE PASS',profile,r,flush=True)

CONFIG=read(V/'configs/plan.json')
HOST=socket.gethostname()
HOME=D/'work'/'run'
def units(ds):
    return [ds+'_'+x for x in ('node','edge')]
def combinations(ds):
    return [(u,i,se) for se in range(3405,3410) for i in range(4) for u in units(ds)]
def approve(pin):
    p=D/'approval.json'
    need(sha(p)==pin and p.stat().st_mode&0o222==0,'approval pin')
    a=read(p)
    ds=CONFIG['hosts'][HOST]
    need(a['run']==CONFIG['run'] and a['reviewer'] and a['reviewer'] not in a['author'],'scope')
    need(sha(V/'docs/GraphCPF_V23_Design_CN.md')==CONFIG['design'],'design')
    for u in units(ds):
        plan=read(V/'datasets'/u/'plan.json')
        need(plan['dataset']==u and sha(REPO/plan['registration'])==plan['sha256'],'registration')
    need(a['run']==D.name and a['snapshot']==snapshot() and a['versions']==packages()
         and a['host']==HOST and a['dataset']==ds and a['decision']=='PASS' and a['author']!=a['reviewer']
         and a['reviewer']!=a['controller'] and a['allow']==['prepare','fit','freeze']
         and a['user'] and a['signoff'] and a['review'] and a['primary']==CONFIG['primary'],'approval')
    return ds
def prep_labels(unit,s,folder):
    reg,spec,raw,idx,label=inputs(unit)
    lock(folder,idx+[label],raw)
    row=tu.split_labels(label,tu.indices(reg)[s],spec['graphs'])
    record(folder/'receipt',{'y':record(folder/'y',row)})
def paths(unit):
    root=HOME/unit
    return [root/'public'/f'g{i}' for i in range(4)],[root/f'label{i}'/'y' for i in range(4)]
def train(code,unit,s,seed,t,card,folder,pin):
    reg,spec,raw,idx,label=inputs(unit)
    graphs,ys=paths(unit)
    fit=folder.parent/'src'
    extra=[] if t<0 else [graphs[t],fit/'state']
    allowed=[*idx,graphs[s],ys[s],HOME/'prepare.json',*extra]
    if t>=0:allowed.append(fit/'done')
    deny=[D/'approval.json',label,*raw,*[p for p in graphs+ys if p not in allowed]]
    lock(folder,allowed,deny,card)
    start=time.monotonic()
    receipts=read(HOME/'prepare.json')
    for f in [graphs[s],ys[s]]+([graphs[t]] if t>=0 else []):
        need(receipts[str(f.relative_to(HOME))]==sha(f),'prepare receipt')
    label_data=read(ys[s])
    tally={}
    for profile in (['main','sweep'] if seed<=3406 else ['main']):
        m=original(code,unit,profile,'fit',folder)
        need(m.torch.cuda.device_count()==1 and m.torch.cuda.get_device_name()==card['name'],'GPU')
        _,index,_,idh=m.register(*unit.split('_'))
        need(index[s]==label_data['gids'],'source ids')
        g=m.rawgraphs(read(graphs[s]))
        stat=m.encoder(g);gs=m.enc(g,stat)
        if t>=0:target=m.enc(m.rawgraphs(read(graphs[t])),stat)
        for r in m.recipes:
            job=(*unit.split('_'),s,seed,r)
            key=m.identity(job,idh,label_data,index)
            name=profile+'-'+r
            if t<0:
                p=folder/'state'/name
                source(m,job,gs,label_data,stat,p)
                tally[name]=sha(p)
            else:
                p=fit/'state'/name
                need(read(fit/'done')['files'][name]==sha(p),'fit receipt')
                for c,a,z,info in direction(m,job,gs,label_data,stat,p,target):
                    dest=m.pname(*job[:2],s,t,seed,r,c,a)
                    need(not dest.exists(),'repeat')
                    m.save(dest,dict(job=job,target=t,config=c,arm=a,gids=index[t],classes=label_data['classes'],logit=z,info=info,key=key))
                    tally[str(dest.relative_to(folder))]=sha(dest)
            print('FINISHED',profile,job,t,round(time.monotonic()-start,2),flush=True)
    record(folder/'done',dict(approval=pin,unit=unit,source=s,target=t,seed=seed,files=tally,
           card=card,seconds=time.monotonic()-start,peak=m.torch.cuda.max_memory_allocated()))
def child(*args):
    subprocess.run([sys.executable,'-BsP',str(HERE),*map(str,args)],check=True)
def launch(ds,pin):
    selected=cards()
    for card in selected:idle(card)
    HOME.mkdir()
    for u in units(ds):
        (HOME/u).mkdir()
        child('graph',pin,u)
        for s in range(4):child('label',pin,u,s)
    record(HOME/'prepare.json',{str(p.relative_to(HOME)):read(p.parent/'receipt')[p.name]
                                for u in units(ds) for ps in paths(u) for p in ps})
    record(HOME/'devices.json',selected)
    workers=[subprocess.Popen([sys.executable,'-BsP',str(HERE),'worker',pin,c['index']]) for c in selected]
    status=[p.wait() for p in workers]
    need(not any(status),str(status))
    child('freeze',pin)
def worker(ds,pin,i):
    card=read(HOME/'devices.json')[i]
    need(cards()[i]['uuid']==card['uuid'],'GPU remapped')
    idle(card)
    for unit,s,seed in combinations(ds):
        root=HOME/unit/f'{s}-{seed}'
        try: root.mkdir()
        except FileExistsError: continue
        for t in [-1,*[t for t in range(4) if t!=s]]:
            child('task',pin,unit,s,seed,t,i)
        record(root/'complete',dict(gpu=i,unit=unit,source=s,seed=seed))
        print('BUNDLE DONE',unit,s,seed,i,flush=True)

def inventory(base):
    return {str(p.relative_to(base)):sha(p) for p in sorted(base.rglob('*')) if p.is_file()}
def freeze(code,ds,pin):
    folder=HOME/'blind'
    folder.mkdir()
    allowed=[];deny=[]
    for u in units(ds):
        _,_,raw,idx,label=inputs(u)
        deny.extend([label,*raw,*paths(u)[1]])
    for u,s,se in combinations(ds):
        p=HOME/u/f'{s}-{se}'
        allowed.extend(p/f't{t}' for t in range(4) if t!=s)
        allowed.extend([p/'complete',p/'src/done'])
    lock(folder,allowed,deny)
    counts={}
    for unit,profile in itertools.product(units(ds),('main','sweep')):
        m=original(code,unit,profile,'score',folder)
        m.ROOT.mkdir()
        record(m.ROOT/'plan.json',m.spec)
        total=0
        for job in m.jobs:
            _,_,s,se,r=job
            parent=HOME/unit/f'{s}-{se}'
            need((parent/'complete').exists() and read(parent/'src/done')['approval']==pin,'completion')
            files={}; keys=set()
            for t,c,a,dst in m.outputs(job):
                src=parent/f't{t}'
                info=read(src/'done')
                rel=dst.relative_to(folder)
                p=src/rel
                need(info['approval']==pin and info['files'][str(rel)]==sha(p),'output hash')
                data=read(p)
                need(data['job']==list(job) and (data['target'],data['config'],data['arm'])==(t,c,a),'identity')
                keys.add(data['key'])
                dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open('xb') as f:f.write(p.read_bytes())
                files[str(dst.relative_to(m.ROOT))]=sha(dst)
                total+=1
            need(len(keys)==1 and len(files)==len(m.outputs(job)),'key set')
            m.marker(job).parent.mkdir(exist_ok=True)
            record(m.marker(job),dict(key=keys.pop(),files=files))
        need(total==dict(main=240,sweep=360)[profile],'coverage')
        counts[unit+'-'+profile]=total
    commit=dict(approval=pin,host=HOST,counts=counts,files=inventory(folder))
    print('LOCAL BLIND FREEZE',record(folder/'freeze.json',commit),counts,flush=True)
def evaluate(code,ds,pin,release,phase):
    ticket=D/'release.json'
    need(sha(ticket)==release and ticket.stat().st_mode&0o222==0,'release pin')
    r=read(ticket)
    need(r['run']==D.name and r['authorize']=='score+verify' and set(r['freezes'])==set(CONFIG['hosts'])
         and all(len(x)==64 for x in r['freezes'].values()),'joint release')
    folder=HOME/phase
    folder.mkdir()
    frozen=HOME/'blind'
    allow=[frozen];deny=[D/'approval.json']
    for u in units(ds):
        _,_,raw,idx,label=inputs(u)
        allow.extend([*idx,label])
        deny.extend([*raw,*paths(u)[1]])
    if phase=='verify':allow.append(HOME/'score')
    lock(folder,allow,deny)
    manifest=frozen/'freeze.json'
    need(sha(manifest)==r['freezes'][HOST],'freeze')
    meta=read(manifest)
    need(meta['approval']==pin and meta['host']==HOST,'binding')
    for name,h in meta['files'].items():
        src=frozen/name
        need(sha(src)==h,'frozen object')
        if len(Path(name).parts)<2:continue
        dst=folder/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open('xb') as f:f.write(src.read_bytes())
    hashes={}
    for unit,profile in itertools.product(units(ds),('main','sweep')):
        m=original(code,unit,profile,'score',folder)
        need(m.js(read(m.ROOT/'plan.json'))==m.js(m.spec),'plan')
        m.score()
        for f in ['per_seed.csv','directions.csv','summary.csv']:
            p=m.ROOT/f
            hashes[str(p.relative_to(folder))]=sha(p)
    result=dict(release=release,hashes=hashes)
    if phase=='verify':
        first=HOME/'score'
        need(read(first/'receipt')==result and all(sha(first/f)==h for f,h in hashes.items()),'rescore mismatch')
        result.update(rescored=True)
        print('INDEPENDENT VERIFY rescored=True',flush=True)
    record(folder/'receipt',result)
def main():
    mode,pin,*argv=sys.argv[1:]
    code=definitions()
    if mode in ('pre','demo'):
        folder=D/'work'/argv[0]
        folder.mkdir()
        if mode=='demo':
            card=cards()[int(pin)]
            idle(card)
            demo(code,folder,card)
        else:pre(pin,folder)
        return
    if mode=='snapshot':
        print(json.dumps(dict(snapshot=snapshot(),host=HOST,versions=packages(),cards=cards())))
        return
    ds=approve(pin)
    if mode=='launch':launch(ds,pin)
    elif mode=='worker':worker(ds,pin,int(argv[0]))
    elif mode=='freeze':freeze(code,ds,pin)
    elif mode in ('score','verify'):evaluate(code,ds,pin,argv[0],mode)
    else:
        unit=argv[0]
        need(unit in units(ds),'scope')
        if mode=='graph':
            folder=HOME/unit/'public'
            folder.mkdir()
            pre(unit,folder,True)
        elif mode=='label':
            s=int(argv[1]);need(s in range(4),'source')
            folder=HOME/unit/f'label{s}'
            folder.mkdir()
            prep_labels(unit,s,folder)
        elif mode=='task':
            s,se,t,i=map(int,argv[1:])
            need((unit,s,se) in combinations(ds) and -1<=t<4 and t!=s,'task scope')
            folder=HOME/unit/f'{s}-{se}'/('src' if t<0 else f't{t}')
            folder.mkdir()
            if t<0:(folder/'state').mkdir()
            train(code,unit,s,se,t,read(HOME/'devices.json')[i],folder,pin)
        else:raise ValueError(mode)
if __name__=='__main__':main()
