"""Read no labels until verifying the freeze. Independent of the model, policy and scoring modules."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from scipy.special import expit,logit
from checkviews5 import verify_fits,verify_features,kernel_features
import hashlib,json,csv
T=Path(__file__).resolve().parent;B=T.parent;D=Path('/root/autodl-tmp')
O=T/'results/fuse5'
roots={'Edge':D/'graphcpf-v16/job_ZhrYZPIV','Node':D/'graphcpf-v16-nodeshift/job_fQCGfQ0n'}
def read(path):
    with path.open() as fp:return list(csv.DictReader(fp))
def sha(path,digest):
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest,path
    return data
def near(x,y,tol=1.e-9):
    err=np.max(np.abs(np.array(x,dtype=float)-np.array(y,dtype=float)))
    assert err<tol,err
def bundle(path):return dict(np.load(path))
def check_rule(a,p,h,old,proof,features,bank,t,ys):
    fold=h['fold']
    assert np.array_equal(fold,bank['fold'])
    for key in ('Guard','V3pre','V3','V16','Round4'):assert np.array_equal(a[key],old[key])
    assert np.array_equal(a['Round3_NewMean'],old['NewMean'])
    u=expit(h['b']+h['x'][:,0]);d=0
    for j in range(5):
        v=fold==j
        d+=v.mean()*(u[v&(ys==1)].mean()-u[v&(ys==0)].mean())
    g=np.clip(3.-.5*d*np.sqrt(len(ys)),0,1)
    near(d,a['_d']);near(g,a['_g']);near(old['_q'],a['_q'])
    large=np.median(h['tt'])>np.median(h['ss'])
    ratio=np.median(h['tt'])/np.quantile(h['ss'],.95)
    mult=1/(1+(np.log2(max(1.,ratio))/.75)**4) if g==0 else 1.
    near(large,a['_large']);near(mult,a['_shrink']);near(ratio,a['_ratio'])
    X=np.column_stack([proof['X'],bank['ring_oof'],bank['wl_oof']])
    c,b=p['parameters'].T;Z=X*c+b
    errors=expit(Z)-ys[:,None]
    grad=np.array([(errors*X).mean(0)+.002*(c-1),errors.mean(0)+.002*b])
    near(np.clip(p['parameters']-grad.T,[.03,-4],[4,4]),p['parameters'],1.e-5)
    w=p['weights'];near(w.sum(),1);assert min(w)>=-1.e-10
    derivative=Z.T@(expit(Z@w)-ys)/len(ys)+.008*w
    kkt=w@derivative-min(derivative)
    assert kkt<1.e-6
    coeff=mult*w
    core=[0,3];coeff[core]+=(1-mult)*(w[core]+.02)/(sum(w[core])+.04)*(1-sum(w[core]))+(1-mult)*w[core]
    near(coeff,p['adjusted']);near(coeff.sum(),1.)
    for j,key in enumerate('vnsrw'):
        near(coeff[j],a['_w'+key]);near(w[j],a['_pre'+key])
        near(np.logaddexp(0,(1.-2*ys)*Z[:,j]).mean(),a['_loss'+key])
    proxy=Z@coeff
    near(np.logaddexp(0,(1.-2*ys)*proxy).mean(),a['_nll'])
    dx=features['xs']-features['xs'].mean();slope=a['_slope'][0]
    deriv=dx@(expit(proxy+slope*dx)-ys)+2*slope
    near(np.clip(slope-deriv,-1.5,1.5),slope,.003)
    for j in range(5):
        M=np.column_stack([logit(old['V3pre'][j]),proof['signals_net'][j],proof['tree_matches'].mean(0),
                           bank[f'ring{t}'][5+j],bank[f'wl{t}'][5+j]])*c+b
        near(expit(M[:,3]),a['RingGINE'][j]);near(expit(M[:,4]),a['NormWL'][j])
        raw=M@coeff;near(expit(raw),a['Raw5'][j]);near((raw>=0).mean(),a['_raw_rate'][j])
        k=int((old['Guard'][j]>=.5).sum());near(k/len(raw),a['_guard_rate'][j])
        order=np.argsort(-raw,kind='stable')
        off=raw.max()+.01 if not k else (raw.min()-.01 if k==len(raw) else raw[order[k-1:k+1]].mean())
        locked=raw-off
        locked[order[k:]]=np.minimum(locked[order[k:]],-1.e-12)
        scale=np.clip(M[:,0].std()/np.maximum(.01,M.std(0)),.5,2)
        rank=(M-M.mean(0))@(scale*coeff)
        spread=np.clip(proxy.std()/max(.05,rank.std()),.60,1.25)
        near(spread,a['_scale'][j])
        z=rank*spread+slope*(features['xt']-features['xt'].mean())+a['_shift'][j]
        near(expit(z).mean(),old['_q'][j])
        open_logit=g*z+(1-g)*locked
        primary=(locked if large else raw) if g==0 else open_logit
        for name,expected in [('Round5',primary),('R5_RawClosed',raw if g==0 else open_logit),
                              ('R5_AnchorClosed',locked if g==0 else open_logit)]:
            near(a[name][j],expit(expected))
            assert np.array_equal(a[name][j]>=.5,expected>=0)
        if g==0:
            assert int((a['R5_AnchorClosed'][j]>=.5).sum())==k
            assert np.array_equal(a['Round5'][j],a['R5_AnchorClosed' if large else 'R5_RawClosed'][j])
    return float(kkt),g,large
def measure(v,y):
    n=y.sum();neg=len(y)-n
    auc=(rankdata(v)[y==1].sum()-n*(n+1)/2)/(n*neg)
    tp=np.count_nonzero((y==1)&(v>=.5));tn=np.count_nonzero((y==0)&(v<.5))
    ll=-(np.log(v[y==1].clip(np.finfo(float).tiny)).sum()+np.log((1-v[y==0]).clip(np.finfo(float).tiny)).sum())/len(y)
    return np.array([100*(tp+tn)/len(y),100*auc,50*(tp/n+tn/neg),ll,100*(tp+neg-tn)/len(y)])
def run():
    rec=json.loads(sha(T/'seals/freeze.json',(T/'seals/freeze.sha256').read_text().split()[0]))
    assert rec['primary']=='Round5' and len(rec['vectors'])==72
    for section in ('inputs','code','vectors'):
        for name,digest in rec[section].items():sha(T/name,digest)
    assert 'Landlock EACCES 27 paths' in (T/'logs/freeze5').read_text()
    def rows(file,keys):
        rows=read(O/f'{file}.csv')
        idx={tuple(r[k] for k in keys.split()):r for r in rows}
        assert len(idx)==len(rows)
        return idx
    trace=rows('trace','shift dataset s t seed')
    seed=rows('seeds','shift dataset s t method seed')
    pairs=rows('directions','shift dataset s t method')
    summary=rows('summary','shift dataset method');macro=rows('macro','shift method')
    def check(row,vals):
        expected=np.array([float(row[k]) for k in ['ACC','AUC','Balanced','NLL','positive']])
        errors.append(float(np.max(abs(vals-expected))))
    errors=[];wls=[];gaps=[];contexts=fits=shards=count=0;seen=defaultdict(list);devices={};branches=defaultdict(int)
    for ds in ['Mutagenicity','NCI1','PROTEINS']:
        f,meta=verify_features(ds);kernel=kernel_features(f)
        assert 'Landlock EACCES 27 paths' in (T/f'logs/chem5_{ds}').read_text()
        labels=np.loadtxt(D/'datasets'/ds/f'{ds}_graph_labels.txt',dtype=int)-int(ds=='PROTEINS')
        for sh,root in roots.items():
            ids=[np.load(root/'snapshot/data'/f'{"idx" if sh=="Edge" else "node"}_{ds}_{j}.npy') for j in range(4)]
            assert np.array_equal(np.sort(np.concatenate(ids)),np.arange(len(labels)))
            for i,ix in enumerate(ids):
                assert np.array_equal(labels[ix],np.load(root/'runs'/ds/f'private{i}/labels.npy'));shards+=1
            grouped=defaultdict(list)
            for s,ix in enumerate(ids):
                src=f'{sh}/{ds}/{s}'
                for name in ('train5','fuse5','preflight5'):
                    text=(T/f'logs/{name}_{sh}_{ds}_{s}').read_text()
                    assert f'{name} {sh} {ds} {s} Landlock EACCES 9 paths' in text and 'Traceback' not in text
                    if name=='train5':
                        device=[l.split()[-1] for l in text.splitlines() if 'NVIDIA GeForce RTX 4080 SUPER' in l]
                        assert len(device)==1 and devices.setdefault(sh,device[0])==device[0]
                        assert text.count('RingGINE epoch 100')==1 and text.count('NormWL fit ')==10
                        fits+=20
                    contexts+=1
                bank=bundle(T/f'train5/{src}/bank.npz')
                wls.append(verify_fits(bank,kernel,ids,s,labels[ix]))
                for t,it in enumerate(ids):
                    if t==s:continue
                    rel=f'{src}/{t}'
                    prefix=(sh,ds,str(s),str(t))
                    a=bundle(T/f'fuse5/{rel}.npz')
                    proof=bundle(T/f'fuse5/{rel}.proof.npz')
                    old=bundle(B/f'round4/fuse4/{rel}.npz')
                    oldp=bundle(B/f'round4/fuse4/{rel}.proof.npz')
                    h=bundle(B/f'replay/{rel}.npz')
                    fs=bundle(B/f'round2/gpu/{rel}.npz')
                    assert np.array_equal(h['ss'],np.bincount(f['g'])[ix]) and np.array_equal(h['tt'],np.bincount(f['g'])[it])
                    gap,g,large=check_rule(a,proof,h,old,oldp,fs,bank,t,labels[ix]);gaps.append(gap)
                    key='open' if g==1 else ('partial' if g>0 else ('anchored' if large else 'raw'))
                    branches[key]+=1
                    y=labels[it]
                    for j in range(5):
                        detail=trace[prefix+(str(j),)]
                        near(float(detail['truth']),y.mean())
                        for field in a:
                            if field.startswith('_'):near(float(detail['intercept' if field=='_shift' else field[1:]]),a[field][j])
                    for name in rec['methods']:
                        vals=[];assert a[name].shape==(5,len(y))
                        for j,v in enumerate(a[name]):
                            vals.append(measure(v,y));count+=1
                            check(seed[prefix+(name,str(j))],vals[-1])
                        avg=np.mean(vals,axis=0)
                        check(pairs[prefix+(name,)],avg);grouped[name].append(avg)
            for name,values in grouped.items():
                assert len(values)==12
                agg=np.mean(values,axis=0)
                check(summary[sh,ds,name],agg)
                seen[sh,name].append(agg)
        print('verified',ds,meta['rings'],flush=True)
    for key,parts in seen.items():
        assert len(parts)==3
        check(macro[key],np.mean(parts,axis=0))
    assert count==len(seed)==360*len(rec['methods']) and len(pairs)==72*len(rec['methods']) and max(errors)<1.e-9
    assert len(set(devices.values()))==2 and contexts==72 and shards==24 and fits==480
    artifact=dict(vectors=count,shards=shards,contexts=contexts,fits=fits,devices=devices,branches=dict(branches),
                  max_metric_error=max(errors),max_kkt_gap=max(gaps),max_WL_prediction_error=max(x[0] for x in wls),
                  max_WL_gradient=max(x[1] for x in wls),methods=rec['methods'])
    print(artifact)
    (O/'audit.json').write_text(json.dumps(artifact,indent=2))
if __name__=='__main__':run()
