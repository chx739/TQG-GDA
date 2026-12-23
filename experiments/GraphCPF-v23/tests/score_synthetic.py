"""Synthetic score-only integration, real raw data is denied. No user labels."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import dispatch as d
folder=d.D/'work'/sys.argv[1]
folder.mkdir()
unit='PROTEINS_edge'
reg,spec,raw,idx,label=d.inputs(unit)
code=d.definitions()
d.lock(folder,idx,[label,*raw])
os.environ['DATA']=str(folder/'dummy')
# original() uses DATA from init_env only at lock time
p=folder/'dummy'/'PROTEINS'/'PROTEINS_graph_labels.txt'
p.parent.mkdir(parents=True)
p.write_text(''.join(str(i%2)+'\n' for i in range(spec['graphs'])))
hashes=[]
for run in ['first','second']:
    m=d.original(code,unit,'main','score',folder/run)
    inp,index,_,idh=m.register('PROTEINS','edge')
    d.need(m.tu.label_path(inp)==p,'synthetic only')
    for job in m.jobs:
        _,_,s,se,r=job
        data=m.tu.split_labels(p,index[s],spec['graphs'])
        key=m.identity(job,idh,data,index)
        files={}
        for t,c,a,dest in m.outputs(job):
            m.save(dest,dict(job=job,target=t,config=c,arm=a,gids=index[t],classes=data['classes'],
                 logit=[float(i%3-1) for i in index[t]],info={},key=key))
            files[str(dest.relative_to(m.ROOT))]=m.sha(dest)
        m.save(m.marker(job),dict(key=key,files=files))
    m.score()
    hashes.append([m.sha(m.ROOT/f) for f in ['per_seed.csv','directions.csv','summary.csv']])
d.need(hashes[0]==hashes[1],'synthetic replay')
print('SYNTHETIC SCORE REPLAY PASS')
