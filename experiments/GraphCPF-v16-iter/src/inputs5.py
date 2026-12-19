from common import *
from sandbox3 import restrict_self
T=Path(__file__).resolve().parent
R4=B/'round4'
datasets=['Mutagenicity','NCI1','PROTEINS']
def rawfiles(ds):
    root=D/'datasets'/ds
    return [root/f'{ds}_{key}.txt' for key in ['A','node_labels','graph_indicator','edge_labels','node_attributes'] if (root/f'{ds}_{key}.txt').exists()]
def shards(sh,ds):
    return [ROOT[sh].parent/'snapshot/data'/f'{"idx" if sh=="Edge" else "node"}_{ds}_{t}.npy' for t in range(4)]
def denied(sh,ds,s):
    return [ROOT[sh]/ds/f'private{t}/labels.npy' for t in range(4) if s!=t]+[D/f'datasets/{ds}/{ds}_graph_labels.txt',
             B/'results/decision_all/diagnostics.csv',B/'round2/results/pairs.csv',B/'round3/results/upgrade/summary.csv',R4/'results/fuse4/summary.csv',B/'ROUND4_REPORT.md']
def all_denied():
    return [w/ds/f'private{t}/labels.npy' for w in ROOT.values() for ds in datasets for t in range(4)]+[D/f'datasets/{ds}/{ds}_graph_labels.txt' for ds in datasets]
def load_cert(root,filename):
    return json.loads(checked(root/f'seals/{filename}.json',(root/'seals/freeze.sha256').read_text().split()[0]))
def unpack(path,hashes,base):
    return dict(np.load(io.BytesIO(checked(base/path,hashes[path]))))
def isolate(stage,sh,ds,s):
    src=Path(sh)/ds/str(s);out=T/stage/src
    shard=ROOT[sh]/ds/f'private{s}/labels.npy'
    allowed=[shard,R4/'seals/freeze.sha256',R4/'seals/fuse4.json',B/'replay'/src]
    if stage=='train5':
        allowed.extend([T/'prep'/ds,*shards(sh,ds)])
    else:
        allowed.extend([R4/'fuse4'/src,B/'round2/gpu'/src,B/f'round2/seals/fusion_{ds}.json',T/'train5'/src,T/'seals/banks.json',T/'seals/banks.sha256'])
    restrict_self(allowed,[out],denied(sh,ds,s),f'{stage} {sh} {ds} {s}')
    cert=load_cert(R4,'fuse4')
    y=np.load(shard)
    def replay(t):
        assert s!=t
        return unpack(f'../replay/{src}/{t}.npz',cert['extra'],R4)
    return src,out,y,replay,cert
