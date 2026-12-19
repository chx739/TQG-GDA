"""Recompute the reported cells and win counts from the audited seed table."""
from pathlib import Path
import csv,hashlib,json,re,numpy as np
from references5 import reference
T=Path(__file__).resolve().parent;O=T/'results/fuse5'
doc=T.parent/'ROUND5_REPORT.md';text=doc.read_text()
def read(file):
    with (O/file).open() as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(T/'seals/freeze.json')==(T/'seals/freeze.sha256').read_text().split()[0]
manifest=json.loads((T/'seals/freeze.json').read_bytes())
for section in ['code','inputs','vectors']:
    for p,d in manifest[section].items():assert digest(T/p)==d,p
assert json.loads((O/'audit.json').read_text())['max_metric_error']<1.e-9
ref,dref=reference()
seeds=read('seeds.csv');assert len(seeds)==4320
sets=['Mutagenicity','NCI1','PROTEINS']
methods=['Round5','R5_AnchorClosed','R5_RawClosed']
def get(row):return [v.strip() for v in row.strip('|').split('|')]
def values(rows,method,field='ACC'):
    z=[float(k[field]) for k in rows if k['method']==method]
    assert z
    return np.mean(z)
summary=text.split('## Direction wins against DisRFM-H')[1].split('## Why the threshold mattered')[0]
for sh in ['Edge','Node']:
    rs=[r for r in seeds if r['shift']==sh]
    totals=text.split(f'### {sh} Shift')[1].split('Round5 moved')[0]
    displays={'Round5':'**Round5 · primary**','Round3_NewMean':'Round 3 NewMean'}
    for m in manifest['methods']:
        cells=get(next(line for line in totals.splitlines() if line.startswith('| '+displays.get(m,m)+' |')))
        for i,ds in enumerate(sets):
            assert cells[1+i]==f"{values([k for k in rs if k['dataset']==ds],m):.4f}"
        assert cells[4]==f'{values(rs,m):.4f}'
        for idx,field in [(6,'AUC'),(7,'Balanced'),(8,'NLL')]:
            assert abs(float(cells[idx])-values(rs,m,field))<=(.00005001 if idx==8 else .005001)
    for ds in sets:
        block=text.split(f'### {ds} · {sh} Shift')[1].split('##')[0]
        lines=[get(line) for line in block.splitlines() if re.match(r'^\| [0-3]→[0-3] \|',line)]
        assert len(lines)==12
        counts=[0,0,0];seen=set()
        for line in lines:
            i,j=line[0].split('→');seen.add((i,j))
            h=dref[sh,ds,int(i),int(j),'H']
            assert abs(h-float(line[2]))<1.e-8
            sub=[r for r in rs if r['dataset']==ds and r['s']==i and r['t']==j]
            assert len(sub)==60
            for u,m in enumerate(methods):
                v=values(sub,m);counts[u]+=int(v>h)
                assert abs(v-float(line[[3,5,6][u]]))<(.005001 if u else .00005001)
            assert abs(values(sub,methods[0])-h-float(line[4]))<.00005001
            assert abs(values(sub,'Round4')-float(line[7]))<.005001
            for c,f in [(8,'AUC'),(9,'Balanced'),(10,'NLL'),(11,'positive')]:
                assert abs(values(sub,methods[0],f)-float(line[c]))<(.00005001 if c==10 else .005001)
        assert len(seen)==12
        cells=get(next(line for line in summary.splitlines() if line.startswith(f'| {sh} | {ds} |')))
        assert [f'{x}/12' for x in counts]==cells[5::3]
        print(sh,ds,counts)
with (T/'seals/reported.sha256').open('w') as out:
    for path in [doc,T/'analyze5.py',T/'report5.py',T/'check_report5.py',T/'logs/freeze5',T/'logs/score5',T/'logs/audit5',*sorted(O.glob('*.csv')),O/'audit.json']:
        out.write(digest(path)+'  '+str(path)+'\n')
print('All 72 direction rows, all 24 method summaries and 18 win counts checked')
