"""Parse the local reference, retaining the order of the printed direction headers."""
from pathlib import Path
import re,numpy as np
def reference():
    doc=Path('/root/autodl-tmp/TQG-GDA/docs/disrfm_baseline.md').read_text()
    target={};avg={}
    for block in doc.split('## Table ')[1:]:
        n=int(block.split('：')[0])
        if not 17<=n<=22:continue
        ds,sh=block.split('：')[1].split()[:2]
        def cells(prefix):
            row=next(r for r in block.splitlines() if r.startswith('| '+prefix+' |'))
            return [k.strip() for k in row.strip('|').split('|')][1:]
        cols=cells('Methods')
        for k in ['E','S','H']:
            v=cells('DisRFM-'+k)
            assert len(v)==len(cols)==13
            vals=[]
            for name,x in zip(cols[:-1],v[:-1]):
                i,j=map(int,re.findall(r'\d',name))
                vals.append(float(x.split('±')[0]))
                target[sh,ds,i,j,k]=vals[-1]
            avg[sh,ds,k]=float(v[-1])
            assert abs(np.mean(vals)-float(v[-1]))<.005001
    assert len(target)==216 and len(avg)==18
    return avg,target
if __name__=='__main__':print(reference()[0])
