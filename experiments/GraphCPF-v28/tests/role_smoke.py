"""Remote synthetic chain using the production roles. No benchmark data or labels."""
from pathlib import Path
import sys
import tempfile
import random

import v28_jobs as jobs
import v28_protocol as p


def fixture(path):
    rng=random.Random(281)
    node,indicator,edges,types,attr,labels=[],[],[],[],[],[]
    for i in range(128):
        m=rng.randrange(5,12)
        base=len(node)+1
        ids=[rng.randrange(4) for _ in range(m)]
        ids[0]=i%2
        node.extend(map(str,ids))
        indicator.extend([str(i+1)]*m)
        labels.append(str(i%2))
        attr.extend(str(rng.random()) for _ in ids)
        for a in range(m):
            b=(a+1)%m
            edges.extend([f'{base+a},{base+b}',f'{base+b},{base+a}'])
            types.extend([str(a%3)]*2)
    pins={}
    for name,rows in [('graph_indicator',indicator),('node_labels',node),('A',edges),
                      ('edge_labels',types),('node_attributes',attr),('graph_labels',labels)]:
        f=path/f'toy_{name}.txt'
        pin=p.put(f,('\n'.join(rows)+'\n').encode())
        if name!='graph_labels':
            pins[f.name]=pin
    extra=['toy_edge_labels.txt','toy_node_attributes.txt']
    spec=dict(raw_root=str(path),tu_dataset='toy',graphs=128,continuous_node_fields=[],
              node_type_field='toy_node_labels.txt',
              raw_sha256={k:v for k,v in pins.items() if k not in extra})
    return dict(inputs=spec,v19_only_extra_inputs=extra,v19_raw_sha256=pins)


def main(card):
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        d='toy'
        jobs.REG={d:fixture(root)}
        jobs.SEEDS=[3405]
        jobs.SCHEDULES=[(2,.003,.0001)]*27
        idx={s:list(range(s*32,(s+1)*32)) for s in p.DOM}
        jobs.partition=lambda reg:idx
        jobs.ordered_ids=lambda reg,s:idx[s]
        jobs.indexfiles=lambda reg:[root/'probe']*4
        p.put(root/'probe',b'probe')
        graph=root/'graphs'
        graph.mkdir()
        p.dispatch(jobs.prepare,[(d,graph,False)])
        graph_pins=jobs.validate_receipt(graph,[d,'graphs'])['files']
        for s in p.DOM:
            (root/f'y{s}').mkdir()
        p.dispatch(jobs.split,[(d,s,root,root/f'y{s}') for s in p.DOM])
        ypin=jobs.validate_receipt(root/'y0',[d,'source-labels',0],False)['files']['private']
        schedule=[p.D0]
        train=root/'train'
        train.mkdir()
        p.dispatch(jobs.train,[(d,0,root,train,schedule,graph_pins['0'],ypin)],cards=[card])
        producer=jobs.validate_receipt(train,[d,'train',0,schedule])
        fitpin=p.sha(train/'receipt.json')
        assert producer['shard']==ypin
        blind=root/'blind'
        blind.mkdir()
        p.dispatch(jobs.blind,[(d,0,1,root,blind,schedule,graph_pins['1'],train,fitpin)],cards=[card])
        seal=jobs.validate_receipt(blind,[d,'blind',0,1,schedule])
        assert seal['producer']==fitpin
        parts=list(jobs.slices(blind,seal))
        assert len(parts)==9
        import v28_score as score
        for s,t,se,key,loc in parts:
            block=score.load_block(loc,key)
            assert len(block['k'])==(1169115 if key=='S121' else 5)
        print('SYNTHETIC ROLES OK',card,producer['audit'],seal['audit'],flush=True)


if __name__=='__main__':
    main(p.query_card(int(sys.argv[1])) if len(sys.argv)>1 else None)
