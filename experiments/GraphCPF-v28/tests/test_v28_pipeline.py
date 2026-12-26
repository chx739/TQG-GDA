"""Remote only. No real graphs or external approval needed for the synthetic chain."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import v28_jobs as jobs
import v28_protocol as protocol


def synthetic(card):
    import numpy as np
    import v28_score as score
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        rng=np.random.default_rng(3405)
        graphs=[]
        for j in range(40):
            m=j%8+2
            a=np.arange(m-1)
            graphs.append((rng.integers(0,4,size=m),
                           np.stack([np.r_[a,a+1],np.r_[a+1,a]])))
        y=np.arange(len(graphs))%2
        device=protocol.device_for(card)
        for h in [13,0]:
            dest=tmp/str(h)
            dest.mkdir()
            output=dest/'export'
            output.mkdir()
            with patch.object(jobs,'SEEDS',[3405]),patch.object(jobs,'SCHEDULES',[(2,.003,.0001)]*27):
                pins,private=jobs.train_schedule(graphs,y,device,h,{},dest,output,True)
            def get(name):
                return jobs.load(output/name,pins[name])
            import v28_source as src
            common=get('common')
            heads=[src.join_head(c,r) for c,r in zip(common,get(f'net-{h}-3405'),strict=True)]
            bundles=get(f'risk-{h}')
            blocks=[]
            for repeat in range(2):
                file=dest/f'archive-{repeat}'
                sizes=jobs.archive_seed(heads,graphs[:16],bundles,device,h,file,
                                        lambda b,v: blocks.append(b['k'][3]),strong=np.linspace(-1,1,16))
                pos=0
                for j,n in enumerate(sizes):
                    b=score.load_block((file,pos,n),jobs.key(h,j))
                    scores=score.score_block(b,y[:16])
                    assert len(scores['ACC'])==(1169115 if jobs.key(h,j)=='S121' else 5)
                    pos+=n
                assert pos==file.stat().st_size
            assert protocol.sha(dest/'archive-0')==protocol.sha(dest/'archive-1')
            assert len(blocks)==(2 if h==13 else 0)
            print('SYNTHETIC',device,'archive equality',h,flush=True)


class Boundary(unittest.TestCase):
    def test_synthetic_cpu(self):
        synthetic(None)

    def test_receipt_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            pin=protocol.put(path/'data',b'bytes')
            protocol.put(path/'receipt.json',dict(audit=dict(abi=3,denied=['denied']),
                         files={'data':pin},identity=['fixture','graphs']))
            jobs.validate_receipt(path,['fixture','graphs'])
            (path/'data').write_bytes(b'x')
            with self.assertRaises(ValueError):
                jobs.validate_receipt(path,['fixture','graphs'])

    def test_metadata_does_not_touch_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            ident=['demo','source-labels',2]
            protocol.put(path/'receipt.json',dict(audit=dict(abi=1,denied=['x']),
                         files={'private':'a'*64},identity=ident))
            with patch.object(jobs,'sha',side_effect=AssertionError('private read')):
                jobs.validate_receipt(path,ident,full=False)
                with self.assertRaises(ValueError):
                    jobs.validate_receipt(path,ident)
                with self.assertRaises(ValueError):
                    jobs.validate_receipt(path,['demo','source-labels',3],full=False)

    def test_approved_identity_and_scope(self):
        import socket
        run=Path('/tmp/synthetic')
        spec=dict(snapshot='mock-source-digest',data_index_sha256='test',versions={})
        doc=dict(**spec,verdict='PASS',coordinator_signoff='ctrl',user_run_auth='test only',
                 review_sha256='test',checklist_refs=['test'],approval_id='synth',
                 reviewer_session='reviewer',author_sessions=['author'],session='runner',
                 run_id=run.name,root=str(run),host=socket.gethostname(),primary_key='R0.A01',
                 dataset_shifts=protocol.IDS,allowed_actions=['pilot'],model=protocol.MODEL)
        protocol.approval(doc,spec,'pilot',run,'runner')
        for change in [dict(snapshot='stale'),dict(reviewer_session='author'),
                       dict(reviewer_session='runner'),dict(allowed_actions=['verify']),
                       dict(host='elsewhere'),dict(data_index_sha256='wrong')]:
            with self.assertRaises(ValueError):
                protocol.approval({**doc,**change},spec,'pilot',run,'runner')

    def test_reconstructed_source_pins(self):
        import numpy as np
        import v28_pipeline as p
        indices={i:[2*i+1,2*i] for i in range(4)}
        labels={i:np.array([1,0]) for i in indices}
        pins={str(i):protocol.digest(protocol.encode(dict(gids=gids,y=[1,0])))
              for i,gids in indices.items()}
        p.verify_labels(indices,labels,pins)
        with self.assertRaises(ValueError):
            p.verify_labels({**indices,2:[4,5]},labels,pins)
        labels[1][0]=0
        with self.assertRaises(ValueError):
            p.verify_labels(indices,labels,pins)

    def test_credential(self):
        with self.assertRaises((ValueError,KeyError)):
            protocol.approval({'verdict':'HOLD'},{},'train',Path('/tmp'),'x')


if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='gpu':
    # Standalone clean process. Exercise the Linux guard before importing torch/numpy.
    import v28_tu as tu
    card=protocol.query_card(int(sys.argv[2]))
    with tempfile.TemporaryDirectory() as td:
        td=Path(td)
        sentinel=td/'denied'
        sentinel.write_text('probe')
        work=td/'sandbox'
        work.mkdir()
        def smoke(card):
            protocol.runtime(card,work)
            print(tu.restrict([], [work], [sentinel],card,work),flush=True)
            synthetic(card)
        protocol.dispatch(smoke,[()],cards=[card])
elif __name__=='__main__':
    unittest.main()
