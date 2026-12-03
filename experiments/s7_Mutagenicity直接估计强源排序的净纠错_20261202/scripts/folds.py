"""Exactly half-size target reference folds shared across all overlapping graph IDs."""
import hashlib
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from access import archive

def joint_reference(pools,salt):
    names=sorted(pools)
    identities={k:set(ids) for k,ids in pools.items()}
    strata=defaultdict(list)
    for i in sorted(set.union(*identities.values())):
        group=tuple(k for k in names if i in identities[k])
        strata[group].append(i)
    groups=sorted(strata)
    A=np.asarray([[name in group for group in groups] for name in names],dtype=float)
    sizes=np.asarray([len(strata[g]) for g in groups])
    wanted=np.asarray([len(identities[k])//2 for k in names])
    # Split each membership stratum as evenly as possible; exact domain totals determine which
    # odd strata get the extra reference ID. The optimization uses only graph membership.
    tie=np.asarray([int.from_bytes(hashlib.sha256(f'{salt}:{group}'.encode()).digest()[:4],'big')/2**32 for group in groups])
    ans=milp(tie,integrality=np.ones(len(groups)),bounds=Bounds(sizes//2,(sizes+1)//2),
             constraints=LinearConstraint(A,wanted,wanted))
    if not ans.success:
        raise ValueError('No globally consistent balanced role allocation for these rosters')
    take=np.rint(ans.x).astype(int)
    if not np.array_equal(A@take,wanted):
        raise ValueError('Numerical graph allocation mismatch')
    reference=set()
    for group,n in zip(groups,take):
        ordered=sorted(strata[group],key=lambda i:(hashlib.sha256(f'{salt}:{i}'.encode()).digest(),i))
        reference.update(ordered[:n])
    return reference

@lru_cache(None)
def reference_ids(salt):
    f,s3,_,_=archive()
    return joint_reference(dict(f['A'],S3=s3['roles']['fit']),salt)

def reference_fold(ids,salt):
    ref=reference_ids(salt)
    return [i for i in ids if i in ref],[i for i in ids if i not in ref]

