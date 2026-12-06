"""Permutation-invariant graph measurements and source-only vocabularies."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from s9_io import load, save, save_npz


def ring_role(neighbors, edges):
    """An undirected edge belongs to a short cycle iff a ≤7-step bypass exists."""
    d_ring = [0]*len(neighbors)
    visited = [0]*len(neighbors)
    for mark, (u, w) in enumerate(edges, start=1):
        if len(neighbors[u]) < 2 or len(neighbors[w]) < 2:
            continue
        queue = [u]
        visited[u] = mark
        found = False
        for _ in range(7):
            following = []
            for v in queue:
                for nxt in neighbors[v]:
                    if v == u and nxt == w:
                        continue
                    if nxt == w:
                        found = True
                        break
                    if visited[nxt] != mark:
                        visited[nxt] = mark
                        following.append(nxt)
                if found:
                    break
            if found or not following:
                break
            queue = following
        if found:
            d_ring[u] += 1
            d_ring[w] += 1
    if 1 in d_ring:
        raise ValueError('A vertex incident to a short cycle must have at least two short-cycle edges')
    return [0 if d == 0 else 1 if d == 2 else 2 for d in d_ring]


def graph_values(atoms, edges, bonds):
    n = len(atoms)
    if n == 0 or len(edges) != len(bonds):
        raise ValueError('Invalid graph size or bond count')
    atom = list(map(int, atoms))
    adj = [[] for _ in atom]
    types = [[] for _ in atom]
    for (a, b), bond in zip(edges, bonds, strict=True):
        adj[a].append(b)
        adj[b].append(a)
        types[a].append((int(bond), atom[b]))
        types[b].append((int(bond), atom[a]))
    deg = list(map(len, adj))
    avg, shell = [], []
    for i, row in enumerate(adj):
        avg.append(sum(deg[j] for j in row)/len(row) if row else 0.)
        two = set(row)
        two.add(i)
        for j in row:
            two.update(adj[j])
        shell.append(len(two))
    sig = [(a, tuple(sorted(b))) for a,b in zip(atom,types,strict=True)]
    return sig, ring_role(adj,edges), avg, shell


def undirected(edge_index, edge_types):
    """Check exact reciprocal typed edges and preserve identical endpoint IDs."""
    if edge_index.shape != (2,len(edge_types)):
        raise ValueError('Malformed directed molecular edge table')
    pairs = {}
    for a,b,t in zip(*edge_index.tolist(), edge_types.tolist(), strict=True):
        if a == b:
            raise ValueError('Molecular edge is a self loop')
        key = (min(a,b),max(a,b))
        bit = 1 if a < b else 2
        old_t, old_bits = pairs.get(key,(t,0))
        if t != old_t or bit & old_bits:
            raise ValueError('Missing or inconsistent reciprocal edge')
        pairs[key] = t, old_bits | bit
    if len(pairs)*2 != len(edge_types) or any(bits != 3 for _,bits in pairs.values()):
        raise ValueError('Directed edge count does not match the undirected graph')
    return list(pairs), [t for t,_ in pairs.values()]


@dataclass(frozen=True)
class Raw:
    ids: np.ndarray
    ptr: np.ndarray
    atoms: np.ndarray
    signatures: np.ndarray
    ring: np.ndarray
    degrees: np.ndarray
    shell: np.ndarray
    vocabulary: list

    def nodes(self, ids):
        lookup = {gid: i for i,gid in enumerate(self.ids.tolist())}
        pos = np.asarray([lookup[gid] for gid in ids],dtype=np.int64)
        sizes = self.ptr[pos+1]-self.ptr[pos]
        starts = np.cumsum(sizes)-sizes
        index = np.arange(sizes.sum()) + np.repeat(self.ptr[pos]-starts,sizes)
        return index, sizes

    def save(self, path):
        save_npz(path, {k: v for k,v in vars(self).items() if k != 'vocabulary'})
        save(path.with_suffix('.json'), self.vocabulary)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            return cls(**dict(data),vocabulary=load(path.with_suffix('.json')))


def extract_raw(graphs):
    ptr, ids, atoms, signatures, ring, degrees, shell = [0], [], [], [], [], [], []
    vocab = {}
    for gid,(labels,edges,bonds) in graphs:
        edges = [tuple(map(int,e)) for e in edges]
        if (len(set(edges)) != len(edges) or any(not 0 <= a < b < len(labels) for a,b in edges)):
            raise ValueError('Expected distinct canonically ordered edges')
        sig, cyclic, avg, size = graph_values(labels, edges, bonds)
        ptr.append(ptr[-1]+len(labels))
        ids.append(gid)
        atoms.extend(labels)
        signatures.extend(vocab.setdefault(item,len(vocab)) for item in sig)
        ring.extend(cyclic)
        degrees.extend(avg)
        shell.extend(size)
    return Raw(np.asarray(ids,dtype=np.int64),np.asarray(ptr,dtype=np.int64),np.asarray(atoms,dtype=np.int16),
               np.asarray(signatures,dtype=np.int32),np.asarray(ring,dtype=np.int8),np.asarray(degrees,dtype=np.float64),
               np.asarray(shell,dtype=np.int32),list(vocab))


def shell_code(raw,index,boundaries):
    degree,shell = boundaries
    return 9*raw.ring[index]+3*np.searchsorted(degree,raw.degrees[index])+np.searchsorted(shell,raw.shell[index])


def mapped_signatures(vocabulary, atom_index):
    other = len(atom_index)
    return [(atom_index.get(a,other),tuple(sorted((b,atom_index.get(v,other)) for b,v in neighbors)))
            for a,neighbors in vocabulary]


@dataclass(frozen=True)
class Vocabulary:
    atoms: list
    signatures: list
    k_count: int
    shells: list
    boundaries: np.ndarray
    support: np.ndarray

    @property
    def atom_index(self):
        return {a:i for i,a in enumerate(self.atoms)}


def fit_vocabulary(raw, train_ids, cfg):
    index,_ = raw.nodes(train_ids)
    atoms = np.unique(raw.atoms[index]).tolist()
    amap = {a:i for i,a in enumerate(atoms)}
    mapped = mapped_signatures(raw.vocabulary,amap)
    counts = Counter(mapped[j] for j in raw.signatures[index])
    ordered = sorted(counts,key=lambda sig:(-counts[sig],sig))
    max_k = cfg['max_k']
    selected = ordered if len(ordered)<=max_k else ordered[:max_k-1]
    K = min(len(ordered),max_k)
    code = {sig:k for k,sig in enumerate(selected)}
    boundaries = np.array([np.quantile(values[index],[1/3,2/3],method='linear')
                           for values in (raw.degrees,raw.shell)])
    shell = shell_code(raw,index,boundaries)
    shells = np.flatnonzero(np.bincount(shell,minlength=27)>=cfg['min_j']).tolist()
    J = len(shells)
    if not J:
        raise ValueError('No registered source shell tokens')
    table = np.zeros((len(atoms)+1,K,J),bool)
    jmap = {v:i for i,v in enumerate(shells)}
    for a,sig,token in zip(raw.atoms[index],raw.signatures[index],shell,strict=True):
        if token in jmap:
            table[amap[a],code.get(mapped[sig],K-1),jmap[token]] = True
    return Vocabulary(atoms,selected,K,shells,boundaries,table)


@dataclass(frozen=True)
class Features:
    ids: np.ndarray
    sizes: np.ndarray
    context: np.ndarray
    node_context: np.ndarray
    a: np.ndarray
    k: np.ndarray
    j: np.ndarray
    in_support: np.ndarray


def encode_graphs(raw,ids,vocab):
    node,sizes = raw.nodes(ids)
    a_map = vocab.atom_index
    a = np.array([a_map.get(v,len(a_map)) for v in raw.atoms[node]],dtype=np.int64)
    sig_to_k = {sig:i for i,sig in enumerate(vocab.signatures)}
    K = vocab.k_count
    # Unknown signatures never masquerade as a retained observed source group.
    other_k = K-1 if len(vocab.signatures)<K else -1
    all_k = np.array([sig_to_k.get(sig,other_k) for sig in mapped_signatures(raw.vocabulary,a_map)])
    k = all_k[raw.signatures[node]]
    mapping = np.full(27,-1,dtype=np.int64)
    mapping[vocab.shells] = np.arange(len(vocab.shells))
    j = mapping[shell_code(raw,node,vocab.boundaries)]
    valid = (j>=0)&(k>=0)&vocab.support[a,k.clip(min=0),j.clip(min=0)]
    graph = np.repeat(np.arange(len(ids)),sizes)
    width = len(a_map)+1
    hist = np.bincount(graph*width+a,minlength=len(ids)*width).reshape(-1,width)
    codes,inverse = np.unique(graph*width+a,return_inverse=True)
    context = np.column_stack((np.eye(width)[codes%width],hist[codes//width]/sizes[codes//width,None]))
    return Features(np.asarray(ids),sizes,context,inverse,a,k,j,valid)
