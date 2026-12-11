"""Authorized fixed-record access to TU graph labels."""
import os

import numpy as np

from graphcpf_entry import regular_file


def read_labels(path, ids, allowed, denied, graph_count):
    ids, allowed, denied = map(np.asarray, (ids, allowed, denied))
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or len(set(ids.tolist())) != len(ids) or not np.isin(ids, allowed).all()
            or np.isin(ids, denied).any() or (ids < 0).any() or (ids >= graph_count).any()):
        raise PermissionError("label access exceeds the authorized graph roster")
    # The pinned Mutagenicity TU release uses single-byte class codes followed by LF.
    # Direct positional reads avoid parsing or buffering any unrequested label records.
    with regular_file(path).open("rb", buffering=0) as handle:
        if os.fstat(handle.fileno()).st_size != 2 * graph_count:
            raise ValueError("invalid Mutagenicity graph label layout")
        records = [os.pread(handle.fileno(), 2, 2 * int(graph_id)) for graph_id in ids]
    if any(record not in (b"0\n", b"1\n") for record in records):
        raise ValueError("invalid authorized TU label record")
    return np.array([record[0] - ord("0") for record in records], dtype=np.int64)
