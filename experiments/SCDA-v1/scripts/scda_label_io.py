"""Raw TU label access for formal source preparation and sealed scoring."""
import os
from pathlib import Path

import numpy as np


def read_labels(path, ids, allowed, denied, universe):
    ids, allowed, denied = map(np.asarray, (ids, allowed, denied))
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or not np.isin(ids, allowed).all() or np.isin(ids, denied).any()
            or (ids < 0).any() or (ids >= universe).any()):
        raise PermissionError("label access exceeds the authorized graph roster")
    with Path(path).open("rb", buffering=0) as handle:
        if os.fstat(handle.fileno()).st_size != 2 * universe:
            raise ValueError("invalid TU label file layout")
        codes = [os.pread(handle.fileno(), 2, 2 * int(i)) for i in ids]
    if any(code not in (b"0\n", b"1\n") for code in codes):
        raise ValueError("invalid authorized TU label record")
    return np.array([code[0] - ord("0") for code in codes], dtype=np.int64)
