"""Reference for both accumulating matrix-vector products in mvt.c."""
import numpy as np
from mvt import mvt as kernel


def make_case(rng):
    a = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    x1 = rng.integers(-8, 9, 32, dtype=np.int32)
    x2 = rng.integers(-8, 9, 32, dtype=np.int32)
    y1 = rng.integers(-8, 9, 32, dtype=np.int32)
    y2 = rng.integers(-8, 9, 32, dtype=np.int32)
    expected1 = (x1.astype(np.int64) + a.astype(np.int64) @ y1).astype(np.int32)
    expected2 = (x2.astype(np.int64) + a.T.astype(np.int64) @ y2).astype(np.int32)

    def check():
        return {'mismatches': int(np.count_nonzero(x1 != expected1) + np.count_nonzero(x2 != expected2)),
                'checksum': int(x1.astype(np.int64).sum() + x2.astype(np.int64).sum())}

    return (a, x1, x2, y1, y2), check
