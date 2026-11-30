"""Inputs and reference result for the generated 32x32 int32 GEMM."""
import numpy as np
from gemm import gemm as kernel


def make_case(rng, inputs=None):
    if inputs is None:
        a = rng.integers(0, 10, (32, 32), dtype=np.int32)
        b = rng.integers(0, 10, (32, 32), dtype=np.int32)
    else:
        a, b = inputs['a'].copy(), inputs['b'].copy()
        if any(x.shape != (32, 32) or x.dtype != np.int32 for x in (a, b)):
            raise ValueError('GEMM inputs must be int32 (32, 32) arrays')
    c = np.zeros((32, 32), dtype=np.int32)
    expected = (3 * (a.astype(np.int64) @ b.astype(np.int64))).astype(np.int32)

    def check():
        return {'mismatches': int(np.count_nonzero(c != expected)),
                'checksum': int(c.astype(np.int64).sum())}

    return (a, b, c), check
