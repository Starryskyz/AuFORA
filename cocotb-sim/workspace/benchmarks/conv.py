"""Reference for conv.c: accumulate a 32x32 dot product into one scalar."""
import numpy as np
from conv import conv as kernel


def make_case(rng):
    a = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    b = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    output = np.array([7], dtype=np.int32)
    expected = (output.astype(np.int64) + np.sum(a.astype(np.int64) * b)).astype(np.int32)

    def check():
        return {'mismatches': int(np.count_nonzero(output != expected)),
                'checksum': int(output.astype(np.int64).sum())}

    return (a, b, output), check
