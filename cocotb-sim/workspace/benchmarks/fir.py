"""Reference for fir.c: every output accumulates the same dot product."""
import numpy as np
from fir import fir as kernel


def make_case(rng):
    x = rng.integers(-8, 9, 32, dtype=np.int32)
    coefficients = rng.integers(-8, 9, 32, dtype=np.int32)
    output = rng.integers(-8, 9, 32, dtype=np.int32)
    expected = (output.astype(np.int64) + x.astype(np.int64) @ coefficients).astype(np.int32)

    def check():
        return {'mismatches': int(np.count_nonzero(output != expected)),
                'checksum': int(output.astype(np.int64).sum())}

    return (x, output, coefficients), check
