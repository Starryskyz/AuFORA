"""One Jacobi2D step, including preservation of all four boundaries."""
import numpy as np
from jacobi2d import jacobi2d as kernel


def make_case(rng):
    a = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    b = rng.integers(-8, 9, (32, 32), dtype=np.int32)
    expected = b.copy()
    expected[1:-1, 1:-1] = 5 * (
        a[1:-1, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
        + a[2:, 1:-1] + a[:-2, 1:-1]
    )

    def check():
        return {'mismatches': int(np.count_nonzero(b != expected)),
                'checksum': int(b.astype(np.int64).sum())}

    return (a, b), check
