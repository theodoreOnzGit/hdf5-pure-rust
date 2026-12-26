# SPDX-License-Identifier: AGPL-3.0-only
"""Check with the HDF5 C library (h5py) the file `two_row_attr.rs` wrote.

usage: python check_h5py.py <target/tmp/two_row.h5>
"""
import sys

import h5py
import numpy as np

with h5py.File(sys.argv[1]) as f:
    for name, n in (("one", 1), ("three", 3), ("forty", 40)):
        got = f[f"g/{name}"].attrs["interpolation"]
        want = np.array([[i * 7 + 2 for i in range(n)], [1 + i % 5 for i in range(n)]], dtype=np.int64)
        assert got.shape == want.shape and got.dtype == want.dtype, (name, got.shape, got.dtype)
        assert np.array_equal(got, want), (name, got)
        assert list(f[f"g/{name}"][()]) == [1.0, 2.0, 3.0]
print("ok")
