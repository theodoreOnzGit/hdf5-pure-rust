# hdf5-outram-park-utilities

Add-ons to the pure-Rust [`hdf5-pure`](https://crates.io/crates/hdf5-pure)
crate, for writing OpenMC-compatible HDF5 files. It builds on `hdf5-pure`'s
public API; it is not a fork. ("Outram Park" is the project's name; this
crate has no station backronym of its own.)

**Research, education and verification/validation use only.** Not for facility
operation, licensing or safety-critical decisions.

## Scope

One question: how is an HDF5 structure written that `hdf5-pure` cannot yet
express? Today that is one thing.

| Feature | Why |
|---|---|
| `2 x N` `int64` attributes | OpenMC stores secondary-law interpolation that way |

```rust
use hdf5_outram_park_utilities::{finish, two_row_attr};

let mut builder = hdf5_pure::FileBuilder::new();
let mut group = builder.create_group("g");
let dataset = group.create_dataset("energy");
dataset.with_f64_data(&[1.0, 2.0]);
dataset.set_attr("interpolation", two_row_attr(&[2], &[1]).unwrap());
builder.add_group(group.finish());
let bytes = finish(builder).unwrap();
```

## Status

Early. Verified on the cases in `tests/`: `hdf5-pure` 0.20.1 reads the files
back, and `tests/check_h5py.py` checks shape, dtype and values with the HDF5 C
library (h5py 3.16.0, 2026-12-26: passed).

It depends on `hdf5-pure` keeping these attributes in a compact version-2
object header. Where it does not, the file is refused (`Error::Unplaced`).

```bash
cargo test --release
python tests/check_h5py.py target/tmp/two_row.h5
```

## Licence

AGPL-3.0-only. `src/checksum.rs` is from `hdf5-pure` (MIT, Stephen Berry and
contributors); see `NOTICE`. The HDF5 C library is not ported or linked.

## Bookkeeping status

| Axis | Status |
|---|---|
| Licence and provenance checked by a human | ❌ |
| Verification reviewed by a human | ❌ |
