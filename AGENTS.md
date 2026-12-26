# AGENTS.md — `hdf5-outram-park-utilities`

- Build on `hdf5-pure`'s **public API**. Do not fork or `[patch]` it
  (maintainer, 2026-12-26).
- **All numerics come from PETIR** (maintainer, 2026-12-26). There are none
  yet: this crate moves bytes. Add the `petir` dependency with the first one.
- Anything that rewrites bytes must **fail rather than write a half-rewritten
  file**, and be checked against the HDF5 C library (`tests/check_h5py.py`).
- `no_std` + `alloc` with a default `std` feature. Release builds only.
- Published to crates.io in Outram Park's lockstep releases.
