// SPDX-License-Identifier: AGPL-3.0-only

//! A two-row attribute survives a round trip.
//!
//! **Methodology.** Write datasets carrying two-row attributes (one of them
//! on a group dataset, several column counts, beside ordinary attributes),
//! reshape, reopen with `hdf5-pure`, and compare the flattened elements. The
//! reference reader for the shape is HDF5's own: `tests/check_h5py.py` reads
//! the file this test writes and checks shape, dtype and values.

#![cfg(feature = "std")]

use hdf5_outram_park_utilities::{finish, two_row_attr, two_row_elements, Error};
use hdf5_pure::{AttrValue, File, FileBuilder};

fn build() -> Vec<u8> {
    let mut builder = FileBuilder::new();
    let mut group = builder.create_group("g");
    for (name, n) in [("one", 1usize), ("three", 3), ("forty", 40)] {
        let first: Vec<i64> = (0..n as i64).map(|i| i * 7 + 2).collect();
        let second: Vec<i64> = (0..n as i64).map(|i| 1 + i % 5).collect();
        let dataset = group.create_dataset(name);
        dataset.with_f64_data(&[1.0, 2.0, 3.0]);
        dataset.set_attr("interpolation", two_row_attr(&first, &second).unwrap());
        dataset.set_attr("type", AttrValue::AsciiString("continuous".into()));
    }
    builder.add_group(group.finish());
    finish(builder).unwrap()
}

#[test]
fn two_row_attributes_read_back() {
    let bytes = build();
    std::fs::write(std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("two_row.h5"), &bytes).unwrap();
    let file = File::from_bytes(bytes).unwrap();
    for (name, n) in [("one", 1i64), ("three", 3), ("forty", 40)] {
        let attrs = file.dataset(&format!("g/{name}")).unwrap().attrs().unwrap();
        let expected: Vec<i64> = (0..n).map(|i| i * 7 + 2).chain((0..n).map(|i| 1 + i % 5)).collect();
        assert_eq!(attrs.get("interpolation"), Some(&AttrValue::I64Array(expected)), "{name}");
        assert_eq!(file.dataset(&format!("g/{name}")).unwrap().read_f64().unwrap(), [1.0, 2.0, 3.0]);
    }
}

#[test]
fn unequal_rows_are_refused() {
    assert_eq!(two_row_elements(&[1, 2], &[1]), Err(Error::RowsDiffer { first: 2, second: 1 }));
}
