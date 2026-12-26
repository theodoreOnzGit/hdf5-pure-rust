// SPDX-License-Identifier: AGPL-3.0-only

//! **Add-ons to [`hdf5_pure`]** (Outram Park; research, education and V&V
//! only). It builds on that crate's public API and does not fork it.
//!
//! # Rank-2 integer attributes
//!
//! OpenMC stores the incident-energy interpolation of its `continuous`,
//! `correlated` and `kalbach-mann` secondary laws as a `2 x N` attribute
//! (`np.vstack((breakpoints, interpolation))`). `hdf5-pure`'s `AttrValue`
//! writes scalars and one-row arrays only.
//!
//! So a two-row attribute is written in two steps:
//!
//! 1. [`two_row_attr`] gives a one-row placeholder with one spare element,
//!    set as any other attribute. The spare element's 8 bytes are exactly
//!    what a second dimension needs.
//! 2. [`reshape_two_row_attrs`] rewrites each placeholder in the finished
//!    file as `2 x N`, in place, and recomputes that object header's
//!    checksum. No size or address in the file changes.
//!
//! [`finish`] does the second step for a [`hdf5_pure::FileBuilder`].
//!
//! **What this relies on.** `hdf5-pure` keeps these attributes inline in a
//! version-2 object header (compact storage). If it moves them elsewhere
//! (dense storage, used for objects with many attributes), no header matches
//! and [`Error::Unplaced`] is returned: the file is refused, never written
//! half reshaped.

#![cfg_attr(not(any(feature = "std", test)), no_std)]

extern crate alloc;

mod checksum;

use alloc::vec::Vec;

/// The spare element that marks a placeholder.
pub const MARKER: i64 = 0x4f50_5f32_524f_5753;

/// Why a two-row attribute could not be written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The two rows differ in length.
    RowsDiffer { first: usize, second: usize },
    /// A marked placeholder is in the file but not where it can be reshaped.
    Unplaced,
    /// `hdf5-pure` failed to serialise the file.
    Hdf5(alloc::string::String),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::RowsDiffer { first, second } => write!(f, "rows of {first} and {second} elements"),
            Error::Unplaced => write!(f, "a two-row attribute is not in a compact version-2 object header"),
            Error::Hdf5(e) => write!(f, "hdf5-pure: {e}"),
        }
    }
}

impl core::error::Error for Error {}

/// The elements of the placeholder for the `2 x N` attribute whose rows are
/// `first` and `second`: both rows, then [`MARKER`].
///
/// # Errors
/// [`Error::RowsDiffer`].
pub fn two_row_elements(first: &[i64], second: &[i64]) -> Result<Vec<i64>, Error> {
    if first.len() != second.len() {
        return Err(Error::RowsDiffer { first: first.len(), second: second.len() });
    }
    let mut all = Vec::with_capacity(2 * first.len() + 1);
    all.extend_from_slice(first);
    all.extend_from_slice(second);
    all.push(MARKER);
    Ok(all)
}

/// [`two_row_elements`] as the value to pass to `set_attr`.
///
/// # Errors
/// [`Error::RowsDiffer`].
#[cfg(feature = "std")]
pub fn two_row_attr(first: &[i64], second: &[i64]) -> Result<hdf5_pure::AttrValue, Error> {
    match two_row_elements(first, second) {
        Ok(all) => Ok(hdf5_pure::AttrValue::I64Array(all)),
        Err(e) => Err(e),
    }
}

/// Serialise `builder` and reshape its two-row attributes.
///
/// # Errors
/// [`Error::Hdf5`], [`Error::Unplaced`].
#[cfg(feature = "std")]
pub fn finish(builder: hdf5_pure::FileBuilder) -> Result<Vec<u8>, Error> {
    let mut bytes = match builder.finish() {
        Ok(bytes) => bytes,
        Err(e) => return Err(Error::Hdf5(alloc::string::ToString::to_string(&e))),
    };
    match reshape_two_row_attrs(&mut bytes) {
        Ok(_) => Ok(bytes),
        Err(e) => Err(e),
    }
}

/// Rewrite every placeholder in the file image `bytes` as a `2 x N`
/// attribute, and return how many there were.
///
/// # Errors
/// [`Error::Unplaced`] if a marker remains afterwards. `bytes` is then partly
/// rewritten and must be discarded.
pub fn reshape_two_row_attrs(bytes: &mut [u8]) -> Result<usize, Error> {
    let mut reshaped = 0;
    let mut at = 0;
    while at + 4 <= bytes.len() {
        if bytes.get(at..at + 4) == Some(b"OHDR".as_slice()) {
            reshaped += reshape_header(bytes, at).unwrap_or(0);
        }
        at += 1;
    }
    let marker = MARKER.to_le_bytes();
    if bytes.windows(marker.len()).any(|w| w == marker) {
        return Err(Error::Unplaced);
    }
    Ok(reshaped)
}

/// A little-endian unsigned integer of `width` bytes at `at`.
fn uint(bytes: &[u8], at: usize, width: usize) -> Option<usize> {
    let mut value = 0usize;
    for (i, &b) in bytes.get(at..at.checked_add(width)?)?.iter().enumerate() {
        value |= usize::from(b).checked_shl(8 * u32::try_from(i).ok()?)?;
    }
    Some(value)
}

/// Reshape the placeholders of the version-2 object header at `start`. `None`
/// if the bytes there are not a whole, checksummed header.
fn reshape_header(bytes: &mut [u8], start: usize) -> Option<usize> {
    if *bytes.get(start + 4)? != 2 {
        return None;
    }
    let flags = *bytes.get(start + 5)?;
    let mut at = start + 6;
    if flags & 0x20 != 0 {
        at += 16; // access, modification, change and birth times
    }
    if flags & 0x10 != 0 {
        at += 4; // attribute phase-change values
    }
    let width = 1usize << (flags & 0x03);
    let size = uint(bytes, at, width)?;
    at += width;
    let end = at.checked_add(size)?;
    let stored = u32::try_from(uint(bytes, end, 4)?).ok()?;
    if checksum::jenkins_lookup3(bytes.get(start..end)?) != stored {
        return None;
    }
    let tracked = if flags & 0x04 != 0 { 2 } else { 0 };
    let mut reshaped = 0;
    while at + 4 + tracked <= end {
        let kind = *bytes.get(at)?;
        let length = uint(bytes, at + 1, 2)?;
        let body = at + 4 + tracked;
        if kind == 0x0c && reshape_attribute(bytes.get_mut(body..body.checked_add(length)?)?).is_some() {
            reshaped += 1;
        }
        at = body + length;
    }
    if reshaped > 0 {
        let sum = checksum::jenkins_lookup3(bytes.get(start..end)?);
        bytes.get_mut(end..end + 4)?.copy_from_slice(&sum.to_le_bytes());
    }
    Some(reshaped)
}

/// Turn one attribute message body from a placeholder into `2 x N`, keeping
/// its length. `None` if it is not a placeholder.
fn reshape_attribute(body: &mut [u8]) -> Option<()> {
    let version = *body.first()?;
    let header = match version {
        2 => 8,
        3 => 9, // one more byte: the name's character set
        _ => return None,
    };
    let name = uint(body, 2, 2)?;
    let datatype = uint(body, 4, 2)?;
    let space = uint(body, 6, 2)?;
    let space_at = header + name + datatype;
    let data_at = space_at + space;
    // Version 2 dataspace, rank 1, no maximum dimensions, 8-byte lengths.
    if body.get(space_at..space_at + 4)? != [2, 1, 0, 1] || space != 12 {
        return None;
    }
    let elements = uint(body, space_at + 4, 8)?;
    if elements % 2 != 1 || body.len() != data_at.checked_add(elements.checked_mul(8)?)? {
        return None;
    }
    if body.get(body.len() - 8..)? != MARKER.to_le_bytes() {
        return None;
    }
    let columns = u64::try_from(elements / 2).ok()?;
    // Move the data up by the 8 bytes the second dimension takes.
    body.copy_within(data_at..body.len() - 8, data_at + 8);
    body.get_mut(space_at + 1..space_at + 2)?.copy_from_slice(&[2]);
    body.get_mut(space_at + 4..space_at + 12)?.copy_from_slice(&2u64.to_le_bytes());
    body.get_mut(space_at + 12..space_at + 20)?.copy_from_slice(&columns.to_le_bytes());
    body.get_mut(6..8)?.copy_from_slice(&20u16.to_le_bytes());
    Some(())
}
