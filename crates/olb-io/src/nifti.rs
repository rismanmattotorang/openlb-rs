// SPDX-License-Identifier: GPL-3.0-or-later
//! Segmentations in the NIfTI-1 format, a common format of medical images.
//!
//! Only what a mask needs: one uncompressed file with a header and three-dimensional labels.
//! The orientation in the scanner is not used; axes and origin are those of the voxels.

use olb_core::units::Length;
use olb_geometry::{Mask, Point};
use std::io::{self, Write};

/// Why a file cannot be used as a mask.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NiftiError {
    /// Not a header of this format.
    #[error("not an uncompressed NIfTI-1 file (.nii)")]
    Format,
    /// Valid, but not a mask.
    #[error("the image cannot be used as a mask: {0}")]
    Unsupported(String),
    /// The file ends early.
    #[error("the file is shorter than its header says")]
    Truncated,
}

const HEADER: usize = 348;

/// Read a mask. Labels must be whole numbers from 0 to 65535.
pub fn read_nifti(bytes: &[u8]) -> Result<Mask, NiftiError> {
    let refuse = |what: String| Err(NiftiError::Unsupported(what));
    if bytes.len() < HEADER + 4 || &bytes[344..348] != b"n+1\0" {
        return Err(NiftiError::Format);
    }
    let little = match bytes[..4] {
        [0x5c, 1, 0, 0] => true,
        [0, 0, 1, 0x5c] => false,
        _ => return Err(NiftiError::Format),
    };
    fn take<const N: usize>(b: &[u8], at: usize, little: bool) -> [u8; N] {
        let mut v = [0; N];
        v.copy_from_slice(&b[at..at + N]);
        if !little {
            v.reverse();
        }
        v
    }
    let i16_at = |at| i16::from_le_bytes(take(bytes, at, little));
    let f32_at = |at| f64::from(f32::from_le_bytes(take(bytes, at, little)));
    let dims: [i16; 8] = std::array::from_fn(|k| i16_at(40 + 2 * k));
    if !(1..=7).contains(&dims[0]) || dims[1..=dims[0] as usize].iter().any(|&n| n < 1) {
        return Err(NiftiError::Format);
    }
    let more = dims[1..=dims[0] as usize].iter().skip(3).any(|&n| n != 1);
    if more {
        return refuse("it has more than three dimensions".into());
    }
    let size: [usize; 3] = std::array::from_fn(|d| {
        if d < dims[0] as usize {
            dims[d + 1] as usize
        } else {
            1
        }
    });
    // the lower three bits hold the unit of length; 0 means that nobody said
    let unit = match bytes[123] & 7 {
        1 => 1.0,
        0 | 2 => 1e-3,
        3 => 1e-6,
        u => return refuse(format!("unknown unit {u}")),
    };
    let spacing: [f64; 3] = std::array::from_fn(|d| {
        let h = f32_at(80 + 4 * d).abs() * unit;
        if d < dims[0] as usize { h } else { unit }
    });
    if spacing.iter().any(|h| !(h.is_finite() && *h > 0.0)) {
        return refuse("the size of its voxels is not positive".into());
    }
    let (slope, shift) = (f32_at(112), f32_at(116));
    if !(slope == 0.0 || (slope == 1.0 && shift == 0.0)) {
        return refuse("its values are scaled".into());
    }
    let kind = i16_at(70);
    let width = match kind {
        2 | 256 => 1,
        4 | 512 => 2,
        8 | 16 | 768 => 4,
        64 => 8,
        k => return refuse(format!("data type {k}")),
    };
    let start = f32_at(108);
    if !(start >= 352.0 && start.fract() == 0.0) {
        return Err(NiftiError::Format);
    }
    let count = size[0] * size[1] * size[2];
    let end = (start as usize).checked_add(count * width);
    let data = end.and_then(|end| bytes.get(start as usize..end));
    let data = data.ok_or(NiftiError::Truncated)?;
    let value = |at: usize| -> f64 {
        match kind {
            2 => data[at].into(),
            256 => (data[at] as i8).into(),
            4 => i16::from_le_bytes(take(data, at, little)).into(),
            512 => u16::from_le_bytes(take(data, at, little)).into(),
            8 => i32::from_le_bytes(take(data, at, little)).into(),
            768 => u32::from_le_bytes(take(data, at, little)).into(),
            16 => f32::from_le_bytes(take(data, at, little)).into(),
            _ => f64::from_le_bytes(take(data, at, little)),
        }
    };
    let mut labels = Vec::with_capacity(count);
    for k in 0..count {
        let v = value(k * width);
        if !(v.fract() == 0.0 && (0.0..=65535.0).contains(&v)) {
            return refuse(format!("the value {v} is no label"));
        }
        labels.push(v as u16);
    }
    Ok(Mask {
        size,
        spacing: Point(spacing.map(Length::new)),
        origin: Point::default(),
        labels,
    })
}

/// Write a mask with 16-bit labels, in millimetres.
pub fn write_nifti(mask: &Mask, mut w: impl Write) -> io::Result<()> {
    let count = mask.size.iter().product::<usize>();
    if mask.labels.len() != count || mask.size.iter().any(|&n| !(1..=32767).contains(&n)) {
        let e = "the size of the mask does not fit its labels or the format";
        return Err(io::Error::new(io::ErrorKind::InvalidInput, e));
    }
    let mut h = [0u8; HEADER + 4];
    let mut put = |at: usize, b: &[u8]| h[at..at + b.len()].copy_from_slice(b);
    put(0, &348i32.to_le_bytes());
    let [x, y, z] = mask.size.map(|n| n as i16);
    for (k, n) in [3, x, y, z, 1, 1, 1, 1].into_iter().enumerate() {
        put(40 + 2 * k, &n.to_le_bytes());
    }
    put(70, &512i16.to_le_bytes());
    put(72, &16i16.to_le_bytes());
    put(76, &1f32.to_le_bytes());
    for (d, s) in mask.spacing.si().into_iter().enumerate() {
        put(80 + 4 * d, &((s * 1e3) as f32).to_le_bytes());
    }
    put(108, &352f32.to_le_bytes());
    put(112, &1f32.to_le_bytes());
    put(123, &[2]);
    put(344, b"n+1\0");
    w.write_all(&h)?;
    let data: Vec<u8> = mask.labels.iter().flat_map(|l| l.to_le_bytes()).collect();
    w.write_all(&data)?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask() -> Mask {
        Mask {
            size: [4, 3, 2],
            spacing: Point::new(5e-4, 5e-4, 1e-3),
            origin: Point::default(),
            labels: (0..24).map(|k| k * 2731).collect(),
        }
    }

    #[test]
    fn a_mask_survives_the_file() {
        let mut file = Vec::new();
        write_nifti(&mask(), &mut file).unwrap();
        assert_eq!(file.len(), 352 + 48);
        let back = read_nifti(&file).unwrap();
        assert_eq!((back.size, &back.labels), (mask().size, &mask().labels));
        for (a, b) in back.spacing.si().iter().zip(mask().spacing.si()) {
            assert!((a / b - 1.0).abs() < 1e-7);
        }
        // the same content written by a big-endian machine
        let mut big = file.clone();
        for (at, n, width) in [(0, 1, 4), (40, 8, 2), (70, 2, 2), (76, 11, 4), (352, 24, 2)] {
            big[at..at + n * width]
                .chunks_mut(width)
                .for_each(<[u8]>::reverse);
        }
        assert_eq!(read_nifti(&big).unwrap(), back);
    }

    #[test]
    fn bad_files_are_refused() {
        let mut file = Vec::new();
        write_nifti(&mask(), &mut file).unwrap();
        let with = |at: usize, b: &[u8]| {
            let mut f = file.clone();
            f[at..at + b.len()].copy_from_slice(b);
            read_nifti(&f).unwrap_err()
        };
        assert_eq!(read_nifti(&file[..399]), Err(NiftiError::Truncated));
        assert_eq!(read_nifti(&file[..100]), Err(NiftiError::Format));
        assert_eq!(read_nifti(b"\x1f\x8b\x08"), Err(NiftiError::Format));
        assert_eq!(with(42, &[0xff, 0xff]), NiftiError::Format);
        assert_eq!(with(42, &[0xff, 0x7f]), NiftiError::Truncated);
        for (at, b) in [
            (70, &[32u8][..]),
            (80, &[0; 4]),
            (112, &2f32.to_le_bytes()),
            (123, &[5]),
        ] {
            assert!(matches!(with(at, b), NiftiError::Unsupported(_)), "{at}");
        }
        for v in [f32::NAN, -1.0, 0.5, 70000.0] {
            let mut f = file.clone();
            f[42..48].copy_from_slice(&[1, 0, 1, 0, 1, 0]);
            f[70] = 16;
            f[71] = 0;
            f[352..356].copy_from_slice(&v.to_le_bytes());
            assert!(
                matches!(read_nifti(&f), Err(NiftiError::Unsupported(_))),
                "{v}"
            );
        }
    }
}
