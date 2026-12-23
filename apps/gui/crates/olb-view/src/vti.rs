// SPDX-License-Identifier: GPL-3.0-or-later
//! Flows from the `.vti` files that the solver writes (`olb_io::VtiWriter`). Other programs
//! write VTK image data in many ways; what this one does not know, it refuses in words.

use crate::grid::{Grid, Points};
use std::collections::HashMap;

/// Why a file is not a flow.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("this .vti file cannot be read: {0}")]
pub struct VtiError(String);

fn bad<T>(what: impl Into<String>) -> Result<T, VtiError> {
    Err(VtiError(what.into()))
}

/// Attributes of the first tag with this name in `text`.
fn attributes<'a>(text: &'a str, tag: &str) -> Option<HashMap<&'a str, &'a str>> {
    let start = text.find(&format!("<{tag} "))? + tag.len() + 2;
    let inner = &text[start..];
    let mut rest = &inner[..inner.find('>')?];
    let mut out = HashMap::new();
    while let Some((name, tail)) = rest.split_once("=\"") {
        let (value, tail) = tail.split_once('"')?;
        out.insert(name.trim(), value);
        rest = tail;
    }
    Some(out)
}

fn numbers<T: std::str::FromStr, const N: usize>(text: Option<&&str>) -> Option<[T; N]> {
    let all: Result<Vec<T>, _> = text?.split_whitespace().map(str::parse).collect();
    all.ok()?.try_into().ok()
}

/// Read velocity and pressure. Cells whose material is not fluid (1) or an opening are
/// solid; the file does not say which materials are openings, so a cell with another
/// material counts as solid only if its velocity is zero.
pub fn read(bytes: &[u8]) -> Result<Grid, VtiError> {
    const MARK: &[u8] = b"<AppendedData encoding=\"raw\">";
    let Some(at) = bytes.windows(MARK.len()).position(|w| w == MARK) else {
        return bad("it has no raw appended data");
    };
    let Ok(head) = std::str::from_utf8(&bytes[..at]) else {
        return bad("its head is not text");
    };
    let data = &bytes[at + MARK.len()..];
    let Some(start) = data.iter().position(|b| *b == b'_') else {
        return bad("it has no data");
    };
    let data = &data[start + 1..];
    let file = attributes(head, "VTKFile").unwrap_or_default();
    let format = ["type", "byte_order", "header_type"].map(|k| file.get(k).copied());
    if format != [Some("ImageData"), Some("LittleEndian"), Some("UInt64")] {
        return bad("it needs image data, little-endian, with 64-bit lengths");
    }
    let image = attributes(head, "ImageData").unwrap_or_default();
    let extent = numbers::<i64, 6>(image.get("WholeExtent"));
    let origin = numbers::<f64, 3>(image.get("Origin"));
    let spacing = numbers::<f64, 3>(image.get("Spacing"));
    let (Some(e), Some(origin), Some([h, hy, hz])) = (extent, origin, spacing) else {
        return bad("it does not say where its points are");
    };
    if !(h > 0.0 && h.is_finite() && h == hy && h == hz && origin.iter().all(|v| v.is_finite())) {
        return bad("its points must have the same distance along all axes");
    }
    let mut size = [0; 3];
    for d in 0..3 {
        let n = e[2 * d + 1]
            .checked_sub(e[2 * d])
            .and_then(|n| n.checked_add(1));
        match n.map(usize::try_from) {
            Some(Ok(n)) if n > 0 => size[d] = n,
            _ => return bad("its size makes no sense"),
        }
    }
    let n = size.iter().try_fold(1usize, |p, &n| p.checked_mul(n));
    let Some(n) = n.filter(|&n| n <= data.len()) else {
        return bad("it is cut off");
    };
    // name, type and components to the block of the data
    let mut blocks: HashMap<&str, &[u8]> = HashMap::new();
    let mut rest = head;
    while let Some(k) = rest.find("<DataArray ") {
        rest = &rest[k..];
        let a = attributes(rest, "DataArray").unwrap_or_default();
        rest = &rest[1..];
        let Some(name) = a.get("Name") else { continue };
        let wanted = match *name {
            "velocity" => ("Float32", 3, 4),
            "pressure" => ("Float32", 1, 4),
            "material" => ("UInt16", 1, 2),
            _ => continue,
        };
        let components = a
            .get("NumberOfComponents")
            .map_or(Some(1), |c| c.parse().ok());
        if a.get("type") != Some(&wanted.0) || components != Some(wanted.1) {
            return bad(format!("{name} has an unknown type"));
        }
        let offset = a.get("offset").and_then(|o| o.parse::<usize>().ok());
        let block = offset.and_then(|o| data.get(o..)?.split_first_chunk::<8>());
        let Some(length) = n.checked_mul(wanted.1 * wanted.2) else {
            return bad("it is too large for this program");
        };
        match block {
            Some((l, block)) if u64::from_le_bytes(*l) == length as u64 => {
                let Some(b) = block.get(..length) else {
                    return bad("it is cut off");
                };
                blocks.insert(name, b);
            }
            _ => return bad(format!("{name} has no or not enough values")),
        }
    }
    let (Some(u), Some(p)) = (blocks.get("velocity"), blocks.get("pressure")) else {
        return bad("it needs the fields velocity and pressure");
    };
    let real = |b: &[u8; 4]| f32::from_le_bytes(*b);
    let mut velocity: Vec<[f32; 3]> = (u.as_chunks::<4>().0.as_chunks::<3>().0.iter())
        .map(|u| u.each_ref().map(real))
        .collect();
    let mut pressure: Vec<f32> = p.as_chunks().0.iter().map(real).collect();
    if let Some(m) = blocks.get("material") {
        for (k, m) in m.as_chunks::<2>().0.iter().enumerate() {
            let m = u16::from_le_bytes(*m);
            if m != 1 && (m <= 2 || velocity[k] == [0.0; 3]) {
                velocity[k] = [0.0; 3];
                pressure[k] = f32::NAN;
            }
        }
    }
    Ok(Grid {
        points: Points {
            size,
            spacing: h,
            origin,
        },
        step: 0,
        time: 0.0,
        pressure,
        velocity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file() -> Vec<u8> {
        let mut out = b"<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <ImageData WholeExtent=\"0 1 0 1 0 0\" Origin=\"0.5 0 0\" Spacing=\"0.1 0.1 0.1\">\n <DataArray type=\"Float32\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"appended\" offset=\"0\"/>\n <DataArray type=\"Float32\" Name=\"pressure\" NumberOfComponents=\"1\" format=\"appended\" offset=\"56\"/>\n <DataArray type=\"UInt16\" Name=\"material\" NumberOfComponents=\"1\" format=\"appended\" offset=\"80\"/>\n <AppendedData encoding=\"raw\">\n_".to_vec();
        out.extend(48u64.to_le_bytes());
        (0..12).for_each(|k| out.extend((k as f32).to_le_bytes()));
        out.extend(16u64.to_le_bytes());
        (0..4).for_each(|k| out.extend((10.0 * k as f32).to_le_bytes()));
        out.extend(8u64.to_le_bytes());
        [1u16, 2, 3, 1]
            .iter()
            .for_each(|m| out.extend(m.to_le_bytes()));
        out.extend(b"\n</AppendedData></VTKFile>");
        out
    }

    #[test]
    fn a_file_is_read() {
        let g = read(&file()).unwrap();
        assert_eq!((g.points.size, g.points.origin[0]), ([2, 2, 1], 0.5));
        assert_eq!(g.velocity[0], [0.0, 1.0, 2.0]);
        // a wall is solid, an opening with a flow is not
        assert!(g.solid(1) && !g.solid(2) && g.pressure[3] == 30.0);
    }

    #[test]
    fn other_files_are_refused() {
        let good = file();
        let end = good.len() - b"\n</AppendedData></VTKFile>".len();
        for k in 0..end {
            assert!(read(&good[..k]).is_err(), "{k}");
        }
        let change = |a: &str, b: &str| {
            let at = good
                .windows(a.len())
                .position(|w| w == a.as_bytes())
                .unwrap();
            let new = [&good[..at], b.as_bytes(), &good[at + a.len()..]].concat();
            read(&new)
        };
        for (a, b) in [
            ("LittleEndian", "BigEndian"),
            ("0 1 0 1 0 0", "0 1 0 1 1 0"),
            (
                "0 1 0 1 0 0",
                "-9223372036854775808 9223372036854775807 0 1 0 0",
            ),
            ("0 1 0 1 0 0", "0 99999999 0 99999999 0 99999999"),
            ("0.1 0.1 0.1", "0.1 0.1 0.2"),
            ("Float32", "Float64"),
            ("offset=\"56\"", "offset=\"18446744073709551615\""),
            ("Name=\"velocity\"", "Name=\"v\""),
        ] {
            assert!(change(a, b).is_err(), "{a} {b}");
        }
    }
}
