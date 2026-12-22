// SPDX-License-Identifier: GPL-3.0-or-later
//! VTK XML image data (`.vti`) with raw appended binary blocks.

use olb_core::units::Length;
use std::io::{self, Write};

/// A named field. Values are ordered with z running fastest, as in the solver.
#[derive(Clone, Debug)]
pub enum Field {
    /// One value per cell.
    Scalar(&'static str, Vec<f32>),
    /// Three values per cell.
    Vector(&'static str, Vec<[f32; 3]>),
    /// Material numbers.
    Material(Vec<u16>),
}

/// Geometry of an image file.
#[derive(Clone, Copy, Debug)]
pub struct VtiWriter {
    /// Points per axis.
    pub size: [usize; 3],
    /// Position of the first point.
    pub origin: [Length; 3],
    /// Distance between points.
    pub spacing: Length,
}

impl VtiWriter {
    /// Write one file. A field whose length does not match the grid is an `InvalidInput`
    /// error.
    pub fn write(&self, mut w: impl Write, fields: &[Field]) -> io::Result<()> {
        let [nx, ny, nz] = self.size;
        let n = nx * ny * nz;
        // VTK runs x fastest
        let order = || {
            (0..nz).flat_map(move |z| {
                (0..ny).flat_map(move |y| (0..nx).map(move |x| (x * ny + y) * nz + z))
            })
        };
        let mut head = String::new();
        let mut body: Vec<u8> = Vec::new();
        for f in fields {
            let (name, kind, components, len) = match f {
                Field::Scalar(name, v) => (*name, "Float32", 1, v.len()),
                Field::Vector(name, v) => (*name, "Float32", 3, v.len()),
                Field::Material(v) => ("material", "UInt16", 1, v.len()),
            };
            if len != n {
                let e = format!("field {name} has {len} values for {n} cells");
                return Err(io::Error::new(io::ErrorKind::InvalidInput, e));
            }
            head += &format!(
                "        <DataArray type=\"{kind}\" Name=\"{name}\" NumberOfComponents=\"{components}\" format=\"appended\" offset=\"{}\"/>\n",
                body.len()
            );
            let start = body.len();
            body.extend([0; 8]);
            match f {
                Field::Scalar(_, v) => order().for_each(|k| body.extend(v[k].to_le_bytes())),
                Field::Vector(_, v) => {
                    order().for_each(|k| v[k].iter().for_each(|c| body.extend(c.to_le_bytes())));
                }
                Field::Material(v) => order().for_each(|k| body.extend(v[k].to_le_bytes())),
            }
            let bytes = (body.len() - start - 8) as u64;
            body[start..start + 8].copy_from_slice(&bytes.to_le_bytes());
        }
        let extent = format!("0 {} 0 {} 0 {}", nx - 1, ny - 1, nz - 1);
        let [x, y, z] = self.origin.map(Length::si);
        let d = self.spacing.si();
        write!(
            w,
            "<?xml version=\"1.0\"?>\n\
             <VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n\
             \x20 <ImageData WholeExtent=\"{extent}\" Origin=\"{x} {y} {z}\" Spacing=\"{d} {d} {d}\">\n\
             \x20   <Piece Extent=\"{extent}\">\n\
             \x20     <PointData>\n{head}\
             \x20     </PointData>\n\
             \x20   </Piece>\n\
             \x20 </ImageData>\n\
             \x20 <AppendedData encoding=\"raw\">\n_"
        )?;
        w.write_all(&body)?;
        w.write_all(b"\n  </AppendedData>\n</VTKFile>\n")?;
        w.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_sit_at_their_offsets_with_x_fastest() {
        let w = VtiWriter {
            size: [2, 3, 1],
            origin: [Length::new(0.0); 3],
            spacing: Length::new(0.5),
        };
        let scalar: Vec<f32> = (0..6).map(|k| k as f32).collect();
        let mut out = Vec::new();
        w.write(
            &mut out,
            &[Field::Material(vec![7; 6]), Field::Scalar("p", scalar)],
        )
        .unwrap();
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("WholeExtent=\"0 1 0 2 0 0\"") && text.contains("offset=\"20\""));
        let marker = b"encoding=\"raw\">\n_";
        let start = out.windows(marker.len()).position(|s| s == marker).unwrap() + marker.len();
        let block = &out[start + 20..];
        assert_eq!(block[..8], 24u64.to_le_bytes());
        let v: Vec<f32> = block[8..32]
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(v, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn wrong_length_is_an_error() {
        let w = VtiWriter {
            size: [2, 2, 1],
            origin: [Length::new(0.0); 3],
            spacing: Length::new(1.0),
        };
        assert!(
            w.write(Vec::new(), &[Field::Scalar("p", vec![0.0; 3])])
                .is_err()
        );
    }
}
