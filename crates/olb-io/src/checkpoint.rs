// SPDX-License-Identifier: GPL-3.0-or-later
//! Checkpoints. The file stores populations in global cell order, so a run may continue on
//! another block decomposition.
//!
//! Layout, little endian: magic, scalar width, D, values per cell, three sizes, step, average density,
//! average energy, maximum velocity, contributing cells, the two words of [`Context`],
//! populations with the relaxation frequency if the model changes it, FNV-1a checksum.

use olb_core::Float;
use olb_descriptor::Descriptor;
use olb_lattice::{Statistics, SuperLattice};
use std::io::{self, Read, Write};

const MAGIC: [u8; 8] = *b"OLBRS\0\0\x01";

/// Why a checkpoint cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    /// Reading or writing failed; a truncated file ends here too.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// Not a checkpoint of this version.
    #[error("not an openlb-rs checkpoint, or one of another version")]
    Format,
    /// The file belongs to another scalar type, lattice or grid.
    #[error("the checkpoint holds {found}, the simulation needs {expected}")]
    Mismatch {
        /// What the simulation needs.
        expected: String,
        /// What the file holds.
        found: String,
    },
    /// The file was written by a run with another set-up.
    #[error("the checkpoint belongs to a run with other physics, numerics, geometry or interval")]
    Setup,
    /// One process cannot write the cells of the others.
    #[error("a lattice that is spread over processes cannot be saved yet")]
    Distributed,
    /// The content was damaged.
    #[error("checksum mismatch: the checkpoint is damaged")]
    Checksum,
}

/// What the caller of the lattice must remember across a restart.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Context {
    /// Identifies the set-up. A checkpoint loads only into a run with the same value.
    pub fingerprint: u64,
    /// Kinetic energy at the end of the last complete interval.
    pub interval_energy: f64,
}

/// FNV-1a hash, for [`Context::fingerprint`].
pub fn fingerprint(text: &str) -> u64 {
    fingerprint_bytes(text.as_bytes())
}

/// The same for bytes.
pub fn fingerprint_bytes(bytes: &[u8]) -> u64 {
    let mut sum = Fnv(SEED);
    sum.add(bytes);
    sum.0
}

struct Fnv(u64);

impl Fnv {
    fn add(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

const SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Numbers per cell.
fn width<R: Float, D: Descriptor>(lattice: &SuperLattice<R, D>) -> usize {
    D::Q + usize::from(lattice.has_local_omega())
}

fn header<R: Float, D: Descriptor>(lattice: &SuperLattice<R, D>) -> [u64; 6] {
    let size = lattice.spec().size;
    [
        R::BYTES as u64,
        D::D as u64,
        width(lattice) as u64,
        size[0] as u64,
        size[1] as u64,
        size[2] as u64,
    ]
}

fn describe(h: &[u64]) -> String {
    format!(
        "f{} in {}-D with {} values per cell on {}x{}x{} cells",
        h[0] * 8,
        h[1],
        h[2],
        h[3],
        h[4],
        h[5]
    )
}

/// Write the state of a lattice.
pub fn save<R: Float, D: Descriptor>(
    lattice: &SuperLattice<R, D>,
    context: &Context,
    mut w: impl Write,
) -> Result<(), CheckpointError> {
    if lattice.communicator().size() > 1 {
        return Err(CheckpointError::Distributed);
    }
    let mut sum = Fnv(SEED);
    let mut put = |bytes: &[u8]| {
        sum.add(bytes);
        w.write_all(bytes)
    };
    put(&MAGIC)?;
    let s = lattice.statistics();
    for v in header(lattice) {
        put(&v.to_le_bytes())?;
    }
    for v in [
        lattice.steps(),
        s.average_rho.to_bits(),
        s.average_energy.to_bits(),
        s.max_u.to_bits(),
        s.cells as u64,
        context.fingerprint,
        context.interval_energy.to_bits(),
    ] {
        put(&v.to_le_bytes())?;
    }
    let mut row = Vec::with_capacity(width(lattice) * R::BYTES);
    for r in lattice.spec().iter() {
        row.clear();
        // Every cell of the grid has a place in the file, whatever the blocks are. Cells in
        // no block count as empty; no fluid cell reads them
        let pops = lattice.populations(r);
        let pops = pops.unwrap_or_else(|| D::pops(|_| R::zero()));
        for v in pops.as_ref() {
            v.write_le(&mut row);
        }
        if lattice.has_local_omega() {
            let omega = lattice.omega(r).unwrap_or(R::zero());
            omega.write_le(&mut row);
        }
        put(&row)?;
    }
    let sum = sum.0;
    w.write_all(&sum.to_le_bytes())?;
    w.flush()?;
    Ok(())
}

/// Restore the state of a lattice that was set up in the same way. The lattice changes only
/// if its whole state is valid. Several lattices may follow each other in one stream.
pub fn load<R: Float, D: Descriptor>(
    lattice: &mut SuperLattice<R, D>,
    fingerprint: u64,
    mut r: impl Read,
) -> Result<Context, CheckpointError> {
    let mut sum = Fnv(SEED);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(CheckpointError::Format);
    }
    sum.add(&magic);
    let mut words = [0u64; 13];
    for w in &mut words {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        sum.add(&b);
        *w = u64::from_le_bytes(b);
    }
    let expected = header(lattice);
    if words[..6] != expected {
        return Err(CheckpointError::Mismatch {
            expected: describe(&expected),
            found: describe(&words[..6]),
        });
    }
    let width = width(lattice);
    let mut data = vec![0u8; lattice.spec().cells() * width * R::BYTES];
    r.read_exact(&mut data)?;
    sum.add(&data);
    let mut check = [0u8; 8];
    r.read_exact(&mut check)?;
    if u64::from_le_bytes(check) != sum.0 {
        return Err(CheckpointError::Checksum);
    }
    let context = Context {
        fingerprint: words[11],
        interval_energy: f64::from_bits(words[12]),
    };
    if context.fingerprint != fingerprint {
        return Err(CheckpointError::Setup);
    }
    for (cell, bytes) in lattice
        .spec()
        .iter()
        .zip(data.chunks_exact(width * R::BYTES))
    {
        // the slices have the right length by construction
        let value = |i| R::read_le(&bytes[i * R::BYTES..(i + 1) * R::BYTES]);
        let pops = D::pops(|i| value(i).unwrap_or(R::zero()));
        lattice.set_populations(cell, &pops);
        if width > D::Q {
            lattice.set_omega(cell, value(D::Q).unwrap_or(R::zero()));
        }
    }
    let statistics = Statistics {
        average_rho: f64::from_bits(words[7]),
        average_energy: f64::from_bits(words[8]),
        max_u: f64::from_bits(words[9]),
        cells: words[10] as usize,
    };
    lattice.restore(words[6], statistics);
    Ok(context)
}
