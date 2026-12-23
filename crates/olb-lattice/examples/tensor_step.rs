// SPDX-License-Identifier: GPL-3.0-or-later
//! Writes a tensor program, a flow and the flow 100 steps later, for `tensor_step.py`.
use olb_cell::Params;
use olb_core::Float;
use olb_descriptor::D3Q19;
use olb_dynamics::{Bgk, Guo};
use olb_lattice::{BlockSpec, BulkKernels, DynamicsId, LatticeSpec, Model, SuperLattice};
use std::path::PathBuf;

const SIZE: [usize; 3] = [12, 14, 10];
const FORCE: [f64; 3] = [1e-5, 0.0, 0.0];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: tensor_step DIRECTORY")?,
    );
    std::fs::create_dir_all(&dir)?;
    let spec = LatticeSpec {
        size: SIZE,
        periodic: [true; 3],
        blocks: vec![BlockSpec {
            origin: [0; 3],
            size: SIZE,
        }],
    };
    let kernel = D3Q19::kernel(Model::Bgk, true).ok_or("no such kernel")?;
    let params = Params::new(1.7);
    let mut l = SuperLattice::<f64, D3Q19>::with_kernel(kernel, spec.clone(), params)?;
    let solid = |r: [i32; 3]| r[1] == 0 || (r[0] < 3 && r[1] < 4);
    l.set_dynamics(|r| {
        Some(if solid(r) {
            DynamicsId::BOUNCE_BACK
        } else {
            DynamicsId::BULK
        })
    });
    l.define_equilibrium(|r| {
        let u = std::array::from_fn(|d| 0.05 * (0.6 * f64::from(r[(d + 1) % 3])).sin());
        (1.0, u)
    });
    l.define_force(|_| FORCE);
    l.initialize();
    // population after population, each in the order x, y, z
    let write = |name: &str, l: &SuperLattice<f64, D3Q19>| {
        let all: Vec<_> = spec.iter().filter_map(|r| l.populations(r)).collect();
        let mut bytes = Vec::new();
        for i in 0..19 {
            all.iter().for_each(|p| p[i].write_le(&mut bytes));
        }
        std::fs::write(dir.join(name), bytes)
    };
    write("before.bin", &l)?;
    let mask: Vec<u8> = spec.iter().map(|r| u8::from(solid(r))).collect();
    std::fs::write(dir.join("solid.bin"), mask)?;
    (0..100).for_each(|_| l.step());
    write("after.bin", &l)?;
    let text = olb_codegen::stablehlo::step::<f64, Guo<Bgk>, D3Q19>(SIZE);
    std::fs::write(dir.join("step.mlir"), text)?;
    Ok(())
}
