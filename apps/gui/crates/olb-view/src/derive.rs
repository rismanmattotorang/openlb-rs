// SPDX-License-Identifier: GPL-3.0-or-later
//! Quantities that follow from velocity and pressure.

use crate::grid::{Grid, Scalar};
use serde::{Deserialize, Serialize};

/// What a picture shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantity {
    /// Magnitude of the velocity.
    #[default]
    Speed,
    /// Velocity along x.
    U,
    /// Velocity along y.
    V,
    /// Velocity along z.
    W,
    /// Gauge pressure.
    Pressure,
    /// Magnitude of the curl of the velocity.
    Vorticity,
    /// The curl along z, the only part in two dimensions.
    VorticityZ,
    /// Q of Hunt, Wray and Moin (1988): positive where rotation outweighs strain.
    Q,
    /// Velocity times vorticity (Moffatt 1969).
    Helicity,
}

impl Quantity {
    /// All quantities.
    pub const ALL: [Self; 9] = [
        Self::Speed,
        Self::U,
        Self::V,
        Self::W,
        Self::Pressure,
        Self::Vorticity,
        Self::VorticityZ,
        Self::Q,
        Self::Helicity,
    ];

    /// Name in files.
    pub fn key(self) -> &'static str {
        match self {
            Self::Speed => "speed",
            Self::U => "u",
            Self::V => "v",
            Self::W => "w",
            Self::Pressure => "pressure",
            Self::Vorticity => "vorticity",
            Self::VorticityZ => "vorticity_z",
            Self::Q => "q",
            Self::Helicity => "helicity",
        }
    }
    /// Name for people.
    pub fn name(self) -> &'static str {
        match self {
            Self::Speed => "Speed",
            Self::U => "Velocity x",
            Self::V => "Velocity y",
            Self::W => "Velocity z",
            Self::Pressure => "Pressure",
            Self::Vorticity => "Vorticity",
            Self::VorticityZ => "Vorticity z",
            Self::Q => "Q criterion",
            Self::Helicity => "Helicity density",
        }
    }
    /// Unit in the SI.
    pub fn unit(self) -> &'static str {
        match self {
            Self::Speed | Self::U | Self::V | Self::W => "m/s",
            Self::Pressure => "Pa",
            Self::Vorticity | Self::VorticityZ => "1/s",
            Self::Q => "1/s²",
            Self::Helicity => "m/s²",
        }
    }
    /// Has the sign a meaning?
    pub fn is_signed(self) -> bool {
        !matches!(self, Self::Speed | Self::Vorticity)
    }
    /// Does it say anything about a flow in a plane?
    pub fn fits_flat(self) -> bool {
        !matches!(self, Self::W | Self::Helicity)
    }

    /// The quantity at every point.
    pub fn of(self, g: &Grid) -> Scalar {
        let velocity = |f: &dyn Fn([f32; 3]) -> f32| -> Vec<f32> {
            let all = g.velocity.iter().zip(&g.pressure);
            all.map(|(&u, p)| if p.is_nan() { f32::NAN } else { f(u) })
                .collect()
        };
        let gradient = |f: &dyn Fn([f32; 3], &Tensor) -> f32| -> Vec<f32> {
            let all = 0..g.points.len();
            all.map(|k| match velocity_gradient(g, k) {
                Some(t) => f(g.velocity[k], &t),
                None => f32::NAN,
            })
            .collect()
        };
        let values = match self {
            Self::Speed => velocity(&|u| dot(u, u).sqrt()),
            Self::U => velocity(&|u| u[0]),
            Self::V => velocity(&|u| u[1]),
            Self::W => velocity(&|u| u[2]),
            Self::Pressure => g.pressure.clone(),
            Self::Vorticity => gradient(&|_, t| {
                let w = curl(t);
                dot(w, w).sqrt()
            }),
            Self::VorticityZ => gradient(&|_, t| curl(t)[2]),
            Self::Q => gradient(&|_, t| q(t)),
            Self::Helicity => gradient(&|u, t| dot(u, curl(t))),
        };
        let signed = self.is_signed();
        Scalar {
            signed,
            ..Scalar::new(g.points, values)
        }
    }
}

/// Derivative of component i along axis j.
type Tensor = [[f32; 3]; 3];

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn curl(t: &Tensor) -> [f32; 3] {
    [t[2][1] - t[1][2], t[0][2] - t[2][0], t[1][0] - t[0][1]]
}

fn q(t: &Tensor) -> f32 {
    // half of |Omega|^2 - |S|^2 is minus half the trace of the squared gradient
    let mut sum = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = (t[i][j], t[j][i]);
            let (s, o) = (0.5 * (a + b), 0.5 * (a - b));
            sum += o * o - s * s;
        }
    }
    0.5 * sum
}

/// Central differences; one-sided next to solids and at the ends of the grid. `None` in
/// solids.
fn velocity_gradient(g: &Grid, k: usize) -> Option<Tensor> {
    if g.solid(k) {
        return None;
    }
    let [nx, ny, nz] = g.points.size;
    let at = [k % nx, k / nx % ny, k / (nx * ny)];
    let stride = [1, nx, nx * ny];
    let h = g.points.spacing as f32;
    let mut t = [[0.0; 3]; 3];
    for j in 0..3 {
        let fluid = |inside: bool, k: usize| if inside && !g.solid(k) { Some(k) } else { None };
        let low = fluid(at[j] > 0, k.wrapping_sub(stride[j]));
        let high = fluid(at[j] + 1 < [nx, ny, nz][j], k + stride[j]);
        let cells = low.is_some() as usize + high.is_some() as usize;
        if cells == 0 {
            continue;
        }
        let (a, b) = (g.velocity[low.unwrap_or(k)], g.velocity[high.unwrap_or(k)]);
        for i in 0..3 {
            t[i][j] = (b[i] - a[i]) / (cells as f32 * h);
        }
    }
    Some(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::tests::grid;

    fn all(s: &Scalar, want: f32) {
        assert!(
            s.values.iter().all(|v| (v - want).abs() < 2e-4),
            "{:?} {want}",
            s.range
        );
    }

    #[test]
    fn a_solid_body_rotation_has_twice_its_rate_as_vorticity() {
        // u = w x r with w = (0, 0, 3): vorticity 6, Q = 9, no helicity
        let g = grid(
            [7, 6, 5],
            0.1,
            |[x, y, _]| [-3.0 * y, 3.0 * x, 0.0],
            |_| 0.0,
        );
        all(&Quantity::VorticityZ.of(&g), 6.0);
        all(&Quantity::Vorticity.of(&g), 6.0);
        all(&Quantity::Q.of(&g), 9.0);
        all(&Quantity::Helicity.of(&g), 0.0);
        // carried along the axis the flow is a screw
        let g = grid(
            [7, 6, 5],
            0.1,
            |[x, y, _]| [-3.0 * y, 3.0 * x, 2.0],
            |_| 0.0,
        );
        all(&Quantity::Helicity.of(&g), 12.0);
        all(&Quantity::W.of(&g), 2.0);
    }

    #[test]
    fn strain_and_shear() {
        let strain = grid(
            [5, 5, 1],
            0.1,
            |[x, y, _]| [2.0 * x, -2.0 * y, 0.0],
            |_| 0.0,
        );
        all(&Quantity::Q.of(&strain), -4.0);
        all(&Quantity::VorticityZ.of(&strain), 0.0);
        let shear = grid([5, 5, 5], 0.1, |[_, _, z]| [4.0 * z, 0.0, 0.0], |_| 0.0);
        all(&Quantity::Q.of(&shear), 0.0);
        all(&Quantity::Vorticity.of(&shear), 4.0);
    }

    #[test]
    fn solids_stay_out_of_the_differences() {
        let mut g = grid([5, 1, 1], 1.0, |[x, _, _]| [0.0, 2.0 * x, 0.0], |_| 0.0);
        g.pressure[2] = f32::NAN;
        g.velocity[2] = [0.0; 3];
        let w = Quantity::VorticityZ.of(&g);
        assert!(w.values[2].is_nan());
        assert_eq!([0, 1, 3, 4].map(|k| w.values[k]), [2.0; 4]);
        assert!(Quantity::Speed.of(&g).values[2].is_nan());
    }
}
