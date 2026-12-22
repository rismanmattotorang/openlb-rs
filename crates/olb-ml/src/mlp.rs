// SPDX-License-Identifier: GPL-3.0-or-later
//! A small dense network with `tanh` between its layers.

use crate::{ModelError, Tensors, invalid};
use olb_opt::Lbfgs;

/// See the module. In a file, layer `k` is `k.weight` (outputs × inputs) and `k.bias`, as
/// PyTorch stores it.
#[derive(Clone, Debug, PartialEq)]
pub struct Mlp {
    /// Number of values between the layers, with the inputs first.
    sizes: Vec<usize>,
    /// Layer after layer: weights row by row, then the bias.
    values: Vec<f64>,
}

impl Mlp {
    /// A network with random weights. The same seed gives the same network.
    pub fn new(sizes: &[usize], seed: u64) -> Result<Self, ModelError> {
        if sizes.len() < 2 || sizes.iter().any(|n| !(1..=4096).contains(n)) {
            return invalid("a network needs inputs and outputs, and 1 to 4096 values per layer");
        }
        let mut state = seed | 1;
        let mut random = || {
            // xorshift64*, S. Vigna, ACM Trans. Math. Softw. 42 (2016)
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
            bits as f64 / (1u64 << 52) as f64 - 1.0
        };
        let mut values = Vec::new();
        for w in sizes.windows(2) {
            let scale = (3.0 / w[0] as f64).sqrt();
            values.extend((0..(w[0] + 1) * w[1]).map(|_| scale * random()));
        }
        Ok(Self {
            sizes: sizes.to_vec(),
            values,
        })
    }

    /// Number of inputs and of outputs.
    pub fn shape(&self) -> [usize; 2] {
        [self.sizes[0], self.sizes[self.sizes.len() - 1]]
    }

    /// The answer for one input per input value.
    ///
    /// # Panics
    /// If the number of inputs is wrong.
    pub fn run(&self, x: &[f64]) -> Vec<f64> {
        self.forward(&self.values, x).pop().unwrap_or_default()
    }

    /// The values of all layers.
    fn forward(&self, values: &[f64], x: &[f64]) -> Vec<Vec<f64>> {
        assert_eq!(x.len(), self.sizes[0], "number of inputs");
        let mut all = vec![x.to_vec()];
        let mut at = 0;
        for (k, w) in self.sizes.windows(2).enumerate() {
            let (n, m) = (w[0], w[1]);
            let (weight, bias) = values[at..at + (n + 1) * m].split_at(n * m);
            at += (n + 1) * m;
            let last = k + 2 == self.sizes.len();
            let of = |(row, b): (&[f64], &f64)| {
                let sum = row.iter().zip(&all[k]).map(|(w, x)| w * x).sum::<f64>() + b;
                if last { sum } else { sum.tanh() }
            };
            let next = weight.chunks(n).zip(bias).map(of).collect();
            all.push(next);
        }
        all
    }

    /// Fit the network to pairs of input and output, and return the mean square error.
    pub fn train(
        &mut self,
        pairs: &[(Vec<f64>, Vec<f64>)],
        iterations: usize,
    ) -> Result<f64, ModelError> {
        let [inputs, outputs] = self.shape();
        let fits = |(x, y): &(Vec<f64>, Vec<f64>)| x.len() == inputs && y.len() == outputs;
        if pairs.is_empty() || !pairs.iter().all(fits) {
            return invalid("the pairs do not fit the network");
        }
        let search = Lbfgs {
            iterations,
            tolerance: 1e-9,
            first_step: 0.1,
            ..Lbfgs::default()
        };
        let found = search.minimise(&self.values, &[], |v| {
            let mut gradient = vec![0.0; v.len()];
            let mut error = 0.0;
            let scale = 1.0 / pairs.len() as f64;
            for (x, y) in pairs {
                let all = self.forward(v, x);
                let out = &all[all.len() - 1];
                let mut back: Vec<f64> = out.iter().zip(y).map(|(a, b)| a - b).collect();
                error += scale * back.iter().map(|b| b * b).sum::<f64>();
                back.iter_mut().for_each(|b| *b *= 2.0 * scale);
                let mut end = v.len();
                for (k, w) in self.sizes.windows(2).enumerate().rev() {
                    let (n, m) = (w[0], w[1]);
                    let start = end - (n + 1) * m;
                    let mut before = vec![0.0; n];
                    for (j, b) in back.iter().enumerate() {
                        for i in 0..n {
                            gradient[start + j * n + i] += b * all[k][i];
                            before[i] += b * v[start + j * n + i];
                        }
                        gradient[start + n * m + j] += b;
                    }
                    if k > 0 {
                        // slope of tanh from its value
                        let slope = before.iter_mut().zip(&all[k]);
                        slope.for_each(|(b, a)| *b *= 1.0 - a * a);
                    }
                    back = before;
                    end = start;
                }
            }
            Ok::<_, std::convert::Infallible>((error, gradient))
        });
        let found = found.map_err(|e| ModelError::Invalid(e.to_string()))?;
        self.values = found.at;
        Ok(found.value)
    }

    /// As arrays for a file.
    pub fn to_tensors(&self) -> Tensors {
        let mut t = Tensors::default();
        let mut at = 0;
        for (k, w) in self.sizes.windows(2).enumerate() {
            let (n, m) = (w[0], w[1]);
            let mut put = |name: &str, shape: Vec<usize>| {
                let data = self.values[at..at + shape.iter().product::<usize>()].to_vec();
                at += data.len();
                t.arrays.insert(format!("{k}.{name}"), (shape, data));
            };
            put("weight", vec![m, n]);
            put("bias", vec![m]);
        }
        t
    }

    /// From the arrays of a file.
    pub fn from_tensors(t: &Tensors) -> Result<Self, ModelError> {
        let (mut sizes, mut values) = (Vec::new(), Vec::new());
        for k in 0..t.arrays.len() / 2 {
            let (shape, weight) = t.array(&format!("{k}.weight"), 2)?;
            let (_, bias) = t.array(&format!("{k}.bias"), 1)?;
            let (m, n) = (shape[0], shape[1]);
            let fits = sizes.last().is_none_or(|&last| last == n);
            if !fits || bias.len() != m || n == 0 || m == 0 {
                return Err(ModelError::Format(format!("layer {k} does not fit")));
            }
            if sizes.is_empty() {
                sizes.push(n);
            }
            sizes.push(m);
            values.extend_from_slice(weight);
            values.extend_from_slice(bias);
        }
        if sizes.is_empty() {
            return Err(ModelError::Format("no layers".into()));
        }
        Ok(Self { sizes, values })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_curve() {
        let mut net = Mlp::new(&[2, 8, 8, 1], 3).unwrap();
        let f = |x: f64, y: f64| (3.0 * x).sin() * y + 0.5 * x;
        let grid = |k: usize| k as f64 / 7.0 - 1.0;
        let pairs: Vec<_> = (0..225)
            .map(|k| (grid(k % 15), grid(k / 15)))
            .map(|(x, y)| (vec![x, y], vec![f(x, y)]))
            .collect();
        // tanh differs in its last bits between systems, and with it the path of the search
        let error = net.train(&pairs, 4000).unwrap();
        println!("mean square error {error:.1e}");
        assert!(error < 1e-5);
        assert!((net.run(&[0.31, -0.42])[0] - f(0.31, -0.42)).abs() < 0.02);
        let t = Tensors::from_bytes(&net.to_tensors().to_bytes()).unwrap();
        assert_eq!(Mlp::from_tensors(&t).unwrap(), net);
        assert!(net.train(&[(vec![1.0], vec![1.0])], 1).is_err());
        assert!(Mlp::new(&[3], 0).is_err() && Mlp::from_tensors(&Tensors::default()).is_err());
    }
}
