// SPDX-License-Identifier: GPL-3.0-or-later
//! Prints the operations per cell of every generated kernel.
fn main() {
    println!("| Model | Lattice | as written | exact | fast | fast: add, mul, div, sqrt |");
    println!("|---|---|---|---|---|---|");
    for r in olb_codegen::report() {
        let f = r.fast;
        println!(
            "| {} | {} | {} | {} | {} | {}, {}, {}, {} |",
            r.model,
            r.lattice,
            r.traced,
            r.exact.total(),
            f.total(),
            f.add,
            f.mul,
            f.div,
            f.sqrt
        );
    }
}
