// SPDX-License-Identifier: GPL-3.0-or-later
//! Fast kernels need no more arithmetic than the kernels that OpenLB generates.

/// Operations in upstream's generated `*.cse.h` files at commit 11b5b76e, counted for the
/// same collision with bulk momenta: sums, products and quotients.
const UPSTREAM: [(&str, &str, usize); 9] = [
    ("bgk", "D2Q9", 128),
    ("bgk", "D3Q19", 267),
    ("const_rho_bgk", "D2Q9", 159),
    ("const_rho_bgk", "D3Q19", 328),
    ("rlb", "D3Q19", 303),
    ("forced_bgk", "D2Q9", 210),
    ("forced_bgk", "D3Q19", 451),
    ("smagorinsky_forced_bgk", "D2Q9", 260),
    ("smagorinsky_forced_bgk", "D3Q27", 770),
];

#[test]
fn no_more_operations_than_upstream() {
    let report = olb_codegen::report();
    for (model, lattice, upstream) in UPSTREAM {
        let own = report
            .iter()
            .find(|r| r.model == model && r.lattice == lattice)
            .unwrap_or_else(|| panic!("{model} on {lattice} is not generated"));
        let fast = own.fast.total();
        assert!(fast <= upstream, "{model} {lattice}: {fast} > {upstream}");
        assert!(fast <= own.exact.total() && own.exact.total() <= own.traced);
    }
}
