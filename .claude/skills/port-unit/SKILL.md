---
name: port-unit
description: Port one OpenLB model, boundary, operator or functor to openlb-rs, oracle first. Use when asked to port, add or implement something that exists in vendors/openlb.
---
# Port one unit

1. **Scope.** Name the instantiation (`BGKdynamics × D3Q19 × f64`) and list the upstream files it reaches. If `vendors/openlb` is missing, fetch it as described in `tests/golden/README.md`.
2. **Record.** Add the unit to `oracle/collide.cpp`, `lockstep.cpp`, `normals.cpp` or `tables.cpp`. Then run:
   ```bash
   cargo xtask oracle record <filter>
   ```
   Check that only the expected golden files changed.
3. **Test first.** Add the replay to the crate's `tests/golden.rs` or `tests/lockstep.rs`, and one property test that does not need OpenLB. Run both and see them fail.
4. **Implement** in the crate the layer rule assigns. File header: GPL-3.0-or-later plus the upstream copyright lines. Item doc comment: `// Upstream: src/…/file.h @ 11b5b76e`.
5. **Debug a mismatch** in this order: input and parameters; the deviation storage `f_i − t_i`; order of additions; operator order inside a priority; `initialize()`; what the overlap contains.
6. **Finish.** `cargo xtask gate --quick`, then the reviewer agent, then `cargo xtask gate`. Update `SPECS.md` in the same commit if behaviour or a dependency changed.

Stop and ask a person if a tolerance would have to change, if upstream looks wrong, or if `unsafe` is needed.
