# Golden data

Recorded from unmodified OpenLB 1.9r0, commit `11b5b76e8c756623efbb815f796849f0f734ab60`, by the programs in `oracle/`. Never edit these files by hand.

| Files | Recorder | Content |
|---|---|---|
| `descriptor-*` | `tables.cpp` | velocities, weights, opposites, `cs²` |
| `core-*` | `tables.cpp` | unit converter |
| `collide-<lattice>-<model>` | `collide.cpp` | populations, parameters and result of single collisions |
| `lockstep-<lattice>-<set-up>` | `lockstep.cpp` | populations and statistics of whole time steps; for `bouzidi_*` also wall distances and the force on the body |
| `geometry-*` | `normals.cpp` | material operations and discrete normals |

Text format: one record per line, a label followed by values. Floating-point values are IEEE-754 bit patterns in hexadecimal, so a comparison is exact. `olb-testkit` reads them.

## Regenerate

```bash
mkdir -p vendors/openlb && cd vendors/openlb && git init -q
git fetch --depth 1 https://gitlab.com/openlb/release.git 11b5b76e8c756623efbb815f796849f0f734ab60
git checkout -q FETCH_HEAD && cd ../..
cargo xtask oracle verify            # record again and compare
cargo xtask oracle record curved     # overwrite one recorder's files, only after a recorder was extended
```

GCC is required. Set `ORACLE_CXX` if it is not found.
