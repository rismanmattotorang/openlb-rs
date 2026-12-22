# Developing openlb-rs with Claude agents

The method in one sentence: OpenLB is executable truth, so an agent never has to be trusted; it has to pass.

## Why this works here

A port has something most software projects lack: a reference program that answers any question about the expected result, bit by bit. The port has used that as follows.

1. The oracle (`cargo xtask oracle`) runs unmodified OpenLB code and records inputs, parameters and outputs in `tests/golden/`.
2. The replay test is written before the implementation and fails.
3. The implementation is done when the test passes bitwise. "Close" is a failure.
4. Physics tests that do not use OpenLB check the oracle itself. This is how the wrong force in upstream's forced TRT was found (`SPECS.md`, F11).

## Roles

Definitions live in `.claude/agents/`. Each role starts with its own context and sees only its packet.

| Role | Does | Must not |
|---|---|---|
| `architect` | turns a roadmap phase into work packets, designs traits, updates `SPECS.md` | write production code |
| `porter` | one packet in one crate: golden data, tests, implementation | change a tolerance, a golden file by hand, or another crate's public API |
| `reviewer` | reads the diff and the upstream source without the author's reasoning | edit files |
| `validator` | runs the gate, breaks the code on purpose, reports what the tests missed | fix what it finds |

People keep four decisions: physics sign-off, approval of `unsafe`, tolerances, and passing a gate.

## A work packet

```
Packet      2.4 Curved walls and forces
Upstream    src/boundary/setBouzidiBoundary.h @ 11b5b76e
Contract    crate olb-boundary; Bouzidi as PostStreamOperator before the flat walls; force in olb-functors
Golden      lockstep/*/bouzidi_*  (recorded before the Rust code runs)
Done when   lock-step T1 on D2Q9 and D3Q19, populations and force; gate passes
Out of scope the Yu variant, thermal walls
```

A packet fits one crate and one session. If it does not, the architect splits it.

## Working in parallel

- Packets that touch different crates run at the same time, each in its own git worktree with its own target directory.
- Trait changes are not parallel work. The architect lands them first.
- `SPECS.md` changes in the same commit as the behaviour, so a merge conflict there is a design conflict and goes to the architect.
- The oracle is built once per machine (`target/oracle`) and reused.

## One packet, step by step

The skill `/port-unit` walks through this list.

1. Read the upstream files and the relevant section of `SPECS.md`.
2. Add the unit to a recorder in `oracle/`, run `cargo xtask oracle record <filter>`.
3. Write the replay test and one property test (conservation, symmetry or convergence). Watch both fail.
4. Implement. When a bit differs, look for the operation order in upstream; never round.
5. `cargo xtask gate --quick` while working, `cargo xtask gate` at the end.
6. Independent review, then commit. The message names the test and the tolerance class.

## What the first phases taught

| Situation | What helped |
|---|---|
| Collision results differ in the last bit | the order of additions in upstream's loop, not its formula |
| Whole-lattice results differ at step 0 | initial state and `initialize()`, not the time step |
| 2-D passes, 3-D edges fail | order of operators inside one priority (F5) |
| Everything is bitwise equal and the physics is wrong | the oracle is wrong (F11); an analytic test decides |
| Builds take minutes | a type parameter that reaches too far (F14) |
| Every test passes and the program is three times slower | a function that was not inlined into its instruction set (F20); run the benchmark, not only the tests |
| A review reports a defect that the notes call solved | look at the source, not at the notes: the function existed and nothing called it |
| A speed test fails on a busy machine | do not blame the machine first; here the code did a thousand times too much work |
| A flow case is off by some per cent | the case, not the kernel: inflow profile, start-up, compressibility (F22 to F24). Refine once and compare |
