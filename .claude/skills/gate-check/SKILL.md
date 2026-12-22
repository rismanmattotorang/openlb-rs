---
name: gate-check
description: Check whether an openlb-rs phase gate (G0, G1, G2, …) is met, with evidence for every criterion. Use at the end of a phase or when asked for the project status.
---
# Check a gate

1. Read the criteria of the gate in `SPECS.md` section 13.
2. Run `cargo xtask gate`. For a performance criterion also run `cargo xtask bench P1` three times, and note the load it prints; a loaded machine gives no valid number.
3. For each criterion report: met, not met or not measured; the command; the line of output that shows it. A criterion without output is "not measured".
4. If a criterion is not met, name the alternative in `SPECS.md` section 14. Do not change the criterion.

Passing a gate is a decision for a person. Present the table and ask.
