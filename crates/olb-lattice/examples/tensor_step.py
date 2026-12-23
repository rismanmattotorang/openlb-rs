# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the tensor program of `tensor_step.rs` with XLA and compare it with the solver.

Usage: python3 tensor_step.py DIRECTORY   (needs jax 0.4.30)
"""
import pathlib
import sys

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from jaxlib import xla_client

SIZE = (12, 14, 10)
directory = pathlib.Path(sys.argv[1])


def read(name):
    return np.fromfile(directory / name, dtype="<f8").reshape((19, *SIZE))


backend = jax.devices("cpu")[0].client
program = backend.compile(
    (directory / "step.mlir").read_text(), compile_options=xla_client.CompileOptions()
)
solid = np.fromfile(directory / "solid.bin", dtype=np.uint8).reshape(SIZE).astype(bool)
# force, relaxation frequency, Smagorinsky constant, magic parameter, average density
numbers = [np.float64(v) for v in (1e-5, 0.0, 0.0, 1.7, 0.0, 0.25, 1.0)]
fixed = [backend.buffer_from_pyval(np.asarray(v)) for v in (solid, *numbers)]
flow = [backend.buffer_from_pyval(f) for f in read("before.bin")]
for _ in range(100):
    flow = program.execute([*flow, *fixed])
after = read("after.bin")
error = np.abs(np.stack([np.asarray(f) for f in flow]) - after).max()
moved = np.abs(read("before.bin") - after).max()
print(f"largest difference after 100 steps: {error:.2e}; the flow changed by {moved:.2e}")
assert moved > 1e-3
assert error < 1e-13
