#!/usr/bin/env python3
"""Draw docs/cylinder.png from the output of `olb run -o runs cases/cylinder2d_unsteady.toml`.

Usage: python3 docs/plot_cylinder.py runs/cylinder2d_unsteady.vti docs/cylinder.png
"""
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

data = open(sys.argv[1], "rb").read()
marker = b'encoding="raw">\n_'
start = data.index(marker) + len(marker)
header = data[:start].decode()
extent = [int(v) for v in re.search(r'WholeExtent="([^"]+)"', header).group(1).split()]
nx, ny = extent[1] - extent[0] + 1, extent[3] - extent[2] + 1
origin = [float(v) for v in re.search(r'Origin="([^"]+)"', header).group(1).split()]
dx = float(re.search(r'Spacing="([^" ]+)', header).group(1))
offset = start + int(re.search(r'Name="velocity".*?offset="(\d+)"', header).group(1))
size = int.from_bytes(data[offset : offset + 8], "little")
u = np.frombuffer(data, "<f4", size // 4, offset + 8).reshape(ny, nx, 3)

x, y = origin[0] + dx * np.arange(nx), origin[1] + dx * np.arange(ny)
vorticity = np.gradient(u[..., 1], dx, axis=1) - np.gradient(u[..., 0], dx, axis=0)
fig, axis = plt.subplots(figsize=(11, 2.35), layout="constrained")
axis.pcolormesh(x, y, vorticity, cmap="RdBu_r", vmin=-45, vmax=45, shading="gouraud", rasterized=True)
axis.add_patch(plt.Circle((0.2, 0.2), 0.05, color="0.15"))
axis.set(aspect="equal", xlim=(0, 2.2), ylim=(0, 0.41), xticks=[], yticks=[])
for side in axis.spines.values():
    side.set_visible(False)
fig.savefig(sys.argv[2], dpi=150)
