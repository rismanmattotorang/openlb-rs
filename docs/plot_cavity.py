#!/usr/bin/env python3
"""Draw docs/cavity.png from the output of `olb run -o runs cases/cavity2d.toml`.

Usage: python3 docs/plot_cavity.py runs/cavity2d.vti docs/cavity.png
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
offset = start + int(re.search(r'Name="velocity".*?offset="(\d+)"', header).group(1))
size = int.from_bytes(data[offset : offset + 8], "little")
u = np.frombuffer(data, "<f4", size // 4, offset + 8).reshape(ny, nx, 3)

rust = open("crates/olb-functors/src/lib.rs").read()
table = rust[rust.index("GHIA_RE100") :]
table = table[: table.index("];")]
ghia = [(float(a) / float(b), float(c)) for a, b, c in re.findall(r"\((\d+\.\d+) / (\d+\.\d+), (-?\d+\.\d+)\)", table)]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
x, y = np.linspace(0, 1, nx), np.linspace(0, 1, ny)
speed = np.hypot(u[..., 0], u[..., 1])
image = left.pcolormesh(x, y, speed, cmap="magma", shading="gouraud", rasterized=True)
left.streamplot(x, y, u[..., 0], u[..., 1], color="white", linewidth=0.6, density=1.3, arrowsize=0.7)
left.set(title="Speed and streamlines", xlabel="x / H", ylabel="y / H", aspect="equal", xlim=(0, 1), ylim=(0, 1))
fig.colorbar(image, ax=left, label="|u| / U", shrink=0.9)
centre = 0.5 * (u[:, (nx - 1) // 2, 0] + u[:, nx // 2, 0])
right.plot(centre, y, color="#3b4cc0", linewidth=2, label="openlb-rs")
right.plot([g[1] for g in ghia], [g[0] for g in ghia], "o", color="#d1495b", label="Ghia, Ghia and Shin (1982)")
right.axvline(0, color="0.8", linewidth=0.8, zorder=0)
right.set(title="Horizontal velocity on the centre line", xlabel="u / U", ylabel="y / H", ylim=(0, 1))
right.legend(frameon=False, loc="lower right")
fig.savefig(sys.argv[2], dpi=150)
