#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Draws the banner and the diagrams of README.md into docs/assets.

Run `python3 docs/diagrams.py` after a change. Colours are those of site/assets/css/site.css.
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent / "assets"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"

LIGHT = dict(bg="#f6f8fa", card="#ffffff", ink="#12203a", muted="#495a71", line="#d5dde5",
             accent="#0b6b6b", soft="#dcefed", wire="#6d7c8f")
DARK = dict(bg="#0b1022", card="#131b33", ink="#e6ecf5", muted="#a6b3c9", line="#28345a",
            accent="#5fd6bd", soft="#16363f", wire="#8593ab")


def text(x, y, s, size, fill, weight=400, anchor="middle", font=SANS, spacing=0):
    return (f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" letter-spacing="{spacing}">{escape(s)}</text>')


def rect(x, y, w, h, fill, stroke="none", r=12, dash=False, width=1.25):
    d = ' stroke-dasharray="6 5"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}"{d}/>')


def wire(c, path, dash=False):
    d = ' stroke-dasharray="6 5"' if dash else ""
    return (f'<path d="{path}" fill="none" stroke="{c["wire"]}" stroke-width="1.6" '
            f'stroke-linejoin="round" marker-end="url(#a)"{d}/>')


def card(c, x, y, w, h, title, lines, main=False, dash=False, mono=False):
    out = rect(x, y, w, h, c["soft"] if main else c["card"],
               c["accent"] if main else c["line"], dash=dash, width=1.75 if main else 1.25)
    cx = x + w / 2
    top = y + h / 2 - (len(lines) * 19) / 2 + 2
    out += text(cx, top, title, 17, c["ink"], 650, font=MONO if mono else SANS)
    for i, line in enumerate(lines):
        out += text(cx, top + 23 + 19 * i, line, 13.5, c["muted"])
    return out


def svg(w, h, title, desc, body, c, background=True):
    marker = (f'<defs><marker id="a" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" '
              f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" '
              f'fill="{c["wire"]}"/></marker></defs>')
    back = rect(0.5, 0.5, w - 1, h - 1, c["bg"], c["line"], r=18) if background else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-labelledby="t d"><title id="t">{escape(title)}</title>'
            f'<desc id="d">{escape(desc)}</desc>\n{marker}{back}{body}</svg>\n')


def band(c, y, label):
    return text(36, y, label.upper(), 12, c["accent"], 700, "start", spacing=1.8)


def platform(c):
    b = band(c, 42, "Work with it")
    tops = [("Command line", ["olb check · run · uq"]),
            ("Desktop and browser", ["set up, watch, compare"]),
            ("Studio and terminal", ["web panel, olb-tui"]),
            ("AI agents", ["Model Context Protocol"])]
    for i, (t, lines) in enumerate(tops):
        b += card(c, 36 + i * 286, 56, 270, 76, t, lines)

    b += band(c, 174, "Control plane")
    b += card(c, 322, 188, 842, 70, "olb serve",
              ["owns the runs · checks every case · keeps budgets and logs · local machine only"], main=True)
    for x in (457, 743, 1029):
        b += wire(c, f"M{x} 132V184")
    b += wire(c, "M171 132V336")

    b += band(c, 312, "Simulate")
    steps = [("Case file", ["text, in SI units"]), ("Geometry", ["shapes, STL, scans"]),
             ("Time step", ["collide · stream · exchange"]),
             ("Results", ["VTK, Zarr, checkpoint, report"])]
    for i, (t, lines) in enumerate(steps):
        b += card(c, 36 + i * 286, 340, 270, 80, t, lines, main=i == 2)
        if i < 3:
            b += wire(c, f"M{306 + i * 286} 380H{319 + i * 286}")
    b += wire(c, "M743 258V300H221V336")

    b += band(c, 466, "One source for every collision model")
    b += card(c, 36, 480, 270, 80, "f64 and f32", ["replayed against OpenLB"])
    b += card(c, 322, 480, 270, 80, "Exact rationals", ["conservation without rounding"])
    b += card(c, 608, 480, 270, 80, "CPU kernels", ["generated: AVX2, AVX-512, NEON"], main=True)
    b += card(c, 894, 480, 270, 80, "GPU shaders", ["generated, not yet run on a GPU"], dash=True)
    b += wire(c, "M743 480V424")
    return svg(1200, 592, "The openlb-rs platform",
               "The desktop and browser app, Studio, terminal view and AI agents go through the control "
               "plane, olb serve; the command line can also run a case itself. A case file becomes "
               "geometry, is solved by collide, stream and exchange, and yields results. Each collision "
               "model is written once and used in floating point, in exact rationals, as generated CPU "
               "kernels and as GPU shaders that have not yet run on a GPU.", b, c)


def proof(c):
    steps = [("OpenLB", ["unmodified,", "pinned commit"]),
             ("Golden data", ["every bit of", "every number"]),
             ("Replay test", ["written before", "the code"]),
             ("Rust code", ["a person or", "an agent"]),
             ("Gate", ["bits, then physics", "against theory"])]
    b = band(c, 42, "No model is accepted on trust")
    for i, (t, lines) in enumerate(steps):
        x = 36 + i * 236
        b += card(c, x, 72, 184, 118, t, lines, main=i in (0, 4))
        b += f'<circle cx="{x + 92}" cy="72" r="14" fill="{c["accent"]}"/>'
        b += text(x + 92, 77, str(i + 1), 13.5, c["bg"], 700)
        if i < 4:
            b += wire(c, f"M{x + 184} 131H{x + 232}")
    b += wire(c, "M1072 190V232H836V194", dash=True)
    b += text(954, 256, "one bit differs: fix the code, not the tolerance", 13.5, c["muted"])
    return svg(1200, 280, "How openlb-rs accepts a model",
               "Unmodified OpenLB records golden data. A replay test is written first, then the Rust "
               "code. The gate compares every bit and then checks the physics against theory. A "
               "difference sends the code back.", b, c)


def banner():
    c = DARK
    b = ('<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
         '<stop offset="0" stop-color="#17244a"/><stop offset="1" stop-color="#0b1022"/>'
         '</linearGradient></defs>')
    b += rect(0, 0, 1200, 380, "url(#g)", r=20)
    # streamlines around a body, as a quiet backdrop for the lattice mark
    for i in range(-5, 6):
        y, bend = 190 + i * 30, (1 if i >= 0 else -1) * max(0, 92 - abs(i) * 17)
        b += (f'<path d="M740 {y}C850 {y} 880 {y + bend} 970 {y + bend}S1090 {y} 1200 {y}" fill="none" '
              f'stroke="#5fd6bd" stroke-opacity="{0.34 - abs(i) * 0.045:.2f}" stroke-width="1.5"/>')
    # the nine velocities of D2Q9, larger where the moving fluid has more particles
    nodes = [(-1, 1, 8, "#375b8b"), (-1, 0, 9, "#2e718b"), (-1, -1, 12, "#2b9a85"),
             (0, 1, 9, "#2e718b"), (0, -1, 15, "#61ca61"), (1, 1, 12, "#2b9a85"),
             (1, 0, 15, "#61ca61"), (1, -1, 19, "#fde725")]
    for dx, dy, r, col in nodes:
        x, y = 970 + dx * 62, 190 + dy * 62
        b += f'<path d="M970 190L{x} {y}" stroke="{col}" stroke-width="{r / 2.2:.1f}"/>'
        b += f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>'
    b += '<circle cx="970" cy="190" r="17" fill="#e6ecf5"/>'
    b += text(64, 76, "GAUSSIAN DEEP TECH", 13, c["accent"], 700, "start", spacing=2.6)
    b += text(60, 158, "openlb-rs", 72, "#ffffff", 800, "start", spacing=-2)
    b += text(64, 214, "Fluid simulation that proves what it computed.", 27, c["ink"], 600, "start")
    b += text(64, 254, "A Rust lattice Boltzmann engine, checked bit by bit against OpenLB.",
              17, c["muted"], 400, "start")
    x = 64
    for label, w in (("Verifiable", 118), ("Reproducible", 138), ("Agent-ready", 134)):
        b += rect(x, 292, w, 36, "none", c["accent"], r=18)
        b += text(x + w / 2, 315, label, 14, c["accent"], 600)
        x += w + 14
    return svg(1200, 380, "openlb-rs: fluid simulation that proves what it computed",
               "A Rust lattice Boltzmann engine, checked bit by bit against OpenLB.", b, c, background=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    (OUT / "banner.svg").write_text(banner(), encoding="utf-8")
    for name, draw in (("platform", platform), ("proof", proof)):
        for mode, colours in (("light", LIGHT), ("dark", DARK)):
            (OUT / f"{name}-{mode}.svg").write_text(draw(colours), encoding="utf-8")
