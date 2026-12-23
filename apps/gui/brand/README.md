# Logo

The nine velocities of the D2Q9 lattice, in a fluid that moves to the upper right: a node is larger and brighter where the equilibrium holds more particles than at rest. The colours are those of the viridis map, as in the plots.

`icon.svg` is the source. The pictures are made from it:

```bash
rsvg-convert -w 1024 icon.svg -o icon.png
rsvg-convert -w 128 icon.svg -o icon-128.png
```

The window and the README show the small one, the browser tab the SVG, and `cargo xtask app` makes the Dock icon of the macOS app from the large one.
