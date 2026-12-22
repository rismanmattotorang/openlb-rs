// SPDX-License-Identifier: GPL-3.0-or-later
// One hue from light to dark for magnitudes; two hues around grey for signed quantities.

const SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const DIVERGING = ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f4b0b0", "#ec4647", "#8f1f20"];

const parse = (hex: string) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));

function table(stops: string[]): Uint32Array {
  const colors = stops.map(parse);
  return Uint32Array.from({ length: 256 }, (_, k) => {
    const x = (k / 255) * (colors.length - 1);
    const i = Math.min(Math.floor(x), colors.length - 2);
    const mix = (c: number) =>
      Math.round((colors[i]?.[c] ?? 0) * (1 - x + i) + (colors[i + 1]?.[c] ?? 0) * (x - i));
    // little-endian RGBA
    return ((255 << 24) | (mix(2) << 16) | (mix(1) << 8) | mix(0)) >>> 0;
  });
}

export interface Scale {
  low: number;
  high: number;
  colors: Uint32Array;
  css: string;
}

const sequential = table(SEQUENTIAL);
const diverging = table(DIVERGING);

/** Colours for values between `low` and `high`. A signed quantity has its grey at zero. */
export function scale(low: number, high: number, signed: boolean): Scale {
  const css = (stops: string[]) => `linear-gradient(to right, ${stops.join(", ")})`;
  if (signed) {
    const end = Math.max(Math.abs(low), Math.abs(high)) || 1;
    return { low: -end, high: end, colors: diverging, css: css(DIVERGING) };
  }
  return { low, high: high > low ? high : low + 1, colors: sequential, css: css(SEQUENTIAL) };
}

/** Paint a plane with its second axis upwards. Solids get the colour `solid`. */
export function paint(values: Float32Array, width: number, height: number, s: Scale, solid: number): ImageData {
  const image = new ImageData(width, height);
  const pixels = new Uint32Array(image.data.buffer);
  const factor = 255 / (s.high - s.low);
  for (let y = 0; y < height; y++) {
    const row = (height - 1 - y) * width;
    for (let x = 0; x < width; x++) {
      const v = values[y * width + x] ?? NaN;
      const k = Math.min(255, Math.max(0, Math.round((v - s.low) * factor)));
      pixels[row + x] = Number.isNaN(v) ? solid : (s.colors[k] ?? solid);
    }
  }
  return image;
}
