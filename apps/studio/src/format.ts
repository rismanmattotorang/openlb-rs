// SPDX-License-Identifier: GPL-3.0-or-later

/** A number with four significant digits. */
export function number(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
  return String(Number(v.toPrecision(4)));
}

export const count = (v: number) => v.toLocaleString("en");
