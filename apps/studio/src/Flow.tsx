// SPDX-License-Identifier: GPL-3.0-or-later
import { useEffect, useRef, useState } from "react";
import { type Plane, type Quantity, type Run, api } from "./api";
import { paint, scale } from "./colors";
import { number } from "./format";

const QUANTITIES: [Quantity, string][] = [
  ["speed", "Speed"],
  ["u", "Velocity x"],
  ["v", "Velocity y"],
  ["w", "Velocity z"],
  ["pressure", "Pressure"],
];
const SOLID = 0xff555555;
const AXES = ["x", "y", "z"] as const;

/** A plane through the flow. `version` changes when the run has made progress. */
export function Flow({ run, version }: { run: Run; version: number }) {
  const flat = run.check.lattice === "D2Q9";
  const [quantity, setQuantity] = useState<Quantity>("speed");
  const [axis, setAxis] = useState(2);
  const [place, setPlace] = useState(0.5);
  const [loaded, setLoaded] = useState<{ view: string; plane: Plane } | null>(null);
  const [probe, setProbe] = useState<string | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const planes = useRef<{ axis: number; count: number }>({ axis: -1, count: 1 });
  // values of one quantity never appear with the unit of another
  const view = `${quantity}/${axis}`;
  const plane = loaded?.view === view ? loaded.plane : null;
  const latest = useRef(version);
  latest.current = version;
  const wake = useRef(() => {});

  useEffect(() => {
    const abort = new AbortController();
    const load = async () => {
      if (planes.current.axis !== axis) {
        const first = await api.plane(run.id, quantity, axis, 0, abort.signal);
        planes.current = { axis, count: first.planes };
      }
      const index = Math.round(place * (planes.current.count - 1));
      const next = await api.plane(run.id, quantity, axis, index, abort.signal);
      if (!abort.signal.aborted) setLoaded({ view, plane: next });
    };
    // One request at a time: news that arrive during a slow one wait for its end, so that a
    // fast run cannot keep the picture from ever arriving.
    let busy = false;
    let seen = -1;
    const next = async () => {
      if (busy) return;
      busy = true;
      while (seen !== latest.current && !abort.signal.aborted) {
        seen = latest.current;
        await load().catch(() => {
          if (!abort.signal.aborted) setLoaded(null);
        });
      }
      busy = false;
    };
    wake.current = () => void next();
    wake.current();
    return () => abort.abort();
  }, [run.id, quantity, axis, place, view]);
  useEffect(() => wake.current(), [version]);

  const colors = plane && scale(plane.low, plane.high, quantity !== "speed");
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context || !plane || !colors) return;
    context.canvas.width = plane.width;
    context.canvas.height = plane.height;
    context.putImageData(paint(plane.values, plane.width, plane.height, colors, SOLID), 0, 0);
  }, [plane, colors]);

  const unit = quantity === "pressure" ? "Pa" : "m/s";
  const across = AXES.filter((_, k) => k !== axis);
  const move = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!plane) return;
    const box = e.currentTarget.getBoundingClientRect();
    const x = Math.min(plane.width - 1, Math.floor(((e.clientX - box.left) / box.width) * plane.width));
    const y = Math.min(plane.height - 1, Math.floor((1 - (e.clientY - box.top) / box.height) * plane.height));
    const v = plane.values[Math.max(0, y) * plane.width + Math.max(0, x)] ?? NaN;
    setProbe(`${across[0]} ${x}, ${across[1]} ${y}: ${Number.isNaN(v) ? "solid" : `${number(v)} ${unit}`}`);
  };

  return (
    <section>
      <h2>Flow</h2>
      <div className="row">
        <label>
          Quantity{" "}
          <select value={quantity} onChange={(e) => setQuantity(e.target.value as Quantity)}>
            {QUANTITIES.filter(([q]) => !(flat && q === "w")).map(([q, name]) => (
              <option key={q} value={q}>
                {name}
              </option>
            ))}
          </select>
        </label>
        {!flat && (
          <>
            <label>
              Plane normal to{" "}
              <select value={axis} onChange={(e) => setAxis(Number(e.target.value))}>
                {AXES.map((a, k) => (
                  <option key={a} value={k}>
                    {a}
                  </option>
                ))}
              </select>
            </label>
            <label>
              at{" "}
              <input
                type="range"
                min={0}
                max={1}
                step={0.002}
                value={place}
                onChange={(e) => setPlace(Number(e.target.value))}
              />
            </label>
          </>
        )}
      </div>
      {plane && colors ? (
        <>
          <canvas
            ref={canvas}
            className="flow"
            style={{ aspectRatio: `${plane.width} / ${plane.height}`, maxWidth: `calc(26rem * ${plane.width / plane.height})` }}
            onPointerMove={move}
            onPointerLeave={() => setProbe(null)}
            role="img"
            aria-label={`${quantity} on a plane, from ${number(plane.low)} to ${number(plane.high)} ${unit}`}
          />
          <div className="legend">
            <span>{number(colors.low)}</span>
            <span className="ramp" style={{ background: colors.css }} />
            <span>
              {number(colors.high)} {unit}
            </span>
            <span className="quiet">
              <span className="solid" /> solid
            </span>
            <span className="quiet">{probe ?? `step ${plane.step}`}</span>
          </div>
        </>
      ) : (
        <p className="quiet">
          {run.status === "queued" || run.status === "running"
            ? "A picture appears at the end of the next interval."
            : "No picture in memory. The complete flow is in the .vti file."}
        </p>
      )}
    </section>
  );
}
