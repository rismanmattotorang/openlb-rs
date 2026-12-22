// SPDX-License-Identifier: GPL-3.0-or-later
import { ResponsiveLine } from "@nivo/line";
import { useState } from "react";
import type { Sample } from "./api";
import { number } from "./format";

interface Series {
  name: string;
  color: string;
  value: (s: Sample) => number | null;
}

const RESIDUAL: Series[] = [{ name: "residual", color: "var(--series-1)", value: (s) => s.residual }];
const FORCE: Series[][] = [
  [{ name: "drag", color: "var(--series-1)", value: (s) => s.drag }],
  [{ name: "lift", color: "var(--series-2)", value: (s) => s.lift }],
];

const theme = {
  text: { fill: "var(--text-secondary)", fontSize: 11 },
  axis: { ticks: { text: { fill: "var(--text-secondary)" } }, legend: { text: { fill: "var(--text-secondary)" } } },
  grid: { line: { stroke: "var(--grid)" } },
  crosshair: { line: { stroke: "var(--text-secondary)" } },
};

function Line({ title, series, history, log }: { title: string; series: Series; history: Sample[]; log?: boolean }) {
  const points = history.flatMap((s) => {
    const y = series.value(s);
    return y === null || (log && y <= 0) ? [] : [{ x: s.step, y }];
  });
  if (points.length < 2) return <p className="quiet">{title}: no samples yet.</p>;
  // whole powers of ten around the data; at least one, so that the axis has a direction
  const powers = points.map((p) => (log ? Math.log10(p.y) : 0));
  const low = Math.floor(Math.min(...powers));
  const high = Math.max(Math.ceil(Math.max(...powers)), low + 1);
  const decades = Array.from({ length: high - low + 1 }, (_, k) => 10 ** (low + k));
  const every = Math.ceil(decades.length / 6);
  const ticks = log ? decades.filter((_, k) => k % every === 0) : 5;
  return (
    <figure>
      <figcaption>{title}</figcaption>
      <div className="chart">
        <ResponsiveLine
          data={[{ id: series.name, data: points }]}
          theme={theme}
          colors={[series.color]}
          margin={{ top: 8, right: 16, bottom: 40, left: 60 }}
          xScale={{ type: "linear", min: "auto", max: "auto" }}
          yScale={log ? { type: "log", base: 10, min: 10 ** low, max: 10 ** high } : { type: "linear", min: "auto", max: "auto", nice: true }}
          axisBottom={{ tickValues: 6, tickSize: 0, tickPadding: 8, legend: "step", legendOffset: 32, legendPosition: "middle" }}
          axisLeft={{ tickValues: ticks, tickSize: 0, tickPadding: 8, format: (v) => number(Number(v)) }}
          gridYValues={ticks}
          enableGridX={false}
          enablePoints={false}
          lineWidth={2}
          enableSlices="x"
          animate={false}
          sliceTooltip={({ slice }) => (
            <div className="tooltip">
              step {String(slice.points[0]?.data.x)}: <strong>{number(Number(slice.points[0]?.data.y))}</strong>
            </div>
          )}
        />
      </div>
    </figure>
  );
}

/** Residual and forces over the steps, as charts or as a table. */
export function History({ history }: { history: Sample[] }) {
  const [table, setTable] = useState(false);
  const measured = history.some((s) => s.drag !== null);
  const every = Math.max(1, Math.ceil(history.length / 50));
  return (
    <section>
      <div className="row">
        <h2>History</h2>
        <button onClick={() => setTable(!table)}>{table ? "Show charts" : "Show table"}</button>
      </div>
      {table ? (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Step</th>
                <th>Residual</th>
                <th>Largest lattice velocity</th>
                {measured && <th>Drag</th>}
                {measured && <th>Lift</th>}
              </tr>
            </thead>
            <tbody>
              {history
                .filter((_, k) => (history.length - 1 - k) % every === 0)
                .map((s) => (
                  <tr key={s.step}>
                    <td>{s.step}</td>
                    <td>{number(s.residual)}</td>
                    <td>{number(s.max_u)}</td>
                    {measured && <td>{number(s.drag)}</td>}
                    {measured && <td>{number(s.lift)}</td>}
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          {RESIDUAL.map((s) => (
            <Line key={s.name} title="Residual: relative change of the kinetic energy per interval" series={s} history={history} log />
          ))}
          {measured && FORCE.flat().map((s) => <Line key={s.name} title={`Coefficient of ${s.name}`} series={s} history={history} />)}
        </>
      )}
    </section>
  );
}
