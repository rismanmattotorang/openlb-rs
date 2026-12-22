// SPDX-License-Identifier: GPL-3.0-or-later
import { useEffect, useState } from "react";
import { type Check, api } from "./api";
import { count, number } from "./format";

export interface Draft {
  text: string;
  resolution: number | null;
  parent: number | null;
}

/** Choose or write a case, check it, start it. */
export function Editor({ draft, started }: { draft: Draft | null; started: (id: number) => void }) {
  const [names, setNames] = useState<string[]>([]);
  const [text, setText] = useState(draft?.text ?? "");
  const [resolution, setResolution] = useState(draft?.resolution?.toString() ?? "");
  const [check, setCheck] = useState<Check | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.cases().then(setNames, (e: Error) => setError(e.message));
  }, []);

  const attempt = async (action: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const change = (t: string) => {
    setText(t);
    setCheck(null);
  };
  const cells = resolution === "" ? null : Number(resolution);

  return (
    <section>
      <h2>{draft?.parent ? `Continue run ${draft.parent}` : "New run"}</h2>
      <div className="row">
        <label>
          Start from{" "}
          <select
            value=""
            onChange={(e) => {
              const name = e.target.value;
              void attempt(async () => change(await api.caseText(name)));
            }}
          >
            <option value="" disabled>
              choose a case
            </option>
            {names.map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        <label>
          Cells per length{" "}
          <input
            type="number"
            min={1}
            placeholder="as in the case"
            value={resolution}
            onChange={(e) => {
              setResolution(e.target.value);
              setCheck(null);
            }}
          />
        </label>
      </div>
      <textarea
        aria-label="Case file"
        spellCheck={false}
        value={text}
        onChange={(e) => change(e.target.value)}
        placeholder="A case in TOML. All quantities are in SI units."
      />
      <div className="row">
        <button disabled={busy || !text} onClick={() => void attempt(async () => setCheck(await api.check(text, cells)))}>
          Check
        </button>
        <button
          className="primary"
          disabled={busy || !text}
          onClick={() =>
            void attempt(async () => started((await api.submit(text, cells, draft?.parent ?? null)).id))
          }
        >
          Run
        </button>
        {busy && <span className="quiet">Working…</span>}
      </div>
      {error && (
        <p role="alert" className="error">
          ✕ {error}
        </p>
      )}
      {check && <Facts check={check} />}
    </section>
  );
}

export function Facts({ check }: { check: Check }) {
  const facts: [string, string][] = [
    ["Lattice", check.lattice],
    ["Cells", count(check.cells)],
    ["Steps, at most", count(check.steps)],
    ["Memory", `${number(check.population_bytes / 2 ** 20)} MiB`],
    ["Reynolds number", number(check.reynolds)],
    ["Mach number", number(check.mach)],
    ["Relaxation time", number(check.relaxation_time)],
  ];
  return (
    <>
      <dl>
        {facts.map(([name, value]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {check.warnings.map((w) => (
        <p key={w} className="warning">
          ▲ {w}
        </p>
      ))}
    </>
  );
}
