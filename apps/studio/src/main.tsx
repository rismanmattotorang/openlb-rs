// SPDX-License-Identifier: GPL-3.0-or-later
import { Component, type ReactNode, StrictMode, useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { type Run, type Sample, type Status, api, listen } from "./api";
import { type Draft, Editor, Facts } from "./Editor";
import { Flow } from "./Flow";
import { count, number } from "./format";
import { History } from "./History";
import "./style.css";

const SIGN: Record<Status, string> = { queued: "◌", running: "▶", finished: "✓", stopped: "■", failed: "✕" };

function Details({ run, history, version, again }: { run: Run; history: Sample[]; version: number; again: (d: Draft) => void }) {
  const [error, setError] = useState<string | null>(null);
  const open = run.status === "queued" || run.status === "running";
  const p = run.progress;
  const r = run.report;
  const results: [string, string][] = r
    ? [
        ["Steps", count(r.steps)],
        ["End", r.converged ? "converged" : run.status],
        ["Time", `${number(r.seconds)} s`],
        ["Speed", `${number(r.mlups)} MLUPS`],
        ...(r.error ? [["Error against the reference", `${number(100 * r.error.l2)} %`] as [string, string]] : []),
        ...(r.force ? [["Drag", number(r.force.drag)] as [string, string], ["Lift", number(r.force.lift)] as [string, string]] : []),
        ...(r.force?.strouhal ? [["Strouhal number", number(r.force.strouhal)] as [string, string]] : []),
        ...(r.reattachment ? [["Reattachment", `${number(r.reattachment)} step heights`] as [string, string]] : []),
      ]
    : [];
  const act = (action: () => Promise<unknown>) => {
    setError(null);
    return action().catch((e: Error) => setError(e.message));
  };
  return (
    <>
      <section>
        <div className="row">
          <h2>
            Run {run.id}: {run.name}
          </h2>
          <span className={`status ${run.status}`}>
            {SIGN[run.status]} {run.status}
          </span>
          {open ? (
            <button onClick={() => void act(() => api.stop(run.id))}>Stop</button>
          ) : (
            <button
              onClick={() =>
                void act(async () => {
                  const parent = r?.files.some((f) => f.endsWith(".ckpt")) ? run.id : null;
                  again({ text: await api.runCase(run.id), resolution: run.resolution, parent });
                })
              }
            >
              {r ? "Continue" : "Edit and repeat"}
            </button>
          )}
          {r?.files.map((f) => (
            <a key={f} href={api.file(run.id, f)} download>
              {f}
            </a>
          ))}
        </div>
        {open && p && (
          <progress value={p.step} max={p.steps} aria-label={`step ${p.step} of at most ${p.steps}`} />
        )}
        {run.error && <p className="error">✕ {run.error}</p>}
        {error && <p className="error">✕ {error}</p>}
        {results.length > 0 && (
          <dl>
            {results.map(([name, value]) => (
              <div key={name}>
                <dt>{name}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        )}
      </section>
      <Flow run={run} version={version} />
      <History history={history} />
      <section>
        <h2>Set-up</h2>
        <Facts check={run.check} />
      </section>
    </>
  );
}

function App() {
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [history, setHistory] = useState<Sample[]>([]);
  const [version, setVersion] = useState(0);
  const [offline, setOffline] = useState(false);
  const waiting = useRef(false);
  const current = useRef(selected);
  current.current = selected;

  const refresh = useCallback(async () => {
    try {
      const id = current.current;
      const [all, samples] = await Promise.all([api.runs(), id === null ? [] : api.history(id)]);
      setRuns(all);
      if (current.current === id) setHistory(samples);
      setVersion((v) => v + 1);
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
    // a small case reports hundreds of times per second; the eye does not need that
    const stop = listen(() => {
      if (waiting.current) return;
      waiting.current = true;
      window.setTimeout(() => {
        waiting.current = false;
        void refresh();
      }, 250);
    });
    const slow = window.setInterval(() => void refresh(), 5000);
    return () => {
      stop();
      window.clearInterval(slow);
    };
  }, [refresh]);
  useEffect(() => {
    setHistory([]);
    void refresh();
  }, [selected, refresh]);

  const run = runs.find((r) => r.id === selected);
  return (
    <>
      <header>
        <h1>openlb-rs Studio</h1>
        {offline && <span className="error">✕ no connection to the control server</span>}
      </header>
      <main>
        <nav aria-label="Runs">
          <button
            className={selected === null ? "primary" : ""}
            onClick={() => {
              setDraft(null);
              setSelected(null);
            }}
          >
            New run
          </button>
          {[...runs].reverse().map((r) => (
            <button key={r.id} aria-current={r.id === selected} className="item" onClick={() => setSelected(r.id)}>
              <span>
                {r.id} {r.name}
              </span>
              <span className={`status ${r.status}`}>
                {SIGN[r.status]} {r.status}
              </span>
            </button>
          ))}
        </nav>
        <div>
          {run ? (
            <Details
              key={run.id}
              run={run}
              history={history}
              version={version}
              again={(d) => {
                setDraft(d);
                setSelected(null);
              }}
            />
          ) : (
            <Editor key={draft?.parent ?? draft?.text ?? "new"} draft={draft} started={setSelected} />
          )}
        </div>
      </main>
    </>
  );
}

/** A defect in one view must not leave a blank page while a computation runs. */
class Boundary extends Component<{ children: ReactNode }, { error: string | null }> {
  override state = { error: null as string | null };
  static getDerivedStateFromError(e: unknown) {
    return { error: String(e) };
  }
  override render() {
    if (this.state.error === null) return this.props.children;
    return <p className="error">✕ Studio failed: {this.state.error}. Your runs go on; reload the page.</p>;
  }
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Boundary>
      <App />
    </Boundary>
  </StrictMode>,
);
