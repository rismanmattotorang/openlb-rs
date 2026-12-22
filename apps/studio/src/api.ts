// SPDX-License-Identifier: GPL-3.0-or-later
// The interface of `olb serve` (crates/olb-serve/src/http.rs).

export interface Sample {
  step: number;
  steps: number;
  average_rho: number;
  max_u: number;
  residual: number | null;
  drag: number | null;
  lift: number | null;
}

export interface Check {
  lattice: string;
  domain_m: [number, number, number];
  cells: number;
  fluid_cells: number;
  steps: number;
  cell_updates: number;
  population_bytes: number;
  reynolds: number;
  mach: number;
  lattice_velocity: number;
  relaxation_time: number;
  warnings: string[];
}

export interface Report {
  steps: number;
  converged: boolean;
  error: { l2: number } | null;
  force: { drag: number; lift: number; strouhal: number | null } | null;
  reattachment: number | null;
  seconds: number;
  mlups: number;
  files: string[];
}

export type Status = "queued" | "running" | "finished" | "stopped" | "failed";

export interface Run {
  id: number;
  name: string;
  parent: number | null;
  resolution: number | null;
  status: Status;
  error: string | null;
  check: Check;
  progress: Sample | null;
  report: Report | null;
}

export type Quantity = "speed" | "u" | "v" | "w" | "pressure";

export interface Plane {
  width: number;
  height: number;
  planes: number;
  step: number;
  low: number;
  high: number;
  values: Float32Array;
}

async function request(path: string, body?: unknown): Promise<Response> {
  const response = await fetch(
    path,
    body === undefined
      ? undefined
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  );
  if (!response.ok) {
    const answer = await response.json().catch(() => null);
    throw new Error(answer?.error ?? `the server answered with status ${response.status}`);
  }
  return response;
}

const json = async <T>(path: string, body?: unknown): Promise<T> => (await request(path, body)).json();

export const api = {
  cases: () => json<string[]>("/api/cases"),
  caseText: async (name: string) => (await request(`/api/cases/${encodeURIComponent(name)}`)).text(),
  check: (text: string, resolution: number | null) => json<Check>("/api/check", { case: text, resolution }),
  submit: (text: string, resolution: number | null, parent: number | null) =>
    json<Run>("/api/runs", { case: text, resolution, parent }),
  runs: () => json<Run[]>("/api/runs"),
  history: (id: number) => json<Sample[]>(`/api/runs/${id}/history`),
  stop: (id: number) => json<Run>(`/api/runs/${id}/stop`, {}),
  file: (id: number, name: string) => `/api/runs/${id}/files/${encodeURIComponent(name)}`,
  runCase: async (id: number) => (await request(`/api/runs/${id}/files/case.toml`)).text(),
  plane: async (id: number, quantity: Quantity, axis: number, index: number, signal?: AbortSignal): Promise<Plane> => {
    const response = await fetch(
      `/api/runs/${id}/slice?quantity=${quantity}&axis=${axis}&index=${index}`,
      { signal: signal ?? null },
    );
    if (!response.ok) throw new Error("no picture yet");
    const bytes = await response.arrayBuffer();
    const [width = 0, height = 0, planes = 0, step = 0] = new Uint32Array(bytes, 0, 4);
    const [low = 0, high = 0] = new Float32Array(bytes, 16, 2);
    return { width, height, planes, step, low, high, values: new Float32Array(bytes, 24) };
  },
};

/** Call `changed` whenever a run makes progress. Reconnects until the returned function is called. */
export function listen(changed: (run: number) => void): () => void {
  let socket: WebSocket | undefined;
  let timer: number | undefined;
  let open = true;
  const connect = () => {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${scheme}://${location.host}/api/events`);
    socket.onmessage = (m) => changed(JSON.parse(m.data as string).run as number);
    socket.onclose = () => {
      if (open) timer = window.setTimeout(connect, 2000);
    };
  };
  connect();
  return () => {
    open = false;
    window.clearTimeout(timer);
    socket?.close();
  };
}
