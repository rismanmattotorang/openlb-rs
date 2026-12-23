// SPDX-License-Identifier: GPL-3.0-or-later
// The built page in a real browser against a real server: it starts, a case runs, and the
// canvas shows it. Needs Node.js 22 or later and Chrome or Chromium, nothing else.
//
//   node apps/gui/web/test.mjs [folder for pictures]
//
// With NO_WEBGPU=1 the browser has WebGL2 only.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "../../..");
const chrome = [
  process.env.CHROME,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].find((p) => p && existsSync(p));
if (!chrome) throw new Error("no Chrome found; name it in CHROME");

const work = mkdtempSync(join(tmpdir(), "olb-gui-web-"));
const children = [];
const errors = [];
const start = (program, args) => {
  const child = spawn(program, args, { stdio: ["ignore", "pipe", "pipe"] });
  children.push(child);
  return child;
};
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
async function until(what, ask, seconds = 120) {
  for (const end = Date.now() + seconds * 1000; Date.now() < end; await wait(250)) {
    const answer = await ask().catch(() => null);
    if (answer) return answer;
  }
  throw new Error(`waited ${seconds} s for ${what}`);
}

const port = 20000 + (process.pid % 10000);
const base = `http://127.0.0.1:${port}`;

async function test() {
  const olb = process.env.OLB ?? join(root, "target/release/olb");
  const dist = join(root, "apps/gui/dist");
  start(olb, ["serve", "--port", String(port), "--studio", dist, "--data", join(work, "runs"),
    "--cases", join(root, "cases")]);
  await until("the server", async () => (await fetch(`${base}/api/runs`)).ok);
  const wasm = await fetch(`${base}/olb_gui_bg.wasm`, { method: "GET" });
  if (wasm.headers.get("content-type") !== "application/wasm") throw new Error("wrong type");

  start(chrome, ["--headless=new", "--no-first-run", `--user-data-dir=${join(work, "profile")}`,
    `--remote-debugging-port=${port + 1}`, "--window-size=1280,900", "--enable-unsafe-swiftshader",
    // On Linux this would force WebGPU without a graphics card, and the canvas stays empty.
    ...(process.platform === "linux" ? [] : ["--enable-unsafe-webgpu"]),
    ...(process.env.CI ? ["--no-sandbox"] : []), "about:blank"]);
  const pages = () => fetch(`http://127.0.0.1:${port + 1}/json`).then((r) => r.json());
  const page = await until("the browser", async () =>
    (await pages()).find((p) => p.type === "page"));

  // the protocol of the browser's own tools
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((done, fail) => Object.assign(socket, { onopen: done, onerror: fail }));
  const answers = new Map();
  let last = 0;
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.id) answers.get(m.id)?.(m);
    if (m.method === "Runtime.exceptionThrown") {
      const e = m.params.exceptionDetails;
      errors.push(e.exception?.description ?? e.text);
    }
    if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
      errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
    }
  };
  const call = (method, params = {}) =>
    new Promise((done, fail) => {
      answers.set(++last, (m) => (m.error ? fail(new Error(m.error.message)) : done(m.result)));
      socket.send(JSON.stringify({ id: last, method, params }));
    });
  const value = async (expression) => {
    const r = await call("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.text);
    return r.result.value;
  };
  await call("Runtime.enable");
  await call("Page.enable");
  // no switch of Chrome takes WebGPU away on every system, so the page does not get to see it
  const without = !!process.env.NO_WEBGPU;
  if (without) {
    await call("Page.addScriptToEvaluateOnNewDocument", {
      source: "Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined });",
    });
  }
  await call("Page.navigate", { url: base });
  await until("the interface", () =>
    value(`!document.getElementById("state") && !!document.querySelector("canvas")`));
  const gpu = await value("(async () => !!navigator.gpu && !!(await navigator.gpu.requestAdapter()))()");
  if (without && gpu) throw new Error("the page still has WebGPU");
  console.log(`page is up; ${gpu ? "WebGPU" : "WebGL2 only"}`);

  // the last picture is kept, to see what went wrong
  const shot = async () => {
    const png = (await call("Page.captureScreenshot", { format: "png" })).data;
    if (process.argv[2]) writeFileSync(join(process.argv[2], "web-last.png"), Buffer.from(png, "base64"));
    return png;
  };
  // decoded by the browser, so that this file needs no library
  const colours = (png) =>
    value(`(async () => {
      const image = new Image();
      image.src = "data:image/png;base64,${png}";
      await image.decode();
      const c = new OffscreenCanvas(image.width, image.height).getContext("2d");
      c.drawImage(image, 0, 0);
      const { data } = c.getImageData(0, 0, image.width, image.height);
      const seen = new Set();
      let vivid = 0;
      for (let i = 0; i < data.length; i += 4) {
        const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
        seen.add((r << 16) | (g << 8) | b);
        if (Math.max(r, g, b) - Math.min(r, g, b) > 60) vivid++;
      }
      return { different: seen.size, vivid: vivid / (data.length / 4) };
    })()`);
  const before = await colours(await until("a first picture", async () => {
    const png = await shot();
    return (await colours(png)).different > 20 && png;
  }));

  const click = async (x, y) => {
    for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
      await call("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
    }
  };
  // the tab "Plane": a run that appears on the server is shown there without a click
  await click(320, 16);
  const text = (await (await fetch(`${base}/api/cases/cavity3d`)).text())
    .replace("residual = 1e-5", "residual = 1e-2");
  const made = await fetch(`${base}/api/runs`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ case: text, resolution: 20 }),
  });
  if (!made.ok) throw new Error(await made.text());
  const id = (await made.json()).id;
  await until("the end of the run", async () => {
    const run = await (await fetch(`${base}/api/runs/${id}`)).json();
    if (run.status === "failed") throw new Error(run.error);
    return run.status === "finished";
  });
  const png = await until("the flow on the canvas", async () => {
    const png = await shot();
    // the colours of a cavity fill a good part of the window
    return (await colours(png)).vivid > before.vivid + 0.05 && png;
  }, 60);
  // the same flow in space, drawn by our own renderer; the tab stands beside "Plane"
  await click(384, 16);
  const space = await until("the flow in space", async () => {
    const now = await shot();
    // other colours than the plane, but still the flow
    const seen = await colours(now);
    return now !== png && seen.different > 1000 && seen.vivid > before.vivid + 0.03 && now;
  }, 60);
  if (process.argv[2]) {
    writeFileSync(join(process.argv[2], "web-plane.png"), Buffer.from(png, "base64"));
    writeFileSync(join(process.argv[2], "web-space.png"), Buffer.from(space, "base64"));
  }
  if (errors.length) throw new Error(`errors in the console:\n${errors.join("\n")}`);
  console.log("the page starts, a case runs, and the flow is on the canvas, as a plane and in space");
}

try {
  await test();
} catch (e) {
  if (errors.length) console.error(`the console of the browser:\n${errors.join("\n")}`);
  throw e;
} finally {
  const ended = children.map((c) => new Promise((done) => {
    if (c.exitCode !== null) return done();
    c.on("exit", done);
    c.kill();
  }));
  await Promise.all(ended);
  rmSync(work, { recursive: true, force: true, maxRetries: 5 });
}
