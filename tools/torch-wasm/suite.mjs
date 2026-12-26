import {peakRSS} from "./peak.mjs";
import {execFile} from "node:child_process";
import {fileURLToPath} from "node:url";
import {createRequire} from "node:module";
import {readFile, stat} from "node:fs/promises";
import {resolve, sep} from "node:path";
const require = createRequire(new URL("../package-index/package.json", import.meta.url));
const {chromium} = require("playwright");
const [build, suite, ...args] = process.argv.slice(2);
if (!build || !suite) throw Error("Usage: node suite.mjs BUILD SUITE [pytest arguments]");
if (!args.length) args.push("--runslow", "tests");
const selection = process.env.QVR_WASM_SELECTION;
const selected = selection ? JSON.parse(await readFile(selection, "utf8")) : null;
const origin = "http://127.0.0.1:8075";
const archives = ["suite.tar.gz", "checkout.tar.gz"];
for (const name of archives) {
  const {size} = await stat(resolve(suite, name));
  // Leave headroom for the envelope under Chromium's 100 MiB message limit.
  if (size >= 74 * 1024 ** 2) throw Error(name + " is too large for route.fulfill: " + size);
}
const files = JSON.parse(await readFile(resolve(suite, "suite.json")));
// The test host can run only a declared external target's reference probe.
// This binding is absent from runtime.js and from ordinary browser runs.
const oracles = process.env.QVR_WASM_ORACLES || "";
const driver = fileURLToPath(new URL("../../tests/transpile/_container.py", import.meta.url));
function measureTarget(request) {
  return new Promise((ok, fail) => {
    const child = execFile("python", ["-I", driver], {maxBuffer: 16 * 1024 * 1024},
      (error, stdout, stderr) => {
        if (error) {
          // Keep the initializer's error even when a long native backtrace
          // or the Python driver follows it. Escape newlines in worker logs.
          console.error("Reference tool failed", JSON.stringify(stderr.slice(0, 8192)));
          fail(Error(stderr.slice(0, 1200) || error.message));
        } else ok(stdout);
      });
    child.stdin.on("error", fail);
    child.stdin.end(request);
  });
}
const worker = `
// Include callers beyond the Rust abort and Emscripten trampolines.
Error.stackTraceLimit = 64;
import * as workerRuntime from "./runtime.js";
import {KernelMessage, QuiversKernel} from "./notebook.js";
import assert from "./jspm/package/nodelibs/browser/assert/strict.js";
import "./stanc.js";

self.comparisonImages = ${JSON.stringify(oracles)};
self.measureTarget = request => measurement("target", request);
self.measurePeak = request => measurement("peak", request);
function measurement(kind, request) {
  return new Promise((ok, fail) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = ({data}) => {
      channel.port1.close();
      if (data.error) fail(Error(data.error));
      else ok(data.result);
    };
    postMessage({kind, request}, [channel.port2]);
  });
}
self.compileStan = (name, source, options) =>
  JSON.stringify(self.stanc(name, source, JSON.parse(options)));

// Use the upstream browser compiler in a fresh global scope for each
// invocation. WebPPL installs globals and maintains an inference coroutine.
const wppl = await fetch("./webppl.js");
if (!wppl.ok) throw Error("Could not load WebPPL");
const compiler = new Blob([await wppl.blob(), "\\n", "(" + webpplMain.toString() + ")()"], {type:"text/javascript"});
function webpplMain() {
  self.onmessage = ({data}) => {
    let stdout = "", stderr = "";
    // Joining console arguments directly flattens arrays, including [x].
    const format = value => Array.isArray(value) ? JSON.stringify(value) : String(value);
    console.log = (...args) => { stdout += args.map(format).join(" ") + "\\n"; };
    console.warn = console.error = (...args) => { stderr += args.join(" ") + "\\n"; };
    const fail = error => postMessage({returncode:1, stdout, stderr:stderr + String(error)});
    try {
      self.webppl.run(data, (_store, value) => {
        if (value !== undefined) console.log(value);
        postMessage({returncode:0, stdout, stderr});
      }, {errorHandlers:[fail]});
    } catch (e) { fail(e); }
  };
}
self.runWebPPL = async source => {
  const url = URL.createObjectURL(compiler);
  let worker, timer;
  try {
    worker = new Worker(url);
    return await new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(Error("WebPPL timed out")), 600000);
      worker.onmessage = ({data}) => resolve(JSON.stringify(data));
      worker.onerror = event => reject(Error(event.message));
      worker.postMessage(source);
    });
  } finally {
    clearTimeout(timer);
    worker?.terminate();
    URL.revokeObjectURL(url);
  }
};

// Loader tests import the generated ES module after going offline. Both
// files come from the test's private directory in the worker filesystem.
self.checkLoader = async (loader, body, bytes, fixture) => {
  const moduleURL = code => URL.createObjectURL(new Blob([code], {type:"text/javascript"}));
  const url = moduleURL(loader);
  const test = moduleURL("export default async function(instantiate,assert,bytes,fixture){\\n"+body+"\\n}");
  try {
    const {instantiate} = await import(url);
    await (await import(test)).default(instantiate, assert, bytes, fixture);
  } finally {
    URL.revokeObjectURL(test);
    URL.revokeObjectURL(url);
  }
};
function beforeImport(py) {
  // PyTensor defaults to Numba in FAST_RUN. Its compiled triangular solve
  // traps on wasm32. Use the built-in VM with the same FAST_RUN rewrites.
  py.runPython(preamble);
}
const preamble = "import os, sys; os.environ['PYTENSOR_FLAGS']='linker=vm,cxx=,numba__cache=False'; sys.path.insert(0, '/repo/vendor')" + "\\n";
self.freshPython = (setup, source, outputs, timeout) => workerRuntime.runIsolated(
  {setup: preamble + setup, source, outputs: JSON.parse(outputs), timeout}, {runWebPPL: self.runWebPPL}
);
// xdist normally exchanges collection and report messages through pipes.
// Each browser client owns a complete, independent interpreter and checkout.
self.verificationWorkers = async request => {
  const clients = JSON.parse(request);
  let waiting = new Map();
  const results = await Promise.all(clients.map(async (python, index) => {
    const exchange = value => new Promise(resolve => {
      waiting.set(index, {resolve, value: JSON.parse(value)});
      if (waiting.size === clients.length) {
        const round = waiting;
        waiting = new Map();
        const batch = JSON.stringify(clients.map((_, i) => round.get(i).value));
        for (const entry of round.values()) entry.resolve(batch);
      }
    });
    const result = await workerRuntime.runIsolated(
      {...python, setup: preamble + python.setup}, {exchange}
    );
    return JSON.parse(result);
  }));
  return JSON.stringify(results);
};
// Run a notebook in an independent, offline CPython instance. The test
// client checks the JupyterLite shell reply against the actual request ID.
let notebook;
const messages = [];
self.openNotebook = async () => {
  const py = await workerRuntime.createInterpreter({beforeImport});
  notebook = new QuiversKernel(py, {
    id: crypto.randomUUID(), name: "qvr", location: "/repo",
    sendMessage: message => messages.push(message),
  });
  await notebook.ready;
};
self.notebookRequest = async (kind, payload, seconds) => {
  const request = KernelMessage.createMessage({
    msgType: kind + "_request", session: notebook.id, channel: "shell",
    content: JSON.parse(payload),
  });
  messages.length = 0;
  let timer;
  try {
    await Promise.race([
      notebook.handleMessage(request),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(Error("Notebook timeout")), seconds * 1000);
      })
    ]);
  } finally {
    clearTimeout(timer);
  }
  const replies = messages.filter(m => m.channel === "shell");
  if (replies.length !== 1 || replies[0].header.msg_type !== kind + "_reply" ||
      replies[0].parent_header.msg_id !== request.header.msg_id) {
    throw Error("Unmatched notebook reply for " + kind);
  }
  if (request.content.silent && messages.some(m =>
      ["stream", "error", "execute_result"].includes(m.header.msg_type))) {
    throw Error("Silent execution published output");
  }
  return JSON.stringify(replies[0]);
};
self.closeNotebook = () => {
  notebook.dispose();
  notebook = null;
  messages.length = 0;
};

try {
  const archives = ${JSON.stringify(archives)}.map(name => ({
    url: new URL(name, import.meta.url).href, path: "/repo",
  }));
  // Any example may import a dependency written for an older release.
  // Only isolated measurements use the smaller current-program runtime.
  const migrations = ${JSON.stringify(process.env.QVR_WASM_MEASUREMENT !== "1")};
  const runtime = await workerRuntime.loadQuivers({beforeImport, archives, migrations});
  const runner = await (await fetch("run_suite.py")).text();
  runtime.runPython(runner);
  const run = runtime.runPython("run");
  self.onmessage = async ({data}) => {
    try {postMessage({code:await run.callPromising(JSON.stringify(data))})}
    catch(e){postMessage({error:String(e)+" "+e.stack})}
  };
  postMessage({ready:true});
} catch(e) {postMessage({error:String(e)+" "+e.stack})}
`;
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL || undefined,
  args: ["--disable-gpu", "--disable-background-networking"],
});
// Let Playwright close its own process tree before the outer hard deadline.
const seconds = Number(process.env.QVR_BROWSER_TIMEOUT);
const deadline = seconds > 0 ? setTimeout(() => {
  console.error("Browser execution deadline reached after " + seconds + " seconds");
  void browser.close();
}, seconds * 1000) : null;
try {
  const page = await browser.newPage();
  page.on("console", (m) => console.log(m.text()));
  page.on("pageerror", (e) => console.error(e));
  const ctx = page.context();
  await ctx.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    const name = url.pathname.slice(1);
    if (!name)
      return route.fulfill({
        contentType: "text/html",
        body: "<!doctype html><title>Quivers tests</title>",
      });
    if (name === "suite.js") return route.fulfill({contentType: "text/javascript", body: worker});
    if (name === "run_suite.py")
      return route.fulfill({body: await readFile(new URL(name, import.meta.url), "utf8")});
    if (name === "packages.json")
      return route.fulfill({json: [...JSON.parse(await readFile(resolve(build, name))), ...files]});
    const isTestAsset = files.includes(name) || name === "webppl.js" || name === "stanc.js" || archives.includes(name) || name.startsWith("jspm/");
    const dir = resolve(isTestAsset ? suite : build);
    const path = resolve(dir, name);
    if (!path.startsWith(dir + sep)) return route.abort();
    return route.fulfill({path});
  });
  if (args.some(path => path === "tests" || path.startsWith("tests/relation_engine/test_memory.py"))) {
    await page.exposeFunction("measurePeak", source => peakRSS(chromium, resolve(build), origin, source));
  }
  if (oracles) await page.exposeFunction("measureTarget", measureTarget);
  await page.goto(origin);
  await page.evaluate(
    () =>
      new Promise((ok, fail) => {
        const w = (window.worker = new Worker("./suite.js", {type: "module"}));
        w.onerror = (e) => fail(Error(e.message));
        w.onmessage = ({data}) => (data.ready ? ok() : fail(Error(data.error)));
      }),
  );
  await ctx.setOffline(true);
  await ctx.route("**/*", (r) => r.abort());
  process.exitCode = await page.evaluate(
    (args) =>
      new Promise((ok, fail) => {
        const w = window.worker;
        w.onerror = (e) => fail(Error(e.message));
        w.onmessage = async ({data, ports}) => {
          if (data.request && ports.length === 1) {
            try {
              const measure = data.kind === "peak" ? window.measurePeak : window.measureTarget;
              ports[0].postMessage({result: await measure(data.request)});
            } catch (error) {
              ports[0].postMessage({error: String(error)});
            } finally {
              ports[0].close();
            }
          } else if (data.error) fail(Error(data.error));
          else ok(data.code);
        };
        w.postMessage(args);
      }),
    {args, selected},
  );
} finally {
  clearTimeout(deadline);
  await browser.close();
}
