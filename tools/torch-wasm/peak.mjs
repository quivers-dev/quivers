// Measure the OS high-water mark of a fresh renderer for each fit. This
// includes CPython, LibTorch, the JS heap and the browser worker itself.
import {readFile} from "node:fs/promises";
import {resolve, sep} from "node:path";

const worker = `
import {loadQuivers} from "./runtime.js";
try {
  function stage(py, label) {
    const heap = py.HEAPU8?.byteLength;
    postMessage({stage:label + (heap ? " (linear capacity " + heap + ")" : "")});
  }
  const runtime = await loadQuivers({
    onProgress: ({item, phase, done}) => {
      if (phase === "start" && item === "python" && !done) postMessage({stage:"base environment"});
      if (phase === "extract" && done) postMessage({stage:"installed " + item});
    },
    beforeImport: py => {
      stage(py, "packages ready");
      const lookup = py.FS.qvrModuleFor;
      py.FS.qvrModuleFor = path => {
        const module = lookup(path);
        if (module || /(_native|arcweight|openblas|_compiler|scipy|numpy)/.test(path)) {
          stage(py, (module ? "linking shared " : "linking ") + path);
        }
        return module;
      };
    },
  });
  const imports = () => runtime.runPython(
    '", ".join(m for m in ("torch._dynamo", "scipy", "sympy", "panproto", "arcweight") if m in __import__("sys").modules)'
  );
  stage(runtime, "Quivers and PyTorch imported " + imports());
  runtime.runPython(\`
from pathlib import Path
from quivers.cli import main
def measure_fit(source):
    Path(".qvr").mkdir(exist_ok=True)
    Path("fit.qvr").write_text(source)
    return main(["experiment", "run", "fit.qvr:fit", "--rerun"])
\`);
  const fit = runtime.runPython("measure_fit");
  self.onmessage = async ({data}) => {
    try {
      const code = await fit.callPromising(data);
      postMessage({code, capacity: runtime.HEAPU8.byteLength, imports: imports()});
    }
    catch (error) { postMessage({error: String(error)}); }
  };
  postMessage({ready:true});
} catch (error) { postMessage({error: String(error)}); }
`;

export async function peakRSS(chromium, root, origin, source) {
  const browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL || undefined,
    args: ["--disable-gpu", "--disable-background-networking", "--renderer-process-limit=1"],
  });
  const timer = setTimeout(() => browser.close(), 1200_000);
  try {
    const page = await browser.newPage();
    const context = page.context();
    await context.route("**/*", route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname === "/") return route.fulfill({contentType: "text/html", body: "<title>Fit</title>"});
      if (url.pathname === "/peak.js") return route.fulfill({contentType: "text/javascript", body: worker});
      const path = resolve(root, "." + url.pathname);
      if (!path.startsWith(root + sep)) return route.abort();
      return route.fulfill({path});
    });
    await page.goto(origin);
    const session = await browser.newBrowserCDPSession();
    async function renderer() {
      const {processInfo} = await session.send("SystemInfo.getProcessInfo");
      const renderers = processInfo.filter(p => p.type === "renderer");
      if (renderers.length !== 1) throw Error("Cannot isolate one renderer for the fit");
      return renderers[0].id;
    }
    const pid = await renderer();
    async function sample(stage) {
      const status = await readFile("/proc/" + pid + "/status", "utf8");
      const fields = status.split("\n").filter(line => /^(VmHWM|VmRSS|RssAnon|RssFile):/.test(line));
      console.log("Renderer", pid, stage, fields.join(" ").replace(/\s+/g, " "));
      return status;
    }
    await sample("before worker");
    await page.exposeFunction("sampleMemory", async stage => { await sample(stage); });
    await page.evaluate(() => new Promise((ok, fail) => {
      const w = window.worker = new Worker("./peak.js", {type: "module"});
      w.onerror = e => fail(Error(e.message));
      w.onmessage = ({data}) => {
        if (data.stage) return void window.sampleMemory(data.stage).catch(fail);
        if (data.ready) ok();
        else fail(Error(data.error));
      };
    }));
    await context.setOffline(true);
    await context.route("**/*", route => route.abort());
    await sample("before fit");
    const {capacity, imports} = await page.evaluate(source => new Promise((ok, fail) => {
      window.worker.onmessage = ({data}) => {
        if (data.stage) return void window.sampleMemory(data.stage).catch(fail);
        if (data.code === 0) ok(data);
        else fail(Error(data.error || "Fit exited with code " + data.code));
      };
      window.worker.postMessage(source);
    }), source);
    if (pid !== await renderer()) throw Error("Renderer changed during measurement");
    const status = await sample("after fit " + imports + " (linear capacity " + capacity + ")");
    const peak = /^VmHWM:\s+(\d+) kB$/m.exec(status);
    if (!peak) throw Error("No Linux high-water mark for the renderer");
    return Number(peak[1]);
  } finally {
    clearTimeout(timer);
    await browser.close();
  }
}
