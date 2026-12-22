import {createRequire} from "node:module";
import {readFile} from "node:fs/promises";
import {resolve, sep} from "node:path";
const require = createRequire(new URL("../package-index/package.json", import.meta.url));
const {chromium} = require("playwright");
const [build, suite, ...args] = process.argv.slice(2);
if (!build || !suite) throw Error("Usage: node suite.mjs BUILD SUITE [pytest arguments]");
if (!args.length) args.push("--runslow", "tests");
const selection = process.env.QVR_WASM_SELECTION;
const selected = selection ? JSON.parse(await readFile(selection, "utf8")) : null;
const origin = "http://127.0.0.1:8075";
const files = JSON.parse(await readFile(resolve(suite, "suite.json")));
const worker = `
import * as workerRuntime from "./runtime.js";
import assert from "./jspm/package/nodelibs/browser/assert/strict.js";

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
async function beforeImport(py) {
  await py.unpackArchive({url:new URL("suite.tar.gz",import.meta.url).href,path:"/repo"});
  py.runPython("import sys; sys.path.insert(0, '/repo/vendor')");
}

// Replay only files read at bootstrap. After initialization no worker
// request can reach the server, including during fresh-interpreter tests.
const assets = new Map();
const fetchLocal = self.fetch.bind(self);
self.fetch = async (input, options) => {
  const url = new Request(input).url;
  const response = await fetchLocal(input, options);
  if (response.ok) assets.set(url, response.clone().blob());
  return response;
};
self.freshPython = async (setup, source) => {
  let stdout = "", stderr = "", returncode = 0;
  const py = await workerRuntime.createInterpreter({
    beforeImport, print: s => { stdout += s + "\\n"; }, printErr: s => { stderr += s + "\\n"; }
  });
  py.runPython(setup);
  try {py.runPython(source);}
  catch (error) {returncode = 1; stderr += String(error);}
  return JSON.stringify({returncode, stdout, stderr});
};
try {
  const runtime = await workerRuntime.loadQuivers({beforeImport});
  const runner = await (await fetch("run_suite.py")).text();
  self.fetch = async input => {
    const url = new Request(input).url;
    if (!assets.has(url)) throw Error("Asset missing from offline worker " + url);
    return new Response(await assets.get(url));
  };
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
    const isTestAsset = files.includes(name) || name === "suite.tar.gz" || name.startsWith("jspm/");
    const dir = resolve(isTestAsset ? suite : build);
    const path = resolve(dir, name);
    if (!path.startsWith(dir + sep)) return route.abort();
    return route.fulfill({path});
  });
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
        w.onmessage = ({data}) => (data.error ? fail(Error(data.error)) : ok(data.code));
        w.postMessage(args);
      }),
    {args, selected},
  );
} finally {
  await browser.close();
}
