// Serve only the local build and run the packaged worker in CPU-only Chromium.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {resolve, sep} from "node:path";

const require = createRequire(new URL("../package-index/package.json", import.meta.url));
const {chromium} = require("playwright");
const root = resolve(process.argv[2]);
const origin = "http://127.0.0.1:8075";
const read = name => readFile(new URL(name, import.meta.url), "utf8");

// Ship the repository's actual fixtures to the worker only in this test.
const paths = ["_worker_stack.py", "qiec/tensor_example.py", "qiec/test_wasm.py", "dsl/theories/_sources.py"];
const setup = ["from pathlib import Path"];
for (const path of paths) {
  const text = await read("../../tests/" + path);
  setup.push(`file = Path("/tests/${path}")`, "file.parent.mkdir(exist_ok=True, parents=True)",
             `file.write_text(${JSON.stringify(text)})`);
}
setup.push(await read("./check.py"));
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL || undefined,
  args: ["--disable-gpu", "--disable-background-networking"],
});
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(180_000);
  const context = page.context();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", msg => console.log(msg.text().slice(-1600)));
  await context.route("**/*", async route => {
    const url = new URL(route.request().url());
    const path = resolve(root, "." + url.pathname);
    if (url.origin !== origin || !path.startsWith(root + sep)) {
      errors.push(url.href);
      return route.abort();
    }
    if (url.pathname === "/example.py") {
      return route.fulfill({body: await readFile(path, "utf8") + "\n" + setup.join("\n")});
    }
    return route.fulfill({path});
  });
  await page.goto(origin + "/index.html");
  const status = page.getByRole("status");
  await page.waitForFunction(() => !document.querySelector("pre").innerText.includes("Loading"));
  assert.match(await status.innerText(), /^Ready/);
  await context.setOffline(true);
  // Also block the test's mock file server once boot is complete.
  await context.route("**/*", route => {
    errors.push(route.request().url());
    return route.abort();
  });
  const source = page.locator("textarea");
  const program = await source.inputValue();
  const button = page.getByRole("button");
  async function submit() {
    await button.click();
    await page.waitForFunction(() => !document.querySelector("button").disabled);
    return status.innerText();
  }
  await source.fill("program ???");
  assert.match(await submit(), /parse|syntax/i);
  for (const [y, prior] of [[2, 0], [-2, 0], [-2, 6]]) {
    await source.fill(program.replace("loc=0.0", "loc=" + prior + ".0"));
    await page.locator("input").nth(1).fill(String(y));
    const summary = await submit();
    console.log(summary);
    const values = summary.split("\n").map(line => Number(line.trim().split(/ +/).pop()));
    const mean = (prior + 1 + 2 * y) / 6;
    assert.ok(Math.abs(values[0] - mean) < 0.23, summary);
    assert.ok(Math.abs(values[1] - mean) < 0.18, summary);
    assert.ok(Math.abs(values[2] - 1 / Math.sqrt(6)) < 0.13, summary);
    assert.equal(values[3], 240);
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
