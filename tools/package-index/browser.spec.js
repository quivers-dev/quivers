import { readFile } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { test, expect } from "@playwright/test";
import { ALICE, BOB, SHA, respond } from "./fixtures.js";

test.use({ channel: "chrome", serviceWorkers: "block" });
const root = fileURLToPath(new URL("../../site/", import.meta.url));
const mime = { ".css": "text/css", ".js": "text/javascript", ".html": "text/html", ".svg": "image/svg+xml" };

for (const width of [1280, 375]) test(`browse versions and sources at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 820 });
    const community = Promise.withResolvers();
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            if (!path.startsWith(root.endsWith(sep) ? root : root + sep)) return route.abort();
            try {
                const body = await readFile(path);
                return route.fulfill({ body, contentType: mime[extname(path)] || "application/octet-stream" });
            } catch { return route.fulfill({ status: 404 }); }
        }
        if (url.hostname === "raw.githubusercontent.com") {
            if (!url.pathname.startsWith("/quivers-dev/grammar/" + SHA + "/")) return route.abort();
            const body = url.pathname.endsWith("/qvr.toml")
                ? '[package]\nname="grammar"\nversion="0.10.0"'
                : url.pathname.endsWith("/README.md")
                ? "# Grammar\n\n[Application](grammar/rules.qvr.md#application)"
                : "# Chart rules\n\n## Application\n\n```qvr\nexport deduction signature Chart\n```\n\n" +
                  "| Mode | Preferred direction | Application | Harmonic B | Crossed B |\n" +
                  "| --- | --- | --- | --- | --- |\n| CrossRight | Right | Yes | No | Yes |\n\n" +
                  "<script>throw Error('injected')</script>";
            return route.fulfill({ body, contentType: "text/plain" });
        }
        if (["constellation.microcosm.blue", "bsky.network"].includes(url.hostname)) await community.promise;
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network"].includes(url.hostname))
            return route.fulfill({ json: respond(url.href) });
        return route.abort();
    });
    await page.goto("https://quivers.dev/packages/");
    const rows = page.locator(".qv-publication");
    await expect(rows).toHaveCount(1);
    await expect(rows.first()).toContainText("Official");
    await expect(rows.first()).toContainText("0.10.0");
    community.resolve();
    await expect(rows).toHaveCount(2);
    await expect(rows.first()).toContainText(ALICE);
    await expect(rows.last()).toContainText(BOB);
    await expect(rows.last()).toContainText("Community");
    const search = page.locator("#qv-packages input");
    await search.fill("grammar.rules");
    await expect(rows).toHaveCount(2);
    await search.fill("bob.example");
    await expect(rows).toHaveCount(1);
    await search.clear();
    await page.locator("#qv-packages [data-filters] select").selectOption("official");
    await expect(rows).toHaveCount(1);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("catalog.png") });
    await rows.first().getByRole("link").click();
    await expect(page.locator(".qv-install code")).toHaveText("qvr add grammar@0.10.0");
    await page.locator(".qv-prose a").click();
    await expect(page.locator(".qv-prose code")).toContainText("export deduction signature Chart");
    await expect(page.locator(".qv-prose script")).toHaveCount(0);
    const table = page.getByRole("region", { name: "Scrollable table" });
    await expect(table.getByRole("columnheader", { name: "Crossed B" })).toBeVisible();
    if (width === 375) expect(await table.evaluate(el => el.scrollWidth > el.clientWidth)).toBe(true);
    await expect(page.locator(".qv-modules [aria-current]")).toHaveText("grammar.rules");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("reader.png") });
    await page.getByLabel("Package version").selectOption("1.0.0");
    await expect(page.locator("[data-results]")).toContainText("Yanked release");
    await expect(page.locator(".qv-install")).toHaveCount(0);
    await page.getByText("‹ All packages").click();
    await expect(rows).toHaveCount(2);
    await rows.last().getByRole("link").click();
    await expect(page.locator(".qv-install code")).toHaveText("qvr add @" + BOB + "/grammar@0.10.0");
    expect(errors).toEqual([]);
});
