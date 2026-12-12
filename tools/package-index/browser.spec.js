import { readFile } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { test, expect } from "@playwright/test";
import { ALICE, BOB, SHA, respond, fixture } from "./fixtures.js";

test.use({ channel: "chrome", serviceWorkers: "block" });
const root = fileURLToPath(new URL("../../site/", import.meta.url));
const mime = { ".wasm": "application/wasm", ".css": "text/css", ".js": "text/javascript", ".html": "text/html", ".svg": "image/svg+xml" };

for (const width of [1280, 375, 320]) test(`browse versions and sources at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 820 });
    const community = Promise.withResolvers();
    const errors = [], requests = [];
    page.on("request", req => requests.push(new URL(req.url()).pathname));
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
            if (url.pathname.endsWith("/grammar.qvr.md")) return route.fulfill({ status: 404 });
            if (url.pathname.endsWith("/grammar.qvr")) return route.fulfill({
                body: "object Token : FinSet 2\n", contentType: "text/plain",
            });
            const body = url.pathname.endsWith("/qvr.toml")
                ? '[package]\nname="grammar"\nversion="0.10.0"'
                : url.pathname.endsWith("/README.md")
                ? "# Grammar\n\n[Application](grammar/rules.qvr.md#application)"
                : "# Chart rules\n\n## Application\n\n```qvr\nimport grammar as G\nexport deduction signature Chart\n    extends G.Chart\n```\n\n" +
                  "| Mode | Preferred direction | Application | Harmonic B | Crossed B |\n" +
                  "| --- | --- | --- | --- | --- |\n| CrossRight | Right | Yes | No | Yes |\n\n" +
                  "### Mode choices\n\n<script>throw Error('injected')</script>";
            return route.fulfill({ body, contentType: "text/plain" });
        }
        if (["constellation.microcosm.blue", "bsky.network"].includes(url.hostname)) await community.promise;
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network"].includes(url.hostname)) {
            const data = respond(url.href);
            if (url.searchParams.get("collection")?.endsWith(".version")) {
                data.records[1].value.modules.push({ path: "grammar.coordination" }, { path: "grammar.dependencies" });
            }
            if (url.searchParams.get("repo") === BOB && url.searchParams.get("collection")?.endsWith(".version")) {
                data.records[1].value.dependencies = [{ package: fixture(ALICE).pkg.uri, name: "grammar", minimum: "0.10.0" }];
            }
            return route.fulfill({ json: data });
        }
        return route.abort();
    });
    await page.goto("https://quivers.dev/packages/");
    const rows = page.locator(".qv-publication");
    const registryTab = page.locator(".md-tabs .qv-site-index:last-child a");
    await expect(registryTab).toHaveText("Package index");
    await expect(registryTab).toHaveAttribute("aria-current", "page");
    if (width < 1280) {
        const drawerEntry = page.locator(".md-nav--primary > .md-nav__list > .md-nav__item:last-child > a");
        await expect(drawerEntry).toHaveText("Package index");
        await expect(drawerEntry).toHaveCSS("border-top-width", "1px");
    }
    const help = page.locator("[data-catalog-help]");
    await expect(help.getByText("Publishing and discovery")).toBeVisible();
    await expect(help.getByRole("link", { name: "Create a package" })).toBeHidden();
    await help.locator("summary").press("Enter");
    await expect(help.getByRole("link", { name: "Create a package" })).toBeVisible();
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
    await expect(help).toBeHidden();
    await expect(page.getByRole("heading", { name: "Which package am I installing?" })).toHaveCount(0);
    const release = page.locator(".qv-release");
    await release.locator("summary").press("Enter");
    await expect(release.getByRole("heading", { name: "Source and registry" })).toBeVisible();
    await expect(release.getByText("Version record", { exact: true })).toBeVisible();
    expect(requests.some(url => url.endsWith(".wasm"))).toBe(false);
    const tabs = page.getByRole("navigation", { name: "Package views" }).getByRole("link");
    await expect(tabs).toHaveCount(3);
    const rowsOfTabs = await tabs.evaluateAll(links => new Set(links.map(a => a.offsetTop)).size);
    expect(rowsOfTabs).toBe(1);
    for (const tab of await tabs.all()) {
        await expect(tab).toHaveCSS("text-decoration-line", "none");
        await tab.hover();
        await expect(tab).toHaveCSS("text-decoration-line", "none");
        expect(await tab.evaluate(a => {
            const range = document.createRange();
            range.selectNodeContents(a);
            return range.getClientRects().length;
        })).toBe(1);
    }
    await expect(page.locator(".qv-modules a").first()).toHaveCSS("text-decoration-line", "none");
    await page.locator(".qv-prose a").click();
    await expect(page).toHaveURL(/#qvr-doc-application$/);
    await expect(page.locator("#qvr-doc-application")).toBeInViewport();
    const outline = page.getByRole("navigation", { name: "On this page" });
    const currentHeading = outline.getByRole("link", { name: "Application", exact: true });
    await expect(currentHeading).toHaveAttribute("aria-current", "location");
    await expect(currentHeading).toHaveCSS("text-decoration-line", "none");
    await expect(outline.locator("li li a")).toHaveText("Mode choices");
    await outline.getByRole("link", { name: "Mode choices" }).click();
    await expect(page.locator("#qvr-doc-mode-choices")).toBeInViewport();
    await expect(outline.getByRole("link", { name: "Mode choices" })).toHaveAttribute("aria-current", "location");
    await expect(page.locator(".qv-prose code")).toContainText("export deduction signature Chart");
    await expect(page.locator(".qv-prose script")).toHaveCount(0);
    await expect(page.locator(".qv-prose .highlight .k").first()).toHaveText("import");
    await expect(page.locator(".qv-prose .highlight .nn").first()).toHaveText("grammar");
    await expect(page.locator(".qv-prose .highlight code")).toHaveText(
        "import grammar as G\nexport deduction signature Chart\n    extends G.Chart\n");
    const table = page.getByRole("region", { name: "Scrollable table" });
    await expect(table.getByRole("columnheader", { name: "Crossed B" })).toBeVisible();
    if (width <= 375) expect(await table.evaluate(el => el.scrollWidth > el.clientWidth)).toBe(true);
    await expect(page.locator(".qv-modules [aria-current]")).toHaveText("grammar.rules");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("reader.png") });
    const packageViews = page.getByRole("navigation", { name: "Package views" });
    await page.evaluate(() => {
        window.qvrTestRoot = document.querySelector("#qv-packages");
        // Give a short view room to keep the scroll offset of a longer one.
        const space = document.createElement("div");
        space.style.height = "100vh";
        window.qvrTestRoot.after(space);
    });
    const beforeTab = await packageViews.evaluate(el => {
        el.scrollIntoView({ block: "center", behavior: "instant" });
        return window.scrollY;
    });
    expect(beforeTab).toBeGreaterThan(0);
    await page.getByRole("link", { name: "Module graph" }).click();
    const center = page.locator(".qv-center");
    await expect(center.locator("strong")).toHaveText("grammar.rules");
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeCloseTo(beforeTab, 0);
    await expect(release).toHaveAttribute("open", "");
    await expect(page.locator(".qv-graph path")).toHaveCount(1);
    const dependency = page.getByRole("group", { name: "Imports", exact: true }).getByRole("link");
    await dependency.scrollIntoViewIfNeeded();
    const beforeNode = await page.evaluate(() => window.scrollY);
    await dependency.click();
    await expect(center.locator("strong")).toHaveText("grammar");
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeCloseTo(beforeNode, 0);
    await page.goBack();
    await expect(center.locator("strong")).toHaveText("grammar.rules");
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeCloseTo(beforeNode, 0);
    await page.goForward();
    await expect(center.locator("strong")).toHaveText("grammar");
    expect(await page.evaluate(() => window.qvrTestRoot === document.querySelector("#qv-packages"))).toBe(true);
    const importers = page.getByRole("group", { name: "Imported by" });
    await expect(importers).toContainText("grammar.rules");
    await expect(importers.getByRole("link")).toHaveCount(3);
    await expect(page.locator(".qv-graph path")).toHaveCount(3);
    if (width <= 375) {
        const labels = importers.locator("strong");
        expect(await labels.evaluateAll(nodes => nodes.every(el =>
            el.offsetHeight <= Math.ceil(parseFloat(getComputedStyle(el).lineHeight))))).toBe(true);
        // A vertical branch should stay on the outside of the other links.
        expect(await page.locator(".qv-graph").evaluate(plot => {
            const right = plot.querySelector(".qv-before .qv-node").getBoundingClientRect().right;
            return [...plot.querySelectorAll("path")].every(path => path.getBoundingClientRect().left >= right - 1);
        })).toBe(true);
    }
    await center.click();
    await expect(page.locator(".qv-prose .highlight .mi")).toHaveText("2");
    await page.getByRole("link", { name: "Package graph" }).click();
    await expect(page.getByRole("group", { name: "Required by" })).toContainText(BOB);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.locator(".qv-before .qv-node").click();
    await expect(page.locator(".qv-identity")).toContainText(BOB);
    await expect(page.getByRole("group", { name: "Requires" })).toContainText(ALICE);
    await page.goBack();
    await expect(page.locator(".qv-identity")).toContainText(ALICE);
    await page.getByLabel("Package version").selectOption("1.0.0");
    await expect(page.locator("[data-results]")).toContainText("Yanked release");
    await expect(page.locator(".qv-install")).toHaveCount(0);
    await page.getByText("‹ All packages").click();
    const scope = page.locator("#qv-packages [data-filters] select");
    await expect(scope).toHaveValue("official");
    await expect(rows).toHaveCount(1);
    await scope.selectOption("all");
    await expect(rows).toHaveCount(2);
    await rows.last().getByRole("link").click();
    await expect(page.locator(".qv-install code")).toHaveText("qvr add @" + BOB + "/grammar@0.10.0");
    expect(requests.filter(path => path === "/packages/")).toHaveLength(1);
    expect(errors).toEqual([]);
});
