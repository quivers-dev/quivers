import { readFile } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { test, expect } from "@playwright/test";
import { ALICE, BOB, SHA, respond, fixture, grammarFamily } from "./fixtures.js";
import { METADATA, reference } from "./catalog.js";

test.use({ channel: "chrome", serviceWorkers: "block" });
const root = process.env.QVR_SITE_DIR || fileURLToPath(new URL("../../site/", import.meta.url));
const mime = { ".wasm": "application/wasm", ".css": "text/css", ".js": "text/javascript", ".html": "text/html", ".svg": "image/svg+xml", ".json": "application/json" };

for (const width of [1280, 375]) test(`draw direct dependencies between neighboring packages at ${width}px`, async ({ page }) => {
    const family = grammarFamily();
    await page.setViewportSize({ width, height: 820 });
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
        if (url.hostname === "constellation.microcosm.blue") return route.fulfill({ json: { linking_records: [] } });
        if (url.hostname === "bsky.network") return route.fulfill({ json: { repos: [] } });
        if (url.hostname === "pds.example") {
            const records = {
                "dev.quivers.index.entry": family.grants, "dev.quivers.package.package": family.packages,
                "dev.quivers.package.version": family.releases, "dev.quivers.package.yank": [],
            }[url.searchParams.get("collection")];
            return route.fulfill({ json: { records } });
        }
        if (["plc.directory", "public.api.bsky.app"].includes(url.hostname))
            return route.fulfill({ json: respond(url.href) });
        return route.abort();
    });

    const uri = name => family.packages.find(record => record.value.name === name).uri;
    const plot = page.locator(".qv-network-plot");
    const paths = plot.locator("path");
    const center = plot.locator(".qv-center");
    async function checkGraph(expected) {
        await expect(paths).toHaveCount(expected.length);
        await expect(plot).not.toHaveAttribute("data-animating", "");
        expect(await paths.evaluateAll(edges => edges.map(edge =>
            edge.dataset.from.split("/").at(-1) + " → " + edge.dataset.to.split("/").at(-1)).sort())).toEqual(expected.sort());
        expect(await plot.evaluate(network => {
            const svg = network.querySelector("svg").getBoundingClientRect();
            const marks = [...network.querySelectorAll(".qv-network-node")].map(mark =>
                ({ key: mark.dataset.key, bounds: mark.getBoundingClientRect() }));
            return [...network.querySelectorAll("path")].every(edge => {
                const { from, fromVersion, to, toVersion } = edge.dataset;
                const obstacles = marks.filter(({ key }) => key !== from + "|" + fromVersion && key !== to + "|" + toVersion);
                if (!edge.getAttribute("marker-end") || !edge.getAttribute("d")) return false;
                for (let length = 0; length < edge.getTotalLength(); length += 2) {
                    const { x, y } = edge.getPointAtLength(length);
                    if (obstacles.some(({ bounds: { left, right, top, bottom } }) => x + svg.left > left + 2 &&
                        x + svg.left < right - 2 && y + svg.top > top + 2 && y + svg.top < bottom - 2)) return false;
                }
                return true;
            });
        })).toBe(true);
    }

    await page.goto("https://quivers.dev/packages/?view=graph");
    await expect(page.locator(".qv-focus select option")).toHaveCount(5);
    const select = page.getByRole("combobox", { name: "Center on" });
    await select.selectOption(uri("grammar"));
    await checkGraph(["ccg → grammar", "tlg → grammar", "mg → grammar", "categorial → grammar",
        "ccg → categorial", "tlg → categorial"]);
    const ccgLink = plot.getByRole("link", { name: /ccg/ });
    const tooltip = page.getByRole("tooltip");
    await ccgLink.hover();
    await expect(tooltip.getByText("Requires", { exact: true })).toBeVisible();
    await expect(tooltip.getByText("Minimum 0.2.0", { exact: true })).toBeVisible();
    await expect(tooltip).toContainText("@alice.example");
    const plotBounds = await plot.boundingBox(), detailsBounds = await tooltip.boundingBox();
    expect(detailsBounds.y).toBeGreaterThan(plotBounds.y + plotBounds.height);
    expect(Math.abs(detailsBounds.x - plotBounds.x)).toBeLessThan(1);
    await page.keyboard.press("Escape");
    await expect(tooltip).toBeHidden();
    if (width === 1280) {
        await plot.evaluate(graph => {
            const tail = document.createElement("div");
            tail.style.height = "380px";
            document.body.append(tail);
            window.scrollTo({ top: window.scrollY + graph.getBoundingClientRect().top - 90, behavior: "instant" });
            const traversal = window.graphTraversal = { animated: false };
            document.addEventListener("click", () => { traversal.top = graph.getBoundingClientRect().top; },
                { once: true, capture: true });
            new MutationObserver(records => {
                if (records.some(record => record.target.hasAttribute("data-animating") || record.oldValue === ""))
                    traversal.animated = true;
            }).observe(document.getElementById("qv-packages"),
                { subtree: true, attributes: true, attributeOldValue: true, attributeFilter: ["data-animating"] });
        });
        async function expectAnchor() {
            await expect.poll(() => plot.evaluate(graph =>
                Math.abs(graph.getBoundingClientRect().top - window.graphTraversal.top))).toBeLessThan(2);
        }
        await ccgLink.click();
        await expect(center).toHaveAccessibleName("ccg 0.2.0");
        await expect.poll(() => page.evaluate(() => window.graphTraversal.animated)).toBe(true);
        await expectAnchor();
        // Reproduce the docs theme saving only scroll coordinates, before
        // the new heading finished laying out. Keep the graph in view even
        // if the saved page offset is one line out of date.
        await page.evaluate(() => history.replaceState({ x: window.scrollX, y: window.scrollY - 31 }, ""));
        await page.goBack();
        await expect(center).toHaveAccessibleName("grammar 0.2.0");
        await expectAnchor();
        await page.goForward();
        await expect(center).toHaveAccessibleName("ccg 0.2.0");
        await expectAnchor();
        await page.goBack();
        await expect(center).toHaveAccessibleName("grammar 0.2.0");
        await page.emulateMedia({ reducedMotion: "reduce" });
        await expect(plot).not.toHaveAttribute("data-animating", "");
        await page.evaluate(() => { window.graphTraversal.animated = false; });
        await ccgLink.click();
        await expect(center).toHaveAccessibleName("ccg 0.2.0");
        await expectAnchor();
        expect(await page.evaluate(() => window.graphTraversal.animated)).toBe(false);
        await page.goBack();
        await expect(center).toHaveAccessibleName("grammar 0.2.0");
        await page.emulateMedia({ reducedMotion: "no-preference" });
    }
    const graphPosition = link => link.evaluate(element => [element.style.left, element.style.top]);
    const original = await graphPosition(plot.getByRole("link", { name: /tlg/ }));
    await select.selectOption(uri("categorial"));
    await checkGraph(["ccg → categorial", "tlg → categorial", "categorial → grammar", "ccg → grammar", "tlg → grammar"]);
    expect(await graphPosition(plot.getByRole("link", { name: /tlg/ }))).toEqual(original);
    await page.getByRole("checkbox", { name: "Required by" }).uncheck();
    await checkGraph(["categorial → grammar"]);
    await page.getByRole("checkbox", { name: "Required by" }).check();
    await select.selectOption(uri("ccg"));
    const ccgEdges = ["ccg → categorial", "ccg → grammar", "categorial → grammar"];
    await checkGraph(ccgEdges);
    await center.press("Enter");
    await expect(page.getByRole("heading", { name: "ccg" })).toBeFocused();
    await expect(page.getByRole("link", { name: "Read documentation" })).toHaveAttribute("href", /version=0\.2\.0/);
    await page.getByRole("button", { name: "Close", exact: true }).click();
    await expect(center).toBeFocused();
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({
        package: uri("ccg"), version: "0.1.0", view: "packages",
    }));
    await checkGraph(ccgEdges);
    const dependency = plot.getByRole("group", { name: "Requires" }).getByRole("link", { name: /categorial/ });
    await expect(dependency).toHaveAccessibleDescription(/Required by ccg \(declared minimum 0\.1\.0\)/);
    await expect(dependency).toHaveAttribute("href", /version=0\.1\.0/);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
});

for (const width of [1280, 375, 320]) test(`browse versions and sources at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 820 });
    const community = Promise.withResolvers();
    const errors = [], requests = [];
    const portrait = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==", "base64");
    let avatarReads = 0;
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
                ? "# Grammar\n\nShared grammar types and rules for annotated examples.\n\n[Application](grammar/rules.qvr.md#application)"
                : "# Chart rules\n\n## Application\n\n```qvr\nimport grammar as G\nexport deduction signature Chart\n    extends G.Chart\n```\n\n" +
                  "| Mode | Preferred direction | Application | Harmonic B | Crossed B |\n" +
                  "| --- | --- | --- | --- | --- |\n| CrossRight | Right | Yes | No | Yes |\n\n" +
                  "### Mode choices\n\n<script>throw Error('injected')</script>";
            return route.fulfill({ body, contentType: "text/plain" });
        }
        if (["constellation.microcosm.blue", "bsky.network"].includes(url.hostname)) await community.promise;
        if (url.hostname === "pds.example" && url.searchParams.get("collection") === "app.bsky.actor.profile" &&
            url.searchParams.get("repo") === ALICE) {
            avatarReads++;
            return route.fulfill({ json: { uri: `at://${ALICE}/app.bsky.actor.profile/self`, value: {
                $type: "app.bsky.actor.profile",
                avatar: { $type: "blob", mimeType: "image/png", size: portrait.length, ref: { $link: "b" + "a".repeat(24) } },
            } } });
        }
        if (url.hostname === "pds.example" && url.pathname.endsWith("/com.atproto.sync.getBlob")) {
            return route.fulfill({ body: portrait, contentType: "image/png" });
        }
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network", "public.api.bsky.app"].includes(url.hostname)) {
            const data = respond(url.href);
            if (url.searchParams.get("collection") === METADATA && url.searchParams.get("repo") === ALICE) {
                data.records = [{
                    uri: `at://${ALICE}/${METADATA}/grammar`,
                    value: { $type: METADATA, package: fixture(ALICE).pkg.uri,
                        description: "Types for describing grammatical derivations.",
                        tags: [{ label: "Linguistics", uri: "https://www.wikidata.org/entity/Q8162" }],
                    },
                }];
            }
            if (url.searchParams.get("collection")?.endsWith(".version")) {
                data.records[1].value.modules.push({ path: "grammar.coordination" }, { path: "grammar.dependencies" });
            }
            if (url.searchParams.get("repo") === BOB && url.searchParams.get("collection")?.endsWith(".version")) {
                data.records[1].value.dependencies = [{ package: fixture(ALICE).pkg.uri, name: "grammar", minimum: "0.10.0" }];
            }
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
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
    await expect(help.getByRole("link", { name: "Use a package" })).toBeVisible();
    await expect(help.getByRole("link", { name: "Publish a package" })).toBeVisible();
    await expect(page.getByRole("link", { name: "Quivers docs" })).toBeVisible();
    await expect(page.locator(".qv-index-account").getByRole("button", { name: "Sign in" })).toBeVisible();
    await expect(page.locator(".md-header__source")).toBeHidden();
    await expect(page.locator(".qv-focus-toggle")).toBeHidden();
    await expect(page.locator(".md-search")).toBeHidden();
    await expect(rows).toHaveCount(1);
    await expect(rows.first()).toContainText("Official");
    await expect(rows.first()).toContainText("0.10.0");
    community.resolve();
    await expect(rows).toHaveCount(2);
    await expect(rows.first()).toContainText("@alice.example");
    await expect(rows.first()).toContainText("Types for describing grammatical derivations.");
    await expect(rows.last()).toContainText("Shared grammar types and rules for annotated examples.");
    await expect(rows.first()).toContainText("Used by 1");
    await expect(rows.last()).toContainText("@bob.example");
    await expect(rows.last()).toContainText("Community");
    const search = page.getByRole("searchbox", { name: "Find a package" });
    await search.fill("grammar.rules");
    await expect(rows).toHaveCount(2);
    await search.fill("linguistics");
    await expect(rows).toHaveCount(1);
    await expect(rows.first()).toContainText("@alice.example");
    await search.fill("bob.example");
    await expect(rows).toHaveCount(1);
    await page.getByRole("button", { name: "Clear" }).click();
    await page.locator("[data-scope]").selectOption("official");
    await expect(rows).toHaveCount(1);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("catalog.png") });
    await rows.first().locator(".qv-package-link").click();
    await expect(page.locator(".qv-install code")).toHaveText("qvr add grammar@0.10.0");
    await expect(page.locator(".qv-package-summary")).toHaveText("Types for describing grammatical derivations.");
    await expect(page.getByRole("link", { name: "Linguistics" })).toHaveAttribute("href", "?" + new URLSearchParams({
        concept: "https://www.wikidata.org/entity/Q8162", label: "Linguistics",
    }));

    await expect(page.getByRole("heading", { name: "Which package am I installing?" })).toHaveCount(0);
    const release = page.locator(".qv-release");
    await release.locator("summary").press("Enter");
    await expect(release.getByRole("heading", { name: "Source and registry" })).toBeVisible();
    await expect(release.getByText("Version record", { exact: true })).toBeVisible();
    expect(requests.some(url => url.endsWith(".wasm"))).toBe(false);
    const tabs = page.getByRole("navigation", { name: "Package views" }).getByRole("link");
    await expect(tabs).toHaveCount(4);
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
    const modulePlot = page.locator(".qv-network-plot");
    const center = modulePlot.locator(".qv-center");
    await expect(center.locator("strong")).toHaveText("grammar.rules");
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeCloseTo(beforeTab, 0);
    await expect(release).toHaveAttribute("open", "");
    await expect(modulePlot.locator("path[marker-end]")).toHaveCount(1);
    const dependency = modulePlot.getByRole("group", { name: "Imports", exact: true }).getByRole("link");
    await dependency.hover();
    const importDetails = page.getByRole("tooltip");
    await expect(importDetails.getByText("Imported by", { exact: true })).toBeVisible();
    await expect(importDetails.getByText("grammar.rules", { exact: true })).toBeVisible();
    await dependency.evaluate(el => {
        document.addEventListener("click", () => {
            window.moduleTraversalTop = el.closest(".qv-network-plot").getBoundingClientRect().top;
        }, { once: true, capture: true });
    });
    async function expectModuleAnchor() {
        await expect.poll(() => modulePlot.evaluate(plot =>
            Math.abs(plot.getBoundingClientRect().top - window.moduleTraversalTop))).toBeLessThan(2);
    }
    await dependency.click();
    await expect(center.locator("strong")).toHaveText("grammar");
    await expectModuleAnchor();
    await page.goBack();
    await expect(center.locator("strong")).toHaveText("grammar.rules");
    await expectModuleAnchor();
    await page.goForward();
    await expect(center.locator("strong")).toHaveText("grammar");
    await expectModuleAnchor();
    expect(await page.evaluate(() => window.qvrTestRoot === document.querySelector("#qv-packages"))).toBe(true);
    const importers = modulePlot.getByRole("group", { name: "Imported by" });
    await expect(importers).toContainText("grammar.rules");
    await expect(importers.getByRole("link")).toHaveCount(3);
    await expect(modulePlot.locator("path[marker-end]")).toHaveCount(3);
    await page.getByRole("checkbox", { name: "Imported by" }).uncheck();
    await expect(modulePlot.locator("path[marker-end]")).toHaveCount(0);
    await page.getByRole("checkbox", { name: "Imported by" }).check();
    await expect(modulePlot.locator("path[marker-end]")).toHaveCount(3);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await center.click();
    await page.getByRole("link", { name: "Read documentation", exact: true }).click();
    await expect(page.locator(".qv-prose .highlight .mi")).toHaveText("2");
    await page.getByRole("link", { name: "Package graph" }).click();
    const dependent = page.getByRole("group", { name: "Required by" }).getByRole("link");
    await expect(dependent).toHaveAccessibleDescription(/@bob.example/);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await dependent.click();
    await expect(page.locator(".qv-identity")).toContainText("@bob.example");
    await expect(page.getByRole("group", { name: "Requires" }).getByRole("link")).toHaveAccessibleDescription(/@alice.example/);
    await page.goBack();
    await expect(page.locator(".qv-identity")).toContainText("@alice.example");
    await page.getByLabel("Package version").selectOption("1.0.0");
    await expect(page.locator("[data-results]")).toContainText("Yanked release");
    await expect(page.locator(".qv-install")).toHaveCount(0);
    await page.getByText("‹ All packages").click();
    const scope = page.locator("[data-scope]");
    await expect(scope).toHaveValue("official");
    await expect(rows).toHaveCount(1);
    await scope.selectOption("all");
    await expect(rows).toHaveCount(2);
    const indexViews = page.getByRole("navigation", { name: "Index views" });
    await indexViews.getByRole("link", { name: "Dependency graph" }).click();
    await expect(page.locator(".qv-center")).toContainText("grammar");
    await page.getByRole("group", { name: "Required by" }).getByRole("link").press("Enter");
    await expect(page.locator(".qv-center")).toHaveAttribute("data-key", new RegExp(BOB));
    await expect(page.getByRole("group", { name: "Requires" }).getByRole("link")).toHaveAccessibleDescription(/@alice.example/);
    await indexViews.getByRole("link", { name: "Publishers" }).click();
    await expect(page.locator(".qv-publisher-row")).toHaveCount(2);
    const aliceRow = page.locator(".qv-publisher-row").filter({ has: page.getByRole("link", { name: "@alice.example" }) });
    const bobRow = page.locator(".qv-publisher-row").filter({ has: page.getByRole("link", { name: "@bob.example" }) });
    await expect(aliceRow.locator("img.qv-avatar")).toBeVisible();
    await expect(bobRow.locator(".qv-avatar")).toHaveText("BE");
    await aliceRow.getByRole("link", { name: "@alice.example" }).click();
    await expect(page.getByRole("heading", { name: "Alice", exact: true })).toBeVisible();
    await expect(page.locator(".qv-publisher-title img.qv-avatar")).toBeVisible();
    expect(avatarReads).toBe(1);
    await expect(page.getByText("Grammars for example languages.")).toBeVisible();
    await expect(page.getByRole("button", { name: "Edit profile" })).toHaveCount(0);
    await indexViews.getByRole("link", { name: "Packages", exact: true }).click();
    await rows.last().locator(".qv-package-link").click();
    await expect(page.locator(".qv-install code")).toHaveText("qvr add @bob.example/grammar@0.10.0");
    expect(requests.filter(path => path === "/packages/")).toHaveLength(1);
    expect(errors).toEqual([]);
});

test("account header, narrow profile editing, fallback initials, and palette persistence", async ({ page }) => {
    const writes = [];
    const avatar = "https://cdn.bsky.app/img/avatar/plain/alice";
    const foreignAvatar = "https://other.example/avatar.png";
    const storageRedirect = "https://other.example/redirected-blob";
    const avatarRequests = [];
    page.on("request", request => {
        if ([avatar, foreignAvatar, storageRedirect].includes(request.url())) avatarRequests.push(request.url());
    });
    await page.addInitScript(did => localStorage.setItem("qv-index-account", did), ALICE);
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            if (/\/oauth-[^/]+\.js$/.test(url.pathname)) {
                const body = `export async function profileOAuth() {
                    return { client: { signIn: async (id, options) => {
                        window.mockSignIn = { id, options };
                        throw Error("mock sign-in");
                    } }, restored: { session: {
                        sub: ${JSON.stringify(ALICE)},
                        getTokenInfo: async () => ({ scope: "atproto repo:dev.quivers.actor.profile?action=create&action=update" }),
                        signOut: async () => { window.mockSignedOut = true; },
                        fetchHandler: async (path, options) => {
                            const response = await fetch(path, options);
                            return response;
                        }
                    } } };
                }`;
                return route.fulfill({ contentType: "text/javascript", body });
            }
            if (url.pathname === "/xrpc/com.atproto.repo.putRecord") {
                const body = route.request().postDataJSON();
                writes.push(body);
                return route.fulfill({ json: { uri: `at://${ALICE}/dev.quivers.actor.profile/self`, cid: "mock-saved" } });
            }
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        if (url.href === avatar) {
            return route.fulfill({ contentType: "image/svg+xml",
                body: '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><rect width="1" height="1"/></svg>' });
        }
        if (url.hostname === "pds.example" && url.searchParams.get("collection") === "app.bsky.actor.profile") {
            return route.fulfill({ json: { uri: `at://${ALICE}/app.bsky.actor.profile/self`, value: {
                $type: "app.bsky.actor.profile",
                avatar: { $type: "blob", mimeType: "image/png", size: 128, ref: { $link: "b" + "a".repeat(24) } },
            } } });
        }
        if (url.hostname === "pds.example" && url.pathname.endsWith("/com.atproto.sync.getBlob")) {
            return route.fulfill({ status: 307, headers: { location: storageRedirect, "access-control-allow-origin": "*" } });
        }
        if (url.hostname === "public.api.bsky.app" && url.pathname.endsWith("/app.bsky.actor.getProfile")) {
            expect(url.searchParams.get("actor")).toBe(ALICE);
            return route.fulfill({ json: { did: ALICE, avatar } });
        }
        if (url.pathname === "/xrpc/app.bsky.actor.searchActorsTypeahead") {
            expect(url.searchParams.get("limit")).toBe("8");
            const query = url.searchParams.get("q");
            const actors = query?.startsWith("ali")
                ? [{ did: ALICE, handle: "alice.example", displayName: "Alice Example", avatar }]
                : [];
            if (query === "alic")
                actors.push({ did: BOB, handle: "bob.example", displayName: "Bob Example", avatar: foreignAvatar });
            return route.fulfill({ json: { actors } });
        }
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network",
            "public.api.bsky.app"].includes(url.hostname)) {
            const data = respond(url.href);
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
        }
        return route.abort();
    });
    await page.goto("https://quivers.dev/packages/");
    const accountAvatar = page.locator(".qv-account-menu img.qv-avatar");
    await expect(accountAvatar).toBeVisible();
    await expect(accountAvatar).toHaveAttribute("src", avatar);
    expect(avatarRequests).not.toContain(storageRedirect);
    await page.getByLabel("Account menu for @alice.example").press("Enter");
    await page.getByRole("link", { name: "Publisher profile" }).click();
    const editProfile = page.getByRole("button", { name: "Edit profile" });
    const publisherName = page.getByRole("heading", { name: "Alice", exact: true });
    const publisherLinks = page.getByRole("list", { name: "Publisher links" });
    const packagesHeading = page.getByRole("heading", { name: "Packages", exact: true });
    await expect(editProfile.locator("svg")).toBeVisible();
    for (const width of [1280, 375]) {
        await page.setViewportSize({ width, height: 720 });
        const nameBounds = await publisherName.boundingBox(), pencil = await editProfile.boundingBox();
        const links = await publisherLinks.boundingBox(), packages = await packagesHeading.boundingBox();
        expect(pencil.x).toBeGreaterThanOrEqual(nameBounds.x + nameBounds.width);
        expect(pencil.y).toBeLessThan(nameBounds.y + nameBounds.height);
        expect(packages.y - links.y - links.height).toBeLessThan(60);
    }
    await editProfile.press("Enter");
    await expect(editProfile).toHaveAttribute("aria-expanded", "true");
    await expect(page.getByLabel("Display name")).toBeFocused();
    await page.getByRole("button", { name: "Cancel" }).click();
    await expect(editProfile).toBeFocused();
    await expect(editProfile).toHaveAttribute("aria-expanded", "false");
    await editProfile.click();
    await page.getByLabel("Publisher description", { exact: true }).fill("Updated profile.");
    await page.getByRole("button", { name: "Save profile" }).click();
    await expect(page.getByText("Updated profile.")).toBeVisible();
    await expect(editProfile).toBeFocused();
    await page.setViewportSize({ width: 1280, height: 720 });
    expect(writes).toHaveLength(1);
    expect(writes[0]).toMatchObject({ repo: ALICE, collection: "dev.quivers.actor.profile", rkey: "self", swapRecord: "profile1" });

    const dark = page.getByTitle("Use dark mode", { exact: true });
    await dark.click();
    await expect(page.locator("body")).toHaveAttribute("data-md-color-scheme", "slate");
    await page.reload();
    await expect(page.locator("body")).toHaveAttribute("data-md-color-scheme", "slate");
    await page.getByRole("navigation", { name: "Index views" }).getByRole("link", { name: "Publishers" }).click();
    await page.getByRole("link", { name: "@bob.example" }).click();
    await expect(page.getByRole("heading", { name: "@bob.example", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Edit profile" })).toHaveCount(0);
    await page.getByLabel("Account menu for @alice.example").press("Enter");
    const profileLink = page.getByRole("link", { name: "Publisher profile" });
    await profileLink.hover();
    const menuBounds = await page.locator(".qv-account-menu > div").boundingBox();
    const linkBounds = await profileLink.boundingBox();
    expect(linkBounds.x).toBeGreaterThan(menuBounds.x);
    expect(linkBounds.x + linkBounds.width).toBeLessThan(menuBounds.x + menuBounds.width);
    await page.getByRole("button", { name: "Sign out" }).click();
    const signIn = page.locator(".qv-index-account").getByRole("button", { name: "Sign in" });
    await expect(signIn).toBeVisible();
    await expect(page.getByRole("button", { name: "Edit profile" })).toHaveCount(0);
    expect(await page.evaluate(() => window.mockSignedOut)).toBe(true);
    await page.setViewportSize({ width: 375, height: 640 });
    await signIn.click();
    const dialog = page.getByRole("dialog", { name: "Sign in to Quivers" });
    const handle = dialog.getByRole("combobox", { name: "AT Protocol handle or DID" });
    const list = dialog.getByRole("listbox", { name: "Suggested accounts" });
    const continueButton = dialog.getByRole("button", { name: "Continue" });
    await expect(list).toBeHidden();
    const inputBounds = await handle.boundingBox();
    const continueBounds = await continueButton.boundingBox();
    expect(continueBounds.y - inputBounds.y - inputBounds.height).toBeLessThan(32);
    const bounds = await dialog.boundingBox();
    await handle.fill("ali");
    const option = dialog.getByRole("option", { name: "Alice Example @alice.example" });
    await expect(option.locator("img")).toBeVisible();
    await expect(option.locator("img")).toHaveAttribute("alt", "");
    expect(await dialog.boundingBox()).toEqual(bounds);
    expect(await continueButton.boundingBox()).toEqual(continueBounds);

    await handle.fill("alic");
    const fallback = dialog.getByRole("option", { name: "Bob Example @bob.example" });
    await expect(fallback.locator(".qv-avatar")).toHaveText("BE");
    await expect(fallback.locator("img")).toHaveCount(0);
    expect(avatarRequests).toContain(avatar);
    expect(avatarRequests).not.toContain(foreignAvatar);
    expect(await dialog.boundingBox()).toEqual(bounds);

    const noMatches = page.waitForResponse(response =>
        new URL(response.url()).searchParams.get("q") === "zzz");
    await handle.fill("zzz");
    await noMatches;
    await expect(list).toBeHidden();
    await expect(handle).toHaveAttribute("aria-expanded", "false");
    expect(await dialog.boundingBox()).toEqual(bounds);

    await handle.fill("ali");
    await expect(option).toBeVisible();
    await handle.press("ArrowDown");
    await expect(option).toHaveAttribute("aria-selected", "true");
    await expect(handle).toHaveAttribute("aria-activedescendant", await option.getAttribute("id"));
    await handle.press("Escape");
    await expect(page.getByRole("dialog", { name: "Sign in to Quivers" })).toBeVisible();
    await expect(option).toHaveCount(0);
    await handle.press("ArrowDown");
    await expect(option).toBeVisible();
    await handle.press("ArrowDown");
    await handle.press("Enter");
    await expect(handle).toHaveValue("alice.example");
    await expect(handle).toBeFocused();
    expect(await page.evaluate(() => window.mockSignIn)).toBeUndefined();
    await handle.fill("ali");
    await expect(option).toBeVisible();
    await handle.clear();
    await expect(list).toBeHidden();
    await handle.fill("ali");
    await option.click();
    await expect(handle).toHaveValue("alice.example");
    await expect(list).toBeHidden();
    await continueButton.click();
    await expect(page.getByText("Could not start sign-in. Check the handle and try again.")).toBeVisible();
    expect(await page.evaluate(() => window.mockSignIn)).toEqual({
        id: "alice.example", options: { scope: "atproto", state: "" },
    });
    await page.getByRole("button", { name: "Cancel" }).click();
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.getByRole("link", { name: "Quivers docs" }).click();
    await expect(page.locator(".md-header__source")).toBeVisible();
    await expect(page.locator(".qv-index-account")).toHaveCount(0);
    await expect(page.locator("body")).toHaveAttribute("data-md-color-scheme", "slate");
});

test("literate recurrence math survives module navigation and preserves text, code, and provenance", async ({ page }) => {
    const math = new URL("./node_modules/mathjax/es5/", import.meta.url);
    const content = String.raw`# Recurrence

## Products

Given token embeddings $E_i$, update $h_t = \tanh(W_x E_i + W_h h_{t-1})$.
This line is part of the same paragraph.${"  "}
This one follows an explicit line break. It costs \$4.

$$
h_t = \tanh(W_x E_i + W_h h_{t-1})
$$

$\href{https://unsafe.example/}{x}$

~~~qvr
-- $literal$
-- ${"width ".repeat(60)}
~~~
`;
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        const cdn = "/ajax/libs/mathjax/3.2.2/es5/";
        if (url.hostname === "cdnjs.cloudflare.com" && url.pathname.startsWith(cdn)) {
            try {
                const path = new URL(url.pathname.slice(cdn.length), math);
                const type = url.pathname.endsWith(".woff") ? "font/woff" : "text/javascript";
                return route.fulfill({ body: await readFile(path), contentType: type });
            } catch { return route.fulfill({ status: 404 }); }
        }
        if (url.hostname === "raw.githubusercontent.com") {
            const body = url.pathname.endsWith("/qvr.toml")
                ? '[package]\nname="grammar"\nversion="0.10.0"'
                : url.pathname.endsWith("/rules.qvr.md") ? content : "# Grammar\n\nRead the recurrence in the next module.";
            return route.fulfill({ body, contentType: "text/plain" });
        }
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network",
            "public.api.bsky.app"].includes(url.hostname)) {
            const data = respond(url.href);
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
        }
        return route.abort();
    });
    const params = new URLSearchParams({ package: fixture(ALICE).pkg.uri, module: "grammar.rules" });
    await page.goto("https://quivers.dev/packages/?" + params + "#qvr-doc-products");
    const prose = page.locator(".qv-prose");
    await expect(prose.locator("span.arithmatex mjx-container")).toHaveCount(3);
    await expect(prose.locator("div.arithmatex mjx-container")).toHaveCount(1);
    await expect(prose.locator('a[href*="unsafe.example"]')).toHaveCount(0);
    await expect(prose.getByText("Given token embeddings", { exact: false })).toContainText("It costs $4.");
    await expect(prose.locator("p br")).toHaveCount(1);
    await expect(prose.locator("pre code")).toContainText("-- $literal$");
    const source = page.getByRole("link", { name: "View source at " + SHA.slice(0, 10) });
    await expect(source).toHaveAttribute("href", new RegExp(SHA + "/grammar/rules.qvr.md$"));
    const measure = () => prose.evaluate(el => {
        const para = el.querySelector("p").getBoundingClientRect();
        const pre = el.querySelector("pre");
        const fence = pre.getBoundingClientRect();
        return [Math.abs(para.left - fence.left), Math.abs(para.right - fence.right), pre.scrollWidth > pre.clientWidth,
            document.documentElement.scrollWidth <= innerWidth];
    });
    for (const width of [1280, 375]) {
        await page.setViewportSize({ width, height: 800 });
        expect(await measure()).toEqual([0, 0, true, true]);
    }
    const modules = page.getByRole("navigation", { name: "Published modules" });
    await modules.getByRole("link", { name: "Readme" }).click();
    await expect(prose.locator("mjx-container")).toHaveCount(0);
    await modules.getByRole("link", { name: "grammar.rules" }).click();
    await expect(prose.locator("span.arithmatex mjx-container")).toHaveCount(3);
    await expect(prose.locator("div.arithmatex mjx-container")).toHaveCount(1);
});

test("documentation search and ordinary MathJax retain their controls and rendering", async ({ page }) => {
    const math = new URL("./node_modules/mathjax/es5/", import.meta.url);
    const textRequests = new Set();
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            if (["/search/search_index.json", "/sitemap.xml"].includes(url.pathname)) {
                if (route.request().resourceType() !== "fetch") return route.abort();
                textRequests.add(url.pathname);
            }
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        const cdn = "/ajax/libs/mathjax/3.2.2/es5/";
        if (url.hostname === "cdnjs.cloudflare.com" && url.pathname.startsWith(cdn)) {
            try {
                const path = new URL(url.pathname.slice(cdn.length), math);
                const type = url.pathname.endsWith(".woff") ? "font/woff" : "text/javascript";
                return route.fulfill({ body: await readFile(path), contentType: type });
            } catch { return route.fulfill({ status: 404 }); }
        }
        return route.abort();
    });
    await page.goto("https://quivers.dev/examples/vanilla-rnn-lm/");
    await expect(page.locator(".md-header__source")).toBeVisible();
    await expect(page.getByRole("button", { name: "Enter focus mode" })).toBeVisible();
    await expect(page.locator("article span.arithmatex mjx-container").first()).toBeVisible();
    const search = page.locator(".md-search__input");
    await search.fill("category");
    await expect(page.locator(".md-search-result__meta")).toHaveText(/\d+ matching documents/, { timeout: 15_000 });
    expect(textRequests).toEqual(new Set(["/search/search_index.json", "/sitemap.xml"]));
    await page.getByTitle("Clear", { exact: true }).click();
    await expect(search).toHaveValue("");
    const widths = () => page.locator(".md-content__inner").evaluate(el => {
        const p = el.querySelector(":scope > p").getBoundingClientRect();
        const pre = el.querySelector(":scope > .highlight pre").getBoundingClientRect();
        return Math.abs(p.left - pre.left) < 1 && Math.abs(p.right - pre.right) < 1;
    });
    await expect.poll(widths).toBe(true);
    const toggle = page.locator("[data-md-toggle=search]");
    await expect(toggle).toBeChecked();
    for (const width of [375, 320]) {
        await page.setViewportSize({ width, height: 800 });
        const viewport = await page.locator(".md-search").evaluate(async search => {
            // Sample frames during the desktop-to-mobile transition, including
            // the transformed overlay even if root scrolling is locked.
            let documentWidth = 0, overlayWidth = 0, panelRight = 0;
            for (let frame = 0; frame < 24; frame++) {
                await new Promise(requestAnimationFrame);
                documentWidth = Math.max(documentWidth, document.documentElement.scrollWidth);
                overlayWidth = Math.max(overlayWidth, search.querySelector(".md-search__overlay").getBoundingClientRect().width);
                panelRight = Math.max(panelRight, search.querySelector(".md-search__inner").getBoundingClientRect().right);
            }
            return { documentWidth, overlayWidth, panelRight };
        });
        expect(viewport).toEqual({ documentWidth: width, overlayWidth: width, panelRight: width });
        await expect.poll(widths).toBe(true);
    }
    await search.press("Escape");
    await expect(toggle).not.toBeChecked();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320);
});

test("the owner can create a profile before publishing, and consent opens the editor", async ({ page }) => {
    const owner = "did:plc:" + "c".repeat(24);
    const profile = "dev.quivers.actor.profile";
    const scope = "atproto repo:" + profile + "?action=create&action=update";
    const writes = [];
    await page.addInitScript(did => localStorage.setItem("qv-index-account", did), owner);
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            if (/\/oauth-[^/]+\.js$/.test(url.pathname)) return route.fulfill({
                contentType: "text/javascript", body: `
                    export async function profileOAuth() {
                        const subject = ${JSON.stringify(owner)};
                        const options = JSON.parse(sessionStorage.getItem("mockGrant"));
                        const session = {
                            sub: subject,
                            getTokenInfo: async () => ({ scope: options?.scope || "atproto" }),
                            fetchHandler: (path, request) => fetch(path, request),
                        };
                        return { client: { signIn: async (did, grant) => {
                            sessionStorage.setItem("mockGrant", JSON.stringify({ did, ...grant }));
                            location.reload();
                        } }, restored: { session, state: options?.state } };
                    }`,
            });
            if (url.pathname === "/xrpc/com.atproto.repo.putRecord") {
                const body = route.request().postDataJSON();
                writes.push(body);
                return route.fulfill({ json: { uri: `at://${owner}/${profile}/self`, cid: "mock-profile" } });
            }
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        if (url.hostname === "plc.directory" && url.pathname === "/" + owner) return route.fulfill({ json: {
            id: owner, alsoKnownAs: ["at://new.example"], service: [
                { id: "#atproto_pds", type: "AtprotoPersonalDataServer", serviceEndpoint: "https://pds.example" },
            ],
        } });
        if (url.hostname === "public.api.bsky.app" && url.searchParams.get("handle") === "new.example")
            return route.fulfill({ json: { did: owner } });
        if (url.hostname === "pds.example" && url.searchParams.get("repo") === owner) {
            const collection = url.searchParams.get("collection");
            if (url.pathname.endsWith("/listRecords")) return route.fulfill({ json: { records: [] } });
            if (collection === "app.bsky.actor.profile") return route.fulfill({ json: {
                uri: `at://${owner}/app.bsky.actor.profile/self`,
                value: { $type: collection, description: "Only on Bluesky." },
            } });
            return route.fulfill({ status: 400, json: { error: "RecordNotFound" } });
        }
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network",
            "public.api.bsky.app"].includes(url.hostname)) {
            const data = respond(url.href);
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
        }
        return route.abort();
    });
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ publisher: owner }));
    await expect(page.getByRole("heading", { name: "@new.example" })).toBeVisible();
    await expect(page.getByText("No published packages found for this account.")).toBeVisible();
    await expect(page.getByText("Only on Bluesky.")).toHaveCount(0);
    await page.getByRole("button", { name: "Edit profile" }).click();
    await expect(page.getByLabel("Display name")).toBeFocused();
    expect(await page.evaluate(() => JSON.parse(sessionStorage.getItem("mockGrant")))).toEqual({
        did: owner, scope, state: owner,
    });
    await page.getByLabel("Display name").fill("New publisher");
    await page.getByLabel("Publisher description").fill("About my Quivers packages.");
    await page.getByRole("button", { name: "Add a link" }).click();
    await expect(page.getByLabel("HTTPS URL", { exact: true })).toBeFocused();
    await page.getByLabel("HTTPS URL", { exact: true }).fill("https://bsky.app/profile/new.example");
    await page.getByLabel("Link label (optional)", { exact: true }).fill("Bluesky");
    await page.getByRole("button", { name: "Add a link" }).click();
    await page.getByLabel("HTTPS URL", { exact: true }).last().fill("https://example.org/projects");
    await page.getByRole("button", { name: "Save profile" }).click();
    await expect(page.getByRole("heading", { name: "New publisher" })).toBeVisible();
    expect(writes).toHaveLength(1);
    expect(writes[0]).toMatchObject({ repo: owner, collection: profile, rkey: "self", swapRecord: null,
        record: { links: [{ url: "https://bsky.app/profile/new.example", label: "Bluesky" }, { url: "https://example.org/projects" }] } });
    const links = page.getByRole("list", { name: "Publisher links" });
    await expect(links.getByRole("link", { name: "Bluesky" })).toHaveAttribute("href", "https://bsky.app/profile/new.example");
    await expect(links.getByRole("link", { name: "example.org" })).toHaveAttribute("href", "https://example.org/projects");
    await page.getByRole("button", { name: "Edit profile" }).click();
    await page.getByRole("button", { name: "Remove link" }).last().click();
    await page.getByRole("button", { name: "Save profile" }).click();
    await expect(links.getByRole("link", { name: "example.org" })).toHaveCount(0);
    expect(writes[1].swapRecord).toBe("mock-profile");
    expect(writes[1].record.links).toHaveLength(1);
    await page.getByRole("link", { name: "Publishers", exact: true }).click();
    await expect(page.locator(".qv-publisher-row")).toHaveCount(2);
    await expect(page.locator(".qv-publisher-row").getByText("@new.example")).toHaveCount(0);
});

test("browse an ungranted workspace and follow its exact package pins", async ({ page }, testInfo) => {
    const { workspaceFixture, WORKSPACE_GIT } = await import("./workspace-fixture.js");
    const { PACKAGE, RELEASE, WORKSPACE, WORKSPACE_METADATA, WORKSPACE_RELEASE } = await import("./catalog.js");
    const { base, metadata, releases, packages, versions } = workspaceFixture();
    const discovery = Promise.withResolvers();
    const requests = [];
    await page.setViewportSize({ width: 1280, height: 880 });
    page.on("request", request => {
        if (request.resourceType() === "document") requests.push(request.url());
    });
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        const collection = url.searchParams.get("collection");
        if (url.hostname === "constellation.microcosm.blue") {
            if (collection === WORKSPACE) {
                await discovery.promise;
                return route.fulfill({ json: { linking_records: [{ collection, did: BOB, rkey: "parser_linking" }] } });
            }
            return route.fulfill({ json: { linking_records: [] } });
        }
        if (url.hostname === "bsky.network")
            return route.fulfill({ json: { repos: collection === PACKAGE ? [{ did: ALICE }] : [] } });
        if (url.hostname === "pds.example") {
            const owner = url.searchParams.get("repo");
            if (url.pathname === "/xrpc/com.atproto.repo.listRecords") {
                const selected = ({
                    [WORKSPACE]: [base], [WORKSPACE_METADATA]: [metadata], [WORKSPACE_RELEASE]: releases,
                    [PACKAGE]: packages, [RELEASE]: versions,
                })[collection];
                if (owner === BOB && selected) return route.fulfill({ json: { records: selected } });
                if ([WORKSPACE, WORKSPACE_METADATA, WORKSPACE_RELEASE].includes(collection))
                    return route.fulfill({ json: { records: [] } });
            }
        }
        if (url.hostname === "raw.githubusercontent.com") {
            if (url.pathname.endsWith("/qvr.toml"))
                return route.fulfill({ body: '[package]\nname="state_measures"\nversion="0.1.1"', contentType: "text/plain" });
            return route.fulfill({ body: "# State measures\n\nPinned state measures documentation.", contentType: "text/plain" });
        }
        if (["plc.directory", "bob.example", "pds.example", "public.api.bsky.app"].includes(url.hostname)) {
            const data = respond(url.href);
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
        }
        return route.abort();
    });
    await page.goto("https://quivers.dev/packages/");
    await expect(page.locator(".qv-publication").first()).toContainText("Official");
    const tabs = page.getByRole("navigation", { name: "Index views" });
    const workspaceTab = tabs.getByRole("link", { name: "Workspaces" });
    await workspaceTab.click();
    await expect(page.getByRole("status").first()).toContainText("Looking for workspaces");
    discovery.resolve();
    const search = page.getByRole("searchbox", { name: "Find a workspace" });
    const workspace = page.getByRole("link", { name: "Parser linking", exact: true });
    await expect(workspace).toBeVisible();
    await search.fill("parser_observers");
    await expect(workspace).toBeVisible();
    await page.getByRole("button", { name: "Clear" }).click();
    await workspace.press("Enter");
    await expect(page).toHaveURL(url => url.searchParams.get("workspace") === base.uri);
    const version = page.getByLabel("Workspace version");
    await expect(version).toHaveValue("0.2.0");
    await expect(page.locator("[data-filters]")).toBeHidden();
    await expect(page.getByRole("heading", { name: "Parser linking", exact: true })).toBeFocused();
    await expect(page.getByRole("link", { name: "Source repository" })).toBeHidden();
    await page.locator(".qv-workspace .qv-release > summary").press("Enter");
    await expect(page.getByRole("link", { name: "Source repository" })).toHaveAttribute("href", WORKSPACE_GIT);
    await expect(page.locator(".qv-workspace .qv-release-pins time")).toHaveAttribute("datetime", "2026-12-12T00:00:00.000Z");
    await expect(page.getByRole("link", { name: "Release documentation" })).toHaveAttribute("href", "https://example.com/parser-linking/0.2.0/");
    await expect(page.locator(".qv-member")).toHaveCount(4);
    await expect(page.locator(".qv-member").first()).toContainText("0.1.1");
    await expect(page.locator(".qv-member").first()).toContainText("packages/state_measures");
    await expect(page.locator(".qv-member-description")).toHaveText(["Pinned state measures documentation."]);
    await expect(page.getByRole("link", { name: "state_measures" })).toHaveAttribute("href", /version=0\.1\.1/);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("workspace-desktop.png") });
    await version.selectOption("0.1.0");
    await expect(page.locator(".qv-member")).toHaveCount(1);
    await expect(page).toHaveURL(url => url.searchParams.get("version") === "0.1.0");
    await version.selectOption("0.2.0");
    await page.getByRole("link", { name: "state_measures" }).click();
    await expect(page.getByLabel("Package version")).toHaveValue("0.1.1");
    await expect(page.getByText("Pinned state measures documentation.")).toBeVisible();
    const back = page.getByRole("navigation", { name: "Workspaces containing this release" });
    await back.getByRole("link", { name: "Parser linking 0.2.0" }).click();
    await expect(version).toHaveValue("0.2.0");
    await page.goBack();
    await expect(page.getByLabel("Package version")).toHaveValue("0.1.1");
    await page.goForward();
    await expect(version).toHaveValue("0.2.0");
    await page.getByRole("link", { name: "@bob.example" }).click();
    await expect(page.getByRole("heading", { name: "Workspaces", exact: true })).toBeVisible();
    await page.locator(".qv-workspace-title").click();
    const dark = page.getByTitle("Use dark mode", { exact: true });
    await dark.click();
    await page.setViewportSize({ width: 375, height: 860 });
    await expect(page.locator("body")).toHaveAttribute("data-md-color-scheme", "slate");
    await expect(page.getByRole("heading", { name: "Members" })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
    expect(requests).toHaveLength(1);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("workspace-mobile-dark.png"), fullPage: true });
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ workspace: base.uri, version: "0.1.0" }));
    await expect(version).toHaveValue("0.1.0");
    await expect(page.locator(".qv-member")).toHaveCount(1);
});

test("package owners can grant narrow permission and edit description and tags across releases", async ({ page }) => {
    const owner = fixture(ALICE);
    const member = fixture(BOB);
    const uri = `at://${ALICE}/${METADATA}/grammar`;
    const routeFor = (pack, version) => "https://quivers.dev/packages/?" + new URLSearchParams({ package: pack.uri, version });
    const writes = [];
    const sharedConcept = "https://www.wikidata.org/entity/Q8162";
    const memberMetadata = {
        uri: `at://${BOB}/${METADATA}/grammar`,
        cid: "bob-topic",
        value: { $type: METADATA, package: member.pkg.uri,
            tags: [{ label: "Language study", uri: "https://www.wikidata.org/wiki/Q8162" }] },
    };
    const previousCommit = "d".repeat(40);
    owner.releases[0].value.commit = previousCommit;
    owner.releases[0].value.data = [{
        name: "judgments", source: "layers", location: "data/judgments", blake3: "a".repeat(64),
        uri: `at://${ALICE}/dev.example.dataset/judgments`, revision: "revision1", records: 3,
    }];
    let metadata;
    await page.setViewportSize({ width: 375, height: 820 });
    await page.addInitScript(did => localStorage.setItem("qv-index-account", did), ALICE);
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            if (/\/oauth-[^/]+\.js$/.test(url.pathname)) return route.fulfill({
                contentType: "text/javascript", body: `
                    export async function profileOAuth() {
                        const subject = ${JSON.stringify(ALICE)};
                        const options = JSON.parse(sessionStorage.getItem("descriptionGrant"));
                        const session = {
                            sub: subject,
                            getTokenInfo: async () => ({ scope: options?.scope || "atproto" }),
                            fetchHandler: (path, request) => fetch(path, request),
                        };
                        return { client: { signIn: async (did, grant) => {
                            sessionStorage.setItem("descriptionGrant", JSON.stringify({ did, ...grant }));
                            location.href = "/packages/";
                        } }, restored: { session, state: options?.state } };
                    }`,
            });
            if (url.pathname === "/xrpc/com.atproto.repo.putRecord") {
                const body = route.request().postDataJSON();
                writes.push(body);
                if (body.swapRecord !== (metadata?.cid ?? null))
                    return route.fulfill({ status: 400, json: { error: "InvalidSwap" } });
                metadata = { uri, cid: "metadata" + writes.length, value: body.record };
                return route.fulfill({ json: { uri, cid: metadata.cid } });
            }
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        if (url.hostname === "www.wikidata.org") return route.fulfill({ json: { search: [
            { id: "Q8162", label: "linguistics", description: "scientific study of language" },
        ] } });
        if (url.hostname === "pds.example" && url.searchParams.get("repo") === ALICE &&
            url.searchParams.get("collection") === "dev.quivers.package.version")
            return route.fulfill({ json: { records: owner.releases } });
        if (url.hostname === "raw.githubusercontent.com" && url.pathname.endsWith("/qvr.toml")) {
            const version = url.pathname.includes(previousCommit) ? "0.9.0" : "0.10.0";
            return route.fulfill({ body: `[package]
name="grammar"
version="${version}"`, contentType: "text/plain" });
        }
        if (url.hostname === "raw.githubusercontent.com")
            return route.fulfill({ body: ["# Grammar", "", "A README summary.", "", "```python",
                "from copy import deepcopy", "message = '<script>broken</script>'", "```", "", "```json",
                '{"offline": true}', "```", "", "```sh", "python -m pip install -e '.[checkpoints]'", "```"]
                .join("\n"), contentType: "text/plain" });
        if (url.hostname === "pds.example" && url.searchParams.get("collection") === METADATA) {
            const current = url.searchParams.get("repo") === ALICE ? metadata : memberMetadata;
            return url.pathname.endsWith("/com.atproto.repo.getRecord")
                ? route.fulfill(current ? { json: current } : { status: 400, json: { error: "RecordNotFound" } })
                : route.fulfill({ json: { records: current ? [current] : [] } });
        }
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network", "public.api.bsky.app"].includes(url.hostname)) {
            const data = respond(url.href);
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
        }
        return route.abort();
    });

    await page.goto(routeFor(member.pkg, "0.9.0"));
    await expect(page.locator(".qv-package-head h1")).toHaveText("grammar");
    await expect(page.getByRole("button", { name: "Edit description, tags, and examples", exact: true })).toBeHidden();
    await page.goto(routeFor(owner.pkg, "0.9.0"));
    const edit = page.getByRole("button", { name: "Edit description, tags, and examples", exact: true });
    const input = page.getByRole("textbox", { name: "Short description" });
    const save = page.getByRole("button", { name: "Save changes" });
    await expect(edit).toBeVisible();
    await expect(edit.locator("svg")).toHaveAttribute("aria-hidden", "true");
    await expect(edit).toHaveText("");
    await expect(page.locator('.language-python pre code .k').first()).toHaveText("from");
    await expect(page.locator('.language-python pre code .s')).toHaveText("'<script>broken</script>'");
    await expect(page.locator('.language-json pre code .na')).toHaveText('"offline"');
    await expect(page.locator('.language-bash pre code .s')).toHaveText("'.[checkpoints]'");
    await expect(page.locator('.qv-prose script')).toHaveCount(0);
    await expect(page.getByRole("link", { name: "Edit this page" })).toBeHidden();
    await expect(page.getByRole("link", { name: "View source of this page" })).toBeHidden();
    await page.getByText("Dependencies and source", { exact: true }).click();
    await expect(page.getByRole("heading", { name: "Data dependencies" })).toBeVisible();
    await expect(page.getByText("data/judgments", { exact: true })).toBeVisible();
    await expect(page.getByText("a".repeat(64), { exact: true })).toBeVisible();
    await edit.click();
    await expect(input).toBeFocused();
    await expect(edit).toHaveAttribute("aria-expanded", "true");
    const clearsFocusRing = await input.evaluate(textarea => {
        const style = getComputedStyle(textarea);
        const outline = parseFloat(style.outlineWidth) + parseFloat(style.outlineOffset);
        const help = document.getElementById("qv-description-help");
        return help.getBoundingClientRect().top > textarea.getBoundingClientRect().bottom + outline;
    });
    expect(clearsFocusRing).toBe(true);
    expect(await page.evaluate(() => JSON.parse(sessionStorage.getItem("descriptionGrant")))).toEqual({
        did: ALICE, scope: "atproto repo:" + METADATA + "?action=create&action=update",
        state: new URLSearchParams({ package: owner.pkg.uri, version: "0.9.0" }).toString(),
    });
    await expect(page.getByRole("combobox", { name: "Package version" })).toHaveValue("0.9.0");
    await input.fill("語".repeat(214));
    await expect(save).toBeDisabled();
    await input.fill("Words and derivations.");
    await page.getByRole("button", { name: "Add tag" }).click();
    await page.getByLabel("Tag label").fill("Linguistics");
    await page.getByRole("button", { name: "Find on Wikidata" }).click();
    await page.getByRole("button", { name: /linguistics \(Q8162\)/ }).click();
    await expect(page.getByLabel("Concept link or Wikidata ID (optional)")).toHaveValue("https://www.wikidata.org/entity/Q8162");
    await save.click();
    await expect(page.getByText("Package metadata saved.")).toBeVisible();
    await expect(edit).toBeFocused();
    expect(writes[0]).toEqual({ repo: ALICE, collection: METADATA, rkey: "grammar", swapRecord: null,
        record: { $type: METADATA, package: owner.pkg.uri, description: "Words and derivations.",
            tags: [{ label: "Linguistics", uri: "https://www.wikidata.org/entity/Q8162" }] } });
    const chip = page.getByRole("list", { name: "Package topics" }).getByRole("link", { name: "Linguistics", exact: true });
    await expect(chip).toHaveAttribute("href", "?" + new URLSearchParams({ concept: sharedConcept, label: "Linguistics" }));
    await expect(chip).toHaveCSS("text-decoration-line", "none");
    expect(await chip.evaluate(link => parseFloat(getComputedStyle(link).borderTopLeftRadius))).toBeGreaterThan(10);
    await expect(edit).toHaveAttribute("aria-expanded", "false");
    await chip.press("Enter");
    const topicHeading = page.getByRole("heading", { name: "Linguistics", exact: true });
    await expect(topicHeading).toBeFocused();
    await expect(page.getByRole("link", { name: "View on Wikidata" })).toHaveAttribute("href", sharedConcept);
    await expect(page.locator(".qv-publication")).toHaveCount(2);
    await page.goBack();

    await page.getByRole("combobox", { name: "Package version" }).selectOption("0.10.0");
    await expect(page.getByText("Words and derivations.", { exact: true })).toBeVisible();
    await edit.click();
    await expect(input).toHaveValue("Words and derivations.");
    metadata = { ...metadata, cid: "other-edit", value: { ...metadata.value, tags: [{ label: "Grammar" }], extra: 2 } };
    await input.fill("A shared grammar library.");
    await save.click();
    await expect(page.getByText("The package metadata changed. Reload it before saving.")).toBeVisible();
    await page.getByRole("button", { name: "Reload metadata" }).click();
    await input.fill("A shared grammar library.");
    await save.click();
    await expect(page.getByText("Package metadata saved.")).toBeVisible();
    expect(writes[2]).toMatchObject({ swapRecord: "other-edit", record: { tags: [{ label: "Grammar" }], extra: 2 } });
    await page.getByRole("list", { name: "Package topics" }).getByRole("link", { name: "Grammar", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Grammar", exact: true })).toBeVisible();
    await expect(page.locator(".qv-publication")).toHaveCount(1);
    await page.getByRole("link", { name: "All packages" }).click();
    await expect(page.getByText("A shared grammar library.", { exact: true })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

// The provenance network of the design's worked examples, served from its
// repositories. The index grants one workspace its name, so the packages its
// releases list are official.
async function serveProvenance(page, network, { grant = network.records.recordings.value.workspace, documentation = () => "# Documentation" } = {}) {
    const { ENTRY, INDEX, RELEASE, WORKSPACE_ENTRY } = await import("./catalog.js");
    const { HANDLES } = await import("./fixtures.js");
    const reads = [];
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        const collection = url.searchParams.get("collection");
        if (url.hostname === "plc.directory") {
            const id = url.pathname.slice(1);
            return route.fulfill({ json: { id, alsoKnownAs: HANDLES[id] ? ["at://" + HANDLES[id]] : [], service: [
                { id: "#atproto_pds", type: "AtprotoPersonalDataServer", serviceEndpoint: "https://pds.example" }] } });
        }
        if (url.hostname === "public.api.bsky.app") {
            const did = Object.keys(HANDLES).find(key => HANDLES[key] === url.searchParams.get("handle"));
            return route.fulfill({ json: { did } });
        }
        if (url.hostname === "constellation.microcosm.blue") return route.fulfill({ json: { linking_records: [] } });
        if (url.hostname === "bsky.network") {
            const repos = [...network.repositories].filter(([, rows]) => rows.has(collection)).map(([did]) => ({ did }));
            return route.fulfill({ json: { repos } });
        }
        if (url.hostname === "pds.example") {
            const did = url.searchParams.get("repo");
            if (url.pathname.endsWith("/com.atproto.repo.getRecord")) return route.fulfill({ status: 400, json: { error: "RecordNotFound" } });
            if (did === INDEX && collection === ENTRY) return route.fulfill({ json: { records: [] } });
            if (did === INDEX && collection === WORKSPACE_ENTRY) {
                const name = grant.uri.split("/").at(-1);
                return route.fulfill({ json: { records: [{ uri: `at://${INDEX}/${WORKSPACE_ENTRY}/${name}`,
                    value: { $type: WORKSPACE_ENTRY, name, status: "active", workspace: grant.uri } }] } });
            }
            reads.push(did + " " + collection);
            return route.fulfill({ json: { records: network.list(did, collection) } });
        }
        if (url.hostname === "raw.githubusercontent.com") {
            // The manifest at a release's commit and directory names that release.
            if (url.pathname.endsWith("/qvr.toml")) {
                const release = [...network.repositories.values()].flatMap(rows => rows.get(RELEASE) ?? []).find(({ value }) =>
                    url.pathname === new URL(value.git).pathname + "/" + value.commit + "/" + (value.subdir ? value.subdir + "/" : "") + "qvr.toml");
                if (!release) return route.fulfill({ status: 404 });
                return route.fulfill({ body: `[package]\nname="${release.value.name}"\nversion="${release.value.version}"`, contentType: "text/plain" });
            }
            return route.fulfill({ body: documentation(url), contentType: "text/plain" });
        }
        return route.abort();
    });
    return reads;
}

test("package documentation renders Mermaid fences as images and retains invalid source", async ({ page }, testInfo) => {
    const { provenanceNetwork } = await import("./fixtures.js");
    const network = provenanceNetwork();
    const documentation = [
        "# Timecourse",
        "",
        "```mermaid",
        "flowchart TD",
        "accTitle: Timed predictor",
        'report["Prefix report: occurrence, availability, value"] --> mark["Mark"]',
        "```",
        "",
        "```mermaid",
        "sequenceDiagram",
        "    Speaker->>Listener: Report",
        "```",
        "",
        "```mermaid",
        "not a diagram",
        "```",
    ].join("\n");
    await page.setViewportSize({ width: 320, height: 820 });
    await serveProvenance(page, network, { documentation: () => documentation });
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: network.records.newPackage.uri }));

    const prose = page.locator(".qv-prose");
    await expect(prose.locator(".qv-package-diagram img")).toHaveCount(2);
    const graph = prose.getByRole("img", { name: "Timed predictor" });
    await expect(graph).toBeVisible();
    const light = await graph.getAttribute("src");
    expect(decodeURIComponent(light)).toContain("Prefix report");
    await expect(prose.locator("[data-qv-mermaid] pre")).toHaveText("not a diagram");
    await expect(prose.locator("svg")).toHaveCount(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
    await page.getByTitle("Use dark mode", { exact: true }).click();
    await expect(graph).not.toHaveAttribute("src", light);
    if (process.env.QVR_SCREENSHOTS) {
        await graph.screenshot({ path: testInfo.outputPath("package-mermaid-dark.png") });
    }

    await page.getByRole("link", { name: "timecourse.alignment", exact: true }).click();
    await expect(page).toHaveURL(url => url.searchParams.has("module"));
    await expect(prose.getByRole("img", { name: "Timed predictor" })).toBeVisible();
});

test("a moved package is one lineage, and the provenance tab draws its succession and derivations", async ({ page }, testInfo) => {
    const { provenanceNetwork, OLD_COMMIT } = await import("./fixtures.js");
    const { INDEX, METADATA } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { newPackage, oldPackage, succession, derivation } = network.records;
    derivation.value.dropped[0].supersededBy = [structuredClone(derivation.value.pairs[5].target)];
    network.put(INDEX, METADATA, { uri: `at://${INDEX}/${METADATA}/recordings.timecourse`, cid: "metadata",
        value: { $type: METADATA, package: newPackage.uri, description: "Time-course representations.",
            source: "https://github.com/example/recordings" } });
    await page.setViewportSize({ width: 1280, height: 900 });
    await serveProvenance(page, network);
    await page.goto("https://quivers.dev/packages/");
    const rows = page.locator(".qv-publication");
    const search = page.getByRole("searchbox", { name: "Find a package" });
    await search.fill("timecourse");
    // One row per lineage: the head, official through its workspace's grant.
    await expect(rows).toHaveCount(1);
    await expect(rows.first()).not.toContainText("aaronstevenwhite.io");
    await expect(rows.first()).toContainText("Official");
    // A search for the predecessor's publisher finds the lineage.
    await search.fill("aaronstevenwhite.io");
    await expect(rows.filter({ hasText: "timecourse" })).toHaveCount(1);
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: newPackage.uri }));
    const heading = page.getByRole("heading", { name: "recordings/timecourse", exact: true });
    await expect(heading).toBeVisible();
    const release = page.locator(".qv-release");
    const history = release.locator(".qv-history");
    const move = history.locator('[data-kind="succession"]');
    await expect(history).toBeHidden();
    await expect(page.locator(".qv-package-head")).not.toContainText("aaronstevenwhite.io");
    await release.locator(":scope > summary").click();
    await expect(history.getByRole("heading", { name: "Publication history" })).toBeVisible();
    await expect(move.locator("dd").nth(0)).toContainText("aaronstevenwhite.io");
    await expect(move.locator("dd").nth(1)).toContainText("quivers.dev");
    await move.getByText("Evidence", { exact: true }).click();
    await expect(move.getByText("Endorsed by", { exact: true })).toBeVisible();
    await expect(history.getByRole("link", { name: "View provenance graph" })).toHaveAttribute("href", /view=provenance/);
    await expect(release.getByText("Developed in", { exact: false })).toContainText("github.com/example/recordings");
    const versions = page.getByLabel("Package version");
    await expect(versions.locator("option")).toHaveText(["0.1.0"]);
    // The orphan published by the predecessor after the move is not a version here.
    await expect(versions.locator("option", { hasText: "0.2.0" })).toHaveCount(0);
    await expect(page.locator(".qv-install code")).toHaveText("qvr add recordings/timecourse@0.1.0");
    await expect(release).toContainText(OLD_COMMIT);
    await expect(release.locator("dt", { hasText: /^Published$/ }).locator("xpath=following-sibling::dd[1]/time"))
        .toHaveAttribute("datetime", "2026-12-15T09:15:00.000Z");
    const republication = release.locator(".qv-republication");
    await expect(republication).toContainText("@quivers.dev");
    await expect(republication.locator("time")).toHaveText("2026-12-16 14:10:30 UTC");
    await expect(republication.locator("time")).toHaveAttribute("datetime", "2026-12-16T14:10:30.000Z");

    await page.getByRole("navigation", { name: "Package views" }).getByRole("link", { name: "Provenance" }).click();
    await expect(page).toHaveURL(url => url.searchParams.get("view") === "provenance");
    const plot = page.locator(".qv-network-plot");
    const edge = (claim, kind) => plot.locator(`path[data-claim="${claim}"][data-kind="${kind}"]:not(.qv-edge-hit):not(.qv-edge-gap)`);
    await expect(edge(succession.uri, "succession")).toHaveAttribute("data-state", "established");
    await expect(edge(succession.uri, "succession")).not.toHaveAttribute("marker-end", /./);
    const same = plot.locator(`.qv-network-node[data-direction="same-package"]`);
    await expect(same).toHaveCount(1);
    const description = page.locator("#" + await same.getAttribute("aria-describedby"));
    await expect(description).toContainText("Same package as recordings/timecourse 0.1.0 by @quivers.dev.");
    await expect(description).toContainText("Endorsed by aaronstevenwhite.io.");
    await plot.locator(`path.qv-edge-hit[data-claim="${succession.uri}"]`).dispatchEvent("click");
    const inspector = page.getByRole("dialog", { name: "Claim details" });
    await expect(inspector).toBeVisible();
    await expect(inspector.locator(".qv-claim-endpoint")).toHaveText([
        "parser_linking/timecourse 0.1.0 @aaronstevenwhite.io", "recordings/timecourse 0.1.0 @quivers.dev",
    ]);
    await expect(inspector.locator(".qv-claim-heading")).toContainText("Same package");
    await expect(inspector).toContainText("established");
    await expect(inspector).toContainText("Endorsement by aaronstevenwhite.io");
    await expect(inspector).toContainText("0.1.0 · republished by quivers.dev with the same content");
    await inspector.getByRole("button", { name: "Close" }).click();
    await expect(plot.locator(".qv-center")).toBeFocused();

    // The derivation is drawn from the release of response_models.
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: oldPackage.uri.replace("timecourse", "response_models"),
        version: "0.1.0", view: "provenance" }));
    const into = edge(derivation.uri, "derivation");
    await expect(into).toHaveCount(5);
    for (const path of await into.all()) {
        await expect(path).toHaveAttribute("data-state", "established");
        await expect(path).toHaveAttribute("marker-end", /./);
    }
    const intoNodes = plot.locator(`.qv-network-node[data-direction="derived-into"]`);
    await expect(intoNodes).toHaveCount(5);
    const eeg = intoNodes.filter({ hasText: "eeg" });
    await expect(page.locator("#" + await eeg.getAttribute("aria-describedby"))).toHaveText(
        /Derived from parser_linking\/response_models 0\.1\.0\. State established\. Components 1 adapted, 1 dropped\./);
    const fmriNode = intoNodes.filter({ hasText: "fmri" });
    await expect(page.locator("#" + await fmriNode.getAttribute("aria-describedby"))).toContainText("Components 2 same.");
    const eegKey = await eeg.getAttribute("data-key");
    await plot.locator(`path.qv-edge-hit[data-claim="${derivation.uri}"][data-to="${eegKey.split("|")[0]}"]`).dispatchEvent("click");
    await expect(inspector).toContainText("Coverage");
    await expect(inspector).toContainText("response_models 0.1.0: 6 of 6 exports accounted for (complete)");
    const table = inspector.locator(".qv-components table");
    await expect(table.locator("caption")).toHaveText(["eeg.forward"]);
    await expect(table.locator("tbody tr")).toHaveText([/response_models\.electromagnetic\.predict\s*eeg\.forward\.predict\s*adapted · major/]);
    await expect(inspector.locator(".qv-drops")).toContainText("response_models.electromagnetic.Modality");
    await expect(inspector.locator(".qv-drops")).toContainText("Superseded by eeg.forward.predict");
    await expect(inspector.getByRole("link", { name: "Open as module graph" })).toHaveAttribute("href", /view=modules/);
    await page.keyboard.press("Escape");
    await expect(inspector).toBeHidden();
    // The list fallback carries every edge and opens the same details.
    const list = page.locator(".qv-network-list");
    await list.locator("summary").click();
    await expect(list.locator('li[data-kind="derivation"][data-state="established"]')).toHaveCount(5);
    await list.locator("li", { hasText: "fmri" }).getByRole("button", { name: "Claim details" }).click();
    await expect(inspector).toContainText("2 same");
    await expect(inspector.locator(".qv-components caption")).toHaveText(["fmri.balloon", "fmri.hrf"]);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("provenance-desktop.png") });
});

test("claim details preserve the connection list and distinguish attestation from verification", async ({ page }, testInfo) => {
    const { provenanceNetwork, attestation, MOVER } = await import("./fixtures.js");
    const { ATTESTATION, ENDORSEMENT, INDEX } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { newPackage, succession } = network.records;
    const records = network.repositories.get(MOVER);
    records.set(ENDORSEMENT, records.get(ENDORSEMENT).filter(row => row.value.subject.uri !== succession.uri));
    const evidence = attestation(42, succession, "attests", { standsFor: [MOVER], checks: ["records", "content"] });
    network.put(INDEX, ATTESTATION, evidence);
    await serveProvenance(page, network);
    await page.setViewportSize({ width: 1280, height: 860 });
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: newPackage.uri, view: "provenance" }));
    await expect(page.locator('.qv-network-node[data-direction="same-package"]')).toHaveCount(1);
    await page.getByTitle("Use dark mode", { exact: true }).click();
    const list = page.locator(".qv-network-list");
    await list.locator("summary").click();
    const row = list.locator('li[data-kind="succession"]');
    const open = row.getByRole("button", { name: "Claim details for parser_linking/timecourse 0.1.0" });
    await expect(row.locator("dt")).toHaveText(["Publisher", "Attested by", "Attested for", "Verified by"]);
    await expect(row.locator("dd")).toHaveText(["@aaronstevenwhite.io", "quivers.dev", "aaronstevenwhite.io", "quivers.dev"]);
    await expect(row.getByRole("link")).toHaveText("parser_linking/timecourse 0.1.0");
    await expect(row.locator("small")).toHaveCount(0);
    await expect(open).toHaveAttribute("aria-haspopup", "dialog");
    await open.scrollIntoViewIfNeeded();
    const dialog = page.getByRole("dialog", { name: "Claim details" });
    const close = dialog.getByRole("button", { name: "Close" });
    for (const width of [1280, 375]) {
        await page.setViewportSize({ width, height: 800 });
        await list.scrollIntoViewIfNeeded();
        if (process.env.QVR_SCREENSHOTS) await list.screenshot({ path: testInfo.outputPath("claim-list-" + width + ".png") });
        await open.focus();
        const top = await page.evaluate(() => window.scrollY);
        await open.press("Enter");
        await expect(close).toBeFocused();
        await expect(dialog).toBeInViewport();
        await expect(dialog.locator(".qv-evidence")).toBeHidden();
        await expect(dialog.locator("dt")).toHaveText(["Predecessor", "Successor", "Claimed by", "Attested by",
            "Attested for", "Verified by", "Note"]);
        await dialog.getByText("Record identifiers and dates").click();
        await expect(dialog.locator(".qv-evidence code")).toHaveText([succession.uri, evidence.uri]);
        await expect(dialog.locator(".qv-evidence time")).toHaveText(["2026-12-16", "2026-12-17"]);
        expect(await dialog.evaluate(node => node.scrollWidth <= node.clientWidth)).toBe(true);
        expect(await dialog.locator("dd").evaluateAll(values => new Set(values.map(value =>
            Math.round(value.getBoundingClientRect().left))).size)).toBe(1);
        if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("claim-dialog-" + width + ".png") });
        await page.keyboard.press("Escape");
        await expect(dialog).toBeHidden();
        await expect(open).toBeFocused();
        expect(await page.evaluate(() => window.scrollY)).toBe(top);
        await open.click();
        await expect(dialog.locator(".qv-evidence")).toBeHidden();
        await page.mouse.click(3, 3);
        await expect(dialog).toBeHidden();
        await expect(open).toBeFocused();
    }
});

test("a predecessor points to its head, keeps its orphans apart, and a lineage reads each version from its own repository", async ({ page }) => {
    const { provenanceNetwork, MOVER, OLD_COMMIT, OLD_GIT } = await import("./fixtures.js");
    const { RELEASE } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { oldPackage, newPackage, succession } = network.records;
    // An older version at the root of a repository of its own, carried by the move.
    const firstGit = "https://github.com/example/timecourse", firstCommit = "e".repeat(40);
    const first = network.put(MOVER, RELEASE, { uri: `at://${MOVER}/${RELEASE}/parser_linking.timecourse:0.0.9`, cid: "release-timecourse-0.0.9",
        value: { ...structuredClone(network.records.oldTimecourse.value), version: "0.0.9", git: firstGit, commit: firstCommit, subdir: undefined } });
    succession.value.carried.push({ release: network.strong(first) });
    await page.setViewportSize({ width: 1280, height: 900 });
    await serveProvenance(page, network, { documentation: url => "# Readme\n\nRead from " + url.pathname });

    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: oldPackage.uri }));
    const release = page.locator(".qv-release");
    await release.locator(":scope > summary").click();
    const currentPublication = release.getByRole("link", { name: "Open current publication by quivers.dev" });
    await expect(currentPublication).toHaveAttribute("href",
        "?" + new URLSearchParams({ package: newPackage.uri, version: "0.1.0" }));
    // A locked build may still use these versions, but a new one installs the head.
    await expect(page.locator(".qv-install code")).toHaveText("qvr add recordings/timecourse@0.1.0");
    const orphans = page.locator(".qv-orphans");
    await expect(orphans.getByRole("heading", { name: "Published here after the move" })).toBeVisible();
    await expect(orphans.getByRole("link")).toHaveText(["parser_linking/timecourse 0.2.0"]);

    await currentPublication.click();
    const versions = page.getByLabel("Package version");
    await expect(versions.locator("option")).toHaveText(["0.1.0", "0.0.9"]);
    // The release details stay closed; their links are read in place.
    const repository = page.locator(".qv-release-links a", { hasText: "Source repository" });
    const prose = page.locator(".qv-prose");
    // Each version names its own repository, commit and directory.
    await expect(repository).toHaveAttribute("href", OLD_GIT);
    await expect(prose).toContainText("Read from /example/parser-linking/" + OLD_COMMIT + "/packages/timecourse/");
    await versions.selectOption("0.0.9");
    await expect(page).toHaveURL(url => url.searchParams.get("version") === "0.0.9");
    await expect(repository).toHaveAttribute("href", firstGit);
    await expect(prose).toContainText("Read from /example/timecourse/" + firstCommit + "/");
    await expect(prose).not.toContainText("packages/timecourse");
    await expect(page.locator(".qv-release")).toContainText("Published by");
    await versions.selectOption("0.1.0");
    await expect(repository).toHaveAttribute("href", OLD_GIT);
    await expect(prose).toContainText("Read from /example/parser-linking/" + OLD_COMMIT + "/packages/timecourse/");
});

test("a succession its predecessor has not endorsed is only noted", async ({ page }) => {
    const { provenanceNetwork, MOVER } = await import("./fixtures.js");
    const { ENDORSEMENT } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { oldPackage, newPackage, succession } = network.records;
    const rows = network.repositories.get(MOVER);
    rows.set(ENDORSEMENT, rows.get(ENDORSEMENT).filter(record => record.value.subject.uri !== succession.uri));
    await page.setViewportSize({ width: 1280, height: 900 });
    await serveProvenance(page, network);
    await page.goto("https://quivers.dev/packages/");
    await page.getByRole("searchbox", { name: "Find a package" }).fill("timecourse");
    await expect(page.locator(".qv-publication")).toHaveCount(2);
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: oldPackage.uri }));
    const disclosure = page.locator(".qv-release");
    await disclosure.locator(":scope > summary").click();
    const claim = disclosure.locator('[data-kind="succession"]');
    await expect(claim).toHaveAttribute("data-state", "claimed");
    await expect(claim.locator("dd").nth(1)).toContainText("quivers.dev");
    await expect(disclosure.getByRole("link", { name: /Open current publication/ })).toHaveCount(0);
    await expect(page.getByLabel("Package version").locator("option")).toHaveText(["0.2.0", "0.1.0"]);
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: newPackage.uri, view: "provenance" }));
    const path = page.locator(`.qv-network-plot path[data-claim="${succession.uri}"][data-kind="succession"]:not(.qv-edge-hit)`);
    await expect(path).toHaveAttribute("data-state", "claimed");
    await expect(path).toHaveCSS("stroke-dasharray", /\d/);
});

test("a workspace page shows where the workspace came from and draws it as a graph", async ({ page }, testInfo) => {
    const { provenanceNetwork, attestation } = await import("./fixtures.js");
    const { INDEX, ATTESTATION } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { recordings, parserLinking, grammarWorkspace, factored, succession, newPackage } = network.records;
    // The index checked that the history continues across the lineage edges.
    for (const [n, subject] of [[30, factored], [31, succession]])
        network.put(INDEX, ATTESTATION, attestation(n, subject, "attests", { standsFor: [], checks: ["records", "content", "continuity"] }));
    await page.setViewportSize({ width: 1280, height: 900 });
    await serveProvenance(page, network);
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ workspace: recordings.value.workspace.uri, version: "0.1.0" }));
    const disclosure = page.locator(".qv-workspace .qv-release");
    const section = disclosure.locator(".qv-history");
    await expect(section).toBeHidden();
    await disclosure.locator(":scope > summary").click();
    await expect(section.getByRole("heading", { name: "Publication history" })).toBeVisible();
    const claim = section.locator('[data-kind="factored"]');
    await expect(claim.getByRole("heading", { name: "Workspace split" })).toBeVisible();
    await expect(claim.locator("dd").nth(0)).toContainText("parser_linking");
    await expect(claim.locator("dd").nth(1)).toContainText("recordings");
    await claim.getByText("Member history", { exact: true }).click();
    await expect(claim.locator(".qv-member-map li")).toHaveText([
        /^parser_linking\/timecourse 0\.1\.0 → recordings\/timecourse 0\.1\.0 \(same package · history continues\)$/,
        /^parser_linking\/response_models 0\.1\.0 → recordings\/eeg 0\.1\.0, recordings\/meg 0\.1\.0, recordings\/fmri 0\.1\.0, recordings\/reading 0\.1\.0, recordings\/response_core 0\.1\.0 \(derivation\)$/,
    ]);
    await page.locator(".qv-workspace-graph summary").click();
    const source = page.locator('.qv-network-node[data-kind="workspace"][data-direction="derived-from"]');
    await expect(source).toContainText("parser_linking");
    await page.getByRole("checkbox", { name: "Members" }).check();
    await expect(page.locator('.qv-network-node[data-direction="members"]')).toHaveCount(6);
    await expect(page.locator('.qv-network-plot path[data-kind="factored"]:not(.qv-edge-hit)')).toHaveAttribute("data-state", "established");
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("workspace-provenance.png"), fullPage: true });
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: newPackage.uri }));
    await page.locator(".qv-release > summary").click();
    const move = page.locator('.qv-history-entry[data-kind="succession"]');
    await expect(move.getByText("History continues", { exact: true })).toBeVisible();
    await move.getByText("Evidence", { exact: true }).click();
    await expect(move.getByText("Verified by", { exact: true })).toBeVisible();

    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ workspace: parserLinking.value.workspace.uri, version: "0.1.0" }));
    await disclosure.locator(":scope > summary").click();
    await expect(disclosure.locator('[data-kind="factored"] dd').nth(1).getByRole("link")).toHaveText("recordings");
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ workspace: grammarWorkspace.value.workspace.uri, version: "0.1.0" }));
    await disclosure.locator(":scope > summary").click();
    await expect(disclosure.locator('[data-kind="gathered"] dd').first().getByRole("link")).toHaveText([
        "grammar", "categorial", "ccg", "mg", "tlg",
    ]);
});

test("the current publication lists each move in a multi-hop package lineage", async ({ page }, testInfo) => {
    const { provenanceNetwork, NEW_GIT, NEW_COMMIT } = await import("./fixtures.js");
    const { ENDORSEMENT, INDEX, SUCCESSION } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { newPackage, newTimecourse } = network.records;
    const nextPublisher = "did:plc:abcdefghijklmnopqrstuvwx";
    const newest = network.publish(nextPublisher, "timecourse", "0.1.0",
        { git: NEW_GIT, commit: NEW_COMMIT, subdir: newTimecourse.value.subdir,
            modules: newTimecourse.value.modules.map(module => module.path) });
    const move = network.put(nextPublisher, SUCCESSION, {
        uri: "at://" + nextPublisher + "/" + SUCCESSION + "/2222222222244", cid: "claim-second-move",
        value: { $type: SUCCESSION, predecessor: network.strong(newPackage), successor: newest.value.package,
            carried: [{ release: network.strong(newTimecourse), republished: network.strong(newest) }],
            createdAt: "2026-12-17T00:00:00Z" },
    });
    network.put(INDEX, ENDORSEMENT, {
        uri: "at://" + INDEX + "/" + ENDORSEMENT + "/2222222222245", cid: "endorse-second-move",
        value: { $type: ENDORSEMENT, subject: network.strong(move), createdAt: "2026-12-17T00:00:00Z" },
    });
    await serveProvenance(page, network);
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: newest.value.package.uri }));
    const disclosure = page.locator(".qv-release");
    await disclosure.locator(":scope > summary").press("Enter");
    const moves = disclosure.locator('[data-kind="succession"]');
    await expect(moves).toHaveCount(2);
    await expect(moves.nth(0).locator("dd").nth(0)).toContainText("aaronstevenwhite.io");
    await expect(moves.nth(0).locator("dd").nth(1)).toContainText("quivers.dev");
    await expect(moves.nth(1).locator("dd").nth(0)).toContainText("quivers.dev");
    await expect(moves.nth(1).locator("dd").nth(1)).toContainText(nextPublisher);
    if (process.env.QVR_SCREENSHOTS) {
        await disclosure.screenshot({ path: testInfo.outputPath("publication-history.png"), animations: "disabled" });
    }
});

test("workspace history connects a split to a merge without flattening its sources", async ({ page }) => {
    const { provenanceNetwork, NEW_GIT, NEW_COMMIT } = await import("./fixtures.js");
    const { INDEX, SUCCESSION, WORKSPACE_DERIVATION } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { recordings, grammarWorkspace, newTimecourse, targetReleases, grammarMembers } = network.records;
    const members = [newTimecourse, ...targetReleases, ...grammarMembers].map((release, i) => {
        const moved = network.publish(INDEX, "combined/" + release.value.name, release.value.version,
            { git: NEW_GIT, commit: NEW_COMMIT, subdir: release.value.subdir, modules: release.value.modules.map(module => module.path) });
        moved.value.dependencies = release.value.dependencies;
        network.put(INDEX, SUCCESSION, {
            uri: "at://" + INDEX + "/" + SUCCESSION + "/22222222223" + "234567abcdef"[i] + "2", cid: "claim-combined-" + release.value.name,
            value: { $type: SUCCESSION, predecessor: release.value.package, successor: moved.value.package,
                carried: [{ release: network.strong(release), republished: network.strong(moved) }], createdAt: "2026-12-17T00:00:00Z" },
        });
        return moved;
    });
    const combined = network.workspace(INDEX, "combined", "0.1.0", members, { git: NEW_GIT, commit: NEW_COMMIT });
    network.put(INDEX, WORKSPACE_DERIVATION, {
        uri: "at://" + INDEX + "/" + WORKSPACE_DERIVATION + "/2222222222243", cid: "claim-merged",
        value: { $type: WORKSPACE_DERIVATION, kind: "merged", target: network.strong(combined),
            sources: [recordings, grammarWorkspace].map(network.strong), createdAt: "2026-12-17T00:00:00Z" },
    });
    await page.setViewportSize({ width: 320, height: 820 });
    await serveProvenance(page, network);
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ workspace: combined.value.workspace.uri, version: "0.1.0" }));
    const history = page.locator(".qv-history");
    await expect(history).toBeHidden();
    await page.locator(".qv-workspace .qv-release > summary").press("Enter");
    await expect(history.getByRole("heading", { level: 4, name: /^Workspace/ })).toHaveText([
        "Workspace split", "Workspace gathering", "Workspace merge",
    ]);
    const merge = history.locator('[data-kind="merged"]');
    await expect(merge).toHaveAttribute("data-state", "established");
    await expect(merge.locator("dd").first().getByRole("link")).toHaveText(["recordings", "grammars"]);
    await expect(merge.locator("dd").nth(1).getByRole("link")).toHaveText("combined");
    await expect(history.locator('[data-kind="factored"] dd').first().getByRole("link")).toHaveText("parser_linking");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
});

test("a community install command falls back to the DID if the advertised handle fails verification", async ({ page }) => {
    const { provenanceNetwork, MOVER } = await import("./fixtures.js");
    const { INDEX } = await import("./catalog.js");
    const network = provenanceNetwork();
    await serveProvenance(page, network, { grant: network.records.grammarWorkspace.value.workspace });
    const lookup = url => url.hostname === "public.api.bsky.app" && url.searchParams.get("handle") === "quivers.dev";
    await page.route(lookup, route => route.fulfill({ json: { did: MOVER } }));
    const checked = page.waitForResponse(response => lookup(new URL(response.url())));
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: network.records.newPackage.uri }));
    await checked;
    await expect(page.locator(".qv-install code")).toHaveText("qvr add @" + INDEX + "/recordings/timecourse@0.1.0");
});

test("the catalog graph, the module graph, and withdrawn claims draw provenance on request", async ({ page }) => {
    const { provenanceNetwork, attestation } = await import("./fixtures.js");
    const { INDEX, ATTESTATION } = await import("./catalog.js");
    const network = provenanceNetwork();
    const { responseModels, targetReleases, derivation } = network.records;
    await page.setViewportSize({ width: 1280, height: 900 });
    await serveProvenance(page, network);
    // The provenance directions of the catalog graph start unchecked.
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ view: "graph", node: responseModels.value.package.uri, version: "0.1.0" }));
    const into = page.getByRole("checkbox", { name: "Derived into" });
    await expect(into).not.toBeChecked();
    await expect(page.getByRole("checkbox", { name: "Derived from" })).not.toBeChecked();
    await expect(page.getByRole("checkbox", { name: "Same package" })).not.toBeChecked();
    const derived = page.locator('.qv-network-node[data-direction="derived-into"]');
    await expect(derived).toHaveCount(0);
    await into.check();
    await expect(derived).toHaveCount(5);
    await expect(page.locator(`.qv-network-plot path[data-claim="${derivation.uri}"][data-kind="derivation"]:not(.qv-edge-hit)`)).toHaveCount(5);

    // A target module shows the modules its symbols came from.
    const eeg = targetReleases[0];
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: eeg.value.package.uri, version: "0.1.0",
        module: "eeg.forward", view: "modules" }));
    const sources = page.getByRole("checkbox", { name: "Show sources" });
    await expect(sources).not.toBeChecked();
    await sources.check();
    const source = page.locator('.qv-network-node[data-kind="source-module"]');
    await expect(source).toHaveCount(1);
    await expect(source).toContainText("response_models.electromagnetic");
    await expect(source).toHaveAttribute("href", /module=response_models\.electromagnetic/);

    // A claim the index disputes leaves the default view.
    network.put(INDEX, ATTESTATION, attestation(9, derivation, "disputes", { reason: "Not the same content." }));
    await page.goto("https://quivers.dev/packages/?" + new URLSearchParams({ package: responseModels.value.package.uri,
        version: "0.1.0", view: "provenance" }));
    const withdrawn = page.getByRole("checkbox", { name: "Show withdrawn" });
    await expect(withdrawn).not.toBeChecked();
    const paths = page.locator(`.qv-network-plot path[data-claim="${derivation.uri}"]:not(.qv-edge-hit)`);
    await expect(paths).toHaveCount(0);
    await withdrawn.check();
    await expect(paths).toHaveCount(5);
    for (const path of await paths.all()) await expect(path).toHaveAttribute("data-state", "disputed");
    await page.locator(`.qv-network-plot path.qv-edge-hit[data-claim="${derivation.uri}"]`).first().dispatchEvent("click");
    const dialog = page.getByRole("dialog", { name: "Claim details" });
    await expect(dialog.locator("dt", { hasText: "Disputed by" })).toBeVisible();
    await dialog.getByText("Record identifiers and dates").click();
    await expect(dialog.getByText("Dispute by quivers.dev")).toBeVisible();
    await expect(dialog.getByText("Not the same content.")).toBeVisible();
});

test("examples and descriptions come from qvr.toml, else from the metadata record, else from the release's files", async ({ page }, testInfo) => {
    const owner = fixture(ALICE);
    const uri = `at://${ALICE}/${METADATA}/grammar`;
    const listed = "d".repeat(40);
    owner.releases[0].value.commit = listed;
    const longModule = "grammar.rules.agreement_with_the_head_of_a_complex_noun_phrase";
    for (const release of owner.releases) release.value.modules.push({ path: longModule });
    const pages = {
        movement: "---\ntitle: Movement\ndescription: How a moved phrase leaves a trace.\n---\n\nWh-movement leaves a trace.",
        agreement: "# Agreement in features\n\nSubjects agree with verbs.",
        charts: "---\ntitle: Charts\n---\n\n# Charts\n\nA chart parser for the grammar.",
    };
    const writes = [];
    const listings = [];
    let metadata = { uri, cid: "metadata0", value: { $type: METADATA, package: owner.pkg.uri,
        description: "Recorded description.", tags: [{ label: "Grammar" }], extra: { kept: 1 } } };
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.addInitScript(did => localStorage.setItem("qv-index-account", did), ALICE);
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            if (/\/oauth-[^/]+\.js$/.test(url.pathname)) return route.fulfill({
                contentType: "text/javascript", body: `
                    export async function profileOAuth() {
                        const session = { sub: ${JSON.stringify(ALICE)},
                            getTokenInfo: async () => ({ scope: "atproto repo:${METADATA}?action=create&action=update" }),
                            fetchHandler: (path, request) => fetch(path, request) };
                        return { client: { signIn: async () => {} }, restored: { session } };
                    }`,
            });
            if (url.pathname === "/xrpc/com.atproto.repo.putRecord") {
                const body = route.request().postDataJSON();
                writes.push(body);
                if (body.swapRecord !== metadata.cid) return route.fulfill({ status: 400, json: { error: "InvalidSwap" } });
                metadata = { uri, cid: "metadata" + writes.length, value: body.record };
                return route.fulfill({ json: { uri, cid: metadata.cid } });
            }
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        if (url.hostname === "pds.example" && url.searchParams.get("collection") === "dev.quivers.package.version")
            return route.fulfill({ json: { records: owner.releases } });
        if (url.hostname === "pds.example" && url.searchParams.get("collection") === METADATA)
            return url.pathname.endsWith("/com.atproto.repo.getRecord") ? route.fulfill({ json: metadata })
                : route.fulfill({ json: { records: [metadata] } });
        if (url.hostname === "api.github.com" && url.pathname.startsWith("/repos/quivers-dev/grammar/contents/")) {
            listings.push(url.pathname + url.search);
            return route.fulfill({ json: Object.keys(pages).map(name => ({ name: name + ".qvr.md", type: "file" })) });
        }
        if (url.hostname === "raw.githubusercontent.com") {
            const fromManifest = url.pathname.includes(SHA);
            if (url.pathname.endsWith("/qvr.toml")) return route.fulfill({ contentType: "text/plain", body: fromManifest ?
                '[package]\nname = "grammar"\nversion = "0.10.0"\ndescription = "Grammar from the manifest."\n' +
                'examples = ["movement", "agreement"]\nquivers = ">=0.91"\n' :
                '[package]\nname = "grammar"\nversion = "0.9.0"\n' });
            const example = /\/grammar\/examples\/(\w+)\.qvr(?:\.md)?$/.exec(url.pathname)?.[1];
            if (example) return pages[example] ? route.fulfill({ body: pages[example], contentType: "text/plain" }) : route.fulfill({ status: 404 });
            if (url.pathname.endsWith("/grammar/rules.qvr.md")) return route.fulfill({ contentType: "text/plain",
                body: "---\ntitle: Rules for agreement\ndescription: How number and person constrain agreement.\n---\n\n## Cases\n\nWe start with nominatives." });
            return route.fulfill({ body: "# Grammar\n\nA README summary that the record and manifest outrank.", contentType: "text/plain" });
        }
        if (["plc.directory", "bob.example", "pds.example", "constellation.microcosm.blue", "bsky.network", "public.api.bsky.app"].includes(url.hostname)) {
            const data = respond(url.href);
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
        }
        return route.abort();
    });
    const routeFor = version => "https://quivers.dev/packages/?" + new URLSearchParams({ package: owner.pkg.uri, version });
    const examples = page.getByRole("navigation", { name: "Examples" });
    const disclosure = examples.locator("summary");
    const modules = page.getByRole("navigation", { name: "Published modules" });
    const titles = examples.locator(".qv-example-title");
    const movement = "How a moved phrase leaves a trace.";
    const positions = list => list.locator("li").evaluateAll(rows => rows.map(row => {
        const { top, left } = row.getBoundingClientRect();
        return { top, left };
    }));
    const summary = page.locator(".qv-package-summary");
    const edit = page.getByRole("button", { name: "Edit description, tags, and examples" });
    const description = page.getByRole("textbox", { name: "Short description" });
    const editor = page.getByRole("group", { name: "Examples" });

    // Neither source orders the examples: readers see the files by name.
    await page.goto(routeFor("0.9.0"));
    await expect(summary).toHaveText("Recorded description.");
    await expect(titles).toHaveText(["Agreement in features", "Charts", "Movement"]);
    await expect(disclosure).toHaveText("Examples");
    await expect(titles.first()).toBeHidden();
    await expect(modules.getByRole("link")).toHaveText(["Readme", "Changelog", "grammar", "grammar.rules", longModule]);
    await expect(modules.locator(".qv-page-description")).toHaveText(["How number and person constrain agreement."]);
    await expect(modules).toHaveCSS("border-bottom-width", "1px");
    await expect(examples.locator("details")).toHaveCSS("border-top-width", "0px");
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("collapsed.png"), fullPage: true, animations: "disabled" });
    await disclosure.press("Enter");
    await expect(titles.first()).toBeVisible();
    await expect(examples.locator(".qv-page-description")).toHaveText([movement]);
    for (const list of [modules, examples]) {
        const [one, two, three] = await positions(list);
        expect(two.top).toBe(one.top);
        expect(two.left).toBeGreaterThan(one.left);
        expect(three.left).toBe(one.left);
        expect(three.top).toBeGreaterThan(one.top);
    }
    await disclosure.press("Space");
    await expect(titles.first()).toBeHidden();
    expect(listings).toEqual(["/repos/quivers-dev/grammar/contents/grammar/examples?ref=" + listed]);
    await expect(titles.last()).toHaveAttribute("href", "?" + new URLSearchParams({ package: owner.pkg.uri, version: "0.9.0", module: "examples/movement.qvr.md" }));

    // The publisher orders them from the keyboard; the other fields are kept.
    await edit.click();
    await expect(description).toHaveValue("Recorded description.");
    await expect(description).not.toHaveAttribute("readonly");
    const choice = page.getByLabel("Add an example");
    for (const name of ["movement", "charts", "agreement"]) {
        await choice.selectOption(name);
        await page.getByRole("button", { name: "Add example" }).press("Enter");
    }
    await expect(page.getByLabel("Add an example")).toHaveCount(0);
    const rows = editor.locator(".qv-example-row code");
    await expect(rows).toHaveText(["movement", "charts", "agreement"]);
    const up = page.getByRole("button", { name: "Move up charts" });
    await up.focus();
    await page.keyboard.press("Enter");
    await expect(rows).toHaveText(["charts", "movement", "agreement"]);
    await expect(page.getByRole("button", { name: "Move down charts" })).toBeFocused();
    await expect(page.getByRole("status").filter({ hasText: "charts moved to position 1 of 3." })).toBeAttached();
    await page.keyboard.press("Enter");
    await page.getByRole("button", { name: "Move up agreement" }).press("Enter");
    await expect(rows).toHaveText(["movement", "agreement", "charts"]);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("editor-desktop.png"), fullPage: true });
    await page.getByRole("button", { name: "Save changes" }).click();
    await expect(page.getByText("Package metadata saved.")).toBeVisible();
    expect(writes.at(-1).record).toEqual({ $type: METADATA, package: owner.pkg.uri, description: "Recorded description.",
        tags: [{ label: "Grammar" }], extra: { kept: 1 }, examples: ["movement", "agreement", "charts"] });
    await expect(titles).toHaveText(["Movement", "Agreement in features", "Charts"]);

    // A name in the record with no file in the release is left out.
    metadata = { ...metadata, cid: "with-gone", value: { ...metadata.value, examples: ["charts", "gone", "movement"] } };
    await page.goto(routeFor("0.9.0"));
    await expect(titles).toHaveText(["Charts", "Movement"]);
    await disclosure.press("Enter");
    await titles.first().press("Enter");
    await expect(titles.first()).toBeFocused();
    await expect(page.locator(".qv-prose h2")).toHaveCount(1);
    await expect(page.locator(".qv-prose h2").first()).toHaveText("Charts");
    await expect(titles.first()).toHaveAttribute("aria-current", "page");
    await expect(titles).toHaveText(["Charts", "Movement"]);
    await expect(page.getByRole("navigation", { name: "Published modules" }).getByText(/^Example ·/)).toBeHidden();
    await page.setViewportSize({ width: 375, height: 820 });
    await expect(examples.locator(".qv-page-description")).toBeVisible();
    await expect(examples.locator(".qv-page-description")).toHaveText([movement]);
    for (const list of [modules, examples]) {
        const [one, two] = await positions(list);
        expect(two.top).toBeGreaterThan(one.top);
        expect(two.left).toBe(one.left);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("examples-phone.png"), fullPage: true, animations: "disabled" });
    await page.setViewportSize({ width: 1280, height: 900 });

    // The release's qvr.toml decides both fields, and the editor shows them read-only.
    await page.goto(routeFor("0.10.0"));
    await expect(summary).toHaveText("Grammar from the manifest.");
    await expect(titles).toHaveText(["Movement", "Agreement in features"]);
    await expect(titles.first()).toBeHidden();
    await disclosure.click();
    await expect(examples.locator(".qv-page-description")).toHaveText([movement]);
    const [one, two] = await positions(examples);
    expect(two.top).toBe(one.top);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("examples-desktop.png"), fullPage: true, animations: "disabled" });
    await edit.click();
    await expect(description).toHaveValue("Grammar from the manifest.");
    await expect(description).toHaveAttribute("readonly", "");
    await expect(page.getByText("Set by package.description in the qvr.toml of grammar 0.10.0. Change it there.")).toBeVisible();
    await expect(editor.getByText("The qvr.toml of grammar 0.10.0 lists these examples. Change the order there.")).toBeVisible();
    await expect(editor.locator(".qv-example-row code")).toHaveText(["movement", "agreement"]);
    await expect(editor.getByRole("button")).toHaveCount(0);
    await page.setViewportSize({ width: 375, height: 820 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("editor-phone.png"), fullPage: true });
    await page.getByLabel("Tag label").fill("Syntax");
    await page.getByRole("button", { name: "Save changes" }).click();
    await expect(page.getByText("Package metadata saved.")).toBeVisible();
    expect(writes.at(-1).record).toEqual({ ...writes[0].record, tags: [{ label: "Syntax" }], examples: ["charts", "gone", "movement"] });

    await page.goto(routeFor("0.10.0") + "&module=grammar.rules#qvr-doc-cases");
    await expect(modules.locator("[aria-current]")).toHaveText("grammar.rules");
    await expect(titles.first()).toBeHidden();
    await expect(page.locator(".qv-prose h2")).toHaveText("Rules for agreement");
    await expect(page.locator("#qvr-doc-cases")).toHaveText("Cases");
    await expect(page.locator(".qv-prose")).not.toContainText("description:");
    await page.goto(routeFor("0.10.0") + "&module=examples%2Fmovement.qvr.md");
    await expect(titles.first()).toBeVisible();
    await expect(titles.first()).toHaveAttribute("aria-current", "page");
    await expect(page.locator(".qv-prose h2")).toHaveText("Movement");

    // The catalog row describes the package by its newest release's qvr.toml.
    await page.getByRole("link", { name: "All packages" }).click();
    await expect(page.locator(".qv-publication").filter({ hasText: "grammar" }).first()).toContainText("Grammar from the manifest.");
});

test("a direct visit resolves relative workspace links when the pinned snapshot arrives", async ({ page }, testInfo) => {
    const { workspaceFixture } = await import("./workspace-fixture.js");
    const { PACKAGE, RELEASE, WORKSPACE, WORKSPACE_RELEASE } = await import("./catalog.js");
    const { base, releases, packages, versions } = workspaceFixture();
    const [, observers, timecourse] = packages;
    const later = Promise.withResolvers();
    const observer = versions.find(row => row.value.name === "parser_observers" && row.value.version === "0.3.0");
    observer.value.modules.push({ path: "parser_observers.runs" });
    observer.value.commit = "d".repeat(40);
    const absolute = "https://github.com/example/parser-linking/blob/main/packages/parser_observers/README.md";
    const body = [
        "# Time courses", "[Observers](../parser_observers/README.md)",
        "[Runs](../parser_observers/parser_observers/runs.qvr.md#initial-state)",
        "[Example](../parser_observers/parser_observers/examples/words.qvr.md)",
        "[Workspace](../../README.md)", "[GitHub](" + absolute + ")",
        "[Private](../parser_observers/parser_observers/private.qvr.md)",
        "[Outside](../../../README.md)", "[Notes](../parser_observers/notes.md)",
    ].join("\n\n");
    const requests = [];
    await page.route("**/*", async route => {
        const url = new URL(route.request().url());
        if (url.origin === "https://quivers.dev") {
            const path = resolve(root, "." + url.pathname, url.pathname.endsWith("/") ? "index.html" : "");
            if (!path.startsWith(root.endsWith(sep) ? root : root + sep)) return route.abort();
            try { return route.fulfill({ body: await readFile(path), contentType: mime[extname(path)] }); }
            catch { return route.fulfill({ status: 404 }); }
        }
        if (url.hostname === "pds.example" && url.searchParams.get("repo") === BOB) {
            const collection = url.searchParams.get("collection");
            if (collection === WORKSPACE_RELEASE) await later.promise;
            const records = { [PACKAGE]: packages, [RELEASE]: versions, [WORKSPACE]: [base], [WORKSPACE_RELEASE]: releases }[collection];
            if (records) return route.fulfill({ json: { records } });
        }
        if (url.hostname === "raw.githubusercontent.com") {
            requests.push(url.pathname);
            const reply = body => route.fulfill({ body, contentType: "text/plain" });
            if (url.pathname === "/example/parser-linking/" + SHA + "/README.md")
                return reply("# Parser linking\n\n[Client](examples/demo/src/demo.qvr.md)\n\n[History](CHANGELOG.md)");
            if (url.pathname.endsWith("/examples/demo/src/demo.qvr.md"))
                return reply("# Worked client\n\n[Workspace](../../../README.md)");
            if (url.pathname === "/example/parser-linking/" + SHA + "/CHANGELOG.md")
                return reply("# Changelog\n\n## Unreleased\n\n### Added\n\n- [Observer changes](packages/parser_observers/CHANGELOG.md#030---2026-12-01)");
            if (url.pathname.endsWith("/timecourse/qvr.toml")) return reply('[package]\nname="timecourse"\nversion="1.0.0"');
            if (url.pathname.endsWith("/timecourse/README.md")) return reply(body);
            if (!url.pathname.includes(observer.value.commit)) return route.fulfill({ status: 404 });
            if (url.pathname.endsWith("/parser_observers/qvr.toml"))
                return reply('[package]\nname="parser_observers"\nversion="0.3.0"\ndescription="Relate parser states to reading times."');
            if (url.pathname.endsWith("/parser_observers/CHANGELOG.md")) return reply([
                "# Changelog", "## Unreleased", "## 0.3.0 - 2026-12-01", "### Changed",
                "- **Breaking** Replace `start` with [initial state](parser_observers/runs.qvr.md#initial-state).",
                "### Fixed", "- Include the final observation in each run.",
                "## 0.2.0 - 2026-11-12", "### Added", "- [Workspace history](../../CHANGELOG.md#unreleased)",
            ].join("\n\n"));
            if (url.pathname.endsWith("/runs.qvr.md")) return reply("---\ntitle: Parser runs\n---\n\n## Initial state");
            if (url.pathname.endsWith("/words.qvr.md")) return reply("# Words\n\n[Time](../../../timecourse/README.md)\n\n[Workspace](../../../../README.md)");
            return reply("# Observer documentation");
        }
        if (["plc.directory", "bob.example", "pds.example", "public.api.bsky.app", "constellation.microcosm.blue", "bsky.network"].includes(url.hostname)) {
            const data = respond(url.href);
            return route.fulfill({ status: data.error ? 400 : 200, json: data });
        }
        return route.abort();
    });
    const prose = page.locator(".qv-prose");
    const anchor = name => prose.getByText(name, { exact: true });
    const browser = "https://quivers.dev/packages/?";
    await page.goto(browser + new URLSearchParams({ package: timecourse.uri, version: "1.0.0" }));
    await expect(anchor("Observers")).toBeVisible();
    await expect(anchor("Observers")).not.toHaveAttribute("href");
    later.resolve();
    const query = { package: observers.uri, version: "0.3.0" };
    const context = { workspace: base.uri, workspace_version: "0.2.0" };
    await expect(anchor("Observers")).toHaveAttribute("href", "?" + new URLSearchParams({ ...query, ...context }));
    const module = "?" + new URLSearchParams({ ...query, module: "parser_observers.runs", ...context }) + "#qvr-doc-initial-state";
    await expect(anchor("Runs")).toHaveAttribute("href", module);
    await expect(anchor("GitHub")).toHaveAttribute("href", absolute);
    await expect(anchor("GitHub")).toHaveAttribute("target", "_blank");
    for (const name of ["Private", "Outside", "Notes"]) await expect(anchor(name)).not.toHaveAttribute("href");
    expect(requests.filter(path => path.endsWith("/parser_observers/qvr.toml"))).toHaveLength(1);
    expect(requests.some(path => path.endsWith("/private.qvr.md"))).toBe(false);
    await anchor("Runs").press("Enter");
    await expect(page).toHaveURL(browser.slice(0, -1) + module);
    await expect(prose.locator("h2")).toHaveText("Parser runs");
    await expect(prose.locator("#qvr-doc-initial-state")).toBeVisible();
    await page.goBack();
    await anchor("Example").click();
    await expect(prose.locator("h2")).toHaveText("Words");
    await anchor("Time").click();
    await expect(prose.locator("h2")).toHaveText("Time courses");
    await anchor("Workspace").click();
    await expect(page.getByLabel("Workspace version")).toHaveValue("0.2.0");
    await expect(page).toHaveURL(browser + new URLSearchParams({ workspace: base.uri, version: "0.2.0" }));
    const member = page.locator(".qv-member").filter({ hasText: "parser_observers" });
    await expect(member.locator(".qv-member-description")).toHaveText("Relate parser states to reading times.");
    await expect(member).toContainText("0.3.0");
    await anchor("Client").click();
    await expect(prose.locator("h2")).toHaveText("Worked client");
    await anchor("Workspace").click();
    await anchor("History").click();
    await expect(page.getByRole("navigation", { name: "Workspace documentation" }).locator("[aria-current]")).toHaveText("Changelog");
    await expect(anchor("Observer changes")).toHaveAttribute("href", "?" +
        new URLSearchParams({ ...query, module: "CHANGELOG.md", ...context }) + "#qvr-doc-030---2026-12-01");
    await anchor("Observer changes").click();
    await expect(prose.locator("time").first()).toHaveAttribute("datetime", "2026-12-01");
    await expect(prose.locator(".qv-breaking")).toHaveText("Breaking");
    await expect(page.locator(".qv-doc-source")).toHaveAttribute("href", new RegExp(observer.value.commit + "/packages/parser_observers/CHANGELOG.md$"));
    const versionsNav = page.getByRole("navigation", { name: "Versions", exact: true });
    await expect(versionsNav.getByRole("link")).toHaveCount(3);
    await expect(versionsNav.locator("[aria-current]")).toHaveText("0.3.0 - 2026-12-01");
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("changelog.png"), fullPage: true });
    await page.setViewportSize({ width: 375, height: 860 });
    await versionsNav.getByText("0.2.0 - 2026-11-12").click();
    await expect(prose.locator("#qvr-doc-0-2-0-2026-11-12")).toBeInViewport();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
    await anchor("Workspace history").click();
    await expect(prose.locator("#qvr-doc-unreleased")).toBeInViewport();
    await expect(page.getByLabel("Workspace version")).toHaveValue("0.2.0");
    await page.getByLabel("Workspace version").selectOption("0.1.0");
    await expect(anchor("Observer changes")).toBeVisible();
    await expect(anchor("Observer changes")).not.toHaveAttribute("href");
    await expect(page).toHaveURL(url => url.searchParams.get("module") === "CHANGELOG.md" && url.searchParams.get("version") === "0.1.0");
    expect(requests.some(path => path.endsWith("parser_observers/CHANGELOG.md") && !path.includes(observer.value.commit))).toBe(false);
});

test("publisher tools review writes, resume consent, and generate both CI workflows", async ({ page }, testInfo) => {
    const { provenanceNetwork } = await import("./fixtures.js");
    const { INDEX, WORKSPACE_METADATA, YANK } = await import("./catalog.js");
    const network = provenanceNetwork();
    const writes = [];
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.addInitScript(did => localStorage.setItem("qv-index-account", did), INDEX);
    await serveProvenance(page, network);
    await page.route(/\/oauth-[^/]+\.js$/, route => route.fulfill({
        contentType: "text/javascript", body: [
            "export async function profileOAuth(){",
            "const grant = JSON.parse(sessionStorage.getItem('test-grant'));",
            "const session = { sub: " + JSON.stringify(INDEX) + ",",
            "getTokenInfo: async () => ({scope: grant?.scope ?? 'atproto'}),",
            "fetchHandler: (path, request) => fetch(path, request) };",
            "return {restored:{session, state:grant?.state},client:{signIn:async(did, options)=>{",
            "sessionStorage.setItem('test-grant',JSON.stringify(options));location.href='/packages/'",
            "}}}}",
        ].join("\n"),
    }));
    await page.route("**/com.atproto.repo.getRecord?*", route => {
        const query = new URL(route.request().url()).searchParams;
        const row = network.list(query.get("repo"), query.get("collection")).find(r => r.uri.endsWith("/" + query.get("rkey")));
        return route.fulfill(row ? { json: row } : { status: 400, json: { error: "RecordNotFound" } });
    });
    await page.route(/\/com.atproto.repo.(put|create)Record$/, route => {
        const input = route.request().postDataJSON();
        writes.push(input);
        const uri = "at://" + input.repo + "/" + input.collection + "/" + input.rkey;
        const row = { uri, cid: "saved-" + writes.length, value: input.record };
        network.put(input.repo, input.collection, row);
        return route.fulfill({ json: { uri, cid: row.cid } });
    });
    await page.setViewportSize({ width: 1280, height: 840 });
    await page.goto("https://quivers.dev/packages/?view=manage");
    const panel = page.locator(".qv-manage");
    const action = panel.getByRole("combobox", { name: "Publishing action" });
    await expect(action).toBeEnabled();
    const toolbar = panel.getByRole("group", { name: "Publishing controls" });
    const more = toolbar.getByLabel("More publishing actions");
    const utilities = ["Refresh choices", "Resume draft", "Import draft"];
    const shortcuts = ["Create a package", "Publish version", "Review inbox"];
    for (const name of [...utilities, ...shortcuts]) {
        const icon = panel.getByRole("button", { name, exact: true });
        await expect(icon.locator("svg")).toBeVisible();
        await expect(icon).toHaveAttribute("title", name);
        await expect(icon).toHaveText("");
    }
    const visibleControls = toolbar.locator(":is(button, a, select, summary):visible");
    const centers = () => visibleControls.evaluateAll(elements => elements.map(el => {
        const { top, height } = el.getBoundingClientRect();
        return top + height / 2;
    }));
    for (const width of [1280, 750]) {
        await page.setViewportSize({ width, height: 840 });
        await expect(visibleControls).toHaveCount(8);
        const rows = await centers();
        expect(Math.max(...rows) - Math.min(...rows)).toBeLessThan(1);
        await expect(more).toBeHidden();
    }
    for (const width of [375, 320]) {
        await page.setViewportSize({ width, height: 840 });
        await expect(visibleControls).toHaveCount(6);
        const [selectCenter, ...icons] = await centers();
        expect(selectCenter).toBeLessThan(icons[0]);
        expect(Math.max(...icons) - Math.min(...icons)).toBeLessThan(1);
        const targets = await visibleControls.evaluateAll(elements => elements.slice(1).map(el => {
            const { width, height } = el.getBoundingClientRect();
            return Math.min(width, height);
        }));
        expect(targets.every(size => size >= 44)).toBeTruthy();
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
        await more.focus();
        await page.keyboard.press("Enter");
        const refresh = toolbar.getByRole("button", { name: utilities[0] });
        await expect(refresh).toBeVisible();
        await expect(refresh).toHaveText(utilities[0]);
        await page.keyboard.press("Tab");
        await expect(refresh).toBeFocused();
        await page.keyboard.press("Escape");
        await expect(refresh).toBeHidden();
        await expect(more).toBeFocused();
        if (process.env.QVR_SCREENSHOTS) await toolbar.screenshot({ path: testInfo.outputPath("toolbar-" + width + ".png") });
    }
    await page.setViewportSize({ width: 375, height: 840 });
    const runUtility = async name => {
        if (await more.isVisible()) await more.click();
        await toolbar.getByRole("button", { name, exact: true }).click();
    };
    await panel.getByRole("button", { name: "Review inbox" }).click();
    await expect(panel.getByRole("heading", { name: "Claims about your releases" })).toBeVisible();
    await action.selectOption("home");
    await panel.getByRole("button", { name: "Publish version" }).click();
    await expect(panel.getByLabel("Full source commit")).toBeVisible();
    await action.selectOption("home");
    await panel.getByRole("button", { name: "Create a package" }).click();
    await panel.getByLabel("Package name").fill("draft_example");
    await runUtility("Refresh choices");
    await expect(panel.getByLabel("Package name")).toHaveValue("draft_example");
    await panel.getByRole("button", { name: "Save draft in this tab" }).click();
    await action.selectOption("home");
    await runUtility("Resume draft");
    await expect(panel.getByLabel("Package name")).toHaveValue("draft_example");
    const chooser = page.waitForEvent("filechooser");
    await runUtility("Import draft");
    await (await chooser).setFiles({
        name: "draft.json", mimeType: "application/json",
        buffer: Buffer.from(JSON.stringify({ did: INDEX, action: "create", subject: "", data: { name: "imported_example" } })),
    });
    await expect(panel.getByLabel("Package name")).toHaveValue("imported_example");
    await action.selectOption("workspace");
    await panel.getByRole("combobox", {name: "Workspace", exact: true }).selectOption(network.records.grammarWorkspace.value.workspace.uri);
    await panel.getByLabel("Display name").fill("New grammars");
    await panel.getByLabel("Short description").fill("Grammars for parsing.");
    await panel.getByText("Review changes", { exact: true }).click();
    await expect(panel.getByText("New grammars", { exact: true })).toBeVisible();
    expect(writes).toEqual([]);
    await panel.getByText("Grant permission").click();
    await expect(panel.getByLabel("Display name")).toHaveValue("New grammars");
    expect(writes).toEqual([]);
    await panel.getByText("Review changes", { exact: true }).click();
    await panel.getByText("Publish changes").click();
    await expect(panel.getByText("Refresh index")).toBeVisible();
    expect(writes[0]).toMatchObject({ repo: INDEX, collection: WORKSPACE_METADATA, swapRecord: null,
        record: { displayName: "New grammars", workspace: network.records.grammarWorkspace.value.workspace.uri } });
    await action.selectOption("release");
    await panel.getByRole("combobox", {name: "Version", exact: true }).selectOption(network.records.newTimecourse.uri);
    await panel.getByText("Review changes", { exact: true }).click();
    await expect(panel.getByText(YANK, { exact: true })).toBeVisible();
    await panel.getByText("Back to draft").click();
    await action.selectOption("create");
    await panel.getByLabel("GitHub or Tangled repository").fill("https://tangled.org/lab.example/measurements");
    await panel.getByLabel("Package name").fill("smoothing");
    await panel.getByLabel("Short description").fill("Smooth a time series.");
    await panel.getByText("Preview files").click();
    await expect(panel.getByText("src/smoothing.qvr.md", { exact: true })).toBeVisible();
    await panel.getByText("Prepare release").click();
    await panel.getByLabel("Full source commit").fill(SHA);
    await panel.getByText("Prepare check files").click();
    await expect(panel.getByText(".tangled/workflows/quivers-publication.yml", { exact: true })).toBeVisible();
    await panel.getByLabel("Source repository").fill("https://github.com/example/measurements");
    await panel.getByText("Prepare check files").click();
    await expect(panel.getByText(".github/workflows/quivers-publication.yml", { exact: true })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
    if (process.env.QVR_SCREENSHOTS) await panel.screenshot({ path: testInfo.outputPath("publication-mobile.png") });
    await page.setViewportSize({ width: 1280, height: 840 });
    const { gzipSync } = await import("node:zlib");
    const { ANCHOR, PACKAGE, RELEASE } = await import("./catalog.js");
    const request = JSON.parse(await panel.locator(".qv-source-check details").last().locator("pre").textContent());
    const ownerURI = "at://" + INDEX + "/" + PACKAGE + "/smoothing";
    const identity = { $type: PACKAGE, name: request.name, registry: ANCHOR, source: request.git,
        createdAt: "2026-12-20T00:00:00Z" };
    const version = { $type: RELEASE, name: request.name, version: request.version, git: request.git, commit: request.commit,
        modules: [{ path: request.name, core: "aa", interface: "bb" }], package: { uri: ownerURI, cid: "(dry run)" },
        createdAt: identity.createdAt };
    const result = { request, records: [[PACKAGE, "smoothing", identity], [RELEASE, "smoothing:0.1.0", version]] };
    const output = "QVR-PLAN-0 " + gzipSync(JSON.stringify(result)).toString("base64") + "\nQVR-END";
    await panel.getByLabel("Result from your workflow").fill(output);
    await panel.getByText("Review changes", { exact: true }).click();
    await expect(panel.getByText("Create public record")).toHaveCount(2);
    await panel.getByText("Grant permission").click();
    await expect(panel.getByLabel("Result from your workflow")).toHaveValue(output);
    expect(writes).toHaveLength(1);
    await panel.getByText("Review changes", { exact: true }).click();
    await panel.getByText("Publish changes").click();
    await expect(panel.getByText("Refresh index")).toBeVisible();
    expect(writes).toHaveLength(3);
    expect(writes[1].collection).toBe(PACKAGE);
    expect(writes[2].record.package).toEqual({uri: ownerURI, cid: "saved-2"});
    await action.selectOption("attest");
    await panel.getByRole("combobox", {name: "Claim", exact: true }).selectOption(network.records.succession.uri);
    await panel.getByLabel("Verdict").selectOption("disputes");
    await panel.getByLabel("Reason", { exact: true }).fill("Check the content.");
    await panel.getByText("Review changes", { exact: true }).click();
    await expect(panel.getByText("Check the content.", { exact: true })).toBeVisible();
    expect(writes).toHaveLength(3);
    await action.selectOption("home");
    await panel.getByRole("button", { name: "Plan retirement for recordings/timecourse" }).click();
    const historical = [network.records.oldTimecourse.uri, network.records.responseModels.uri];
    const targets = [network.records.newTimecourse.uri, network.records.targetReleases[0].uri];
    await panel.getByLabel("Historical package versions").selectOption(historical);
    await panel.getByLabel("Target package versions").selectOption(targets);
    const derivationSources = panel.getByLabel(/Derivation sources for/);
    await expect(derivationSources).toHaveValues(historical.slice(1));
    await derivationSources.selectOption(historical);
    await panel.getByRole("button", { name: "Refresh choices" }).click();
    await expect(derivationSources).toHaveValues(historical);
    await panel.getByLabel("Alternate GitHub or Tangled repository").fill("https://github.com/example/recordings");
    await panel.getByText("Prepare mirror checks").click();
    await expect(panel.getByText(".quivers/publication.json", { exact: true })).toBeVisible();
    await panel.getByText("Preview retirement").click();
    await expect(panel.getByText("Publisher transfer", { exact: true })).toBeVisible();
    await expect(panel.getByText("Pending mirror endorsement", { exact: true })).toHaveCount(2);
    await expect(panel.getByText("Download preview")).toBeVisible();
    await panel.getByText("Complete preview", { exact: true }).click();
    const { review } = JSON.parse(await panel.locator("details").filter({ hasText: "Complete preview" }).locator("pre").textContent());
    expect(review.claims[0].sources.map(row => row.uri)).toEqual(historical.slice(0, 1));
    expect(review.claims[1].sources.map(row => row.uri)).toEqual(historical);
    await panel.getByRole("combobox", { name: "Status", exact: true }).selectOption("deleted");
    await expect(panel.getByText("Download preview")).toHaveCount(0);
    await panel.getByText("Preview retirement").click();
    await expect(panel.getByText(/Only the original publisher/)).toBeVisible();
    expect(writes).toHaveLength(3);
    await action.selectOption("home");
    const profile = panel.getByRole("link", { name: "Edit profile" });
    await expect(profile.locator("svg")).toBeVisible();
    const tools = panel.getByRole("group", { name: "Actions for recordings/timecourse" });
    const workspaceTools = panel.getByRole("group", { name: "Actions for grammars", exact: true });
    // A member asks for no grant of its own.
    await expect(tools.locator("svg")).toHaveCount(6);
    await expect(workspaceTools.locator("svg")).toHaveCount(5);
    await expect(panel.getByText("More actions")).toHaveCount(0);
    await expect(panel.getByRole("heading", { name: "Workspaces", exact: true })).toHaveCSS("border-top-width", "0px");
    for (const width of [1280, 375, 320]) {
        await page.setViewportSize({ width, height: 840 });
        await page.evaluate(() => window.scrollTo({ top: 0, behavior: "instant" }));
        const icons = await tools.locator("[aria-label]").evaluateAll(items => items.map(item => ({
            top: item.getBoundingClientRect().top, width: item.getBoundingClientRect().width,
            title: item.title, name: item.getAttribute("aria-label"),
        })));
        expect(icons.every(i => i.width >= 32 && i.title && i.title === i.name)).toBeTruthy();
        expect(new Set(icons.map(i => i.top)).size).toBe(1);
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
        if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("actions-" + width + ".png") });
    }
    await tools.getByRole("button", { name: "New release for recordings/timecourse" }).click();
    await expect(panel.getByLabel("Package name")).toHaveValue("recordings/timecourse");
    await action.selectOption("home");
    await workspaceTools.getByRole("button", { name: "Edit metadata for grammars" }).click();
    await expect(panel.getByRole("combobox", { name: "Workspace", exact: true })).toHaveValue(network.records.grammarWorkspace.value.workspace.uri);
    await action.selectOption("home");
    await tools.getByRole("button", { name: "Manage availability for recordings/timecourse" }).click();
    await expect(panel.getByRole("combobox", { name: "Version", exact: true })).toHaveValue(network.records.newTimecourse.uri);
    expect(writes).toHaveLength(3);
    expect(errors).toEqual([]);
});

test("the listing is one flat list ordered by workspace, official packages first", async ({ page }, testInfo) => {
    const { provenanceNetwork } = await import("./fixtures.js");
    const network = provenanceNetwork();
    const { did } = reference(network.records.oldPackage.uri);
    network.publish(did, "lexicon", "0.1.0", { git: "https://github.com/quivers-dev/lexicon", commit: SHA });
    await serveProvenance(page, network);
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto("https://quivers.dev/packages/");
    const results = page.locator("[data-results]");
    const rows = results.getByRole("listitem");
    const places = async () => {
        const names = await rows.locator(".qv-package-link").allTextContents();
        return names.map(name => name.split("/")[0]).filter((place, i, all) => place !== all[i - 1]);
    };
    await expect.poll(places).toEqual(["recordings", "grammars", "lexicon", "parser_linking"]);
    await expect(results.getByRole("heading")).toHaveCount(0);
    await expect(results.getByRole("list")).toHaveCount(1);
    await expect(rows.filter({ hasText: "recordings/" }).locator(".qv-granted")).toHaveCount(6);
    await expect(rows.first().locator(".qv-by")).toHaveText("@quivers.dev");
    await expect(rows.filter({ hasText: "lexicon" }).locator(".qv-by")).toHaveText("@aaronstevenwhite.io");
    // A grant to one workspace makes no other publication official.
    await expect(page.locator(".qv-granted")).toHaveCount(6);
    for (const width of [1280, 375]) {
        await page.setViewportSize({ width, height: 900 });
        expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
        if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("listing-" + width + ".png"), fullPage: true });
    }
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.getByRole("link", { name: "Workspaces", exact: true }).click();
    await results.getByRole("link", { name: "recordings", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Members", exact: true })).toBeVisible();
    await expect(page.locator(".qv-install code").first()).toHaveText("qvr add --workspace recordings");
    await expect(page.locator(".qv-member").first()).toContainText("qvr add recordings/timecourse");
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("workspace.png"), fullPage: true });
    await page.goto("https://quivers.dev/packages/?view=graph");
    await expect(page.locator(".qv-network-node, .qv-node").first()).toBeVisible();
    if (process.env.QVR_SCREENSHOTS) await page.screenshot({ path: testInfo.outputPath("graph.png") });
});
