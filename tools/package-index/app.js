import { el } from "./dom.js";
import { highlight, syntaxClient } from "./highlight.js";
import { registry, reference, publicURL } from "./catalog.js";

function link(label, href) {
    const a = el("a", label);
    a.href = href;
    if (href.startsWith("https:")) {
        a.rel = "noopener noreferrer nofollow";
        a.target = "_blank";
    }
    return a;
}

function route(uri, version, module, section, view) {
    const query = new URLSearchParams({ package: uri });
    if (version) query.set("version", version);
    if (module) query.set("module", module);
    if (view) query.set("view", view);
    return "?" + query + (section ? "#qvr-doc-" + encodeURIComponent(section) : "");
}

function command(text) {
    const box = el("div", null, "qv-install");
    const copy = el("button", "Copy");
    copy.type = "button";
    copy.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(text);
            copy.textContent = "Copied";
        } catch {
            copy.textContent = "Select the command to copy";
        }
    });
    box.append(el("code", text), copy);
    return box;
}

export function mount(root) {
    const controller = new AbortController();
    const parse = syntaxClient(controller.signal);
    const client = registry(fetch, controller.signal);
    const results = new Map(), grants = new Map(), failed = new Set(), finished = new Map();
    let query, selected, selection = 0, pageController;
    const readers = new Map();
    const output = root.querySelector("[data-results]");
    const status = root.querySelector("[data-status]");
    const search = root.querySelector("input");
    const scope = root.querySelector("select");
    const filters = root.querySelector("[data-filters]");
    let frame, view, firstGrantPage = false;
    const packages = () => [...new Set([...grants.keys(), ...results.keys()])].map(uri => ({
        ...grants.get(uri), ...results.get(uri),
    })).sort((a, b) => Number(!!b.status) - Number(!!a.status) ||
        a.name.localeCompare(b.name) || a.did.localeCompare(b.did));

    function listing() {
        const needle = search.value.trim().toLowerCase();
        const list = packages().filter(item =>
            (firstGrantPage || finished.has("official")) &&
            (scope.value === "all" || (scope.value === "official") === !!item.status) &&
            [item.name, item.did, ...(item.versions?.[0].modules || [])].some(s => s.toLowerCase().includes(needle)));
        const table = el("div", null, "qv-catalog");
        for (const item of list) {
            const newest = item.versions?.find(v => !v.yanked);
            const row = el("div", null, "qv-publication");
            const description = el("div");
            const title = item.versions ? link(item.name, route(item.uri)) : el("strong", item.name);
            description.append(title, el("code", item.did));
            const version = newest?.version ?? (item.versions ? "All yanked" :
                failed.has(item.did) || finished.has("official") ? "Unavailable" : "Loading…");
            row.append(description, el("span", version, "qv-version"),
                el("span", item.status === "active" ? "Official" :
                    item.status ? "Official · " + item.status : "Community", item.status ? "qv-granted" : ""));
            table.append(row);
        }
        if (!list.length) {
            const msg = !finished.has("official") && !grants.size ? "Reading grants from quivers.dev…" :
                needle || scope.value !== "all" ? "No packages match these filters." :
                !finished.has("relay") || !finished.has("backlinks") ? "No grants yet. Checking other publishers…" :
                finished.get("official") && (finished.get("backlinks") || finished.get("relay")) && !failed.size ?
                    "No published packages found. See how to publish a package below." :
                    "No results are available from the reachable repositories.";
            table.append(el("p", msg, "qv-empty"));
        }
        output.replaceChildren(table);
    }

    async function detail(item) {
        const ticket = selection;
        const signal = pageController.signal;
        const pane = query.get("view");
        const current = query.get("version");
        const release = current ? item.versions.find(v => v.version === current) :
            item.versions.find(v => !v.yanked) || item.versions[0];
        if (!release) {
            output.replaceChildren(el("p", "This version is unavailable."), link("View available versions", route(item.uri)));
            return;
        }
        const name = query.get("module") || "";
        const article = el("article", null, "qv-package-doc");
        const heading = el("h2", item.name);
        const label = el("p", "", "qv-identity");
        const versions = el("select");
        versions.setAttribute("aria-label", "Package version");
        for (const v of item.versions) {
            const option = el("option", v.version + (v.yanked ? " · yanked" : ""));
            option.value = v.version;
            option.selected = release === v;
            versions.append(option);
        }
        versions.onchange = () => navigate(route(item.uri, versions.value, "", "", pane));
        const head = el("div", null, "qv-package-head");
        head.append(heading, versions);
        const install = el("div");
        const go = (path, hash) => route(item.uri, release.version, path, hash);
        const graphView = pane === "modules" || pane === "packages";
        const tabs = el("nav", null, "qv-views");
        tabs.setAttribute("aria-label", "Package views");
        const show = (label, mode, module) => {
            const a = link(label, route(item.uri, release.version, module, "", mode));
            if (graphView ? mode === pane : !mode) a.setAttribute("aria-current", "page");
            tabs.append(a);
        };
        show("Documentation", "", name);
        show("Module graph", "modules", release.modules.includes(name) ? name : "");
        show("Package graph", "packages", "");
        const meta = el("details", null, "qv-release");
        meta.append(el("summary", "Dependencies and source"));
        if (release.quivers) meta.append(el("p", "Quivers " + release.quivers));
        const deps = el("ul");
        for (const d of release.dependencies) {
            const li = el("li");
            li.append(link(d.name, route(d.package, d.minimum)), " ≥ " + d.minimum, el("code", reference(d.package).did));
            deps.append(li);
        }
        meta.append(deps.children.length ? deps : el("p", "No declared package dependencies."));
        const git = publicURL(release.git)?.href;
        if (git) meta.append(link("Source repository", git));
        meta.append(el("code", "Commit " + release.commit), el("code", release.uri), el("code", "CID " + release.cid));
        if (release.documentation) meta.append(link("Publisher documentation", release.documentation));
        article.append(el("p", "Reading the source at " + release.commit.slice(0, 10) + "…"));
        output.replaceChildren(link("‹ All packages", location.pathname), head, label, install, meta, tabs);
        if (!graphView) {
            const navigation = el("nav", null, "qv-modules");
            navigation.setAttribute("aria-label", "Published modules");
            for (const path of ["", ...release.modules]) {
                const a = link(path || "Readme", go(path));
                if (path === name) a.setAttribute("aria-current", "page");
                navigation.append(a);
            }
            if (name.startsWith("examples/")) {
                const title = el("span", "Example · " + name.slice("examples/".length));
                title.setAttribute("aria-current", "page");
                navigation.append(title);
            }
            output.append(navigation);
        }
        output.append(article);
        let refreshGraph;
        view = () => {
            const grant = grants.get(item.uri);
            const state = grant ? "Official · " + grant.status : finished.get("official") ? "Community" : "Grant unverified";
            label.textContent = state + " · " + item.did;
            const ref = grant ? item.name : "@" + item.did + "/" + item.name;
            install.replaceChildren(release.yanked ?
                el("p", "Yanked release. A locked build can still use this version.") :
                command("qvr add " + ref + "@" + release.version));
            if (refreshGraph) {
                const sources = ["official", "relay", "backlinks"];
                const incomplete = failed.size || sources.some(s => finished.get(s) === false);
                refreshGraph(!sources.every(s => finished.has(s)) ? " Looking for more dependents…" :
                    incomplete ? " Some publisher records were unavailable." : "");
            }
        };
        view();
        try {
            const graph = graphView && await import("./graph.js");
            if (signal.aborted) return;
            if (pane === "packages") {
                refreshGraph = graph.showPackages(article, item, release, results, {
                    focus: node => route(node.uri, node.version, "", "", "packages"),
                    read: node => route(node.uri, node.version),
                }, signal);
                view();
                return;
            }
            if (!readers.has(release.uri)) readers.set(release.uri,
                import("./reader.js").then(({ reader }) => reader(release, controller.signal))
                    .catch(error => { readers.delete(release.uri); throw error; }));
            const docs = await readers.get(release.uri);
            if (signal.aborted) return;
            if (pane === "modules") {
                await graph.showModules(article, release, name, docs, parse, {
                    focus: node => route(item.uri, release.version, node.name, "", "modules"),
                    read: node => go(node.name),
                }, signal, navigate);
                return;
            }
            const page = await docs.open(name, go);
            if (controller.signal.aborted || selection !== ticket) return;
            const content = el("div", null, "qv-prose");
            // The renderer escapes raw HTML and code, blocks embeds and rewrites links.
            content.innerHTML = page.html;
            const source = link("View source at " + release.commit.slice(0, 10), page.url);
            const outline = el("nav", null, "qv-outline");
            outline.setAttribute("aria-label", "On this page");
            if (page.sections.length > 1) {
                for (const s of page.sections) outline.append(link(s.title, "#qvr-doc-" + s.id));
            }
            article.replaceChildren(source, outline, content);
            void highlight(content, parse);
            if (location.hash.startsWith("#qvr-doc-"))
                document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
        } catch {
            article.replaceChildren(el("p", "This file could not be read at the published commit. Choose another module or follow the publisher’s documentation under Dependencies and source."));
        }
    }

    function paint() {
        frame = null;
        if (controller.signal.aborted) return;
        const notes = [];
        if (finished.get("official") === false) notes.push("Official index incomplete. Short names may be missing.");
        else if (finished.has("official")) notes.push(grants.size + (grants.size === 1 ? " grant." : " grants."));
        else notes.push("Reading the official index…");
        if (!finished.has("backlinks") || !finished.has("relay")) notes.push("Looking for community packages…");
        else if (!finished.get("backlinks") || !finished.get("relay")) notes.push("Community results may be incomplete.");
        if (failed.size) notes.push(failed.size + " publisher repositories unavailable.");
        status.textContent = notes.join(" ");
        if (!selected) listing();
        else if (view) view();
        else if (results.has(selected.uri)) void detail(results.get(selected.uri));
        else if (finished.has("selected")) output.replaceChildren(el("p", "This package is unavailable."), link("Browse packages", location.pathname));
    }
    const schedule = () => { if (!frame) frame = requestAnimationFrame(paint); };
    function update(event) {
        if (controller.signal.aborted) return;
        if (event.kind === "package") results.set(event.item.uri, event.item);
        if (event.kind === "grants") {
            firstGrantPage = true;
            for (const grant of event.grants) grants.set(grant.uri, grant);
        }
        if (event.kind === "unavailable") failed.add(event.did);
        if (event.kind === "finish") finished.set(event.source, event.ok);
        schedule();
    }
    search.oninput = scope.onchange = schedule;
    root.querySelector("[data-reload]").onclick = () => location.reload();
    function show() {
        pageController?.abort();
        pageController = new AbortController();
        const ticket = ++selection;
        query = new URLSearchParams(location.search);
        selected = reference(query.get("package"));
        filters.hidden = !!selected;
        view = undefined;
        finished.delete("selected");
        output.replaceChildren();
        if (selected) {
            const { did } = selected;
            client.publisher(did).then(items => items.forEach(item => update({ kind: "package", item })))
                .catch(() => failed.add(did)).finally(() => {
                    if (selection === ticket) update({ kind: "finish", source: "selected", ok: true });
                });
        } else {
            search.value = "";
            scope.value = "all";
        }
        schedule();
    }
    // Material handles same-page fragments before the next module exists.
    // Route these links locally and scroll once the selected file is ready.
    function navigate(href) {
        history.pushState(null, "", href);
        show();
        if (!location.hash) root.scrollIntoView({ block: "start" });
    }
    root.addEventListener("click", event => {
        const a = event.target.closest("a");
        if (!a || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey ||
            event.shiftKey || a.hasAttribute("target")) return;
        const href = a.getAttribute("href");
        if (!href || (!href.startsWith("?package=") && href !== location.pathname)) return;
        event.preventDefault();
        event.stopPropagation();
        navigate(href);
    }, { signal: controller.signal });
    window.addEventListener("popstate", show, { signal: controller.signal });
    show();
    void client.scan(update);
    return () => { pageController?.abort(); controller.abort(); cancelAnimationFrame(frame); };
}
