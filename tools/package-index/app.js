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

function releaseDetails(item, release) {
    const details = el("details", null, "qv-release");
    const body = el("div", null, "qv-release-body");
    const dependencies = el("section");
    const sources = el("section");
    dependencies.append(el("h3", "Dependencies"));
    sources.append(el("h3", "Source and registry"));
    const list = el("ul", null, "qv-release-deps");
    for (const dependency of release.dependencies) {
        const publisher = reference(dependency.package);
        const row = el("li");
        const requirement = el("div");
        requirement.append(link(dependency.name, route(dependency.package, dependency.minimum)),
            el("span", "≥ " + dependency.minimum));
        row.append(requirement);
        if (publisher.did !== item.did) row.append(el("code", publisher.did));
        list.append(row);
    }
    dependencies.append(list.children.length ? list : el("p", "This package has no dependencies."));

    const resources = el("div", null, "qv-release-links");
    const repository = publicURL(release.git)?.href;
    if (repository) resources.append(link("Source repository", repository));
    if (release.documentation) resources.append(link("Publisher documentation", release.documentation));
    const pins = el("dl", null, "qv-release-pins");
    function field(label, value, code = false) {
        pins.append(el("dt", label), el("dd"));
        if (code) pins.lastElementChild.append(el("code", value));
        else pins.lastElementChild.textContent = value;
    }
    if (release.quivers) field("Quivers", release.quivers);
    field("Commit", release.commit, true);
    field("Version record", release.uri, true);
    field("Record CID", release.cid, true);
    sources.append(resources, pins);
    body.append(dependencies, sources);
    details.append(el("summary", "Dependencies and source"), body);
    return details;
}

function moduleContents(sections) {
    // A leading document title is already printed above its section content.
    const headings = sections[0]?.level === 1 && (sections.length === 1 || sections[1].level > 1)
        ? sections.slice(1) : sections;
    if (!headings.length) return null;

    const details = el("details", null, "qv-outline");
    details.open = true;
    const label = el("summary", "On this page");
    const navigation = el("nav");
    navigation.setAttribute("aria-label", "On this page");
    const list = el("ul");
    const levels = [{ level: headings.reduce((level, heading) => Math.min(level, heading.level), 3), list }];
    for (const { id, title, level } of headings) {
        while (levels.length > 1 && levels.at(-1).level > level) levels.pop();
        const parent = levels.at(-1);
        if (level > parent.level && parent.list.lastElementChild) {
            const nested = el("ul");
            parent.list.lastElementChild.append(nested);
            levels.push({ level, list: nested });
        }
        const row = el("li");
        row.append(link(title, "#qvr-doc-" + encodeURIComponent(id)));
        levels.at(-1).list.append(row);
    }
    navigation.append(list);
    details.append(label, navigation);
    return details;
}

export function mount(root) {
    const controller = new AbortController();
    const parse = syntaxClient(controller.signal);
    const client = registry(fetch, controller.signal);
    const results = new Map(), grants = new Map(), failed = new Set(), finished = new Map();
    let query, selected, selection = 0, pageController, position, displayedSearch;
    const readers = new Map();
    const output = root.querySelector("[data-results]");
    const status = root.querySelector("[data-status]");
    const search = root.querySelector("input");
    const scope = root.querySelector("select");
    const filters = root.querySelector("[data-filters]");
    const progress = root.querySelector(".qv-progress");
    const help = root.querySelector("[data-catalog-help]");
    const pathname = location.pathname;
    const restoration = history.scrollRestoration;
    history.scrollRestoration = "manual";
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

    function settle(next, intent) {
        if (next) output.replaceChildren(next);
        output.removeAttribute("aria-busy");
        displayedSearch = location.search;
        for (const section of output.querySelectorAll(".qv-outline a")) {
            if (section.hash === location.hash) section.setAttribute("aria-current", "location");
            else section.removeAttribute("aria-current");
        }
        if (intent?.focus) output.querySelector(intent.focus)?.focus({ preventScroll: true });
        if (intent?.top !== undefined) {
            window.scrollTo({ top: intent.top, behavior: "instant" });
        } else if (location.hash.startsWith("#qvr-doc-")) {
            let id;
            try { id = decodeURIComponent(location.hash.slice(1)); }
            catch { return; }
            const section = document.getElementById(id);
            if (section && output.contains(section)) section.scrollIntoView({ block: "start" });
        }
    }

    async function detail(item) {
        const ticket = selection;
        const signal = pageController.signal;
        const intent = position;
        const pane = query.get("view");
        const current = query.get("version");
        const release = current ? item.versions.find(v => v.version === current) :
            item.versions.find(v => !v.yanked) || item.versions[0];
        if (!release) {
            const unavailable = el("div");
            unavailable.append(el("p", "This version is unavailable."), link("View available versions", route(item.uri)));
            settle(unavailable, intent);
            return;
        }
        const name = query.get("module") || "";
        const page = el("div", null, "qv-package");
        page.dataset.release = release.uri;
        const article = el("article", null, "qv-package-doc");
        const heading = el("h1", item.name);
        heading.tabIndex = -1;
        const label = el("p", "", "qv-identity");
        const versions = el("select");
        versions.setAttribute("aria-label", "Package version");
        for (const v of item.versions) {
            const option = el("option", v.version + (v.yanked ? " · yanked" : ""));
            option.value = v.version;
            option.selected = release === v;
            versions.append(option);
        }
        versions.onchange = () => {
            const next = item.versions.find(v => v.version === versions.value);
            navigate(route(item.uri, versions.value, next?.modules.includes(name) ? name : "", "", pane),
                ".qv-package-head select");
        };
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
        const meta = releaseDetails(item, release);
        const previous = output.querySelector(".qv-package");
        if (previous?.dataset.release === release.uri)
            meta.open = previous.querySelector(".qv-release").open;
        const back = link("‹ All packages", pathname);
        back.className = "qv-back";
        page.append(back, head, label, install, meta, tabs);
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
            page.append(navigation);
        }
        page.append(article);
        let refreshGraph, installed;
        view = () => {
            const grant = grants.get(item.uri);
            const state = grant ? "Official · " + grant.status : finished.get("official") ? "Community" : "Grant unverified";
            label.textContent = state + " · " + item.did;
            const ref = grant ? item.name : "@" + item.did + "/" + item.name;
            if (installed !== ref) {
                installed = ref;
                install.replaceChildren(release.yanked ?
                    el("p", "Yanked release. A locked build can still use this version.") :
                    command("qvr add " + ref + "@" + release.version));
            }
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
                settle(page, intent);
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
                if (!signal.aborted) settle(page, intent);
                return;
            }
            const documentation = await docs.open(name, go);
            if (controller.signal.aborted || selection !== ticket) return;
            const content = el("div", null, "qv-prose");
            // The renderer escapes raw HTML and code, blocks embeds and rewrites links.
            content.innerHTML = documentation.html;
            const source = link("View source at " + release.commit.slice(0, 10), documentation.url);
            source.className = "qv-doc-source";
            const contents = moduleContents(documentation.sections);
            article.replaceChildren(source);
            if (contents) article.append(contents);
            article.append(content);
            settle(page, intent);
            void highlight(content, parse);
        } catch {
            if (signal.aborted) return;
            article.replaceChildren(el("p", "This file could not be read at the published commit. Choose another module or follow the publisher’s documentation under Dependencies and source."));
            settle(page, intent);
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
        if (!selected) {
            listing();
            if (output.hasAttribute("aria-busy")) settle(null, position);
        }
        else if (view) view();
        else if (results.has(selected.uri)) void detail(results.get(selected.uri));
        else if (finished.has("selected")) {
            const unavailable = el("div");
            unavailable.append(el("p", "This package is unavailable."), link("Browse packages", pathname));
            settle(unavailable, position);
        }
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
    function show(intent) {
        if (displayedSearch === location.search && !output.hasAttribute("aria-busy")) {
            settle(null, intent);
            return;
        }
        pageController?.abort();
        pageController = new AbortController();
        const ticket = ++selection;
        query = new URLSearchParams(location.search);
        selected = reference(query.get("package"));
        position = intent;
        root.dataset.view = selected ? "package" : "catalogue";
        filters.hidden = !!selected;
        progress.hidden = !!selected;
        if (help) help.hidden = !!selected;
        view = undefined;
        finished.delete("selected");
        output.setAttribute("aria-busy", "true");
        if (selected && !output.hasChildNodes())
            output.append(el("p", "Loading package…", "qv-empty"));
        if (selected && !results.has(selected.uri)) {
            const { did } = selected;
            client.publisher(did).then(items => items.forEach(item => update({ kind: "package", item })))
                .catch(() => failed.add(did)).finally(() => {
                    if (selection === ticket) update({ kind: "finish", source: "selected", ok: true });
                });
        }
        schedule();
    }
    function navigate(href, focus) {
        const top = window.scrollY;
        if (new URL(href, location.href).href !== location.href) {
            // Material stores scroll coordinates on each history entry.
            const offset = { x: window.scrollX, y: top };
            history.replaceState(offset, "");
            history.pushState(href.includes("#qvr-doc-") ? null : offset, "", href);
        }
        show({ top: location.hash.startsWith("#qvr-doc-") ? undefined : top, focus });
    }
    root.addEventListener("click", event => {
        const a = event.target.closest("a");
        if (!a || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey ||
            event.shiftKey || a.hasAttribute("target")) return;
        const href = a.getAttribute("href");
        if (!href || (!href.startsWith("?package=") && !href.startsWith("#qvr-doc-") && href !== pathname)) return;
        event.preventDefault();
        event.stopPropagation();
        let focus;
        if (!event.detail) {
            if (a.closest(".qv-views")) focus = ".qv-views [aria-current]";
            else if (a.closest(".qv-modules")) focus = ".qv-modules [aria-current]";
            else if (a.classList.contains("qv-node")) focus = a.classList.contains("qv-center") ? ".qv-package-head h1" : ".qv-center";
            else if (href === pathname) focus = ".qv-catalog a";
            else if (!href.includes("#qvr-doc-")) focus = ".qv-package-head h1";
        }
        navigate(href, focus);
    }, { capture: true, signal: controller.signal });
    root.addEventListener("quivers:history", event => {
        if (location.pathname !== pathname) return;
        event.preventDefault();
        show({ top: event.detail?.y ?? (location.hash ? undefined : 0) });
    }, { signal: controller.signal });
    show();
    void client.scan(update);
    return () => {
        pageController?.abort();
        controller.abort();
        cancelAnimationFrame(frame);
        history.scrollRestoration = restoration;
    };
}
