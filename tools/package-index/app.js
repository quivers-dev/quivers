import { avatarIcon, editButton, el } from "./dom.js";
import { highlight, syntaxClient } from "./highlight.js";
import { registry, reference, workspaceReference, publicURL, identity, handleName, resolveHandle, metadataFields, packageTopicLabel, packageTopicURI, PROFILE, METADATA } from "./catalog.js";
import { verifyMember, workspaceRelease, workspaceRows } from "./workspace-view.js";
import { empty, pageSlice, pagination, packageRows, publisherRows, editProfile } from "./browse.js";
import { latestRelease, packageConnections, packageOrder, profileFields, shortDescription } from "./discovery.js";
import { indexAccount } from "./account.js";
import { saveProfile } from "./profile.js";
import { packageMetadataEditor } from "./package-metadata.js";
import { captureGraph } from "./graph-motion.js";

function link(label, href) {
    const a = el("a", label);
    a.href = href;
    if (href.startsWith("https:")) {
        a.rel = "noopener noreferrer nofollow";
        a.target = "_blank";
    }
    return a;
}

function route(uri, version, module, section, view, workspace) {
    const query = new URLSearchParams({ package: uri });
    if (version) query.set("version", version);
    if (module) query.set("module", module);
    if (view) query.set("view", view);
    if (workspace) {
        query.set("workspace", workspace.uri);
        if (workspace.version) query.set("workspace_version", workspace.version);
    }
    return "?" + query + (section ? "#qvr-doc-" + encodeURIComponent(section) : "");
}

function workspaceRoute(uri, version) {
    const query = new URLSearchParams({ workspace: uri });
    if (version) query.set("version", version);
    return "?" + query;
}

function publisherRoute(did) {
    return "?" + new URLSearchParams({ publisher: did });
}

function graphRoute(uri, version) {
    const query = new URLSearchParams({ view: "graph" });
    if (uri) query.set("node", uri);
    if (version) query.set("version", version);
    return "?" + query;
}

function topicRoute({ label, uri }) {
    return "?" + new URLSearchParams(uri ? { concept: uri, label } : { tag: label });
}

function readTopic(query) {
    const uri = packageTopicURI(query.get("concept"));
    const label = packageTopicLabel(query.get(uri ? "label" : "tag"));
    return uri || label ? { label, uri } : null;
}

function tagMatches(tag, topic) {
    if (topic.uri) return topic.uri === tag.uri;
    return !tag.uri && topic.label.toLowerCase() === tag.label.toLowerCase();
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

function releaseData(entries) {
    const section = el("section", null, "qv-data-pins");
    const list = el("ul");
    for (const pin of entries) {
        const row = el("li"), head = el("div", null, "qv-data-pin-head");
        const cite = el("dl", null, "qv-release-pins");
        function field(label, value) {
            if (value === undefined || value === "") return;
            const term = el("dd");
            term.append(el("code", String(value)));
            cite.append(el("dt", label), term);
        }
        head.append(el("code", pin.name), el("span", pin.source === "layers" ? "Layers collection" : "File"));
        field("Location", pin.location);
        field("BLAKE3", pin.blake3);
        field("Collection", pin.uri);
        field("Revision", pin.revision);
        field("Schema", pin.schema);
        field("Records", pin.records);
        row.append(head, cite);
        list.append(row);
    }
    section.append(el("h3", "Data dependencies"), list);
    return section;
}

function releaseDetails(item, release, publisherLink) {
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
        if (publisher.did !== item.did) row.append(publisherLink(publisher.did));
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
    if (release.data?.length) body.append(releaseData(release.data));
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

export function mount(root, { oauth = () => import("./oauth.js").then(module => module.profileOAuth()) } = {}) {
    const controller = new AbortController();
    const signal = controller.signal;
    const parse = syntaxClient(signal);
    const client = registry(fetch, signal);
    const results = new Map(), grants = new Map(), failed = new Set(), finished = new Map();
    const editedMetadata = new Map();
    const graphMemory = { catalog: {}, packages: {}, moduleKey: "", modules: {} };
    const workspaceResults = new Map(), workspacesByPublisher = new Map(), workspaceFailures = new Set();
    const handles = new Map(), summaries = new Map(), profiles = new Map(), readers = new Map();
    let query, selected, workspace, publisher, topic, catalogView, selection = 0, pageController, position, displayedSearch;
    let pageNumber = 1, editing, pendingEditor, pendingDescription, graphController, resolvedSearch = null;
    let drawCatalogGraph;
    const output = root.querySelector("[data-results]");
    const status = root.querySelector("[data-status]");
    const search = root.querySelector("input[type=search]");
    const scope = root.querySelector("[data-scope]");
    const sort = root.querySelector("[data-sort]");
    const clear = root.querySelector("[data-clear]");
    const filters = root.querySelector("[data-filters]");
    const progress = root.querySelector(".qv-progress");
    const tabs = root.querySelector("[data-index-views]");
    const pathname = location.pathname;
    const restoration = history.scrollRestoration;
    history.scrollRestoration = "manual";
    document.body.classList.add("qv-index-active");

    let frame, view, firstGrantPage = false, catalogDirty = true, catalogItems, catalogNodes;
    function catalog() {
        if (catalogDirty) {
            catalogItems = [...new Set([...grants.keys(), ...results.keys()])].map(uri => ({
                ...grants.get(uri), ...results.get(uri),
            }));
            catalogNodes = packageConnections(catalogItems);
            catalogDirty = false;
        }
        return { items: catalogItems, nodes: catalogNodes };
    }

    function publisherName(did) {
        if (!handles.has(did)) {
            handles.set(did, null);
            void client.handle(did).then(handle => {
                if (!handle || signal.aborted) return;
                handles.set(did, handle);
                for (const node of output.querySelectorAll("[data-publisher]")) {
                    if (node.dataset.publisher === did) node.textContent = "@" + handle;
                }
                schedule();
            });
        }
        const handle = handles.get(did);
        return handle ? "@" + handle : did;
    }

    function publisherLink(did) {
        const a = link(publisherName(did), publisherRoute(did));
        a.dataset.publisher = did;
        a.className = "qv-publisher-link";
        return a;
    }

    function publisherAvatar(did, name = publisherName(did)) {
        return avatarIcon(name, client.avatar(did));
    }

    function getReader(release) {
        if (!readers.has(release.uri)) readers.set(release.uri,
            import("./reader.js").then(({ reader }) => reader(release, signal))
                .catch(error => { readers.delete(release.uri); throw error; }));
        return readers.get(release.uri);
    }

    // Only rendered rows enqueue a README. Fetch a bounded set concurrently.
    const pendingDescriptions = new Map();
    let liveDescriptions = 0;
    function loadDescriptions() {
        while (!signal.aborted && liveDescriptions < 4 && pendingDescriptions.size) {
            const [key, release] = pendingDescriptions.entries().next().value;
            pendingDescriptions.delete(key);
            liveDescriptions++;
            void getReader(release).then(docs => docs.description()).catch(() => "")
                .then(text => { summaries.set(key, text); schedule(); })
                .finally(() => { liveDescriptions--; loadDescriptions(); });
        }
    }

    function summary(release) {
        const description = shortDescription(release.description);
        if (description) return description;
        if (!summaries.has(release.uri)) {
            summaries.set(release.uri, "");
            pendingDescriptions.set(release.uri, release);
        }
        return summaries.get(release.uri);
    }

    function versionState(item) {
        return failed.has(item.did) || finished.has("official") ? "Unavailable" : "Loading…";
    }

    function rowOptions(nodes) {
        return { nodes, summary, publisherLink, versionState, open: item => link(item.name, route(item.uri)) };
    }

    function movePage(number) {
        pageNumber = number;
        schedule();
    }

    function withPagination(container, page) {
        const nav = pagination(page, movePage);
        if (nav) container.append(nav);
    }

    function replaceBrowse(content) {
        const active = output.contains(document.activeElement) ? document.activeElement : null;
        output.replaceChildren(content);
        if (!active) return;
        const replacement = Array.from(output.querySelectorAll("a, button, select, [tabindex]")).find(candidate =>
            candidate.tagName === active.tagName && candidate.getAttribute("href") === active.getAttribute("href") &&
            candidate.textContent === active.textContent && !candidate.disabled);
        replacement?.focus({ preventScroll: true });
    }

    const workspaceOrder = (a, b) => (a.displayName || a.name).localeCompare(b.displayName || b.name) ||
        a.did.localeCompare(b.did) || a.name.localeCompare(b.name);
    const workspacesFor = did => [...(workspacesByPublisher.get(did)?.values() ?? [])].sort(workspaceOrder);
    const openWorkspace = (item, release) => link(item.displayName || item.name, workspaceRoute(item.uri, release?.version));

    function workspacePage(item) {
        const version = query.get("version");
        const release = version ? item.versions.find(candidate => candidate.version === version) : item.versions[0];
        if (!release) {
            const unavailable = el("div");
            unavailable.append(empty("This workspace version is unavailable."), openWorkspace(item));
            return unavailable;
        }
        return workspaceRelease(item, release, {
            anchor: link, publisherLink, finished: finished.has("selected-packages"),
            packageRecord: uri => results.get(uri),
            memberLink: (member, owner, version) =>
                link(member.name, route(member.uri, member.version, "", "", "", { uri: owner.uri, version: version.version })),
            changeVersion: version => navigate(workspaceRoute(item.uri, version), ".qv-workspace-head select"),
        });
    }

    function topicListing(container, items, nodes) {
        const matches = items.filter(item => item.metadata?.tags.some(tag => tagMatches(tag, topic)))
            .sort(packageOrder(nodes, "official"));
        const matchingTag = matches[0]?.metadata.tags.find(tag => tagMatches(tag, topic));
        const title = el("h1", matchingTag?.label || topic.label || "Topic");
        title.tabIndex = -1;
        const heading = el("header", null, "qv-topic-heading");
        const back = link("‹ All packages", pathname);
        back.className = "qv-back";
        heading.append(back, title);
        if (topic.uri) {
            const url = publicURL(topic.uri);
            if (url) heading.append(link(url.hostname === "www.wikidata.org" ? "View on Wikidata" : "View concept", url.href));
            else heading.append(el("code", topic.uri));
        }
        container.append(heading);
        const page = pageSlice(matches, pageNumber);
        if (matches.length) {
            container.append(packageRows(page.items, rowOptions(nodes)));
            withPagination(container, page);
        } else {
            const complete = ["official", "backlinks", "relay"].every(source => finished.has(source));
            container.append(empty(complete ? "No discovered packages have this tag." : "Looking for packages with this tag…"));
        }
    }

    function listing() {
        graphController?.abort();
        let drawGraph;
        const needle = search.value.trim().toLowerCase();
        const { items, nodes } = catalog();
        const available = firstGrantPage || finished.has("official") ? items : [];
        const nameMatches = did => did === resolvedSearch || [did, handles.get(did) || ""].some(name =>
            name.toLowerCase().includes(needle.replace(/^@/, "")));
        const container = el("div");
        if (topic) topicListing(container, available, nodes);
        else if (catalogView === "workspaces") {
            const matching = [...workspaceResults.values()].filter(item => !needle || nameMatches(item.did) || [
                item.name, item.displayName || "", item.description || "",
                ...item.versions[0].members.map(member => member.name),
            ].some(value => value.toLowerCase().includes(needle))).sort(workspaceOrder);
            const page = pageSlice(matching, pageNumber);
            const scanning = !finished.has("workspace-backlinks") || !finished.has("workspace-relay");
            container.append(matching.length ? workspaceRows(page.items, { open: openWorkspace, publisherLink }) :
                empty(scanning ? "Reading workspace publications…" :
                    needle ? "No workspaces match this search." : "No workspaces found in the available records."));
            withPagination(container, page);
        } else if (catalogView === "publishers") {
            const by = new Map();
            function entry(did) {
                if (!by.has(did)) by.set(did, { packages: [], workspaces: [] });
                return by.get(did);
            }
            for (const item of available) {
                if (!item.versions) continue;
                entry(item.did).packages.push(item);
            }
            for (const item of workspaceResults.values()) entry(item.did).workspaces.push(item);
            const rows = [...by].filter(([did]) => !needle || nameMatches(did))
                .map(([did, publications]) => ({ did, ...publications }));
            rows.sort((a, b) => (handles.get(a.did) || a.did).localeCompare(handles.get(b.did) || b.did));
            const page = pageSlice(rows, pageNumber);
            container.append(rows.length ? publisherRows(page.items, { publisherLink, publisherAvatar }) :
                empty(needle ? "No publishers match this search." : "No publishers found yet."));
            withPagination(container, page);
        } else {
            const list = available.filter(item =>
                (scope.value === "all" || (scope.value === "official") === Boolean(item.status)) &&
                (!needle || nameMatches(item.did) || [
                    item.name, item.metadata?.description || "", ...(latestRelease(item)?.modules ?? []),
                    ...(item.metadata?.tags ?? []).flatMap(tag => [tag.label, tag.uri || ""]),
                ].some(value => value.toLowerCase().includes(needle)))).sort(packageOrder(nodes, sort.value));
            if (catalogView === "graph") drawGraph = graphListing(container, list, nodes);
            else if (list.length) {
                const page = pageSlice(list, pageNumber);
                container.append(packageRows(page.items, rowOptions(nodes)));
                withPagination(container, page);
                container.append(el("p", "Used by counts direct dependents in the discovered index.", "qv-count-note"));
            } else {
                const message = !finished.has("official") && !grants.size ? "Reading the official index…" :
                    needle || scope.value !== "all" ? "No packages match these filters." :
                    "No packages found in the available records.";
                container.append(empty(message));
            }
        }
        replaceBrowse(container);
        drawGraph?.();
        loadDescriptions();
    }

    function takeTransition(intent) {
        const graph = intent?.graph;
        if (graph?.nodes) intent.graph = { top: graph.top };
        return graph;
    }

    function graphListing(container, items, nodes) {
        const current = items.filter(item => nodes.has(item.uri));
        const requested = query.get("node");
        const center = nodes.get(requested) ?? nodes.get(current[0]?.uri);
        if (!center) {
            container.append(empty("No packages with current releases match these filters."));
            return;
        }
        const exactRelease = center.versions.find(version => version.version === query.get("version")) ?? center.release;
        const page = pageSlice(current, pageNumber);
        const choices = page.items.some(item => item.uri === center.uri) ? page.items : [center, ...page.items];
        const label = el("label", "Center on", "qv-focus");
        const select = el("select");
        for (const item of choices) {
            const option = el("option", item.name + " · " + publisherName(item.did));
            option.value = item.uri;
            option.selected = center.uri === item.uri;
            select.append(option);
        }
        select.onchange = () => navigate(graphRoute(select.value), ".qv-focus select");
        label.append(select);
        container.append(label);
        withPagination(container, page);
        const graph = el("div");
        container.append(graph);
        graphController = new AbortController();
        const { signal } = graphController;
        const intent = position;
        function draw(render) {
            if (signal.aborted) return;
            render(graph, { ...center, release: exactRelease }, nodes, {
                memory: graphMemory.catalog,
                focus: node => graphRoute(node.uri, node.version),
                read: node => route(node.uri, node.version),
                publisher: publisherName,
                transition: takeTransition(intent),
            }, signal);
            if (intent?.focus === ".qv-center" && document.activeElement === document.body)
                graph.querySelector(".qv-center")?.focus({ preventScroll: true });
        }
        return () => {
            if (drawCatalogGraph) draw(drawCatalogGraph);
            else void import("./graph.js").then(({ showCatalogGraph }) => {
                drawCatalogGraph = showCatalogGraph;
                draw(drawCatalogGraph);
            });
        };
    }

    function publisherPage(did) {
        if (editing === did) return;
        const { items, nodes } = catalog();
        const releases = items.filter(item => item.did === did && item.versions).sort(packageOrder(nodes, "name"));
        const state = profiles.get(did);
        const profile = profileFields(state?.record);
        const page = el("article", null, "qv-publisher");
        const title = el("div", null, "qv-publisher-title");
        const heading = el("h1", profile.displayName || publisherName(did));
        heading.tabIndex = -1;
        title.append(publisherAvatar(did, heading.textContent), heading);
        page.append(link("‹ Publishers", "?view=publishers"), title);
        if (profile.displayName) page.append(el("p", publisherName(did), "qv-identity"));
        if (profile.description) page.append(el("p", profile.description, "qv-publisher-bio"));
        const links = [];
        if (profile.website) links.push({ url: profile.website, label: new URL(profile.website).hostname });
        links.push(...profile.links);
        if (links.length) {
            const list = el("ul", null, "qv-profile-links");
            list.setAttribute("aria-label", "Publisher links");
            for (const { url, label } of links) {
                const entry = el("li");
                entry.append(link(label || new URL(url).hostname, url));
                list.append(entry);
            }
            page.append(list);
        }
        if (state?.error) page.append(el("p", "Could not read the publisher profile."));
        const editor = el("div", null, "qv-profile-editor");
        editor.id = "qv-publisher-editor";
        const ownsProfile = account.session()?.sub === did;
        let openEditor;
        if (ownsProfile && state && !state.error) {
            const edit = editButton("Edit profile");
            edit.setAttribute("aria-controls", editor.id);
            const closeEditor = () => {
                editing = undefined;
                publisherPage(did);
                output.querySelector(".qv-publisher-title button")?.focus({ preventScroll: true });
            };
            openEditor = () => {
                if (!account.editable(did)) { account.authorize(did); return; }
                editing = did;
                edit.setAttribute("aria-expanded", "true");
                editProfile(editor, state.record, async fields => {
                    const current = pageController.signal;
                    const record = await saveProfile(account.session(), did, fields, state.record, current);
                    profiles.set(did, { record });
                    if (current.aborted) return;
                    closeEditor();
                    const status = el("p", "Profile saved.");
                    status.setAttribute("role", "status");
                    output.querySelector(".qv-profile-editor")?.append(status);
                }, closeEditor, () => account.authorize(did));
            };
            edit.onclick = () => { if (editing === did) closeEditor(); else openEditor(); };
            title.append(edit);
        }
        page.append(editor, el("h2", "Packages"));
        const paged = pageSlice(releases, pageNumber);
        page.append(releases.length ? packageRows(paged.items, rowOptions(nodes)) :
            empty(finished.has("selected") ? "No published packages found for this account." : "Reading published packages…"));
        withPagination(page, paged);
        const ownedWorkspaces = workspacesFor(did);
        if (ownedWorkspaces.length)
            page.append(el("h2", "Workspaces"), workspaceRows(ownedWorkspaces, { open: openWorkspace, publisherLink }));
        replaceBrowse(page);
        if (pendingEditor === did && openEditor && account.editable(did)) {
            pendingEditor = undefined;
            openEditor();
        }
        loadDescriptions();
    }

    function settle(next, intent) {
        if (next) output.replaceChildren(next);
        output.removeAttribute("aria-busy");
        displayedSearch = location.search;
        for (const section of output.querySelectorAll(".qv-outline a")) {
            if (section.hash === location.hash) section.setAttribute("aria-current", "location");
            else section.removeAttribute("aria-current");
        }
        if (intent?.focus) root.querySelector(intent.focus)?.focus({ preventScroll: true });
        const plot = Number.isFinite(intent?.graphTop) && output.querySelector(".qv-network-plot");
        if (plot) {
            const top = window.scrollY + plot.getBoundingClientRect().top - intent.graphTop;
            window.scrollTo({ top, behavior: "instant" });
            history.replaceState({ ...history.state, x: window.scrollX, y: window.scrollY,
                graphTop: plot.getBoundingClientRect().top }, "");
        } else if (intent?.top !== undefined) {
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
        const origin = workspaceReference(query.get("workspace"));
        const context = origin?.did === item.did
            ? { uri: origin.uri, version: query.get("workspace_version") } : undefined;
        const localRoute = (version, module, section, view) => route(item.uri, version, module, section, view, context);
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
            navigate(localRoute(versions.value, next?.modules.includes(name) ? name : "", "", pane),
                ".qv-package-head select");
        };
        const head = el("div", null, "qv-package-head");
        const title = el("div", null, "qv-package-title");
        title.append(heading);
        head.append(title, versions);
        const install = el("div");
        const go = (path, hash) => localRoute(release.version, path, hash);
        const graphView = pane === "modules" || pane === "packages";
        const tabs = el("nav", null, "qv-views");
        tabs.setAttribute("aria-label", "Package views");
        const show = (label, mode, module) => {
            const a = link(label, localRoute(release.version, module, "", mode));
            if (graphView ? mode === pane : !mode) a.setAttribute("aria-current", "page");
            tabs.append(a);
        };
        show("Documentation", "", name);
        show("Module graph", "modules", release.modules.includes(name) ? name : "");
        show("Package graph", "packages", "");
        const meta = releaseDetails(item, release, publisherLink);
        const previous = output.querySelector(".qv-package");
        if (previous?.dataset.release === release.uri)
            meta.open = previous.querySelector(".qv-release").open;
        const back = link("‹ All packages", pathname);
        back.className = "qv-back";
        const description = packageMetadataEditor(item, release.version, {
            account, registry: client, signal,
            saved: record => {
                const metadata = metadataFields(record.value);
                editedMetadata.set(item.uri, metadata);
                update({ kind: "package", item: results.get(item.uri) ?? item });
            },
        });
        title.append(description.edit);
        function resumeDescription() {
            if (pendingDescription !== item.uri || !page.isConnected || !account.editableDescription(item.did)) return;
            pendingDescription = undefined;
            void description.open();
        }
        function present(render) {
            output.replaceChildren(page);
            render?.();
            settle(null, intent);
            resumeDescription();
        }
        page.append(back, head, label, description.element);
        const topics = el("ul", null, "qv-package-topics");
        topics.setAttribute("aria-label", "Package topics");
        page.append(topics);
        let shownTags;
        function updateMetadata() {
            const metadata = results.get(item.uri)?.metadata;
            description.paint(metadata?.description || "");
            if (shownTags === metadata?.tags) return;
            shownTags = metadata?.tags;
            topics.hidden = !shownTags?.length;
            topics.replaceChildren(...(shownTags ?? []).map(tag => {
                const row = el("li");
                row.append(link(tag.label, topicRoute(tag)));
                return row;
            }));
        }
        topics.hidden = true;
        const membership = el("nav", null, "qv-package-workspaces");
        membership.setAttribute("aria-label", "Workspaces containing this release");
        membership.hidden = true;
        page.append(membership, install, meta, tabs);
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
        let refreshGraph, installed, renderedMembership;
        view = () => {
            updateMetadata();
            resumeDescription();
            const grant = grants.get(item.uri);
            const state = grant ? "Official · " + grant.status : finished.get("official") ? "Community" : "Grant unverified";
            label.replaceChildren(state + " · ", publisherLink(item.did));
            const ref = grant ? item.name : "@" + item.did + "/" + item.name;
            if (installed !== ref) {
                installed = ref;
                install.replaceChildren(release.yanked ?
                    el("p", "Yanked release. A locked build can still use this version.") :
                    command("qvr add " + ref + "@" + release.version));
            }
            const memberships = workspacesFor(item.did).flatMap(work => {
                const pinned = work.versions.filter(candidate => candidate.members.some(member =>
                    member.uri === item.uri && member.version === release.version && verifyMember(member, item).release));
                const exact = context?.uri === work.uri ? pinned.find(candidate => candidate.version === context.version) : undefined;
                return pinned.length ? [{ work, version: exact || pinned[0] }] : [];
            });
            const key = JSON.stringify(memberships.map(({ work, version }) => [work.uri, version.version]));
            if (key !== renderedMembership) {
                renderedMembership = key;
                membership.hidden = !memberships.length;
                membership.replaceChildren(el("span", "Workspaces"), ...memberships.map(({ work, version }) =>
                    link((work.displayName || work.name) + " " + version.version, workspaceRoute(work.uri, version.version))));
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
                    memory: graphMemory.packages,
                    focus: node => route(node.uri, node.version, "", "", "packages"),
                    read: node => route(node.uri, node.version),
                    publisher: publisherName,
                    transition: takeTransition(intent),
                }, signal);
                present(view);
                return;
            }
            const docs = await getReader(release);
            if (signal.aborted) return;
            if (pane === "modules") {
                if (graphMemory.moduleKey !== release.uri) {
                    graphMemory.moduleKey = release.uri;
                    graphMemory.modules = {};
                }
                await graph.showModules(article, release, name, docs, parse, {
                    memory: graphMemory.modules,
                    focus: node => localRoute(release.version, node.name, "", "modules"),
                    read: node => go(node.name),
                    transition: takeTransition(intent),
                }, signal, navigate, present);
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
            present();
            window.quiversTypeset?.(content);
            void highlight(content, parse);
        } catch {
            if (signal.aborted) return;
            article.replaceChildren(el("p", "This file could not be read at the published commit. Choose another module or follow the publisher’s documentation under Dependencies and source."));
            present();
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
        if (catalogView === "workspaces") {
            const sources = ["workspace-backlinks", "workspace-relay"];
            const count = workspaceResults.size;
            status.textContent = sources.some(source => !finished.has(source)) ? "Looking for workspaces…" :
                sources.every(source => finished.get(source) === false) || workspaceFailures.size
                    ? "Some workspace repositories were unavailable." : count + (count === 1 ? " workspace." : " workspaces.");
        } else status.textContent = notes.join(" ");
        if (!selected) {
            if (workspace) {
                const item = workspaceResults.get(workspace.uri);
                if (item) replaceBrowse(workspacePage(item));
                else if (finished.has("selected-workspaces")) {
                    const unavailable = el("div");
                    unavailable.append(empty("This workspace is unavailable."), link("Browse workspaces", "?view=workspaces"));
                    replaceBrowse(unavailable);
                } else {
                    replaceBrowse(empty("Loading workspace…"));
                    return;
                }
            } else if (publisher) publisherPage(publisher);
            else listing();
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
        if (event.kind === "package") {
            const metadata = editedMetadata.get(event.item.uri);
            results.set(event.item.uri, metadata ? { ...event.item, metadata } : event.item);
            catalogDirty = true;
        }
        if (event.kind === "workspace") {
            const { item } = event;
            workspaceResults.set(item.uri, item);
            if (!workspacesByPublisher.has(item.did)) workspacesByPublisher.set(item.did, new Map());
            workspacesByPublisher.get(item.did).set(item.uri, item);
        }
        if (event.kind === "workspace-unavailable") workspaceFailures.add(event.did);
        if (event.kind === "grants") {
            firstGrantPage = true;
            catalogDirty = true;
            for (const grant of event.grants) grants.set(grant.uri, grant);
        }
        if (event.kind === "unavailable") failed.add(event.did);
        if (event.kind === "finish") finished.set(event.source, event.ok);
        schedule();
    }
    let lookup;
    search.oninput = () => {
        pageNumber = 1;
        clear.hidden = !search.value;
        resolvedSearch = null;
        lookup?.abort();
        const handle = handleName(search.value.trim().replace(/^@/, ""));
        if (handle) {
            lookup = new AbortController();
            const signal = AbortSignal.any([controller.signal, lookup.signal]);
            void resolveHandle(fetch, handle, signal).then(async did => {
                if (!did || await client.handle(did) !== handle || signal.aborted) return;
                resolvedSearch = did;
                schedule();
            }).catch(() => {});
        }
        schedule();
    };
    clear.onclick = () => {
        search.value = "";
        search.oninput();
        search.focus();
    };
    scope.onchange = sort.onchange = () => movePage(1);
    root.querySelector("[data-reload]").onclick = () => location.reload();
    function show(intent) {
        if (displayedSearch === location.search && !output.hasAttribute("aria-busy")) {
            settle(null, intent);
            return;
        }
        pageController?.abort();
        graphController?.abort();
        pageController = new AbortController();
        pageNumber = 1;
        editing = undefined;
        const ticket = ++selection;
        query = new URLSearchParams(location.search);
        selected = reference(query.get("package"));
        workspace = !selected && workspaceReference(query.get("workspace"));
        const did = query.get("publisher");
        publisher = !selected && !workspace && identity(did) ? did : null;
        catalogView = query.get("view");
        topic = !selected && !workspace && !publisher && !catalogView ? readTopic(query) : null;
        position = intent;
        root.dataset.view = selected ? "package" : workspace ? "workspace" : publisher ? "publisher" : topic ? "topic" : "catalogue";
        filters.hidden = Boolean(selected || workspace || publisher || topic);
        progress.hidden = filters.hidden;
        const publisherSearch = catalogView === "publishers";
        const workspaceSearch = catalogView === "workspaces";
        root.querySelector("[data-scope-label]").hidden = publisherSearch || workspaceSearch;
        root.querySelector("[data-sort-label]").hidden = publisherSearch || workspaceSearch;
        root.querySelector("[data-search-label]").textContent = publisherSearch ? "Find a publisher" :
            workspaceSearch ? "Find a workspace" : "Find a package";
        search.placeholder = publisherSearch ? "Handle or DID" :
            workspaceSearch ? "Workspace, member or publisher" : "Package, module or publisher";
        const current = publisher || publisherSearch ? "?view=publishers" : workspace || workspaceSearch ? "?view=workspaces" :
            !selected && catalogView === "graph" ? "?view=graph" : "?";
        for (const a of tabs.querySelectorAll("a")) {
            if ((a.search || "?") === current) a.setAttribute("aria-current", "page");
            else a.removeAttribute("aria-current");
        }
        view = undefined;
        finished.delete("selected");
        finished.delete("selected-workspaces");
        finished.delete("selected-packages");
        output.setAttribute("aria-busy", "true");
        if (selected && !output.hasChildNodes())
            output.append(el("p", "Loading package…", "qv-empty"));
        if (publisher && !profiles.has(publisher)) {
            const did = publisher;
            void client.profile(did).then(record => profiles.set(did, { record }))
                .catch(() => profiles.set(did, { error: true })).finally(schedule);
        }
        const owner = publisher || workspace?.did || selected?.did;
        if (owner) {
            void client.workspaces(owner).then(items => items.forEach(item => update({ kind: "workspace", item })))
                .catch(() => workspaceFailures.add(owner)).finally(() => {
                    if (selection === ticket) update({ kind: "finish", source: "selected-workspaces", ok: true });
                });
            if (publisher || workspace || (selected && !results.has(selected.uri))) {
                void client.publisher(owner).then(items => items.forEach(item => update({ kind: "package", item })))
                    .catch(() => failed.add(owner)).finally(() => {
                        if (selection === ticket) {
                            finished.set("selected-packages", true);
                            update({ kind: "finish", source: "selected", ok: true });
                        }
                    });
            }
        }
        schedule();
    }
    const currentPlot = () => output.querySelector(".qv-network-plot");
    function graphPosition(plot, url) {
        if (!plot) return;
        const page = plot.closest(".qv-package");
        const pane = plot.dataset.graph ?? (page ? "packages" : "graph");
        const params = url.searchParams;
        if (params.get("view") !== pane) return;
        if (pane === "modules") {
            const current = new URLSearchParams(displayedSearch);
            const version = params.get("version");
            if (params.get("package") !== current.get("package") ||
                (version && !page.dataset.release.endsWith(":" + version))) return;
        }
        return captureGraph(plot);
    }

    function navigate(href, focus) {
        const top = window.scrollY;
        const plot = currentPlot();
        const url = new URL(href, location.href);
        const graph = graphPosition(plot, url);
        if (url.href !== location.href) {
            // Material stores scroll coordinates on each history entry.
            const offset = { x: window.scrollX, y: top };
            history.replaceState({ ...offset, graphTop: plot?.getBoundingClientRect().top }, "");
            history.pushState(href.includes("#qvr-doc-") ? null : offset, "", href);
        }
        show({ top: location.hash.startsWith("#qvr-doc-") ? undefined : top, focus, graph, graphTop: graph?.top });
    }
    root.addEventListener("click", event => {
        const a = event.target.closest("a");
        if (!a || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey ||
            event.shiftKey || a.hasAttribute("target")) return;
        if (!a.hasAttribute("href") || a.origin !== location.origin || a.pathname !== pathname) return;
        if (a.hash && !a.hash.startsWith("#qvr-doc-")) return;
        const href = a.search + a.hash || pathname;
        event.preventDefault();
        event.stopPropagation();
        let focus;
        if (!event.detail) {
            if (a.closest(".qv-views")) focus = ".qv-views [aria-current]";
            else if (a.closest(".qv-modules")) focus = ".qv-modules [aria-current]";
            else if (a.closest(".qv-package-topics")) focus = ".qv-topic-heading h1";
            else if (a.matches(".qv-node, .qv-node-link")) focus = ".qv-center";
            else if (a.closest(".qv-index-views")) focus = ".qv-index-views [aria-current]";
            else if (href.startsWith("?publisher=")) focus = ".qv-publisher h1";
            else if (href.startsWith("?workspace=")) focus = ".qv-workspace h1";
            else if (href === "?view=workspaces") focus = ".qv-workspace-list a";
            else if (href === pathname) focus = ".qv-catalog a";
            else if (!href.includes("#qvr-doc-")) focus = ".qv-package-head h1";
        }
        navigate(href, focus);
    }, { capture: true, signal: controller.signal });
    root.addEventListener("quivers:history", event => {
        if (location.pathname !== pathname) return;
        event.preventDefault();
        show({ top: event.detail?.y ?? (location.hash ? undefined : 0), graphTop: event.detail?.graphTop,
            graph: graphPosition(currentPlot(), new URL(location.href)) });
    }, { signal: controller.signal });
    const account = indexAccount({ root, registry: client, load: oauth, publisherRoute, packageRoute: route, navigate, signal,
        changed: target => {
            editing = undefined;
            pendingEditor = target?.collection === PROFILE ? target.did : undefined;
            pendingDescription = target?.collection === METADATA ? target.uri : undefined;
            schedule();
        } });
    show();
    void client.scan(update);
    void client.scanWorkspaces(update);
    return () => {
        pageController?.abort();
        graphController?.abort();
        controller.abort();
        document.body.classList.remove("qv-index-active");
        cancelAnimationFrame(frame);
        history.scrollRestoration = restoration;
    };
}
