import { avatarIcon, editButton, el, packageLabel, timestamp } from "./dom.js";
import { highlight, syntaxClient } from "./highlight.js";
import { registry, reference, workspaceReference, publicURL, identity, handleName, resolveHandle, metadataFields, packageTopicLabel, packageTopicURI, PROFILE, METADATA,
    INDEX, SUCCESSION, DERIVATION, WORKSPACE_DERIVATION, ENDORSEMENT, REVOCATION } from "./catalog.js";
import { evaluateClaims, parseClaims, parseEvidence, provenanceGraph, recordView } from "./provenance.js";
import { edgeDetails, labelEdges, packageHistory, provenancePane, sourceModules,
    workspaceGraph, workspaceProvenance } from "./provenance-view.js";
import { verifyMember, workspaceRelease, workspaceRows } from "./workspace-view.js";
import { empty, pageSlice, pagination, packageGroupRows, packageRows, publisherRows, editProfile } from "./browse.js";
import { installName, officialStanding, standingLabel } from "./official.js";
import { latestRelease, packageConnections, packageGroups, packageOrder, profileFields } from "./discovery.js";
import { indexAccount } from "./account.js";
import { saveProfile } from "./profile.js";
import { packageMetadataEditor } from "./package-metadata.js";
import { exampleNavigation, moduleList } from "./examples-view.js";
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

function workspaceRoute(uri, version, name, section) {
    const query = new URLSearchParams({ workspace: uri });
    if (version) query.set("version", version);
    if (name) query.set("module", name);
    return "?" + query + (section ? "#qvr-doc-" + encodeURIComponent(section) : "");
}

function documentNavigation(label, name, go) {
    const nav = el("nav", null, "qv-modules");
    nav.setAttribute("aria-label", label);
    for (const [path, title] of [["", "Readme"], ["CHANGELOG.md", "Changelog"]]) {
        const entry = link(title, go(path));
        if (name === path) entry.setAttribute("aria-current", "page");
        nav.append(entry);
    }
    return nav;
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
    const value = el("code", text);
    const copy = el("button", "Copy");
    copy.type = "button";
    copy.setAttribute("aria-label", "Copy " + text);
    copy.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(value.textContent);
            copy.textContent = "Copied";
        } catch {
            copy.textContent = "Select the command to copy";
        }
    });
    box.append(value, copy);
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

function releaseDetails(item, release, publisherLink, history) {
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
        requirement.append(link(publisher.name, route(dependency.package, dependency.minimum)),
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
    if (release.subdir) field("Directory", release.subdir, true);
    field("Commit", release.commit, true);
    // A version of a lineage names the publication that published it, and
    // any within-version republication with the same content.
    if (release.publisher && release.publisher !== item.did) {
        pins.append(el("dt", "Published by"), el("dd"));
        pins.lastElementChild.append(publisherLink(release.publisher));
    }
    if (release.createdAt) {
        const published = el("dd");
        published.append(timestamp(release.createdAt));
        pins.append(el("dt", "Published"), published);
    }
    field("Version record", release.uri, true);
    field("Record CID", release.cid, true);
    for (const pair of release.pairs ?? []) {
        const republication = el("dd", null, "qv-republication");
        const publisher = el("div");
        publisher.append(publisherLink(pair.publisher));
        if (pair.createdAt) publisher.append(timestamp(pair.createdAt));
        republication.append(publisher, el("code", pair.uri));
        pins.append(el("dt", "Republished by"), republication);
    }
    sources.append(resources, pins);
    body.append(dependencies, sources);
    if (release.data?.length) body.append(releaseData(release.data));
    body.append(history);
    details.append(el("summary", "Dependencies and source"), body);
    return details;
}

function moduleContents(sections, changelog) {
    // A leading document title is already printed above its section content.
    const headings = sections[0]?.level === 1 && (sections.length === 1 || sections[1].level > 1)
        ? sections.slice(1) : sections;
    if (!headings.length) return null;

    const details = el("details", null, "qv-outline");
    details.open = true;
    const title = changelog ? "Versions" : "On this page";
    const label = el("summary", title);
    const navigation = el("nav");
    navigation.setAttribute("aria-label", title);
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
    const results = new Map(), grants = new Map(), workspaceGrants = new Map(), failed = new Set(), finished = new Map();
    const editedMetadata = new Map();
    const graphMemory = { catalog: {}, packages: {}, provenance: {}, workspaces: {}, moduleKey: "", modules: {} };
    const workspaceResults = new Map(), workspacesByPublisher = new Map(), workspaceFailures = new Set();
    const handles = new Map(), summaries = new Map(), profiles = new Map(), readers = new Map();
    let query, selected, workspace, publisher, topic, catalogView, selection = 0, pageController, position, displayedSearch;
    let pageNumber = 1, editing, resumeManagement, pendingEditor, pendingDescription, graphController, resolvedSearch = null;
    let drawCatalogGraph, workspaceGraphOpen = false, workspaceGraphController;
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
    // Provenance records by repository, and the index's attestations. The
    // claims are evaluated together whenever a record arrives.
    const provenanceRecords = new Map(), requestedRepositories = new Set();
    let indexAttestations = [], provenanceDirty = true, provenanceState;
    function provenance() {
        if (provenanceDirty) {
            const items = [...results.values()];
            const claims = [];
            const evidence = { endorsements: [], revocations: [], attestations: parseEvidence(INDEX, indexAttestations).attestations };
            for (const [did, records] of provenanceRecords) {
                claims.push(...parseClaims(did, [SUCCESSION, DERIVATION, WORKSPACE_DERIVATION].flatMap(c => records[c] ?? [])));
                const parsed = parseEvidence(did, [ENDORSEMENT, REVOCATION].flatMap(c => records[c] ?? []));
                evidence.endorsements.push(...parsed.endorsements);
                evidence.revocations.push(...parsed.revocations);
            }
            const view = recordView(items, [...workspaceResults.values()]);
            const evaluated = evaluateClaims(claims, evidence, { indexes: [INDEX], view, packages: items });
            const joined = evaluated.lineages;
            provenanceState = { view, results: evaluated.results, lineages: joined,
                lineageOf: uri => joined.byURI.get(uri)?.head.uri ?? uri };
            provenanceDirty = false;
        }
        return provenanceState;
    }
    // Read a repository a claim names: its packages and its provenance.
    function readRepository(did) {
        if (requestedRepositories.has(did) || !identity(did)) return;
        requestedRepositories.add(did);
        void client.publisher(did).then(items => items.forEach(item => update({ kind: "package", item }))).catch(() => {});
        void client.provenance(did).then(records => update({ kind: "provenance", did, records })).catch(() => {});
    }
    // The parties of every claim about a package are read, so that their
    // endorsements and records can establish it.
    function readParties(uri) {
        const { results: claims } = provenance();
        for (const { claim } of claims.values()) {
            const publications = claim.kind === "succession" ? [claim.predecessor.uri, claim.successor.uri] :
                claim.kind === "derivation" ? [...claim.sources, ...claim.targets].map(item => item.publication) :
                    [claim.target, ...claim.sources].map(item => item.publication);
            if (!publications.includes(uri)) continue;
            for (const did of [claim.author, ...claim.parties]) readRepository(did);
        }
    }
    let official;
    function standing() {
        official ??= officialStanding(grants, workspaceGrants, workspaceResults, [...provenance().results.values()]);
        return official;
    }
    const workspaceStanding = uri => standing().workspaces.get(uri)?.status;
    function lineageItem(lineage, base) {
        const head = base.get(lineage.head.uri) ?? lineage.head;
        const grant = lineage.publications.map(publication => base.get(publication.uri)).find(item => item?.status);
        return { ...head, status: grant?.status, versions: lineage.versions, lineage };
    }
    // One item per lineage: the head carries every version of the package.
    function pageItem(uri) {
        const lineage = provenance().lineages.byURI.get(uri);
        if (!lineage || lineage.publications.length < 2 || lineage.head.uri !== uri) return results.get(uri);
        return lineageItem(lineage, new Map([...results].map(([key, item]) =>
            [key, { ...item, status: standing().packages.get(key)?.status }])));
    }
    function catalog() {
        if (catalogDirty) {
            const { packages } = standing();
            const base = new Map([...results].map(([uri, item]) => [uri, { ...item, status: packages.get(uri)?.status }]));
            // A granted name waits for its publisher's repository. Once that
            // has been read, a package it does not hold is not listed.
            for (const [uri, grant] of grants)
                if (!base.has(uri) && !provenanceRecords.has(grant.did)) base.set(uri, grant);
            const { lineages: joined, lineageOf } = provenance();
            catalogItems = [...base.values()].flatMap(item => {
                const lineage = joined.byURI.get(item.uri);
                if (!lineage || lineage.publications.length < 2) return [item];
                return lineage.head.uri === item.uri ? [lineageItem(lineage, base)] : [];
            });
            catalogNodes = packageConnections(catalogItems, lineageOf);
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

    // Records can arrive after the documentation. Change only the marked
    // anchors, preserving the rendered article and keyboard focus.
    function workspaceAnchors(content, docs, publication, context, signal) {
        const links = Array.from(content.querySelectorAll("a[data-qv-relative]"), a => ({ a }));
        if (!links.length) return;
        return () => {
            const resolve = docs.workspaceLinks(publication, workspacesFor(publication.did), context, results);
            for (const link of links) {
                const { a } = link;
                const target = resolve?.(a.dataset.qvRelative);
                const key = JSON.stringify([target?.workspace, target?.pin?.uri, target?.pin?.cid]);
                if (key === link.key) continue;
                link.key = key;
                a.removeAttribute("href");
                if (!target) continue;
                const { workspace, pkg, pin, document, section } = target;
                if (!pin) {
                    a.href = workspaceRoute(workspace.uri, workspace.version, document === "README.md" ? "" : document, section);
                    continue;
                }
                const follow = module => {
                    if (signal.aborted || link.key !== key || module === null) return;
                    a.href = route(pkg.uri, pin.version, module, section, "", workspace);
                };
                if (document === "README.md") follow("");
                else if (document === "CHANGELOG.md") follow(document);
                else void getReader(pin).then(reader => follow(reader.destination(document))).catch(() => {});
            }
        };
    }

    // A row describes its package by the selected release's qvr.toml, else its
    // metadata record, else its README. Only rendered rows read a manifest,
    // and a README only when neither describes the package. Fetch a bounded
    // set concurrently.
    const pendingDescriptions = new Map();
    let liveDescriptions = 0;
    function loadDescriptions() {
        while (!signal.aborted && liveDescriptions < 4 && pendingDescriptions.size) {
            const [key, { release, recorded }] = pendingDescriptions.entries().next().value;
            pendingDescriptions.delete(key);
            liveDescriptions++;
            const known = summaries.get(key);
            void getReader(release).then(async docs => {
                known.manifest = docs.catalog.description;
                if (!known.manifest && !recorded()) known.readme = await docs.readme();
            }).catch(() => {
                known.manifest ??= "";
                known.readme ??= "";
            }).finally(() => {
                known.loading = false;
                liveDescriptions--;
                schedule();
                loadDescriptions();
            });
        }
    }

    function summary(item, release) {
        const recorded = () => results.get(item.uri)?.metadata?.description || item.metadata?.description || "";
        if (!summaries.has(release.uri)) summaries.set(release.uri, {});
        const known = summaries.get(release.uri);
        if (!known.loading && (known.manifest === undefined || (!known.manifest && !recorded() && known.readme === undefined))) {
            known.loading = true;
            pendingDescriptions.set(release.uri, { release, recorded });
        }
        return known.manifest || recorded() || known.readme || "";
    }

    function versionState(item) {
        return failed.has(item.did) || finished.has("official") ? "Unavailable" : "Loading…";
    }

    function rowOptions(nodes) {
        return { nodes, summary, publisherLink, versionState, open: item => link(item.name, route(item.uri)),
            openWorkspace, workspace: uri => workspaceResults.get(uri) };
    }

    // A publisher as prose names it: its handle without the at sign, or its DID.
    function accountName(did) {
        return publisherName(did).replace(/^@/, "");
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
        const replacement = Array.from(output.querySelectorAll("a, button, select, summary, [tabindex]")).find(candidate =>
            candidate.tagName === active.tagName && candidate.getAttribute("href") === active.getAttribute("href") &&
            candidate.textContent === active.textContent && !candidate.disabled &&
            candidate.getAttribute("aria-label") === active.getAttribute("aria-label"));
        replacement?.focus({ preventScroll: true });
    }

    const workspaceOrder = (a, b) => (a.displayName || a.name).localeCompare(b.displayName || b.name) ||
        a.did.localeCompare(b.did) || a.name.localeCompare(b.name);
    const workspacesFor = did => [...(workspacesByPublisher.get(did)?.values() ?? [])].sort(workspaceOrder);
    const openWorkspace = (item, release) => link(item.displayName || item.name, workspaceRoute(item.uri, release?.version));

    function showDocument(article, release, documentation) {
        const content = el("div", null, "qv-prose");
        // The renderer escapes raw HTML and code, blocks embeds and rewrites links.
        content.innerHTML = documentation.html;
        const source = link("View source at " + release.commit.slice(0, 10), documentation.url);
        source.className = "qv-doc-source";
        const contents = moduleContents(documentation.sections, documentation.changelog);
        article.replaceChildren(source);
        if (contents) article.append(contents);
        article.append(content);
        return content;
    }

    function enhanceDocument(content, signal) {
        window.quiversTypeset?.(content);
        void highlight(content, parse);
        if (content.querySelector("[data-qv-mermaid]")) {
            void import("./diagrams.js").then(({ renderDiagrams }) => renderDiagrams(content, signal)).catch(() => {
                // The Markdown reader already displays the diagram source.
            });
        }
    }

    // Catalog records can arrive in any order. Reuse the article while the
    // surrounding workspace facts and the verified member links settle.
    let workspaceDoc;
    async function readWorkspace(state, item, release, name, go) {
        const { article } = state;
        const signal = pageController.signal;
        try {
            const docs = await getReader(release);
            if (signal.aborted || workspaceDoc !== state) return;
            const page = await docs.open(name, go);
            if (signal.aborted || workspaceDoc !== state) return;
            const content = showDocument(article, release, page);
            state.refresh = workspaceAnchors(content, docs, item, null, signal);
            state.refresh?.();
            enhanceDocument(content, signal);
            if (location.hash.startsWith("#qvr-doc-")) settle(null, position);
        } catch {
            if (signal.aborted || workspaceDoc !== state) return;
            article.replaceChildren(empty("This file could not be read at the published workspace commit."));
        }
    }

    function manageRoute(action, subject) {
        return "?" + new URLSearchParams({ view: "manage", action, subject });
    }
    function workspacePage(item) {
        const version = query.get("version");
        const release = version ? item.versions.find(candidate => candidate.version === version) : item.versions[0];
        // An earlier release installs at its own versions.
        const at = version => release === item.versions[0] ? "" : "@" + version;
        if (!release) {
            const unavailable = el("div");
            unavailable.append(empty("This workspace version is unavailable."), openWorkspace(item));
            return replaceBrowse(unavailable);
        }
        const state = provenance();
        const context = {
            name: accountName, workspaceRoute, packageRoute: (uri, version) => route(uri, version),
        };
        const section = workspaceProvenance(item, release, state, context);
        const previous = output.querySelector(".qv-workspace");
        const name = query.get("module") || "";
        const go = (path, hash) => workspaceRoute(item.uri, release.version, path, hash);
        if (workspaceDoc?.cid !== release.cid) {
            const article = el("section", null, "qv-package-doc");
            article.append(empty("Loading workspace documentation…"));
            workspaceDoc = { article, cid: release.cid };
            void readWorkspace(workspaceDoc, item, release, name, go);
        }
        workspaceDoc.refresh?.();
        const focused = workspaceDoc.article.contains(document.activeElement) && document.activeElement;
        const page = workspaceRelease(item, release, {
            navigation: documentNavigation("Workspace documentation", name, go),
            article: workspaceDoc.article, documentFirst: Boolean(name), summary,
            provenance: section,
            sourcesOpen: previous?.dataset.release === release.uri && previous.querySelector(".qv-release")?.open,
            graphOpen: workspaceGraphOpen,
            toggleGraph: open => { workspaceGraphOpen = open; },
            graph: section && (async container => {
                workspaceGraphController?.abort();
                workspaceGraphController = new AbortController();
                const signal = AbortSignal.any([pageController.signal, workspaceGraphController.signal]);
                const { showWorkspaceGraph } = await import("./graph.js");
                if (signal.aborted) return;
                showWorkspaceGraph(container, workspaceGraph(item, release, state, context), {
                    memory: graphMemory.workspaces,
                    focus: node => node.href,
                    read: () => workspaceRoute(item.uri, release.version),
                    publisher: publisherName,
                }, signal, node => edgeDetails(node, state.results, provenanceContext(state)));
            }),
            anchor: link, publisherLink, finished: finished.has("selected-packages"),
            read: finished.has("selected-packages") && !failed.has(item.did),
            official: Boolean(workspaceStanding(item.uri)),
            standing: workspaceStanding(item.uri) || finished.get("official") ? standingLabel(workspaceStanding(item.uri)) : "Grant unverified",
            install: command("qvr add --workspace " +
                installName(item, workspaceStanding(item.uri), accountName(item.did)) + at(release.version)),
            memberInstall: member => command("qvr add " +
                installName(member, standing().packages.get(member.uri)?.status, accountName(member.did)) + at(member.version)),
            packageRecord: uri => results.get(uri),
            memberLink: (member, owner, version) =>
                link(member.name, route(member.uri, member.version, "", "", "", { uri: owner.uri, version: version.version })),
            changeVersion: version => navigate(workspaceRoute(item.uri, version, name), ".qv-workspace-head select"),
        });
        if (account.session()?.sub === item.did)
            page.querySelector(".qv-workspace-head > div").append(link("Manage workspace", manageRoute("workspace", item.uri)));
        loadDescriptions();
        replaceBrowse(page);
        if (focused) focused.focus({ preventScroll: true });
    }

    // A file a derivation names, at its commit.
    function fileURL(file) {
        const url = publicURL(file.git);
        if (url?.hostname === "github.com" || url?.hostname === "tangled.org")
            return url.origin + url.pathname.replace(/\.git$/, "").replace(/\/$/, "") + "/blob/" + file.commit + "/" +
                file.path.split("/").map(encodeURIComponent).join("/");
        return url?.href;
    }

    function provenanceContext(state) {
        return {
            name: accountName, view: state.view, fileURL, manageRoute, actor: () => account.session()?.sub,
            moduleRoute: target => route(target.publication, target.version, "", "", "modules") + "&sources=1",
        };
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
            container.append(matching.length ? workspaceRows(page.items, { open: openWorkspace, publisherLink, standing: workspaceStanding }) :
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
            // A lineage matches through any of its publications.
            const publicationsOf = item => item.lineage?.publications.map(publication => results.get(publication.uri) ?? publication) ?? [item];
            const list = available.filter(item =>
                (scope.value === "all" || (scope.value === "official") === Boolean(item.status)) &&
                (!needle || publicationsOf(item).some(publication => nameMatches(publication.did) || [
                    publication.name, publication.metadata?.description || "", ...(latestRelease(item)?.modules ?? []),
                    ...(publication.metadata?.tags ?? []).flatMap(tag => [tag.label, tag.uri || ""]),
                ].some(value => value.toLowerCase().includes(needle))))).sort(packageOrder(nodes, sort.value));
            if (catalogView === "graph") drawGraph = graphListing(container, list, nodes);
            else if (list.length) {
                // Ranked by dependents, packages keep one sequence across workspaces.
                const ranked = sort.value === "used";
                const page = pageSlice(ranked ? list : packageGroups(list).flatMap(group => group.items), pageNumber);
                container.append(ranked ? packageRows(page.items, rowOptions(nodes)) :
                    packageGroupRows(packageGroups(page.items), rowOptions(nodes)));
                withPagination(container, page);
                container.append(el("p", "Used by counts direct dependents in the discovered index.", "qv-count-note"));
            } else {
                const message = !finished.has("official") && !grants.size && !workspaceGrants.size ? "Reading the official index…" :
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
            const state = provenance();
            render(graph, { ...center, release: exactRelease }, nodes, {
                memory: graphMemory.catalog,
                focus: node => graphRoute(node.uri, node.version),
                read: node => route(node.uri, node.version),
                publisher: publisherName,
                transition: takeTransition(intent),
                lineageOf: state.lineageOf,
                provenance: (item, release) => {
                    const graph = labelEdges(provenanceGraph(item, release, { lineages: state.lineages, records: state.view },
                        state.results), state.results, accountName);
                    // Derived packages are catalog nodes through their lineage
                    // heads; another publication of the center's own lineage
                    // is not, so it opens that publication's page.
                    for (const [side, nodes] of Object.entries(graph.sides)) for (const node of nodes) {
                        if (node.kind === "file") node.href = fileURL(node.file);
                        else if (side === "same-package") node.href = route(node.uri, node.version, "", "", "provenance");
                        else node.uri = state.lineageOf(node.uri);
                    }
                    return graph;
                },
                inspect: node => edgeDetails(node, state.results, provenanceContext(state)),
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
        const paged = pageSlice(packageGroups(releases).flatMap(group => group.items), pageNumber);
        page.append(releases.length ? packageGroupRows(packageGroups(paged.items), rowOptions(nodes)) :
            empty(finished.has("selected") ? "No published packages found for this account." : "Reading published packages…"));
        withPagination(page, paged);
        const ownedWorkspaces = workspacesFor(did);
        if (ownedWorkspaces.length)
            page.append(el("h2", "Workspaces"), workspaceRows(ownedWorkspaces, { open: openWorkspace, publisherLink, standing: workspaceStanding }));
        replaceBrowse(page);
        if (pendingEditor === did && openEditor) {
            pendingEditor = undefined;
            openEditor();
        }
        loadDescriptions();
    }

    function settle(next, intent) {
        if (next) output.replaceChildren(next);
        output.removeAttribute("aria-busy");
        displayedSearch = location.search;
        let hash = location.hash;
        if (hash.startsWith("#qvr-doc-") && hash.includes("---")) {
            const release = Array.from(output.querySelectorAll("[data-qv-github]"))
                .find(heading => "#qvr-doc-" + heading.dataset.qvGithub === hash);
            if (release) hash = "#" + release.id;
        }
        for (const section of output.querySelectorAll(".qv-outline a")) {
            if (section.hash === hash) section.setAttribute("aria-current", "location");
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
        } else if (hash.startsWith("#qvr-doc-")) {
            let id;
            try { id = decodeURIComponent(hash.slice(1)); }
            catch { return; }
            const section = document.getElementById(id);
            if (section && output.contains(section)) section.scrollIntoView({ block: "start" });
        }
    }

    // A lineage, its successions and the claims about a release decide what
    // the page shows; when they change, the page is drawn again.
    function provenanceSignature(item) {
        const state = provenance();
        const lineage = state.lineages.byURI.get(item.uri);
        const claims = [...state.results.values()].filter(({ claim }) => claim.kind === "succession" &&
            (claim.predecessor.uri === item.uri || claim.successor.uri === item.uri)).map(({ claim, state }) => [claim.uri, state]);
        return JSON.stringify([lineage?.publications.map(p => p.uri), lineage?.versions.map(v => [v.uri, v.pairs.length]),
            [...(lineage?.orphans.values() ?? [])].flat().map(v => v.uri), claims]);
    }
    let renders = 0;
    async function detail(item) {
        const ticket = selection;
        const render = ++renders;
        const signal = pageController.signal;
        const signature = provenanceSignature(item);
        const lineage = provenance().lineages.byURI.get(item.uri);
        const joined = lineage && lineage.publications.length > 1;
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
        const heading = el("h1");
        heading.append(packageLabel(item.name));
        heading.tabIndex = -1;
        const label = el("p", "", "qv-identity");
        const versions = el("select");
        versions.setAttribute("aria-label", "Package version");
        for (const v of item.versions) {
            const option = el("option", v.version + (v.yanked ? " (yanked)" : ""));
            option.value = v.version;
            option.selected = release === v;
            versions.append(option);
        }
        versions.onchange = () => {
            const next = item.versions.find(v => v.version === versions.value);
            const document = name === "CHANGELOG.md" || next?.modules.includes(name) ? name : "";
            navigate(localRoute(versions.value, document, "", pane), ".qv-package-head select");
        };
        const head = el("div", null, "qv-package-head");
        const title = el("div", null, "qv-package-title");
        title.append(heading);
        head.append(title, versions);
        const install = el("div");
        const go = (path, hash) => localRoute(release.version, path, hash);
        const graphView = pane === "modules" || pane === "packages" || pane === "provenance";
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
        show("Provenance", "provenance", "");
        const history = el("div", null, "qv-release-history");
        const meta = releaseDetails(item, release, publisherLink, history);
        const previous = output.querySelector(".qv-package");
        if (previous?.dataset.release === release.uri)
            meta.open = previous.querySelector(".qv-release").open;
        const back = link("‹ All packages", pathname);
        back.className = "qv-back";
        const docsPromise = getReader(release);
        const description = packageMetadataEditor(item, release.version, {
            account, registry: client, signal, release: () => docsPromise,
            saved: record => {
                const metadata = metadataFields(record.value);
                editedMetadata.set(item.uri, metadata);
                update({ kind: "package", item: results.get(item.uri) ?? item });
            },
        });
        title.append(description.edit);
        function resumeDescription() {
            if (pendingDescription !== item.uri || !page.isConnected) return;
            pendingDescription = undefined;
            if (!account.editableDescription(item.did) && query.get("edit") !== "metadata") return;
            void description.open();
        }
        function present(draw) {
            if (render !== renders) return;
            output.replaceChildren(page);
            // A narrow row of views scrolls; keep the current view in sight.
            const current = tabs.querySelector("[aria-current]");
            if (current && tabs.scrollWidth > tabs.clientWidth)
                tabs.scrollLeft = current.offsetLeft - tabs.offsetLeft - (tabs.clientWidth - current.offsetWidth) / 2;
            draw?.();
            settle(null, intent);
            resumeDescription();
        }
        const manage = link("Manage release", manageRoute("release", release.uri));
        title.append(manage);
        page.append(back, head, label, description.element);
        const topics = el("ul", null, "qv-package-topics");
        topics.setAttribute("aria-label", "Package topics");
        page.append(topics);
        // The release's qvr.toml describes the package before the metadata
        // record does; nothing is shown until the manifest has been read.
        let shownTags, sourceCatalog, examples;
        function updateMetadata() {
            const metadata = results.get(item.uri)?.metadata;
            manage.hidden = account.session()?.sub !== item.did;
            description.paint(sourceCatalog === undefined ? "" : sourceCatalog?.description || metadata?.description || "");
            examples?.refresh();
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
        page.append(membership, install, meta);
        page.append(tabs);
        if (!graphView) {
            const navigation = documentNavigation("Published modules", name, go);
            const options = { docs: docsPromise, current: name, href: go, signal };
            if (release.modules.length) navigation.append(moduleList({ ...options, modules: release.modules }));
            // An example the examples group does not list is still named here.
            const unlisted = name.startsWith("examples/") && el("span", "Example · " + name.slice("examples/".length));
            if (unlisted) {
                unlisted.setAttribute("aria-current", "page");
                navigation.append(unlisted);
            }
            examples = exampleNavigation({
                ...options,
                recorded: () => results.get(item.uri)?.metadata?.examples,
                shown: names => { if (unlisted) unlisted.hidden = names.some(example => "examples/" + example + ".qvr.md" === name); },
            });
            page.append(navigation, examples.element);
        }
        page.append(article);
        let refreshGraph, refreshProvenance, refreshLinks, installed, renderedMembership, renderedHistory, renderedHistoryKey;
        // The publication that published the selected release: a lineage
        // lists releases of its predecessors beside the head's own.
        const publication = results.get(release.publication ?? item.uri) ?? item;
        view = () => {
            if (render !== renders) return;
            if (provenanceSignature(item) !== signature && results.has(item.uri)) {
                void detail(pageItem(item.uri));
                return;
            }
            updateMetadata();
            resumeDescription();
            // A handle that resolved before the page was attached names its
            // publisher links here.
            for (const node of page.querySelectorAll("[data-publisher]")) node.textContent = publisherName(node.dataset.publisher);
            const status = standing().packages.get(item.uri)?.status ?? item.status;
            label.replaceChildren((status || finished.get("official") ? standingLabel(status) : "Grant unverified") + " · ",
                publisherLink(item.did));
            const state = provenance();
            // Rebuild the facts when records or their account names change.
            const source = publicURL(results.get(item.uri)?.metadata?.source);
            const historyKey = JSON.stringify([[...handles], source?.href]);
            if (state !== renderedHistory || historyKey !== renderedHistoryKey) {
                renderedHistory = state;
                renderedHistoryKey = historyKey;
                const section = packageHistory(item, release, state, {
                    name: accountName, fileURL,
                    graphRoute: localRoute(release.version, "", "", "provenance"),
                    packageRoute: (uri, version) => route(uri, version), workspaceRoute,
                });
                const developed = source && el("p", "Developed in ");
                if (developed) developed.append(link(source.host + source.pathname.replace(/\/$/, ""), source.href));
                history.replaceChildren(...[developed, section].filter(Boolean));
            }
            // A predecessor's page installs the package where it moved.
            const moved = joined && lineage.head.uri !== item.uri ? pageItem(lineage.head.uri) : undefined;
            const target = moved ?? item;
            const ref = installName(target, moved ? moved.status : status, accountName(target.did));
            const version = moved ? (moved.versions.find(v => !v.yanked) ?? moved.versions[0]).version : release.version;
            if (installed !== ref + "@" + version) {
                installed = ref + "@" + version;
                if (release.yanked && !moved) {
                    install.replaceChildren(el("p", "Yanked release. A locked build can still use this version."));
                } else {
                    const value = "qvr add " + installed;
                    const code = install.querySelector("code");
                    if (code) {
                        code.textContent = value;
                        install.querySelector("button").setAttribute("aria-label", "Copy " + value);
                    } else install.replaceChildren(command(value));
                }
            }
            const memberships = workspacesFor(publication.did).flatMap(work => {
                const pinned = work.versions.filter(candidate => candidate.members.some(member =>
                    member.uri === publication.uri && member.version === release.version && verifyMember(member, publication).release));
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
            refreshLinks?.();
            refreshProvenance?.(provenance());
            if (refreshGraph) {
                const sources = ["official", "relay", "backlinks"];
                const incomplete = failed.size || sources.some(s => finished.get(s) === false);
                refreshGraph(!sources.every(s => finished.has(s)) ? " Looking for more dependents…" :
                    incomplete ? " Some publisher records were unavailable." : "");
            }
        };
        view();
        void docsPromise.then(docs => docs.catalog, () => null).then(catalog => {
            if (signal.aborted || render !== renders) return;
            sourceCatalog = catalog;
            updateMetadata();
        });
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
                    lineageOf: provenance().lineageOf,
                }, signal);
                present(view);
                return;
            }
            if (pane === "provenance") {
                const transition = takeTransition(intent);
                refreshProvenance = provenancePane(article, item, release, { ...provenanceContext(provenance()), signal },
                    (container, diagram, drawSignal, inspect) => graph.showProvenance(container, diagram, {
                        memory: graphMemory.provenance,
                        focus: node => route(node.uri, node.version, "", "", "provenance"),
                        read: node => route(node.uri, node.version),
                        publisher: publisherName,
                        transition,
                    }, drawSignal, inspect));
                present(view);
                return;
            }
            const docs = await docsPromise;
            if (signal.aborted) return;
            if (pane === "modules") {
                if (graphMemory.moduleKey !== release.uri) {
                    graphMemory.moduleKey = release.uri;
                    graphMemory.modules = {};
                }
                // "Open as module graph" from a derivation turns the sources on.
                if (query.get("sources") === "1") {
                    graphMemory.modules.enabled ??= new Set(["outgoing", "incoming"]);
                    graphMemory.modules.enabled.add("sources");
                }
                await graph.showModules(article, release, name, docs, parse, {
                    memory: graphMemory.modules,
                    focus: node => localRoute(release.version, node.name, "", "modules"),
                    read: node => go(node.name),
                    transition: takeTransition(intent),
                    sources: sourceModules(release, provenance()),
                    sourceHref: row => route(row.release.publication, row.release.version, row.module),
                }, signal, navigate, present);
                return;
            }
            const documentation = await docs.open(name, go);
            if (controller.signal.aborted || selection !== ticket) return;
            const content = showDocument(article, release, documentation);
            refreshLinks = workspaceAnchors(content, docs, publication, context, signal);
            refreshLinks?.();
            present();
            enhanceDocument(content, signal);
        } catch {
            if (signal.aborted) return;
            article.replaceChildren(el("p", "This file could not be read at the published commit. Choose another module or follow the publisher’s documentation under Dependencies and source."));
            present();
        }
    }

    let management;
    function managePage() {
        const did = account.session()?.sub;
        if (management?.page === pageController && management.did === did) return;
        management?.abort.abort();
        const abort = new AbortController();
        management = { page: pageController, did, abort };
        const current = AbortSignal.any([pageController.signal, abort.signal]);
        const container = el("section", null, "qv-manage");
        const title = el("h1", "Manage publications");
        title.tabIndex = -1;
        container.append(title);
        settle(container, position);
        if (!did) {
            const login = el("button", "Sign in to publish");
            login.onclick = account.login;
            container.append(login);
            return;
        }
        const message = el("p", "Reading your publications…");
        container.append(message);
        void import("./manage.js").then(({ manage }) => {
            if (current.aborted) return;
            message.remove();
            const resume = resumeManagement;
            resumeManagement = false;
            return manage(container, { resume, account, did, client, signal: current, query, publisherName, provenance,
                packages: results, workspaces: workspaceResults, navigate, route, workspaceRoute, publisherRoute, update });
        }).catch(error => {
            if (!current.aborted) container.append(empty(error.message || "Could not load the publishing tools."));
        });
    }
    function paint() {
        frame = null;
        if (controller.signal.aborted) return;
        if (catalogView === "manage" && !selected && !workspace && !publisher) return managePage();
        // Replacing a graph would dismiss its modal and lose the opener.
        // Apply any records that arrived during inspection when it closes.
        const dialog = output.querySelector(".qv-edge-inspector[open]");
        if (dialog) {
            dialog.addEventListener("close", schedule, { once: true });
            return;
        }
        const notes = [], granted = grants.size + workspaceGrants.size;
        if (finished.get("official") === false) notes.push("Official index incomplete. Some official names may be missing.");
        else if (finished.has("official")) notes.push(granted + (granted === 1 ? " grant." : " grants."));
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
                if (item) workspacePage(item);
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
        else if (results.has(selected.uri)) void detail(pageItem(selected.uri));
        else if (finished.has("selected")) {
            const unavailable = el("div");
            unavailable.append(el("p", "This package is unavailable."), link("Browse packages", pathname));
            settle(unavailable, position);
        }
    }
    const schedule = () => { if (!frame) frame = requestAnimationFrame(paint); };
    function update(event) {
        if (controller.signal.aborted) return;
        if (["provenance", "attestations", "workspace", "grants", "workspace-grants", "package"].includes(event.kind)) official = undefined;
        if (event.kind === "package") {
            const metadata = editedMetadata.get(event.item.uri);
            results.set(event.item.uri, metadata ? { ...event.item, metadata } : event.item);
            catalogDirty = provenanceDirty = true;
        }
        if (event.kind === "provenance") {
            requestedRepositories.add(event.did);
            provenanceRecords.set(event.did, event.records);
            catalogDirty = provenanceDirty = true;
            const page = selected?.uri ?? workspace?.uri;
            if (page) readParties(page);
        }
        if (event.kind === "attestations") {
            indexAttestations = event.records;
            catalogDirty = provenanceDirty = true;
        }
        if (event.kind === "workspace") {
            catalogDirty = provenanceDirty = true;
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
        if (event.kind === "workspace-grants") {
            firstGrantPage = true;
            catalogDirty = true;
            for (const grant of event.grants) workspaceGrants.set(grant.uri, grant);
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
        root.dataset.view = catalogView === "manage" ? "manage" : selected ? "package" : workspace ? "workspace" : publisher ? "publisher" : topic ? "topic" : "catalogue";
        filters.hidden = Boolean(selected || workspace || publisher || topic || catalogView === "manage");
        progress.hidden = filters.hidden;
        const publisherSearch = catalogView === "publishers";
        const workspaceSearch = catalogView === "workspaces";
        root.querySelector("[data-scope-label]").hidden = publisherSearch || workspaceSearch;
        root.querySelector("[data-sort-label]").hidden = publisherSearch || workspaceSearch;
        root.querySelector("[data-search-label]").textContent = publisherSearch ? "Find a publisher" :
            workspaceSearch ? "Find a workspace" : "Find a package";
        search.placeholder = publisherSearch ? "Handle or DID" :
            workspaceSearch ? "Workspace, member or publisher" : "Package, module or publisher";
        const current = catalogView === "manage" ? "?view=manage" : publisher || publisherSearch ? "?view=publishers" : workspace || workspaceSearch ? "?view=workspaces" :
            !selected && catalogView === "graph" ? "?view=graph" : "?";
        for (const a of tabs.querySelectorAll("a")) {
            if ((a.search || "?") === current) a.setAttribute("aria-current", "page");
            else a.removeAttribute("aria-current");
        }
        view = undefined;
        workspaceDoc = undefined;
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
        if (owner && !provenanceRecords.has(owner)) {
            void client.provenance(owner).then(records => update({ kind: "provenance", did: owner, records })).catch(() => {});
        }
        // Claims by others name this package as a predecessor or a source.
        // Backlinks find their authors; the records are read from them.
        if (selected) {
            const target = selected.uri;
            void client.linking(target, SUCCESSION, ".predecessor.uri").then(dids => dids.forEach(readRepository)).catch(() => {});
            void client.linking(target.replace("/dev.quivers.package.package/", "/dev.quivers.package.version/"), DERIVATION,
                ".sources[].ref.uri").then(dids => dids.forEach(readRepository)).catch(() => {});
        }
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
            else if (a.closest(".qv-examples")) focus = ".qv-examples [aria-current]";
            else if (a.closest(".qv-package-topics")) focus = ".qv-topic-heading h1";
            else if (a.matches(".qv-node, .qv-node-link")) focus = ".qv-center";
            else if (a.closest(".qv-index-views")) focus = ".qv-index-views [aria-current]";
            else if (href.startsWith("?publisher=")) focus = ".qv-publisher h1";
            else if (href.startsWith("?workspace=")) focus = ".qv-workspace h1";
            else if (href.startsWith("?view=manage")) focus = ".qv-manage h1";
            else if (href === "?view=workspaces") focus = ".qv-workspace-list a";
            else if (href === pathname) focus = ".qv-catalog a";
            else if (!href.includes("#qvr-doc-")) focus = ".qv-package-head h1";
        }
        const params = new URLSearchParams(a.search);
        if (a.closest(".qv-manage") && params.get("edit") === "metadata")
            pendingDescription = reference(params.get("package"))?.uri;
        if (a.closest(".qv-manage") && params.get("edit") === "profile" && params.get("publisher") === account.session()?.sub)
            pendingEditor = params.get("publisher");
        navigate(href, focus);
    }, { capture: true, signal: controller.signal });
    root.addEventListener("quivers:history", event => {
        if (location.pathname !== pathname) return;
        event.preventDefault();
        // Material may replace the history state with just {x, y} after
        // scrolling. On a traversal within a graph, keep its current viewport
        // anchor in that case. The heading can change height between nodes.
        const graph = graphPosition(currentPlot(), new URL(location.href));
        show({ top: event.detail?.y ?? (location.hash ? undefined : 0),
            graphTop: event.detail?.graphTop ?? graph?.top, graph });
    }, { signal: controller.signal });
    const account = indexAccount({ root, registry: client, load: oauth, publisherRoute, packageRoute: route, navigate, signal,
        changed: target => {
            editing = undefined;
            resumeManagement = Boolean(target?.manage);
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
