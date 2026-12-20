// Provenance histories for package and workspace pages, and details for the
// graph's claim edges.
import { el, facts, timestamp } from "./dom.js";
import { INDEX } from "./catalog.js";
import { compareVersions, componentTable, countPhrase, coverage, edgeCounts, lineageEntry, moduleSources, provenanceGraph } from "./provenance.js";

const STATE_LABELS = {
    established: "established", claimed: "claimed", disputed: "disputed", revoked: "revoked", inconsistent: "inconsistent",
};

function anchor(label, href) {
    const a = el("a", label);
    a.href = href;
    if (href.startsWith("https:")) {
        a.rel = "noopener noreferrer nofollow";
        a.target = "_blank";
    }
    return a;
}

function chip(label, kind) {
    const item = el("span", label, "qv-chip");
    if (kind) item.dataset.state = kind;
    return item;
}

const joinNames = names => names.length < 2 ? names.join("") :
    names.slice(0, -1).join(", ") + " and " + names.at(-1);

// Keep the parties separate from the accounts attesting for them. The
// graph, connection list and dialog all read the same labeled values.
function evidenceFacts(result, name) {
    const rows = [];
    const authors = records => joinNames([...new Set(records.map(record => name(record.author)))]);
    const endorsed = result.support.flatMap(row => row.endorsements);
    if (endorsed.length) rows.push(["Endorsed by", authors(endorsed)]);
    for (const row of result.support) {
        if (!row.attestations.length) continue;
        rows.push(["Attested by", authors(row.attestations)], ["Attested for", name(row.party)]);
    }
    if (result.verified) rows.push(["Verified by", name(INDEX)]);
    if (result.continues && result.claim.kind !== "derivation") rows.push(["History", "Continues"]);
    if (result.disputes.length) rows.push(["Disputed by", authors(result.disputes)]);
    if (result.revocation) rows.push(["Revoked by", name(result.revocation.author)]);
    else if (result.state === "revoked") rows.push(["Endorsement", "Revoked"]);
    return rows;
}

function endpointList(endpoints, { name }) {
    const list = el("ul", null, "qv-history-endpoints");
    for (const endpoint of endpoints) {
        const row = el("li");
        const label = endpoint.displayName || endpoint.name;
        row.append(endpoint.href ? anchor(label, endpoint.href) : el("span", label));
        if (endpoint.version) row.append(el("span", endpoint.version, "qv-version"));
        if (endpoint.did) row.append(el("small", name(endpoint.did)));
        list.append(row);
    }
    return list;
}

function historyEndpoints(claim, { view, packageRoute, workspaceRoute, fileURL }) {
    if (claim.kind === "succession") {
        const version = claim.carried.map(row => row.release.version).sort(compareVersions).at(-1);
        const pair = claim.carried.find(row => row.release.version === version)?.republished;
        const route = claim.scope === "workspace" ? workspaceRoute : packageRoute;
        const publication = (ref, pinned) => ({
            ...ref, displayName: view.record(ref.uri)?.item.displayName, version: pinned,
            href: route(ref.uri, pinned),
        });
        return [[publication(claim.predecessor, version)], [publication(claim.successor, pair?.version)]];
    }
    const release = ref => {
        const found = view.record(ref.ref?.uri ?? ref.uri);
        const route = found?.kind === "workspace-release" || ref.workspace || ref === claim.target ? workspaceRoute : packageRoute;
        return { ...ref, displayName: found?.item.displayName, href: route(ref.publication, ref.version) };
    };
    if (claim.kind === "workspace") return [claim.sources.map(release), [release(claim.target)]];
    const files = claim.fileSources.map(file => ({
        name: file.path, version: file.commit.slice(0, 7), href: fileURL?.(file),
    }));
    return [[...claim.sources.map(release), ...files], claim.targets.map(release)];
}

function historyHeading(claim) {
    if (claim.kind === "succession") return "Publication move";
    if (claim.kind === "workspace") return { factored: "Workspace split", gathered: "Workspace gathering", merged: "Workspace merge" }[claim.relation];
    if (claim.targets.length > 1) return claim.sources.length > 1 ? "Package split and merge" : "Package split";
    return claim.sources.length > 1 ? "Package merge" : "Package derivation";
}

function historyEvidence(result, name) {
    return [
        ["Claimed by", name(result.claim.author)],
        ...evidenceFacts(result, name),
        ["Revocation", result.revocation?.reason],
        ["Note", result.claim.note],
    ];
}

function historySection(results, context, extra = []) {
    if (!results.length && !extra.length) return null;
    const section = el("section", null, "qv-history");
    section.append(el("h3", "Publication history"));
    if (results.length) {
        const list = el("ol", null, "qv-history-list");
        const ordered = [...results].sort((a, b) =>
            Date.parse(a.claim.createdAt) - Date.parse(b.claim.createdAt) || a.claim.uri.localeCompare(b.claim.uri));
        for (const result of ordered) {
            const { claim, state } = result;
            const entry = el("li", null, "qv-history-entry");
            entry.dataset.kind = claim.kind === "workspace" ? claim.relation : claim.kind;
            entry.dataset.state = state;
            const heading = el("div", null, "qv-history-heading");
            heading.append(el("h4", historyHeading(claim)), timestamp(claim.createdAt), chip(STATE_LABELS[state], state));
            if (result.continues && claim.kind !== "derivation") heading.append(chip("History continues", "verified"));
            const [from, to] = historyEndpoints(claim, context);
            entry.append(heading, facts([["From", endpointList(from, context)], ["To", endpointList(to, context)]]));
            if (claim.kind === "succession" && claim.carried.length > 1) {
                const versions = claim.carried.map(row => row.release.version).sort(compareVersions);
                entry.append(facts([["Carried versions", versions.join(", ")]]));
            }
            const evidence = el("details", null, "qv-history-evidence");
            evidence.append(el("summary", "Evidence"), facts(historyEvidence(result, context.name)));
            entry.append(evidence);
            if (claim.kind === "workspace" && claim.relation !== "gathered" && (result.edges?.length || claim.new.length)) {
                const members = el("details", null, "qv-history-evidence");
                members.append(el("summary", "Member history"), memberMap(result, context.view));
                entry.append(members);
            }
            list.append(entry);
        }
        section.append(list);
    }
    section.append(...extra);
    return section;
}

export function packageHistory(item, release, state, context) {
    const lineage = state.lineages.byURI.get(item.uri);
    const publications = new Set((lineage?.publications ?? [item]).map(publication => publication.uri));
    const entry = lineageEntry(lineage, release.uri);
    const versions = new Set([release.uri, ...(entry ? [entry.uri, ...entry.pairs.map(pair => pair.uri)] : [])]);
    const results = [...state.results.values()].filter(({ claim, state }) => state !== "inconsistent" && (
        claim.kind === "succession" && claim.scope === "package" &&
            (publications.has(claim.predecessor.uri) || publications.has(claim.successor.uri)) ||
        claim.kind === "derivation" && [...claim.sources, ...claim.targets].some(ref => versions.has(ref.ref.uri))
    ));
    const extra = [];
    if (lineage && lineage.head.uri !== item.uri) {
        const head = lineage.head;
        const latest = lineage.versions.find(entry => !entry.yanked) ?? lineage.versions[0];
        const line = el("p");
        line.append(anchor("Open current publication by " + context.name(head.did), context.packageRoute(head.uri, latest?.version)));
        extra.push(line);
    }
    const orphan = orphanSection(item, state.lineages, context.packageRoute);
    if (orphan) extra.push(orphan);
    if (results.length) {
        const line = el("p");
        line.append(anchor("View provenance graph", context.graphRoute));
        extra.push(line);
    }
    return historySection(results, { ...context, view: state.view }, extra);
}

// The releases a predecessor published after the move.
function orphanSection(item, lineages, packageRoute) {
    const lineage = lineages.byURI.get(item.uri);
    const orphans = lineage?.orphans.get(item.uri);
    if (!orphans?.length) return null;
    const section = el("section", null, "qv-orphans");
    section.append(el("h4", "Published here after the move"),
        el("p", "These releases are not versions of the package that moved; builds do not select them."));
    const list = el("ul");
    for (const release of orphans) {
        const row = el("li");
        row.append(anchor(item.name + " " + release.version, packageRoute(item.uri, release.version)));
        list.append(row);
    }
    section.append(list);
    return section;
}

function claimRecords(result, name) {
    const details = el("details", null, "qv-history-evidence qv-claim-records");
    const list = el("ul", null, "qv-evidence");
    function add(kind, record) {
        const row = el("li");
        const date = el("time", record.createdAt.slice(0, 10));
        date.dateTime = record.createdAt;
        row.append(el("span", kind + " by " + name(record.author)), date, el("code", record.uri));
        if (record.reason) row.append(el("span", record.reason));
        list.append(row);
    }
    add("Claim", result.claim);
    for (const record of result.evidence) add(record.verdict ? "Attestation" : "Endorsement", record);
    for (const record of result.disputes) add("Dispute", record);
    if (result.revocation) add("Revocation", result.revocation);
    details.append(el("summary", "Record identifiers and dates"), list);
    return details;
}

function relationChip(row) {
    return chip(row.relation === "adapted" && row.change ? "adapted · " + row.change : row.relation, row.relation);
}

function componentSection(claim, sourceIndex, targetIndex, targetModules) {
    const section = el("section", null, "qv-components");
    section.append(el("h4", "Components"));
    const { groups, drops } = componentTable(claim, sourceIndex, targetIndex, targetModules);
    for (const [module, rows] of groups) {
        const table = el("table");
        table.append(el("caption", module));
        const head = el("tr");
        for (const label of ["Source", "Target", "Label"]) head.append(el("th", label));
        const thead = el("thead");
        thead.append(head);
        const body = el("tbody");
        for (const row of rows) {
            const line = el("tr");
            const label = el("td");
            label.append(relationChip(row));
            if (row.note) label.append(el("small", row.note));
            line.append(el("td"), el("td"), label);
            line.children[0].append(el("code", row.source));
            line.children[1].append(el("code", row.target));
            body.append(line);
        }
        table.append(thead, body);
        const wrap = el("div", null, "qv-component-table");
        wrap.append(table);
        section.append(wrap);
    }
    if (drops.length) {
        const list = el("ul", null, "qv-drops");
        for (const drop of drops) {
            const row = el("li");
            row.append(el("code", drop.source), chip("dropped", "dropped"), el("span", drop.reason));
            if (drop.supersededBy.length) {
                const line = el("small", "Superseded by ");
                drop.supersededBy.forEach((path, i) => line.append(i ? ", " : "", el("code", path)));
                row.append(line);
            }
            list.append(row);
        }
        section.append(el("h4", "Dropped"), list);
    }
    if (!groups.length && !drops.length) section.append(el("p", "This edge records no symbols."));
    return section;
}

function coverageLine(claim, index, results) {
    const source = claim.sources[index];
    const total = coverage(source.ref.uri, results.values());
    const row = el("li");
    row.append(el("strong", source.name + " " + source.version + ": "));
    if (total.count === undefined) {
        row.append(total.covered + " exports accounted for; the export count is not recorded consistently.");
    } else if (total.complete) {
        row.append(total.count + " of " + total.count + " exports accounted for" + (total.declared ? " (complete)" : ""));
    } else {
        row.append(total.covered + " of " + total.count + " exports accounted for (partial); " + (total.count - total.covered) +
            " not related or dropped by an established claim");
    }
    return row;
}

// The inspector body of one edge of the provenance view.
export function edgeDetails(node, results, context) {
    const result = results.get(node.edge?.claim);
    if (!result) return null;
    const { claim } = result;
    const { name } = context;
    const body = el("div", null, "qv-claim");
    body.dataset.kind = claim.kind;
    body.append(facts([
        ["Claimed by", node.edge.author],
        ...node.edge.facts,
        ["Note", claim.note],
    ]), claimRecords(result, name));
    const actor = context.actor?.();
    if (actor) {
        const tools = el("div", null, "qv-form-actions");
        const action = (text, kind) => anchor(text, context.manageRoute(kind, claim.uri));
        tools.append(action("Check sources", "verify"));
        if (!result.revocation && claim.parties.includes(actor)) tools.append(action("Review endorsement", "endorse"));
        if (!result.revocation && claim.author === actor) tools.append(action("Review revocation", "revoke"));
        if (actor === INDEX) tools.append(action("Review attestation", "attest"));
        body.append(tools);
    }
    if (claim.kind === "succession") {
        const list = el("ul", null, "qv-carried");
        for (const row of claim.carried) {
            list.append(el("li", row.release.version + (row.republished ?
                " · republished by " + name(claim.author) + " with the same content" : " · carried")));
        }
        body.append(el("h4", "Carried versions"), list);
        return body;
    }
    if (claim.kind === "workspace") {
        body.append(memberMap(result, context.view));
        return body;
    }
    const coverageList = el("ul", null, "qv-coverage");
    const sources = node.edge.source === undefined ? claim.sources.map((_, i) => i) : [node.edge.source];
    for (const index of sources) coverageList.append(coverageLine(claim, index, results));
    body.append(el("h4", "Coverage"), coverageList);
    if (node.edge.file !== undefined) {
        const file = claim.fileSources[node.edge.file];
        body.append(facts([["File", el("code", file.path)], ["Repository", anchor(file.git, file.git)],
            ["Commit", el("code", file.commit)], ["Blob", el("code", file.blob)], ["Anchor", file.anchor]]));
    }
    const target = claim.targets[node.edge.target];
    const targetRelease = context.view.record(target.ref.uri)?.release;
    body.append(componentSection(claim, node.edge.file !== undefined ? undefined : node.edge.source, node.edge.target,
        targetRelease?.modules ?? []));
    const open = anchor("Open as module graph", context.moduleRoute(target));
    open.className = "qv-open-modules";
    body.append(open);
    return body;
}

function labelEdge(edge, result, name) {
    const { claim } = result;
    edge.author = name(claim.author);
    edge.title = claim.kind === "succession" ? "Same package" : historyHeading(claim);
    edge.facts = evidenceFacts(result, name);
    if (claim.kind === "derivation") {
        const counts = edge.counts ?? edgeCounts(claim, edge.source, edge.target);
        edge.facts.unshift(["Components", countPhrase(counts)]);
    }
}

export function labelEdges(graph, results, name) {
    for (const nodes of Object.values(graph.sides)) for (const node of nodes)
        labelEdge(node.edge, results.get(node.edge.claim), name);
    return graph;
}

// The problems of inconsistent claims that name a release, listed apart.
export function problemList(releaseURIs, results) {
    const rows = [...results.values()].filter(({ claim, state }) => state === "inconsistent" && (
        claim.kind === "derivation" ? [...claim.sources, ...claim.targets].some(item => releaseURIs.has(item.ref.uri)) :
            claim.kind === "succession" ? claim.carried.some(row => releaseURIs.has(row.release.uri) || releaseURIs.has(row.republished?.uri)) :
                releaseURIs.has(claim.target.uri) || claim.sources.some(source => releaseURIs.has(source.uri))));
    if (!rows.length) return null;
    const details = el("details", null, "qv-problems");
    details.append(el("summary", rows.length === 1 ? "1 claim with problems" : rows.length + " claims with problems"));
    const list = el("ul");
    for (const { claim, problems } of rows) {
        const row = el("li");
        row.append(el("code", claim.uri));
        const items = el("ul");
        for (const { code, message } of problems) {
            const item = el("li");
            item.append(el("code", code), " ", message);
            items.append(item);
        }
        row.append(items);
        list.append(row);
    }
    details.append(list);
    return details;
}

// The provenance pane of a package page. Returns a refresh function that
// redraws when the claims about the release change.
export function provenancePane(container, item, release, context, draw) {
    let previous, controller;
    context.signal.addEventListener("abort", () => controller?.abort(), { once: true });
    return state => {
        const graph = labelEdges(provenanceGraph(item, release,
            { lineages: state.lineages, records: state.view }, state.results), state.results, context.name);
        for (const nodes of Object.values(graph.sides)) for (const node of nodes) {
            if (node.kind === "file") node.href = context.fileURL(node.file);
        }
        const entry = lineageEntry(state.lineages.byURI.get(item.uri), release.uri);
        const own = new Set([release.uri, ...(entry ? [entry.uri, ...entry.pairs.map(pair => pair.uri)] : [])]);
        const problems = problemList(own, state.results);
        const publishers = [graph.center, ...Object.values(graph.sides).flat()]
            .filter(node => node.did).map(node => context.name(node.did));
        const key = JSON.stringify([graph, publishers, problems?.textContent ?? ""]);
        if (key === previous) return;
        previous = key;
        controller?.abort();
        controller = new AbortController();
        container.replaceChildren();
        draw(container, graph, AbortSignal.any([context.signal, controller.signal]), node =>
            edgeDetails(node, state.results, { ...context, view: state.view }));
        if (problems) container.append(problems);
    };
}

// The module graph overlay of a release: source modules per target module.
export function sourceModules(release, state) {
    return moduleSources(release, state.results, state.view);
}

function memberMap(result, view) {
    const list = el("ul", null, "qv-member-map");
    const label = ref => {
        const found = view.record(ref.uri);
        return found ? found.item.name + " " + found.release.version : ref.uri;
    };
    const bySource = new Map();
    for (const edge of result.edges ?? []) {
        const key = edge.source.uri + "|" + edge.via;
        bySource.set(key, [...(bySource.get(key) ?? []), edge]);
    }
    for (const edges of bySource.values()) {
        const row = el("li");
        const via = edges[0].via === "lineage" ? "same package" + (result.continues ? " · history continues" : "") : "derivation";
        row.append(el("span", label(edges[0].source)), " → ",
            el("span", edges.map(edge => label(edge.target)).join(", ")), " ", el("small", "(" + via + ")"));
        list.append(row);
    }
    for (const ref of result.claim.new) {
        const row = el("li");
        row.append(el("span", label(ref)), " ", el("small", "(new)"));
        list.append(row);
    }
    if (!list.children.length) list.append(el("li", "No member edges."));
    const wrap = el("div");
    wrap.append(el("h4", "Members"), list);
    return wrap;
}

// The workspace claims that name one workspace release, from either side.
export function workspaceClaims(release, results) {
    const rows = [...results.values()].filter(({ claim, state }) => claim.kind === "workspace" && state !== "inconsistent");
    return {
        from: rows.filter(({ claim }) => claim.target.uri === release.uri),
        into: rows.filter(({ claim }) => claim.sources.some(source => source.uri === release.uri)),
    };
}

const WITHDRAWN = new Set(["disputed", "revoked"]);

// Walk established workspace relations so a split followed by a merge can be
// read together. Other claims are visible at their endpoints.
export function workspaceProvenance(item, release, state, context) {
    const candidates = [...state.results.values()].filter(({ claim, state }) => state !== "inconsistent" &&
        (claim.kind === "workspace" || claim.kind === "succession" && claim.scope === "workspace"));
    const endpoints = claim => claim.kind === "workspace" ?
        [claim.target.publication, ...claim.sources.filter(source => source.workspace).map(source => source.publication)] :
        [claim.predecessor.uri, claim.successor.uri];
    const byPublication = new Map();
    for (const result of candidates) for (const uri of endpoints(result.claim)) {
        if (!byPublication.has(uri)) byPublication.set(uri, []);
        byPublication.get(uri).push(result);
    }
    const reached = new Set([item.uri]), selected = new Set();
    for (const uri of reached) for (const result of byPublication.get(uri) ?? []) {
        if (selected.has(result)) continue;
        selected.add(result);
        if (result.state === "established") for (const endpoint of endpoints(result.claim)) reached.add(endpoint);
    }
    const problems = problemList(new Set([release.uri]), state.results);
    return historySection([...selected], { ...context, view: state.view }, problems ? [problems] : []);
}

// The workspace graph: workspace releases joined by workspace claims, and
// the members of the center release.
export function workspaceGraph(item, release, state, context) {
    const { from, into } = workspaceClaims(release, state.results);
    const sides = { "derived-from": [], "derived-into": [], members: [] };
    const node = (ref, edge) => {
        const found = state.view.record(ref.uri);
        const workspace = found?.kind === "workspace-release";
        return {
            uri: found?.item.uri ?? ref.uri, name: found?.item.name ?? ref.name, did: found?.item.did ?? ref.did,
            version: found?.release.version ?? ref.version, kind: workspace ? "workspace" : undefined,
            key: (found?.item.uri ?? ref.uri) + "|" + (found?.release.version ?? ref.version),
            href: workspace ? context.workspaceRoute(found.item.uri, found.release.version) : context.packageRoute(found?.item.uri ?? ref.uri, found?.release.version ?? ref.version),
            edge,
        };
    };
    for (const result of from) for (const source of result.claim.sources) {
        sides["derived-from"].push(node(source, { kind: result.claim.relation, state: result.state,
            withdrawn: WITHDRAWN.has(result.state), claim: result.claim.uri }));
    }
    for (const result of into) {
        sides["derived-into"].push(node(result.claim.target, { kind: result.claim.relation, state: result.state,
            withdrawn: WITHDRAWN.has(result.state), claim: result.claim.uri }));
    }
    for (const member of release.members) {
        sides.members.push({ uri: member.uri, name: member.name, did: member.did, version: member.version,
            href: context.packageRoute(member.uri, member.version), edge: { kind: "membership" } });
    }
    const graph = { center: { name: item.name, version: release.version, did: item.did, uri: item.uri, kind: "workspace",
        key: item.uri + "|" + release.version }, sides, edges: [] };
    for (const nodes of [sides["derived-from"], sides["derived-into"]]) for (const entry of nodes) {
        const result = state.results.get(entry.edge.claim);
        labelEdge(entry.edge, result, context.name);
    }
    return graph;
}
