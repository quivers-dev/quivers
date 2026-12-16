// Provenance on the package and workspace pages: the header and banners of
// moved packages, the version labels of a lineage, the edge inspector of the
// provenance view, and the provenance section of a workspace release.
import { el } from "./dom.js";
import { INDEX, publicURL } from "./catalog.js";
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

// How a claim stands, in words: who endorsed or attested it.
export function evidencePhrase(result, name) {
    const { claim, state } = result;
    if (state === "revoked") return result.revocation ? "revoked by " + name(claim.author) : "endorsement revoked";
    if (state === "disputed") return "disputed by " + joinNames([...new Set(result.disputes.map(record => name(record.author)))]);
    if (state === "claimed") return "claimed by " + name(claim.author);
    if (state === "inconsistent") return "inconsistent";
    const endorsed = result.support.filter(row => row.endorsements.length).map(row => row.party);
    const attested = result.support.filter(row => !row.endorsements.length && row.attestations.length);
    const parts = [];
    if (!result.support.length) parts.push("published by " + name(claim.author));
    else if (endorsed.length === result.support.length && claim.parties.length === 1) parts.push("endorsed by both accounts");
    else if (endorsed.length) parts.push("endorsed by " + joinNames(endorsed.map(name)));
    for (const row of attested)
        parts.push("attested by " + joinNames([...new Set(row.attestations.map(record => name(record.author)))]) + " for " + name(row.party));
    if (result.verified) parts.push("verified by " + name(INDEX));
    if (result.continues && claim.kind !== "derivation") parts.push("history continues");
    return parts.join(" · ");
}

// The label of one entry of a lineage's version select.
export function versionLabel(entry, head, name) {
    const yanked = entry.yanked ? " · yanked" : "";
    if (!entry.publisher || entry.publisher === head.did) return entry.version + yanked;
    const republished = entry.pairs.filter(pair => pair.publisher !== entry.publisher);
    if (republished.length)
        return entry.version + " · " + name(entry.publisher) + ", republished by " + joinNames(republished.map(pair => name(pair.publisher))) + yanked;
    return entry.version + " · published by " + name(entry.publisher) + yanked;
}

// The successions into and out of one publication, with their results.
export function successionsOf(uri, results) {
    const rows = [...results.values()].filter(({ claim, state }) => claim.kind === "succession" && state !== "inconsistent" &&
        (claim.predecessor.uri === uri || claim.successor.uri === uri));
    return {
        into: rows.filter(({ claim }) => claim.successor.uri === uri),
        out: rows.filter(({ claim }) => claim.predecessor.uri === uri),
    };
}

const newestCarried = claim => claim.carried.map(row => row.release.version).sort(compareVersions).at(-1);

// The lines under a package header: where it moved from or to, what is only
// claimed, and where it is developed.
export function packageNotices(item, { results, lineages, name, route, packageRoute, metadata }) {
    const notices = [];
    const lineage = lineages.byURI.get(item.uri);
    const { into, out } = successionsOf(item.uri, results);
    const joined = lineage && lineage.publications.length > 1;
    if (joined && lineage.head.uri === item.uri) {
        for (const step of lineage.successions) {
            const result = results.get(step.claim.uri);
            const line = el("p", null, "qv-moved-from");
            const text = "Moved from " + name(step.claim.predecessor.did) + " at " + newestCarried(step.claim) + " · " +
                evidencePhrase(result, name);
            line.append(anchor(text, route("provenance")));
            notices.push(line);
        }
    }
    if (joined && lineage.head.uri !== item.uri) {
        const head = lineage.head;
        const index = lineage.publications.findIndex(publication => publication.uri === item.uri);
        const step = lineage.successions[index];
        const banner = el("div", null, "qv-banner qv-moved-banner");
        banner.setAttribute("role", "note");
        const target = lineage.publications[index + 1];
        banner.append(el("p", "This package moved to " + name(target.did) + " at " + newestCarried(step.claim) +
            ". Its versions here remain available to locked builds."));
        const latest = lineage.versions.find(entry => !entry.yanked) ?? lineage.versions[0];
        banner.append(anchor("Open " + head.name + " by " + name(head.did), packageRoute(head.uri, latest?.version)));
        notices.push(banner);
    }
    // A claim not established joins nothing; it is only noted.
    for (const result of [...into, ...out]) {
        if (result.state !== "claimed") continue;
        const { claim } = result;
        const party = name(claim.predecessor.did), author = name(claim.author);
        const text = claim.predecessor.uri === item.uri
            ? author + " claims to succeed this package; " + party + " has not endorsed it."
            : "This package claims to succeed " + claim.predecessor.name + " by " + party + "; " + party + " has not endorsed it.";
        const note = el("p", text, "qv-banner qv-claimed-note");
        note.setAttribute("role", "note");
        notices.push(note);
    }
    if (metadata?.source) {
        const line = el("p", "Developed in ", "qv-developed-in");
        line.append(anchor(publicURL(metadata.source).host + publicURL(metadata.source).pathname.replace(/\/$/, ""), metadata.source));
        notices.push(line);
    }
    return notices;
}

// The releases a predecessor published after the move.
export function orphanSection(item, lineages, packageRoute) {
    const lineage = lineages.byURI.get(item.uri);
    const orphans = lineage?.orphans.get(item.uri);
    if (!orphans?.length) return null;
    const section = el("section", null, "qv-orphans");
    section.append(el("h2", "Published here after the move"),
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

function evidenceList(result, name) {
    const list = el("ul", null, "qv-evidence");
    for (const record of result.evidence) {
        const row = el("li");
        const kind = record.uri.includes("/dev.quivers.index.attestation/") ? "Attestation" : "Endorsement";
        row.append(el("span", kind + " by " + name(record.author)), el("code", record.uri),
            el("time", record.createdAt.slice(0, 10)));
        row.lastElementChild.dateTime = record.createdAt;
        list.append(row);
    }
    for (const record of result.disputes) {
        const row = el("li");
        row.append(el("span", "Dispute by " + name(record.author)), el("code", record.uri), el("time", record.createdAt.slice(0, 10)));
        list.append(row);
    }
    if (result.revocation) {
        const row = el("li");
        row.append(el("span", "Revoked by " + name(result.revocation.author) + ": " + result.revocation.reason),
            el("code", result.revocation.uri));
        list.append(row);
    }
    return list.children.length ? list : el("p", "No endorsement or attestation pins this claim.");
}

function facts(rows) {
    const list = el("dl", null, "qv-claim-facts");
    for (const [term, value] of rows) {
        if (value === undefined || value === "") continue;
        const detail = el("dd");
        detail.append(value);
        list.append(el("dt", term), detail);
    }
    return list;
}

function claimHeader(result, name) {
    const { claim, state } = result;
    const stateValue = el("span");
    stateValue.append(chip(STATE_LABELS[state], state));
    if (result.verified) stateValue.append(" ", chip("verified by " + name(INDEX), "verified"));
    if (result.continues && claim.kind !== "derivation") stateValue.append(" ", chip("history continues", "verified"));
    return facts([
        ["Claim", el("code", claim.uri)],
        ["Author", name(claim.author)],
        ["State", stateValue],
        ["Evidence", evidenceList(result, name)],
        ["Note", claim.note],
    ]);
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
    body.append(el("p", node.edge.label, "qv-edge-label"), claimHeader(result, name));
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

// Edge labels in the words of the tooltip and the inspector.
export function labelEdges(graph, results, name) {
    for (const nodes of Object.values(graph.sides)) for (const node of nodes) {
        const result = results.get(node.edge.claim);
        const { claim } = result;
        const evidence = evidencePhrase(result, name);
        if (node.edge.kind === "succession") node.edge.label = "same package · " + evidence;
        else if (claim.kind === "workspace") node.edge.label = claim.relation + " · " + evidence;
        else {
            const counts = node.edge.counts ?? edgeCounts(claim, node.edge.source, node.edge.target);
            node.edge.label = countPhrase(counts) + (result.state === "established" ? "" : " · " + evidence);
        }
    }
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
    let previous, controller, inspected;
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
        const key = JSON.stringify([graph, problems?.textContent ?? ""]);
        if (key === previous) return;
        previous = key;
        controller?.abort();
        controller = new AbortController();
        // Names and claims arrive after the first drawing; an edge whose
        // details are open stays open when the view is drawn again.
        const open = container.querySelector(".qv-edge-inspector:not([hidden])") ? inspected : undefined;
        container.replaceChildren();
        const diagram = draw(container, graph, AbortSignal.any([context.signal, controller.signal]), (node, direction) => {
            inspected = { claim: node.edge?.claim, key: node.key ?? node.uri + "|" + node.version, direction: direction?.key };
            return edgeDetails(node, state.results, { ...context, view: state.view });
        });
        if (problems) container.append(problems);
        if (!open) return;
        const node = graph.sides[open.direction]?.find(entry => entry.edge?.claim === open.claim &&
            (entry.key ?? entry.uri + "|" + entry.version) === open.key);
        const direction = diagram.directions?.find(entry => entry.key === open.direction);
        if (node && direction) diagram.inspect(node, direction);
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

// The Provenance section of a workspace page, above its pinned members.
export function workspaceProvenance(release, state, context) {
    const { from, into } = workspaceClaims(release, state.results);
    const problems = problemList(new Set([release.uri]), state.results);
    if (!from.length && !into.length && !problems) return null;
    const { name, workspaceRoute } = context;
    const section = el("section", null, "qv-workspace-provenance");
    section.append(el("h2", "Provenance"));
    const label = ref => {
        const found = state.view.record(ref.uri);
        return found ? found.item.name + " " + found.release.version : ref.name + " " + ref.version;
    };
    const list = el("ul", null, "qv-workspace-claims");
    for (const result of [...from, ...into]) {
        const { claim, state: standing } = result;
        const row = el("li");
        row.dataset.state = standing;
        row.dataset.kind = claim.relation;
        if (WITHDRAWN.has(standing)) row.classList.add("qv-withdrawn");
        const outgoing = claim.target.uri !== release.uri;
        let text;
        if (outgoing) {
            const verb = claim.relation === "merged" ? "Merged into " : "Factored into ";
            text = verb + label(claim.target) + " (" + name(claim.author) + ")";
        } else if (claim.relation === "gathered") {
            text = "Gathered from " + claim.sources.map(label).join(", ") + " · their histories continue";
        } else {
            const verb = claim.relation === "merged" ? "Merged from " : "Factored out of ";
            text = verb + claim.sources.map(source => label(source) + " (" + name(source.did) + ")").join(", ");
        }
        const phrase = evidencePhrase(result, name);
        const heading = el("p");
        const target = state.view.record(claim.target.uri);
        heading.append(outgoing && target ? anchor(text, workspaceRoute(target.item.uri, target.release.version)) : text);
        if (!(claim.relation === "gathered" && standing === "established") && phrase) heading.append(" · " + (standing === "established" &&
            phrase.startsWith("endorsed by both") ? "endorsed" : phrase));
        row.append(heading);
        if (!outgoing && claim.relation !== "gathered") row.append(memberMap(result, state.view));
        list.append(row);
    }
    section.append(list);
    if (problems) section.append(problems);
    return section;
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
        entry.edge.label = result.claim.relation + " · " + evidencePhrase(result, context.name);
    }
    return graph;
}
