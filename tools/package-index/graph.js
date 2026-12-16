import { el } from "./dom.js";
import { moveGraph } from "./graph-motion.js";
import { graphNodeKey, moduleGraph, packageGraph } from "./connections.js";
import { graphDimensions, radialLayout, routeArrow } from "./graph-layout.js";

const SVG = "http://www.w3.org/2000/svg";
// Each direction names the side of the center its neighbors sit on, the
// phrase a neighbor's description uses for the center, and which way its
// edges point: toward the center ("in"), away from it ("out"), or neither.
const PACKAGE_DIRECTIONS = [
    { key: "outgoing", label: "Requires", inverse: "Required by", flow: "out" },
    { key: "incoming", label: "Required by", inverse: "Requires", flow: "in" },
];
const MODULE_DIRECTIONS = [
    { key: "outgoing", label: "Imports", inverse: "Imported by", flow: "out" },
    { key: "incoming", label: "Imported by", inverse: "Imports", flow: "in" },
];
export const PROVENANCE_DIRECTIONS = [
    { key: "derived-from", label: "Derived from", phrase: "Derived from", flow: "in", release: true },
    { key: "derived-into", label: "Derived into", phrase: "Derived into", flow: "out", release: true },
    { key: "same-package", label: "Same package", phrase: "Same package as", flow: "none", release: true, publisher: true },
];
// A claim edge is described from the center: the phrase names the neighbor.
const SOURCE_DIRECTION = { key: "sources", label: "Show sources", phrase: "Source module", flow: "in", optional: true };
const MEMBER_DIRECTION = { key: "members", label: "Members", phrase: "Pinned member", flow: "out", optional: true, release: true };
const svgNode = name => document.createElementNS(SVG, name);
let nextGraph = 0;

function describe({ publisher, version, links, note }) {
    const relations = links.map(({ direction, name, minimum, detail }) => direction + " " + name +
        (minimum ? " (declared minimum " + minimum + ")" : detail ? " (" + detail.replaceAll(" · ", ", ") + ")" : "") + ".");
    return [publisher && publisher + ".", version && "Version " + version + ".", ...relations, note]
        .filter(Boolean).join(" ");
}

function tooltipFor(caption, status, signal) {
    const tip = el("div", null, "qv-network-tooltip");
    tip.setAttribute("role", "tooltip");
    const heading = el("div", null, "qv-network-tooltip-heading");
    const title = el("strong"), version = el("code"), publisher = el("span");
    heading.append(title, version, publisher);
    const relations = el("dl");
    const note = el("p");
    tip.append(heading, relations, note);
    caption.append(status, tip);
    let focused, hovered;
    function update() {
        const target = hovered || focused;
        tip.hidden = !target;
        status.hidden = Boolean(target);
        if (!target) return;
        title.textContent = target.name;
        publisher.textContent = target.publisher ?? "";
        publisher.hidden = !target.publisher;
        version.textContent = target.version ?? "";
        version.hidden = !target.version;
        relations.hidden = !target.links.length;
        relations.replaceChildren(...target.links.map(({ direction, name, minimum, detail }) => {
            const item = el("div");
            const value = el("dd", name);
            if (minimum) value.append(el("span", "Minimum " + minimum));
            else if (detail) value.append(el("span", detail));
            item.append(el("dt", direction), value);
            return item;
        }));
        note.textContent = target.note ?? "";
        note.hidden = !target.note;
    }
    function clear() {
        hovered = focused = undefined;
        update();
    }
    clear();
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && !tip.hidden) clear();
    }, { signal });
    signal.addEventListener("abort", clear, { once: true });
    return {
        clear,
        watch(element, node) {
            element.addEventListener("focus", () => {
                if (element.matches(":focus-visible")) { hovered = undefined; focused = node; update(); }
            });
            element.addEventListener("blur", () => { if (focused === node) { focused = undefined; update(); } });
            element.addEventListener("pointerenter", event => {
                if (event.pointerType === "touch") return;
                hovered = node;
                update();
            });
            element.addEventListener("pointerleave", () => { if (hovered === node) { hovered = undefined; update(); } });
        },
    };
}

const WITHDRAWN = new Set(["disputed", "revoked"]);

// An ego graph with a list fallback. graph.sides maps each direction key to
// its neighbors; a neighbor may carry an edge ({ kind, state, label }) that
// the path records as data-kind and data-state, and a kind that its mark
// records as data-kind. options.inspect(node, direction) returns the details
// of one edge for the inspector, opened from the edge or from the list.
export function networkDiagram(graph, urls, signal, options = {}) {
    const module = Boolean(options.module);
    const { center, edges = [] } = graph;
    const directions = options.directions ?? (module ? MODULE_DIRECTIONS : PACKAGE_DIRECTIONS);
    const bySide = graph.sides ?? { incoming: graph.incoming, outgoing: graph.outgoing };
    for (const { key } of directions) bySide[key] ??= [];
    const nodeKey = node => node.key ?? (module ? node.name : graphNodeKey(node));
    const linkable = node => Boolean(node.href) || (!node.kind || node.kind === "workspace") && (module || Boolean(node.version));
    const name = node => node.version ? node.name + " " + node.version : node.name;
    const centerKey = nodeKey(center);
    const memory = urls.memory ?? {};
    const enabled = memory.enabled ??= new Set(directions.filter(d => !d.optional).map(d => d.key));
    const history = memory.layouts ??= new Map();
    const prefix = "qv-network-" + ++nextGraph;
    const previous = memory.last?.key === centerKey ? memory.last.previous : memory.last?.node;
    memory.last = { key: centerKey, node: center, previous };
    const hasWithdrawn = directions.some(({ key }) => bySide[key].some(node => WITHDRAWN.has(node.edge?.state)));
    const shown = node => memory.withdrawn || !WITHDRAWN.has(node.edge?.state);

    const frame = el("section", null, "qv-network");
    const plot = el("div", null, "qv-network-plot");
    plot.setAttribute("role", "group");
    plot.setAttribute("aria-label", options.label ?? (module ? "Module connections" : "Package connections"));
    if (module) plot.dataset.graph = "modules";
    if (options.graph) plot.dataset.graph = options.graph;
    const controls = el("fieldset", null, "qv-network-filters");
    controls.append(el("legend", "Directions"));
    for (const { key, label } of directions) {
        const row = el("label");
        const toggle = el("input");
        toggle.type = "checkbox";
        toggle.checked = enabled.has(key);
        toggle.onchange = () => { if (toggle.checked) enabled.add(key); else enabled.delete(key); draw(); };
        row.dataset.direction = key;
        row.append(toggle, label);
        controls.append(row);
    }
    if (hasWithdrawn) {
        const row = el("label", null, "qv-network-withdrawn");
        const toggle = el("input");
        toggle.type = "checkbox";
        toggle.checked = Boolean(memory.withdrawn);
        toggle.onchange = () => { memory.withdrawn = toggle.checked; draw(); };
        row.dataset.direction = "withdrawn";
        row.append(toggle, "Show withdrawn");
        controls.append(row);
    }
    const svg = svgNode("svg");
    svg.setAttribute("aria-hidden", "true");
    const defs = svgNode("defs");
    for (const direction of [...directions.map(d => d.key), "context"]) {
        const marker = svgNode("marker");
        marker.id = prefix + "-" + direction;
        for (const [name, value] of [["viewBox", "0 0 8 6"], ["refX", "7"], ["refY", "3"],
            ["markerWidth", "7"], ["markerHeight", "7"], ["orient", "auto"]]) marker.setAttribute(name, value);
        marker.dataset.direction = direction;
        const tip = svgNode("polygon");
        tip.setAttribute("points", "0,0 8,3 0,6 2,3");
        marker.append(tip);
        defs.append(marker);
    }
    const arrows = svgNode("g");
    svg.append(defs, arrows);
    const marks = el("div", null, "qv-network-marks");
    plot.append(svg, marks);
    const caption = el("div", null, "qv-network-caption");
    const status = el("p", null, "qv-network-status");
    status.setAttribute("role", "status");
    const tooltip = tooltipFor(caption, status, signal);
    const all = el("details", null, "qv-network-list");
    all.append(el("summary", "List all connections"), el("div"));

    const inspector = el("section", null, "qv-network-inspector");
    inspector.id = prefix + "-inspector";
    inspector.hidden = true;
    const title = el("h3", center.name);
    title.tabIndex = -1;
    title.id = prefix + "-title";
    inspector.setAttribute("aria-labelledby", title.id);
    const inspectorActions = el("div");
    const close = el("button", "Close");
    close.type = "button";
    close.onclick = () => {
        inspector.hidden = true;
        const center = marks.querySelector(".qv-center");
        center?.setAttribute("aria-expanded", "false");
        center?.focus({ preventScroll: true });
    };
    const read = el("a", "Read documentation", "qv-inspector-docs");
    read.href = urls.read(center);
    inspectorActions.append(read, close);
    inspector.append(title);
    if (!module) inspector.append(el("p", (urls.publisher?.(center.did) || center.did) + " · " + center.version));
    inspector.append(inspectorActions);

    // The details of one edge, opened from its path or from the list.
    const edgeInspector = el("section", null, "qv-network-inspector qv-edge-inspector");
    edgeInspector.id = prefix + "-edge";
    edgeInspector.hidden = true;
    let returnFocus;
    function inspectEdge(node, direction, origin) {
        const content = options.inspect?.(node, direction);
        if (!content) return;
        tooltip.clear();
        const heading = el("h3", direction.flow === "out" ? center.name + " → " + node.name :
            direction.flow === "in" ? node.name + " → " + center.name : node.name + " · " + center.name, "qv-edge-title");
        heading.tabIndex = -1;
        heading.id = prefix + "-edge-title";
        edgeInspector.setAttribute("aria-labelledby", heading.id);
        const done = el("button", "Close");
        done.type = "button";
        done.onclick = () => {
            edgeInspector.hidden = true;
            (returnFocus?.isConnected ? returnFocus : marks.querySelector(".qv-center"))?.focus({ preventScroll: true });
        };
        const actions = el("div");
        actions.append(done);
        edgeInspector.replaceChildren(heading, content, actions);
        edgeInspector.dataset.kind = node.edge?.kind ?? "";
        edgeInspector.hidden = false;
        returnFocus = origin;
        heading.focus({ preventScroll: true });
        edgeInspector.scrollIntoView({ block: "nearest" });
    }
    const trail = el("div", null, "qv-network-trail");
    if (previous) {
        const back = el("a", name(previous), "qv-node-link");
        back.href = urls.focus(previous);
        trail.append(el("span", "Previous focus"), back);
    }
    frame.append(controls, trail, plot, caption, inspector, edgeInspector, all);

    const centerName = (direction) => direction.release && center.version ? center.name + " " + center.version : center.name;
    function details(node, sides, centered = false) {
        return {
            name: node.name,
            version: node.version,
            publisher: module || node.kind === "file" ? undefined : urls.publisher?.(node.did) || node.did,
            links: sides.map(([direction, entry]) => direction.phrase ? {
                direction: direction.phrase,
                name: name(node) + (direction.publisher && node.did ? " by " + (urls.publisher?.(node.did) || node.did).replace(/^@/, "") : ""),
                detail: entry.edge?.label,
            } : {
                direction: direction.inverse,
                name: centerName(direction) + (direction.publisher && center.did ? " by " + (urls.publisher?.(center.did) || center.did) : ""),
                minimum: entry.edge ? undefined : entry.minimum,
                detail: entry.edge?.label,
            }),
            note: centered ? (module ? "Open module details." : "Open package details.") :
                node.note ?? (linkable(node) ? "" : "No compatible release available."),
        };
    }
    const mark = (node, key, sides, index) => {
        const centered = key === centerKey;
        const external = !centered && Boolean(node.href) && /^https:/.test(node.href);
        const element = el(centered || !linkable(node) ? "button" : "a", null,
            centered ? "qv-node qv-network-node qv-center" : "qv-node qv-network-node");
        if (centered) {
            element.type = "button";
            element.setAttribute("aria-controls", inspector.id);
            element.setAttribute("aria-expanded", String(!inspector.hidden));
            element.onclick = () => {
                tooltip.clear();
                inspector.hidden = false;
                element.setAttribute("aria-expanded", "true");
                title.focus({ preventScroll: true });
                inspector.scrollIntoView({ block: "nearest" });
            };
        } else if (linkable(node)) {
            element.classList.add("qv-node-link");
            element.href = node.href ?? urls.focus(node);
            if (external) {
                element.target = "_blank";
                element.rel = "noopener noreferrer nofollow";
            }
        } else {
            element.type = "button";
            element.setAttribute("aria-disabled", "true");
        }
        element.dataset.key = key;
        element.dataset.direction = centered ? "center" : sides[0][0].key;
        if (node.kind) element.dataset.kind = node.kind;
        if (node.identical) element.dataset.identical = "";
        const dot = el("span", null, "qv-network-dot");
        dot.setAttribute("aria-hidden", "true");
        element.append(dot, el("strong", node.name));
        if (!module) element.append(el("small", node.version || "min " + node.minimum));
        else if (node.mark) element.append(el("small", node.mark));
        const data = details(node, sides, centered);
        const help = el("span", describe(data), "qv-network-help");
        help.id = prefix + "-node-" + index;
        element.setAttribute("aria-describedby", help.id);
        tooltip.watch(element, data);
        return { element, help };
    };

    let lastWidth = 0, stopMotion;
    let transition = urls.transition;
    function draw() {
        const width = plot.clientWidth;
        if (!width || signal.aborted) return;
        lastWidth = width;
        stopMotion?.();
        tooltip.clear();
        const focused = marks.contains(document.activeElement) && document.activeElement.dataset.key;
        const dimensions = graphDimensions(width);
        const { height, label, limit } = dimensions;
        plot.style.setProperty("--qv-plot-height", height + "px");
        plot.style.setProperty("--qv-mark-label", label + "px");
        svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
        const active = directions.filter(({ key }) => enabled.has(key));
        const groups = active.map(({ key }) => bySide[key].filter(shown));
        const matching = new Map();
        for (const direction of active) {
            for (const node of bySide[direction.key]) {
                if (!shown(node)) continue;
                const key = nodeKey(node);
                if (!matching.has(key)) matching.set(key, { node, sides: [] });
                matching.get(key).sides.push([direction, node]);
            }
        }
        const leaves = new Set();
        if (previous && matching.has(nodeKey(previous))) leaves.add(nodeKey(previous));
        for (let row = 0; leaves.size < limit && groups.some(group => row < group.length); row++) {
            for (const group of groups) if (group[row] && leaves.size < limit) leaves.add(nodeKey(group[row]));
        }
        const historyKey = centerKey + ":" + [...enabled].sort().join(",") + ":" + limit;
        const { positions, memory: visited } = radialLayout(centerKey, [...leaves], dimensions,
            history.get(historyKey) || memory.layout);
        history.set(historyKey, visited);
        if (history.size > 24) history.delete(history.keys().next().value);
        memory.layout = visited;

        const markers = new Map();
        const centerMark = mark(center, centerKey, [], 0);
        markers.set(centerKey, centerMark);
        const fragment = document.createDocumentFragment();
        fragment.append(centerMark.element, centerMark.help);
        for (const direction of directions) {
            const neighbors = el("div", null, "qv-network-direction");
            neighbors.setAttribute("role", "group");
            neighbors.setAttribute("aria-label", direction.label);
            for (const key of leaves) {
                const { node, sides } = matching.get(key);
                if (sides[0][0] !== direction) continue;
                const marker = mark(node, key, sides, markers.size);
                markers.set(key, marker);
                neighbors.append(marker.element, marker.help);
            }
            if (neighbors.hasChildNodes()) fragment.append(neighbors);
        }
        for (const [key, { element }] of markers) {
            const [x, y] = positions.get(key);
            element.style.left = x + "px";
            element.style.top = y + "px";
            if (y < height / 2 - 40) element.dataset.labelAbove = "";
        }
        marks.replaceChildren(fragment);

        const area = svg.getBoundingClientRect();
        const bounds = new Map([...markers].map(([key, { element }]) => {
            const { left, right, top, bottom } = element.getBoundingClientRect();
            return [key, { left: left - area.left - 3, right: right - area.left + 3,
                top: top - area.top - 3, bottom: bottom - area.top + 3 }];
        }));
        const paths = document.createDocumentFragment();
        function edge(from, to, direction, entry, arrow = true) {
            const start = positions.get(from), end = positions.get(to);
            if (!start || !end) return;
            const obstacles = [...bounds].filter(([key]) => key !== from && key !== to).map(([, box]) => box);
            const route = routeArrow(start, end, obstacles, dimensions,
                [from === centerKey ? 15 : 9, to === centerKey ? 15 : 9]);
            if (!route) return;
            const path = svgNode("path");
            path.dataset.direction = direction;
            const [source, sourceVersion] = from.split("|");
            const [target, targetVersion] = to.split("|");
            path.dataset.from = source;
            path.dataset.to = target;
            if (!module) {
                path.dataset.fromVersion = sourceVersion;
                path.dataset.toVersion = targetVersion;
            }
            if (arrow) path.setAttribute("marker-end", "url(#" + prefix + "-" + direction + ")");
            path.setAttribute("d", route);
            const edgeData = entry?.edge;
            if (edgeData) {
                path.dataset.kind = edgeData.kind;
                if (edgeData.state) path.dataset.state = edgeData.state;
                if (edgeData.claim) path.dataset.claim = edgeData.claim;
            }
            // A succession is drawn as a double stroke: a gap over a wide line.
            if (edgeData?.kind === "succession") {
                const gap = svgNode("path");
                gap.classList.add("qv-edge-gap");
                gap.setAttribute("d", route);
                paths.append(path, gap);
            } else paths.append(path);
            if (edgeData?.claim && options.inspect) {
                const hit = svgNode("path");
                hit.classList.add("qv-edge-hit");
                hit.setAttribute("d", route);
                Object.assign(hit.dataset, path.dataset);
                const directionInfo = directions.find(d => d.key === direction);
                hit.addEventListener("click", () => inspectEdge(entry, directionInfo, marks.querySelector(".qv-center")));
                paths.append(hit);
            }
        }
        for (const { fromKey, toKey } of edges) edge(fromKey, toKey, "context");
        for (const key of leaves) for (const [direction, entry] of matching.get(key).sides) {
            if (direction.flow === "in") edge(key, centerKey, direction.key, entry);
            else edge(centerKey, key, direction.key, entry, direction.flow === "out");
        }
        arrows.replaceChildren(paths);
        const total = directions.reduce((count, { key }) => count + bySide[key].filter(shown).length, 0);
        status.textContent = matching.size ? (leaves.size < matching.size ? "Showing " + leaves.size + " of " : "") +
            matching.size + (matching.size === 1 ? " connection" : " connections") :
            total ? "Select a direction to see connections." :
            options.empty ?? (module ? "No direct imports or importers found in this release." : "No direct connections found.");
        all.hidden = !matching.size;
        all.firstElementChild.textContent = leaves.size < matching.size ? "List all connections" : "List connections";
        if (all.hidden) all.open = false;
        if (all.open) renderList();
        if (focused) (markers.get(focused) ?? centerMark).element.focus({ preventScroll: true });
        if (transition?.center && transition.center !== centerKey)
            stopMotion = moveGraph(transition, { plot, marks, arrows, markers, positions, centerKey });
        transition = undefined;
    }

    function renderList() {
        const rows = [];
        for (const direction of directions) {
            const nodes = bySide[direction.key].filter(shown);
            if (!enabled.has(direction.key) || !nodes.length) continue;
            const group = el("section");
            const items = el("ul");
            for (const node of nodes) {
                const row = el("li");
                const item = el(linkable(node) ? "a" : "strong", name(node));
                if (linkable(node)) {
                    item.className = "qv-node-link";
                    item.href = node.href ?? urls.focus(node);
                }
                row.append(item);
                if (node.edge?.claim && options.inspect) {
                    const open = el("button", "Claim details", "qv-claim-details");
                    open.type = "button";
                    open.setAttribute("aria-controls", edgeInspector.id);
                    open.onclick = () => inspectEdge(node, direction, open);
                    row.append(open);
                }
                row.append(el("small", describe(details(node, [[direction, node]]))));
                if (node.edge) row.dataset.kind = node.edge.kind;
                if (node.edge?.state) row.dataset.state = node.edge.state;
                items.append(row);
            }
            group.append(el("h3", direction.label), items);
            rows.push(group);
        }
        all.lastElementChild.replaceChildren(...rows);
    }
    all.ontoggle = () => { if (all.open) renderList(); };
    return { frame, directions, inspect: inspectEdge, connect() {
        const observer = new ResizeObserver(() => { if (lastWidth !== plot.clientWidth) draw(); });
        observer.observe(plot);
        signal.addEventListener("abort", () => {
            observer.disconnect();
            stopMotion?.();
        }, { once: true });
        draw();
    } };
}

export async function showModules(container, release, selected, docs, parse, urls, signal, navigate, present) {
    let scanned = urls.memory.scanned;
    if (!scanned) {
        const status = el("p", "Reading module imports…", "qv-module-scan");
        status.setAttribute("role", "status");
        container.replaceChildren(status);
        present();
        scanned = await moduleGraph(release.modules, name => docs.imports(name, parse), signal,
            count => { status.textContent = "Read " + count + " of " + release.modules.length + " modules…"; });
        if (signal.aborted) return;
        status.classList.remove("qv-module-scan");
        if (!scanned.first) {
            status.textContent = "This release lists no public modules.";
            return;
        }
        if (scanned.failed.length === scanned.nodes.size) {
            status.textContent = "The browser could not read the imports for this release. Try refreshing or open the documentation.";
            return;
        }
        urls.memory.scanned = scanned;
    }
    const { nodes, first, failed } = scanned;
    const center = nodes.get(selected) || first;
    const controls = el("label", "Center on", "qv-focus");
    const select = el("select");
    for (const node of nodes.values()) {
        const option = el("option", node.name);
        option.selected = center === node;
        select.append(option);
    }
    select.onchange = () => navigate(urls.focus({ name: select.value }), ".qv-focus select");
    controls.append(select);
    const neighbors = new Set([...center.incoming, ...center.outgoing].map(node => node.name));
    const edges = [...neighbors].flatMap(fromKey => nodes.get(fromKey).outgoing
        .filter(node => neighbors.has(node.name)).map(node => ({ fromKey, toKey: node.name })));
    // On a release that claims to derive from others, the source modules of
    // each module are an optional direction.
    const overlay = urls.sources?.size ? [SOURCE_DIRECTION] : [];
    const sources = (urls.sources?.get(center.name) ?? []).map(row => ({
        name: row.module, key: "source|" + row.release.ref.uri + "|" + row.module, kind: "source-module",
        href: urls.sourceHref(row), identical: row.identical, mark: row.identical ? "identical module" : undefined,
        note: row.release.name + " " + row.release.version + (row.identical ? ". Identical module." : "."),
        edge: { kind: "derivation", state: row.state, claim: row.claim },
    }));
    const diagram = networkDiagram({ center, sides: { incoming: center.incoming, outgoing: center.outgoing, sources }, edges },
        urls, signal, { module: true, directions: [...MODULE_DIRECTIONS, ...overlay] });
    container.replaceChildren(controls, diagram.frame);
    if (failed.length)
        container.append(el("p", "Some connections may be missing. Could not read imports for " + failed.join(", ") + "."));
    present(diagram.connect);
}

export function showPackages(container, item, release, catalog, urls, signal) {
    const note = el("p", "", "qv-graph-status");
    note.setAttribute("role", "status");
    const frame = el("div");
    container.replaceChildren(frame, note);
    let previous, current;
    signal.addEventListener("abort", () => current?.abort(), { once: true });
    return discovery => {
        const graph = packageGraph(item, release, catalog.values(), urls.lineageOf);
        const publishers = [...new Set([graph.center, ...graph.incoming, ...graph.outgoing].map(node => node.did))];
        const key = JSON.stringify([graph, publishers.map(did => urls.publisher?.(did) || did)]);
        if (key !== previous) {
            previous = key;
            current?.abort();
            current = new AbortController();
            const plot = networkDiagram(graph, urls, current.signal);
            frame.replaceChildren(plot.frame);
            plot.connect();
        }
        note.textContent = discovery;
        note.hidden = !discovery;
    };
}

export function showCatalogGraph(container, center, nodes, urls, signal) {
    const graph = packageGraph(center, center.release, nodes.values(), urls.lineageOf);
    const provenance = urls.provenance?.(center, center.release);
    const directions = [...PACKAGE_DIRECTIONS, ...PROVENANCE_DIRECTIONS.map(direction => ({ ...direction, optional: true }))];
    const plot = networkDiagram({ ...graph, sides: { incoming: graph.incoming, outgoing: graph.outgoing, ...provenance?.sides } },
        urls, signal, { directions, inspect: urls.inspect });
    container.append(plot.frame);
    plot.connect();
}

// The provenance view of one release: derivations from and into it and the
// other publications of its package.
export function showProvenance(container, graph, urls, signal, inspect) {
    const plot = networkDiagram(graph, urls, signal, {
        directions: PROVENANCE_DIRECTIONS, inspect, graph: "provenance", label: "Provenance",
        empty: "No provenance claims name this release.",
    });
    container.append(plot.frame);
    plot.connect();
    return plot;
}

// A workspace release with the workspace releases it was factored out of or
// merged from, those factored out of it, and the releases it gathered;
// members are an optional direction.
export function showWorkspaceGraph(container, graph, urls, signal, inspect) {
    const plot = networkDiagram(graph, urls, signal, {
        directions: [...PROVENANCE_DIRECTIONS.slice(0, 2), MEMBER_DIRECTION], inspect, graph: "workspaces",
        label: "Workspace provenance", empty: "No workspace provenance claims name this release.",
    });
    container.append(plot.frame);
    plot.connect();
    return plot;
}
