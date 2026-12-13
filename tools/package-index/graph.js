import { el } from "./dom.js";
import { moveGraph } from "./graph-motion.js";
import { graphNodeKey, moduleGraph, packageGraph } from "./connections.js";
import { graphDimensions, radialLayout, routeArrow } from "./graph-layout.js";

const SVG = "http://www.w3.org/2000/svg";
const PACKAGE_DIRECTIONS = [["outgoing", "Requires"], ["incoming", "Required by"]];
const MODULE_DIRECTIONS = [["outgoing", "Imports"], ["incoming", "Imported by"]];
const svgNode = name => document.createElementNS(SVG, name);
let nextGraph = 0;

function describe({ publisher, version, links, note }) {
    const relations = links.map(({ direction, name, minimum }) => direction + " " + name +
        (minimum ? " (declared minimum " + minimum + ")" : "") + ".");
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
        relations.replaceChildren(...target.links.map(({ direction, name, minimum }) => {
            const item = el("div");
            const value = el("dd", name);
            if (minimum) value.append(el("span", "Minimum " + minimum));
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

function networkDiagram(graph, urls, signal, module = false) {
    const { center, incoming, outgoing, edges } = graph;
    const directions = module ? MODULE_DIRECTIONS : PACKAGE_DIRECTIONS;
    const nodeKey = module ? node => node.name : graphNodeKey;
    const linkable = node => module || Boolean(node.version);
    const name = node => node.version ? node.name + " " + node.version : node.name;
    const centerKey = nodeKey(center);
    const memory = urls.memory ?? {};
    const enabled = memory.enabled ??= new Set(directions.map(([side]) => side));
    const history = memory.layouts ??= new Map();
    const prefix = "qv-network-" + ++nextGraph;
    const previous = memory.last?.key === centerKey ? memory.last.previous : memory.last?.node;
    memory.last = { key: centerKey, node: center, previous };

    const frame = el("section", null, "qv-network");
    const plot = el("div", null, "qv-network-plot");
    plot.setAttribute("role", "group");
    plot.setAttribute("aria-label", module ? "Module connections" : "Package connections");
    if (module) plot.dataset.graph = "modules";
    const controls = el("fieldset", null, "qv-network-filters");
    controls.append(el("legend", "Directions"));
    for (const [side, name] of directions) {
        const label = el("label");
        const toggle = el("input");
        toggle.type = "checkbox";
        toggle.checked = enabled.has(side);
        toggle.onchange = () => { if (toggle.checked) enabled.add(side); else enabled.delete(side); draw(); };
        label.dataset.direction = side;
        label.append(toggle, name);
        controls.append(label);
    }
    const svg = svgNode("svg");
    svg.setAttribute("aria-hidden", "true");
    const defs = svgNode("defs");
    for (const [direction] of [...directions, ["context"]]) {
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
    const trail = el("div", null, "qv-network-trail");
    if (previous) {
        const back = el("a", name(previous), "qv-node-link");
        back.href = urls.focus(previous);
        trail.append(el("span", "Previous focus"), back);
    }
    frame.append(controls, trail, plot, caption, inspector, all);

    const bySide = { incoming, outgoing };
    function details(node, sides, centered = false) {
        return {
            name: node.name,
            version: node.version,
            publisher: module ? undefined : urls.publisher?.(node.did) || node.did,
            links: sides.map(([side, { minimum }]) => ({
                direction: side === "incoming" ? directions[0][1] : directions[1][1],
                name: center.name,
                minimum,
            })),
            note: centered ? (module ? "Open module details." : "Open package details.") :
                linkable(node) ? "" : "No compatible release available.",
        };
    }
    const mark = (node, key, sides, index) => {
        const centered = key === centerKey;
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
            element.href = urls.focus(node);
        } else {
            element.type = "button";
            element.setAttribute("aria-disabled", "true");
        }
        element.dataset.key = key;
        element.dataset.direction = centered ? "center" : sides[0][0];
        const dot = el("span", null, "qv-network-dot");
        dot.setAttribute("aria-hidden", "true");
        element.append(dot, el("strong", node.name));
        if (!module) element.append(el("small", node.version || "min " + node.minimum));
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
        const groups = directions.filter(([side]) => enabled.has(side)).map(([side]) => bySide[side]);
        const matching = new Map();
        for (const [side] of directions) if (enabled.has(side)) {
            for (const node of bySide[side]) {
                const key = nodeKey(node);
                if (!matching.has(key)) matching.set(key, { node, sides: [] });
                matching.get(key).sides.push([side, node]);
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
        for (const [side, name] of directions) {
            const neighbors = el("div", null, "qv-network-direction");
            neighbors.setAttribute("role", "group");
            neighbors.setAttribute("aria-label", name);
            for (const key of leaves) {
                const { node, sides } = matching.get(key);
                if (sides[0][0] !== side) continue;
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
        function edge(from, to, direction) {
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
            path.setAttribute("marker-end", "url(#" + prefix + "-" + direction + ")");
            path.setAttribute("d", route);
            paths.append(path);
        }
        for (const { fromKey, toKey } of edges) edge(fromKey, toKey, "context");
        for (const key of leaves) for (const [side] of matching.get(key).sides) {
            if (side === "incoming") edge(key, centerKey, side);
            else edge(centerKey, key, side);
        }
        arrows.replaceChildren(paths);
        status.textContent = matching.size ? (leaves.size < matching.size ? "Showing " + leaves.size + " of " : "") +
            matching.size + (matching.size === 1 ? " connection" : " connections") :
            incoming.length || outgoing.length ? "Select a direction to see connections." :
            module ? "No direct imports or importers found in this release." : "No direct connections found.";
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
        for (const [side, name] of directions) {
            if (!enabled.has(side) || !bySide[side].length) continue;
            const group = el("section");
            const items = el("ul");
            for (const node of bySide[side]) {
                const row = el("li");
                const item = el(linkable(node) ? "a" : "strong", node.name);
                if (linkable(node)) {
                    item.className = "qv-node-link";
                    item.href = urls.focus(node);
                }
                row.append(item, el("small", describe(details(node, [[side, node]]))));
                items.append(row);
            }
            group.append(el("h3", name), items);
            rows.push(group);
        }
        all.lastElementChild.replaceChildren(...rows);
    }
    all.ontoggle = () => { if (all.open) renderList(); };
    return { frame, connect() {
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
    const diagram = networkDiagram({ center, incoming: center.incoming, outgoing: center.outgoing, edges },
        urls, signal, true);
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
        const graph = packageGraph(item, release, catalog.values());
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
    const graph = packageGraph(center, center.release, nodes.values());
    const plot = networkDiagram(graph, urls, signal);
    container.append(plot.frame);
    plot.connect();
}
