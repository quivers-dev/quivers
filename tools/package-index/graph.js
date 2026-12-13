import { el } from "./dom.js";
import { moduleGraph, neighborDependencies, packageGraph } from "./connections.js";

// On narrow screens, join a stack of neighbors on a common stem
// outside the labels. Importers use the right rail and imports the left.
function branch(area, from, to, incoming) {
    const side = incoming ? "right" : "left";
    const x = from[side] - area.x, y = from.y + from.height / 2 - area.y;
    const u = to[side] - area.x, v = to.y + to.height / 2 - area.y;
    const lane = incoming ? area.width - 14 : 14;
    const r = incoming ? 7 : -7;
    return `M${x},${y} H${lane - r} Q${lane},${y} ${lane},${y + 7} ` +
        `V${v - 7} Q${lane},${v} ${lane - r},${v} H${u} ` +
        (incoming ? "m6,-4 l-6,4 6,4" : "m-6,-4 l6,4 -6,4");
}

// Trim each leg to keep rounded turns inside even the shorter gutters.
function roundedRoute(points) {
    function toward([x, y], [u, v]) {
        const scale = Math.min(0.5, 20 / Math.hypot(u - x, v - y));
        return [x + (u - x) * scale, y + (v - y) * scale];
    }
    let path = "M" + points[0];
    for (let i = 1; i < points.length - 1; i++) {
        const corner = points[i];
        path += " L" + toward(corner, points[i - 1]) +
            " Q" + corner + " " + toward(corner, points[i + 1]);
    }
    return path + " L" + points.at(-1);
}

function neighborPath(area, middle, from, to, fromIncoming, toIncoming, vertical, lane) {
    // Use the sides facing the center on desktop and the existing branch
    // sides when the columns stack. Separate these ports from the focal arrows.
    const fromRight = fromIncoming;
    const toRight = toIncoming;
    const x = (fromRight ? from.right : from.left) - area.left;
    const u = (toRight ? to.right : to.left) - area.left;
    const across = fromRight !== toRight;
    const above = !vertical && across &&
        from.top + from.height / 2 < middle.top + middle.height / 2;
    const fraction = 0.58 + 0.34 * lane;
    const height = rect => rect.top + rect.height * (above ? 1 - fraction : fraction) - area.top;
    const y = height(from), v = height(to);

    function rail(port, right) {
        if (vertical) {
            const inset = 5 + 10 * lane;
            return right ? area.width - inset : inset;
        }
        const edge = (right ? middle.left : middle.right) - area.left;
        return port + (edge - port) * (0.32 + 0.30 * lane);
    }
    const begin = rail(x, fromRight), end = rail(u, toRight);
    const route = [[x, y], [begin, y]];
    if (across) {
        const clearance = 14 + 12 * lane;
        const track = (above ? middle.top - clearance : middle.bottom + clearance) - area.top;
        route.push([begin, track], [end, track]);
    }
    route.push([end, v], [u, v]);
    const arrow = toRight ? "m6,-4 l-6,4 6,4" : "m-6,-4 l6,4 -6,4";
    return roundedRoute(route) + " " + arrow;
}

// HTML links keep the nodes keyboard-accessible. SVG only draws connections,
// so the same graph can flow vertically on a phone and expose long names.
function arrows(plot, center, neighbors, extraEdges, signal) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("aria-hidden", "true");
    plot.prepend(svg);
    const draw = () => {
        const area = plot.getBoundingClientRect();
        const vertical = getComputedStyle(plot).flexDirection === "column";
        const bounds = new Map([center, ...neighbors].map(marker => [marker, marker.link.getBoundingClientRect()]));
        function port(r, out) {
            const x = (vertical ? r.x + r.width / 2 : out ? r.right : r.x) - area.x;
            const y = (vertical ? out ? r.bottom : r.y : r.y + r.height / 2) - area.y;
            return [x, y];
        }
        const middle = bounds.get(center);
        const fragment = document.createDocumentFragment();
        function appendEdge(from, to, style, d) {
            const path = document.createElementNS(ns, "path");
            path.dataset.from = from.key;
            path.dataset.to = to.key;
            path.setAttribute("class", style);
            path.setAttribute("d", d);
            fragment.append(path);
        }
        for (const neighbor of neighbors) {
            const { link, incoming } = neighbor;
            const rect = bounds.get(neighbor);
            const from = incoming ? rect : middle, to = incoming ? middle : rect;
            let d;
            if (vertical && link.parentElement.classList.contains("qv-stack")) {
                d = branch(area, from, to, incoming);
            } else {
                const [x, y] = port(from, true);
                const [u, v] = port(to, false);
                const mid = vertical ? (y + v) / 2 : (x + u) / 2;
                const bend = vertical ? [x, mid, u, mid] : [mid, y, mid, v];
                d = "M" + x + "," + y + " C" + bend + " " + u + "," + v +
                    (vertical ? " m-4,-6 l4,6 4,-6" : " m-6,-4 l6,4 -6,4");
            }
            appendEdge(incoming ? neighbor : center, incoming ? center : neighbor,
                incoming ? "qv-before" : "qv-after", d);
        }
        for (const [index, { from, to }] of extraEdges.entries()) {
            const lane = (index + 1) / (extraEdges.length + 1);
            const d = neighborPath(area, middle, bounds.get(from), bounds.get(to),
                from.incoming, to.incoming, vertical, lane);
            appendEdge(from, to, to.incoming ? "qv-between qv-before" : "qv-between qv-after", d);
        }
        svg.replaceChildren(fragment);
    };
    const observer = new ResizeObserver(draw);
    observer.observe(plot);
    for (const { link } of neighbors) observer.observe(link);
    observer.observe(center.link);
    signal.addEventListener("abort", () => observer.disconnect(), { once: true });
    draw();
}

function diagram({ center, incoming, outgoing, edges = [] }, urls, signal) {
    const modules = !center.uri;
    const before = modules ? "Imported by" : "Required by";
    const after = modules ? "Imports" : "Requires";
    const markers = [];
    const plot = el("div", "", "qv-graph");
    const duplicate = new Set();
    const identities = new Map();
    for (const { name, did } of [center, ...incoming, ...outgoing]) {
        if (identities.has(name) && identities.get(name) !== did) duplicate.add(name);
        identities.set(name, did);
    }

    function mark(node, current, incoming) {
        const a = el("a", "", current ? "qv-node qv-center" : "qv-node");
        a.href = current ? urls.read(node) : urls.focus(node);
        const name = el("strong");
        // Prefer a module boundary to a break within an identifier.
        for (const part of node.name.split(/(?<=\.)/)) {
            if (name.hasChildNodes()) name.append(el("wbr"));
            name.append(part);
        }
        a.append(name);
        if (node.version) a.append(el("span", current || incoming ? node.version : "min " + node.version));
        if (duplicate.has(node.name)) a.append(el("small", urls.publisher?.(node.did) || node.did));
        const publisher = node.did && (urls.publisher?.(node.did) || node.did);
        const action = current ? "Read documentation for " : "Center on ";
        a.title = action + node.name + (publisher ? " · " + publisher : "");
        if (current) a.append(el("span", "Read documentation", "qv-read"));
        const marker = { key: node.uri || node.name, link: a, node, incoming };
        if (!current) markers.push(marker);
        return marker;
    }
    const main = mark(center, true);
    function neighbors(list, title, isIncoming) {
        if (!list.length) return;
        const col = el("div", "", "qv-neighbors " + (isIncoming ? "qv-before" : "qv-after"));
        if (list.length > 1) col.classList.add("qv-stack");
        col.setAttribute("role", "group");
        col.setAttribute("aria-label", title);
        col.append(el("span", title, "qv-direction"));
        for (const node of list) col.append(mark(node, false, isIncoming).link);
        plot.append(col);
    }
    neighbors(incoming, before, true);
    plot.append(main.link);
    neighbors(outgoing, after, false);
    const byURI = new Map(markers.map(marker => [marker.key, marker]).reverse());
    const extraEdges = edges.map(edge => ({ from: byURI.get(edge.from), to: byURI.get(edge.to),
        minimum: edge.minimum }));
    const descriptions = new Map();
    for (const { from, to, minimum } of extraEdges) {
        if (!descriptions.has(from)) descriptions.set(from, []);
        const qualifier = duplicate.has(to.node.name) ? " · " + (urls.publisher?.(to.node.did) || to.node.did) : "";
        descriptions.get(from).push(to.node.name + qualifier + " (min " + minimum + ")");
    }
    for (const [marker, dependencies] of descriptions)
        marker.link.setAttribute("aria-description", "Also requires " + dependencies.join(", ") + ".");
    const frame = el("div", "", "qv-graph-frame");
    frame.append(plot);
    if (!markers.length) frame.append(el("p", modules ? "This module has no known imports or importers in this package." :
        "No direct dependencies or compatible dependents found in the available records."));
    else frame.append(el("p", "Select a neighbor to follow its connections. Select the center to read its documentation."));
    return { frame, connect: () => arrows(plot, main, markers, extraEdges, signal) };
}

export async function showModules(container, release, selected, docs, parse, urls, signal, navigate) {
    const status = el("p", "Reading module imports…");
    status.setAttribute("role", "status");
    container.replaceChildren(status);
    const { nodes, first, failed } = await moduleGraph(release.modules, name => docs.imports(name, parse),
        signal, count => { status.textContent = "Read " + count + " of " + release.modules.length + " modules…"; });
    if (signal.aborted) return;
    if (!first) { status.textContent = "This release lists no public modules."; return; }
    if (failed.length === nodes.size) {
        status.textContent = "The browser could not read the imports for this release. Try refreshing or open the documentation.";
        return;
    }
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
    const graph = diagram({ center, incoming: center.incoming, outgoing: center.outgoing }, urls, signal);
    container.replaceChildren(controls, graph.frame);
    if (failed.length)
        container.append(el("p", "Some connections may be missing. Could not read imports for " + failed.join(", ") + "."));
    graph.connect();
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
        const key = JSON.stringify(graph);
        if (key !== previous) {
            previous = key;
            current?.abort();
            current = new AbortController();
            const plot = diagram(graph, urls, current.signal);
            frame.replaceChildren(plot.frame);
            plot.connect();
        }
        note.textContent = "Each dependency shows its minimum version. Each dependent shows its newest available " +
            "release that accepts " + item.name + " " + release.version + "." + discovery;
    };
}

export function showCatalogGraph(container, center, nodes, urls, signal) {
    const limit = 8;
    const incoming = center.incoming.slice(0, limit);
    const outgoing = center.outgoing.slice(0, limit);
    const graph = diagram({
        center: { ...center, version: center.release.version }, incoming, outgoing,
        edges: neighborDependencies(incoming, outgoing, node => nodes.get(node.uri)?.release),
    }, urls, signal);
    container.append(graph.frame);
    for (const [neighbors, shown, label] of [
        [center.incoming, incoming, "Required by"], [center.outgoing, outgoing, "Requires"],
    ]) {
        if (neighbors.length <= shown.length) continue;
        const rest = el("details", null, "qv-graph-overflow");
        rest.append(el("summary", label + " · " + (neighbors.length - shown.length) + " more"));
        const list = el("ul");
        for (const node of neighbors.slice(shown.length)) {
            const row = el("li");
            const a = el("a", node.name);
            a.href = urls.focus(node);
            row.append(a);
            list.append(row);
        }
        rest.append(list);
        container.append(rest);
    }
    graph.connect();
}
