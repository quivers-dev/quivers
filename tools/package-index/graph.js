import { el } from "./dom.js";
import { moduleGraph, packageGraph } from "./connections.js";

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

// HTML links keep the nodes keyboard-accessible. SVG only draws connections,
// so the same graph can flow vertically on a phone and expose long names.
function arrows(plot, center, edges, signal) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("aria-hidden", "true");
    plot.prepend(svg);
    const draw = () => {
        const area = plot.getBoundingClientRect();
        const vertical = getComputedStyle(plot).flexDirection === "column";
        function port(r, out) {
            const x = (vertical ? r.x + r.width / 2 : out ? r.right : r.x) - area.x;
            const y = (vertical ? out ? r.bottom : r.y : r.y + r.height / 2) - area.y;
            return [x, y];
        }
        const middle = center.getBoundingClientRect();
        const fragment = document.createDocumentFragment();
        for (const [node, incoming] of edges) {
            const rect = node.getBoundingClientRect();
            const from = incoming ? rect : middle, to = incoming ? middle : rect;
            const path = document.createElementNS(ns, "path");
            if (vertical && node.parentElement.classList.contains("qv-stack")) {
                path.setAttribute("d", branch(area, from, to, incoming));
            } else {
                const [x, y] = port(from, true);
                const [u, v] = port(to, false);
                const mid = vertical ? (y + v) / 2 : (x + u) / 2;
                const bend = vertical ? [x, mid, u, mid] : [mid, y, mid, v];
                path.setAttribute("d", "M" + x + "," + y + " C" + bend + " " + u + "," + v +
                    (vertical ? " m-4,-6 l4,6 4,-6" : " m-6,-4 l6,4 -6,4"));
            }
            path.setAttribute("class", incoming ? "qv-before" : "qv-after");
            fragment.append(path);
        }
        svg.replaceChildren(fragment);
    };
    const observer = new ResizeObserver(draw);
    observer.observe(plot);
    for (const [node] of edges) observer.observe(node);
    observer.observe(center);
    signal.addEventListener("abort", () => observer.disconnect(), { once: true });
    draw();
}

function diagram({ center, incoming, outgoing }, urls, signal) {
    const modules = !center.uri;
    const before = modules ? "Imported by" : "Required by";
    const after = modules ? "Imports" : "Requires";
    const edges = [];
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
        else edges.push([a, incoming]);
        return a;
    }
    const main = mark(center, true);
    function neighbors(list, title, isIncoming) {
        if (!list.length) return;
        const col = el("div", "", "qv-neighbors " + (isIncoming ? "qv-before" : "qv-after"));
        if (list.length > 1) col.classList.add("qv-stack");
        col.setAttribute("role", "group");
        col.setAttribute("aria-label", title);
        col.append(el("span", title, "qv-direction"));
        for (const node of list) col.append(mark(node, false, isIncoming));
        plot.append(col);
    }
    neighbors(incoming, before, true);
    plot.append(main);
    neighbors(outgoing, after, false);
    const frame = el("div", "", "qv-graph-frame");
    frame.append(plot);
    if (!edges.length) frame.append(el("p", modules ? "This module has no known imports or importers in this package." :
        "No direct dependencies or compatible dependents found in the available records."));
    else frame.append(el("p", "Select a neighbor to follow its connections. Select the center to read its documentation."));
    return { frame, connect: () => arrows(plot, main, edges, signal) };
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
        const key = JSON.stringify(graph.incoming);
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

export function showCatalogGraph(container, center, urls, signal) {
    const limit = 8;
    const incoming = center.incoming.slice(0, limit);
    const outgoing = center.outgoing.slice(0, limit);
    const graph = diagram({
        center: { ...center, version: center.release.version }, incoming, outgoing,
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
