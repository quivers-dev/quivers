import { reference } from "./catalog.js";

// A minimum is a lower bound on its Quivers compatibility line. See
// Version.line in quivers.packages.versions, including the 0.0.patch case.
export function accepts(minimum, version) {
    const [a, b, c] = minimum.split(".").map(Number);
    const [x, y, z] = version.split(".").map(Number);
    return a === x && (a > 0 ? y > b || (y === b && z >= c) :
        b === y && (b > 0 ? z >= c : z === c));
}

export const graphNodeKey = node => node.uri + "|" + (node.version || "");

export function neighborDependencies(incoming, outgoing, releaseFor, lineageOf = uri => uri) {
    const visible = new Map([...outgoing, ...incoming].map(node => [graphNodeKey(node), node]));
    const byPackage = new Map();
    for (const node of visible.values()) {
        if (!byPackage.has(node.uri)) byPackage.set(node.uri, []);
        byPackage.get(node.uri).push(node);
    }
    const edges = [];
    for (const [fromKey, node] of visible) {
        const seen = new Set([fromKey]);
        for (const { package: declared, minimum } of releaseFor(node)?.dependencies ?? []) {
            const to = byPackage.has(declared) ? declared : lineageOf(declared);
            for (const target of byPackage.get(to) ?? []) {
                const toKey = graphNodeKey(target);
                if (seen.has(toKey) || (target.version && !accepts(minimum, target.version))) continue;
                seen.add(toKey);
                edges.push({ from: node.uri, to, minimum, fromKey, toKey });
            }
        }
    }
    return edges;
}

// lineageOf maps a publication to the head of its lineage, so a dependency
// declared on a predecessor publication reaches the package it moved to.
export function packageGraph(item, release, catalog, lineageOf = uri => uri) {
    const items = new Map(Array.from(catalog, other => [other.uri, other]));
    const outgoing = release.dependencies.flatMap(d => {
        const uri = items.has(lineageOf(d.package)) ? lineageOf(d.package) : d.package;
        // A package whose record is not in the catalog has no node.
        if (!items.has(uri)) return [];
        const dependency = items.get(uri).versions.find(version => !version.yanked && accepts(d.minimum, version.version));
        const { name, did } = reference(uri);
        return [{ uri, name, did, minimum: d.minimum, version: dependency?.version }];
    });
    const incoming = [];
    const own = lineageOf(item.uri);
    for (const other of items.values()) {
        if (other.uri === item.uri || lineageOf(other.uri) === own) continue;
        // A newer release may have dropped the dependency or changed its publisher.
        for (const consumer of other.versions) {
            if (consumer.yanked) continue;
            const declaration = consumer.dependencies.find(d => lineageOf(d.package) === own && accepts(d.minimum, release.version));
            if (declaration) {
                incoming.push({ uri: other.uri, name: other.name, did: other.did,
                    version: consumer.version, minimum: declaration.minimum });
                break;
            }
        }
    }
    const order = (a, b) => a.name.localeCompare(b.name) || a.did.localeCompare(b.did);
    incoming.sort(order);
    outgoing.sort(order);
    const edges = neighborDependencies(incoming, outgoing, node =>
        items.get(node.uri)?.versions.find(version => version.version === node.version), lineageOf);
    return { center: { name: item.name, version: release.version, did: item.did, uri: item.uri },
        incoming, outgoing, edges };
}

export async function moduleGraph(modules, read, signal, progress) {
    const nodes = new Map(modules.map(name => [name, { name, incoming: [], outgoing: [] }]));
    let next = 0, count = 0;
    const failed = [];
    async function scan() {
        while (next < modules.length) {
            signal.throwIfAborted();
            const name = modules[next++];
            try {
                for (const target of new Set(await read(name))) {
                    if (target === name || !nodes.has(target)) continue;
                    nodes.get(name).outgoing.push({ name: target });
                    nodes.get(target).incoming.push({ name });
                }
            } catch { failed.push(name); }
            progress(++count);
        }
    }
    await Promise.all(Array.from({ length: Math.min(4, modules.length) }, scan));
    const degree = node => node.incoming.length + node.outgoing.length;
    let first;
    for (const node of nodes.values()) {
        if (!first || degree(node) > degree(first)) first = node;
        for (const side of [node.incoming, node.outgoing])
            side.sort((a, b) => a.name.localeCompare(b.name));
    }
    return { nodes, first, failed: failed.sort() };
}
