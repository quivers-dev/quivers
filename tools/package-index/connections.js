import { reference } from "./catalog.js";

// A minimum is a lower bound on its Quivers compatibility line. See
// Version.line in quivers.packages.versions, including the 0.0.patch case.
export function accepts(minimum, version) {
    const [a, b, c] = minimum.split(".").map(Number);
    const [x, y, z] = version.split(".").map(Number);
    return a === x && (a > 0 ? y > b || (y === b && z >= c) :
        b === y && (b > 0 ? z >= c : z === c));
}

export function packageGraph(item, release, catalog) {
    const outgoing = release.dependencies.map(d => ({
        ...reference(d.package), version: d.minimum,
    }));
    const incoming = [];
    for (const other of catalog) {
        if (other.uri === item.uri) continue;
        // Versions are newest first. A newer release may have dropped the
        // dependency or switched to a different publisher of the same name.
        const consumer = other.versions.find(v => !v.yanked && v.dependencies.some(d =>
            d.package === item.uri && accepts(d.minimum, release.version)));
        if (consumer) incoming.push({ uri: other.uri, name: other.name, did: other.did,
            version: consumer.version });
    }
    const order = (a, b) => a.name.localeCompare(b.name) || a.did.localeCompare(b.did);
    return { center: { name: item.name, version: release.version, did: item.did, uri: item.uri },
        incoming: incoming.sort(order), outgoing: outgoing.sort(order) };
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
