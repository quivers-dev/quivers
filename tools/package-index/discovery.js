import { publicURL, workspaceURI } from "./catalog.js";
import { readProfileLinks } from "./profile.js";

export const PAGE_SIZE = 24;

export function latestRelease(item) {
    return item.versions?.find(version => !version.yanked);
}

// lineageOf maps a publication to the head of its lineage: a dependency on a
// predecessor counts toward the package it moved to.
export function packageConnections(items, lineageOf = uri => uri) {
    const nodes = new Map();
    for (const item of items) {
        const release = latestRelease(item);
        if (release) nodes.set(item.uri, { ...item, release, incoming: [], outgoing: [] });
    }
    for (const node of nodes.values()) {
        const seen = new Set();
        for (const { package: declared, minimum } of node.release.dependencies) {
            const uri = nodes.has(declared) ? declared : lineageOf(declared);
            const target = nodes.get(uri);
            if (!target || uri === node.uri || seen.has(uri)) continue;
            seen.add(uri);
            node.outgoing.push({ name: target.name, did: target.did, uri, version: minimum });
            target.incoming.push({ name: node.name, did: node.did, uri: node.uri, version: node.release.version });
        }
    }
    return nodes;
}

export function packageOrder(nodes, sort) {
    const byName = (a, b) => a.name.localeCompare(b.name) || a.did.localeCompare(b.did);
    const byUse = (a, b) => (nodes.get(b.uri)?.incoming.length ?? 0) - (nodes.get(a.uri)?.incoming.length ?? 0);
    if (sort === "name") return byName;
    if (sort === "used") return (a, b) => byUse(a, b) || byName(a, b);
    return (a, b) => Number(Boolean(b.status)) - Number(Boolean(a.status)) || byUse(a, b) || byName(a, b);
}

// The packages of one workspace stand together, in the order they arrive. The
// workspaces and the standalone packages follow one another by name, those with
// an official package first.
export function groupByWorkspace(items) {
    const place = item => workspaceURI(item) ?? item.uri;
    const official = new Set(items.filter(item => item.status).map(place));
    return [...items].sort((a, b) => Number(official.has(place(b))) - Number(official.has(place(a))) ||
        (a.workspace ?? a.name).localeCompare(b.workspace ?? b.name) || place(a).localeCompare(place(b)));
}

export function shortDescription(value, limit = 180) {
    if (typeof value !== "string") return "";
    const text = value.replace(/[\p{Cc}\p{Cf}\s]+/gu, " ").trim();
    const points = Array.from(text);
    if (points.length <= limit) return text;
    const part = points.slice(0, limit - 1).join("");
    const space = part.lastIndexOf(" ");
    return (space > limit * 0.7 ? part.slice(0, space) : part).trimEnd() + "…";
}

export function profileFields(record) {
    const value = record?.value;
    const displayName = typeof value?.displayName === "string" ? value.displayName : "";
    const description = typeof value?.description === "string" ? value.description : "";
    return {
        displayName: Array.from(displayName).slice(0, 64).join(""),
        description: Array.from(description).slice(0, 256).join(""),
        website: publicURL(value?.website)?.href ?? "",
        links: readProfileLinks(value?.links),
    };
}
