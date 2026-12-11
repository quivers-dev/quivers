// Public records only. A backlink or a relay response is a hint to read a
// repository. Only the index's own entry can confer a short name.
export const INDEX = "did:plc:f5ikyd5ukm7tugfwrqb5mbpq";
export const ANCHOR = "https://quivers.dev/packages/";
export const ENTRY = "dev.quivers.index.entry";
export const PACKAGE = "dev.quivers.package.package";
export const RELEASE = "dev.quivers.package.version";
export const YANK = "dev.quivers.package.yank";
const NAME = /^[a-z_][a-z0-9_]{0,255}$/;
const VERSION = /^(0|[1-9]\d{0,14})\.(0|[1-9]\d{0,14})\.(0|[1-9]\d{0,14})$/;
const PLC = /^did:plc:[a-z2-7]{24}$/;
const WEB = /^did:web:([a-z0-9.-]+)$/i;

export function publicURL(value) {
    if (typeof value !== "string" || value.length > 4096) return null;
    try {
        const u = new URL(value);
        if (u.protocol !== "https:" || u.port || u.username || u.password ||
            !/^(?:[a-z0-9-]+\.)+[a-z]{2,63}$/i.test(u.hostname) ||
            /\.(?:local|localhost|internal|home|lan|arpa)$/i.test(u.hostname)) return null;
        return u;
    } catch {
        return null;
    }
}

export function identity(did) {
    if (typeof did !== "string" || did.length > 256) return null;
    if (PLC.test(did)) return "https://plc.directory/" + did;
    const domain = WEB.exec(did)?.[1];
    if (domain && publicURL("https://" + domain)) return "https://" + domain + "/.well-known/did.json";
    return null;
}

export function reference(uri) {
    if (typeof uri !== "string") return null;
    const [, did, name] = /^at:\/\/([^/]+)\/dev\.quivers\.package\.package\/([^/]+)$/.exec(uri) || [];
    return identity(did) && NAME.test(name) ? { did, name, uri } : null;
}

export async function readText(fetcher, url, signal, bytes = 2_000_000) {
    const r = await fetcher(url, {
        credentials: "omit", referrerPolicy: "no-referrer", redirect: "error",
        signal: AbortSignal.any([signal, AbortSignal.timeout(8000)]),
    });
    if (!r.ok) throw new Error("Request failed (" + r.status + ")");
    if (Number(r.headers.get("content-length")) > bytes || !r.body) throw new Error("Invalid response size");
    const reader = r.body.getReader();
    const decoder = new TextDecoder("utf-8", { fatal: true });
    let text = "";
    while (true) {
        const { done, value } = await reader.read();
        if (done) return text + decoder.decode();
        bytes -= value.byteLength;
        if (bytes < 0) {
            await reader.cancel();
            throw new Error("Response too large");
        }
        text += decoder.decode(value, { stream: true });
    }
}

function newer(a, b) {
    const x = a.version.split(".").map(Number);
    const y = b.version.split(".").map(Number);
    return y[0] - x[0] || y[1] - x[1] || y[2] - x[2];
}

export function asGrant(record) {
    const v = record?.value;
    if (v?.$type !== ENTRY || !["active", "deprecated", "transferred"].includes(v.status)) return null;
    const ref = reference(v.package);
    if (!ref || ref.name !== v.name || record.uri !== `at://${INDEX}/${ENTRY}/${ref.name}`) return null;
    return { ...ref, status: v.status };
}

function array(value) { return Array.isArray(value) ? value : []; }

export function publications(did, packages, releases, yanks) {
    if (!identity(did)) return [];
    const byURI = new Map();
    const unavailable = new Map();
    for (const { uri, value } of yanks) {
        if (value?.$type !== YANK || value.yanked !== true || typeof value.version?.uri !== "string") continue;
        const key = value.version.uri.split("/").at(-1);
        if (uri === `at://${did}/${YANK}/${key}`) unavailable.set(value.version.uri, value.version.cid);
    }
    for (const { uri, value, cid } of packages) {
        const ref = reference(uri);
        if (ref?.did !== did || ref.name !== value?.name || value.$type !== PACKAGE ||
            typeof value.source !== "string" || typeof cid !== "string" || !cid) continue;
        byURI.set(uri, { ...ref, versions: [], cid });
    }
    for (const { uri, value: v, cid } of releases) {
        const owner = byURI.get(v?.package?.uri);
        if (!owner || v.$type !== RELEASE || v.name !== owner.name ||
            typeof v.package.cid !== "string" || !v.package.cid ||
            typeof cid !== "string" || !cid || typeof v.version !== "string" || !VERSION.test(v.version) ||
            uri !== `at://${did}/${RELEASE}/${owner.name}:${v.version}` ||
            typeof v.git !== "string" || typeof v.commit !== "string" ||
            !/^(?:[a-f\d]{40}|[a-f\d]{64})$/i.test(v.commit)) continue;
        const modules = array(v.modules).map(m => m?.path).filter(p =>
            typeof p === "string" && p.length <= 1024 && p.split(".")[0] === owner.name &&
            p.split(".").every(part => /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(part)));
        const dependencies = array(v.dependencies).filter(d =>
            typeof d?.name === "string" && reference(d.package)?.name === d.name &&
            typeof d.minimum === "string" && VERSION.test(d.minimum));
        owner.versions.push({
            version: v.version, name: v.name, git: v.git, commit: v.commit, uri, cid,
            subdir: v.subdir ?? "", quivers: typeof v.quivers === "string" ? v.quivers : "",
            documentation: publicURL(v.documentation)?.href, dependencies,
            modules: [...new Set(modules)].sort(), yanked: unavailable.get(uri) === cid,
        });
    }
    return [...byURI.values()].filter(p => p.versions.length).map(p => ({
        ...p, versions: p.versions.sort(newer),
    }));
}

export function registry(fetcher, signal) {
    const identities = new Map(), publishers = new Map();
    const json = async address => JSON.parse(await readText(fetcher, address, signal, 5_000_000));
    async function resolve(did) {
        const url = identity(did);
        if (!url) throw new Error("Invalid publisher DID");
        const doc = await json(url);
        const service = array(doc.service).find(s => s?.type === "AtprotoPersonalDataServer" &&
            ["#atproto_pds", did + "#atproto_pds"].includes(s.id));
        const endpoint = publicURL(service?.serviceEndpoint);
        if (doc.id !== did || !endpoint || endpoint.pathname !== "/" || endpoint.search || endpoint.hash)
            throw new Error("Invalid public repository endpoint");
        return endpoint.origin;
    }
    async function* pages(base, args, field) {
        const cursors = new Set();
        let cursor;
        do {
            const query = new URLSearchParams({ ...args, limit: "100" });
            if (cursor) query.set("cursor", cursor);
            const data = await json(base + "?" + query);
            if (!Array.isArray(data[field])) throw new Error("Malformed record page");
            yield data[field].filter(x => x && typeof x === "object");
            cursor = data.cursor;
            if (!cursor) return;
            if (typeof cursor !== "string" || cursors.has(cursor) || cursors.size >= 199)
                throw new Error("Incomplete pagination");
            cursors.add(cursor);
        } while (!signal.aborted);
    }
    async function* records(did, collection) {
        if (!identities.has(did)) identities.set(did, resolve(did));
        const base = await identities.get(did);
        yield* pages(base + "/xrpc/com.atproto.repo.listRecords", { repo: did, collection }, "records");
    }
    async function list(did, collection) {
        const result = [];
        for await (const page of records(did, collection)) result.push(...page);
        return result;
    }
    function publisher(did) {
        if (!publishers.has(did)) publishers.set(did,
            Promise.all([PACKAGE, RELEASE, YANK].map(c => list(did, c)))
                .then(([p, r, y]) => publications(did, p, r, y)));
        return publishers.get(did);
    }
    async function* backlinks() {
        for await (const rows of pages("https://constellation.microcosm.blue/links",
            { target: ANCHOR, collection: PACKAGE, path: ".registry" }, "linking_records")) {
            yield rows.filter(r => r.collection === PACKAGE && NAME.test(r.rkey)).map(r => r.did);
        }
    }
    async function* relay() {
        for await (const rows of pages("https://bsky.network/xrpc/com.atproto.sync.listReposByCollection",
            { collection: PACKAGE }, "repos")) yield rows.map(r => r.did);
    }
    async function scan(update) {
        const seen = new Set();
        const hydrated = new Set();
        async function hydrate(did) {
            if (hydrated.has(did)) return;
            hydrated.add(did);
            try {
                for (const item of await publisher(did)) update({ kind: "package", item });
            } catch {
                update({ kind: "unavailable", did });
            }
        }
        // Stream grants immediately, independent of the time each publisher
        // takes to answer. Five independent workers consume the grants in order.
        async function official() {
            const workers = Array(5).fill(Promise.resolve());
            let next = 0;
            for await (const page of records(INDEX, ENTRY)) {
                const grants = page.map(asGrant).filter(Boolean);
                update({ kind: "grants", grants });
                for (const { did } of grants) {
                    workers[next] = workers[next].then(() => !signal.aborted && hydrate(did));
                    next = (next + 1) % workers.length;
                }
            }
            await Promise.all(workers);
        }
        async function discover(stream) {
            for await (const page of stream) {
                const candidates = page.filter(did => identity(did) && !seen.has(did));
                for (const did of candidates) seen.add(did);
                const work = async () => {
                    while (candidates.length && !signal.aborted) await hydrate(candidates.shift());
                };
                await Promise.all([work(), work()]);
            }
        }
        await Promise.all([["official", official()], ["backlinks", discover(backlinks())],
            ["relay", discover(relay())]].map(async ([source, work]) => {
            try {
                await work;
                update({ kind: "finish", source, ok: true });
            } catch {
                update({ kind: "finish", source, ok: false });
            }
        }));
    }
    return { scan, publisher };
}
