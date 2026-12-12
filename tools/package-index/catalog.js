// Public records only. A backlink or a relay response is a hint to read a
// repository. Only the index's own entry can confer a short name.
export const INDEX = "did:plc:f5ikyd5ukm7tugfwrqb5mbpq";
export const ANCHOR = "https://quivers.dev/packages/";
export const ENTRY = "dev.quivers.index.entry";
export const PACKAGE = "dev.quivers.package.package";
export const METADATA = "dev.quivers.package.metadata";
export const RELEASE = "dev.quivers.package.version";
export const YANK = "dev.quivers.package.yank";
export const PROFILE = "dev.quivers.actor.profile";
export const PROFILE_KEY = "self";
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

export function handleName(value) {
    if (typeof value !== "string" || value.length > 253 || value.endsWith(".") || !publicURL("https://" + value)) return null;
    const labels = value.split(".");
    if (labels.some(label => !/^[a-z0-9-]{1,63}$/i.test(label) || label.startsWith("-") || label.endsWith("-"))) return null;
    return value.toLowerCase();
}

export async function resolveHandle(fetcher, handle, signal) {
    if (handleName(handle) !== handle) return null;
    const endpoint = "https://public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle";
    const { did } = JSON.parse(await readText(fetcher, endpoint + "?" + new URLSearchParams({ handle }), signal, 8_000));
    return identity(did) ? did : null;
}

export function profileURI(did) {
    return `at://${did}/${PROFILE}/${PROFILE_KEY}`;
}

export async function readText(fetcher, url, signal, bytes = 2_000_000) {
    const r = await fetcher(url, {
        credentials: "omit", referrerPolicy: "no-referrer", redirect: "error",
        signal: AbortSignal.any([signal, AbortSignal.timeout(8000)]),
    });
    if (!r.ok) {
        let data;
        // XRPC reports a missing record with an error name. Keep transport failures distinct.
        try { data = JSON.parse(await readBody(r, 8_000)); } catch { /* invalid error body */ }
        throw Object.assign(new Error("Request failed (" + r.status + ")"), { status: r.status, code: data?.error });
    }
    return readBody(r, bytes);
}

async function* readChunks(response, bytes) {
    if (Number(response.headers.get("content-length")) > bytes || !response.body) throw new Error("Invalid response size");
    const reader = response.body.getReader();
    while (true) {
        const { done, value } = await reader.read();
        if (done) return;
        bytes -= value.byteLength;
        if (bytes < 0) {
            await reader.cancel();
            throw new Error("Response too large");
        }
        yield value;
    }
}

async function readBody(response, bytes) {
    const decoder = new TextDecoder("utf-8", { fatal: true });
    let text = "";
    for await (const chunk of readChunks(response, bytes)) text += decoder.decode(chunk, { stream: true });
    return text + decoder.decode();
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

function metadataFields(value) {
    const encoder = new TextEncoder();
    const line = (value, bytes) => typeof value === "string" &&
        encoder.encode(value).length <= bytes && !/[\p{Cc}\p{Zl}\p{Zp}]/u.test(value) ? value.trim() : "";
    const tags = [];
    const seen = new Set();
    for (const tag of array(value.tags).slice(0, 12)) {
        const label = line(tag?.label, 128);
        if (!label) continue;
        const target = line(tag.uri, 2048);
        const at = /^at:\/\/(did:[a-z]+:[a-zA-Z0-9._:%-]+)\/[a-zA-Z][a-zA-Z0-9-]*(?:\.[a-zA-Z][a-zA-Z0-9-]*){2,}\/([a-zA-Z0-9._~:-]{1,512})$/.exec(target);
        const url = publicURL(target);
        const uri = !/\s/u.test(target) && (url || (at && at[2] !== "." && at[2] !== ".."))
            ? target : undefined;
        const key = uri ? "uri:" + uri : "label:" + label.toLowerCase();
        if (seen.has(key)) continue;
        seen.add(key);
        tags.push({ label, uri });
    }
    return { description: line(value.description, 640), tags };
}

export function publications(did, packages, releases, yanks, metadata = []) {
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
    for (const { uri, value } of metadata) {
        const owner = byURI.get(value?.package);
        if (owner && value.$type === METADATA && uri === `at://${did}/${METADATA}/${owner.name}`)
            owner.metadata = metadataFields(value);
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
            documentation: publicURL(v.documentation)?.href,
            description: typeof v.description === "string" ? v.description.slice(0, 1024) : "", dependencies,
            modules: [...new Set(modules)].sort(), yanked: unavailable.get(uri) === cid,
        });
    }
    return [...byURI.values()].filter(p => p.versions.length).map(p => ({
        ...p, versions: p.versions.sort(newer),
    }));
}

export function registry(fetcher, signal) {
    const identities = new Map(), handles = new Map(), publishers = new Map();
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
        const alias = array(doc.alsoKnownAs).find(value => typeof value === "string" && value.startsWith("at://"));
        return { base: endpoint.origin, alias: alias && handleName(alias.slice(5)) };
    }
    function account(did) {
        if (!identities.has(did)) identities.set(did, resolve(did));
        return identities.get(did);
    }
    function handle(did) {
        if (!handles.has(did)) handles.set(did, account(did).then(async ({ alias }) =>
            alias && await resolveHandle(fetcher, alias, signal) === did ? alias : null).catch(() => null));
        return handles.get(did);
    }
    async function profile(did) {
        const { base } = await account(did);
        const query = new URLSearchParams({ repo: did, collection: PROFILE, rkey: PROFILE_KEY });
        let record;
        try {
            record = JSON.parse(await readText(fetcher, base + "/xrpc/com.atproto.repo.getRecord?" + query, signal, 32_000));
        } catch (error) {
            if (error.code === "RecordNotFound") return null;
            throw error;
        }
        if (record?.uri !== profileURI(did) || record.value?.$type !== PROFILE || typeof record.cid !== "string" || !record.cid)
            throw new Error("Invalid publisher profile record");
        return record;
    }
    async function avatar(did) {
        try {
            const { base } = await account(did);
            const collection = "app.bsky.actor.profile";
            const query = new URLSearchParams({ repo: did, collection, rkey: "self" });
            const record = JSON.parse(await readText(fetcher, base + "/xrpc/com.atproto.repo.getRecord?" + query, signal, 32_000));
            const avatar = record?.value?.avatar;
            if (record?.uri !== `at://${did}/${collection}/self` || record.value.$type !== collection ||
                avatar?.$type !== "blob" || !/^b[a-z2-7]{20,120}$/.test(avatar.ref?.$link || "") ||
                !["image/jpeg", "image/png", "image/webp"].includes(avatar.mimeType) ||
                !Number.isInteger(avatar.size) || avatar.size < 1 || avatar.size > 1_000_000) return null;
            const blobQuery = new URLSearchParams({ did, cid: avatar.ref.$link });
            const response = await fetcher(base + "/xrpc/com.atproto.sync.getBlob?" + blobQuery, {
                credentials: "omit", referrerPolicy: "no-referrer", redirect: "error",
                signal: AbortSignal.any([signal, AbortSignal.timeout(8000)]),
            });
            if (!response.ok || response.headers.get("content-type")?.split(";")[0] !== avatar.mimeType) return null;
            const chunks = [];
            let size = 0;
            for await (const chunk of readChunks(response, avatar.size)) {
                chunks.push(chunk);
                size += chunk.byteLength;
            }
            return size === avatar.size ? new Blob(chunks, { type: avatar.mimeType }) : null;
        } catch {
            return null;
        }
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
        const { base } = await account(did);
        yield* pages(base + "/xrpc/com.atproto.repo.listRecords", { repo: did, collection }, "records");
    }
    async function list(did, collection) {
        const result = [];
        for await (const page of records(did, collection)) result.push(...page);
        return result;
    }
    function publisher(did) {
        if (!publishers.has(did)) publishers.set(did,
            Promise.all([
                list(did, PACKAGE), list(did, RELEASE), list(did, YANK),
                list(did, METADATA).catch(() => []),
            ]).then(([p, r, y, m]) => publications(did, p, r, y, m)));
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
    return { scan, publisher, handle, profile, avatar };
}
