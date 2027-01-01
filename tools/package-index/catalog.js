// Public records only. A backlink or a relay response is a hint to read a
// repository. Only the index's own entries can make a name official.
export const INDEX = "did:plc:f5ikyd5ukm7tugfwrqb5mbpq";
export const ANCHOR = "https://quivers.dev/packages/";
export const REQUEST = "dev.quivers.package.grantRequest";
export const ENTRY = "dev.quivers.index.entry";
export const WORKSPACE_REQUEST = "dev.quivers.workspace.grantRequest";
export const WORKSPACE_ENTRY = "dev.quivers.index.workspaceEntry";
export const PACKAGE = "dev.quivers.package.package";
export const METADATA = "dev.quivers.package.metadata";
export const RELEASE = "dev.quivers.package.version";
export const YANK = "dev.quivers.package.yank";
export const WORKSPACE = "dev.quivers.workspace.workspace";
export const WORKSPACE_METADATA = "dev.quivers.workspace.metadata";
export const WORKSPACE_RELEASE = "dev.quivers.workspace.release";
export const PROFILE = "dev.quivers.actor.profile";
export const PROFILE_KEY = "self";
export const SUCCESSION = "dev.quivers.package.succession";
export const DERIVATION = "dev.quivers.package.derivation";
export const WORKSPACE_DERIVATION = "dev.quivers.workspace.derivation";
export const ENDORSEMENT = "dev.quivers.provenance.endorsement";
export const REVOCATION = "dev.quivers.provenance.revocation";
export const ATTESTATION = "dev.quivers.index.attestation";
// Collections a publisher's repository may hold about provenance. Each is
// optional: a repository without one answers with an empty list or an error.
export const PROVENANCE_COLLECTIONS = [SUCCESSION, DERIVATION, WORKSPACE_DERIVATION, ENDORSEMENT, REVOCATION];
export const NAME = /^[a-z_][a-z0-9_]{0,127}$/;
export const VERSION = /^(0|[1-9]\d{0,14})\.(0|[1-9]\d{0,14})\.(0|[1-9]\d{0,14})$/;
export const TID = /^[234567abcdefghij][234567abcdefghijklmnopqrstuvwxyz]{12}$/;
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

export function blueskyAvatarURL(value) {
    const url = publicURL(value);
    return url?.hostname === "cdn.bsky.app" ? url.href : null;
}

export function identity(did) {
    if (typeof did !== "string" || did.length > 256) return null;
    if (PLC.test(did)) return "https://plc.directory/" + did;
    const domain = WEB.exec(did)?.[1];
    if (domain && publicURL("https://" + domain)) return "https://" + domain + "/.well-known/did.json";
    return null;
}

// A package's name is workspace/member, or the member alone for a standalone
// package. Its record key joins the same parts with a dot.
function namedParts(parts, separator) {
    if (typeof parts !== "string") return null;
    const [member, workspace, extra] = parts.split(separator).reverse();
    if (extra !== undefined || !NAME.test(member) || (workspace !== undefined && !NAME.test(workspace))) return null;
    const prefix = mark => workspace === undefined ? member : workspace + mark + member;
    return { name: prefix("/"), member, workspace, key: prefix(".") };
}

export function packageName(text) {
    return namedParts(text, "/");
}

export function reference(uri) {
    if (typeof uri !== "string") return null;
    const [, did, key] = /^at:\/\/([^/]+)\/dev\.quivers\.package\.package\/([^/]+)$/.exec(uri) || [];
    const named = identity(did) && namedParts(key, ".");
    return named ? { did, ...named, uri } : null;
}

// The record of the workspace a package's key names, in the same repository.
export function workspaceURI(pack) {
    return pack.workspace && `at://${pack.did}/${WORKSPACE}/${pack.workspace}`;
}

export function packageMetadataURI(packageURI) {
    const pack = reference(packageURI);
    return pack && `at://${pack.did}/${METADATA}/${pack.key}`;
}

export function workspaceReference(uri) {
    if (typeof uri !== "string") return null;
    const [, did, name] = /^at:\/\/([^/]+)\/dev\.quivers\.workspace\.workspace\/([^/]+)$/.exec(uri) || [];
    return identity(did) && NAME.test(name) ? { did, name, uri } : null;
}

function keyedRelease(uri, collection, owner) {
    if (typeof uri !== "string") return null;
    const prefix = /^at:\/\/([^/]+)\//.exec(uri);
    const did = prefix?.[1];
    if (!identity(did) || !uri.startsWith(`at://${did}/${collection}/`)) return null;
    const [key, version, extra] = uri.slice(`at://${did}/${collection}/`.length).split(":");
    const publication = (owner === PACKAGE ? reference : workspaceReference)(`at://${did}/${owner}/${key}`);
    if (extra !== undefined || !publication || !VERSION.test(version ?? "")) return null;
    return { ...publication, version, uri, publication: publication.uri };
}

// A version record's key is its package's key, a colon and the version.
export function releaseReference(uri) {
    return keyedRelease(uri, RELEASE, PACKAGE);
}

export function workspaceReleaseReference(uri) {
    return keyedRelease(uri, WORKSPACE_RELEASE, WORKSPACE);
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
    // A package of a workspace is official through its workspace's grant.
    const ref = reference(v.package);
    if (!ref || ref.workspace || ref.name !== v.name || record.uri !== `at://${INDEX}/${ENTRY}/${ref.name}`) return null;
    return { ...ref, status: v.status };
}

export function asWorkspaceGrant(record) {
    const v = record?.value;
    if (v?.$type !== WORKSPACE_ENTRY || !["active", "deprecated", "transferred"].includes(v.status)) return null;
    const ref = workspaceReference(v.workspace);
    if (!ref || ref.name !== v.name || record.uri !== `at://${INDEX}/${WORKSPACE_ENTRY}/${ref.name}`) return null;
    return { ...ref, status: v.status };
}

function array(value) { return Array.isArray(value) ? value : []; }

const encoder = new TextEncoder();
const line = (value, bytes) => typeof value === "string" && value.length <= bytes &&
    encoder.encode(value).length <= bytes && !/[\p{Cc}\p{Zl}\p{Zp}]/u.test(value) ? value.trim() : "";

export function wikidataEntityURI(id) {
    return /^Q[1-9]\d{0,19}$/.test(id) ? "https://www.wikidata.org/entity/" + id : null;
}

export function packageTopicLabel(value) {
    return line(value, 128);
}

export function packageTopicURI(value) {
    const target = line(value, 2048);
    const url = publicURL(target);
    if (url && ["www.wikidata.org", "wikidata.org"].includes(url.hostname) && !url.search && !url.hash) {
        const entity = /^\/(?:wiki|entity)\/(Q[1-9]\d{0,19})$/.exec(url.pathname)?.[1];
        if (entity) return wikidataEntityURI(entity);
    }
    const at = /^at:\/\/(did:[a-z]+:[a-zA-Z0-9._:%-]+)\/[a-zA-Z][a-zA-Z0-9-]*(?:\.[a-zA-Z][a-zA-Z0-9-]*){2,}\/([a-zA-Z0-9._~:-]{1,512})$/.exec(target);
    return !/\s/u.test(target) && (url || (at && at[2] !== "." && at[2] !== "..")) ? target : undefined;
}

// An example is <source>/<package>/examples/<name>.qvr.md. A list from a
// manifest or a metadata record keeps its order; a name that is not an
// identifier, or repeats, is dropped rather than read.
export const EXAMPLE = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/;
export const EXAMPLE_LIMIT = 64;
export function exampleNames(value) {
    if (!Array.isArray(value)) return null;
    return [...new Set(value.filter(name => typeof name === "string" && EXAMPLE.test(name)))].slice(0, EXAMPLE_LIMIT);
}

export function catalogDescription(value) {
    return line(value, 640);
}

export function metadataFields(value) {
    const tags = [];
    const seen = new Set();
    for (const tag of array(value.tags).slice(0, 12)) {
        const label = packageTopicLabel(tag?.label);
        if (!label) continue;
        const uri = packageTopicURI(tag.uri);
        const key = uri ? "uri:" + uri : "label:" + label.toLowerCase();
        if (seen.has(key)) continue;
        seen.add(key);
        tags.push({ label, uri });
    }
    const source = publicURL(line(value.source, 2048));
    const fields = { description: line(value.description, 640), tags };
    if (source && !source.search && !source.hash) fields.source = source.href;
    // An empty list leaves the order to the release's files.
    const examples = exampleNames(value.examples);
    if (examples?.length) fields.examples = examples;
    return fields;
}

function dataPins(rows) {
    return array(rows).slice(0, 1024).flatMap(pin => {
        const name = line(pin?.name, 256), location = line(pin?.location, 1024);
        if (!name || !location || !["file", "layers"].includes(pin.source) ||
            typeof pin.blake3 !== "string" || !/^[a-f0-9]{64}$/i.test(pin.blake3)) return [];
        const entry = { name, source: pin.source, location, blake3: pin.blake3 };
        if (pin.source === "layers") {
            entry.uri = line(pin.uri, 2048);
            entry.revision = line(pin.revision, 128);
            entry.schema = line(pin.schema, 128);
            if (Number.isSafeInteger(pin.records) && pin.records >= 0) entry.records = pin.records;
        }
        return [entry];
    });
}

function recordTimestamp(value) {
    return typeof value === "string" && value.length <= 64 && Number.isFinite(Date.parse(value)) ? value : undefined;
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
        if (ref?.did !== did || ref.member !== value?.name || value.$type !== PACKAGE ||
            value.workspace !== workspaceURI(ref) ||
            typeof value.source !== "string" || typeof cid !== "string" || !cid) continue;
        byURI.set(uri, { ...ref, versions: [], cid });
    }
    for (const { uri, value } of metadata) {
        const owner = byURI.get(value?.package);
        if (owner && value.$type === METADATA && uri === `at://${did}/${METADATA}/${owner.key}`)
            owner.metadata = metadataFields(value);
    }
    for (const { uri, value: v, cid } of releases) {
        const owner = byURI.get(v?.package?.uri);
        if (!owner || v.$type !== RELEASE || v.name !== owner.member ||
            typeof v.package.cid !== "string" || !v.package.cid ||
            typeof cid !== "string" || !cid || typeof v.version !== "string" || !VERSION.test(v.version) ||
            uri !== `at://${did}/${RELEASE}/${owner.key}:${v.version}` ||
            typeof v.git !== "string" || typeof v.commit !== "string" ||
            !/^(?:[a-f\d]{40}|[a-f\d]{64})$/i.test(v.commit)) continue;
        const modulePath = p => typeof p === "string" && p.length <= 1024 && p.split(".")[0] === owner.member &&
            p.split(".").every(part => /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(part));
        const modules = array(v.modules).map(m => m?.path).filter(modulePath);
        // Module pins decide content identity between two version records.
        const pins = array(v.modules).filter(m => modulePath(m?.path) &&
            [m.core, m.interface].every(hash => typeof hash === "string" && hash.length <= 128))
            .map(({ path, core, interface: face }) => ({ path, core, interface: face }))
            .sort((a, b) => a.path.localeCompare(b.path));
        const dependencies = array(v.dependencies).filter(d =>
            typeof d?.name === "string" && reference(d.package)?.member === d.name &&
            typeof d.minimum === "string" && VERSION.test(d.minimum));
        owner.versions.push({
            version: v.version, name: owner.name, member: owner.member, git: v.git, commit: v.commit, uri, cid,
            createdAt: recordTimestamp(v.createdAt),
            subdir: v.subdir ?? "", quivers: typeof v.quivers === "string" ? v.quivers : "",
            documentation: publicURL(v.documentation)?.href, dependencies, data: dataPins(v.data),
            modules: [...new Set(modules)].sort(), pins, yanked: unavailable.get(uri) === cid,
        });
    }
    return [...byURI.values()].filter(p => p.versions.length).map(p => ({
        ...p, versions: p.versions.sort(newer),
    }));
}

function workspacePath(path) {
    if (path === ".") return true;
    return typeof path === "string" && path.length <= 1024 && encoder.encode(path).length <= 1024 &&
        !/[\\?#\p{Cc}\p{Zl}\p{Zp}]/u.test(path) && !/^[a-z][a-z+.-]*:/i.test(path) &&
        path.split("/").every(part => part && part !== "." && part !== "..");
}

function workspaceMembers(did, workspace, members) {
    if (!Array.isArray(members) || !members.length || members.length > 128) return null;
    const paths = new Set(), names = new Set();
    const result = [];
    for (const member of members) {
        const pack = reference(member?.package?.uri);
        const release = member?.release;
        const path = member?.path;
        if (pack?.did !== did || pack.workspace !== workspace || typeof member.package.cid !== "string" || !member.package.cid ||
            typeof release?.uri !== "string" || typeof release.cid !== "string" || !release.cid ||
            !workspacePath(path) || paths.has(path) || names.has(pack.member)) return null;
        const prefix = `at://${did}/${RELEASE}/${pack.key}:`;
        const version = release.uri.slice(prefix.length);
        if (!release.uri.startsWith(prefix) || !VERSION.test(version)) return null;
        paths.add(path);
        names.add(pack.member);
        result.push({ ...pack, version, path, cid: member.package.cid, release: { uri: release.uri, cid: release.cid } });
    }
    return result;
}

export function workspacePublications(did, workspaces, releases, metadata = []) {
    if (!identity(did)) return [];
    const byURI = new Map();
    for (const { uri, value, cid } of workspaces) {
        const ref = workspaceReference(uri);
        if (ref?.did !== did || ref.name !== value?.name || value.$type !== WORKSPACE ||
            value.registry !== ANCHOR || typeof value.source !== "string" || typeof cid !== "string" || !cid) continue;
        byURI.set(uri, { ...ref, cid, versions: [] });
    }
    for (const { uri, value } of metadata) {
        const owner = byURI.get(value?.workspace);
        if (owner && value.$type === WORKSPACE_METADATA && uri === `at://${did}/${WORKSPACE_METADATA}/${owner.name}`) {
            owner.displayName = line(value.displayName, 256);
            owner.description = line(value.description, 640);
        }
    }
    for (const { uri, value, cid } of releases) {
        const owner = byURI.get(value?.workspace?.uri);
        if (!owner || value.$type !== WORKSPACE_RELEASE || value.workspace.cid !== owner.cid ||
            value.name !== owner.name || typeof cid !== "string" || !cid ||
            typeof value.version !== "string" || !VERSION.test(value.version) ||
            uri !== `at://${did}/${WORKSPACE_RELEASE}/${owner.name}:${value.version}` ||
            typeof value.commit !== "string" || !/^(?:[a-f\d]{40}|[a-f\d]{64})$/i.test(value.commit) ||
            !workspacePath(value.subdir === undefined || value.subdir === "" ? "." : value.subdir)) continue;
        const git = publicURL(value.git);
        const members = workspaceMembers(did, owner.name, value.members);
        if (!git || git.search || git.hash || !members) continue;
        owner.versions.push({
            version: value.version, uri, cid, git: git.href, commit: value.commit, members,
            createdAt: recordTimestamp(value.createdAt),
            subdir: value.subdir || "", documentation: publicURL(value.documentation)?.href,
        });
    }
    return [...byURI.values()].filter(item => item.versions.length).map(item => ({
        ...item, versions: item.versions.sort(newer),
    }));
}

export function registry(fetcher, signal) {
    const identities = new Map(), handles = new Map(), publishers = new Map(), workspacePublishers = new Map();
    const avatars = new Map();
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
    async function record(did, collection, rkey, requestSignal = signal) {
        const { base } = await account(did);
        const query = new URLSearchParams({ repo: did, collection, rkey });
        const fresh = (url, options) => fetcher(url, { ...options, cache: "no-store" });
        let row;
        try {
            row = JSON.parse(await readText(fresh, base + "/xrpc/com.atproto.repo.getRecord?" + query, requestSignal));
        } catch (error) {
            if (error.code === "RecordNotFound") return null;
            throw error;
        }
        if (row?.uri !== `at://${did}/${collection}/${rkey}` || row.value?.$type !== collection ||
            typeof row.cid !== "string" || !row.cid) throw new Error("Invalid record from the publisher’s repository.");
        return row;
    }
    async function packageMetadata(packageURI, requestSignal = signal) {
        const pack = reference(packageURI);
        if (!pack) throw new Error("Invalid package");
        const { base } = await account(pack.did);
        const query = new URLSearchParams({ repo: pack.did, collection: METADATA, rkey: pack.key });
        let record;
        try {
            const fresh = (url, options) => fetcher(url, { ...options, cache: "no-store" });
            record = JSON.parse(await readText(fresh, base + "/xrpc/com.atproto.repo.getRecord?" + query,
                requestSignal, 32_000));
        } catch (error) {
            if (error.code === "RecordNotFound") return null;
            throw error;
        }
        if (record?.uri !== packageMetadataURI(packageURI) || record.value?.$type !== METADATA ||
            record.value.package !== packageURI || typeof record.cid !== "string" || !record.cid)
            throw new Error("Invalid package metadata record");
        return record;
    }
    function avatar(did) {
        if (!avatars.has(did)) {
            if (avatars.size === 48) avatars.delete(avatars.keys().next().value);
            avatars.set(did, readAvatar(did));
        }
        return avatars.get(did);
    }
    async function readAvatar(did) {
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
                credentials: "omit", referrerPolicy: "no-referrer", redirect: "manual",
                signal: AbortSignal.any([signal, AbortSignal.timeout(8000)]),
            });
            if (response.type === "opaqueredirect") {
                const url = "https://public.api.bsky.app/xrpc/app.bsky.actor.getProfile?" + new URLSearchParams({ actor: did });
                const profile = JSON.parse(await readText(fetcher, url, signal, 32_000));
                return profile?.did === did ? blueskyAvatarURL(profile.avatar) : null;
            }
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

    async function* pages(base, args, field, limit = 100) {
        const cursors = new Set();
        let cursor;
        do {
            const query = new URLSearchParams({ ...args, limit });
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
        // Workspace releases can each enumerate 128 strong reference pairs.
        const limit = collection === WORKSPACE_RELEASE ? 16 : 100;
        yield* pages(base + "/xrpc/com.atproto.repo.listRecords", { repo: did, collection }, "records", limit);
    }
    async function list(did, collection) {
        const result = [];
        for await (const page of records(did, collection)) result.push(...page);
        return result;
    }
    function repository(did) {
        if (!publishers.has(did)) publishers.set(did,
            Promise.all([
                list(did, PACKAGE), list(did, RELEASE), list(did, YANK),
                list(did, METADATA).catch(() => []),
                ...PROVENANCE_COLLECTIONS.map(collection => list(did, collection).catch(() => [])),
            ]).then(([p, r, y, m, ...rest]) => ({
                items: publications(did, p, r, y, m),
                provenance: Object.fromEntries(PROVENANCE_COLLECTIONS.map((collection, i) => [collection, rest[i]])),
            })));
        return publishers.get(did);
    }
    function publisher(did) {
        return repository(did).then(({ items }) => items);
    }
    // The raw provenance records of one repository, keyed by collection.
    function provenance(did) {
        return repository(did).then(({ provenance }) => provenance);
    }
    let attested;
    function attestations() {
        attested ??= list(INDEX, ATTESTATION).catch(() => []);
        return attested;
    }
    // Repositories holding a record that links to target at path. A hint
    // only: the records are read and checked from those repositories.
    async function linking(target, collection, path) {
        const dids = new Set();
        for await (const rows of pages("https://constellation.microcosm.blue/links",
            { target, collection, path }, "linking_records")) {
            for (const row of rows) if (row.collection === collection && TID.test(row.rkey) && identity(row.did)) dids.add(row.did);
        }
        return [...dids];
    }
    function workspaces(did) {
        if (!workspacePublishers.has(did)) workspacePublishers.set(did,
            Promise.all([
                list(did, WORKSPACE), list(did, WORKSPACE_RELEASE), list(did, WORKSPACE_METADATA).catch(() => []),
            ]).then(([w, r, m]) => workspacePublications(did, w, r, m)));
        return workspacePublishers.get(did);
    }
    async function* backlinks(collection) {
        for await (const rows of pages("https://constellation.microcosm.blue/links",
            { target: ANCHOR, collection, path: ".registry" }, "linking_records")) {
            yield rows.filter(r => r.collection === collection && namedParts(r.rkey, ".")).map(r => r.did);
        }
    }
    async function* relay(collection) {
        for await (const rows of pages("https://bsky.network/xrpc/com.atproto.sync.listReposByCollection",
            { collection }, "repos")) yield rows.map(r => r.did);
    }
    async function discover(stream, seen, hydrate) {
        for await (const page of stream) {
            const candidates = [...new Set(page.filter(did => identity(did) && !seen.has(did)))];
            for (const did of candidates) seen.add(did);
            async function work() {
                while (candidates.length && !signal.aborted) await hydrate(candidates.shift());
            }
            await Promise.all([work(), work()]);
        }
    }
    function report(sources, update) {
        return Promise.all(sources.map(async ([source, work]) => {
            try {
                await work;
                update({ kind: "finish", source, ok: true });
            } catch {
                update({ kind: "finish", source, ok: false });
            }
        }));
    }
    async function readWorkspaces(did, update) {
        try {
            for (const item of await workspaces(did)) update({ kind: "workspace", item });
        } catch {
            update({ kind: "workspace-unavailable", did });
        }
    }
    async function scan(update) {
        const hydrateWorkspaces = did => readWorkspaces(did, update);
        const seen = new Set();
        const hydrated = new Set();
        async function hydrate(did) {
            if (hydrated.has(did)) return;
            hydrated.add(did);
            try {
                const { items, provenance } = await repository(did);
                for (const item of items) update({ kind: "package", item });
                update({ kind: "provenance", did, records: provenance });
            } catch {
                update({ kind: "unavailable", did });
            }
        }
        // Stream grants immediately, independent of the time each publisher
        // takes to answer. Five independent workers consume the grants in order.
        async function official() {
            const workers = Array(5).fill(Promise.resolve());
            let next = 0;
            function queue(work) {
                workers[next] = workers[next].then(() => !signal.aborted && work());
                next = (next + 1) % workers.length;
            }
            async function read(collection, parse, kind, work) {
                for await (const page of records(INDEX, collection)) {
                    const grants = page.map(parse).filter(Boolean);
                    update({ kind, grants });
                    for (const { did } of grants) queue(() => work(did));
                }
            }
            await Promise.all([
                read(ENTRY, asGrant, "grants", hydrate),
                // The releases of a granted workspace list its official packages.
                read(WORKSPACE_ENTRY, asWorkspaceGrant, "workspace-grants", did => Promise.all([hydrate(did), hydrateWorkspaces(did)])),
            ]);
            await Promise.all(workers);
        }
        // Claim authors are found like publishers, by the collections they
        // hold. Their endorsers are read once a claim names them.
        async function attestationsOf() {
            update({ kind: "attestations", records: await attestations() });
        }
        await report([["official", official()],
            ["backlinks", discover(backlinks(PACKAGE), seen, hydrate)],
            ["relay", discover(relay(PACKAGE), seen, hydrate)],
            ["provenance-relay", Promise.all([SUCCESSION, DERIVATION].map(collection =>
                discover(relay(collection), seen, hydrate)))],
            ["attestations", attestationsOf()]], update);
    }
    function scanWorkspaces(update) {
        const seen = new Set();
        async function hydrate(did) {
            await readWorkspaces(did, update);
            // Workspace claims live beside the workspace releases they target.
            await provenance(did).then(records => update({ kind: "provenance", did, records }), () => {});
        }
        return report([
            ["workspace-backlinks", discover(backlinks(WORKSPACE), seen, hydrate)],
            ["workspace-relay", discover(relay(WORKSPACE), seen, hydrate)],
        ], update);
    }
    return { scan, scanWorkspaces, record, list, discover, relay, publisher, provenance, attestations, linking, workspaces, handle, profile, avatar, packageMetadata };
}
