import { ATTESTATION, DERIVATION, ENDORSEMENT, ENTRY, METADATA, PACKAGE, PROFILE, RELEASE, REQUEST,
    REVOCATION, SUCCESSION, WORKSPACE, WORKSPACE_DERIVATION, WORKSPACE_ENTRY, WORKSPACE_METADATA, WORKSPACE_RELEASE,
    WORKSPACE_REQUEST, YANK } from "./catalog.js";

const mutable = new Set([PROFILE, METADATA, WORKSPACE_METADATA, YANK, REQUEST, WORKSPACE_REQUEST, ENTRY, WORKSPACE_ENTRY]);
export const editCollections = [...mutable, PACKAGE, RELEASE, WORKSPACE, WORKSPACE_RELEASE,
    SUCCESSION, DERIVATION, WORKSPACE_DERIVATION, ENDORSEMENT, ATTESTATION, REVOCATION];

export function recordEditScope(collections) {
    return ["atproto", ...editCollections.filter(collection => collections.has(collection))
        .map(collection => "repo:" + collection + "?action=create" + (mutable.has(collection) ? "&action=update" : ""))].join(" ");
}

export function recordWriteCollections(scope) {
    const grants = typeof scope === "string" ? scope.trim().split(/\s+/) : [];
    const requested = new Map();
    if (!grants.includes("atproto")) return new Set();
    for (const grant of grants) {
        if (grant === "atproto") continue;
        const [resource, query, extra] = grant.split("?");
        const collection = resource.slice(5);
        if (!resource.startsWith("repo:") || !editCollections.includes(collection) || !query || extra !== undefined)
            return new Set();
        const parameters = new URLSearchParams(query);
        const actions = parameters.getAll("action");
        if ([...parameters.keys()].some(key => key !== "action") ||
            !actions.length || actions.some(action => action !== "create" && !(mutable.has(collection) && action === "update")))
            return new Set();
        if (!requested.has(collection)) requested.set(collection, new Set());
        for (const action of actions) requested.get(collection).add(action);
    }
    return new Set([...requested].filter(([collection, actions]) => actions.size === (mutable.has(collection) ? 2 : 1)).map(([collection]) => collection));
}

export async function putEditableRecord(session, { repo, collection, rkey, uri, existing, value, label }, signal) {
    if (session?.sub !== repo || !editCollections.includes(collection) || value.$type !== collection ||
        uri !== `at://${repo}/${collection}/${rkey}` ||
        (existing && (!mutable.has(collection) || !existing.cid || existing.uri !== uri)))
        throw new Error("The record does not match the signed-in account or cannot be changed in place.");
    const replace = mutable.has(collection);
    const method = replace ? "putRecord" : "createRecord";
    const response = await session.fetchHandler("/xrpc/com.atproto.repo." + method, {
        method: "POST",
        signal,
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ repo, collection, rkey, swapRecord: replace ? existing?.cid ?? null : undefined, record: value }),
    });
    if (!response.ok) {
        const error = await response.json().catch(() => null);
        if (error?.error === "InvalidSwap")
            throw new Error("The " + label + " changed. Reload it before saving.", { cause: "InvalidSwap" });
        if (response.status === 401 || response.status === 403 || ["ExpiredToken", "InvalidToken"].includes(error?.error))
            throw new Error("The account session expired. Sign in again to save the " + label + ".");
        throw new Error("The publisher’s server could not save the " + label + ".");
    }
    const saved = await response.json();
    if (saved.uri !== uri || typeof saved.cid !== "string" || !saved.cid)
        throw new Error("The publisher’s server returned an unexpected record.");
    return { uri, cid: saved.cid, value };
}
