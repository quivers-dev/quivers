import { PROFILE, PROFILE_KEY, identity, profileURI, publicURL } from "./catalog.js";

const permission = "repo:" + PROFILE;
export const PROFILE_SCOPE = "atproto " + permission + "?action=create&action=update";

export function mayEditProfile(scope) {
    const scopes = typeof scope === "string" ? scope.trim().split(/\s+/) : [];
    const actions = new Set();
    for (const grant of scopes) {
        if (grant === "atproto") continue;
        const [resource, query, extra] = grant.split("?");
        if (resource !== permission || !query || extra !== undefined) return false;
        const parameters = new URLSearchParams(query);
        if ([...parameters.keys()].some(key => key !== "action")) return false;
        for (const action of parameters.getAll("action")) actions.add(action);
    }
    return scopes.includes("atproto") && actions.size === 2 && actions.has("create") && actions.has("update");
}

export async function saveProfile(session, did, fields, existing, signal) {
    const uri = profileURI(did);
    if (!identity(did) || session?.sub !== did) throw new Error("Sign in as this publisher to edit the profile.");
    const token = await session.getTokenInfo().catch(() => null);
    if (!token) throw new Error("The account session expired. Sign in again to save your profile.");
    if (!mayEditProfile(token.scope))
        throw new Error("Grant Quivers permission to create and update this profile.");
    if (existing !== null && (existing?.uri !== uri || typeof existing.cid !== "string" || !existing.cid))
        throw new Error("Reload the current profile before saving.");

    const displayName = fields.displayName.trim();
    const description = fields.description.trim();
    const url = fields.website.trim();
    const website = url ? publicURL(url) : null;
    if (Array.from(displayName).length > 64 || Array.from(description).length > 256 ||
        (url && (!website || website.href.length > 2048))) {
        throw new Error("Use a name up to 64 characters, a bio up to 256 characters, and an HTTPS website.");
    }

    const value = { $type: PROFILE, displayName, description, ...(website && { website: website.href }) };
    const response = await session.fetchHandler("/xrpc/com.atproto.repo.putRecord", {
        method: "POST",
        signal,
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ repo: did, collection: PROFILE, rkey: PROFILE_KEY, swapRecord: existing?.cid ?? null, record: value }),
    });
    if (!response.ok) {
        const error = await response.json().catch(() => null);
        if (error?.error === "InvalidSwap") throw new Error("The profile changed. Reload it before saving.");
        if (response.status === 401 || response.status === 403 || ["ExpiredToken", "InvalidToken"].includes(error?.error))
            throw new Error("The account session expired. Sign in again to save your profile.");
        throw new Error("The publisher’s server could not save the profile.");
    }
    const saved = await response.json();
    if (saved.uri !== uri || typeof saved.cid !== "string" || !saved.cid)
        throw new Error("The publisher’s server returned an unexpected profile.");
    return { uri, cid: saved.cid, value };
}
