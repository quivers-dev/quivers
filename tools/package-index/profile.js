import { PROFILE, PROFILE_KEY, identity, profileURI, publicURL } from "./catalog.js";

const permission = "repo:" + PROFILE;
export const PROFILE_SCOPE = "atproto " + permission + "?action=create&action=update";

export const MAX_PROFILE_LINKS = 12;
const bytes = new TextEncoder();
const graphemes = typeof Intl.Segmenter === "function" ? new Intl.Segmenter() : null;

function profileLinkURL(value) {
    if (typeof value !== "string" || value.length > 2048) return null;
    try {
        const url = new URL(value);
        if (url.protocol === "https:" && !url.username && !url.password && bytes.encode(url.href).length <= 2048)
            return url.href;
    } catch {
        // Ignore malformed public links. The edit form reports them on save.
    }
    return null;
}

function validLabel(label) {
    if (label.length > 256 || bytes.encode(label).length > 256) return false;
    return Array.from(graphemes ? graphemes.segment(label) : label).length <= 64;
}

export function readProfileLinks(value) {
    if (!Array.isArray(value)) return [];
    return value.slice(0, MAX_PROFILE_LINKS).flatMap((row, index) => {
        const url = profileLinkURL(row?.url);
        const label = typeof row?.label === "string" ? row.label.trim() : "";
        return url ? [{ url, label: validLabel(label) ? label : "", index }] : [];
    });
}

function profileLinks(fields, previous) {
    if (!Array.isArray(fields) || fields.length > MAX_PROFILE_LINKS) {
        throw new Error("A publisher profile can have up to 12 links.");
    }
    const links = [];
    for (const row of fields) {
        const label = row.label.trim();
        const address = row.url.trim();
        if (!label && !address) continue;
        const url = profileLinkURL(address);
        if (!url || !validLabel(label))
            throw new Error("Use an HTTPS URL without credentials and a label up to 64 characters per link.");

        const prior = Number.isInteger(row.index) && Array.isArray(previous) ? previous[row.index] : null;
        const link = { ...prior, url };
        if (label) link.label = label;
        else delete link.label;
        links.push(link);
    }
    return links;
}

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

    const value = { ...existing?.value, $type: PROFILE, displayName, description };
    if (website) value.website = website.href;
    else delete value.website;
    if (fields.links !== undefined) {
        const links = profileLinks(fields.links, existing?.value?.links);
        if (links.length) value.links = links;
        else delete value.links;
    }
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
