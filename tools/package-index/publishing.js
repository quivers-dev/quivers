// Editors build a reviewable record from the catalog. Resolve every pinned
// reference again immediately before writing it to the publisher's own PDS.
import { TID } from "@atproto/common-web";
import { ATTESTATION, DERIVATION, ENDORSEMENT, ENTRY, INDEX, REQUEST, REVOCATION, SUCCESSION,
    WORKSPACE_DERIVATION, WORKSPACE_ENTRY, WORKSPACE_METADATA, WORKSPACE_REQUEST, YANK, identity, reference, releaseReference, workspaceReference } from "./catalog.js";
import { establish, memberRelation, parseClaims, parseEvidence, strongRef } from "./provenance.js";
import { editCollections, putEditableRecord, recordWriteCollections } from "./record-edit.js";

export const claimTypes = [SUCCESSION, DERIVATION, WORKSPACE_DERIVATION];
export const revocable = [...claimTypes, ENDORSEMENT, ATTESTATION];

function requireValue(value, message) {
    if (!value) throw new Error(message);
    return value;
}

function field(value, bytes) {
    const text = value.trim();
    requireValue(!/[\p{Cc}\p{Zl}\p{Zp}]/u.test(text) && new TextEncoder().encode(text).length <= bytes,
        "Use a single line of up to " + bytes + " UTF-8 bytes.");
    return text;
}

export async function requestKey(index, uri) {
    const bytes = new TextEncoder().encode(index + "\n" + uri);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    return [...digest].map(n => n.toString(16).padStart(2, "0")).join("");
}

export function recordParts(uri) {
    const [, did, collection, rkey] = /^at:\/\/([^/]+)\/([^/]+)\/([\w.~-][\w.:~-]{0,511})$/.exec(uri) || [];
    requireValue(identity(did) && editCollections.includes(collection) && rkey !== "." && rkey !== "..",
        "Choose a Quivers record with a DID-based AT URI.");
    return { did, collection, rkey };
}

export async function readRecord(client, uri, signal) {
    const { did, collection, rkey } = recordParts(uri);
    return client.record(did, collection, rkey, signal);
}

function problemCheck(problems) {
    if (problems.length) throw new Error(problems.map(p => p.message).join(" "));
}

function checkClaim(plan, state) {
    const claim = parseClaims(plan.repo, [{ ...plan, cid: "draft" }])[0];
    requireValue(claim, "Check the releases, account, and field lengths of the claim.");
    if (claim.kind === "workspace") {
        const { edges, problems } = memberRelation(claim, state);
        problemCheck(problems);
        plan.value.members = edges.map(({ source, target, via }) => ({ source: strongRef(source), target: strongRef(target), via }));
    }
    const result = establish(claim, [], [], [], { ...state, indexes: [INDEX] });
    problemCheck(result.problems);
    return claim;
}

export function newRecord(repo, collection, fields, rkey = TID.nextStr(), existing = null) {
    const value = { ...existing?.value, ...fields, $type: collection };
    const uri = "at://" + repo + "/" + collection + "/" + rkey;
    recordParts(uri);
    requireValue(!existing || (existing.uri === uri && existing.value.$type === collection && existing.cid),
        "Reload the record before editing it.");
    return { repo, collection, rkey, uri, value, existing, label: "record" };
}

export function workspaceMetadata(repo, workspace, fields, existing) {
    const ref = workspaceReference(workspace);
    requireValue(ref?.did === repo && (!existing || existing.value.workspace === workspace),
        "Only the publisher can edit this workspace.");
    const plan = newRecord(repo, WORKSPACE_METADATA, { workspace }, ref.name, existing);
    for (const [key, limit] of [["displayName", 256], ["description", 640]]) {
        const text = field(fields[key], limit);
        if (text) plan.value[key] = text;
        else delete plan.value[key];
    }
    return plan;
}

export async function availability(repo, release, yanked, client, signal) {
    requireValue(releaseReference(release?.uri)?.did === repo && strongRef(release), "Choose a release of this account.");
    const key = recordParts(release.uri).rkey;
    const current = await client.record(repo, YANK, key, signal);
    requireValue(!current || current.value.version?.uri === release.uri, "The yank belongs to a different release.");
    requireValue((current?.value.version.cid === release.cid && current.value.yanked === true) !== yanked,
        "Availability has already changed. Refresh the release.");
    return newRecord(repo, YANK, { version: strongRef(release), yanked, createdAt: new Date().toISOString() }, key, current);
}

// An index grants a name to a standalone package or to a workspace, whose
// grant covers its members. Each has its own request and grant records.
export function grantKind(uri) {
    const pack = reference(uri);
    if (pack) return pack.workspace ? null : { ref: pack, field: "package", entry: ENTRY, request: REQUEST };
    const ref = workspaceReference(uri);
    return ref && { ref, field: "workspace", entry: WORKSPACE_ENTRY, request: WORKSPACE_REQUEST };
}

// A name is granted to a package or to a workspace, never to both.
async function grantOf(index, name, client, signal) {
    const [pack, workspace] = await Promise.all([ENTRY, WORKSPACE_ENTRY].map(type => client.record(index, type, name, signal)));
    return pack ?? workspace;
}

const available = item => item?.versions.some(row => !row.yanked);

export async function pendingRequest(index, owner, record, items, client, signal) {
    const value = record.value;
    const kind = grantKind((value?.package ?? value?.workspace)?.uri);
    if (!kind) return;
    const { ref, field, request } = kind;
    if (value.$type !== request || value.index !== index || ref.did !== owner ||
        !Number.isFinite(Date.parse(value.createdAt)) || !/(Z|[+-]\d\d:\d\d)$/.test(value.createdAt) ||
        record.uri !== "at://" + owner + "/" + request + "/" + await requestKey(index, ref.uri)) return;
    const item = items.find(p => p.uri === ref.uri && p.cid === value[field].cid);
    if (!available(item) || await grantOf(index, ref.name, client, signal)) return;
    return item;
}

export async function grantRecord(repo, pack, { index, status }, client, signal) {
    requireValue(!reference(pack?.uri)?.workspace, "A workspace's grant covers its members. Choose the workspace.");
    const kind = grantKind(pack?.uri);
    requireValue(kind && available(pack), "Choose a standalone package or a workspace with an available release.");
    const { ref, field, entry, request } = kind;
    const createdAt = new Date().toISOString();
    if (status) {
        requireValue(["active", "deprecated", "transferred"].includes(status), "Choose a grant status.");
        const current = await client.record(repo, entry, ref.name, signal);
        requireValue(current || !await grantOf(repo, ref.name, client, signal),
            "This index already grants " + ref.name + " to a " + (field === "package" ? "workspace" : "package") + ".");
        return newRecord(repo, entry, { name: ref.name, [field]: ref.uri, status, createdAt }, ref.name, current);
    }
    requireValue(identity(index) && ref.did === repo, "Enter an index DID and choose your own publication.");
    requireValue(!await grantOf(index, ref.name, client, signal), "That index already grants this name.");
    const key = await requestKey(index, pack.uri);
    const current = await client.record(repo, request, key, signal);
    requireValue(!current || current.value[field]?.cid !== pack.cid || current.value.index !== index,
        "This index already has a request for the current record.");
    return newRecord(repo, request, { index, [field]: strongRef(pack), createdAt }, key, current);
}

export function moveRecord(repo, before, after, note, state) {
    requireValue(before && after && before.versions.length && after.versions.length, "Choose both publications.");
    for (const result of state.results.values()) {
        const { claim } = result;
        if (claim.kind === "succession" && result.state === "established")
            requireValue(claim.predecessor.uri !== before.uri && claim.successor.uri !== after.uri,
                "An established move already leaves the predecessor or enters the successor.");
    }
    const carried = before.versions.map(row => {
        const copy = after.versions.find(candidate => candidate.version === row.version);
        return { release: strongRef(row), ...(copy && { republished: strongRef(copy) }) };
    });
    const plan = newRecord(repo, SUCCESSION, { predecessor: strongRef(before), successor: strongRef(after),
        carried, note: note.trim(), createdAt: new Date().toISOString() });
    checkClaim(plan, state);
    return plan;
}

export function workspaceClaim(repo, fields, state) {
    const plan = newRecord(repo, WORKSPACE_DERIVATION, { kind: fields.kind,
        sources: fields.sources.map(strongRef), target: strongRef(fields.target),
        witnesses: fields.witnesses.map(strongRef), new: fields.added.map(strongRef),
        note: fields.note.trim(), createdAt: new Date().toISOString() });
    checkClaim(plan, state);
    return plan;
}

export function evidenceRecord(repo, type, subject, fields, state) {
    const prior = recordParts(subject.uri);
    const value = { subject: strongRef(subject), createdAt: new Date().toISOString() };
    if (type === REVOCATION) {
        requireValue(prior.did === repo && revocable.includes(prior.collection), "Only the author can revoke this record.");
        value.reason = requireValue(fields.reason.trim(), "Give a reason for revoking this record.");
    } else {
        const result = state.results.get(subject.uri);
        requireValue(result && result.claim.cid === subject.cid && !result.revocation,
            "The claim changed, was revoked, or is unavailable. Reload the claim.");
        const { parties } = result.claim;
        if (type === ENDORSEMENT) {
            problemCheck(result.problems);
            requireValue(parties.includes(repo), "Only a publisher of a source can endorse this claim.");
            value.note = fields.note.trim();
        } else {
            requireValue(type === ATTESTATION && ["attests", "disputes"].includes(fields.verdict), "Choose a verdict.");
            if (fields.verdict === "attests") problemCheck(result.problems);
            value.verdict = fields.verdict;
            value.standsFor = fields.verdict === "attests" ? fields.parties : [];
            requireValue(value.standsFor.every(did => parties.includes(did)), "Select a party to this claim.");
            value.checks = ["records"];
            value.reason = fields.reason.trim();
            if (!value.reason) delete value.reason;
        }
    }
    const plan = newRecord(repo, type, value);
    const parsed = parseEvidence(repo, [{ ...plan, cid: "draft" }]);
    requireValue(Object.values(parsed).some(rows => rows.length), "Check the subject and use up to 512 characters (2048 bytes).");
    return plan;
}

export function pinnedRecords(value, pins = new Map()) {
    if (value && typeof value === "object") {
        if (strongRef(value)) {
            requireValue(!pins.has(value.uri) || pins.get(value.uri) === value.cid, "Conflicting content IDs for " + value.uri);
            pins.set(value.uri, value.cid);
        } else for (const field of Object.values(value)) pinnedRecords(field, pins);
    }
    return pins;
}

export async function commitRecord(plan, account, client, signal) {
    const session = account.session();
    requireValue(session?.sub === plan.repo, "Sign in again as the author of this draft.");
    const scope = (await session.getTokenInfo()).scope;
    requireValue(recordWriteCollections(scope).has(plan.collection), "Grant permission to write this record.");
    const pins = [...pinnedRecords(plan.value)];
    for (let i = 0; i < pins.length; i += 6) {
        await Promise.all(pins.slice(i, i + 6).map(async ([uri, cid]) => {
            const row = await readRecord(client, uri, signal);
            requireValue(row?.cid === cid, "A referenced record changed. Review " + uri + " again.");
        }));
    }
    requireValue(session === account.session() && !signal.aborted, "The session changed. Sign in again.");
    return putEditableRecord(session, plan, signal);
}
