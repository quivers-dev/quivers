// Read-only review. Keep proposed status and mirror fields out of the write
// registry until the resolver and qvr ci consume the same lexicons.
import { DERIVATION, SUCCESSION, WORKSPACE_DERIVATION, publicURL, releaseReference, workspaceReleaseReference } from "./catalog.js";
import { strongRef } from "./provenance.js";
import { repository } from "./checks.js";

const ref = row => releaseReference(row.uri) ?? workspaceReleaseReference(row.uri);
const same = (a, b) => a.uri === b.uri && a.cid === b.cid;
const tidy = url => url.replace(/\/$/, "").replace(/\.git$/, "");
const pin = row => ({ release: strongRef(row), original: row.git, commit: row.commit, subdir: row.subdir });
const unique = rows => [...new Map(rows.map(row => [row.uri, row])).values()];
export const derivationField = author => "derivationSources:" + author;

export function packageChanges(sources, targets) {
    const moves = new Map();
    const successors = new Set();
    for (const source of sources) {
        const original = ref(source);
        for (const target of targets) {
            const dest = ref(target);
            if ((original.member ?? original.name) !== (dest.member ?? dest.name) || original.publication === dest.publication) continue;
            const successor = moves.get(original.publication);
            if (successor && successor !== dest.publication) throw new Error("Choose one successor per publication.");
            moves.set(original.publication, dest.publication);
            successors.add(dest.publication);
        }
    }
    const derivations = new Map();
    for (const target of targets) {
        const { publication, did } = ref(target);
        if (successors.has(publication)) continue;
        if (!derivations.has(did)) derivations.set(did, []);
        derivations.get(did).push(target);
    }
    const remaining = sources.filter(source => !moves.has(ref(source).publication));
    // Suggest releases without a transfer first. Publishers can include
    // transferred releases in a derivation as well.
    const suggestedSources = remaining.length ? remaining : sources;
    return { moves, derivations, suggestedSources };
}
const digest = async text => {
    const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
    return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, "0")).join("");
};

export async function reviewedCI(data, did, targets) {
    if (!data.ci && !data.sha) return;
    if (!data.ci || await digest(data.ci) !== data.sha.trim()) throw new Error("The qvr ci plan digest does not match.");
    const { identity, members, provenance = [] } = JSON.parse(data.ci);
    if (identity?.settings?.publisher !== did || !Array.isArray(members) || !Array.isArray(provenance) ||
        !targets.length || !targets.every(row => ref(row).did === did && row.commit === identity.commit &&
            tidy(row.git) === tidy(identity.git) && (row.members ? row.version === identity.version :
                members.some(m => (m.workspace ? m.workspace + "/" : "") + m.name === row.name && m.version === row.version && (m.path === "." ? "" : m.path) === row.subdir))))
        throw new Error("The approved plan does not cover these targets and publisher.");
    return { sha256: data.sha.trim(), identity, members, provenance };
}

export function mirrorRequest(did, sources, alternate) {
    const url = repository(alternate);
    if (sources.some(row => tidy(row.git) === url.base)) throw new Error("Choose a different mirror repository.");
    return { action: "mirrors", did, proposals: sources.map(row => ({ ...pin(row), alternate: url.base })) };
}

export function mirrorResults(request, result) {
    if (!result) return [];
    if (!request || !Array.isArray(result.records) || result.records.length ||
        JSON.stringify(result.request) !== JSON.stringify(request) || !Array.isArray(result.report) ||
        result.report.length !== request.proposals.length || result.report.some((row, i) =>
            JSON.stringify(row.proposal) !== JSON.stringify(request.proposals[i]) || row.result !== "pins-match" ||
            !Number.isFinite(Date.parse(row.checkedAt))))
        throw new Error("The mirror result does not match these releases. Run the checks again.");
    return result.report;
}

function reviewedClaim(result) {
    const { claim, evidence, disputes, revocation, state, support } = result;
    const witness = row => ({ ...strongRef(row), author: row.author, createdAt: row.createdAt });
    return { ...witness(claim), state, evidence: evidence.map(witness), disputes: disputes.map(witness),
        revocation: revocation && witness(revocation), withdrawn: support.flatMap(s => s.withdrawn.map(witness)) };
}

function relationship(type, sources, targets, results, extra = {}) {
    const exact = (a, b) => a.length === b.length && a.every(row => b.some(other => same(row, other)));
    const matches = [...results.values()].filter(({ claim }) => {
        if (type === SUCCESSION) return claim.kind === "succession" &&
            same(claim.predecessor, extra.predecessor) && same(claim.successor, extra.successor) &&
            sources.every(source => claim.carried.some(item => same(item.release, source)));
        if (type === WORKSPACE_DERIVATION) return claim.kind === "workspace" && claim.relation === extra.kind &&
            exact(claim.sources, sources) && same(claim.target, targets[0]);
        return claim.kind === "derivation" && !claim.fileSources.length &&
            exact(claim.sources.map(s => s.ref), sources) && exact(claim.targets.map(s => s.ref), targets);
    }).map(reviewedClaim);
    const established = matches.filter(row => row.state === "established");
    const author = ref(targets[0]).did;
    const parties = [...new Set(sources.map(row => ref(row).did).filter(did => did !== author))];
    return { type, author, sources: sources.map(strongRef), targets: targets.map(strongRef), ...extra, matches,
        review: established.length === 1 && matches.length === 1 ? "Established relationship" :
            matches.length ? "Review existing evidence" : "Proposed", parties };
}

export async function retirementPlan({ did, data, sources, targets, prior, next, publications, results, result }) {
    const selected = [...sources, ...targets, ...prior, ...next];
    if (!sources.length || selected.some(row => !strongRef(row) || !ref(row)) || unique(selected).length !== selected.length)
        throw new Error("Choose distinct historical and target releases.");
    if (prior.length && !next.length) throw new Error("Select the target workspace release.");
    if (!["unverified", "archived", "moved", "unavailable", "deleted"].includes(data.status))
        throw new Error("Choose a source status.");
    if (data.status !== "unverified" && (!data.confirm || sources.some(row => ref(row).did !== did)))
        throw new Error("Only the original publisher can confirm this source status. Otherwise choose Unverified.");
    if (data.destination || data.status === "moved") {
        const url = publicURL(data.destination);
        if (!url || url.hash || url.search || !data.checked || sources.some(row => tidy(row.git) === tidy(url.href)))
            throw new Error("Provide a different public destination and confirm you checked it.");
    }
    const checkedAt = new Date(data.checkedAt);
    if (!Number.isFinite(checkedAt.getTime()) || checkedAt.getTime() > Date.now())
        throw new Error("Choose a check time up to the current time.");
    const statuses = sources.map(source => ({ ...pin(source), status: data.status, destination: data.destination || undefined,
        checkedAt: checkedAt.toISOString(), author: did, note: data.note.trim() }));
    const request = data.alternate ? mirrorRequest(did, sources, data.alternate) : undefined;
    const checks = mirrorResults(request, result);
    const mirrors = (request?.proposals ?? []).map((proposal, i) => ({
        ...proposal, proposedBy: did, sourcePublisher: ref(proposal.release).did,
        authorization: ref(proposal.release).did === did ? "Publisher draft" : "Pending mirror endorsement",
        verification: checks[i] ? "Pins match in uploaded check" : "Unverified",
        checkedAt: checks[i]?.checkedAt, usable: false,
    }));
    const claims = [];
    const { moves, derivations, suggestedSources } = packageChanges(sources, targets);
    for (const [predecessor, successor] of moves) {
        const from = publications.get(predecessor), to = publications.get(successor);
        if (!from || !to) throw new Error("Refresh publications before reviewing this move.");
        claims.push(relationship(SUCCESSION, sources.filter(s => ref(s).publication === predecessor),
            targets.filter(t => ref(t).publication === successor), results,
            { predecessor: strongRef(from), successor: strongRef(to) }));
    }
    for (const [author, into] of derivations) {
        const chosen = data[derivationField(author)];
        const from = chosen === undefined ? suggestedSources : sources.filter(source => chosen.includes(source.uri));
        if (!from.length || (chosen !== undefined && from.length !== chosen.length))
            throw new Error("Select current historical releases as sources for the derivation.");
        claims.push(relationship(DERIVATION, from, into, results));
    }
    const witnesses = claims.filter(c => c.review === "Established relationship").map(c => strongRef(c.matches[0]));
    for (const target of next) {
        const kind = prior.length > 1 ? "merged" : prior.length ? "factored" : "gathered";
        claims.push(relationship(WORKSPACE_DERIVATION, prior.length ? prior : sources, [target], results, { kind, witnesses }));
    }
    const ci = await reviewedCI(data, did, [...targets, ...next]);
    const evidence = unique(claims.flatMap(c => c.matches.flatMap(row => [
        ...row.evidence, ...row.disputes, ...row.withdrawn, ...(row.revocation ? [row.revocation] : []),
    ])));
    const review = { preview: true, did, ci, claims, evidence, statuses, mirrors,
        retry: "Recheck every CID and evidence state. Reuse identical records only. Stop on drift or conflict. Review member claims before workspace witnesses." };
    const sha256 = await digest(JSON.stringify(review));
    if (data.approved && data.approved !== sha256)
        throw new Error("The releases, evidence or preview changed. Clear the previous digest and review a new preview.");
    return { review, sha256 };
}
