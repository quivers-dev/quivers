// Record-level provenance for the index. Parsing follows publications(): a
// record that does not fit its lexicon is skipped. A claim is established by
// the rule of section 6.1 of the provenance design, and every check here reads
// version and workspace records only; source-level checks belong to the index
// account, whose `checks: content` attestation the page reports.
import {
    ATTESTATION, DERIVATION, ENDORSEMENT, REVOCATION, SUCCESSION, TID, WORKSPACE_DERIVATION,
    identity, publicURL, reference, releaseReference, workspaceReference, workspaceReleaseReference,
} from "./catalog.js";

export const STATES = ["established", "claimed", "disputed", "revoked", "inconsistent"];
export const RELATIONS = ["same", "renamed", "adapted"];
const CHANGES = ["patch", "minor", "major"];
const WORKSPACE_KINDS = ["factored", "gathered", "merged"];
const COMMIT = /^[a-f\d]{40}$/i;
const BLOB = /^[a-f\d]{40,64}$/i;
const encoder = new TextEncoder();
const segmenter = new Intl.Segmenter();

function array(value, minimum, maximum) {
    return Array.isArray(value) && value.length >= minimum && value.length <= maximum ? value : null;
}

// An optional string within a byte and grapheme bound: "" when absent, null when invalid.
function text(value, bytes, graphemes = bytes) {
    if (value === undefined) return "";
    if (typeof value !== "string" || encoder.encode(value).length > bytes) return null;
    let count = 0;
    for (const _ of segmenter.segment(value)) if (++count > graphemes) return null;
    return value;
}

function required(value, bytes, graphemes) {
    const result = text(value, bytes, graphemes);
    return result ? result : null;
}

function datetime(value) {
    return typeof value === "string" && value.length <= 64 && !Number.isNaN(Date.parse(value)) ? value : null;
}

export function strongRef(value) {
    return typeof value?.uri === "string" && value.uri.length <= 8192 && /^at:\/\//.test(value.uri) &&
        typeof value.cid === "string" && value.cid && value.cid.length <= 256 ? { uri: value.uri, cid: value.cid } : null;
}

const pins = (record, ref) => ref?.uri === record?.uri && ref?.cid === record?.cid;

function keyOf(uri, did, collection) {
    const prefix = `at://${did}/${collection}/`;
    return typeof uri === "string" && uri.startsWith(prefix) && TID.test(uri.slice(prefix.length));
}

function symbol(value) {
    if (!Number.isSafeInteger(value?.release) || value.release < 0) return null;
    const fields = [["path", 1024], ["kind", 128], ["identity", 128], ["body", 128]]
        .map(([name, bytes]) => required(value[name], bytes));
    if (fields.some(field => field === null)) return null;
    const [path, kind, identity_, body] = fields;
    return { release: value.release, path, kind, identity: identity_, body };
}

function release(value) {
    const ref = strongRef(value?.ref);
    const parsed = releaseReference(ref?.uri);
    const name = required(value?.name, 256), version = required(value?.version, 64);
    if (!parsed || (parsed.member ?? parsed.name) !== name || parsed.version !== version) return null;
    const result = { ref, did: parsed.did, name: parsed.name, member: parsed.member, version, publication: parsed.publication };
    if (value.exports !== undefined) {
        const { count, digest } = value.exports ?? {};
        if (!Number.isSafeInteger(count) || count < 0 || !required(digest, 128)) return null;
        result.exports = { count, digest };
    }
    return result;
}

function every(items, parse) {
    const result = items.map(parse);
    return result.some(item => item === null) ? null : result;
}

function successionClaim(did, { uri, cid, value }) {
    const predecessor = strongRef(value.predecessor), successor = strongRef(value.successor);
    const packageScope = Boolean(reference(predecessor?.uri));
    const read = packageScope ? reference : workspaceReference;
    const releaseOf = packageScope ? releaseReference : workspaceReleaseReference;
    const from = read(predecessor?.uri), to = read(successor?.uri);
    if (!from || !to || to.did !== did || from.uri === to.uri ||
        (packageScope ? from.member !== to.member : from.name !== to.name)) return null;
    const rows = array(value.carried, 1, 1024);
    const seen = new Set();
    const carried = rows && every(rows, row => {
        const original = strongRef(row?.release), copy = row?.republished === undefined ? undefined : strongRef(row.republished);
        const a = releaseOf(original?.uri), b = copy && releaseOf(copy.uri);
        if (!a || a.publication !== from.uri || seen.has(a.uri) || copy === null ||
            (copy && (!b || b.publication !== to.uri || b.version !== a.version))) return null;
        seen.add(a.uri);
        return copy ? { release: { ...original, version: a.version }, republished: { ...copy, version: b.version } } :
            { release: { ...original, version: a.version } };
    });
    const note = text(value.note, 2048, 512), createdAt = datetime(value.createdAt);
    if (!carried || note === null || !createdAt) return null;
    return {
        kind: "succession", scope: packageScope ? "package" : "workspace", uri, cid, author: did,
        predecessor: { ...predecessor, did: from.did, name: from.name },
        successor: { ...successor, did: to.did, name: to.name },
        carried, note, createdAt, parties: from.did === did ? [] : [from.did],
    };
}

function fileSource(value) {
    const git = publicURL(required(value?.git, 2048));
    const path = required(value?.path, 1024), anchor = text(value?.anchor, 1024, 256);
    if (!git || git.search || git.hash || !COMMIT.test(value.commit ?? "") || !BLOB.test(value.blob ?? "") ||
        !path || anchor === null) return null;
    return { git: git.href, commit: value.commit, path, blob: value.blob, anchor };
}

function derivationClaim(did, { uri, cid, value }) {
    const sources = array(value.sources, 0, 64), targets = array(value.targets, 1, 64);
    const pairRows = array(value.pairs, 0, 8192);
    const dropRows = value.dropped === undefined ? [] : array(value.dropped, 0, 8192);
    const complete = value.complete === undefined ? [] : array(value.complete, 0, 64);
    const fileRows = value.fileSources === undefined ? [] : array(value.fileSources, 0, 64);
    const fromRows = value.fromFiles === undefined ? [] : array(value.fromFiles, 0, 8192);
    if (!sources || !targets || !pairRows || !dropRows || !complete || !fileRows || !fromRows ||
        (!sources.length && !fileRows.length) ||
        complete.some(index => !Number.isSafeInteger(index) || index < 0)) return null;
    const parsed = {
        sources: every(sources, release), targets: every(targets, release),
        pairs: every(pairRows, row => {
            const source = symbol(row?.source), target = symbol(row?.target);
            const note = text(row?.note, 1024, 256);
            const relation = required(row?.relation, 64);
            const change = row?.change === undefined ? undefined : required(row.change, 64);
            if (!source || !target || !relation || note === null || change === null) return null;
            return change === undefined ? { source, target, relation, note } : { source, target, relation, change, note };
        }),
        dropped: every(dropRows, row => {
            const item = symbol(row?.symbol), reason = required(row?.reason, 1024, 256);
            const successors = row?.supersededBy === undefined ? [] : array(row.supersededBy, 0, 64);
            const supersededBy = successors && every(successors, symbol);
            return item && reason && supersededBy ? { symbol: item, reason, supersededBy } : null;
        }),
        fileSources: every(fileRows, fileSource),
        fromFiles: every(fromRows, row => {
            const target = symbol(row?.target), note = text(row?.note, 1024, 256);
            return Number.isSafeInteger(row?.file) && row.file >= 0 && target && note !== null ?
                { file: row.file, target, note } : null;
        }),
    };
    const note = text(value.note, 2048, 512), createdAt = datetime(value.createdAt);
    if (Object.values(parsed).some(part => part === null) || note === null || !createdAt) return null;
    const parties = [...new Set(parsed.sources.map(source => source.did))].filter(party => party !== did);
    return { kind: "derivation", uri, cid, author: did, ...parsed, complete: [...new Set(complete)], note, createdAt, parties };
}

function releaseOrWorkspace(ref) {
    const pack = releaseReference(ref?.uri);
    if (pack) return { ...ref, ...pack, workspace: false };
    const work = workspaceReleaseReference(ref?.uri);
    return work ? { ...ref, ...work, workspace: true } : null;
}

function workspaceClaim(did, { uri, cid, value }) {
    const kind = required(value.kind, 64);
    const target = workspaceReleaseReference(strongRef(value.target)?.uri) && strongRef(value.target);
    const sourceRows = array(value.sources, 1, 128);
    const witnessRows = value.witnesses === undefined ? [] : array(value.witnesses, 0, 256);
    const memberRows = value.members === undefined ? undefined : array(value.members, 0, 4096);
    const newRows = value.new === undefined ? [] : array(value.new, 0, 128);
    if (!kind || !target || !sourceRows || !witnessRows || memberRows === null || !newRows) return null;
    const sources = every(sourceRows, row => releaseOrWorkspace(strongRef(row)));
    const witnesses = every(witnessRows, strongRef);
    const added = every(newRows, row => releaseReference(strongRef(row)?.uri) ? strongRef(row) : null);
    const members = memberRows && every(memberRows, row => {
        const source = strongRef(row?.source), edge = strongRef(row?.target), via = required(row?.via, 64);
        return source && edge && via ? { source, target: edge, via } : null;
    });
    const note = text(value.note, 2048, 512), createdAt = datetime(value.createdAt);
    if (!sources || !witnesses || !added || members === null || note === null || !createdAt) return null;
    const targetRef = workspaceReleaseReference(target.uri);
    const parties = [...new Set(sources.map(source => source.did))].filter(party => party !== did);
    return {
        kind: "workspace", relation: kind, uri, cid, author: did, sources,
        target: { ...target, ...targetRef }, witnesses, members, new: added, note, createdAt, parties,
    };
}

const CLAIM_PARSERS = new Map([
    [SUCCESSION, successionClaim], [DERIVATION, derivationClaim], [WORKSPACE_DERIVATION, workspaceClaim],
]);

// Claims of one repository, from records of any of the three claim collections.
export function parseClaims(did, records) {
    if (!identity(did) || !Array.isArray(records)) return [];
    return records.flatMap(record => {
        const parse = CLAIM_PARSERS.get(record?.value?.$type);
        if (!parse || !keyOf(record.uri, did, record.value.$type) || typeof record.cid !== "string" || !record.cid) return [];
        const claim = parse(did, record);
        return claim ? [claim] : [];
    });
}

// Endorsements, revocations and attestations of one repository.
export function parseEvidence(did, records) {
    const result = { endorsements: [], revocations: [], attestations: [] };
    if (!identity(did) || !Array.isArray(records)) return result;
    for (const record of records) {
        const { uri, cid, value } = record ?? {};
        const type = value?.$type;
        if (!keyOf(uri, did, type) || typeof cid !== "string" || !cid) continue;
        const subject = strongRef(value.subject), createdAt = datetime(value.createdAt);
        if (!subject || !createdAt) continue;
        const base = { uri, cid, author: did, subject, createdAt };
        if (type === ENDORSEMENT) {
            const note = text(value.note, 2048, 512);
            if (note !== null) result.endorsements.push({ ...base, note });
        } else if (type === REVOCATION) {
            const reason = required(value.reason, 2048, 512);
            // Only the author of a record may revoke it.
            if (reason && subject.uri.startsWith(`at://${did}/`)) result.revocations.push({ ...base, reason });
        } else if (type === ATTESTATION) {
            const verdict = required(value.verdict, 64);
            const standsFor = value.standsFor === undefined ? [] : array(value.standsFor, 0, 64);
            const checks = value.checks === undefined ? [] : array(value.checks, 0, 8);
            const checker = text(value.checker, 64), reason = text(value.reason, 2048, 512);
            if (!verdict || !standsFor || standsFor.some(party => !identity(party)) || !checks ||
                checks.some(check => typeof check !== "string" || check.length > 64) || checker === null || reason === null) continue;
            result.attestations.push({ ...base, verdict, standsFor, checks, checker, reason });
        }
    }
    return result;
}

// The live records the page has read: package and workspace publications and
// their releases, keyed by URI.
export function recordView(packages, workspaces = []) {
    const records = new Map();
    for (const item of packages) {
        records.set(item.uri, { kind: "package", cid: item.cid, item });
        for (const version of item.versions) records.set(version.uri, { kind: "release", cid: version.cid, item, release: version });
    }
    for (const item of workspaces) {
        records.set(item.uri, { kind: "workspace", cid: item.cid, item });
        for (const version of item.versions)
            records.set(version.uri, { kind: "workspace-release", cid: version.cid, item, release: version });
    }
    return {
        record: uri => records.get(uri),
        live(ref, kind) {
            const found = records.get(ref?.uri);
            return found && found.cid === ref.cid && (!kind || found.kind === kind) ? found : undefined;
        },
    };
}

export function compareVersions(a, b) {
    const x = a.split(".").map(Number), y = b.split(".").map(Number);
    return x[0] - y[0] || x[1] - y[1] || x[2] - y[2];
}

const canonical = rows => JSON.stringify(rows.map(row => JSON.stringify(row)).sort());

// The terms on which two version records differ; empty when a ≈ b: equal module
// pins, data pins and Quivers constraint, and dependencies equal by name,
// minimum and lineage. Git, commit, subdirectory and documentation may differ.
export function contentDifferences(a, b, lineageOf = uri => uri) {
    const differences = [];
    const mods = release => canonical((release.pins ?? []).map(({ path, core, interface: face }) => [path, core, face]));
    if (mods(a) !== mods(b)) differences.push("modules");
    if (canonical(a.data ?? []) !== canonical(b.data ?? [])) differences.push("data");
    if ((a.quivers ?? "") !== (b.quivers ?? "")) differences.push("quivers");
    const deps = release => canonical(release.dependencies.map(d => [d.name, d.minimum, lineageOf(d.package)]));
    if (deps(a) !== deps(b)) differences.push("dependencies");
    return differences;
}

function workspaceDifferences(a, b, lineageOf) {
    const members = release => canonical(release.members.map(m => [m.member, m.version, m.path, lineageOf(m.uri)]));
    return members(a) === members(b) ? [] : ["members"];
}

// The local name of a symbol: the last segment of its path, which for a site
// or data parameter is its label.
export const localName = path => path.slice(path.lastIndexOf(".") + 1);

// The label is a function of the two endpoints, never of what the claim says.
export function label(source, target) {
    if (source.kind !== target.kind) return null;
    if (source.identity === target.identity && source.body === target.body)
        return localName(source.path) === localName(target.path) ? "same" : "renamed";
    return "adapted";
}

const symbolKey = item => item.release + "\u0000" + item.path;

function problem(code, message) {
    return { code, message };
}

function successionProblems(claim, { view, lineageOf }) {
    const problems = [];
    const publication = claim.scope === "package" ? "package" : "workspace";
    const version = claim.scope === "package" ? "release" : "workspace-release";
    for (const side of ["predecessor", "successor"])
        if (!view.live(claim[side], publication))
            problems.push(problem("provenance-stale-ref", "The " + side + " record " + claim[side].uri + " is not live at the pinned CID."));
    for (const { release: original, republished } of claim.carried) {
        const a = view.live(original, version);
        if (!a || a.item.uri !== claim.predecessor.uri) {
            problems.push(problem("provenance-stale-ref", "The carried release " + original.uri + " is not live at the pinned CID."));
            continue;
        }
        if (!republished) continue;
        const b = view.live(republished, version);
        if (!b || b.item.uri !== claim.successor.uri) {
            problems.push(problem("provenance-stale-ref", "The republished release " + republished.uri + " is not live at the pinned CID."));
            continue;
        }
        const differences = claim.scope === "package" ? contentDifferences(a.release, b.release, lineageOf) :
            workspaceDifferences(a.release, b.release, lineageOf);
        if (differences.length)
            problems.push(problem("package-succession-not-identical", original.version + " differs from its republication in " +
                differences.join(", ") + "."));
    }
    return problems;
}

function recordedSymbols(claim) {
    const sources = [...claim.pairs.map(pair => pair.source), ...claim.dropped.map(drop => drop.symbol)];
    const targets = [...claim.pairs.map(pair => pair.target), ...claim.dropped.flatMap(drop => drop.supersededBy),
        ...claim.fromFiles.map(row => row.target)];
    return { sources, targets };
}

function derivationProblems(claim, { view }) {
    const problems = [];
    for (const [side, releases] of [["source", claim.sources], ["target", claim.targets]]) {
        for (const item of releases) {
            if (!view.live(item.ref, "release"))
                problems.push(problem("provenance-stale-ref", "The " + side + " release " + item.ref.uri + " is not live at the pinned CID."));
        }
    }
    for (const target of claim.targets) {
        if (target.did !== claim.author)
            problems.push(problem("provenance-not-author", target.name + " " + target.version + " is not published by the claim's author."));
    }
    const { sources, targets } = recordedSymbols(claim);
    // Every recorded symbol must name one of the claim's releases, under its
    // package's root module, and be recorded the same way everywhere.
    const fits = (item, releases) => item.release < releases.length &&
        item.path.split(".")[0] === releases[item.release].member;
    const known = new Map();
    for (const [items, releases, side] of [[sources, claim.sources, "source"], [targets, claim.targets, "target"]]) {
        for (const item of items) {
            if (!fits(item, releases)) {
                problems.push(problem("provenance-unknown-symbol", "The " + side + " symbol " + item.path + " names no " + side + " release of the claim."));
                continue;
            }
            const key = side + "\u0000" + symbolKey(item);
            const shape = [item.kind, item.identity, item.body].join("\u0000");
            if (known.has(key) && known.get(key) !== shape)
                problems.push(problem("provenance-unknown-symbol", item.path + " is recorded with two different shapes."));
            known.set(key, shape);
        }
    }
    for (const row of claim.fromFiles) {
        if (row.file >= claim.fileSources.length)
            problems.push(problem("provenance-unknown-symbol", row.target.path + " names no file source of the claim."));
    }
    for (const index of claim.complete) {
        if (index >= claim.sources.length) problems.push(problem("provenance-unknown-symbol", "Complete source " + index + " is not a source of the claim."));
    }
    if (problems.length) return problems;
    const related = new Set();
    for (const pair of claim.pairs) {
        related.add(symbolKey(pair.source) + "\u0001" + symbolKey(pair.target));
        const computed = label(pair.source, pair.target);
        const name = pair.source.path + " → " + pair.target.path;
        if (!computed) {
            problems.push(problem("provenance-kind-change", name + " changes kind from " + pair.source.kind + " to " + pair.target.kind + "."));
            continue;
        }
        if (pair.relation !== computed)
            problems.push(problem("provenance-label-false", name + " is recorded " + pair.relation + " but is " + computed + "."));
        if (computed === "adapted" ? !CHANGES.includes(pair.change) : pair.change !== undefined)
            problems.push(problem("provenance-change-false", name + (computed === "adapted" ?
                " needs a change level of patch, minor or major." : " carries a change level, which only an adapted pair has.")));
    }
    // D5 among the recorded symbols: content identity is a fact the claim may not omit.
    const unique = items => [...new Map(items.map(item => [symbolKey(item), item])).values()];
    for (const source of unique(sources)) for (const target of unique(targets)) {
        if (source.kind === target.kind && source.identity === target.identity && source.body === target.body &&
            !related.has(symbolKey(source) + "\u0001" + symbolKey(target)))
            problems.push(problem("provenance-hidden-identity", source.path + " and " + target.path + " are identical but not related."));
    }
    const domain = new Set(claim.pairs.map(pair => symbolKey(pair.source)));
    for (const drop of claim.dropped) {
        if (domain.has(symbolKey(drop.symbol)))
            problems.push(problem("provenance-drop-conflict", drop.symbol.path + " is both related and dropped."));
    }
    for (const [items, releases] of [[sources, claim.sources], [targets, claim.targets]]) {
        releases.forEach((item, index) => {
            const count = unique(items).filter(symbol => symbol.release === index).length;
            if (item.exports && count > item.exports.count)
                problems.push(problem("provenance-exports-mismatch", item.name + " " + item.version + " records " + count +
                    " symbols but exports " + item.exports.count + "."));
        });
    }
    for (const index of claim.complete) {
        if (!claim.sources[index].exports)
            problems.push(problem("provenance-incomplete", claim.sources[index].name + " is declared complete without an export count."));
    }
    return problems;
}

// The releases a workspace release pins, as strong references.
const membersOf = item => item.members.map(member => member.release);

export function lineageOrder(view, lineageOf) {
    return (source, target) => {
        const a = view.record(source.uri), b = view.record(target.uri);
        return Boolean(a?.release && b?.release && a.kind === "release" && b.kind === "release" &&
            lineageOf(a.item.uri) === lineageOf(b.item.uri) && compareVersions(a.release.version, b.release.version) <= 0);
    };
}

// The package projection of a claim: pairs of release URIs it relates.
export function packageProjection(claim, view) {
    const pairs = new Set();
    if (claim.kind === "derivation") {
        for (const pair of claim.pairs)
            pairs.add(claim.sources[pair.source.release].ref.uri + "\u0000" + claim.targets[pair.target.release].ref.uri);
    } else if (claim.kind === "succession") {
        const successor = view.record(claim.successor.uri)?.item;
        for (const { release } of claim.carried) for (const later of successor?.versions ?? []) {
            if (compareVersions(release.version, later.version) <= 0) pairs.add(release.uri + "\u0000" + later.uri);
        }
    }
    return pairs;
}

// The induced member relation E of a workspace claim, and its checks W1 to W5.
export function memberRelation(claim, context) {
    const { view, lineageOf, results } = context;
    const problems = [];
    const target = view.live(claim.target, "workspace-release");
    if (!target) problems.push(problem("provenance-stale-ref", "The target workspace release " + claim.target.uri + " is not live at the pinned CID."));
    if (claim.target.did !== claim.author)
        problems.push(problem("provenance-not-author", "The target workspace release is not published by the claim's author."));
    if (!WORKSPACE_KINDS.includes(claim.relation))
        problems.push(problem("provenance-workspace-kind", "The kind " + claim.relation + " is not factored, gathered or merged."));
    const gathered = claim.relation === "gathered";
    const sources = claim.sources.map(source => {
        const live = view.live(source, gathered ? "release" : "workspace-release");
        if (!live) problems.push(problem("provenance-stale-ref", "The source " + source.uri + " is not live at the pinned CID" +
            (gathered ? " as a package release." : " as a workspace release.")));
        return live;
    });
    if (problems.length) return { problems, edges: [] };
    const targets = membersOf(target.release);
    const pool = gathered ? claim.sources.map(({ uri, cid }) => ({ uri, cid })) :
        [...new Map(sources.flatMap(source => membersOf(source.release)).map(ref => [ref.uri, ref])).values()];
    const iota = lineageOrder(view, lineageOf);
    const witnessed = new Set();
    for (const ref of claim.witnesses) {
        const result = results.get(ref.uri);
        if (!result || result.claim.cid !== ref.cid || result.state !== "established") {
            problems.push(problem("provenance-witness-unestablished", "The witness " + ref.uri + " is not an established claim at the pinned CID."));
            continue;
        }
        const projection = packageProjection(result.claim, view);
        const relevant = [...projection].filter(pair => {
            const [s, t] = pair.split("\u0000");
            return pool.some(ref => ref.uri === s) && targets.some(ref => ref.uri === t);
        });
        if (!relevant.length) problems.push(problem("provenance-witness-irrelevant", "The witness " + ref.uri + " relates no source member to a target member."));
        for (const pair of relevant) if (result.claim.kind === "derivation") witnessed.add(pair);
    }
    const edges = [];
    for (const s of pool) for (const t of targets) {
        // A pair may rest on a derivation and on the lineage order at once.
        const vias = [witnessed.has(s.uri + "\u0000" + t.uri) && "derivation", iota(s, t) && "lineage"].filter(Boolean);
        if (vias.length) edges.push({ source: s, target: t, via: vias[0], vias });
    }
    if (!gathered) {
        claim.sources.forEach((source, index) => {
            const members = new Set(membersOf(sources[index].release).map(ref => ref.uri));
            if (!edges.some(edge => members.has(edge.source.uri)))
                problems.push(problem("provenance-not-image", "The source workspace " + source.name + " " + source.version +
                    " shares no member edge with the target."));
        });
    }
    const covered = new Set([...edges.map(edge => edge.target.uri), ...claim.new.map(ref => ref.uri)]);
    for (const ref of claim.new) {
        if (!targets.some(member => member.uri === ref.uri && member.cid === ref.cid))
            problems.push(problem("provenance-workspace-kind", ref.uri + " is listed as new but is not a member of the target."));
    }
    const uncovered = targets.filter(ref => !covered.has(ref.uri));
    if (claim.relation === "factored" && !edges.some(edge => edge.via === "derivation"))
        problems.push(problem("provenance-workspace-kind", "A factored workspace needs a member derived by a witness."));
    if (claim.relation === "merged" && claim.sources.length < 2)
        problems.push(problem("provenance-workspace-kind", "A merged workspace needs two source workspaces."));
    if (claim.relation === "gathered") {
        if (claim.sources.some(source => source.workspace))
            problems.push(problem("provenance-workspace-kind", "A gathered workspace gathers package releases."));
        for (const ref of targets) if (!edges.some(edge => edge.target.uri === ref.uri && edge.via === "lineage"))
            problems.push(problem("provenance-workspace-kind", ref.uri + " continues no gathered package's history."));
    } else if (uncovered.length) {
        problems.push(problem("provenance-workspace-kind", uncovered.map(ref => ref.uri).join(", ") +
            (uncovered.length === 1 ? " is" : " are") + " neither derived nor listed as new."));
    }
    if (claim.members) {
        const computed = new Map(edges.map(edge => [edge.source.uri + "\u0000" + edge.target.uri, edge]));
        const recorded = new Map(claim.members.map(edge => [edge.source.uri + "\u0000" + edge.target.uri, edge]));
        const agrees = recorded.size === claim.members.length && recorded.size === computed.size &&
            [...recorded].every(([key, edge]) => {
                const found = computed.get(key);
                return found && found.source.cid === edge.source.cid && found.target.cid === edge.target.cid && found.vias.includes(edge.via);
            });
        if (!agrees) problems.push(problem("provenance-member-map", "The recorded member map differs from the computed one."));
    }
    return { problems, edges };
}

function revokedBy(record, revocations) {
    return revocations.find(revocation => revocation.author === record.author && pins(record, revocation.subject));
}

// The state of one claim under the trust set: the rule of section 6.1.
// trust.indexes lists the trusted index DIDs; trust.view reads live records;
// trust.lineageOf maps a publication to its lineage head; trust.results holds
// the results of claims already evaluated, which workspace claims cite.
export function establish(claim, evidence, revocations, attestations, trust) {
    const context = { lineageOf: uri => uri, results: new Map(), ...trust };
    let problems, edges;
    if (claim.kind === "succession") problems = successionProblems(claim, context);
    else if (claim.kind === "derivation") problems = derivationProblems(claim, context);
    else ({ problems, edges } = memberRelation(claim, context));
    const indexes = new Set(trust.indexes);
    const live = record => !revokedBy(record, revocations);
    const endorsements = evidence.filter(record => pins(claim, record.subject) && claim.parties.includes(record.author));
    const trusted = attestations.filter(record => indexes.has(record.author) && pins(claim, record.subject));
    const attesting = trusted.filter(record => record.verdict === "attests" && live(record));
    const disputes = trusted.filter(record => record.verdict === "disputes" && live(record));
    const support = claim.parties.map(party => ({
        party,
        endorsements: endorsements.filter(record => record.author === party && live(record)),
        attestations: attesting.filter(record => record.standsFor.includes(party)),
        withdrawn: endorsements.filter(record => record.author === party && !live(record)),
    }));
    const result = {
        claim, problems, edges, support, disputes,
        evidence: [...endorsements.filter(live), ...attesting],
        revocation: revokedBy(claim, revocations),
        verified: attesting.some(record => record.checks.includes("content")),
        // Evidence only: the history continues across every lineage edge the
        // index checked. It never decides the state.
        continues: attesting.some(record => record.checks.includes("continuity")),
    };
    if (problems.length) result.state = "inconsistent";
    else if (result.revocation) result.state = "revoked";
    else if (disputes.length) result.state = "disputed";
    else if (support.every(row => row.endorsements.length || row.attestations.length)) result.state = "established";
    else if (support.some(row => !row.endorsements.length && !row.attestations.length && row.withdrawn.length))
        result.state = "revoked";
    else result.state = "claimed";
    return result;
}

// Coverage of one source release over the established derivations about it.
export function coverage(releaseURI, results) {
    const related = new Set(), dropped = new Set(), counts = new Set();
    let declared = false;
    for (const { claim, state } of results) {
        if (claim.kind !== "derivation" || state !== "established") continue;
        claim.sources.forEach((source, index) => {
            if (source.ref.uri !== releaseURI) return;
            if (source.exports) counts.add(source.exports.count);
            if (claim.complete.includes(index)) declared = true;
            for (const pair of claim.pairs) if (pair.source.release === index) related.add(pair.source.path);
            for (const drop of claim.dropped) if (drop.symbol.release === index) dropped.add(drop.symbol.path);
        });
    }
    const covered = new Set([...related, ...dropped]);
    const conflicts = [...dropped].filter(path => related.has(path)).sort();
    const count = counts.size === 1 ? [...counts][0] : undefined;
    return { count, counts: [...counts], covered: covered.size, declared, conflicts,
        complete: count !== undefined && covered.size === count };
}

// Every claim, evaluated: successions and derivations first, then the
// lineages they establish, then coverage across claims, then workspace claims,
// which cite the others as witnesses.
export function evaluateClaims(claims, { endorsements = [], revocations = [], attestations = [] }, trust) {
    const results = new Map();
    const evaluate = (claim, extra = {}) => establish(claim, endorsements, revocations, attestations,
        { ...trust, results, ...extra });
    for (const claim of claims) if (claim.kind !== "workspace") results.set(claim.uri, evaluate(claim));
    // Content identity compares dependencies by lineage, and lineages need
    // established successions, so successions are checked again until the
    // set they establish stops growing. Each round adds a succession or ends.
    const establishedSuccessions = () => [...results.values()].filter(result =>
        result.claim.kind === "succession" && result.state === "established").map(result => result.claim.uri).join(" ");
    for (let round = 0, before = null; round <= claims.length && before !== establishedSuccessions(); round++) {
        before = establishedSuccessions();
        const lineage = lineages(trust.packages ?? [], [...results.values()]);
        const lineageOf = uri => lineage.byURI.get(uri)?.head.uri ?? uri;
        for (const claim of claims) if (claim.kind === "succession") results.set(claim.uri, evaluate(claim, { lineageOf }));
    }
    const all = [...results.values()];
    for (const result of all) {
        const { claim } = result;
        if (claim.kind !== "derivation" || result.state === "inconsistent") continue;
        for (const index of claim.complete) {
            const source = claim.sources[index];
            const others = all.filter(other => other === result || other.state === "established");
            const total = coverage(source.ref.uri, others.map(other => other === result ? { ...other, state: "established" } : other));
            if (total.conflicts.length) {
                result.problems.push(problem("provenance-drop-conflict", total.conflicts.join(", ") + " dropped in one claim and related in another."));
            } else if (!total.complete) {
                result.problems.push(problem("provenance-incomplete", source.name + " " + source.version + " is declared complete but " +
                    total.covered + " of " + (total.count ?? "an unknown number of") + " exports are accounted for."));
            }
        }
        if (result.problems.length) result.state = "inconsistent";
    }
    const settled = lineages(trust.packages ?? [], [...results.values()]);
    const settledLineage = uri => settled.byURI.get(uri)?.head.uri ?? uri;
    for (const claim of claims) if (claim.kind === "workspace")
        results.set(claim.uri, evaluate(claim, { lineageOf: settledLineage }));
    return { results, lineages: settled };
}

// Publications joined by established successions. Each lineage is a chain
// p0 → … → pk; its versions are the carried releases of each predecessor and
// every release of the head, a within-version pair counting once.
export function lineages(items, successions, scope = "package") {
    const publications = new Map(items.map(item => [item.uri, item]));
    const problems = [];
    const established = successions.filter(result => result.claim.kind === "succession" &&
        result.claim.scope === scope && result.state === "established" &&
        publications.has(result.claim.predecessor.uri) && publications.has(result.claim.successor.uri));
    const outgoing = new Map(), incoming = new Map();
    for (const result of established) {
        const { predecessor, successor } = result.claim;
        outgoing.set(predecessor.uri, [...(outgoing.get(predecessor.uri) ?? []), result]);
        incoming.set(successor.uri, [...(incoming.get(successor.uri) ?? []), result]);
    }
    const excluded = new Set();
    for (const [uri, edges] of [...outgoing, ...incoming]) {
        if (edges.length < 2) continue;
        problems.push(problem("package-succession-ambiguous", uri + " is joined by " + edges.length +
            " established successions: " + edges.map(edge => edge.claim.uri).join(", ") + "."));
        for (const edge of edges) excluded.add(edge);
    }
    const next = new Map();
    for (const result of established) if (!excluded.has(result)) next.set(result.claim.predecessor.uri, result);
    const previous = new Map([...next.values()].map(result => [result.claim.successor.uri, result]));
    // A cycle has no root: every member has a predecessor.
    for (const start of next.keys()) {
        const seen = new Set();
        let uri = start;
        while (next.has(uri) && !seen.has(uri)) { seen.add(uri); uri = next.get(uri).claim.successor.uri; }
        if (uri === start && seen.size) {
            problems.push(problem("package-succession-cycle", [...seen].join(" → ") + " → " + start + "."));
            for (const member of seen) { previous.delete(next.get(member).claim.successor.uri); next.delete(member); }
        }
    }
    const result = [], byURI = new Map();
    for (const item of items) {
        if (previous.has(item.uri)) continue;
        const chain = [item], steps = [];
        while (next.has(chain.at(-1).uri)) {
            const step = next.get(chain.at(-1).uri);
            steps.push(step);
            chain.push(publications.get(step.claim.successor.uri));
        }
        const lineage = buildLineage(chain, steps, problems);
        result.push(lineage);
        for (const publication of chain) byURI.set(publication.uri, lineage);
    }
    return { lineages: result, byURI, problems };
}

function buildLineage(chain, steps, problems) {
    const head = chain.at(-1);
    const releases = new Map(chain.flatMap(item => item.versions.map(version => [version.uri, { item, version }])));
    const member = new Set(head.versions.map(version => version.uri));
    const pairOf = new Map();
    const orphans = new Map();
    steps.forEach((step, index) => {
        const carried = new Set(step.claim.carried.map(row => row.release.uri));
        for (const row of step.claim.carried) {
            member.add(row.release.uri);
            if (row.republished) pairOf.set(row.release.uri, row.republished.uri);
        }
        const rest = chain[index].versions.filter(version => !carried.has(version.uri));
        if (rest.length) orphans.set(chain[index].uri, rest);
    });
    // Group lineage releases by version; a group is one version when its
    // releases are joined by within-version pairs.
    const groups = new Map();
    for (const uri of member) {
        const found = releases.get(uri);
        if (!found) continue;
        const group = groups.get(found.version.version) ?? [];
        group.push(found);
        groups.set(found.version.version, group);
    }
    const versions = [];
    const order = item => chain.indexOf(item);
    for (const [version, group] of groups) {
        group.sort((a, b) => order(a.item) - order(b.item));
        const joined = group.every((entry, i) => i === 0 || pairOf.get(group[i - 1].version.uri) === entry.version.uri);
        if (group.length > 1 && !joined) {
            problems.push(problem("package-succession-collision", version + " is published by " +
                group.map(entry => entry.version.uri).join(" and ") + " without a within-version pair."));
        }
        const [first, ...rest] = joined ? group : [group.at(-1)];
        versions.push({
            ...first.version, publication: first.item.uri, publisher: first.item.did,
            carried: first.item !== head,
            pairs: rest.map(entry => ({ ...entry.version, publication: entry.item.uri, publisher: entry.item.did })),
            collisions: joined ? [] : group.slice(0, -1).map(entry => entry.version.uri),
        });
    }
    versions.sort((a, b) => compareVersions(b.version, a.version));
    return { head, publications: chain, successions: steps, versions, orphans };
}

// The versions of a lineage each release of which belongs to it. A release
// equals an entry or one of its within-version pairs.
export function lineageEntry(lineage, uri) {
    return lineage?.versions.find(entry => entry.uri === uri || entry.pairs.some(pair => pair.uri === uri));
}

const plural = (count, word) => count + " " + word;

// Counts of the pairs between one source and one target release of a claim.
export function edgeCounts(claim, sourceIndex, targetIndex) {
    const counts = { same: 0, renamed: 0, adapted: 0, dropped: 0, derived: 0 };
    if (sourceIndex === undefined) {
        for (const row of claim.fromFiles) if (row.target.release === targetIndex) counts.derived++;
        return counts;
    }
    for (const pair of claim.pairs) {
        if (pair.source.release === sourceIndex && pair.target.release === targetIndex && pair.relation in counts) counts[pair.relation]++;
    }
    for (const drop of claim.dropped) {
        if (drop.symbol.release !== sourceIndex) continue;
        if (claim.targets.length === 1 || drop.supersededBy.some(item => item.release === targetIndex)) counts.dropped++;
    }
    return counts;
}

export function countPhrase(counts, separator = " · ") {
    const parts = ["same", "renamed", "adapted", "dropped", "derived"].filter(key => counts[key])
        .map(key => plural(counts[key], key));
    return parts.join(separator) || "no recorded symbols";
}

function stateOrder(a, b) {
    return STATES.indexOf(a.state) - STATES.indexOf(b.state);
}

// The ego graph of one release in the provenance view: derivations from and
// into it, and the other publications of its package.
export function provenanceGraph(center, release, catalog, claims) {
    const { lineages: joined, records } = catalog;
    const node = (uri, version, extra = {}) => {
        const found = records.record(uri);
        const item = found?.item;
        return { uri: item?.uri ?? uri, name: item?.name ?? extra.name, did: item?.did ?? extra.did,
            version, ...extra };
    };
    const lineage = joined.byURI.get(center.uri);
    const entry = lineageEntry(lineage, release.uri);
    const own = new Set([release.uri, ...(entry ? [entry.uri, ...entry.pairs.map(pair => pair.uri)] : [])]);
    const sides = { "derived-from": [], "derived-into": [], "same-package": [] };
    const visible = [...claims.values()].filter(result => result.state !== "inconsistent").sort(stateOrder);
    for (const result of visible) {
        const { claim, state } = result;
        const withdrawn = state === "disputed" || state === "revoked";
        if (claim.kind === "derivation") {
            claim.targets.forEach((target, ti) => {
                if (!own.has(target.ref.uri)) return;
                claim.sources.forEach((source, si) => {
                    const counts = edgeCounts(claim, si, ti);
                    sides["derived-from"].push(node(source.publication, source.version, {
                        name: source.name, did: source.did, release: source.ref.uri,
                        edge: { kind: "derivation", state, withdrawn, claim: claim.uri, source: si, target: ti, counts },
                    }));
                });
                claim.fileSources.forEach((file, fi) => {
                    if (!claim.fromFiles.some(row => row.file === fi && row.target.release === ti)) return;
                    const derived = claim.fromFiles.filter(row => row.file === fi && row.target.release === ti).length;
                    sides["derived-from"].push({
                        kind: "file", key: file.git + "@" + file.commit + ":" + file.path,
                        name: file.path.split("/").at(-1), version: file.commit.slice(0, 7), file,
                        edge: { kind: "derivation", state, withdrawn, claim: claim.uri, file: fi, target: ti,
                            counts: { same: 0, renamed: 0, adapted: 0, dropped: 0, derived } },
                    });
                });
            });
            claim.sources.forEach((source, si) => {
                if (!own.has(source.ref.uri)) return;
                claim.targets.forEach((target, ti) => {
                    sides["derived-into"].push(node(target.publication, target.version, {
                        name: target.name, did: target.did, release: target.ref.uri,
                        edge: { kind: "derivation", state, withdrawn, claim: claim.uri, source: si, target: ti,
                            counts: edgeCounts(claim, si, ti) },
                    }));
                });
            });
        } else if (claim.kind === "succession" && claim.scope === "package") {
            // The center publication on one side; the other side at the paired
            // version, or else at the adjacent one: the predecessor's newest
            // carried release, or the successor's first release.
            const forward = claim.predecessor.uri === center.uri;
            if (!forward && claim.successor.uri !== center.uri) continue;
            const other = forward ? claim.successor : claim.predecessor;
            const paired = claim.carried.find(row => row.republished &&
                own.has(forward ? row.release.uri : row.republished.uri));
            let version = paired && (forward ? paired.republished.version : paired.release.version);
            if (!version && forward) version = records.record(other.uri)?.item.versions.map(v => v.version).sort(compareVersions)[0];
            if (!version && !forward) version = claim.carried.map(row => row.release.version).sort(compareVersions).at(-1);
            sides["same-package"].push(node(other.uri, version, {
                name: other.name, did: other.did,
                edge: { kind: "succession", state, withdrawn, claim: claim.uri, direction: forward ? "successor" : "predecessor" },
            }));
        }
    }
    const unique = rows => [...new Map(rows.map(row => [(row.key ?? row.uri + "|" + (row.version ?? "")) + "|" + row.edge.claim, row])).values()];
    for (const key of Object.keys(sides)) sides[key] = unique(sides[key]);
    return {
        center: { name: center.name, version: release.version, did: center.did, uri: center.uri },
        sides, edges: [],
    };
}

// The module of a symbol: the longest published module its path lies in.
export function moduleOf(path, modules = []) {
    const owner = modules.filter(module => path === module || path.startsWith(module + "."))
        .sort((a, b) => b.length - a.length)[0];
    if (owner) return owner;
    return path.includes(".") ? path.slice(0, path.lastIndexOf(".")) : path;
}

// M(R) restricted to one target release: for each target module, the source
// modules its symbols come from, with "identical module" where core pins agree.
export function moduleSources(release, results, view) {
    const byModule = new Map();
    const add = (module, entry) => {
        const rows = byModule.get(module) ?? new Map();
        rows.set(entry.key, entry);
        byModule.set(module, rows);
    };
    for (const { claim, state } of results.values()) {
        if (claim.kind !== "derivation" || state === "inconsistent") continue;
        const index = claim.targets.findIndex(target => target.ref.uri === release.uri);
        if (index < 0) continue;
        for (const pair of claim.pairs) {
            if (pair.target.release !== index) continue;
            const source = claim.sources[pair.source.release];
            const found = view.record(source.ref.uri);
            const module = moduleOf(pair.source.path, found?.release?.modules);
            const target = moduleOf(pair.target.path, release.modules);
            const core = pins => pins?.find(pin => pin.path === module)?.core;
            const targetCore = release.pins?.find(pin => pin.path === target)?.core;
            add(target, {
                key: source.ref.uri + "|" + module, module, release: source, state, claim: claim.uri,
                identical: Boolean(targetCore) && core(found?.release?.pins) === targetCore,
            });
        }
    }
    return new Map([...byModule].map(([module, rows]) => [module, [...rows.values()]
        .sort((a, b) => a.module.localeCompare(b.module))]));
}

// The component table of one edge, grouped by target module.
export function componentTable(claim, sourceIndex, targetIndex, targetModules = []) {
    const groups = new Map();
    const add = (module, row) => groups.set(module, [...(groups.get(module) ?? []), row]);
    for (const pair of claim.pairs) {
        if (pair.target.release !== targetIndex || (sourceIndex !== undefined && pair.source.release !== sourceIndex)) continue;
        add(moduleOf(pair.target.path, targetModules), {
            source: pair.source.path, target: pair.target.path, relation: pair.relation, change: pair.change, note: pair.note,
        });
    }
    for (const row of claim.fromFiles) {
        if (row.target.release !== targetIndex) continue;
        const file = claim.fileSources[row.file];
        if (sourceIndex !== undefined || !file) continue;
        add(moduleOf(row.target.path, targetModules), {
            source: file.path + (file.anchor ? " · " + file.anchor : ""), target: row.target.path, relation: "derived", note: row.note,
        });
    }
    const drops = claim.dropped.filter(drop => sourceIndex === undefined || drop.symbol.release === sourceIndex)
        .filter(drop => claim.targets.length === 1 || drop.supersededBy.some(item => item.release === targetIndex))
        .map(drop => ({ source: drop.symbol.path, reason: drop.reason,
            supersededBy: drop.supersededBy.map(item => item.path) }));
    return { groups: [...groups].sort(([a], [b]) => a.localeCompare(b)), drops };
}
