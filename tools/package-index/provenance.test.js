import { test } from "node:test";
import assert from "node:assert/strict";
import {
    ATTESTATION, DERIVATION, ENDORSEMENT, INDEX, METADATA, PACKAGE, PROVENANCE_COLLECTIONS, RELEASE, REVOCATION,
    SUCCESSION, WORKSPACE, WORKSPACE_DERIVATION, WORKSPACE_RELEASE, YANK, publications, registry, workspacePublications,
} from "./catalog.js";
import {
    componentTable, contentDifferences, coverage, edgeCounts, countPhrase, establish, evaluateClaims, label, lineageEntry,
    lineages, moduleSources, parseClaims, parseEvidence, provenanceGraph, recordView,
} from "./provenance.js";
import { MOVER, attestation, provenanceNetwork, revocation, respond, tid } from "./fixtures.js";
import { packageGraph } from "./connections.js";
import { packageConnections } from "./discovery.js";

const CLAIMS = [SUCCESSION, DERIVATION, WORKSPACE_DERIVATION];
const clone = value => structuredClone(value);

// Everything the page would read from the network's repositories.
function load(network, { extra = {}, trust = [INDEX] } = {}) {
    const items = [], workspaces = [], claims = [];
    const evidence = { endorsements: [], revocations: [], attestations: [] };
    for (const did of network.repositories.keys()) {
        const list = collection => [...network.list(did, collection), ...(extra[did]?.[collection] ?? [])];
        items.push(...publications(did, list(PACKAGE), list(RELEASE), list(YANK), list(METADATA)));
        workspaces.push(...workspacePublications(did, list(WORKSPACE), list(WORKSPACE_RELEASE)));
        claims.push(...parseClaims(did, CLAIMS.flatMap(list)));
        const parsed = parseEvidence(did, [ENDORSEMENT, REVOCATION, ATTESTATION].flatMap(list));
        for (const key of Object.keys(evidence)) evidence[key].push(...parsed[key]);
    }
    const view = recordView(items, workspaces);
    const { results, lineages: joined } = evaluateClaims(claims, evidence, { indexes: trust, view, packages: items });
    return { items, workspaces, claims, evidence, view, results, joined };
}

const stateOf = (loaded, record) => loaded.results.get(record.uri).state;

test("the worked examples parse, and every claim is established by its parties", () => {
    const network = provenanceNetwork();
    const loaded = load(network);
    const { succession, derivation, factored, gathered } = network.records;
    assert.equal(loaded.claims.length, 9);
    for (const claim of [succession, derivation, factored, gathered, ...network.records.grammarMoves]) assert.equal(stateOf(loaded, claim), "established", claim.uri);
    assert.deepEqual(loaded.results.get(succession.uri).claim.parties, [MOVER]);
    // An account moves a package between its workspaces on its own word.
    for (const claim of [gathered, ...network.records.grammarMoves])
        assert.deepEqual(loaded.results.get(claim.uri).claim.parties, []);
    assert.equal(loaded.results.get(factored.uri).edges.length, 6);
});

test("claims that do not fit their lexicon are skipped", () => {
    const { records: { succession, derivation } } = provenanceNetwork();
    const parse = (record, did = INDEX) => parseClaims(did, [record]);
    assert.equal(parse(succession).length, 1);
    const variants = [
        record => { record.uri = record.uri.replace(tid(1), "grammar"); },
        record => { record.value.successor.uri = record.value.predecessor.uri; },
        record => { record.value.predecessor.uri = record.value.predecessor.uri.replace("timecourse", "other"); },
        record => { record.value.carried = []; },
        record => { record.value.carried[0].republished.uri = record.value.carried[0].republished.uri.replace("0.1.0", "0.2.0"); },
        record => { record.value.carried.push(clone(record.value.carried[0])); },
        record => { record.value.carried[0].republished = { uri: "at://nothing" }; },
        record => { delete record.value.createdAt; },
        record => { record.value.note = "x".repeat(2049); },
        record => { record.value.note = "\u{1F600}".repeat(513); },
    ];
    for (const change of variants) {
        const record = clone(succession);
        change(record);
        assert.deepEqual(parse(record), [], change.toString());
    }
    assert.deepEqual(parse(succession, MOVER), []);
    const derivations = [
        record => { record.value.sources[0].version = "0.2.0"; },
        record => { record.value.pairs[0].source.release = -1; },
        record => { record.value.pairs[0].relation = ""; },
        record => { delete record.value.pairs[0].target.body; },
        record => { record.value.complete = [0.5]; },
        record => { record.value.sources = []; },
        record => { record.value.dropped[0].supersededBy = [{ release: 0 }]; },
        record => { record.value.fileSources = [{ git: "http://example.com/x", commit: "a".repeat(40), path: "x.py", blob: "b".repeat(40) }]; },
    ];
    for (const change of derivations) {
        const record = clone(derivation);
        change(record);
        assert.deepEqual(parse(record), [], change.toString());
    }
});

test("establishment follows endorsements, revocations, attestations and disputes", () => {
    const network = provenanceNetwork();
    const { succession, endorsements: [endorsement] } = network.records;
    const base = load(network);
    const claim = base.results.get(succession.uri).claim;
    const trust = { indexes: [INDEX], view: base.view, packages: base.items };
    const endorsementRecord = parseEvidence(MOVER, [endorsement]).endorsements;
    const revoke = (did, n, subject) => parseEvidence(did, [revocation(did, n, subject)]).revocations;
    const attest = (n, verdict, fields) => parseEvidence(INDEX, [attestation(n, succession, verdict, fields)]).attestations;
    const forMover = attest(20, "attests", { standsFor: [MOVER], reason: "account-lost" });
    const content = attest(21, "attests", { checks: ["records", "content"] });
    const dispute = attest(22, "disputes", { reason: "account-compromised" });
    const otherCID = parseEvidence(MOVER, [{ ...endorsement, value: { ...endorsement.value,
        subject: { uri: succession.uri, cid: "edited" } } }]).endorsements;
    const nonParty = parseEvidence(INDEX, [{ ...endorsement, uri: endorsement.uri.replace(MOVER, INDEX) }]).endorsements;
    const cases = [
        ["no evidence", [], [], [], "claimed"],
        ["an endorsement", endorsementRecord, [], [], "established"],
        ["an endorsement pinning an edited claim", otherCID, [], [], "claimed"],
        ["an endorsement by a non-party", nonParty, [], [], "claimed"],
        ["a revoked endorsement", endorsementRecord, revoke(MOVER, 30, endorsement), [], "revoked"],
        ["a revocation by someone else", endorsementRecord, revoke(INDEX, 31, endorsement), [], "established"],
        ["an attestation standing for the party", [], [], forMover, "established"],
        ["an attestation standing for no one", [], [], content, "claimed"],
        ["a revoked attestation", [], revoke(INDEX, 32, attestation(20, succession, "attests")), forMover, "claimed"],
        ["a dispute over an endorsement", endorsementRecord, [], dispute, "disputed"],
        ["a revoked dispute", endorsementRecord, revoke(INDEX, 33, attestation(22, succession, "disputes")), dispute, "established"],
        ["a claim its author revoked", endorsementRecord, revoke(INDEX, 34, succession), [], "revoked"],
    ];
    for (const [name, endorsements, revocations, attestations, expected] of cases)
        assert.equal(establish(claim, endorsements, revocations, attestations, trust).state, expected, name);
    assert.equal(establish(claim, [], [], forMover, { ...trust, indexes: [] }).state, "claimed", "an untrusted index");
    assert.equal(establish(claim, [], [], dispute, { ...trust, indexes: [] }).state, "claimed", "an untrusted dispute");
    assert.equal(establish(claim, endorsementRecord, [], content, trust).verified, true);
    assert.equal(establish(claim, endorsementRecord, [], forMover, trust).verified, false);
});

test("a moved package joins one lineage, with its pair once and its orphan outside", () => {
    const network = provenanceNetwork();
    const loaded = load(network);
    const { oldPackage, newPackage, oldTimecourse, newTimecourse, orphan } = network.records;
    const lineage = loaded.joined.byURI.get(oldPackage.uri);
    assert.equal(lineage, loaded.joined.byURI.get(newPackage.uri));
    assert.equal(lineage.head.uri, newPackage.uri);
    assert.deepEqual(lineage.publications.map(item => item.did), [MOVER, INDEX]);
    assert.deepEqual(lineage.versions.map(entry => [entry.version, entry.uri, entry.pairs.map(pair => pair.uri)]),
        [["0.1.0", oldTimecourse.uri, [newTimecourse.uri]]]);
    assert.equal(lineage.versions[0].carried, true);
    assert.deepEqual(lineage.orphans.get(oldPackage.uri).map(version => version.uri), [orphan.uri]);
    assert.equal(lineageEntry(lineage, newTimecourse.uri), lineage.versions[0]);
    assert.equal(lineageEntry(lineage, orphan.uri), undefined);
    assert.deepEqual(loaded.joined.problems, []);

    // Unendorsed, the two publications stay apart.
    const unendorsed = provenanceNetwork();
    unendorsed.repositories.get(MOVER).set(ENDORSEMENT, []);
    const apart = load(unendorsed);
    assert.equal(stateOf(apart, unendorsed.records.succession), "claimed");
    assert.notEqual(apart.joined.byURI.get(oldPackage.uri), apart.joined.byURI.get(newPackage.uri));
});

test("a version number published twice without a pair is a collision, and two successors are ambiguous", () => {
    const network = provenanceNetwork();
    const succession = network.records.succession;
    succession.value.carried = [{ release: network.strong(network.records.oldTimecourse) }];
    succession.cid = "claim-unpaired";
    network.records.endorsements[0].value.subject.cid = "claim-unpaired";
    const loaded = load(network);
    assert.equal(stateOf(loaded, succession), "established");
    const lineage = loaded.joined.byURI.get(network.records.newPackage.uri);
    assert.equal(lineage.versions.length, 1);
    assert.equal(lineage.versions[0].uri, network.records.newTimecourse.uri);
    assert.deepEqual(loaded.joined.problems.map(item => item.code), ["package-succession-collision"]);

    const items = loaded.items;
    const result = loaded.results.get(succession.uri);
    const twin = { ...result, claim: { ...result.claim, uri: result.claim.uri + "x",
        successor: { ...result.claim.successor, uri: result.claim.successor.uri.replace(INDEX, "did:plc:" + "b".repeat(24)) } } };
    const other = { ...items.find(item => item.uri === result.claim.successor.uri) };
    other.uri = twin.claim.successor.uri;
    const ambiguous = lineages([...items, other], [result, twin]);
    assert.deepEqual(ambiguous.problems.map(item => item.code), ["package-succession-ambiguous"]);
    assert.notEqual(ambiguous.byURI.get(result.claim.predecessor.uri), ambiguous.byURI.get(result.claim.successor.uri));
});

test("a CID mismatch or a changed pin leaves the succession inconsistent", () => {
    for (const [name, change, code] of [
        ["predecessor CID", network => { network.records.succession.value.predecessor.cid = "stale"; }, "provenance-stale-ref"],
        ["carried CID", network => { network.records.succession.value.carried[0].release.cid = "stale"; }, "provenance-stale-ref"],
        ["republished CID", network => { network.records.succession.value.carried[0].republished.cid = "stale"; }, "provenance-stale-ref"],
        ["a core pin", network => { network.records.newTimecourse.value.modules[1].core = "0".repeat(64); }, "package-succession-not-identical"],
        ["an interface pin", network => { network.records.newTimecourse.value.modules[0].interface = "0".repeat(64); }, "package-succession-not-identical"],
        ["the quivers constraint", network => { network.records.newTimecourse.value.quivers = ">=0.90"; }, "package-succession-not-identical"],
    ]) {
        const network = provenanceNetwork();
        change(network);
        const loaded = load(network);
        const result = loaded.results.get(network.records.succession.uri);
        assert.equal(result.state, "inconsistent", name);
        assert.deepEqual(result.problems.map(item => item.code), [code], name);
        assert.equal(loaded.joined.byURI.get(network.records.oldPackage.uri).publications.length, 1, name);
    }
});

test("content identity compares dependencies by lineage, not by record URI", () => {
    const { items } = load(provenanceNetwork());
    const release = items.find(item => item.name === "parser_linking/response_models").versions[0];
    const moved = { ...release, git: "https://example.com/elsewhere", commit: "d".repeat(40), subdir: "x",
        dependencies: release.dependencies.map(d => ({ ...d, package: d.package.replace(MOVER, INDEX) })) };
    assert.deepEqual(contentDifferences(release, moved), ["dependencies"]);
    assert.deepEqual(contentDifferences(release, moved, uri => uri.replace(MOVER, INDEX)), []);
    assert.deepEqual(contentDifferences(release, { ...moved, data: [{ name: "x" }] }, uri => uri.replace(MOVER, INDEX)), ["data"]);
    assert.deepEqual(contentDifferences(release, { ...release, dependencies: [{ ...release.dependencies[0], minimum: "0.2.0" }] }),
        ["dependencies"]);
});

test("labels are functions of the two endpoints", () => {
    const at = (path, kind = "computation", identity = "i", body = "b") => ({ release: 0, path, kind, identity, body });
    assert.equal(label(at("a.f"), at("b.f")), "same");
    assert.equal(label(at("a.f"), at("b.g")), "renamed");
    assert.equal(label(at("a.f"), at("b.f", "computation", "j")), "adapted");
    assert.equal(label(at("a.f"), at("b.f", "computation", "i", "c")), "adapted");
    assert.equal(label(at("a.f"), at("b.f", "family")), null);
});

function derivationVariant(change) {
    const network = provenanceNetwork();
    change(network.records.derivation.value, network);
    return load(network).results.get(network.records.derivation.uri);
}

test("record-level derivation checks reject false labels, kind changes, conflicts and foreign targets", () => {
    for (const [name, change, code] of [
        ["a false label", value => { value.pairs[0].relation = "renamed"; }, "provenance-label-false"],
        ["an adapted pair called same", value => { value.pairs[5].relation = "same"; delete value.pairs[5].change; }, "provenance-label-false"],
        ["a change on a same pair", value => { value.pairs[0].change = "patch"; }, "provenance-change-false"],
        ["an adapted pair without a change", value => { delete value.pairs[5].change; }, "provenance-change-false"],
        ["a kind change", value => { value.pairs[5].target.kind = "family"; }, "provenance-kind-change"],
        ["a related drop", value => { value.dropped[0].symbol = clone(value.pairs[0].source); }, "provenance-drop-conflict"],
        ["an unknown release", value => { value.pairs[0].target.release = 9; }, "provenance-unknown-symbol"],
        ["a path outside its release", value => { value.pairs[0].target.path = "eeg.Problem"; }, "provenance-unknown-symbol"],
        ["one symbol recorded twice", value => { value.pairs[2].source.body = "0".repeat(16); }, "provenance-unknown-symbol"],
        ["a target of another account", (value, network) => {
            value.targets[0].ref = network.strong(network.records.responseModels);
            value.targets[0].name = "response_models";
            for (const pair of value.pairs) if (pair.target.release === 0) pair.target.path = pair.target.path.replace(/^eeg/, "response_models");
        }, "provenance-not-author"],
        ["a stale source", value => { value.sources[0].ref.cid = "stale"; }, "provenance-stale-ref"],
        ["more symbols than exports", value => { value.sources[0].exports.count = 2; value.complete = []; }, "provenance-exports-mismatch"],
    ]) {
        const result = derivationVariant(change);
        assert.equal(result.state, "inconsistent", name);
        assert.ok(result.problems.some(item => item.code === code), name + ": " + JSON.stringify(result.problems));
    }
});

test("an identical pair the claim omits is hidden identity among the recorded symbols", () => {
    const result = derivationVariant(value => {
        const [omitted] = value.pairs.splice(2, 1);
        value.dropped[0].supersededBy = [omitted.target];
    });
    assert.equal(result.state, "inconsistent");
    assert.deepEqual(result.problems.map(item => item.code), ["provenance-hidden-identity"]);
    assert.match(result.problems[0].message, /double_gamma and fmri\.hrf\.double_gamma/);
    // The same drop with a non-identical successor is a successor, not a hidden pair.
    const named = derivationVariant(value => {
        value.dropped[0].supersededBy = [clone(value.pairs[5].target)];
    });
    assert.equal(named.state, "established");
});

test("coverage is counted over the union of established claims", () => {
    const network = provenanceNetwork();
    const loaded = load(network);
    const source = network.records.responseModels.uri;
    assert.deepEqual(coverage(source, loaded.results.values()),
        { count: 6, counts: [6], covered: 6, declared: true, conflicts: [], complete: true });
    const partial = derivationVariant(value => { value.pairs.splice(0, 1); });
    assert.equal(partial.state, "inconsistent");
    assert.deepEqual(partial.problems.map(item => item.code), ["provenance-incomplete"]);
    assert.match(partial.problems[0].message, /5 of 6 exports/);

    // A second, established claim accounts for what the first leaves out.
    const split = provenanceNetwork();
    const first = split.records.derivation;
    const [problem] = first.value.pairs.splice(0, 1);
    const second = clone(first);
    second.uri = first.uri.replace(tid(2), tid(40));
    second.cid = "claim-second";
    second.value.pairs = [problem];
    second.value.dropped = [];
    second.value.complete = [];
    split.put(INDEX, DERIVATION, second);
    split.put(MOVER, ENDORSEMENT, { uri: `at://${MOVER}/${ENDORSEMENT}/${tid(41)}`, cid: "endorse-second",
        value: { $type: ENDORSEMENT, subject: { uri: second.uri, cid: second.cid }, createdAt: "2026-12-17T00:00:00Z" } });
    const both = load(split);
    assert.equal(stateOf(both, first), "established");
    assert.equal(stateOf(both, second), "established");
    assert.equal(coverage(source, both.results.values()).covered, 6);
    // Unendorsed, the second claim does not count, and the first is incomplete.
    split.repositories.get(MOVER).set(ENDORSEMENT, split.list(MOVER, ENDORSEMENT).filter(record => record.cid !== "endorse-second"));
    const alone = load(split);
    assert.equal(stateOf(alone, second), "claimed");
    assert.equal(stateOf(alone, first), "inconsistent");
    // A symbol dropped in one claim and related in another conflicts.
    const conflict = provenanceNetwork();
    const original = conflict.records.derivation;
    const extra = clone(original);
    extra.uri = original.uri.replace(tid(2), tid(42));
    extra.cid = "claim-extra";
    extra.value.pairs = [];
    extra.value.complete = [];
    extra.value.dropped = [{ symbol: clone(original.value.pairs[0].source), reason: "Gone." }];
    conflict.put(INDEX, DERIVATION, extra);
    conflict.put(MOVER, ENDORSEMENT, { uri: `at://${MOVER}/${ENDORSEMENT}/${tid(43)}`, cid: "endorse-extra",
        value: { $type: ENDORSEMENT, subject: { uri: extra.uri, cid: extra.cid }, createdAt: "2026-12-17T00:00:00Z" } });
    const conflicted = load(conflict);
    assert.deepEqual(conflicted.results.get(original.uri).problems.map(item => item.code), ["provenance-drop-conflict"]);
});

test("edge labels, component tables and module sources come from the recorded pairs", () => {
    const network = provenanceNetwork();
    const loaded = load(network);
    const claim = loaded.results.get(network.records.derivation.uri).claim;
    assert.equal(countPhrase(edgeCounts(claim, 0, 2)), "2 same");
    assert.equal(countPhrase(edgeCounts(claim, 0, 3)), "1 renamed");
    assert.equal(countPhrase(edgeCounts(claim, 0, 0)), "1 adapted");
    assert.equal(countPhrase(edgeCounts(claim, 0, 0), ", "), "1 adapted");
    const fmri = loaded.items.find(item => item.name === "recordings/fmri").versions[0];
    const table = componentTable(claim, 0, 2, fmri.modules);
    assert.deepEqual(table.groups.map(([module, rows]) => [module, rows.map(row => row.target)]),
        [["fmri.balloon", ["fmri.balloon.bold"]], ["fmri.hrf", ["fmri.hrf.double_gamma"]]]);
    assert.deepEqual(table.drops, []);
    const sources = moduleSources(fmri, loaded.results, loaded.view);
    assert.deepEqual([...sources].map(([module, rows]) => [module, rows.map(row => [row.module, row.identical])]),
        [["fmri.hrf", [["response_models.encoding", false]]], ["fmri.balloon", [["response_models.hemodynamics", false]]]]);
});

test("the provenance graph draws successions and derivations with their states", () => {
    const network = provenanceNetwork();
    const loaded = load(network);
    const catalog = { lineages: loaded.joined, records: loaded.view };
    const item = loaded.items.find(candidate => candidate.uri === network.records.newPackage.uri);
    const graph = provenanceGraph(item, item.versions[0], catalog, loaded.results);
    assert.deepEqual(graph.sides["same-package"].map(node => [node.did, node.version, node.edge.kind, node.edge.state]),
        [[MOVER, "0.1.0", "succession", "established"]]);
    assert.deepEqual(graph.sides["derived-into"], []);
    const source = loaded.items.find(candidate => candidate.name === "parser_linking/response_models");
    const into = provenanceGraph(source, source.versions[0], catalog, loaded.results).sides["derived-into"];
    assert.deepEqual(into.map(node => node.name).sort(), ["eeg", "fmri", "meg", "reading", "response_core"].map(name => "recordings/" + name));
    assert.ok(into.every(node => node.edge.kind === "derivation" && node.edge.state === "established"));
    const old = loaded.items.find(candidate => candidate.uri === network.records.oldPackage.uri);
    const back = provenanceGraph(old, old.versions.find(v => v.version === "0.1.0"), catalog, loaded.results);
    assert.deepEqual(back.sides["same-package"].map(node => [node.did, node.version]), [[INDEX, "0.1.0"]]);
    // A disputed claim is drawn as withdrawn.
    network.put(INDEX, ATTESTATION, attestation(50, network.records.succession, "disputes"));
    const disputed = load(network);
    const edge = provenanceGraph(item, item.versions[0], { lineages: disputed.joined, records: disputed.view }, disputed.results)
        .sides["same-package"][0].edge;
    assert.deepEqual([edge.state, edge.withdrawn], ["disputed", true]);
});

test("a file source draws a file node with derived symbols", () => {
    const result = derivationVariant(value => {
        value.fileSources = [{ git: "https://github.com/example/parser-linking", commit: "a".repeat(40),
            path: "scripts/behavior_benchmark.py", blob: "b".repeat(40), anchor: "_lags" }];
        value.fromFiles = [{ file: 0, target: { release: 3, path: "reading.durations.lagged", kind: "computation",
            identity: "e".repeat(16), body: "e".repeat(16) } }];
    });
    assert.equal(result.state, "established");
    assert.equal(countPhrase(edgeCounts(result.claim, undefined, 3)), "1 derived");
    const table = componentTable(result.claim, undefined, 3, ["reading", "reading.durations"]);
    assert.deepEqual(table.groups.map(([module, rows]) => [module, rows.map(row => [row.source, row.target, row.relation])]),
        [["reading.durations", [
            ["response_models.likelihood.lognormal", "reading.durations.log_duration", "renamed"],
            ["scripts/behavior_benchmark.py · _lags", "reading.durations.lagged", "derived"],
        ]]]);
    const bad = derivationVariant(value => {
        value.fromFiles = [{ file: 0, target: { release: 3, path: "reading.x", kind: "computation", identity: "e", body: "e" } }];
    });
    assert.deepEqual(bad.problems.map(item => item.code), ["provenance-unknown-symbol"]);
});

test("workspace claims are the image of the member relation", () => {
    const network = provenanceNetwork();
    const loaded = load(network);
    const factored = loaded.results.get(network.records.factored.uri);
    assert.deepEqual(factored.edges.map(edge => edge.via).sort(), ["derivation", "derivation", "derivation", "derivation", "derivation", "lineage"]);
    const variants = [
        ["a recorded map that differs", value => { value.members.pop(); }, "provenance-member-map"],
        ["a recorded via that differs", value => { value.members[0].via = "derivation"; }, "provenance-member-map"],
        ["no derived member", value => { value.witnesses = [value.witnesses[0]]; delete value.members; }, "provenance-workspace-kind"],
        ["an irrelevant witness", value => { value.witnesses.push({ uri: network.records.gathered.uri, cid: network.records.gathered.cid }); }, "provenance-witness-unestablished"],
        ["a merge from one workspace", value => { value.kind = "merged"; }, "provenance-workspace-kind"],
        ["a stale target", value => { value.target.cid = "stale"; }, "provenance-stale-ref"],
    ];
    for (const [name, change, code] of variants) {
        const copy = provenanceNetwork();
        change(copy.records.factored.value);
        const result = load(copy).results.get(copy.records.factored.uri);
        assert.equal(result.state, "inconsistent", name);
        assert.ok(result.problems.some(item => item.code === code), name + ": " + JSON.stringify(result.problems));
    }
    const gathered = loaded.results.get(network.records.gathered.uri);
    assert.equal(gathered.state, "established");
    assert.ok(gathered.edges.every(edge => edge.via === "lineage"));
    // A gathered member older than its source continues no history.
    const older = provenanceNetwork();
    older.records.gathered.value.sources[0] = older.strong(older.put(INDEX, RELEASE, {
        ...clone(older.records.grammars[0]), uri: older.records.grammars[0].uri.replace("0.3.0", "0.4.0"), cid: "grammar-0.4.0",
        value: { ...clone(older.records.grammars[0].value), version: "0.4.0" },
    }));
    const refused = load(older).results.get(older.records.gathered.uri);
    assert.equal(refused.state, "inconsistent");
    assert.ok(refused.problems.some(item => item.code === "provenance-workspace-kind" && /grammar:0\.3\.0/.test(item.message)));
});

test("a publisher's repository adds five tolerant provenance listings, and the index its attestations", async () => {
    const network = provenanceNetwork();
    const requests = [];
    const fetcher = async input => {
        const url = new URL(input);
        const collection = url.searchParams.get("collection"), did = url.searchParams.get("repo");
        if (url.hostname === "pds.example") {
            requests.push([did, collection]);
            if (collection === REVOCATION) return new Response("{}", { status: 400 });
            return Response.json({ records: network.list(did, collection) });
        }
        return Response.json(respond(input));
    };
    const api = registry(fetcher, new AbortController().signal);
    const records = await api.provenance(MOVER);
    assert.deepEqual(Object.keys(records), PROVENANCE_COLLECTIONS);
    assert.equal(records[ENDORSEMENT].length, 3);
    assert.deepEqual(records[REVOCATION], []);
    assert.equal((await api.publisher(MOVER)).length, 2);
    for (const collection of PROVENANCE_COLLECTIONS)
        assert.equal(requests.filter(([did, name]) => did === MOVER && name === collection).length, 1, collection);
    network.put(INDEX, ATTESTATION, attestation(60, network.records.succession, "attests"));
    assert.equal((await api.attestations()).length, 1);
    assert.equal(requests.filter(([did, name]) => did === MOVER && name === ATTESTATION).length, 0);
});

test("dependency edges to a predecessor are drawn to the head of its lineage", () => {
    const network = provenanceNetwork();
    const loaded = load(network);
    const { oldPackage, newPackage, responseModels } = network.records;
    const lineageOf = uri => loaded.joined.byURI.get(uri)?.head.uri ?? uri;
    assert.equal(lineageOf(oldPackage.uri), newPackage.uri);
    // The catalog holds one row per lineage: the predecessor is not a node.
    const rows = loaded.items.filter(item => lineageOf(item.uri) === item.uri);
    const nodes = packageConnections(rows, lineageOf);
    const consumer = responseModels.value.package.uri;
    assert.deepEqual(nodes.get(consumer).outgoing.map(edge => edge.uri), [newPackage.uri]);
    assert.ok(nodes.get(newPackage.uri).incoming.some(edge => edge.uri === consumer));
    // Without the lineage the edge has no node to land on.
    assert.deepEqual(packageConnections(rows).get(consumer).outgoing, []);
    const head = loaded.items.find(item => item.uri === newPackage.uri);
    const graph = packageGraph(head, head.versions[0], loaded.items, lineageOf);
    assert.ok(graph.incoming.some(edge => edge.uri === consumer));
    // The predecessor is the same package, not a dependent of it.
    assert.ok(!graph.incoming.some(edge => edge.uri === oldPackage.uri));
    const source = loaded.items.find(item => item.uri === consumer);
    assert.deepEqual(packageGraph(source, source.versions[0], loaded.items, lineageOf).outgoing.map(edge => edge.uri), [newPackage.uri]);
    assert.deepEqual(packageGraph(source, source.versions[0], loaded.items).outgoing.map(edge => edge.uri), [oldPackage.uri]);
});

test("continuity is shown from a live trusted attestation and never decides the state", () => {
    const network = provenanceNetwork();
    const { succession, factored } = network.records;
    const attest = (n, subject, checks) => attestation(n, subject, "attests", { standsFor: [], checks });
    const continuity = attest(20, succession, ["records", "content", "continuity"]);
    const content = attest(21, factored, ["records", "content"]);
    const extra = { [INDEX]: { [ATTESTATION]: [continuity, content] } };
    const loaded = load(network, { extra });
    assert.equal(loaded.results.get(succession.uri).continues, true);
    assert.equal(loaded.results.get(factored.uri).continues, false);
    assert.equal(loaded.results.get(factored.uri).verified, true);
    // An index outside the trust set, or a revoked attestation, shows nothing.
    assert.equal(load(network, { extra, trust: [] }).results.get(succession.uri).continues, false);
    const revoked = load(network, { extra: { [INDEX]: { [ATTESTATION]: [continuity],
        [REVOCATION]: [revocation(INDEX, 22, continuity)] } } });
    assert.equal(revoked.results.get(succession.uri).continues, false);
    // Without its predecessor's endorsement the claim stays claimed.
    const unendorsed = provenanceNetwork();
    const rows = unendorsed.repositories.get(MOVER);
    rows.set(ENDORSEMENT, rows.get(ENDORSEMENT).filter(record => record.value.subject.uri !== unendorsed.records.succession.uri));
    const alone = load(unendorsed, { extra: { [INDEX]: { [ATTESTATION]: [attest(20, unendorsed.records.succession, ["continuity"])] } } });
    assert.equal(alone.results.get(unendorsed.records.succession.uri).continues, true);
    assert.equal(alone.results.get(unendorsed.records.succession.uri).state, "claimed");
});
