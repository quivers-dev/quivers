import { test } from "node:test";
import assert from "node:assert/strict";
import { INDEX, PACKAGE, RELEASE, SUCCESSION, WORKSPACE, WORKSPACE_ENTRY, WORKSPACE_RELEASE, asGrant, asWorkspaceGrant,
    packageName, publications, reference, releaseReference, workspacePublications } from "./catalog.js";
import { groupByWorkspace } from "./discovery.js";
import { ALICE, MOVER, fixture, provenanceNetwork } from "./fixtures.js";
import { installName, officialStanding, standingLabel } from "./official.js";
import { evaluateClaims, parseClaims, recordView } from "./provenance.js";

const uri = key => `at://${ALICE}/${PACKAGE}/${key}`;

test("a package's name joins its workspace and its own name, and its key does the same", () => {
    assert.deepEqual(reference(uri("timeseries.observation")), { did: ALICE, name: "timeseries/observation",
        member: "observation", workspace: "timeseries", key: "timeseries.observation", uri: uri("timeseries.observation") });
    assert.equal(reference(uri("lm")).name, "lm");
    assert.equal(packageName("timeseries/observation").key, "timeseries.observation");
    for (const key of ["a.b.c", ".b", "a.", "A.b"]) assert.equal(reference(uri(key)), null, key);
    for (const name of ["a/b/c", "/b", "a/", "a.b", ""]) assert.equal(packageName(name), null, name);
    const release = releaseReference(`at://${ALICE}/${RELEASE}/timeseries.observation:0.1.0`);
    assert.deepEqual([release.name, release.version, release.publication],
        ["timeseries/observation", "0.1.0", uri("timeseries.observation")]);
});

test("a package record names its workspace exactly when its key does", () => {
    const { pkg, releases } = fixture(ALICE, "grammar");
    const read = (key, workspace) => publications(ALICE, [{ ...pkg, uri: uri(key), value: { ...pkg.value, workspace } }],
        [{ ...releases[0], uri: `at://${ALICE}/${RELEASE}/${key}:0.9.0`,
            value: { ...releases[0].value, package: { uri: uri(key), cid: pkg.cid } } }], []);
    const workspace = `at://${ALICE}/${WORKSPACE}/grammars`;
    assert.equal(read("grammars.grammar", workspace)[0].name, "grammars/grammar");
    assert.equal(read("grammar")[0].name, "grammar");
    assert.equal(read("grammars.grammar").length, 0);
    assert.equal(read("grammar", workspace).length, 0);
    assert.equal(read("logics.grammar", workspace).length, 0);
});

test("a workspace's grant makes each package its releases list official", () => {
    const network = provenanceNetwork();
    const list = (did, type) => network.list(did, type);
    const items = [], workspaces = new Map();
    for (const did of [MOVER, INDEX]) {
        items.push(...publications(did, list(did, PACKAGE), list(did, RELEASE), []));
        for (const item of workspacePublications(did, list(did, WORKSPACE), list(did, WORKSPACE_RELEASE))) workspaces.set(item.uri, item);
    }
    const subject = network.records.recordings.value.workspace.uri;
    const record = { uri: `at://${INDEX}/${WORKSPACE_ENTRY}/recordings`,
        value: { $type: WORKSPACE_ENTRY, name: "recordings", workspace: subject, status: "active" } };
    const grant = asWorkspaceGrant(record);
    assert.equal(grant.name, "recordings");
    assert.equal(asWorkspaceGrant({ ...record, value: { ...record.value, name: "other" } }), null);
    const standing = officialStanding(new Map(), new Map([[grant.uri, grant]]), workspaces);
    const official = items.filter(item => standing.packages.has(item.uri)).map(item => item.name).sort();
    assert.deepEqual(official, ["eeg", "fmri", "meg", "reading", "response_core", "timecourse"].map(name => "recordings/" + name));
    assert.equal(standing.workspaces.get(subject).status, "active");
    // Without the workspace's records nothing is official, and nothing fails.
    assert.equal(officialStanding(new Map(), new Map([[grant.uri, grant]]), new Map()).packages.size, 0);
    // A member has no grant of its own.
    const { grant: entry } = fixture(ALICE, "grammar");
    assert.equal(asGrant(entry).name, "grammar");
    assert.equal(asGrant({ ...entry, value: { ...entry.value, package: uri("grammars.grammar") } }), null);
});

test("a granted workspace that moved stays official under its current publisher", () => {
    const network = provenanceNetwork();
    const { parserLinking } = network.records;
    const old = parserLinking.value.workspace;
    const members = network.records.parserLinking.value.members.map(({ package: pack, release }, i) => {
        const key = pack.uri.split("/").at(-1), version = network.list(MOVER, RELEASE).find(row => row.uri === release.uri);
        return network.publish(INDEX, key.replace(".", "/"), "0.1.0", { ...version.value, subdir: "packages/" + i,
            dependencies: [], modules: version.value.modules.map(module => module.path) });
    });
    const next = network.workspace(INDEX, "parser_linking", "0.1.0", members, parserLinking.value);
    const succession = { uri: `at://${INDEX}/${SUCCESSION}/3mbx2c7xkqkzz`, cid: "moved", value: { $type: SUCCESSION,
        predecessor: old, successor: next.value.workspace, createdAt: "2026-12-16T12:00:00Z",
        carried: [{ release: { uri: parserLinking.uri, cid: parserLinking.cid } }] } };
    const [claim] = parseClaims(INDEX, [succession]);
    const workspaces = [MOVER, INDEX].flatMap(did =>
        workspacePublications(did, network.list(did, WORKSPACE), network.list(did, WORKSPACE_RELEASE)));
    const view = recordView([], workspaces);
    const { results } = evaluateClaims([claim], { attestations: [], endorsements: [{ uri: "e", cid: "e", author: MOVER,
        subject: { uri: claim.uri, cid: claim.cid } }] }, { indexes: [INDEX], view, packages: [] });
    assert.equal(results.get(claim.uri).state, "established", JSON.stringify(results.get(claim.uri).problems));
    const standing = officialStanding(new Map(), new Map([[old.uri, { status: "active" }]]),
        new Map(workspaces.map(item => [item.uri, item])), [...results.values()]);
    assert.ok(members.every(member => standing.packages.has(member.value.package.uri)));
    assert.equal(standing.packages.has(network.records.oldPackage.uri), false);
});

test("packages stand by workspace in name order, with standalone packages among the workspaces", () => {
    const item = (key, status, did = ALICE) => ({ ...reference(`at://${did}/${PACKAGE}/${key}`), status });
    const names = items => groupByWorkspace(items).map(entry => entry.name);
    assert.deepEqual(names([item("timeseries.observation"), item("lm"), item("grammars.grammar"),
        item("timeseries.kernels"), item("grammars.categorial")]),
    ["grammars/grammar", "grammars/categorial", "lm", "timeseries/observation", "timeseries/kernels"]);
    // A workspace with an official package comes first, its other packages included.
    assert.deepEqual(names([item("timeseries.observation", "active"), item("grammar"), item("timeseries.kernels")]),
        ["timeseries/observation", "timeseries/kernels", "grammar"]);
    // Workspaces of one name stay apart when their publishers differ.
    const shared = [item("grammars.grammar"), item("grammars.grammar", undefined, MOVER),
        item("grammars.ccg"), item("grammars.ccg", undefined, MOVER), item("grammars")];
    const places = groupByWorkspace(shared).map(entry => entry.did + "/" + (entry.workspace ?? ""));
    assert.equal(places.filter((place, i) => place !== places[i - 1]).length, 3);
});

test("a reference names an unofficial package under its publisher", () => {
    const item = key => reference(uri(key));
    assert.equal(installName(item("timeseries.observation"), "active", "alice.example"), "timeseries/observation");
    assert.equal(installName(item("timeseries.observation"), undefined, "alice.example"), "@alice.example/timeseries/observation");
    assert.deepEqual([standingLabel("active"), standingLabel("deprecated"), standingLabel()],
        ["Official", "Official · deprecated", "Community"]);
});
