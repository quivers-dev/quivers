import { test } from "node:test";
import assert from "node:assert/strict";
import { registry, publications, workspacePublications, workspaceReference, WORKSPACE, WORKSPACE_RELEASE,
    WORKSPACE_METADATA, PACKAGE, RELEASE, METADATA, YANK } from "./catalog.js";
import { ALICE, BOB, respond } from "./fixtures.js";
import { workspaceFixture } from "./workspace-fixture.js";
import { verifyMember } from "./workspace-view.js";

test("workspace releases sort independently and retain pinned package versions from earlier commits", () => {
    const { base, metadata, packages, versions, releases } = workspaceFixture();
    const [item] = workspacePublications(BOB, [base], releases, [metadata]);
    assert.equal(item.displayName, "Parser linking");
    assert.equal(workspaceReference(item.uri).did, BOB);
    assert.deepEqual(item.versions.map(v => v.version), ["0.2.0", "0.1.0"]);
    assert.deepEqual(item.versions[0].members.map(m => m.version), ["0.1.1", "0.3.0", "1.0.0", "0.2.0"]);
    const member = item.versions[0].members[0];
    const packageRecord = publications(BOB, packages, versions, []).find(pkg => pkg.uri === member.uri);
    assert.equal(packageRecord.versions[0].version, "1.1.0");
    assert.equal(verifyMember(member, packageRecord).release.version, "0.1.1");
    assert.notEqual(verifyMember(member, packageRecord).release.commit, item.versions[0].commit);
    assert.equal(verifyMember(member, { ...packageRecord, cid: "different" }).mismatch, true);
    assert.equal(verifyMember({ ...member, release: { ...member.release, cid: "different" } }, packageRecord).mismatch, true);
    assert.equal(verifyMember(member, { ...packageRecord, versions: [] }).unavailable, true);
});

test("workspace snapshots reject invalid strong references, incomplete collections and unsafe paths", () => {
    const { base, releases } = workspaceFixture();
    const release = releases[1], [a, b] = release.value.members;
    const parse = (overrides = {}) => workspacePublications(BOB, [base], [{
        ...release, value: { ...release.value, ...overrides },
    }]);
    assert.equal(parse({ members: [{ ...a, path: "." }] })[0].versions[0].members[0].path, ".");
    assert.equal(parse({ members: [{ ...a, path: "components/state" }] }).length, 1);
    for (const path of ["/tmp/state", "one/../state", "one/./state", "one//state", "", "git:state",
        "a?b", "a#b", "one\\state", "one\nstate", "é".repeat(513)]) {
        assert.equal(parse({ members: [{ ...a, path }] }).length, 0, path);
    }
    for (const members of [
        [], "[invalid]", Array(129).fill(a),
        [a, { ...b, path: a.path }],
        [a, { ...a, path: b.path }],
        [{ ...a, package: { ...a.package, uri: a.package.uri.replace(BOB, ALICE) } }],
        [{ ...a, release: { ...a.release, uri: a.release.uri.replace(BOB, ALICE) } }],
        [{ ...a, release: { ...a.release, uri: a.release.uri.replace("state_measures", "wrong_name") } }],
    ]) assert.equal(parse({ members }).length, 0);
    assert.equal(parse({ workspace: { uri: base.uri, cid: "incorrect" } }).length, 0);
    assert.equal(parse({ git: "https://name:secret@example.com/project" }).length, 0);
});

test("a workspace is discoverable through relay records without grants or package backlinks", async () => {
    const { base, metadata, releases } = workspaceFixture();
    const events = [];
    let grantRequests = 0, baseReads = 0;
    const fetcher = async input => {
        const url = new URL(input);
        const collection = url.searchParams.get("collection");
        if (url.hostname === "constellation.microcosm.blue") return Response.json({ linking_records: [] });
        if (url.hostname === "bsky.network") return Response.json({ repos: collection === WORKSPACE ? [{ did: BOB }] : [] });
        if (url.hostname === "pds.example") {
            const table = { [WORKSPACE]: [base], [WORKSPACE_RELEASE]: releases, [WORKSPACE_METADATA]: [metadata],
                [PACKAGE]: [], [RELEASE]: [], [METADATA]: [], [YANK]: [] };
            if (collection === WORKSPACE) baseReads++;
            if (collection === "dev.quivers.index.entry") grantRequests++;
            return Response.json({ records: table[collection] ?? [] });
        }
        return Response.json(respond(input));
    };
    const api = registry(fetcher, new AbortController().signal);
    await Promise.all([api.scanWorkspaces(event => events.push(event)), api.workspaces(BOB)]);
    assert.equal(events.find(event => event.kind === "workspace").item.uri, base.uri);
    assert.equal(grantRequests, 0);
    assert.equal(baseReads, 1);
});
