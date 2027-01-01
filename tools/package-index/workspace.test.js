import { test } from "node:test";
import assert from "node:assert/strict";
import { registry, publications, workspacePublications, workspaceReference, WORKSPACE, WORKSPACE_RELEASE,
    WORKSPACE_METADATA, PACKAGE, RELEASE, METADATA, YANK } from "./catalog.js";
import { ALICE, BOB, respond } from "./fixtures.js";
import { workspaceFixture } from "./workspace-fixture.js";
import { reader, workspaceLinks } from "./reader.js";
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

test("relative links use the workspace paths and both members' strong references", async () => {
    const { base, packages, versions, releases } = workspaceFixture();
    const [workspace] = workspacePublications(BOB, [base], releases);
    const records = new Map(publications(BOB, packages, versions, []).map(pkg => [pkg.uri, pkg]));
    const [snapshot] = workspace.versions;
    const [, observer, timecourse] = snapshot.members;
    const origin = records.get(timecourse.uri);
    const release = verifyMember(timecourse, origin).release;
    const options = { uri: workspace.uri, version: snapshot.version };
    const resolve = () => workspaceLinks(release, origin, [workspace], undefined, records);
    const sibling = "../parser_observers/README.md";
    const module = "../parser_observers/src/parser_observers/runs.qvr.md";
    const target = records.get(observer.uri);
    const pin = verifyMember(observer, target).release;
    pin.git = "https://github.com/example/earlier-publication";
    pin.subdir = "elsewhere";
    pin.modules.push("parser_observers.runs");
    assert.deepEqual(resolve()(sibling), { workspace: options, pkg: target, pin, document: "README.md", section: undefined });
    assert.deepEqual(resolve()("../../README.md"), { workspace: options, document: "README.md", section: undefined });
    assert.deepEqual(resolve()("../../CHANGELOG.md#unreleased"),
        { workspace: options, document: "CHANGELOG.md", section: "unreleased" });
    assert.deepEqual(resolve()("../parser_observers/CHANGELOG.md#fixed"),
        { workspace: options, pkg: target, pin, document: "CHANGELOG.md", section: "fixed" });
    assert.equal(resolve()("timecourse/examples/../../" + module + "#%CE%B1").section, "α");
    assert.equal(resolve()(module).pin.version, "0.3.0");
    assert.equal(resolve()(module).document, "src/parser_observers/runs.qvr.md");
    const docs = await reader(pin, new AbortController().signal, async url => {
        assert.ok(url.endsWith("/elsewhere/qvr.toml"));
        return new Response('[package]\nname="parser_observers"\nversion="0.3.0"\nsource="src"');
    });
    assert.equal(docs.destination(resolve()(module).document), "parser_observers.runs");
    assert.equal(docs.destination("src/parser_observers/examples/word.qvr.md"), "examples/word.qvr.md");
    for (const path of ["parser_observers/runs.qvr.md", "src/parser_observers/private.qvr.md",
        "src/parser_observers/examples/nested/word.qvr.md", "src/parser_observers/examples/bad-name.qvr.md"])
        assert.equal(docs.destination(path), null);
    for (const path of ["../../../README.md", "../unknown/README.md", "../parser_observers/notes.md",
        "../parser_observers%2FREADME.md", "../parser_observers/README.md?raw=1", "../parser_observers/README.md#%fe", "../parser_observers/a.qvr"])
        assert.equal(resolve()(path), null, path);
    records.delete(target.uri);
    assert.equal(resolve()(sibling), null);
    records.set(target.uri, target);
    observer.release.cid = "changed";
    assert.equal(resolve()(sibling), null);
    timecourse.cid = "changed";
    assert.equal(resolve(), null);
});

test("a reused release needs an explicit snapshot or an unambiguous origin", () => {
    const { base, packages, versions, releases } = workspaceFixture();
    const [work] = workspacePublications(BOB, [base], releases);
    const records = new Map(publications(BOB, packages, versions, []).map(pkg => [pkg.uri, pkg]));
    const [latest, earlier] = work.versions;
    const [state] = earlier.members;
    const origin = records.get(state.uri);
    const release = verifyMember(state, origin).release;
    const resolve = version => workspaceLinks(release, origin, [work], version && { uri: work.uri, version }, records);
    assert.equal(resolve(), null);
    assert.equal(resolve("9.9.9"), null);
    assert.equal(resolve(latest.version)("../timecourse/README.md").pin.version, "1.0.0");
    assert.equal(resolve(earlier.version)("../timecourse/README.md"), null);
    earlier.commit = release.commit;
    earlier.git = release.git.replace(/\.git$/, "");
    assert.equal(resolve()("../../README.md").workspace.version, earlier.version);
    assert.equal(resolve(latest.version)("../../README.md").workspace.version, latest.version);
});

test("workspace documents read just the root and client entry points, and defer member links to verified pins", async () => {
    const { base, packages, versions, releases } = workspaceFixture();
    const [work] = workspacePublications(BOB, [base], releases);
    const [release] = work.versions;
    release.subdir = "workspaces/parsing";
    const requests = [];
    const docs = await reader(release, new AbortController().signal, async url => {
        requests.push(url);
        if (url.endsWith("/README.md")) return new Response("[Client](examples/demo/src/demo.qvr.md)");
        if (url.endsWith("/CHANGELOG.md")) return new Response("[Member](packages/timecourse/CHANGELOG.md#unreleased)");
        return new Response("[History](../../../CHANGELOG.md)\n\n[Outside](../../../../README.md)");
    });
    const go = path => "?module=" + path;
    const client = "examples/demo/src/demo.qvr.md";
    assert.match((await docs.open("", go)).html, /href="\?module=examples\/demo\/src\/demo.qvr.md"/);
    const page = await docs.open(client, go);
    assert.match(page.html, /href="\?module=CHANGELOG.md"/);
    assert.doesNotMatch(page.html, /href="[^"]*README/);
    const link = "packages/timecourse/CHANGELOG.md#unreleased";
    assert.ok((await docs.open("CHANGELOG.md", go)).html.includes('data-qv-relative="' + link + '"'));
    const records = new Map(publications(BOB, packages, versions, []).map(pkg => [pkg.uri, pkg]));
    const resolve = docs.workspaceLinks(work, [work], null, records);
    assert.equal(resolve(link).pin.version, "1.0.0");
    assert.equal(resolve(link).section, "unreleased");
    assert.equal(resolve("../../../../README.md"), null);
    release.members.find(member => member.member === "timecourse").release.cid = "mismatch";
    assert.equal(resolve(link), null);
    for (const name of ["examples/demo/src/private.qvr.md", "../README.md", "packages/timecourse/CHANGELOG.md",
        "examples/%2e%2e/src/%2e%2e.qvr.md", "qvr-workspace.toml"]) await assert.rejects(docs.open(name, go));
    assert.deepEqual(requests, ["README.md", client, "CHANGELOG.md"].map(file =>
        "https://raw.githubusercontent.com/example/parser-linking/" + release.commit + "/workspaces/parsing/" + file));
});
