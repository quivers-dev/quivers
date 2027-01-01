import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { gzipSync } from "node:zlib";
import { parse } from "yaml";
import { ATTESTATION, DERIVATION, ENDORSEMENT, ENTRY, INDEX, PACKAGE, RELEASE, REVOCATION,
    SUCCESSION, WORKSPACE, WORKSPACE_ENTRY, WORKSPACE_METADATA, WORKSPACE_RELEASE, WORKSPACE_REQUEST, YANK,
    publications, workspacePublications } from "./catalog.js";
import { MOVER, provenanceNetwork, tid } from "./fixtures.js";
import { evaluateClaims, parseClaims, recordView } from "./provenance.js";
import { checkWorkflow, checkedRecords, decodeResult, releaseRequest, repository } from "./checks.js";
import { availability, commitRecord, evidenceRecord, grantRecord, moveRecord, pendingRequest, newRecord, recordParts,
    workspaceClaim, workspaceMetadata } from "./publishing.js";
import { editCollections, recordEditScope, recordWriteCollections } from "./record-edit.js";
import { saveMetadata } from "./package-metadata.js";

function load() {
    const network = provenanceNetwork();
    const packages = [], workspaces = [];
    for (const did of [MOVER, INDEX]) {
        const list = type => network.list(did, type);
        packages.push(...publications(did, list(PACKAGE), list(RELEASE), list(YANK)));
        workspaces.push(...workspacePublications(did, list(WORKSPACE), list(WORKSPACE_RELEASE)));
    }
    const view = recordView(packages, workspaces);
    const claims = parseClaims(INDEX, [network.records.succession, ...network.records.grammarMoves]);
    const { results, lineages } = evaluateClaims(claims, {}, { view, packages, indexes: [INDEX] });
    const state = { view, results, lineageOf: uri => lineages.byURI.get(uri)?.head.uri ?? uri };
    const client = { record: async (did, type, key) => network.list(did, type).find(row =>
        row.uri.endsWith("/" + key)) ?? null };
    return { state, packages, client, network, ...network.records };
}

function account(did) {
    const writes = [];
    const session = { sub: did, getTokenInfo: async () => ({ scope: recordEditScope(new Set(editCollections)) }),
        fetchHandler: async (endpoint, { body }) => {
            const input = JSON.parse(body);
            writes.push({ endpoint, ...input });
            return Response.json({ uri: "at://" + did + "/" + input.collection + "/" + input.rkey, cid: "saved" });
        } };
    return { session: () => session, writes };
}

test("OAuth advertises only supported operations and grants immutable collections create only", async () => {
    const metadata = JSON.parse(await readFile("../../docs/packages/client-metadata.json", "utf8"));
    assert.deepEqual(recordWriteCollections(metadata.scope), new Set(editCollections));
    assert.equal(editCollections.length, 18);
    for (const collection of [RELEASE, PACKAGE, WORKSPACE, WORKSPACE_RELEASE, ENDORSEMENT, ATTESTATION,
        SUCCESSION, DERIVATION, REVOCATION]) {
        const scope = recordEditScope(new Set([collection]));
        assert.equal(scope, "atproto repo:" + collection + "?action=create");
        assert.equal(recordWriteCollections(scope + "&action=update").size, 0);
    }
    assert.throws(() => recordParts("at://" + INDEX + "/" + RELEASE + "/a/b"));
});

test("workspace edits retain extensions, reject a changed owner and protect against concurrent edits", async () => {
    const { grammarWorkspace, client } = load();
    const uri = grammarWorkspace.value.workspace.uri;
    const fields = { displayName: "Formal grammars", description: "The grammar family." };
    const original = workspaceMetadata(INDEX, uri, fields);
    const existing = { ...original, cid: "before", value: { ...original.value, extra: true } };
    const edit = workspaceMetadata(INDEX, uri, { ...fields, description: "" }, existing);
    assert.throws(() => workspaceMetadata(MOVER, uri, fields));
    const owner = account(INDEX);
    await commitRecord(edit, owner, client, new AbortController().signal);
    assert.equal(owner.writes[0].swapRecord, "before");
    assert.equal(owner.writes[0].record.extra, true);
    assert.equal(owner.writes[0].record.description, undefined);
    await assert.rejects(commitRecord(edit, account(MOVER), client, new AbortController().signal), /author/);
});

test("a current repository edit preserves the immutable version and validates the URL", async () => {
    const { newPackage } = load();
    const owner = account(INDEX);
    await assert.rejects(saveMetadata(owner.session(), newPackage.uri, { source: "http://localhost" }, null));
    await saveMetadata(owner.session(), newPackage.uri, { source: "https://tangled.org/lab.example/project" }, null);
    assert.equal(owner.writes[0].record.source, "https://tangled.org/lab.example/project");
});

test("moves compare matching versions and workspace gatherings compute members", () => {
    const { state, oldPackage, newPackage, grammars, grammarWorkspace } = load();
    const old = state.view.record(oldPackage.uri).item, next = state.view.record(newPackage.uri).item;
    const move = moveRecord(INDEX, old, next, "Continuing here.", state);
    assert.equal(move.value.carried.length, 2);
    assert.equal(move.value.carried.filter(r => r.republished).length, 1);
    assert.throws(() => moveRecord(MOVER, old, next, "", state));
    next.versions[0].pins[0].core = "changed";
    assert.throws(() => moveRecord(INDEX, old, next, "", state), /differs/);
    const gathered = workspaceClaim(INDEX, { kind: "gathered", sources: grammars, target: grammarWorkspace,
        added: [], witnesses: [], note: "" }, state);
    assert.equal(gathered.value.members.length, 5);
    assert.throws(() => workspaceClaim(INDEX, { kind: "gathered", sources: grammars.slice(1), target: grammarWorkspace,
        added: [], witnesses: [], note: "" }, state), /continues no/);
});

test("evidence pins a claim, rejects stale records and never upgrades record checks to content checks", async () => {
    const { state, succession, client } = load();
    const signal = new AbortController().signal;
    const owner = account(MOVER);
    const endorse = evidenceRecord(MOVER, ENDORSEMENT, succession, { note: "Agreed" }, state);
    await commitRecord(endorse, owner, client, signal);
    assert.equal(owner.writes[0].endpoint, "/xrpc/com.atproto.repo.createRecord");
    assert.equal(owner.writes[0].record.subject.cid, succession.cid);
    assert.throws(() => evidenceRecord(INDEX, ENDORSEMENT, succession, { note: "" }, state));
    const attest = evidenceRecord(INDEX, ATTESTATION, succession, { verdict: "attests", parties: [MOVER], reason: "review" }, state);
    assert.deepEqual(attest.value.checks, ["records"]);
    assert.throws(() => evidenceRecord(MOVER, REVOCATION, succession, { reason: "Withdrawal" }, state));
    assert.throws(() => evidenceRecord(INDEX, REVOCATION, succession, { reason: " " }, state));
    const revoke = evidenceRecord(INDEX, REVOCATION, succession, { reason: "Correction" }, state);
    assert.equal(revoke.value.subject.cid, succession.cid);
    succession.cid = "different";
    await assert.rejects(commitRecord(endorse, owner, client, signal), /referenced record changed/);
    assert.equal(owner.writes.length, 1);
});

test("grant requests and yanks pin available versions and their publisher", async () => {
    const { client, grammars, newTimecourse, newPackage, recordings, state } = load();
    const pack = state.view.record(grammars[0].value.package.uri).item;
    const request = await grantRecord(INDEX, pack, { index: MOVER }, client);
    assert.match(request.rkey, /^[a-f0-9]{64}$/);
    assert.deepEqual(request.value.package, { uri: pack.uri, cid: pack.cid });
    assert.equal(await pendingRequest(MOVER, INDEX, request, [pack], client), pack);
    assert.equal(await pendingRequest(MOVER, INDEX, request, [{ ...pack, cid: "changed" }], client), undefined);
    assert.equal(await pendingRequest(MOVER, INDEX, { ...request, uri: request.uri + "0" }, [pack], client), undefined);
    // A workspace is granted as a whole; its packages carry no grant of their own.
    const workspace = state.view.record(recordings.value.workspace.uri).item;
    const whole = await grantRecord(INDEX, workspace, { index: MOVER }, client);
    assert.equal(whole.collection, WORKSPACE_REQUEST);
    assert.equal(await pendingRequest(MOVER, INDEX, whole, [workspace], client), workspace);
    const grant = await grantRecord(INDEX, workspace, { status: "active" }, client);
    assert.equal(grant.uri, `at://${INDEX}/${WORKSPACE_ENTRY}/recordings`);
    assert.deepEqual([grant.value.name, grant.value.workspace, grant.value.package], ["recordings", workspace.uri, undefined]);
    const member = state.view.record(newPackage.uri).item;
    await assert.rejects(grantRecord(INDEX, member, { index: MOVER }, client), /Choose the workspace/);
    assert.equal(await pendingRequest(MOVER, INDEX, { ...request, value: { ...request.value, package: { uri: member.uri, cid: member.cid } } },
        [member], client), undefined);
    // One name is granted to a package or to a workspace.
    const taken = { record: async (_, type) => type === ENTRY ? { uri: "taken" } : null };
    await assert.rejects(grantRecord(INDEX, workspace, { status: "active" }, taken), /already grants/);
    await assert.rejects(grantRecord(INDEX, workspace, { index: MOVER }, taken), /already grants/);
    const withdraw = await availability(INDEX, newTimecourse, true, client);
    assert.equal(withdraw.rkey, "recordings.timecourse:0.1.0");
    assert.equal(withdraw.value.yanked, true);
    await assert.rejects(availability(MOVER, newTimecourse, true, client));
});

test("GitHub and Tangled run the same isolated planner with no account secrets", () => {
    for (const [url, github] of [["https://github.com/demo/test.git", true], ["https://tangled.org/a.example/test", false]]) {
        const source = repository(url);
        assert.equal(source.github, github);
        const file = checkWorkflow(github, "print('plan')");
        const yaml = parse(file);
        const job = github ? yaml.jobs.check.steps.at(-1).run : yaml.steps[0].command;
        assert.match(job, /python -I -' <<'QVR_CHECK'\nprint\('plan'\)\nQVR_CHECK/);
        assert.equal(file.includes("APP_PASSWORD"), false);
        assert.match(job, /publication.json:ro/);
    }
    assert.throws(() => repository("https://github.com/owner/name?query=x"));
});

test("CI result binding and retry after the first record has been created", async () => {
    const { newTimecourse, newPackage } = load();
    const request = releaseRequest(INDEX, { action: "package", name: "recordings/timecourse", version: "0.1.0", subdir: newTimecourse.value.subdir,
        commit: newTimecourse.value.commit, git: newTimecourse.value.git, documentation: "", republish: "" });
    const result = { request, records: [[PACKAGE, "recordings.timecourse", newPackage.value],
        [RELEASE, "recordings.timecourse:0.1.0", { ...newTimecourse.value, package: { uri: newPackage.uri, cid: "(dry run)" } }]] };
    const encoded = gzipSync(JSON.stringify(result)).toString("base64");
    const parsed = await decodeResult("2026-01-01 QVR-PLAN-0 " + encoded + "\nQVR-END");
    const client = { record: async () => null };
    assert.equal((await checkedRecords(parsed, request, client)).length, 2);
    await assert.rejects(checkedRecords(parsed, { ...request, commit: "d".repeat(40) }, client));
    client.record = async (_, type) => type === PACKAGE ? newPackage : null;
    const [plan] = await checkedRecords(parsed, request, client);
    assert.equal(plan.value.package.cid, newPackage.cid);
    assert.equal(plan.collection, RELEASE);
    await assert.rejects(checkedRecords({ request, records: [[REVOCATION, tid(2), {}]] }, request, client));
    assert.throws(() => newRecord("wrong", RELEASE, {}));
});
