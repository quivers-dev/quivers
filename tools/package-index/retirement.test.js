import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { DERIVATION, INDEX, PACKAGE, RELEASE, SUCCESSION, WORKSPACE, WORKSPACE_DERIVATION, WORKSPACE_RELEASE,
    publications, workspacePublications } from "./catalog.js";
import { MOVER, provenanceNetwork } from "./fixtures.js";
import { derivationField, mirrorRequest, retirementPlan, reviewedCI } from "./retirement-plan.js";

function example() {
    const { list, records } = provenanceNetwork();
    const rows = [INDEX, MOVER].flatMap(did => publications(did, list(did, PACKAGE), list(did, RELEASE), []));
    const spaces = [INDEX, MOVER].flatMap(did => workspacePublications(did, list(did, WORKSPACE), list(did, WORKSPACE_RELEASE)));
    const releases = [...rows, ...spaces].flatMap(p => p.versions);
    const read = row => releases.find(r => row.uri === r.uri);
    const sources = [read(records.oldTimecourse), read(records.responseModels)];
    const targets = [read(records.newTimecourse), ...records.targetReleases.map(read)];
    const data = { status: "unverified", checkedAt: "2025-01-01T00:00:00Z", note: "", alternate: targets[0].git };
    return { did: INDEX, publications: new Map(rows.map(p => [p.uri, p])), sources, targets, data,
        prior: [read(records.parserLinking)], next: [read(records.recordings)], results: new Map() };
}

test("retirement separates package transfers from splits and workspace witnesses", async () => {
    const options = example();
    const plan = await retirementPlan(options);
    assert.deepEqual(plan.review.claims.map(c => c.type), [SUCCESSION, DERIVATION, WORKSPACE_DERIVATION]);
    assert.deepEqual(plan.review.claims[2].witnesses, []);
    assert.equal(plan.review.claims[1].targets.length, 5);
    assert.equal(plan.review.statuses[0].status, "unverified");
    assert.equal(plan.review.mirrors[0].authorization, "Pending mirror endorsement");
    assert.equal(plan.sha256, (await retirementPlan(options)).sha256);
    options.data.approved = plan.sha256;
    await retirementPlan(options);
    options.data.note = "Different evidence";
    await assert.rejects(retirementPlan(options), /changed/);
    delete options.data.approved;
    options.data.status = "deleted";
    options.data.confirm = true;
    await assert.rejects(retirementPlan(options), /original publisher/);
    options.did = MOVER;
    options.data.status = "moved";
    await assert.rejects(retirementPlan(options), /destination/);
    Object.assign(options.data, { checked: true, destination: options.targets[0].git });
    assert.equal((await retirementPlan(options)).review.statuses[0].status, "moved");
});

test("a transferred release can also be selected as a source of a derivation", async () => {
    const options = example();
    const chosen = options.sources.map(row => row.uri);
    const key = derivationField(INDEX);
    const plan = await retirementPlan(options);
    assert.deepEqual(plan.review.claims[1].sources.map(row => row.uri), chosen.slice(1));
    options.data[key] = chosen;
    const { review } = await retirementPlan(options);
    assert.deepEqual(review.claims[0].sources.map(row => row.uri), chosen.slice(0, 1));
    assert.deepEqual(review.claims[1].sources.map(row => row.uri), chosen);
    options.data[key] = [...chosen, "unselected-source"];
    await assert.rejects(retirementPlan(options), /current historical releases/);
});

test("a check from a different release cannot activate a mirror", async () => {
    const options = example();
    const request = mirrorRequest(options.did, options.sources, options.data.alternate);
    const report = request.proposals.map(proposal => ({ proposal, result: "pins-match", checkedAt: options.data.checkedAt }));
    options.result = { request, records: [], report };
    const { review } = await retirementPlan(options);
    assert.ok(review.mirrors.every(m => !m.usable && m.authorization === "Pending mirror endorsement"));
    for (const change of [{ cid: "wrong" }, { commit: "0".repeat(40) }, { subdir: "" }])
        await assert.rejects(retirementPlan({ ...options, sources: options.sources.map(s => ({ ...s, ...change })) }), /does not match/);
    options.data.alternate = options.sources[0].git;
    await assert.rejects(retirementPlan(options), /different mirror/);
});

test("optional qvr ci plan binds exact bytes, account, target directories and commit", async () => {
    const { targets, did } = example();
    const row = targets[0];
    const ci = JSON.stringify({ identity: { settings: { publisher: did }, git: row.git, commit: row.commit },
        members: [{ name: row.name, path: row.subdir, version: row.version }] });
    const sha = createHash("sha256").update(ci).digest("hex");
    assert.equal((await reviewedCI({ ci, sha }, did, [row])).sha256, sha);
    await assert.rejects(reviewedCI({ ci: ci + "\n", sha }, did, [row]), /digest/);
    await assert.rejects(reviewedCI({ ci, sha }, MOVER, [row]), /publisher/);
    await assert.rejects(reviewedCI({ ci, sha }, did, [{ ...row, commit: "unknown" }]), /targets/);
});
