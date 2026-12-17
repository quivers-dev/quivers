import assert from "node:assert/strict";
import { test } from "node:test";
import { METADATA, PROFILE, packageMetadataURI } from "./catalog.js";
import { ALICE, BOB, fixture } from "./fixtures.js";
import { saveMetadata } from "./package-metadata.js";
import { findWikidata } from "./tag-fields.js";
import { recordEditScope, recordWriteCollections } from "./record-edit.js";

const packageURI = fixture(ALICE).pkg.uri;
const uri = packageMetadataURI(packageURI);
const metadataScope = recordEditScope(new Set([METADATA]));
const saveDescription = (session, pack, description, existing) =>
    saveMetadata(session, pack, { description }, existing);

test("description and profile grants authorize only their declared record collections", () => {
    assert.deepEqual(recordWriteCollections(metadataScope), new Set([METADATA]));
    const both = recordEditScope(new Set([PROFILE, METADATA]));
    assert.deepEqual(recordWriteCollections(both), new Set([PROFILE, METADATA]));
    for (const broadened of [" transition:generic", " repo:*?action=update", " repo:" + METADATA + "?action=delete"])
        assert.equal(recordWriteCollections(both + broadened).size, 0);
});

test("a description uses compare-and-swap and preserves tags and extensions", async () => {
    const writes = [];
    const session = {
        sub: ALICE,
        getTokenInfo: async () => ({ scope: metadataScope }),
        fetchHandler: async (path, request) => {
            assert.equal(path, "/xrpc/com.atproto.repo.putRecord");
            writes.push(JSON.parse(request.body));
            return Response.json({ uri, cid: "saved" });
        },
    };
    await assert.rejects(saveDescription({ ...session, sub: BOB }, packageURI, "Test", null), /publisher/);
    await assert.rejects(saveDescription({ ...session, getTokenInfo: async () => ({ scope: "atproto" }) },
        packageURI, "Test", null), /permission/);
    await assert.rejects(saveDescription(session, packageURI, "two\nlines", null), /single line/);
    await assert.rejects(saveDescription(session, packageURI, "語".repeat(214), null), /640 UTF-8/);
    assert.equal(writes.length, 0);
    const first = await saveDescription(session, packageURI, "  A brief description.  ", null);
    assert.deepEqual(writes[0], { repo: ALICE, collection: METADATA, rkey: "grammar", swapRecord: null,
        record: { $type: METADATA, package: packageURI, description: "A brief description." } });
    const enriched = { ...first, value: { ...first.value, tags: [{ label: "Grammar" }], extra: 3 } };
    await saveDescription(session, packageURI, "", enriched);
    assert.deepEqual(writes[1], { ...writes[0], swapRecord: first.cid,
        record: { ...enriched.value, description: "" } });
    await assert.rejects(saveDescription({ ...session, fetchHandler: async () =>
        Response.json({ error: "InvalidSwap" }, { status: 400 }) },
        packageURI, "Try again", enriched), { cause: "InvalidSwap" });
});

test("tag edits ground Wikidata IDs and preserve fields from other knowledge graphs", async () => {
    const session = { sub: ALICE, getTokenInfo: async () => ({ scope: metadataScope }),
        fetchHandler: async () => Response.json({ uri, cid: "saved" }) };
    const old = { uri, cid: "previous", value: { $type: METADATA, package: packageURI,
        tags: [{ label: "Language", uri: "https://glottolog.org/id", evidence: "publisher" }] } };
    const tags = [{ label: "Linguistics", uri: "Q8162" },
        { label: "Language", uri: "https://glottolog.org/id", index: 0 },
        { label: "Another graph", uri: `at://${BOB}/dev.example.concept/topic` },
        { label: "Parsing", uri: "" }];
    const result = await saveMetadata(session, packageURI, { description: "", tags }, old);
    assert.deepEqual(result.value.tags, [
        { label: "Linguistics", uri: "https://www.wikidata.org/entity/Q8162" }, old.value.tags[0],
        { label: "Another graph", uri: tags[2].uri }, { label: "Parsing" },
    ]);
    for (const uri of ["javascript:alert(1)", "https://127.0.0.1/example", "https://www.wikidata.org/wiki/Q8162"])
        await assert.rejects(saveMetadata(session, packageURI, { description: "", tags: [...tags, { label: "Again", uri }] }, old));
    assert.deepEqual((await saveMetadata(session, packageURI, { description: "", tags: [] }, old)).value.tags, []);
});

test("Wikidata search reads bounded public item results from its Action API", async () => {
    const matches = await findWikidata("linguistics", new AbortController().signal, async (address, options) => {
        const url = new URL(address);
        assert.equal(url.origin, "https://www.wikidata.org");
        assert.equal(url.searchParams.get("action"), "wbsearchentities");
        assert.equal(url.searchParams.get("search"), "linguistics");
        assert.equal(url.searchParams.get("origin"), "*");
        assert.equal(options.credentials, "omit");
        return Response.json({ search: [
            { id: "Q8162", label: "linguistics", description: "scientific study of language" },
            { id: "P4", label: "Ignore properties" },
        ] });
    });
    assert.deepEqual(matches, [{ id: "Q8162", label: "linguistics",
        uri: "https://www.wikidata.org/entity/Q8162", description: "scientific study of language" }]);
});

test("examples save in order, an empty list removes them, and unedited fields are kept", async () => {
    const writes = [];
    const session = { sub: ALICE, getTokenInfo: async () => ({ scope: metadataScope }),
        fetchHandler: async (_path, request) => { writes.push(JSON.parse(request.body).record); return Response.json({ uri, cid: "saved" }); } };
    const old = { uri, cid: "previous", value: { $type: METADATA, package: packageURI, description: "Kept.",
        tags: [{ label: "Grammar" }], source: "https://github.com/a/b", future: { kept: true } } };
    const ordered = await saveMetadata(session, packageURI, { examples: ["movement", "agreement"] }, old);
    assert.deepEqual(ordered.value, { ...old.value, examples: ["movement", "agreement"] });
    const cleared = await saveMetadata(session, packageURI, { examples: [] }, ordered);
    assert.deepEqual(cleared.value, old.value);
    const untouched = await saveMetadata(session, packageURI, { tags: undefined, examples: undefined }, ordered);
    assert.deepEqual(untouched.value, ordered.value);
    for (const examples of [["a", "a"], ["1st"], ["../escape"], Array.from({ length: 65 }, (_, n) => "e" + n)])
        await assert.rejects(saveMetadata(session, packageURI, { examples }, old));
    assert.equal(writes.length, 3);
});
