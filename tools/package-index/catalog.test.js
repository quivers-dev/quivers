import { test } from "node:test";
import assert from "node:assert/strict";
import { INDEX, ANCHOR, DERIVATION, ENTRY, PACKAGE, METADATA, RELEASE, SUCCESSION, YANK, asGrant, exampleNames, identity, metadataFields,
    publications, publicURL, readText, reference, registry } from "./catalog.js";
import { ALICE, BOB, fixture, respond } from "./fixtures.js";

const signal = new AbortController().signal;
const client = fetcher => registry(fetcher, signal);

test("a grant names one publisher and one short name at the index DID", () => {
    const { grant, pkg } = fixture(ALICE);
    assert.equal(asGrant(grant).uri, pkg.uri);
    assert.equal(asGrant({ ...grant, uri: grant.uri.replace(INDEX, BOB) }), null);
    for (const fields of [{ name: "other" }, { status: "invented" }, { package: pkg.uri + "/x" }])
        assert.equal(asGrant({ ...grant, value: { ...grant.value, ...fields } }), null);
    assert.equal(reference(pkg.uri.replace("grammar", "../grammar")), null);
    assert.equal(reference(pkg.uri.replace("grammar", "admin;id")), null);
});

test("versions follow numerical order, the publisher and the exact yank CID", () => {
    const { pkg, releases, yank } = fixture(ALICE);
    const invalid = fixture(BOB).releases;
    const read = () => publications(ALICE, [pkg], [...releases, ...invalid],
        [yank])[0].versions;
    assert.deepEqual(read().map(v => v.version), ["1.0.0", "0.10.0", "0.9.0"]);
    assert.deepEqual(read().map(v => v.yanked), [true, false, false]);
    yank.value.version.cid = "old";
    assert.equal(read()[0].yanked, false);
    releases[2].value.package.uri = fixture(BOB).pkg.uri;
    releases[1].uri += "/bad";
    releases[0].value.commit = "main";
    assert.deepEqual(publications(ALICE, [pkg], releases, []), []);
});

test("official records stream before a delayed firehose and duplicate publishers hydrate once", async () => {
    const log = [], events = [];
    const slow = Promise.withResolvers(), published = Promise.withResolvers();
    const scan = client(async (url, options) => {
        assert.equal(options.credentials, "omit");
        assert.equal(options.redirect, "error");
        const u = new URL(url);
        log.push(u);
        if (u.hostname === "constellation.microcosm.blue") {
            assert.equal(u.searchParams.get("target"), ANCHOR);
            assert.equal(u.searchParams.get("path"), ".registry");
            await slow.promise;
        }
        if (u.hostname === "bsky.network") await slow.promise;
        return Response.json(respond(url));
    }).scan(event => {
        events.push(event);
        if (event.kind === "package") published.resolve(event.item);
    });
    const first = await published.promise;
    assert.equal(first.did, ALICE);
    assert.ok(events.some(e => e.kind === "grants"));
    // The relay is asked once for each collection that names a publisher:
    // packages, and the authors of successions and derivations.
    assert.deepEqual(log.filter(u => u.hostname === "bsky.network").map(u => u.searchParams.get("collection")).sort(),
        [DERIVATION, PACKAGE, SUCCESSION]);
    slow.resolve();
    await scan;
    assert.deepEqual(events.filter(e => e.kind === "package").map(e => e.item.did), [ALICE, BOB]);
    for (const did of [ALICE, BOB]) for (const collection of [PACKAGE, RELEASE, YANK, METADATA])
        assert.equal(log.filter(u => u.searchParams.get("repo") === did &&
            u.searchParams.get("collection") === collection).length, 1);
});

test("pagination does not wait on slow publishers, and repeated cursors end a partial scan", async () => {
    const wait = Promise.withResolvers(), pages = [], events = [];
    await client(async url => {
        const q = new URL(url).searchParams;
        if (q.get("collection") === ENTRY) {
            pages.push(q.get("cursor"));
            if (q.has("cursor")) wait.resolve();
            return Response.json({ ...respond(url), cursor: "next" });
        }
        if (q.get("repo") === ALICE) await wait.promise;
        if (url.includes("constellation")) throw new Error("unavailable");
        return Response.json(respond(url));
    }).scan(e => events.push(e));
    assert.deepEqual(pages, [null, "next"]);
    assert.deepEqual(events.filter(e => e.kind === "finish" && !e.ok).map(e => e.source).sort(), ["backlinks", "official"]);
    assert.ok(events.some(e => e.kind === "package" && e.item.did === BOB));
});

test("a failed index lookup cannot promote a community package", async () => {
    const events = [];
    await client(async url => {
        if (url.endsWith(INDEX)) throw new Error("unreachable");
        return Response.json(respond(url));
    }).scan(e => events.push(e));
    assert.ok(events.every(e => e.kind !== "grants"));
    assert.equal(events.filter(e => e.kind === "package").length, 2);
});

test("unsafe endpoints and malformed responses fail closed", async () => {
    for (const url of ["http://bad.example", "https://127.0.0.1", "https://a.local",
        "https://u@evil.example", "https://example.org:8888", "javascript:alert(1)"])
        assert.equal(publicURL(url), null);
    for (const did of ["did:web:localhost", "did:web:foo.example/x", "did:plc:abc", "did:web:127.1"])
        assert.equal(identity(did), null);
    for (const fields of [{ id: BOB }, { service: [] }])
        await assert.rejects(client(async url => Response.json({ ...respond(url), ...fields })).publisher(ALICE));
    await assert.rejects(readText(async () => new Response("abcdef"), "unused", signal, 4), /too large/);
    await assert.rejects(readText(async () => new Response(new Uint8Array([255])), "unused", signal), TypeError);
});


test("package metadata is keyed by owner and package and cannot alter published versions", () => {
    const { pkg, releases } = fixture(ALICE);
    const other = fixture(BOB).pkg;
    const wiki = "https://www.wikidata.org/entity/Q8078";
    const concept = `at://${BOB}/pub.chive.graph.node/logic`;
    const uri = `at://${ALICE}/${METADATA}/${pkg.value.name}`;
    const value = {
        $type: METADATA, package: pkg.uri, description: "  A concise description. ",
        tags: [{ label: "Logic", uri: wiki }, { label: "Another label", uri: wiki },
            { label: "Chive topic", uri: concept }, { label: "Plain" },
            { label: "Unsafe link", uri: "javascript:alert(1)" }],
    };
    const plain = publications(ALICE, [pkg, other], releases, [])[0];
    const [item] = publications(ALICE, [pkg, other], releases, [], [
        { uri, value }, { uri: uri.replace(ALICE, BOB), value: { ...value, description: "Wrong owner" } },
        { uri, value: { ...value, package: other.uri, description: "Wrong package" } },
    ]);
    assert.deepEqual(item.versions, plain.versions);
    assert.equal(item.cid, plain.cid);
    assert.equal(item.metadata.description, "A concise description.");
    assert.deepEqual(item.metadata.tags, [
        { label: "Logic", uri: wiki }, { label: "Chive topic", uri: concept },
        { label: "Plain", uri: undefined }, { label: "Unsafe link", uri: undefined },
    ]);
});

test("an examples list keeps its order and drops names that are not identifiers or repeat", () => {
    const many = Array.from({ length: 70 }, (_, n) => "e" + n);
    assert.deepEqual(exampleNames(["movement", "agreement", "movement", "1st", "../x", "a.b", 7, "x".repeat(129), "charts"]),
        ["movement", "agreement", "charts"]);
    assert.equal(exampleNames(many).length, 64);
    for (const value of [undefined, "movement", { movement: true }]) assert.equal(exampleNames(value), null);
    assert.deepEqual(metadataFields({ examples: ["b", "a", "<script>"] }).examples, ["b", "a"]);
    // An empty or unusable list leaves the order to the release's files.
    for (const examples of [[], ["../x"], "b"]) assert.equal("examples" in metadataFields({ examples }), false);
});
