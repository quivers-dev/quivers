import { test } from "node:test";
import assert from "node:assert/strict";
import { pageSlice } from "./browse.js";
import { registry, PROFILE } from "./catalog.js";
import { packageConnections, packageOrder, shortDescription } from "./discovery.js";
import { readmeDescription, render } from "./reader.js";
import { mayEditProfile, PROFILE_SCOPE, readProfileLinks, saveProfile } from "./profile.js";
import { ALICE, BOB, fixture, respond } from "./fixtures.js";

test("ranks packages by distinct current dependents and preserves the official-first default", () => {
    const owner = fixture(ALICE).pkg.uri;
    const dep = { package: owner, name: "grammar", minimum: "0.10.0" };
    const packageItem = (uri, did, name, dependencies, status) => ({
        uri, did, name, status, versions: [
            { version: "2.0.0", yanked: true, dependencies: [] },
            { version: "1.0.0", dependencies },
            { version: "0.1.0", dependencies: [dep] },
        ],
    });
    const a = packageItem(owner, ALICE, "grammar", [dep]);
    const b = packageItem(fixture(BOB).pkg.uri, BOB, "grammar", [dep, dep], "active");
    const c = packageItem(fixture(BOB, "other").pkg.uri, BOB, "other", []);
    const d = { ...packageItem(fixture(ALICE, "yanked").pkg.uri, ALICE, "yanked", [dep]),
        versions: [{ yanked: true, dependencies: [dep] }] };
    const items = [b, c, d, a];
    const nodes = packageConnections(items);
    assert.equal(nodes.get(a.uri).incoming.length, 1);
    assert.equal(nodes.get(a.uri).outgoing.length, 0);
    assert.deepEqual(nodes.get(b.uri).outgoing.map(edge => edge.uri), [a.uri]);
    assert.equal(nodes.has(d.uri), false);
    assert.deepEqual(items.slice().sort(packageOrder(nodes, "recommended")).slice(0, 2), [b, a]);
    assert.equal(items.slice().sort(packageOrder(nodes, "used"))[0], a);
});

test("renders a small catalog in one page and bounds a larger catalog", () => {
    const items = Array.from({ length: 53 }, (_, i) => i);
    assert.deepEqual(pageSlice(items.slice(0, 5), 1), { items: [0, 1, 2, 3, 4], count: 5, page: 1, total: 1 });
    assert.deepEqual(pageSlice(items, 2).items, items.slice(24, 48));
    assert.deepEqual(pageSlice(items, 4), { items: [48, 49, 50, 51, 52], count: 53, page: 3, total: 3 });
});

test("reads and clips plain pinned README summaries and skips badges and markup", () => {
    assert.equal(readmeDescription("# Grammar\n\n[![CI](https://ci.example/img)](https://ci.example)\n\n" +
        "A **grammar** with <b>annotated</b> examples and `Rule` values.\n"),
        "A grammar with annotated examples and Rule values.");
    assert.equal(readmeDescription("<script>ignore()</script>"), "");
    assert.equal(shortDescription("raw\u202A\ntext"), "raw text");
    assert.equal(Array.from(shortDescription("x".repeat(250))).length, 180);
});

test("verifies handles back to the DID and reads a profile from the shared PDS discovery", async () => {
    let documentFetches = 0;
    const api = registry(async url => {
        if (url.startsWith("https://plc.directory/")) documentFetches++;
        const data = respond(url);
        return Response.json(data, { status: data.error ? 400 : 200 });
    }, new AbortController().signal);
    assert.equal(await api.handle(ALICE), "alice.example");
    assert.equal(await api.handle(ALICE), "alice.example");
    assert.equal((await api.profile(ALICE)).value.displayName, "Alice");
    assert.equal(await api.profile(BOB), null);
    assert.equal(documentFetches, 1);
    const invalid = registry(async url => Response.json(url.includes("resolveHandle") ?
        { did: BOB } : respond(url)), new AbortController().signal);
    assert.equal(await invalid.handle(ALICE), null);
});

test("reads a bounded public image from the resolved publisher repository", async () => {
    const bytes = new Uint8Array([1, 2, 3]);
    const cid = "b" + "a".repeat(24);
    const requests = [];
    const record = { uri: `at://${ALICE}/app.bsky.actor.profile/self`,
        value: { $type: "app.bsky.actor.profile",
            avatar: { $type: "blob", mimeType: "image/png", size: bytes.length, ref: { $link: cid } } } };
    const avatarClient = registry(async (url, options) => {
        requests.push(url);
        assert.equal(options.credentials, "omit");
        if (url.includes("sync.getBlob")) {
            assert.equal(new URL(url).searchParams.get("cid"), cid);
            return new Response(bytes, { headers: { "content-type": "image/png" } });
        }
        if (!url.includes("repo.getRecord")) return Response.json(respond(url));
        return Response.json(record);
    }, new AbortController().signal);
    assert.deepEqual(new Uint8Array(await (await avatarClient.avatar(ALICE)).arrayBuffer()), bytes);
    assert.equal(requests.length, 3);
    const badClient = registry(async url => {
        if (url.includes("sync.getBlob")) return new Response("malformed", { headers: { "content-type": "text/html" } });
        return Response.json(url.includes("repo.getRecord") ? record : respond(url));
    }, new AbortController().signal);
    assert.equal(await badClient.avatar(ALICE), null);
});

test("writes the authenticated publisher’s own record with the actual narrow grant and CID", async () => {
    assert.equal(mayEditProfile(PROFILE_SCOPE), true);
    assert.equal(mayEditProfile("atproto"), false);
    assert.equal(mayEditProfile("atproto transition:generic"), false);
    assert.equal(mayEditProfile(PROFILE_SCOPE + " transition:generic"), false);
    assert.equal(mayEditProfile(PROFILE_SCOPE + " repo:*?action=create"), false);
    assert.equal(mayEditProfile("atproto repo:*?action=create&action=update"), false);
    assert.equal(mayEditProfile("atproto repo:" + PROFILE + "?action=create"), false);
    const uri = `at://${ALICE}/${PROFILE}/self`;
    const fields = { displayName: " Alice ", description: "A test profile.", website: "https://alice.example" };
    const writes = [];
    const session = {
        sub: ALICE,
        getTokenInfo: async () => ({ scope: PROFILE_SCOPE }),
        fetchHandler: async (endpoint, { body }) => {
            assert.equal(endpoint, "/xrpc/com.atproto.repo.putRecord");
            writes.push(JSON.parse(body));
            return Response.json({ cid: "new", uri });
        },
    };
    await assert.rejects(saveProfile(session, BOB, fields, null), /this publisher/);
    await assert.rejects(saveProfile({ ...session, getTokenInfo: async () => ({ scope: "atproto" }) },
        ALICE, fields, null), /permission/);
    await assert.rejects(saveProfile(session, ALICE, { ...fields, website: "javascript:alert(1)" }, null), /HTTPS/);
    assert.equal(writes.length, 0);
    assert.equal((await saveProfile(session, ALICE, fields, null)).cid, "new");
    await saveProfile(session, ALICE, fields, { uri, cid: "old" });
    assert.equal(writes[0].swapRecord, null);
    assert.deepEqual(writes[1], { repo: ALICE, collection: PROFILE, rkey: "self", swapRecord: "old",
        record: { $type: PROFILE, displayName: "Alice", description: "A test profile.", website: "https://alice.example/" } });
});

test("profile link edits preserve unknown fields and reject unsafe URLs and oversized labels", async () => {
    const uri = `at://${ALICE}/${PROFILE}/self`;
    const existing = { uri, cid: "previous", value: {
        $type: PROFILE, website: "https://alice.example/", note: "Retain this property.",
        links: [{ url: "https://bsky.app/profile/alice.example", configuration: { value: 1 } }],
    } };
    const writes = [];
    const session = {
        sub: ALICE,
        getTokenInfo: async () => ({ scope: PROFILE_SCOPE }),
        fetchHandler: async (_, { body }) => {
            writes.push(JSON.parse(body));
            return Response.json({ cid: "updated", uri });
        },
    };
    const fields = { displayName: "Alice", description: "Links to Quivers projects.", website: "https://alice.example/" };
    for (const link of [
        { url: "http://alice.example/", label: "" },
        { url: "https://alice:secret@alice.example/", label: "" },
        { url: "https://alice.example/" + "a".repeat(2048), label: "" },
        { url: "https://alice.example/", label: "a".repeat(65) },
        { url: "https://alice.example/", label: "👩‍💻".repeat(32) },
    ]) {
        await assert.rejects(saveProfile(session, ALICE, { ...fields, links: [link] }, existing), /HTTPS URL/);
    }
    await assert.rejects(saveProfile(session, ALICE, { ...fields,
        links: Array(13).fill({ url: "https://alice.example/", label: "" }),
    }, existing), /12 links/);
    assert.equal(writes.length, 0);
    const saved = await saveProfile(session, ALICE, { ...fields,
        links: [{ index: 0, url: "https://bsky.app/profile/alice.example", label: "Bluesky" },
            { url: "https://other.example:8443/tools", label: "" }],
    }, existing);
    assert.equal(writes[0].swapRecord, "previous");
    assert.equal(saved.value.note, existing.value.note);
    assert.deepEqual(saved.value.links, [
        { url: "https://bsky.app/profile/alice.example", label: "Bluesky", configuration: { value: 1 } },
        { url: "https://other.example:8443/tools" },
    ]);
    assert.deepEqual(readProfileLinks([{ url: "javascript:alert(1)" }, ...saved.value.links]),
        [{ url: "https://bsky.app/profile/alice.example", label: "Bluesky", index: 1 },
            { url: "https://other.example:8443/tools", label: "", index: 2 }]);
});

test("renders literate mathematics while leaving code, currency, and TeX HTML inert", () => {
    const markdown = "Given token embeddings $E_i$, update $h_t = \\tanh(W_x E_i + W_h h_{t-1})$. " +
        "It costs \\$4.\n\n$$\nh_t < 1\n$$\n\n`$literal$` and $<i>unsafe</i>$.\n\n" +
        "```qvr\n-- $literal$\n```";
    const { html } = render(markdown, "math.qvr.md", new Map(), "https://example.org/", () => "");
    assert.match(html, /class="arithmatex">\\\(E_i\\\)/);
    assert.match(html, /class="arithmatex">\\\[h_t &lt; 1\\\]/);
    assert.match(html, /&lt;i&gt;unsafe&lt;\/i&gt;/);
    assert.match(html, /It costs \$4\./);
    assert.match(html, /<code>\$literal\$<\/code>/);
    assert.match(html, /-- \$literal\$/);
});
