import assert from "node:assert/strict";
import { test } from "node:test";
import { reader, render, files, source, pageSummary } from "./reader.js";
import { ALICE, fixture, SHA } from "./fixtures.js";

const release = { ...fixture(ALICE).releases[0].value, member: "grammar", subdir: "libs/example",
    modules: ["grammar", "grammar.rules"] };
const manifest = '[package]\nname="grammar"\nversion="0.9.0"\nsource="src"\n';
const go = (module, section) => "?module=" + module + (section ? "#qvr-doc-" + section : "");
const signal = new AbortController().signal;

test("GitHub and Tangled documentation use an immutable repository revision and subdirectory", () => {
    assert.equal(source(release).raw, "https://raw.githubusercontent.com/quivers-dev/grammar/" + SHA + "/libs/example/");
    assert.equal(source({ ...release, git: "https://tangled.org/quivers.dev/grammar" }).tangled, "quivers.dev/grammar");
    for (const fields of [{ git: "https://evil.example/o/r" }, { commit: "main" }, { subdir: "../other" },
        { git: "https://user@github.com/a/b" }, { subdir: "%2e%2e" }, { subdir: "/etc" }])
        assert.equal(source({ ...release, ...fields }), null);
    assert.equal(files(manifest, release).paths.get("grammar.rules"), "src/grammar/rules.qvr.md");
    for (const bad of ['"../escape"', '"/root"', '"%2e/"'])
        assert.throws(() => files(manifest.replace('"src"', bad), release));
    assert.throws(() => files(manifest.replace("0.9", "0.8"), release), /mismatch/);
});

test("Tangled resolves an account to a repository DID and requests the recorded commit", async () => {
    const owner = "did:web:quivers.dev";
    const request = async address => {
        const { pathname, searchParams: q } = new URL(address);
        if (pathname.endsWith("resolveHandle")) return Response.json({ did: owner });
        if (pathname.endsWith("getRepoByName")) {
            assert.equal(q.get("owner"), owner);
            return Response.json({ uri: "at://" + ALICE + "/org.tangled.repo.manifest/self",
                value: { $type: "org.tangled.repo.manifest", declaration: { owner, name: "grammar" } } });
        }
        assert.equal(q.get("repo"), ALICE);
        assert.equal(q.get("ref"), SHA);
        assert.equal(q.get("path"), "libs/example/qvr.toml");
        return new Response(manifest);
    };
    for (const repo of [ALICE, owner + "/grammar", "quivers.dev/grammar"])
        await reader({ ...release, git: "https://tangled.org/" + repo }, signal, request);
    await assert.rejects(reader({ ...release, git: "https://tangled.org/quivers.dev/wrong" },
        signal, request), /Mismatched/);
});

test("a literate import links to its sibling and keeps running examples inert", async () => {
    const urls = [];
    const docs = await reader(release, signal, async url => {
        urls.push(url);
        return new Response(url.endsWith("toml") ? manifest :
            "# Rules\n\n[Root](../grammar.qvr.md#case)\n\n```qvr example\n<test>\n```\n## Case\n### With `apply`\n## Case");
    });
    const page = await docs.open("grammar.rules", go);
    assert.match(page.html, /href="\?module=grammar#qvr-doc-case"/);
    assert.match(page.html, /Example.*&lt;test&gt;/s);
    assert.deepEqual(page.sections, [
        { id: "rules", title: "Rules", level: 1 },
        { id: "case", title: "Case", level: 2 },
        { id: "with-apply", title: "With apply", level: 3 },
        { id: "case-2", title: "Case", level: 2 },
    ]);
    assert.equal(urls.length, 2);
    assert.ok(urls.every(u => u.includes(SHA)));
    await assert.rejects(docs.open("grammar.private", go), /Unknown module/);
    assert.equal(urls.length, 2);
});

test("only a missing Markdown module triggers plain source fallback", async () => {
    for (const status of [404, 403]) {
        const docs = await reader(release, signal, async url => {
            if (url.endsWith("toml")) return new Response(manifest);
            if (url.endsWith(".md")) return new Response(null, { status });
            return new Response("<script>bad()</script>");
        });
        if (status === 404) assert.match((await docs.open("grammar", go)).html, /&lt;script&gt;/);
        else await assert.rejects(docs.open("grammar", go), /403/);
    }
});

test("linked examples render within the release without exposing arbitrary private files", async () => {
    const docs = await reader(release, signal, async url => {
        if (url.endsWith("toml")) return new Response(manifest);
        if (url.endsWith("README.md")) return new Response("[Check](src/grammar/examples/case.qvr.md#case)");
        assert.ok(url.endsWith("src/grammar/examples/case.qvr.md"));
        return new Response("# Case\n\n[Rules](../rules.qvr.md)");
    });
    assert.match((await docs.open("", go)).html, /\?module=examples\/case.qvr.md#qvr-doc-case/);
    assert.match((await docs.open("examples/case.qvr.md", go)).html, /\?module=grammar.rules/);
    for (const name of ["examples/../private.qvr.md", "examples/.env", "examples/%2e%2e/a.qvr.md"])
        await assert.rejects(docs.open(name, go), /Unknown module/);
});

test("untrusted Markdown cannot embed HTML, executable links, images or unchecked attributes", () => {
    const { html } = render([
        "<script>bad()</script>", "![bad](https://evil.example/track)", "[js](javascript:alert(1))",
        "[escape](../../secrets)", "[network](//evil.example)", "[site](https://example.org)",
        "```qvr\"><script>\nx & y\n```", "# <img src=x onerror=bad()>",
    ].join("\n\n"), "README.md", new Map(), "https://github.com/a/b/blob/" + SHA + "/", go);
    assert.doesNotMatch(html, /<script|<img|href="javascript|href="\/\/|href=".*secrets|src="https/);
    assert.match(html, /href="https:\/\/example.org\/".*noreferrer/);
});

test("a module graph shares outstanding reads, caches imports and retries failures", async () => {
    let reads = 0, parses = 0;
    const docs = await reader(release, signal, async url => {
        if (url.endsWith("toml")) return new Response(manifest);
        reads++;
        return new Response("```qvr\nimport grammar\n```");
    });
    const parse = async (text, mode) => {
        assert.equal(mode, "literate");
        assert.match(text, /import grammar/);
        if (++parses === 1) throw new Error("Interrupted");
        return ["grammar"];
    };
    await assert.rejects(docs.imports("grammar.rules", parse), /Interrupted/);
    const [page, imports] = await Promise.all([
        docs.open("grammar.rules", go), docs.imports("grammar.rules", parse),
    ]);
    assert.match(page.html, /language-qvr highlight/);
    assert.deepEqual(imports, ["grammar"]);
    assert.deepEqual(await docs.imports("grammar.rules", parse), imports);
    assert.equal(reads, 2);
    assert.equal(parses, 2);
    assert.throws(() => docs.imports("grammar.private", parse), /Unknown module/);
});

test("known fences select their lexer, including literate QVR tests", () => {
    const { html } = render(["```qvr example [numbers=float64]", "expect true", "```",
        "```shell", "qvr test", "```", "```qvrx", "<unsafe>", "```"].join("\n"),
        "README.md", new Map(), "", go);
    assert.equal(html.match(/language-qvr/g).length, 1);
    assert.match(html, /data-language="bash"/);
    assert.equal(html.match(/data-language=/g).length, 2);
    assert.match(html, /<small>Example<\/small>/);
    assert.match(html, /&lt;unsafe&gt;/);
});

test("a manifest's description and examples are read as the index shows them", () => {
    const catalog = text => files(manifest + text, release).catalog;
    assert.deepEqual(catalog('description = "  Shared grammar types. "\nexamples = ["movement", "1st", "agreement", "movement"]\n'),
        { description: "Shared grammar types.", examples: ["movement", "agreement"] });
    assert.deepEqual(catalog(""), { description: "", examples: null });
    assert.deepEqual(catalog("examples = []\n"), { description: "", examples: [] });
    for (const bad of ['description = "two\\nlines"', "description = 3", 'description = "' + "x".repeat(641) + '"'])
        assert.equal(catalog(bad + "\n").description, "");
});

test("example files are listed at the commit from GitHub and Tangled, and a missing directory has none", async () => {
    const answer = (url, listing) => {
        const { hostname, pathname, searchParams: q } = new URL(url);
        if (url.endsWith("qvr.toml")) return new Response(manifest);
        if (hostname === "api.github.com") {
            assert.equal(pathname, "/repos/quivers-dev/grammar/contents/libs/example/src/grammar/examples");
            assert.equal(q.get("ref"), SHA);
            return listing;
        }
        throw new Error("Unexpected " + url);
    };
    const github = await reader(release, signal, async url => answer(url, Response.json([
        { name: "movement.qvr.md", type: "file" }, { name: "agreement.qvr.md", type: "file" },
        { name: "helper.qvr", type: "file" }, { name: "bad-name.qvr.md", type: "file" }, { name: "nested.qvr.md", type: "dir" },
    ])));
    assert.deepEqual(await github.examples(), ["agreement", "movement"]);
    const missing = await reader(release, signal, async url => answer(url, new Response(null, { status: 404 })));
    assert.deepEqual(await missing.examples(), []);
    let attempts = 0;
    const limited = await reader(release, signal, async url => url.endsWith("toml") ? new Response(manifest) :
        (attempts++, Response.json({ message: "API rate limit exceeded" }, { status: 403 })));
    await assert.rejects(limited.examples(), /403/);
    await assert.rejects(limited.examples(), /403/);
    assert.equal(attempts, 2);

    const tangled = await reader({ ...release, git: "https://tangled.org/" + ALICE }, signal, async url => {
        const { pathname, searchParams: q } = new URL(url);
        if (pathname.endsWith("getBlob")) return new Response(manifest);
        assert.ok(pathname.endsWith("org.tangled.temp.git.getTree"));
        assert.deepEqual([q.get("repo"), q.get("ref"), q.get("path")], [ALICE, SHA, "libs/example/src/grammar/examples"]);
        return Response.json({ entries: [{ name: "charts.qvr.md", mode: "0100644" }, { name: "deep", mode: "0040000" }] });
    });
    assert.deepEqual(await tangled.examples(), ["charts"]);
});

test("a heading can name an example, but prose never describes it and a missing page is a 404", async () => {
    assert.deepEqual(pageSummary("# Movement in *MG*\n\nThis page derives e.g. wh-movement. Then it checks it.\n\n## Rules"),
        { title: "Movement in MG", description: "" });
    assert.deepEqual(pageSummary("```qvr\nexpect true\n```"), { title: "", description: "" });
    const reads = [];
    const docs = await reader(release, signal, async url => {
        if (url.endsWith("toml")) return new Response(manifest);
        reads.push(url);
        if (url.endsWith("src/grammar/examples/movement.qvr.md")) return new Response("# <b>Movement</b>\n\nWh-movement.");
        return new Response(null, { status: 404 });
    });
    assert.deepEqual(await docs.example("movement"), { title: "Movement", description: "" });
    await docs.example("movement");
    await assert.rejects(docs.example("gone"), error => error.status === 404);
    await assert.rejects(docs.example("../secret"), /Unknown module/);
    assert.equal(reads.filter(url => url.includes("movement")).length, 1);
});

test("the reader and list share a literal front matter title and keep section links", () => {
    const header = [
        "---", 'title: "Case: <b> & [link](https://example.org)"', "description: >-",
        "  Nouns agree", "  in number.", "---", "",
    ].join("\r\n");
    const title = "Case: <b> & [link](https://example.org)";
    for (const heading of ["", "# Old title\n\n"]) {
        const text = header + heading + "Body.\n\n## Rules\n\n```qvr\nexpect true\n```";
        assert.deepEqual(pageSummary(text), { title, description: "Nouns agree in number." });
        const { html, sections } = render(text, "x.qvr.md", new Map(), "", go);
        assert.deepEqual(sections.map(section => section.title), [title, "Rules"]);
        assert.equal(sections[1].id, "rules");
        assert.match(html, /Case: &lt;b&gt; &amp;/);
        assert.match(html, /<p>Body\.<\/p>/);
        assert.match(html, /expect true/);
        assert.doesNotMatch(html, /<a |<b>|Old title|Nouns|description:|title:|<hr/);
    }
});

test("headers are optional, confined to the beginning and read only string scalars", () => {
    const text = fields => "---\n" + fields + "\n---\n\n# Case\n\nA sentence.";
    assert.deepEqual(pageSummary(text("title: Subjects")), { title: "Subjects", description: "" });
    assert.deepEqual(pageSummary(text("description: 'A noun''s case.'")), { title: "Case", description: "A noun's case." });
    for (const field of ["description: true", "description: [test]", "description: '  '", "description: !custom Tagged",
        "description: {a: b}", "description: [", "title: &a [*a]\ndescription: *a", "description: x\ndescription: y"]) {
        assert.deepEqual(pageSummary(text(field)), { title: "Case", description: "" });
        assert.doesNotMatch(render(text(field), "x.qvr.md", new Map(), "", go).html, /description:/);
    }
    for (const body of ["---\nA paragraph.\n\n---\n", "Intro.\n\n" + text("description: Hello"), "---\ndescription: Hello"]) {
        assert.equal(pageSummary(body).description, "");
        assert.match(render(body, "x.qvr.md", new Map(), "", go).html, /A paragraph|Hello/);
    }
    assert.match(render(text("description: Hello"), "README.md", new Map(), "", go).html, /Hello/);
});

test("module summaries share a source read, cache the description and leave imports intact", async () => {
    const source = "---\ntitle: Cases\ndescription: Compare cases.\n---\n\n```qvr\nimport grammar\n```";
    let reads = 0;
    const docs = await reader(release, signal, async url => {
        if (url.endsWith("toml")) return new Response(manifest);
        reads++;
        return new Response(source);
    });
    const [description, page] = await Promise.all([
        docs.moduleDescription("grammar.rules"), docs.open("grammar.rules", go),
        docs.imports("grammar.rules", (text, mode) => {
            assert.equal(text, source);
            assert.equal(mode, "literate");
            return ["grammar"];
        }),
    ]);
    assert.equal(description, "Compare cases.");
    assert.equal(page.sections[0].title, "Cases");
    assert.equal(await docs.moduleDescription("grammar.rules"), description);
    await assert.rejects(docs.moduleDescription("grammar.private"), /Unknown module/);
    assert.equal(reads, 1);
});

test("a long title is abbreviated only in the list", () => {
    const title = "Movement and agreement ".repeat(8).trim();
    const source = "---\ntitle: " + title + "\n---\n\n## Rules";
    assert.ok(pageSummary(source).title.endsWith("…"));
    assert.equal(render(source, "x.qvr.md", new Map(), "", go).sections[0].title, title);
});

test("listing a plain module only probes for a Markdown file and retries transient errors", async () => {
    const reads = [];
    const docs = await reader(release, signal, async url => {
        if (url.endsWith("toml")) return new Response(manifest);
        reads.push(url);
        return new Response(null, { status: reads.length === 1 ? 503 : 404 });
    });
    for (const status of [503, 404, 404])
        await assert.rejects(docs.moduleDescription("grammar"), error => error.status === status);
    assert.equal(reads.length, 2);
    assert.ok(reads.every(url => url.endsWith("/grammar.qvr.md")));
});

test("a changelog keeps dated releases, historical identifiers, and Markdown at the package pin", async () => {
    const history = [
        "# Changelog", "## Unreleased", "## 0.9.0 - 2026-11-23", "### Changed",
        "- **Breaking** Use [rules](src/grammar/rules.qvr.md#case) in place of `parse`.",
        "### Fixed", "- **Escaped** <script>bad()</script>", "## v0.8 (preview)", "### Fixed",
        "- [Start here](README.md#getting-started)", "~~~text\n## 1.0.0 - 2026-12-12\n~~~",
    ].join("\n\n");
    const docs = await reader(release, signal, async url => {
        const path = url.slice(source(release).raw.length);
        return new Response(({ "qvr.toml": manifest, "README.md": "[Changes](CHANGELOG.md#unreleased)",
            "CHANGELOG.md": history, "src/grammar.qvr.md": "[History](../CHANGELOG.md)" })[path]);
    });
    assert.equal(docs.destination("CHANGELOG.md"), "CHANGELOG.md");
    assert.equal(docs.destination("src/CHANGELOG.md"), null);
    assert.match((await docs.open("", go)).html, /href="\?module=CHANGELOG.md#qvr-doc-unreleased"/);
    assert.match((await docs.open("grammar", go)).html, /href="\?module=CHANGELOG.md"/);
    const { html, sections, url } = await docs.open("CHANGELOG.md", go);
    assert.equal(url, source(release).view + "CHANGELOG.md");
    assert.deepEqual(sections.map(s => s.title), ["Changelog", "Unreleased", "0.9.0 - 2026-11-23", "v0.8 (preview)"]);
    assert.match(html, /<time datetime="2026-11-23">2026-11-23<\/time>/);
    assert.equal(html.match(/<time/g).length, 1);
    assert.match(html, /id="qvr-doc-fixed-2" class="qv-change-category"/);
    assert.match(html, /<strong class="qv-breaking">Breaking<\/strong>/);
    assert.match(html, /<strong>Escaped<\/strong> &lt;script&gt;/);
    assert.match(html, /href="\?module=grammar.rules#qvr-doc-case"/);
    assert.match(html, /href="\?module=#qvr-doc-getting-started"/);
    assert.doesNotMatch(render(history, "README.md", new Map(), "", go).html, /qv-change-|qv-breaking|<time/);
    assert.throws(() => docs.imports("CHANGELOG.md", () => []), /Unknown module/);
});

test("a missing changelog never falls back to an extensionless file", async () => {
    const requests = [];
    const docs = await reader(release, signal, async url => {
        if (url.endsWith("toml")) return new Response(manifest);
        requests.push(url);
        return new Response(null, { status: 404 });
    });
    await assert.rejects(docs.open("CHANGELOG.md", go), /404/);
    assert.deepEqual(requests, [source(release).raw + "CHANGELOG.md"]);
});
