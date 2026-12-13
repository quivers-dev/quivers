import assert from "node:assert/strict";
import { test } from "node:test";
import { reader, render, files, source } from "./reader.js";
import { ALICE, fixture, SHA } from "./fixtures.js";

const release = { ...fixture(ALICE).releases[0].value, subdir: "libs/example",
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
