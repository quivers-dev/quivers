import assert from "node:assert/strict";
import { test } from "node:test";
import { accepts, moduleGraph, packageGraph } from "./connections.js";
import { ALICE, BOB, fixture } from "./fixtures.js";

test("compatible minima stop at the first nonzero component", () => {
    for (const [minimum, version, ok] of [
        ["1.8.0", "1.10.0", true], ["1.8.0", "1.7.9", false], ["1.8.0", "2.0.0", false],
        ["0.3.1", "0.3.2", true], ["0.3.1", "0.4.0", false], ["0.3.2", "0.3.1", false],
        ["0.0.2", "0.0.2", true], ["0.0.2", "0.0.3", false], ["0.0.0", "0.0.1", false],
    ]) assert.equal(accepts(minimum, version), ok, minimum + " → " + version);
});

test("reverse edges use identity and the newest eligible consumer per publisher", () => {
    const pkg = (did, name) => ({ did, name, uri: fixture(did, name).pkg.uri, versions: [] });
    const root = pkg(ALICE, "base"), other = pkg(BOB, "base"), child = pkg(BOB, "child");
    const depends = (p, minimum) => ({ package: p.uri, name: p.name, minimum });
    const dependent = (version, dep, yanked = false) => ({ version, yanked, dependencies: [dep] });
    const release = dependent("0.3.9", depends(child, "1.0.0"));
    const incoming = pkg(ALICE, "parent");
    incoming.versions = [dependent("1.9.0", depends(root, "0.3.0"), true),
        dependent("1.8.0", depends(other, "0.3.0")), dependent("1.7.0", depends(root, "0.4.0")),
        dependent("1.6.0", depends(root, "0.3.2")), dependent("1.0.0", depends(root, "0.3.0"))];
    const unrelated = pkg(BOB, "parent");
    unrelated.versions = [dependent("2.0.0", depends(other, "0.3.2"))];
    const graph = packageGraph(root, release, [incoming, unrelated, other, child]);
    assert.deepEqual(graph.incoming.map(n => [n.uri, n.version]), [[incoming.uri, "1.6.0"]]);
    assert.deepEqual(graph.outgoing.map(n => [n.uri, n.version]), [[child.uri, "1.0.0"]]);
});

test("a module scan is bounded and keeps isolated and unreadable modules distinct", async () => {
    const names = ["core", "core.a", "core.b", "core.c", "core.d", "core.e"];
    let live = 0, peak = 0;
    const { first, nodes, failed } = await moduleGraph(names, async name => {
        peak = Math.max(peak, ++live);
        await Promise.resolve();
        live--;
        if (name === "core.d") throw new Error("404");
        if (name === "core.a") return ["core.b", "std.data", "core.b", "other.a"];
        if (name === "core.b") return ["core.c"];
        return [];
    }, new AbortController().signal, () => {});
    assert.equal(peak, 4);
    assert.equal(first.name, "core.b");
    assert.deepEqual(first.incoming, [{ name: "core.a" }]);
    assert.deepEqual(first.outgoing, [{ name: "core.c" }]);
    assert.deepEqual(nodes.get("core.e").incoming, []);
    assert.deepEqual(failed, ["core.d"]);
});
