import assert from "node:assert/strict";
import { test } from "node:test";
import { publications } from "./catalog.js";
import { accepts, moduleGraph, neighborDependencies, packageGraph } from "./connections.js";
import { packageConnections } from "./discovery.js";
import { ALICE, BOB, fixture, grammarFamily } from "./fixtures.js";
import { crossesBox, graphDimensions, radialLayout, routeArrow } from "./graph-layout.js";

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
    assert.deepEqual(graph.outgoing.map(n => [n.uri, n.minimum, n.version]), [[child.uri, "1.0.0", undefined]]);
    child.versions = [
        { version: "2.0.0", dependencies: [] },
        { version: "1.1.1", yanked: true, dependencies: [] },
        { version: "1.1.0", dependencies: [] },
    ];
    assert.deepEqual(packageGraph(root, release, [child]).outgoing.map(n => [n.minimum, n.version]), [["1.0.0", "1.1.0"]]);
});

test("package graphs keep direct declarations between visible neighbors at the displayed versions", () => {
    const { packages, releases } = grammarFamily();
    const items = publications(ALICE, packages, releases, []);
    const overview = packageConnections(items);
    const edgesOf = (edges, minimum) => edges.map(edge => {
        assert.equal(edge.minimum, minimum);
        return edge.from.split("/").at(-1) + " → " + edge.to.split("/").at(-1);
    }).sort();
    for (const [name, expected] of [
        ["grammar", ["ccg → categorial", "tlg → categorial"]],
        ["categorial", ["ccg → grammar", "tlg → grammar"]],
        ["ccg", ["categorial → grammar"]],
        ["mg", []],
    ]) {
        const item = items.find(item => item.name === name);
        const center = overview.get(item.uri);
        const network = neighborDependencies(center.incoming, center.outgoing, node => overview.get(node.uri).release);
        assert.deepEqual(edgesOf(network, "0.2.0"), expected);
        const graph = packageGraph(item, item.versions[1], items);
        assert.deepEqual(edgesOf(graph.edges, "0.1.0"), expected);
    }
    const ccg = items.find(item => item.name === "ccg");
    const categorial = items.find(item => item.name === "categorial");
    categorial.versions[0].dependencies = [];
    assert.deepEqual(packageGraph(ccg, ccg.versions[0], items).edges, []);
    assert.deepEqual(edgesOf(packageGraph(ccg, ccg.versions[1], items).edges, "0.1.0"), ["categorial → grammar"]);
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

test("radial traversal keeps shared marks and places the returning node in the spot it left", () => {
    const dimensions = graphDimensions(720);
    const first = radialLayout("core", ["ccg", "tlg", "mg"], dimensions);
    const next = radialLayout("ccg", ["core", "tlg", "categorial"], dimensions, first.memory);
    assert.deepEqual(next.positions.get("tlg"), first.positions.get("tlg"));
    assert.deepEqual(next.positions.get("core"), first.positions.get("ccg"));
    assert.equal(next.positions.size, 4);
    assert.equal(graphDimensions(320).limit, 6);
});

test("a rounded route goes around an intervening mark", () => {
    const obstacle = { left: 140, right: 210, top: 150, bottom: 235 };
    assert.equal(crossesBox([50, 190], [310, 190], obstacle), true);
    assert.equal(crossesBox([50, 140], [310, 140], obstacle), false);
    const path = routeArrow([50, 190], [310, 190], [obstacle], { width: 360, height: 400 });
    assert.match(path, /^M.* Q.* Q.* L/);
    assert.notEqual(path, routeArrow([50, 190], [310, 190], [], { width: 360, height: 400 }));
});

test("a link between nearby marks must accept the exact target on display", () => {
    const source = { uri: fixture(ALICE, "source").pkg.uri, version: "2.1.0" };
    const target = { uri: fixture(ALICE, "target").pkg.uri, version: "2.1.0" };
    const records = node => node === source ?
        { dependencies: [{ package: target.uri, minimum: "1.0.0" }] } : undefined;
    assert.deepEqual(neighborDependencies([source], [target], records), []);
    assert.equal(neighborDependencies([source], [{ ...target, version: "1.1.0" }], records)[0].minimum, "1.0.0");
});
