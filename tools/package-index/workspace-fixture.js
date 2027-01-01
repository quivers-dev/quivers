import { ANCHOR, PACKAGE, RELEASE, WORKSPACE, WORKSPACE_METADATA, WORKSPACE_RELEASE } from "./catalog.js";
import { BOB, SHA } from "./fixtures.js";

export const WORKSPACE_NAME = "parser_linking";
export const WORKSPACE_GIT = "https://github.com/example/parser-linking.git";
export const WORKSPACE_DID = BOB;

export function workspaceFixture(did = WORKSPACE_DID, workspace = WORKSPACE_NAME) {
    const uri = `at://${did}/${WORKSPACE}/${workspace}`;
    const base = { uri, cid: "workspace-cid", value: {
        $type: WORKSPACE, name: workspace, source: WORKSPACE_GIT, registry: ANCHOR, createdAt: "2026-12-12T00:00:00Z",
    } };
    const metadata = { uri: `at://${did}/${WORKSPACE_METADATA}/${workspace}`, cid: "workspace-metadata", value: {
        $type: WORKSPACE_METADATA, workspace: uri, displayName: "Parser linking",
        description: "Measures and response models for relating parsing states to observed reading times.",
    } };
    const packages = [], versions = [], members = [];
    for (const [name, version] of [
        ["state_measures", "0.1.1"], ["parser_observers", "0.3.0"],
        ["timecourse", "1.0.0"], ["response_models", "0.2.0"],
    ]) {
        const path = "packages/" + name;
        const key = workspace + "." + name;
        const pkg = { uri: `at://${did}/${PACKAGE}/${key}`, cid: "pkg-" + name,
            value: { $type: PACKAGE, name, workspace: uri, source: WORKSPACE_GIT, registry: ANCHOR } };
        packages.push(pkg);
        const release = v => ({
            uri: `at://${did}/${RELEASE}/${key}:${v}`, cid: "ver-" + v,
            value: { $type: RELEASE, name, version: v, package: { uri: pkg.uri, cid: pkg.cid },
                git: WORKSPACE_GIT, commit: "e".repeat(40), subdir: path, modules: [{ path: name }] },
        });
        const pinned = release(version);
        versions.push(pinned, release("1.1.0"));
        members.push({ package: { uri: pkg.uri, cid: pkg.cid }, release: { uri: pinned.uri, cid: pinned.cid }, path });
    }
    const release = (version, members) => ({
        uri: `at://${did}/${WORKSPACE_RELEASE}/${workspace}:${version}`, cid: "workspace-" + version,
        value: { $type: WORKSPACE_RELEASE, name: workspace, version, workspace: { uri, cid: base.cid },
            git: WORKSPACE_GIT, commit: SHA, createdAt: "2026-12-12T00:00:00Z", members,
            documentation: "https://example.com/parser-linking/" + version + "/" },
    });
    return { base, metadata, packages, versions, releases: [release("0.1.0", members.slice(0, 1)), release("0.2.0", members)] };
}
