import { ENTRY, INDEX, PACKAGE, RELEASE, YANK, PROFILE } from "./catalog.js";

export const ALICE = "did:plc:" + "a".repeat(24);
export const BOB = "did:web:bob.example";
export const SHA = "f".repeat(40);
export function fixture(did, name = "grammar") {
    const uri = `at://${did}/${PACKAGE}/${name}`;
    const pkg = { uri, cid: "package1", value: { $type: PACKAGE, name, source: "fixture" } };
    const grant = { uri: `at://${INDEX}/${ENTRY}/${name}`,
        value: { $type: ENTRY, name, status: "active", package: uri } };
    const release = version => ({
        uri: `at://${did}/${RELEASE}/${name}:${version}`, cid: "v" + version,
        value: { $type: RELEASE, package: { uri, cid: pkg.cid }, name, version,
            git: "https://github.com/quivers-dev/" + name + ".git", commit: SHA, quivers: ">=0.87",
            dependencies: [], modules: [{ path: name }, { path: name + ".rules" }] },
    });
    const releases = ["0.9.0", "0.10.0", "1.0.0"].map(release);
    const yank = { uri: `at://${did}/${YANK}/${name}:1.0.0`, value: { $type: YANK, yanked: true,
        version: { uri: releases[2].uri, cid: releases[2].cid } } };
    return { pkg, grant, releases, yank };
}

export function grammarFamily(did = ALICE) {
    const dependencies = {
        grammar: [], categorial: ["grammar"], mg: ["grammar"],
        ccg: ["categorial", "grammar"], tlg: ["categorial", "grammar"],
    };
    const packages = Object.keys(dependencies).map(name => fixture(did, name));
    const records = packages.map(item => item.pkg);
    const releases = packages.flatMap(({ releases: [template] }) => {
        const { name } = template.value;
        return ["0.1.0", "0.2.0"].map(version => ({
            uri: `at://${did}/${RELEASE}/${name}:${version}`, cid: "v" + version,
            value: { ...template.value, version, dependencies: dependencies[name].map(target => ({
                package: `at://${did}/${PACKAGE}/${target}`, name: target, minimum: version,
            })) },
        }));
    });
    return { packages: records, releases, grants: packages.map(item => item.grant) };
}

export function respond(url) {
    const { hostname, pathname, searchParams: q } = new URL(url);
    if (hostname === "plc.directory" || hostname === "bob.example") {
        const id = hostname === "plc.directory" ? pathname.slice(1) : BOB;
        return { id, alsoKnownAs: [id === ALICE ? "at://alice.example" : "at://bob.example"], service: [
            { id: "#atproto_pds", type: "AtprotoPersonalDataServer", serviceEndpoint: "https://pds.example" },
        ] };
    }
    if (hostname === "public.api.bsky.app")
        return { did: q.get("handle") === "alice.example" ? ALICE : BOB };
    if (hostname === "constellation.microcosm.blue")
        return { linking_records: [{ did: BOB, collection: PACKAGE, rkey: "grammar" }] };
    if (hostname === "bsky.network") return { repos: [{ did: ALICE }, { did: BOB }] };
    if (hostname !== "pds.example") throw new Error("Unexpected origin");
    const did = q.get("repo");
    if (pathname.endsWith("/com.atproto.repo.getRecord")) {
        if (q.get("collection") !== PROFILE || did !== ALICE) return { error: "RecordNotFound" };
        return { uri: `at://${ALICE}/${PROFILE}/self`, cid: "profile1",
            value: { $type: PROFILE, displayName: "Alice", description: "Grammars for example languages.", website: "https://alice.example/" } };
    }
    const { pkg, releases, yank } = fixture(did);
    return { records: ({
        [ENTRY]: [fixture(ALICE).grant], [PACKAGE]: [pkg], [RELEASE]: releases, [YANK]: [yank],
    })[q.get("collection")] };
}
