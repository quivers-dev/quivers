import { createHash } from "node:crypto";
import { ANCHOR, ATTESTATION, DERIVATION, ENDORSEMENT, ENTRY, INDEX, PACKAGE, RELEASE, REVOCATION, SUCCESSION, YANK, PROFILE,
    WORKSPACE, WORKSPACE_DERIVATION, WORKSPACE_RELEASE } from "./catalog.js";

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
    })[q.get("collection")] ?? [] };
}

// The records of the worked examples in sections 16 and 17 of the provenance
// design: a package moved between accounts unchanged, a split of another
// package into five, the workspace factored out with them, and a workspace
// gathered from existing packages under one account.
export const MOVER = "did:plc:34mbm5v3umztwvvgnttvcz6e";
export const HANDLES = { [MOVER]: "aaronstevenwhite.io", [INDEX]: "quivers.dev" };
const ALPHABET = "234567abcdefghijklmnopqrstuvwxyz";
export const tid = n => "3mbx2c7xkqk" + ALPHABET[Math.floor(n / 32) % 32] + ALPHABET[n % 32];
const hash = (seed, size = 64) => createHash("sha256").update(seed).digest("hex").slice(0, size);
export const OLD_COMMIT = "0bd7cb77621116ded5a517a7471ad67082e7e4b9";
export const NEW_COMMIT = "c".repeat(40);
export const ORPHAN_COMMIT = "d".repeat(40);
export const OLD_GIT = "https://github.com/example/parser-linking";
export const NEW_GIT = "https://github.com/example/recordings";

export function provenanceNetwork() {
    const repositories = new Map();
    const put = (did, collection, record) => {
        if (!repositories.has(did)) repositories.set(did, new Map());
        const rows = repositories.get(did);
        rows.set(collection, [...(rows.get(collection) ?? []), record]);
        return record;
    };
    const strong = record => ({ uri: record.uri, cid: record.cid });
    const packages = new Map();
    // A package of a workspace is published as workspace/member.
    function publish(did, qualified, version, { git, commit, subdir, modules, dependencies = [], cid, createdAt } = {}) {
        const key = did + "/" + qualified;
        const [name, home] = qualified.split("/").reverse();
        const rkey = qualified.replace("/", ".");
        modules ??= [name];
        if (!packages.has(key)) packages.set(key, put(did, PACKAGE, {
            uri: `at://${did}/${PACKAGE}/${rkey}`, cid: "package-" + rkey + "-" + did.slice(-4),
            value: { $type: PACKAGE, name, ...(home && { workspace: `at://${did}/${WORKSPACE}/${home}` }), source: git, registry: ANCHOR },
        }));
        const pkg = packages.get(key);
        return put(did, RELEASE, {
            uri: `at://${did}/${RELEASE}/${rkey}:${version}`, cid: cid ?? "release-" + rkey + "-" + version + "-" + did.slice(-4),
            value: { $type: RELEASE, package: strong(pkg), name, version, git, commit, subdir, createdAt, quivers: ">=0.89",
                dependencies: dependencies.map(target => ({ package: target.value.package.uri, name: target.value.name,
                    minimum: target.value.version })),
                modules: modules.map(path => ({ path, core: hash("core" + path), interface: hash("interface" + path) })) },
        });
    }
    const workspaces = new Map();
    function workspace(did, name, version, members, { git, commit }) {
        const key = did + "/" + name;
        if (!workspaces.has(key)) workspaces.set(key, put(did, WORKSPACE, {
            uri: `at://${did}/${WORKSPACE}/${name}`, cid: "workspace-" + name,
            value: { $type: WORKSPACE, name, source: git, registry: ANCHOR },
        }));
        const base = workspaces.get(key);
        return put(did, WORKSPACE_RELEASE, {
            uri: `at://${did}/${WORKSPACE_RELEASE}/${name}:${version}`, cid: "workspace-release-" + name + "-" + version,
            value: { $type: WORKSPACE_RELEASE, name, version, workspace: strong(base), git, commit,
                createdAt: "2026-12-15T00:00:00Z", members: members.map(release => ({
                    package: release.value.package, release: strong(release), path: "packages/" + release.value.name,
                })) },
        });
    }
    const old = { git: OLD_GIT, commit: OLD_COMMIT, createdAt: "2026-12-15T09:15:00Z" };
    const moved = ["timecourse", "timecourse.alignment", "timecourse.layers"];
    const oldTimecourse = publish(MOVER, "parser_linking/timecourse", "0.1.0", { ...old, subdir: "packages/timecourse", modules: moved });
    const responseModels = publish(MOVER, "parser_linking/response_models", "0.1.0", { ...old, subdir: "packages/response_models",
        modules: ["response_models", "response_models.encoding", "response_models.electromagnetic", "response_models.hemodynamics",
            "response_models.likelihood"], dependencies: [oldTimecourse] });
    const parserLinking = workspace(MOVER, "parser_linking", "0.1.0", [oldTimecourse, responseModels], old);
    const fresh = { git: NEW_GIT, commit: NEW_COMMIT, createdAt: "2026-12-16T14:10:30Z" };
    const newTimecourse = publish(INDEX, "recordings/timecourse", "0.1.0", { ...fresh, subdir: "packages/timecourse", modules: moved });
    // Published by the predecessor after the move: an orphan, not a version of the package.
    const orphan = publish(MOVER, "parser_linking/timecourse", "0.2.0", { ...old, commit: ORPHAN_COMMIT, subdir: "packages/timecourse", modules: moved });
    const targets = {
        eeg: ["eeg", "eeg.forward"], meg: ["meg", "meg.forward"], fmri: ["fmri", "fmri.hrf", "fmri.balloon"],
        reading: ["reading", "reading.durations"], response_core: ["response_core", "response_core.kernels"],
    };
    const targetReleases = Object.entries(targets).map(([name, modules]) =>
        publish(INDEX, "recordings/" + name, "0.1.0", { ...fresh, subdir: "packages/" + name, modules,
            dependencies: name === "response_core" ? [newTimecourse] : [] }));
    const recordings = workspace(INDEX, "recordings", "0.1.0", [newTimecourse, ...targetReleases], fresh);

    const succession = put(INDEX, SUCCESSION, {
        uri: `at://${INDEX}/${SUCCESSION}/${tid(1)}`, cid: "claim-succession",
        value: { $type: SUCCESSION, predecessor: strong(packages.get(MOVER + "/parser_linking/timecourse")),
            successor: strong(packages.get(INDEX + "/recordings/timecourse")),
            carried: [{ release: strong(oldTimecourse), republished: strong(newTimecourse) }],
            note: "Time-course representation maintained by quivers.dev.", createdAt: "2026-12-16T12:00:00Z" },
    });
    const symbol = (release, path, kind, seed, body = seed) =>
        ({ release, path, kind, identity: hash(seed, 16), body: hash(body, 16) });
    const [EEG, MEG, FMRI, READING, CORE] = [0, 1, 2, 3, 4];
    const same = (source, target, kind) => ({ source: symbol(0, source, kind, source), target: symbol(target[0], target[1], kind, source),
        relation: source.split(".").at(-1) === target[1].split(".").at(-1) ? "same" : "renamed" });
    const derivation = put(INDEX, DERIVATION, {
        uri: `at://${INDEX}/${DERIVATION}/${tid(2)}`, cid: "claim-derivation",
        value: { $type: DERIVATION,
            sources: [{ ref: strong(responseModels), name: "response_models", version: "0.1.0", exports: { count: 6, digest: hash("exports") } }],
            targets: targetReleases.map(release => ({ ref: strong(release), name: release.value.name, version: "0.1.0",
                exports: { count: 4, digest: hash("exports" + release.value.name) } })),
            pairs: [
                same("response_models.Problem", [CORE, "response_core.Problem"], "family"),
                same("response_models.encoding.double_gamma", [CORE, "response_core.kernels.double_gamma"], "computation"),
                same("response_models.encoding.double_gamma", [FMRI, "fmri.hrf.double_gamma"], "computation"),
                same("response_models.hemodynamics.bold", [FMRI, "fmri.balloon.bold"], "computation"),
                same("response_models.likelihood.lognormal", [READING, "reading.durations.log_duration"], "computation"),
                ...[EEG, MEG].map(target => ({
                    source: symbol(0, "response_models.electromagnetic.predict", "computation", "predict"),
                    target: symbol(target, ["eeg", "meg"][target] + ".forward.predict", "computation", "predict-" + target),
                    relation: "adapted", change: "major", note: "The modality index is gone.",
                })),
            ],
            dropped: [{ symbol: symbol(0, "response_models.electromagnetic.Modality", "index", "modality"),
                reason: "Each package fixes its modality." }],
            complete: [0], createdAt: "2026-12-16T13:00:00Z" },
    });
    const endorse = (n, claim) => put(MOVER, ENDORSEMENT, {
        uri: `at://${MOVER}/${ENDORSEMENT}/${tid(n)}`, cid: "endorsement-" + n,
        value: { $type: ENDORSEMENT, subject: strong(claim), createdAt: "2026-12-16T14:00:00Z" },
    });
    const endorsements = [endorse(3, succession), endorse(4, derivation)];
    const factored = put(INDEX, WORKSPACE_DERIVATION, {
        uri: `at://${INDEX}/${WORKSPACE_DERIVATION}/${tid(5)}`, cid: "claim-factored",
        value: { $type: WORKSPACE_DERIVATION, kind: "factored", sources: [strong(parserLinking)], target: strong(recordings),
            witnesses: [strong(succession), strong(derivation)],
            members: [
                { source: strong(oldTimecourse), target: strong(newTimecourse), via: "lineage" },
                ...targetReleases.map(release => ({ source: strong(responseModels), target: strong(release), via: "derivation" })),
            ],
            createdAt: "2026-12-16T15:00:00Z" },
    });
    endorsements.push(endorse(6, factored));
    // Section 17: five standalone packages gathered into a workspace by their
    // own publisher, each continued by the workspace's package of the same name.
    const grammarCommit = "b77d07626e33" + "0".repeat(28);
    const grammars = ["grammar", "categorial", "ccg", "mg", "tlg"].map(name => publish(INDEX, name, "0.3.0",
        { git: "https://github.com/quivers-dev/" + name + ".git", commit: grammarCommit, modules: [name] }));
    const grammarGit = { git: "https://github.com/quivers-dev/grammars", commit: NEW_COMMIT };
    const grammarMembers = grammars.map(({ value: { name } }) => publish(INDEX, "grammars/" + name, "0.3.0",
        { ...grammarGit, subdir: "packages/" + name, modules: [name] }));
    const grammarMoves = grammars.map((release, i) => put(INDEX, SUCCESSION, {
        uri: `at://${INDEX}/${SUCCESSION}/${tid(40 + i)}`, cid: "claim-move-" + release.value.name,
        value: { $type: SUCCESSION, predecessor: release.value.package, successor: grammarMembers[i].value.package,
            carried: [{ release: strong(release), republished: strong(grammarMembers[i]) }], createdAt: "2026-12-16T15:30:00Z" },
    }));
    const grammarWorkspace = workspace(INDEX, "grammars", "0.1.0", grammarMembers, grammarGit);
    const gathered = put(INDEX, WORKSPACE_DERIVATION, {
        uri: `at://${INDEX}/${WORKSPACE_DERIVATION}/${tid(7)}`, cid: "claim-gathered",
        value: { $type: WORKSPACE_DERIVATION, kind: "gathered", sources: grammars.map(strong), target: strong(grammarWorkspace),
            createdAt: "2026-12-16T16:00:00Z" },
    });
    return {
        repositories, strong, put, publish, workspace,
        list: (did, collection) => repositories.get(did)?.get(collection) ?? [],
        records: { oldTimecourse, newTimecourse, orphan, responseModels, targetReleases, parserLinking, recordings,
            succession, derivation, factored, gathered, endorsements, grammars, grammarMembers, grammarMoves, grammarWorkspace,
            oldPackage: packages.get(MOVER + "/parser_linking/timecourse"), newPackage: packages.get(INDEX + "/recordings/timecourse") },
    };
}

export function revocation(did, n, subject, reason = "Withdrawn.") {
    return { uri: `at://${did}/${REVOCATION}/${tid(n)}`, cid: "revocation-" + n,
        value: { $type: REVOCATION, subject: { uri: subject.uri, cid: subject.cid }, reason, createdAt: "2026-12-17T00:00:00Z" } };
}

export function attestation(n, subject, verdict, fields = {}) {
    return { uri: `at://${INDEX}/${ATTESTATION}/${tid(n)}`, cid: "attestation-" + n,
        value: { $type: ATTESTATION, subject: { uri: subject.uri, cid: subject.cid }, verdict, createdAt: "2026-12-17T00:00:00Z", ...fields } };
}
