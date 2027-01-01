import { ANCHOR, ATTESTATION, DERIVATION, ENDORSEMENT, NAME, VERSION, PACKAGE, WORKSPACE, RELEASE,
    WORKSPACE_RELEASE, TID, identity, packageName, publicURL, publications, workspacePublications } from "./catalog.js";
import { parseClaims, parseEvidence } from "./provenance.js";
import { newRecord, readRecord } from "./publishing.js";

export const requestFile = ".quivers/publication.json";

export function repository(value) {
    const url = publicURL(value);
    if (!url || url.search || url.hash || !["github.com", "tangled.org"].includes(url.hostname))
        throw new Error("Enter an HTTPS GitHub or Tangled repository URL.");
    const repo = url.pathname.slice(1).replace(/\/$/, "").replace(/\.git$/, "");
    const github = url.hostname === "github.com";
    if (!/^[a-zA-Z0-9_.:-]+\/[a-zA-Z0-9_.-]+$/.test(repo) && (github || !identity(repo)))
        throw new Error("Include the account and repository name.");
    return { github, base: url.origin + "/" + repo,
        path: (github ? ".github" : ".tangled") + "/workflows/quivers-publication.yml" };
}

export function checkWorkflow(github, runner) {
    // Only the request file enters the container. No git credentials or
    // publisher tokens are needed to check public records and source commits.
    const command = [
        "set -eu",
        "test -f " + requestFile + " && test ! -L " + requestFile + " && test ! -L .quivers || exit 1",
        'docker run --rm -i --platform linux/amd64 -v "$PWD/' + requestFile + ':/check/' + requestFile + ':ro" -w /check ' +
            "python:3.14-slim sh -ec 'export DEBIAN_FRONTEND=noninteractive; " +
            "apt-get update -qq </dev/null; apt-get install -qq -y --no-install-recommends git </dev/null; " +
            'pip install --quiet uv==0.13.10 </dev/null; uv pip install --system --torch-backend=cpu "quivers[layers]==0.100.0" </dev/null; ' +
            "exec python -I -' <<'QVR_CHECK'",
        runner.trimEnd(), "QVR_CHECK",
    ].join("\n").split("\n").map(line => (github ? "          " : "        ") + line).join("\n");
    return (github ? `name: Quivers publication checks
on: workflow_dispatch
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
      - name: Prepare Quivers records
        run: |
` : `when:
  - event: manual
engine: microvm
image: nixos
virtualisation:
  docker: true
steps:
  - name: Prepare Quivers records
    command: |
`) + command + "\n";
}

export function releaseRequest(did, fields) {
    const { action, name, version, git, commit, subdir, documentation } = fields;
    repository(git);
    const named = action === "package" ? packageName(name) : action === "workspace" && NAME.test(name);
    if (!named || !VERSION.test(version))
        throw new Error("Use lowercase names, as in workspace/package, and a version such as 0.1.0.");
    if (!/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(commit)) throw new Error("Enter the full source commit.");
    if (subdir && !subdir.split("/").every(part => /^[\w.-]+$/.test(part) && part !== "." && part !== ".."))
        throw new Error("Enter a relative directory within the repository.");
    if (documentation && !publicURL(documentation)) throw new Error("Enter a public HTTPS documentation link.");
    return { action, did, name, version, git, commit, subdir, documentation,
        ...(action === "workspace" ? { exact: fields.exact } : { republish: fields.republish }) };
}

export async function decodeResult(text) {
    if (!text || text.length > 12_000_000) throw new Error("Select a check result up to 12 MB.");
    const chunks = [...text.matchAll(/QVR-PLAN-(\d+) ([a-zA-Z0-9+/=]+)/g)];
    if (!chunks.length || chunks.some((m, i) => Number(m[1]) !== i) || !text.includes("QVR-END"))
        throw new Error("Copy one complete result from QVR-PLAN-0 through QVR-END.");
    const packed = Uint8Array.from(atob(chunks.map(m => m[2]).join("")), c => c.charCodeAt(0));
    const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
    let total = 0;
    const parts = [];
    for await (const part of stream) {
        total += part.length;
        if (total > 16_000_000) throw new Error("This plan is too large.");
        parts.push(part);
    }
    return JSON.parse(await new Blob(parts).text());
}

const canonical = value => JSON.stringify(value, (_, v) => v && typeof v === "object" && !Array.isArray(v) ?
    Object.fromEntries(Object.keys(v).sort().map(key => [key, v[key]])) : v);

export async function checkedRecords(result, request, client, signal) {
    const { did, action, name, version, git, commit } = request;
    const { records } = result;
    const invalid = () => { throw new Error("The result does not match the requested publication. Run the checks again."); };
    if (!identity(did) || canonical(request) !== canonical(result.request) || !Array.isArray(records)) invalid();
    if (["derive", "verify", "show"].includes(action)) {
        if (records.length || !result.report) invalid();
        return [];
    }
    if (["mapping", "endorse", "attest"].includes(action)) {
        const type = { mapping: DERIVATION, endorse: ENDORSEMENT, attest: ATTESTATION }[action];
        if (records.length !== 1) invalid();
        const [[collection, key, value]] = records;
        if (collection !== type || !TID.test(key) || value.$type !== type) invalid();
        const plan = newRecord(did, type, value, key);
        const candidate = { ...plan, cid: "draft" };
        if (type === DERIVATION) {
            const [claim] = parseClaims(did, [candidate]);
            if (!claim || !claim.targets.every(t => t.did === did) ||
                ["sources", "targets", "fileSources"].some(k =>
                    canonical(value[k] ?? []) !== canonical(request.draft[k] ?? []))) invalid();
        } else {
            const parsed = parseEvidence(did, [candidate]);
            if (value.subject?.uri !== request.subject || value.subject.cid !== request.cid) invalid();
            if (type === ENDORSEMENT && (!parsed.endorsements.length || (value.note ?? "") !== request.note)) invalid();
            if (type === ATTESTATION && (!parsed.attestations.length || value.verdict !== request.verdict ||
                !value.checks?.includes("content") || (value.reason ?? "") !== request.reason ||
                canonical([...(value.standsFor ?? [])].sort()) !== canonical([...request.parties].sort()))) invalid();
        }
        return [plan];
    }
    if (!["package", "workspace"].includes(action) || !records.length || records.length > 2) invalid();
    const workspace = action === "workspace";
    const type = workspace ? WORKSPACE : PACKAGE;
    const release = workspace ? WORKSPACE_RELEASE : RELEASE;
    const [collection, key, value] = records.at(-1);
    // A package's records carry its own name under a key with its workspace's.
    const { key: base, member } = workspace ? { key: name, member: name } : packageName(name) ?? invalid();
    const uri = "at://" + did + "/" + type + "/" + base;
    if (collection !== release || key !== base + ":" + version || value.$type !== release || value.name !== member ||
        value.version !== version || value.commit !== commit || (value.subdir ?? "") !== request.subdir ||
        repository(value.git).base !== repository(git).base || value[action]?.uri !== uri ||
        (request.documentation && value.documentation !== request.documentation)) invalid();
    const plans = [];
    let parent = await readRecord(client, uri, signal);
    if (records.length === 2) {
        const [c, k, v] = records[0];
        if (type !== c || k !== base || v.$type !== type || v.name !== member || v.source !== value.git ||
            v.registry !== ANCHOR || value[action].cid !== "(dry run)") invalid();
        if (!parent) {
            const create = newRecord(did, type, v, base);
            plans.push(create);
            parent = { ...create, cid: "(dry run)" };
        } else {
            if (parent.value.name !== member || parent.value.source !== v.source) invalid();
            value[action].cid = parent.cid;
        }
    }
    if (!parent || value[action].cid !== parent.cid || parent.value.name !== member) invalid();
    const plan = newRecord(did, release, value, key);
    const read = workspace ? workspacePublications : publications;
    const items = read(did, [parent], [{ ...plan, cid: "draft" }], []);
    if (!items[0]?.versions.length || (!workspace && (items[0].versions[0].pins.length !== (value.modules ?? []).length ||
        items[0].versions[0].dependencies.length !== (value.dependencies ?? []).length))) invalid();
    if (await readRecord(client, plan.uri, signal)) throw new Error("This version already exists. Choose a new version.");
    return [...plans, plan];
}
