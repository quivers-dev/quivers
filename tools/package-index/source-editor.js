import { strToU8, zipSync } from "fflate";
import { stringify } from "smol-toml";
import assets from "./build/publication.json" with { type: "json" };
import { NAME, VERSION, identity, packageName } from "./catalog.js";
import { el } from "./dom.js";
import { button, disclosure, download, editor, field, group, hint, link, values } from "./editor.js";
import { checkWorkflow, checkedRecords, decodeResult, releaseRequest, repository, requestFile } from "./checks.js";

const fence = String.fromCharCode(96).repeat(3);
const starter = fence + "qvr\nexport define value() : Real !{} =\n    return 0.0\n" + fence;
const example = name => fence + "qvr\nimport " + name + " as P\n" + fence + "\n\n" +
    fence + "qvr example\nexpect P.value() == 0 exactly\n" + fence + "\n";
const pretty = value => JSON.stringify(value, null, 2);
const lines = value => value.split("\n").map(s => s.trim()).filter(Boolean);

// A dependency line names a package as qvr.toml does, with its version.
function dependency(line) {
    const [, publisher, reference, version] = /^(?:@([^/@\s]+)\/)?([^@\s]+)@([\d.]+)$/.exec(line) ?? [];
    const named = packageName(reference);
    if (!named || !VERSION.test(version)) throw new Error("Use one [@publisher/][workspace/]package@version per line.");
    const text = (publisher ? "@" + publisher + "/" : "") + named.name;
    return [named.member, text === named.member ? version : { version, package: text }];
}

export function filesFor(fields) {
    const { name, version, description, holder, layout, root, readme, changes, worked, dependencies } = fields;
    const { github, path } = repository(fields.git);
    if (!NAME.test(name) || !VERSION.test(version) || !description.trim() || !holder.trim())
        throw new Error("Enter a package identifier, version, short description and copyright holder.");
    if (layout !== "standalone" && !NAME.test(fields.workspace))
        throw new Error("Enter the workspace's name as a lowercase identifier.");
    const dir = layout === "standalone" ? "" : "packages/" + name + "/";
    const manifest = { package: { name, version, description, modules: [name], examples: ["start"],
        source: "src", quivers: ">=0.100" } };
    for (const line of lines(dependencies)) {
        const [member, requirement] = dependency(line);
        manifest.dependencies ??= Object.create(null);
        manifest.dependencies[member] = requirement;
    }
    const license = assets.license.replace(/^Copyright .+$/m, () => "Copyright (c) " + new Date().getFullYear() + " " + holder);
    const files = {
        [dir + "qvr.toml"]: stringify(manifest),
        [dir + "src/" + name + ".qvr.md"]: "# " + name + "\n\n" + root + "\n",
        [dir + "src/" + name + "/examples/start.qvr.md"]: "# First example\n\n" + (worked || example(name)),
        [dir + "README.md"]: "# " + name + "\n\n" + (readme || description) + "\n",
        [dir + "CHANGELOG.md"]: "# Changelog\n\n## " + version + "\n\n" + changes + "\n",
        [dir + "LICENSE"]: license,
    };
    if (layout !== "member") {
        files[".gitignore"] = ".qvr/\n.venv/\n";
        files[path] = checkWorkflow(github, assets.runner);
    }
    if (layout === "workspace") {
        files["qvr-workspace.toml"] = stringify({ workspace: { name: fields.workspace, members: ["packages/" + name] } });
        files["README.md"] = "# " + fields.workspace + "\n\n[" + name + "](packages/" + name + "/README.md) · " + description + "\n";
        files["CHANGELOG.md"] = "# Changelog\n\n## 0.1.0\n\nAdded " + name + " " + version + ".\n";
        files.LICENSE = license;
        files["examples/client/qvr.toml"] = stringify({ package: { name: "client", version: "0.1.0", modules: ["client"], source: "src" },
            dependencies: { [name]: { path: "../../packages/" + name } } });
        files["examples/client/src/client.qvr.md"] = "# Using " + name + "\n\n" + example(name);
    }
    return files;
}

export function scaffold(host, context) {
    const form = el("form", null, "qv-publication-form");
    const files = el("div");
    host.append(el("h2", "Create a package"), form, files);
    const layout = field(form, "layout", "Layout", { choices: [["standalone", "Standalone package"],
        ["member", "Member of an existing workspace"], ["workspace", "New workspace with one member"]], value: "standalone" });
    const workspace = field(form, "workspace", "Workspace name", { optional: true, placeholder: "timeseries" });
    layout.onchange = () => {
        workspace.parentElement.hidden = layout.value === "standalone";
        workspace.required = !workspace.parentElement.hidden;
    };
    layout.onchange();
    field(form, "git", "GitHub or Tangled repository", { type: "url", placeholder: "https://tangled.org/account.example/project" });
    field(form, "name", "Package name", { placeholder: "smoothing" });
    field(form, "version", "Version", { value: "0.1.0" });
    field(form, "description", "Short description");
    field(form, "holder", "MIT copyright holder", { value: context.publisherName(context.did).replace(/^@/, "") });
    field(form, "dependencies", "Dependencies", { optional: true, lines: 2, placeholder: "timeseries/observation@0.1.0" });
    field(form, "root", "Literate module", { lines: 6, value: starter });
    field(form, "worked", "Worked example", { optional: true, lines: 4, placeholder: "Leave blank to test the starter module’s value()." });
    field(form, "readme", "README", { optional: true, lines: 3, placeholder: "Defaults to the short description." });
    field(form, "changes", "Changelog entry", { lines: 2, value: "Initial release." });
    const generate = el("button", "Preview files");
    generate.type = "submit";
    form.append(generate);
    form.oninput = () => files.replaceChildren();
    form.onsubmit = event => {
        event.preventDefault();
        try {
            const data = values(form);
            const result = filesFor(data);
            const archive = zipSync(Object.fromEntries(Object.entries(result).map(([file, body]) => [file, strToU8(body)])));
            const subdir = data.layout === "standalone" ? "" : "packages/" + data.name;
            files.replaceChildren(el("h3", "Repository files"),
                ...Object.entries(result).map(([file, text]) => disclosure(file, text)),
                hint("Extract the ZIP and commit the files to your repository. " +
                    (data.layout === "member" ? "Add " + subdir + " to qvr-workspace.toml. " : "") +
                    "Use the commit ID to check and publish this version."),
                group(download("Download ZIP", data.name + ".zip", archive), link("Open repository", repository(data.git).base),
                    button("Prepare release", () => context.open("package", "", { git: data.git,
                        name: (subdir ? data.workspace + "/" : "") + data.name, version: data.version, subdir }))));
            files.scrollIntoView({ block: "nearest" });
        } catch (error) { files.replaceChildren(hint(error.message)); }
    };
}

function mappingEditor(fields, draft) {
    const input = field(fields, "draft", "Derivation draft", { lines: 9, value: draft.draft ?? "", help: "Use the result of a derivation check or a qvr provenance derive draft." });
    const selections = el("div");
    const file = field(fields, "file", "Load draft JSON", { type: "file", optional: true });
    file.onchange = async () => { if (file.files[0]) { input.value = await file.files[0].text(); update(); } };
    const update = () => {
        selections.replaceChildren();
        try {
            if (!input.value) return;
            const record = JSON.parse(input.value);
            const unpaired = side => (record.unaccounted?.[side] ?? []).flatMap(({ release, paths }) => paths.map(path => ({ release, path })));
            const sources = unpaired("sources"), targets = unpaired("targets");
            selections.append(hint(record.pairs.length + " recorded pairs · " + sources.length + " unresolved sources · " +
                targets.length + " unresolved targets"));
            const targetChoices = targets.map((item,i) => [String(i), item.path]);
            for (const [i, source] of sources.entries()) {
                const card = el("article");
                card.append(el("h3", source.path));
                const relation = field(card, "relation" + i, "Disposition", { choices: [["adapted", "Adapted"], ["dropped", "Dropped"]] });
                const target = field(card, "target" + i, "Target export", { choices: targetChoices });
                const level = field(card, "change" + i, "Change", { choices: ["patch", "minor", "major"].map(s => [s,s]) });
                const reason = field(card, "reason" + i, "Reason");
                const replaced = field(card, "replaced" + i, "Superseded by", { choices: targetChoices, multiple: true, optional: true });
                relation.onchange = () => {
                    const drop = relation.value === "dropped";
                    for (const node of [target, level, reason, replaced]) {
                        node.disabled = node.parentElement.hidden = [reason, replaced].includes(node) !== drop;
                    }
                };
                relation.value = draft[relation.name] ?? "";
                relation.onchange();
                selections.append(card);
            }
            const origins = [["new","New export"], ...(record.fileSources ?? []).map((f,i) => [String(i), f.path])];
            for (const [i, target] of targets.entries())
                field(selections, "origin" + i, target.path, { choices: [["paired", "Mapped above"], ...origins], value: "paired" });
            for (const [i, source] of record.sources.entries())
                field(selections, "complete" + i, "Claim complete coverage of " + source.name, { type: "checkbox", value: record.complete?.includes(i) });
            const note = field(selections, "comment", "Claim note", { optional: true, lines: 2, value: record.note ?? "" });
            selections.append(button("Apply decisions to draft", () => {
                try {
                    const data = values(fields.form);
                    const next = structuredClone(record);
                    const mapped = new Set();
                    for (const [i, source] of sources.entries()) {
                        if (data["relation" + i] === "dropped" && data["reason" + i].trim()) {
                            const supersededBy = data["replaced" + i].map(k => targets[k]);
                            (next.dropped ??= []).push({ symbol: source, reason: data["reason" + i], supersededBy });
                        } else if (data["relation" + i] === "adapted" && targets[data["target" + i]] && data["change" + i]) {
                            mapped.add(data["target" + i]);
                            next.pairs.push({ source, target: targets[data["target" + i]], relation: "adapted", change: data["change" + i] });
                        } else throw new Error("Complete the decision for " + source.path + ".");
                    }
                    for (const [i, target] of targets.entries()) {
                        const origin = data["origin" + i];
                        if (mapped.has(String(i))) continue;
                        if (origin === "paired") throw new Error("Map " + target.path + " or choose its origin.");
                        if (origin !== "new") (next.fromFiles ??= []).push({ file: Number(origin), target });
                    }
                    next.complete = record.sources.flatMap((_, i) => data["complete" + i] ? [i] : []);
                    next.note = note.value;
                    delete next.unaccounted;
                    input.value = pretty(next);
                    update();
                } catch (error) { status.textContent = error.message; }
            }));
        } catch { selections.append(hint("Enter a valid derivation draft.")); }
    };
    const status = hint("");
    status.setAttribute("role", "status");
    fields.append(selections, status);
    input.onchange = update;
    update();
}

export function workflowFiles(container, repo, request) {
    const { github, base, path } = repository(repo);
    const yaml = checkWorkflow(github, assets.runner);
    const json = pretty(request);
    const provider = github ? "GitHub Actions" : "Tangled Pipelines";
    container.replaceChildren(el("h3", "Run checks in " + provider),
        hint("Install the workflow once on the default branch" + (github ? "." : " and enable a Spindle with Docker support.") +
            " Commit the request file to the same repository. Both files are public."),
        disclosure(path, yaml), download("Download workflow", "quivers-publication.yml", yaml),
        disclosure(requestFile, json), download("Download request", "publication.json", json),
        hint("Start the workflow manually. Copy the completed check output from QVR-PLAN-0 through QVR-END. Only use results from a run you trust."),
        link("Open " + provider, base + (github ? "/actions" : "/pipelines")));
}

export function sourceEditor(host, context, action, subject, { label, claimChoices, options, releases, find, draft }) {
    const { did, client, signal, packages, workspaces, provenance } = context;
    const versions = releases(packages);
    const item = find(subject);
    const previous = item?.commit ? item : item?.versions?.[0];
    const publication = provenance().view.record(subject)?.item;
    const isRelease = action === "package" || action === "workspaceRelease";
    const ws = action === "workspaceRelease";
    const defaults = publication?.metadata?.source || previous?.git || [...packages.values(), ...workspaces.values()].find(p => p.did === did)?.versions[0].git;
    const job = el("section", null, "qv-source-check");
    const report = el("section");
    const { fields, submit, message, form } = editor(host, context, label, async data => {
        const request = build(data);
        const result = await decodeResult(data.output);
        const plans = await checkedRecords(result, request, client, signal);
        if (!plans.length) {
            report.replaceChildren(el("h3", "Source check result"), disclosure("View report", result.report),
                download("Download report", action === "show" && data.format === "prov-json" ? "provenance.prov.json" : "report.json", pretty(result.report)));
            if (action === "derive") {
                const draft = pretty(result.report.draft);
                report.append(group(button("Edit mapping", () => context.open("mapping", "", { draft, git: data.git })),
                    download("Download draft", "derivation.json", draft)));
            }
            report.querySelector("details").open = true;
            report.scrollIntoView({ block: "nearest" });
            return;
        }
        return plans;
    });
    field(fields, "git", isRelease ? "Source repository" : "Repository running the checks", {
        type: "url", value: draft.git ?? defaults, placeholder: "https://github.com/owner/repository" });
    if (isRelease) {
        field(fields, "name", ws ? "Workspace name" : "Package name", {
            value: publication?.name ?? previous?.name, placeholder: ws ? "timeseries" : "timeseries/observation" });
        field(fields, "version", "New version", { value: previous ? "" : "0.1.0" });
        field(fields, "commit", "Full source commit", { placeholder: "Commit ID from the published branch" });
        field(fields, "subdir", "Source directory", { optional: true, value: previous?.subdir, placeholder: "Repository root" });
        field(fields, "documentation", "Version documentation URL", { type: "url", optional: true });
        if (ws) {
            fields.append(hint("Publish member packages in dependency order before checking the workspace."));
            field(fields, "exact", "Require member records at this exact commit", { type: "checkbox" });
        } else field(fields, "republish", "Republish an identical version from", {
            optional: true, choices: [["", "New release"], ...options(versions.filter(v => !v.uri.startsWith("at://" + did + "/")))] });
    } else {
        if (action === "derive") {
            field(fields, "sources", "Source releases", { choices: options(versions), multiple: true, optional: true });
            field(fields, "files", "Source files", { optional: true, lines: 2, placeholder: "One HTTPS-repository@commit:path per line" });
            field(fields, "targets", "Your target releases", { choices: options(versions.filter(v =>
                v.uri.startsWith("at://" + did + "/"))), multiple: true });
        } else if (action === "mapping") mappingEditor(fields, draft);
        else if (action === "show") {
            field(fields, "subject", "Package version", { choices: options(versions), value: subject });
            field(fields, "format", "Export format", { choices: [["json","JSON"],["prov-json","PROV-JSON"]], value: "json" });
        } else {
            const intent = ["endorse", "attest"].includes(draft.intent) ? draft.intent : "verify";
            const hidden = field(fields, "intent", "Check", { choices: [[intent, intent]], value: intent });
            hidden.parentElement.hidden = true;
            const picker = field(fields, "subject", "Claim or release", { value: subject, choices: [
                ...claimChoices, ...(intent === "verify" ? options(versions) : [])] });
            if (intent !== "verify") {
                picker.parentElement.hidden = true;
                fields.append(hint(intent === "attest" ? "Attestation with source checks" : "Endorsement with source checks"));
                const claim = provenance().results.get(subject)?.claim;
                if (!claim) throw new Error("The claim is unavailable. Refresh choices after discovery finishes.");
                fields.append(disclosure("Review claim before " + (intent === "endorse" ? "endorsement" : "attestation"), claim));
                if (intent === "endorse") field(fields, "note", "Endorsement note", { lines: 2, optional: true });
                else {
                    field(fields, "verdict", "Verdict", { choices: [["attests","Attest"],["disputes","Dispute"]] });
                    field(fields, "parties", "Attest for", { choices: claim.parties.map(did => [did,context.publisherName(did)]), multiple: true, optional: true });
                    field(fields, "reason", "Reason", { lines: 2, optional: true });
                }
            }
        }
        if (action !== "derive") field(fields, "trust", "Trusted index DIDs", { optional: true, lines: 2,
            placeholder: "One per line. Defaults to quivers.dev." });
    }

    function build(data) {
        if (isRelease) return releaseRequest(did, { ...data, action: ws ? "workspace" : "package" });
        const request = { did, action: data.intent || action };
        if (action === "derive") {
            const files = lines(data.files);
            if (!files.length && !data.sources.length) throw new Error("Choose a source release or file.");
            return { ...request, files, sources: data.sources, targets: data.targets };
        }
        request.trust = lines(data.trust).map(index => {
            if (!identity(index)) throw new Error("Use one trusted index DID per line.");
            return "at://" + index;
        });
        if (action === "mapping") {
            const draft = JSON.parse(data.draft);
            if (draft.unaccounted) throw new Error("Apply your decisions to the draft before preparing the request.");
            return { ...request, draft };
        }
        request.subject = data.subject;
        if (action === "show") request.format = data.format;
        if (data.intent === "endorse" || data.intent === "attest") {
            request.cid = provenance().results.get(data.subject).claim.cid;
            if (data.intent === "endorse") request.note = data.note.trim();
            else Object.assign(request, { verdict: data.verdict, reason: data.reason.trim(),
                parties: data.verdict === "attests" ? data.parties : [] });
        }
        return request;
    }
    const prepare = button("Prepare check files", () => {
        try {
            if (![...fields.elements].filter(n => n !== output).every(n => n.reportValidity())) return;
            const data = values(form);
            workflowFiles(job, data.git, build(data));
            message.textContent = "";
            try { context.saveDraft(data); } catch { message.textContent = "Save a copy before leaving this page."; }
        } catch (error) { message.textContent = error.message; }
    });
    fields.append(prepare, job);
    const output = field(fields, "output", "Result from your workflow", { lines: 4, placeholder: "QVR-PLAN-0 …" });
    const upload = field(fields, "log", "Or load the job log", { type: "file", optional: true });
    upload.onchange = async () => { if (upload.files[0]) output.value = await upload.files[0].text(); };
    fields.addEventListener("input", event => {
        if (event.target !== output && event.target !== upload) job.replaceChildren();
        report.replaceChildren();
    });
    if (["show","derive","verify"].includes(action) && (!draft.intent || draft.intent === "verify")) submit.textContent = "Read check result";
    host.append(report);
}
