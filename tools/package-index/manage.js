import { ATTESTATION, DERIVATION, ENDORSEMENT, ENTRY, INDEX, METADATA, PACKAGE, PROFILE, RELEASE, REQUEST,
    REVOCATION, SUCCESSION, WORKSPACE, WORKSPACE_DERIVATION, WORKSPACE_ENTRY, WORKSPACE_METADATA, WORKSPACE_RELEASE,
    WORKSPACE_REQUEST, YANK, reference, workspaceReference } from "./catalog.js";
import { el, facts, iconAction } from "./dom.js";
import { editCollections } from "./record-edit.js";
import { button, describe, disclosure, download, editor, field, group, hint, link, restore, values } from "./editor.js";
import { availability, evidenceRecord, grantKind, grantRecord, moveRecord, pendingRequest, readRecord, recordParts, revocable,
    workspaceClaim, workspaceMetadata } from "./publishing.js";
import { sourceEditor, scaffold } from "./source-editor.js";

const sections = [
    ["Publications", [["home", "My publications"], ["create", "Create a package"], ["package", "Publish a package version"],
        ["workspaceRelease", "Publish a workspace release"], ["workspace", "Edit workspace metadata"],
        ["release", "Yank or restore a version"], ["request", "Request an official name"]]],
    ["Provenance", [["inbox", "Review inbox"], ["move", "Move a package or workspace"], ["retire", "Plan repository retirement"],
        ["derive", "Derive, split or merge packages"], ["mapping", "Edit a derivation draft"],
        ["members", "Split, gather or merge workspaces"], ["endorse", "Endorse a claim"],
        ["revoke", "Revoke a record"], ["verify", "Check sources"], ["show", "Export provenance"]]],
    ["Registry", [["attest", "Attest or dispute"], ["grant", "Manage a name grant"]]],
    ["Records", [["records", "My records"]]],
];

const names = new Map(sections.flatMap(([, entries]) => entries));
const recordActions = {
    [PACKAGE]: "package", [RELEASE]: "package", [WORKSPACE]: "workspace", [WORKSPACE_RELEASE]: "workspaceRelease",
    [WORKSPACE_METADATA]: "workspace", [YANK]: "release", [REQUEST]: "request", [ENTRY]: "grant",
    [WORKSPACE_REQUEST]: "request", [WORKSPACE_ENTRY]: "grant",
    [SUCCESSION]: "move", [DERIVATION]: "mapping", [WORKSPACE_DERIVATION]: "members",
    [ENDORSEMENT]: "endorse", [ATTESTATION]: "attest",
};

async function loadOwner(context) {
    const { client, did, update, signal } = context;
    await Promise.all([
        client.publisher(did).then(items => items.forEach(item => update({ kind: "package", item }))),
        client.workspaces(did).then(items => items.forEach(item => update({ kind: "workspace", item }))),
        client.provenance(did).then(records => update({ kind: "provenance", did, records })),
    ].map(p => p.catch(() => { if (!signal.aborted) context.partial = true; })));
}

export async function manage(container, context) {
    const { client, did, signal, query, publisherName, packages, workspaces, provenance } = context;
    const key = "qv-publication-draft:" + did;
    const select = el("select");
    select.setAttribute("aria-label", "Publishing action");
    for (const [name, choices] of sections) {
        const group = el("optgroup");
        group.label = name;
        for (const [value, title] of choices) group.append(new Option(title, value));
        select.append(group);
    }
    const stage = el("div", null, "qv-stage");
    const loading = hint("Reading records…");
    const banner = el("p", "", "qv-field-hint");
    banner.setAttribute("role", "status");
    const actionButton = (icon, label, click) => iconAction(button("", click), icon, label);
    let subject, generation = 0, prior;
    const draftValues = () => stage.querySelector("form") ? values(stage.querySelector("form")) : {};
    function saveDraft(data) {
        sessionStorage.setItem(key, JSON.stringify({ action: select.value, subject, data }));
    }
    function clearDraft() {
        try { sessionStorage.removeItem(key); } catch { /* A private window may disable storage. */ }
    }
    const packTitle = pack => pack.name + " · " + publisherName(pack.did);
    const title = uri => describe(uri, publisherName);
    const claimTitle = claim => {
        const first = claim.predecessor ?? claim.sources[0];
        const last = claim.successor ?? claim.target ?? claim.targets[0];
        return (first?.name ?? "File") + " → " + last.name + " · " + publisherName(claim.author) + " · " + claim.createdAt.slice(0, 10);
    };
    const owned = set => [...set.values()].filter(item => item.did === did);
    const jump = (action, uri, label, data) => button(label ?? names.get(action), () => open(action, uri, data));
    const releases = set => [...set.values()].flatMap(item => item.versions);
    const find = uri => packages.get(uri) ?? workspaces.get(uri) ?? provenance().view.record(uri)?.release;
    const options = rows => rows.map(row => [row.uri, title(row.uri)]);
    const row = (name, subtitle, ...actions) => {
        const item = el("article");
        item.append(el("h3", name), hint(subtitle), group(...actions));
        return item;
    };
    const profileEdit = () => iconAction(link("", context.publisherRoute(did) + "&edit=profile"), "pencil", "Edit profile");
    const metadataEdit = (href, name) => iconAction(link("", href + "&edit=metadata"), "pencil", "Edit metadata for " + name);
    const shortcuts = el("div", null, "qv-publish-buttons qv-publish-shortcuts");
    shortcuts.append(
        actionButton("packagePlus", "Create a package", () => open("create")),
        actionButton("upload", "Publish version", () => open("package")),
        actionButton("inbox", "Review inbox", () => open("inbox")),
        profileEdit(),
    );
    function home(host) {
        for (const [heading, items, workspace] of [["Packages", owned(packages), false], ["Workspaces", owned(workspaces), true]]) {
            host.append(el("h2", heading));
            if (!items.length) host.append(hint("No publications found."));
            for (const item of items) {
                const latest = item.versions[0];
                const href = workspace ? context.workspaceRoute(item.uri) : context.route(item.uri);
                const card = el("article", null, "qv-owned");
                const title = el("h3");
                title.append(link(item.displayName || item.name, href), " ", el("code", latest.version));
                const action = (icon, label, page, target) =>
                    iconAction(jump(page, target), icon, label + " for " + item.name);
                const actions = group(
                    workspace ? action("pencil", "Edit metadata", "workspace", item.uri) : metadataEdit(href, item.name),
                    action("plus", "New release", workspace ? "workspaceRelease" : "package", latest.uri),
                    action("move", "Record move", "move", item.uri),
                );
                if (workspace) actions.append(action("members", "Member history", "members", latest.uri));
                if (grantKind(item.uri)) actions.append(action("tag", "Request official name", "request", item.uri));
                if (!workspace) actions.append(action("eye", "Manage availability", "release", latest.uri),
                    action("download", "Export history", "show", latest.uri),
                    action("archive", "Plan retirement", "retire", latest.uri));
                actions.setAttribute("role", "group");
                actions.setAttribute("aria-label", "Actions for " + item.name);
                const summary = el("div");
                summary.append(title, hint(item.description || item.metadata?.description || latest.git));
                card.append(summary, actions);
                host.append(card);
            }
        }
    }
    function inbox(host, ctx) {
        const requests = el("div");
        const scan = button("Find name requests", async () => {
            scan.disabled = true;
            requests.replaceChildren();
            const status = hint("Checking requests addressed to your index…");
            requests.append(status);
            let count = 0, failed = 0;
            try {
                await Promise.all([[REQUEST, "package"], [WORKSPACE_REQUEST, "workspace"]].map(([type, kind]) =>
                client.discover(client.relay(type), new Set(), async owner => {
                    if (ctx.signal.aborted) return;
                    try {
                        const records = (await client.list(owner, type)).filter(r => r.value?.index === did);
                        if (!records.length) return;
                        const items = await (kind === "workspace" ? client.workspaces(owner) : client.publisher(owner));
                        for (const record of records) {
                            const item = await pendingRequest(did, owner, record, items, client, ctx.signal);
                            if (!item || ctx.signal.aborted) continue;
                            ctx.update({ kind, item });
                            count++;
                            requests.append(row(packTitle(item), record.value.createdAt,
                                link("Inspect " + kind, (kind === "workspace" ? context.workspaceRoute : context.route)(item.uri)), jump("grant", item.uri, "Review grant")));
                        }
                    } catch { failed++; }
                })));
                status.textContent = count + " pending" + (failed ? " · Some repositories did not respond." : "");
            } catch { status.textContent = "Could not finish checking requests. Try again."; }
            finally { scan.disabled = false; }
        });
        host.append(el("h2", "Requests for your index"), scan, requests);
        const items = [...provenance().results.values()];
        host.append(el("h2", "Claims about your releases"));
        let count = 0;
        for (const result of items) {
            const { claim, support } = result;
            if (!claim.parties.includes(did) || result.revocation) continue;
            const endorsed = support.some(s => s.party === did && s.endorsements.length);
            count++;
            host.append(row(claimTitle(claim), result.state + (endorsed ? " · endorsed by you" : ""),
                jump("endorse", claim.uri, "Review claim"), jump("verify", claim.uri, "Check sources")));
        }
        if (!count) host.append(hint("No claims found for this account. Refresh choices after discovery finishes."));
        host.append(el("h2", "Your claims"));
        for (const { claim, state } of items.filter(r => r.claim.author === did))
            host.append(row(claimTitle(claim), state, jump("verify", claim.uri), jump("revoke", claim.uri, "Review revocation")));
    }

    async function records(host, chosen) {
        const picker = field(host, "collection", "Record collection", {
            choices: editCollections.map(type => [type, type.slice(12)]), value: chosen || PROFILE });
        const list = el("div");
        host.append(list);
        picker.onchange = () => open("records", picker.value);
        const type = picker.value;
        const rows = await client.list(did, type);
        if (!rows.length) list.append(hint("No records found."));
        for (const record of rows) {
            if (record.value?.$type !== type || !record.uri?.startsWith("at://" + did + "/" + type + "/")) continue;
            const { value, uri } = record;
            const card = row(recordParts(uri).rkey, value.createdAt ?? record.cid);
            const actions = card.querySelector(".qv-form-actions");
            if (type === PROFILE) actions.append(profileEdit());
            if (type === METADATA || type === PACKAGE)
                actions.append(metadataEdit(context.route(value.package ?? uri), recordParts(uri).rkey));
            if (type === REVOCATION) card.append(hint("A revocation is permanent. Reissue the original claim or evidence as a new record."));
            if (revocable.includes(type)) {
                actions.append(jump("revoke", uri, "Revoke"));
                card.append(hint("To correct this statement, revoke it and publish a replacement. Existing references retain the original record."));
            }
            const action = recordActions[type];
            if (action) {
                const target = value.subject?.uri ?? value.workspace?.uri ?? value.workspace ?? value.version?.uri ??
                    value.package?.uri ?? value.package ?? value.successor?.uri ?? value.target?.uri ?? uri;
                const data = { note: value.note, reason: value.reason, parties: value.standsFor, verdict: value.verdict,
                    before: value.predecessor?.uri, status: value.status, index: value.index,
                    kind: value.kind, sources: value.sources?.map(s => s.uri), added: value.new?.map(s => s.uri),
                    witnesses: value.witnesses?.map(s => s.uri) };
                if (type === DERIVATION) data.draft = JSON.stringify(value, null, 2);
                actions.append(jump(action, [RELEASE, WORKSPACE_RELEASE].includes(type) ? uri : target,
                    revocable.includes(type) ? "Draft replacement" : names.get(action),
                    Object.fromEntries(Object.entries(data).filter(([,v]) => v !== undefined))));
            }
            card.append(disclosure("Record details", record), download("Download JSON", "record.json", JSON.stringify(record, null, 2)));
            list.append(card);
        }
    }

    async function render(host, action, subject, ctx, draft) {
        const label = names.get(action);
        if (action === "home") return home(host);
        if (action === "records") return records(host, subject);
        if (action === "inbox") return inbox(host, ctx);
        if (action === "retire") {
            const { retirement } = await import("./retirement.js");
            return retirement(host, ctx, { subject, draft, options, releases, find });
        }
        if (action === "create") return scaffold(host, ctx);
        const mine = owned(packages), spaces = owned(workspaces);
        const myVersions = mine.flatMap(item => item.versions);
        const mySpaces = spaces.flatMap(item => item.versions);
        const state = provenance();
        const claims = [...state.results.values()].map(({ claim }) => claim);
        const claimChoices = claims.map(claim => [claim.uri, claimTitle(claim) + " · " + recordParts(claim.uri).rkey]);
        const note = fields => field(fields, "note", "Note", { optional: true, lines: 2 });
        const form = prepare => editor(host, ctx, label, prepare).fields;
        const choice = (fields, id, title, choices, value = subject, more = {}) =>
            field(fields, id, title, { choices, value, ...more });
        if (action === "workspace") {
            const uri = draft.workspace || subject || spaces[0]?.uri;
            if (!uri) return host.append(hint("Publish a workspace release first."));
            const ref = workspaceReference(uri);
            if (ref?.did !== did) throw new Error("Select your own workspace.");
            const existing = await client.record(did, WORKSPACE_METADATA, ref.name, ctx.signal);
            const fields = form(data => workspaceMetadata(did, uri, data, existing));
            choice(fields, "workspace", "Workspace", options(spaces), uri).onchange = e => open(action, e.target.value);
            field(fields, "displayName", "Display name", { value: existing?.value.displayName, optional: true });
            field(fields, "description", "Short description", { value: existing?.value.description, optional: true });
        } else if (action === "release") {
            const fields = form(data => availability(did, find(data.version), data.change === "yank", client, ctx.signal));
            const select = choice(fields, "version", "Version", myVersions.map(r => [r.uri, title(r.uri) +
                (r.yanked ? " · withdrawn" : "")]));
            const change = choice(fields, "change", "Availability", [["yank", "Withdraw from new installs"],
                ["restore", "Restore to new installs"]], "");
            select.onchange = () => { change.value = find(select.value)?.yanked ? "restore" : "yank"; };
            select.onchange();
            fields.append(hint("Existing lockfiles and version documentation keep working."));
        } else if (action === "request" || action === "grant") {
            const fields = form(data => grantRecord(did, find(data.pack), data, client, ctx.signal));
            choice(fields, "pack", "Standalone package or workspace", (action === "grant" ?
                [...workspaces.values(), ...packages.values()] : [...spaces, ...mine]).filter(p => grantKind(p.uri))
                .map(p => [p.uri, packTitle(p) + (workspaceReference(p.uri) ? " · workspace" : "")]));
            fields.append(hint("A workspace's grant makes each package its releases list official."));
            if (action === "request") field(fields, "index", "Index DID", { value: INDEX });
            else {
                fields.append(hint("This grant applies only to the index operated by " + publisherName(did) + "."));
                choice(fields, "status", "Status", ["active", "deprecated", "transferred"].map(s => [s,s]), "active");
            }
        } else if (action === "move") {
            const fields = form(data => moveRecord(did, find(data.before), find(data.after), data.note, provenance()));
            const choices = items => items.map(p => [p.uri, packTitle(p) + (workspaceReference(p.uri) ? " · workspace" : "")]);
            const after = choice(fields, "after", "Successor", choices([...mine, ...spaces]));
            const before = choice(fields, "before", "Predecessor", [], "");
            const carried = el("div");
            fields.append(carried);
            before.onchange = () => {
                const prior = find(before.value), current = find(after.value);
                carried.replaceChildren(...(prior?.versions ?? []).map(v => hint(v.version +
                    (current.versions.some(r => r.version === v.version) ? " · compare as republished" : " · carry from predecessor"))));
            };
            after.onchange = () => {
                const current = find(after.value);
                // A package keeps its own name when it moves to another workspace.
                const own = uri => reference(uri)?.member ?? workspaceReference(uri)?.name;
                const set = workspaceReference(after.value) ? workspaces : packages;
                const matches = [...set.values()].filter(p => current && own(p.uri) === own(current.uri) && p.uri !== current.uri);
                before.replaceChildren(new Option("Choose…", ""), ...choices(matches).map(([v,t]) => new Option(t,v)));
                before.value = draft.before || (matches.length === 1 ? matches[0].uri : "");
                before.onchange();
            };
            if (draft.after) after.value = draft.after;
            after.onchange();
            note(fields);
        } else if (action === "members") {
            const fields = form(data => workspaceClaim(did, {
                kind: data.kind, target: find(data.target), sources: data.sources.map(find),
                witnesses: data.witnesses.map(uri => state.results.get(uri)?.claim), added: data.added.map(find), note: data.note,
            }, provenance()));
            const kinds = [["gathered", "Gather packages"], ["factored", "Split a workspace"], ["merged", "Merge workspaces"]];
            const kind = choice(fields, "kind", "Relationship", kinds, draft.kind || "gathered");
            const target = choice(fields, "target", "Target workspace release", options(mySpaces));
            const sources = choice(fields, "sources", "Sources", [], [], { multiple: true });
            choice(fields, "witnesses", "Supporting moves and derivations", claimChoices.filter(([uri]) =>
                state.results.get(uri).state === "established" && state.results.get(uri).claim.kind !== "workspace"),
                [], { multiple: true, optional: true });
            const added = choice(fields, "added", "New members", [], [], { multiple: true, optional: true });
            kind.onchange = () => sources.replaceChildren(...options(releases(kind.value === "gathered" ? packages : workspaces))
                .map(([uri,t]) => new Option(t,uri)));
            target.onchange = () => added.replaceChildren(...(find(target.value)?.members ?? []).map(m =>
                new Option(title(m.release.uri),m.release.uri)));
            if (draft.target) target.value = draft.target;
            kind.onchange();
            target.onchange();
            note(fields);
        } else if (action === "revoke") {
            const fields = form(async data => {
                const record = await readRecord(client, data.subject, ctx.signal);
                if (!record) throw new Error("Record unavailable.");
                return evidenceRecord(did, REVOCATION, record, data, provenance());
            });
            const input = field(fields, "subject", "Your claim, endorsement or attestation URI", { value: subject });
            const details = el("div");
            fields.append(details);
            input.onchange = async () => {
                details.replaceChildren();
                try {
                    const row = await readRecord(client, input.value, ctx.signal);
                    if (row && input.value === row.uri) details.append(disclosure("Original statement", row.value));
                } catch (error) { details.append(hint(error.message)); }
            };
            if (subject) void input.onchange();
            field(fields, "reason", "Reason for revocation", { lines: 3 });
            fields.append(hint("A revocation is public and permanent. It withdraws this statement without erasing its history."));
        } else if (action === "endorse" || action === "attest") {
            const type = action === "endorse" ? ENDORSEMENT : ATTESTATION;
            const fields = form(data => {
                const result = state.results.get(data.subject);
                if (!result) throw new Error("Choose a claim.");
                return evidenceRecord(did, type, result.claim, data, provenance());
            });
            const picker = choice(fields, "subject", "Claim", claimChoices.filter(([uri]) =>
                type === ATTESTATION || state.results.get(uri).claim.parties.includes(did)));
            const details = el("div");
            fields.append(details);
            if (type === ENDORSEMENT) note(fields);
            else {
                choice(fields, "verdict", "Verdict", [["attests","Attest"],["disputes","Dispute"]], "attests");
                field(fields, "reason", "Reason", { optional: true, lines: 2 });
            }
            const check = button("Check source before " + (type === ENDORSEMENT ? "endorsing" : "attesting"), () =>
                open("verify", picker.value, { ...values(fields.form), intent: action }));
            fields.append(check);
            picker.onchange = () => {
                details.replaceChildren();
                const result = state.results.get(picker.value);
                check.disabled = !result;
                if (!result) return;
                details.append(facts([["State", result.state], ["Claimed by", publisherName(result.claim.author)],
                    ["Note", result.claim.note]]), disclosure("Claim and evidence", result));
                if (type === ATTESTATION) choice(details, "parties", "Attest on behalf of",
                    result.claim.parties.map(p => [p, publisherName(p)]), [], { multiple: true, optional: true });
            };
            if (draft.subject) picker.value = draft.subject;
            picker.onchange();
            fields.append(hint("Review changes checks public records only. A content verification requires a successful source check."));
        } else return sourceEditor(host, ctx, action, subject, { label, claimChoices, options, releases, find, draft });
    }

    async function open(action = "home", target = "", draft = {}) {
        if (!names.has(action)) action = "home";
        const ticket = ++generation;
        if (ticket > 1 && container.getBoundingClientRect().top < 0)
            container.scrollIntoView({ block: "start" });
        prior?.abort();
        prior = new AbortController();
        const current = AbortSignal.any([signal, prior.signal]);
        subject = target || "";
        select.value = action;
        shortcuts.hidden = action !== "home";
        banner.textContent = context.partial ? "Some repositories did not respond. Reload to retry." : "";
        const host = el("div");
        stage.replaceChildren(host);
        try {
            await render(host, action, subject, { ...context, signal: current, saveDraft, clearDraft, open }, draft);
            if (ticket !== generation || current.aborted) return;
            const form = host.querySelector("form");
            if (form) {
                restore(form, draft);
                if (form.elements.namedItem("layout")) form.elements.namedItem("layout").onchange();
                const save = button("Save draft in this tab", () => {
                    try { saveDraft(values(form)); banner.textContent = "Draft saved in this tab for this account."; }
                    catch { banner.textContent = "Draft storage unavailable. Download a copy before leaving."; }
                });
                form.append(group(save, button("Download draft", () => {
                    download("Draft", "quivers-draft.json", JSON.stringify({ action, subject, did, data: values(form) }, null, 2)).click();
                })));
            }
        } catch (error) { if (!current.aborted) banner.textContent = error.message; }
    }
    const resume = () => {
        try {
            const draft = JSON.parse(sessionStorage.getItem(key));
            if (draft) return open(draft.action, draft.subject, draft.data);
        } catch { /* No draft available. */ }
        banner.textContent = "No draft saved in this tab.";
    };
    const upload = el("input");
    upload.type = "file";
    upload.accept = ".json";
    upload.hidden = true;
    upload.onchange = async () => {
        try {
            const loaded = JSON.parse(await upload.files[0].text());
            if (!names.has(loaded.action) || !loaded.data || typeof loaded.data !== "object" ||
                loaded.did !== did || typeof loaded.subject !== "string") throw new Error();
            await open(loaded.action, loaded.subject, loaded.data);
        } catch { banner.textContent = "Select a downloaded draft belonging to this account."; }
        upload.value = "";
    };
    const utilities = [
        ["refresh", "Refresh choices", () => open(select.value, subject, draftValues())],
        ["resume", "Resume draft", resume],
        ["import", "Import draft", () => upload.click()],
    ];
    const icons = el("div", null, "qv-publish-buttons qv-publish-utilities");
    const overflow = el("details", null, "qv-publish-overflow");
    const trigger = iconAction(el("summary"), "more", "More publishing actions");
    const menu = el("div", null, "qv-publish-menu");
    for (const [icon, label, run] of utilities) {
        icons.append(actionButton(icon, label, run));
        menu.append(button(label, () => {
            overflow.open = false;
            trigger.focus();
            run();
        }));
    }
    overflow.append(trigger, menu);
    overflow.addEventListener("keydown", event => {
        if (event.key !== "Escape" || !overflow.open) return;
        event.preventDefault();
        overflow.open = false;
        trigger.focus();
    }, { signal });
    overflow.addEventListener("focusout", event => {
        if (event.relatedTarget && !overflow.contains(event.relatedTarget)) overflow.open = false;
    }, { signal });
    document.addEventListener("pointerdown", event => {
        if (!overflow.contains(event.target)) overflow.open = false;
    }, { signal });
    const bar = el("div", null, "qv-publish-toolbar");
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Publishing controls");
    bar.append(select, icons, shortcuts, overflow, upload);
    container.append(bar, banner, loading, stage);
    select.onchange = () => open(select.value);
    select.disabled = true;
    await loadOwner(context);
    if (signal.aborted) return;
    loading.remove();
    select.disabled = false;
    if (context.resume) return resume();
    await open(query.get("action") || "home", query.get("subject"));
}
