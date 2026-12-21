import { DERIVATION, SUCCESSION, releaseReference } from "./catalog.js";
import { decodeResult } from "./checks.js";
import { el, facts } from "./dom.js";
import { button, disclosure, download, editor, field, hint, link, values } from "./editor.js";
import { pinnedRecords, readRecord } from "./publishing.js";
import { derivationField, mirrorRequest, packageChanges, retirementPlan } from "./retirement-plan.js";
import { workflowFiles } from "./source-editor.js";

const heading = claim => claim.type === SUCCESSION ? "Publisher transfer" : claim.type === DERIVATION ?
    "Package derivation" : "Workspace · " + claim.kind;

function show(host, plan, context) {
    const { publisherName, open, did } = context;
    const { statuses, mirrors, claims, ci, retry } = plan.review;
    host.replaceChildren(el("h2", "Retirement preview"));
    host.append(hint("Review only. No status or mirror will be published. Existing lockfiles keep the original Git URL."));
    if (ci) host.append(disclosure("Approved qvr ci plan and evidence policies", ci));
    host.append(el("h3", "Provenance"));
    if (!claims.length) host.append(hint("No publisher or workspace change selected."));
    for (const claim of claims) {
        const card = el("article");
        const sources = claim.sources.map(row => row.uri);
        const targets = claim.targets.map(row => row.uri);
        const short = uris => uris.map(uri => uri.split("/").at(-1)).join(", ");
        card.append(el("h4", heading(claim)), facts([["Status", claim.review], ["Author", publisherName(claim.author)],
            ["From", short(sources)], ["To", short(targets)]]), disclosure("References and evidence", claim));
        if (claim.matches.length) {
            for (const row of claim.matches) card.append(button("Inspect " + row.state + " claim", () => open("verify", row.uri)));
        } else if (claim.author === did) {
            const edit = claim.type === SUCCESSION ? () => open("move", claim.successor.uri, { before: claim.predecessor.uri }) :
                claim.type === DERIVATION ? () => open("derive", "", { sources, targets }) :
                () => open("members", targets[0], { sources, kind: claim.kind, witnesses: claim.witnesses.map(r => r.uri) });
            card.append(button("Prepare claim", edit));
        }
        host.append(card);
    }
    host.append(el("h3", "Historical sources"));
    for (const row of statuses) {
        const ref = releaseReference(row.release.uri);
        const card = el("article");
        card.append(el("h4", ref.name + " " + ref.version), facts([["Publisher", publisherName(ref.did)],
            ["Original URL", row.original], ["Directory", row.subdir || "Repository root"], ["Commit", row.commit],
            ["Status", row.status], ["Checked", row.checkedAt], ["Destination", row.destination], ["Note", row.note]]));
        if (ref.did === did) card.append(link("Edit catalog source", context.route(ref.publication) + "&edit=metadata"));
        host.append(card);
    }
    host.append(el("h3", "Pending endorsements"));
    const pending = mirrors.filter(row => row.sourcePublisher !== did);
    for (const row of pending)
        host.append(hint(row.release.uri + " · Mirror authorization needed from " + publisherName(row.sourcePublisher)));
    for (const claim of claims.filter(c => c.review !== "Established relationship" && c.parties.length))
        host.append(hint(heading(claim) + " · Review evidence for " + claim.parties.map(publisherName).join(", ")));
    if (!pending.length && !claims.some(c => c.review !== "Established relationship" && c.parties.length))
        host.append(hint("None requested."));
    host.append(el("h3", "Mirror checks"));
    for (const mirror of mirrors) host.append(facts([["Release", mirror.release.uri], ["Alternate", mirror.alternate],
        ["Build", mirror.verification], ["Checked", mirror.checkedAt], ["Authority", mirror.authorization]]));
    if (!mirrors.length) host.append(hint("No alternate proposed."));
    host.append(el("h3", "Verified mirrors"), hint("None activated. Only a publisher-authorized mirror with matching source pins can be used for fetching."),
        hint(retry), facts([["Preview SHA-256", plan.sha256]]), disclosure("Complete preview", plan),
        download("Download preview", "retirement-preview.json", JSON.stringify(plan, null, 2)));
    host.tabIndex = -1;
    host.focus();
}

export function retirement(host, context, { subject, draft, options, releases, find }) {
    const { packages, workspaces, provenance, did, client, signal } = context;
    const preview = el("section", null, "qv-review");
    const { form, fields, message, submit } = editor(host, context, "Plan repository retirement", async data => {
        const result = data.output ? await decodeResult(data.output) : undefined;
        const plan = await retirementPlan({ did, data, result, sources: data.sources.map(find), targets: data.targets.map(find),
            prior: data.prior.map(find), next: data.next.map(find), publications: packages, results: provenance().results });
        for (const [uri, cid] of pinnedRecords(plan.review)) {
            if ((await readRecord(client, uri, signal))?.cid !== cid)
                throw new Error("A record changed. Refresh before reviewing " + uri);
        }
        if (signal.aborted || JSON.stringify(values(form)) !== JSON.stringify(data)) return;
        context.saveDraft({ ...data, approved: plan.sha256 });
        show(preview, plan, context);
    });
    host.append(preview);
    fields.append(hint("Select releases that share a source status and destination. Review each group separately. A failed lookup leaves the status unverified."));
    const list = (name, label, rows, optional = true, value = []) => field(fields, name, label,
        { choices: options(rows), multiple: true, optional, value });
    const sources = list("sources", "Historical package versions", releases(packages), false, draft.sources ?? (subject ? [subject] : []));
    const pins = el("div");
    fields.append(pins);
    const targets = list("targets", "Target package versions", releases(packages), true, draft.targets);
    const derivations = el("div");
    fields.append(derivations);
    const choices = new Map();
    const selectedURIs = control => Array.from(control.selectedOptions, option => option.value);
    const selected = () => selectedURIs(sources).map(find);
    function updateDerivations() {
        derivations.replaceChildren();
        const historical = selected();
        if (!historical.length) return;
        try {
            const { derivations: groups, suggestedSources } = packageChanges(historical, selectedURIs(targets).map(find));
            for (const [author, releases] of groups) {
                const name = derivationField(author);
                const defaults = suggestedSources.map(row => row.uri);
                const input = field(derivations, name, "Derivation sources for " + context.publisherName(author), {
                    choices: options(historical), multiple: true, value: choices.get(name) ?? draft[name] ?? defaults,
                    help: "Targets " + releases.map(row => row.name + " " + row.version).join(", "),
                });
                input.onchange = () => choices.set(name, selectedURIs(input));
            }
        } catch (error) {
            derivations.append(hint(error.message));
        }
    }
    sources.onchange = () => {
        pins.replaceChildren(...selected().map(row =>
            facts([["Original URL", row.git], ["Commit", row.commit], ["Directory", row.subdir || "Repository root"]])));
        updateDerivations();
    };
    targets.onchange = updateDerivations;
    sources.onchange();
    list("prior", "Original workspace releases", releases(workspaces));
    list("next", "Target workspace releases", releases(workspaces));
    fields.append(el("h3", "Source status"));
    field(fields, "status", "Status", { value: "unverified", choices: [["unverified", "Unverified"],
        ["archived", "Archived"], ["moved", "Moved or redirected"], ["unavailable", "Confirmed unavailable"], ["deleted", "Confirmed deleted"]] });
    field(fields, "checkedAt", "Checked at (UTC)", { value: new Date().toISOString() });
    field(fields, "confirm", "As the source publisher, I confirm this status.", { type: "checkbox" });
    field(fields, "destination", "Current destination", { type: "url", optional: true });
    field(fields, "checked", "I checked the destination.", { type: "checkbox" });
    field(fields, "note", "Evidence or explanation", { optional: true, lines: 2 });
    fields.append(el("h3", "Optional mirror"));
    field(fields, "alternate", "Alternate GitHub or Tangled repository", { type: "url", optional: true,
        help: "A transfer or split never authorizes a mirror. Run a separate check for the original commit, directory and pins." });
    field(fields, "git", "Repository running the checks", { type: "url", optional: true });
    const job = el("section");
    fields.append(button("Prepare mirror checks", () => {
        try {
            const data = values(form);
            if (!data.sources.length) throw new Error("Select the historical versions to check.");
            workflowFiles(job, data.git || data.alternate, mirrorRequest(did, selected(), data.alternate));
            context.saveDraft(data);
            message.textContent = "";
        } catch (error) { message.textContent = error.message; }
    }), job);
    field(fields, "output", "Result from your trusted workflow", { optional: true, lines: 3 });
    const details = el("details");
    fields.append(details);
    details.append(el("summary", "Attach a qvr ci plan or retry a preview"));
    const file = field(details, "planFile", "Load original plan JSON", { type: "file", optional: true });
    const ci = field(details, "ci", "Plan JSON", { optional: true, lines: 4 });
    file.onchange = async () => { if (file.files[0]) ci.value = await file.files[0].text(); };
    field(details, "sha", "SHA-256 from qvr ci plan", { optional: true });
    field(fields, "approved", "Previous preview SHA-256", { optional: true,
        help: "On retry, check the same releases and evidence against the saved preview. Clear this field to start another review." });
    details.open = Boolean(draft.approved || draft.ci);
    fields.oninput = event => {
        preview.replaceChildren();
        if (["sources", "alternate", "git"].includes(event.target.name)) job.replaceChildren();
    };
    submit.textContent = "Preview retirement";
}
