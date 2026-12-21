import { EXAMPLE, EXAMPLE_LIMIT, METADATA, packageMetadataURI, packageTopicURI, publicURL, reference, wikidataEntityURI } from "./catalog.js";
import { editButton, el } from "./dom.js";
import { exampleFields } from "./example-fields.js";
import { putEditableRecord, recordWriteCollections } from "./record-edit.js";
import { tagFields } from "./tag-fields.js";

const MAX_BYTES = 640;
const byteCount = new TextEncoder();
const controls = /[\p{Cc}\p{Zl}\p{Zp}]/u;

function normalizedTags(fields, past) {
    if (fields.length > 12) throw new Error("A package can have up to 12 tags.");
    const rows = [], seen = new Set();
    for (const { label, uri, index } of fields) {
        const name = label.trim(), address = uri.trim();
        if (!name && !address) continue;
        if (!name || byteCount.encode(label).length > 128 || controls.test(label))
            throw new Error("Enter a tag label of up to 128 UTF-8 bytes.");
        const target = wikidataEntityURI(address) || packageTopicURI(address);
        if (address && !target)
            throw new Error("Enter a Wikidata QID, HTTPS concept link, or DID-based AT URI.");
        const key = target ? "uri:" + target : "label:" + name.toLowerCase();
        if (seen.has(key)) throw new Error("Remove the duplicate tag for " + name + ".");
        seen.add(key);
        const tag = { ...past?.[index], label: name };
        if (target) tag.uri = target;
        else delete tag.uri;
        rows.push(tag);
    }
    return rows;
}

function normalizedExamples(names) {
    if (names.length > EXAMPLE_LIMIT) throw new Error("A package can list up to " + EXAMPLE_LIMIT + " examples.");
    for (const name of names)
        if (typeof name !== "string" || !EXAMPLE.test(name)) throw new Error("Enter example names as identifiers.");
    if (new Set(names).size !== names.length) throw new Error("Remove the duplicate example.");
    return [...names];
}

// A field left undefined keeps the record's value; the record's other
// fields, including ones this editor does not know, are kept as they are.
export async function saveMetadata(session, packageURI, { description, tags, examples, source }, existing, signal) {
    const pack = reference(packageURI);
    const uri = packageMetadataURI(packageURI);
    if (!pack || session?.sub !== pack.did)
        throw new Error("Sign in as this publisher to edit package metadata.");
    const token = await session.getTokenInfo().catch(() => null);
    if (!token) throw new Error("The account session expired. Sign in again to save package metadata.");
    if (!recordWriteCollections(token.scope).has(METADATA))
        throw new Error("Grant Quivers permission to edit package metadata.");
    if (existing !== null && (existing?.uri !== uri || !existing.cid || existing.value?.$type !== METADATA ||
        existing.value.package !== packageURI))
        throw new Error("Reload the current metadata before saving.");
    if (description !== undefined && (byteCount.encode(description).length > MAX_BYTES || controls.test(description)))
        throw new Error("Enter a single line of up to 640 UTF-8 bytes.");

    const value = { ...existing?.value, $type: METADATA, package: packageURI };
    if (description !== undefined) value.description = description.trim();
    if (source !== undefined) {
        const address = source.trim();
        const url = publicURL(address);
        if (address && (!url || url.search || url.hash || byteCount.encode(address).length > 2048))
            throw new Error("Enter the public HTTPS repository URL without a query or fragment.");
        if (address) value.source = address;
        else delete value.source;
    }
    if (tags !== undefined) value.tags = normalizedTags(tags, existing?.value.tags);
    if (examples?.length) value.examples = normalizedExamples(examples);
    else if (examples) delete value.examples;
    return putEditableRecord(session, {
        repo: pack.did, collection: METADATA, rkey: pack.name, uri, existing, value, label: "package metadata",
    }, signal);
}

export function packageMetadataEditor(item, version, { account, registry, release, signal, saved }) {
    const element = el("div", null, "qv-description");
    const summary = el("p", "", "qv-package-summary");
    const edit = editButton("Edit description, tags, and examples");
    edit.hidden = true;
    const status = el("p", "", "qv-field-hint");
    status.setAttribute("role", "status");
    const form = el("form", null, "qv-description-form");
    form.hidden = true;
    form.id = "qv-package-metadata-form";
    edit.setAttribute("aria-controls", form.id);
    const input = el("textarea");
    input.rows = 3;
    input.id = "qv-package-description";
    const label = el("label", "Short description");
    label.htmlFor = input.id;
    const help = el("p", "", "qv-field-hint");
    help.id = "qv-description-help";
    const count = el("span", "", "qv-field-hint");
    count.id = "qv-description-count";
    input.setAttribute("aria-describedby", help.id + " " + count.id);
    const controlsRow = el("div", null, "qv-form-actions");
    const save = el("button", "Save changes");
    save.type = "submit";
    const cancel = el("button", "Cancel");
    cancel.type = "button";
    const reload = el("button", "Reload metadata");
    reload.type = "button";
    reload.hidden = true;
    controlsRow.append(save, cancel, reload);
    const tags = tagFields(signal);
    const examples = exampleFields();
    const guidance = el("div", null, "qv-description-guidance");
    guidance.append(help, count);
    const repository = el("label", "Current source repository");
    const source = el("input");
    source.type = "url";
    source.placeholder = "https://github.com/owner/repository";
    repository.append(source, el("small", "Leave blank to use the original repository. Released versions keep their source commits.", "qv-field-hint"));
    form.append(label, input, guidance, repository, tags.fieldset, examples.fieldset, controlsRow);
    element.append(summary, form, status);
    const shown = item.name + " " + version;
    const fieldsets = [tags.fieldset, examples.fieldset];

    // A description the release's qvr.toml sets is shown, not edited.
    let existing, attempt = 0, submitting = false, fixed = false;
    function validate() {
        const length = byteCount.encode(input.value).length;
        count.textContent = length + " / " + MAX_BYTES + " bytes";
        count.hidden = fixed;
        const invalid = !fixed && (length > MAX_BYTES || controls.test(input.value));
        input.setAttribute("aria-invalid", String(invalid));
        save.disabled = invalid || existing === undefined || submitting;
        return !invalid;
    }
    function close() {
        ++attempt;
        form.hidden = true;
        edit.setAttribute("aria-expanded", "false");
        status.textContent = "";
    }
    async function open() {
        if (!account.editableDescription(item.did)) {
            account.authorizeDescription(item, version);
            return;
        }
        const ticket = ++attempt;
        existing = undefined;
        edit.setAttribute("aria-expanded", "true");
        form.hidden = false;
        reload.hidden = true;
        source.disabled = input.disabled = true;
        validate();
        for (const fieldset of fieldsets) fieldset.disabled = true;
        status.textContent = "Reading package metadata…";
        try {
            // The release's own files decide what the record cannot: read
            // them beside the record, and edit without them if they fail.
            const [record, docs] = await Promise.all([registry.packageMetadata(item.uri, signal),
                release().catch(() => null)]);
            const files = docs && !docs.catalog.examples ? await docs.examples().catch(() => null) : null;
            if (signal.aborted || ticket !== attempt) return;
            existing = record;
            const manifest = docs?.catalog;
            fixed = Boolean(manifest?.description);
            input.readOnly = fixed;
            input.value = fixed ? manifest.description :
                typeof record?.value.description === "string" ? record.value.description : "";
            help.textContent = fixed ? "Set by package.description in the qvr.toml of " + shown + ". Change it there." :
                "Leave blank to use the README summary in the package list.";
            source.value = record?.value.source ?? "";
            tags.load(record?.value.tags);
            examples.load({
                names: (Array.isArray(record?.value.examples) ? record.value.examples : [])
                    .filter(name => typeof name === "string" && EXAMPLE.test(name)),
                manifest: manifest?.examples ?? null, readable: Boolean(docs), files, version, release: shown,
                check: async name => {
                    try {
                        await docs.example(name);
                        return true;
                    } catch (error) {
                        if (error.status === 404) return false;
                        throw error;
                    }
                },
            });
            for (const fieldset of fieldsets) fieldset.disabled = false;
            source.disabled = input.disabled = false;
            validate();
            input.focus({ preventScroll: true });
            status.textContent = "";
        } catch {
            if (signal.aborted || ticket !== attempt) return;
            status.textContent = "Could not read package metadata. Try reloading it.";
            reload.hidden = false;
        }
    }
    edit.onclick = () => { if (form.hidden) void open(); else close(); };
    reload.onclick = open;
    cancel.onclick = () => { close(); edit.focus({ preventScroll: true }); };
    input.oninput = validate;
    form.onsubmit = async event => {
        event.preventDefault();
        if (!validate() || save.disabled) return;
        submitting = true;
        edit.disabled = cancel.disabled = source.disabled = input.disabled = true;
        for (const fieldset of fieldsets) fieldset.disabled = true;
        validate();
        status.textContent = "Saving changes…";
        try {
            const record = await saveMetadata(account.session(), item.uri, {
                description: fixed ? undefined : input.value, tags: tags.edited(), examples: examples.edited(),
                source: source.value === (existing?.value.source ?? "") ? undefined : source.value,
            }, existing, signal);
            if (signal.aborted) return;
            saved(record);
            close();
            edit.disabled = false;
            edit.focus({ preventScroll: true });
            status.textContent = "Package metadata saved.";
        } catch (error) {
            if (signal.aborted) return;
            status.textContent = error.message || "Could not save package metadata.";
            if (error.cause === "InvalidSwap") {
                existing = undefined;
                reload.hidden = false;
            }
        } finally {
            submitting = false;
            edit.disabled = cancel.disabled = source.disabled = input.disabled = false;
            for (const fieldset of fieldsets) fieldset.disabled = false;
            validate();
        }
    };
    return {
        element,
        edit,
        open,
        paint(description) {
            const owner = account.session()?.sub === item.did;
            edit.hidden = !owner;
            summary.textContent = description;
            summary.hidden = !description;
            element.hidden = !owner && !description;
            if (!owner && !form.hidden) close();
        },
    };
}
