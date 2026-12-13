import { METADATA, packageMetadataURI, packageTopicURI, reference, wikidataEntityURI } from "./catalog.js";
import { el } from "./dom.js";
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
        const wikiID = /^https:\/\/(?:www\.)?wikidata\.org\/(?:wiki|entity)\/(Q[1-9]\d{0,19})$/.exec(address)?.[1];
        const target = wikidataEntityURI(wikiID ?? address) || packageTopicURI(address);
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

export async function saveMetadata(session, packageURI, { description, tags }, existing, signal) {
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
    if (byteCount.encode(description).length > MAX_BYTES || controls.test(description))
        throw new Error("Enter a single line of up to 640 UTF-8 bytes.");

    const value = { ...existing?.value, $type: METADATA, package: packageURI, description: description.trim() };
    if (tags !== undefined) value.tags = normalizedTags(tags, existing?.value.tags);
    return putEditableRecord(session, {
        repo: pack.did, collection: METADATA, rkey: pack.name, uri, existing, value, label: "package metadata",
    }, signal);
}

export function packageMetadataEditor(item, version, { account, registry, signal, saved }) {
    const element = el("div", null, "qv-description");
    const summary = el("p", "", "qv-package-summary");
    const edit = el("button", null, "qv-edit-description");
    edit.hidden = true;
    edit.title = "Edit description and tags";
    edit.setAttribute("aria-label", edit.title);
    edit.setAttribute("aria-expanded", "false");
    const svgNS = "http://www.w3.org/2000/svg";
    const icon = document.createElementNS(svgNS, "svg");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("viewBox", "0 0 24 24");
    const pencil = document.createElementNS(svgNS, "path");
    pencil.setAttribute("d", "M4 20l4-1L20 7l-3-3L5 16l-1 4zM14.5 6.5l3 3");
    icon.append(pencil);
    edit.append(icon);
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
    const help = el("p", "Leave blank to use the README summary in the package list.", "qv-field-hint");
    help.id = "qv-description-help";
    const count = el("span", "", "qv-field-hint");
    count.id = "qv-description-count";
    input.setAttribute("aria-describedby", help.id + " " + count.id);
    const controlsRow = el("div", null, "qv-form-actions");
    const save = el("button", "Save changes");
    save.type = "submit";
    const cancel = el("button", "Cancel");
    cancel.type = edit.type = "button";
    const reload = el("button", "Reload metadata");
    reload.type = "button";
    reload.hidden = true;
    controlsRow.append(save, cancel, reload);
    const tags = tagFields(signal);
    const guidance = el("div", null, "qv-description-guidance");
    guidance.append(help, count);
    form.append(label, input, guidance, tags.fieldset, controlsRow);
    element.append(summary, form, status);

    let existing, attempt = 0, submitting = false;
    function validate() {
        const length = byteCount.encode(input.value).length;
        count.textContent = length + " / " + MAX_BYTES + " bytes";
        const invalid = length > MAX_BYTES || controls.test(input.value);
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
        input.disabled = true;
        validate();
        tags.fieldset.disabled = true;
        status.textContent = "Reading package metadata…";
        try {
            const record = await registry.packageMetadata(item.uri, signal);
            if (signal.aborted || ticket !== attempt) return;
            existing = record;
            input.value = typeof record?.value.description === "string" ? record.value.description : "";
            tags.load(record?.value.tags);
            tags.fieldset.disabled = false;
            input.disabled = false;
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
        edit.disabled = cancel.disabled = input.disabled = tags.fieldset.disabled = true;
        validate();
        status.textContent = "Saving changes…";
        try {
            const record = await saveMetadata(account.session(), item.uri,
                { description: input.value, tags: tags.edited() }, existing, signal);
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
            edit.disabled = cancel.disabled = input.disabled = tags.fieldset.disabled = false;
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
