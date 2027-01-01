import { el, packageLabel } from "./dom.js";
import { standingLabel } from "./official.js";
import { PAGE_SIZE, latestRelease, profileFields } from "./discovery.js";
import { MAX_PROFILE_LINKS } from "./profile.js";

export function empty(message) {
    return el("p", message, "qv-empty");
}

export function pageSlice(items, requestedPage) {
    const total = Math.max(1, Math.ceil(items.length / PAGE_SIZE));
    const page = Math.min(requestedPage, total);
    const start = (page - 1) * PAGE_SIZE;
    return { items: items.slice(start, start + PAGE_SIZE), count: items.length, page, total };
}

export function pagination({ count, page, total }, move) {
    if (total < 2) return null;
    const row = el("nav", null, "qv-pagination");
    row.setAttribute("aria-label", "Result pages");
    const previous = el("button", "Previous");
    const next = el("button", "Next");
    previous.disabled = page === 1;
    next.disabled = page === total;
    previous.onclick = () => move(page - 1);
    next.onclick = () => move(page + 1);
    row.append(previous, el("span", `Page ${page} of ${total} · ${count} results`), next);
    return row;
}

export function packageGroupRows(groups, options) {
    const listing = el("div", null, "qv-catalog-groups");
    for (const group of groups) {
        const section = el("section");
        const head = el("header", null, "qv-catalog-group");
        const title = el("h2");
        const workspace = group.workspace && options.workspace(group.workspace);
        if (!group.workspace) title.append((group.official ? "Official" : "Community") + " standalone packages");
        else title.append(workspace ? options.openWorkspace(workspace, workspace.versions[0]) : group.name);
        head.append(title);
        if (workspace?.displayName && workspace.displayName !== group.name) head.append(el("code", group.name));
        if (group.workspace) head.append(options.publisherLink(group.did));
        section.append(head, packageRows(group.items, { ...options, publisher: !group.workspace }));
        listing.append(section);
    }
    return listing;
}

export function packageRows(items, { nodes, summary, publisherLink, open, versionState, publisher = true }) {
    const table = el("ul", null, "qv-catalog");
    for (const item of items) {
        const newest = latestRelease(item);
        const row = el("li", null, "qv-publication");
        const main = el("div", null, "qv-list-main");
        const title = item.versions ? open(item) : el("strong");
        title.replaceChildren(packageLabel(item.name));
        title.className = "qv-package-link";
        const heading = el("div", null, "qv-list-heading");
        heading.append(title);
        if (publisher) {
            const by = publisherLink(item.did);
            by.classList.add("qv-by");
            heading.append(by);
        }
        main.append(heading);
        const description = newest ? summary(item, newest) : item.metadata?.description;
        if (description) main.append(el("p", description));
        const metrics = el("div", null, "qv-list-meta");
        const count = nodes.get(item.uri)?.incoming.length ?? 0;
        const version = newest?.version ?? (item.versions ? "All yanked" : versionState(item));
        metrics.append(el("span", version, "qv-version"),
            el("span", standingLabel(item.status), item.status ? "qv-granted" : ""),
            el("span", "Used by " + count, "qv-used-by"));
        row.append(main, metrics);
        table.append(row);
    }
    return table;
}

export function publisherRows(items, { publisherLink, publisherAvatar }) {
    const table = el("ul", null, "qv-catalog");
    for (const { did, packages, workspaces = [] } of items) {
        const row = el("li", null, "qv-publisher-row");
        const counts = [];
        if (packages.length) counts.push(packages.length + (packages.length === 1 ? " package" : " packages"));
        if (workspaces.length) counts.push(workspaces.length + (workspaces.length === 1 ? " workspace" : " workspaces"));
        const name = el("div", null, "qv-publisher-name");
        name.append(publisherAvatar(did), publisherLink(did));
        row.append(name, el("span", counts.join(", ")));
        table.append(row);
    }
    return table;
}

function linkEditor(links) {
    const fieldset = el("fieldset", null, "qv-profile-link-fields");
    const rows = el("div");
    const add = el("button", "Add a link");
    add.type = "button";
    const fields = new Map();
    function append({ index, label = "", url = "" } = {}) {
        const row = el("div", null, "qv-profile-link-row");
        const inputs = {};
        for (const [key, title, value, type, maximum] of [
            ["url", "HTTPS URL", url, "url", 2048],
            ["label", "Link label (optional)", label, "text", 256],
        ]) {
            const group = el("label", title);
            const field = el("input");
            field.type = type;
            field.value = value;
            field.maxLength = maximum;
            group.append(field);
            row.append(group);
            inputs[key] = field;
        }
        const remove = el("button", "Remove link");
        remove.type = "button";
        remove.onclick = () => {
            const next = row.nextElementSibling ?? row.previousElementSibling;
            row.remove();
            fields.delete(row);
            add.disabled = false;
            (next?.querySelector("input") ?? add).focus();
        };
        row.append(remove);
        rows.append(row);
        fields.set(row, { ...inputs, index });
        add.disabled = fields.size >= MAX_PROFILE_LINKS;
        return inputs.url;
    }
    for (const link of links) append(link);
    add.onclick = () => append().focus();
    fieldset.append(el("legend", "Profile links"), rows, add);
    const values = () => Array.from(fields.values(), ({ index, label, url }) =>
        ({ index, label: label.value, url: url.value }));
    return { fieldset, values };
}

export function editProfile(container, record, save, cancel, authorize) {
    const current = profileFields(record);
    const form = el("form", null, "qv-edit-profile");
    const fields = {};
    for (const [key, label, type, maximum] of [
        ["displayName", "Display name", "text", 64],
        ["description", "Publisher description", "textarea", 256],
        ["website", "HTTPS website", "url", 2048],
    ]) {
        const group = el("label", label);
        const input = el(type === "textarea" ? "textarea" : "input");
        if (type !== "textarea") input.type = type;
        else input.rows = 3;
        input.value = current[key];
        input.maxLength = maximum;
        input.name = key;
        group.append(input);
        form.append(group);
        if (key === "description") {
            const hint = el("p", "Shown on your Quivers publisher profile.", "qv-field-hint");
            hint.id = "qv-publisher-description-hint";
            input.setAttribute("aria-describedby", hint.id);
            form.append(hint);
        }
        fields[key] = input;
    }
    const links = linkEditor(current.links);
    form.append(links.fieldset);
    const actions = el("div", null, "qv-form-actions");
    const submit = el("button", "Save profile");
    const back = el("button", "Cancel");
    back.type = "button";
    back.onclick = cancel;
    const reconnect = el("button", "Sign in again");
    reconnect.type = "button";
    reconnect.hidden = true;
    reconnect.onclick = authorize;
    actions.append(submit, back, reconnect);
    const status = el("p", "");
    status.setAttribute("role", "status");
    form.append(actions, status);
    form.onsubmit = async event => {
        event.preventDefault();
        submit.disabled = true;
        status.textContent = "Saving profile…";
        const values = Object.fromEntries(Object.entries(fields).map(([key, field]) => [key, field.value]));
        values.links = links.values();
        try { await save(values); }
        catch (error) {
            status.textContent = error.message;
            reconnect.hidden = !error.message.includes("Sign in again") && !error.message.includes("permission");
        }
        finally { submit.disabled = false; }
    };
    container.replaceChildren(form);
    fields.displayName.focus();
}
