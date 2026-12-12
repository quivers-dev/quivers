import { el } from "./dom.js";
import { PAGE_SIZE, latestRelease, profileFields } from "./discovery.js";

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

export function packageRows(items, { nodes, summary, publisherLink, open, versionState }) {
    const table = el("ul", null, "qv-catalog");
    for (const item of items) {
        const newest = latestRelease(item);
        const row = el("li", null, "qv-publication");
        const main = el("div", null, "qv-list-main");
        const title = item.versions ? open(item) : el("strong", item.name);
        title.className = "qv-package-link";
        const by = publisherLink(item.did);
        by.classList.add("qv-by");
        const heading = el("div", null, "qv-list-heading");
        heading.append(title, by);
        main.append(heading);
        const description = item.metadata?.description || (newest && summary(newest));
        if (description) main.append(el("p", description));
        const metrics = el("div", null, "qv-list-meta");
        const count = nodes.get(item.uri)?.incoming.length ?? 0;
        const version = newest?.version ?? (item.versions ? "All yanked" : versionState(item));
        metrics.append(el("span", version, "qv-version"),
            el("span", item.status === "active" ? "Official" :
                item.status ? "Official · " + item.status : "Community", item.status ? "qv-granted" : ""),
            el("span", "Used by " + count, "qv-used-by"));
        row.append(main, metrics);
        table.append(row);
    }
    return table;
}

export function publisherRows(items, { publisherLink }) {
    const table = el("ul", null, "qv-catalog");
    for (const { did, packages } of items) {
        const row = el("li", null, "qv-publisher-row");
        row.append(publisherLink(did), el("span", packages.length + (packages.length === 1 ? " package" : " packages")));
        table.append(row);
    }
    return table;
}

export function editProfile(container, record, save, cancel, authorize) {
    const current = profileFields(record);
    const form = el("form", null, "qv-edit-profile");
    const fields = {};
    for (const [key, label, type, maximum] of [
        ["displayName", "Display name", "text", 64],
        ["description", "Bio", "textarea", 256],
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
        fields[key] = input;
    }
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
