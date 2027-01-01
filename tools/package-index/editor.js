import { reference, releaseReference } from "./catalog.js";
import { el, facts } from "./dom.js";
import { commitRecord, recordParts } from "./publishing.js";

export function button(label, click) {
    const node = el("button", label);
    node.type = "button";
    node.onclick = click;
    return node;
}

export function link(label, href) {
    const a = el("a", label);
    a.href = href;
    if (href.startsWith("https://")) {
        a.target = "_blank";
        a.rel = "noopener noreferrer";
    }
    return a;
}

export function group(...children) {
    const node = el("div", null, "qv-form-actions");
    node.append(...children);
    return node;
}

export function hint(text) {
    return el("p", text, "qv-field-hint");
}

export function field(parent, name, label, options = {}) {
    const wrapper = el("label", label);
    const control = el(options.choices ? "select" : options.lines ? "textarea" : "input");
    if (options.choices) {
        if (!options.multiple && !options.choices.some(([key]) => !key)) control.append(new Option("Choose…", ""));
        for (const [value, title] of options.choices) control.append(new Option(title, value));
        if (options.multiple) {
            control.multiple = true;
            control.size = Math.max(2, Math.min(7, options.choices.length));
        }
    } else if (options.lines) control.rows = options.lines;
    else control.type = options.type || "text";
    control.name = name;
    if (control.type === "checkbox") {
        wrapper.className = "qv-toggle";
        wrapper.prepend(control);
        control.checked = Boolean(options.value);
    } else {
        wrapper.append(control);
        if (options.value !== undefined) {
            if (control.multiple) for (const option of control.options) option.selected = options.value.includes(option.value);
            else control.value = options.value;
        }
        control.required = !options.optional;
        if (options.placeholder) control.placeholder = options.placeholder;
    }
    if (options.help) wrapper.append(el("small", options.help, "qv-field-hint"));
    parent.append(wrapper);
    return control;
}

export function download(title, filename, content) {
    return button(title, () => {
        const a = el("a");
        a.href = URL.createObjectURL(new Blob([content], { type: "text/plain;charset=utf-8" }));
        a.download = filename;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
}

export function disclosure(title, value) {
    const details = el("details");
    details.append(el("summary", title), el("pre", typeof value === "string" ? value : JSON.stringify(value, null, 2)));
    return details;
}

export function values(form) {
    const result = {};
    for (const node of form.elements) {
        if (!node.name || node.type === "file") continue;
        result[node.name] = node.multiple ? [...node.selectedOptions].map(o => o.value) :
            node.type === "checkbox" ? node.checked : node.value;
    }
    return result;
}

export function restore(form, draft) {
    for (const node of form.elements) {
        if (!node.name || node.type === "file" || !Object.hasOwn(draft, node.name)) continue;
        const value = draft[node.name];
        if (node.multiple) for (const option of node.options) option.selected = value.includes(option.value);
        else if (node.type === "checkbox") node.checked = value;
        else node.value = value;
    }
}

function recordPreview(plan) {
    const section = el("section");
    const rows = [["Record", plan.collection], ["Key", plan.rkey]];
    const old = plan.existing?.value ?? {};
    for (const key of new Set([...Object.keys(old), ...Object.keys(plan.value)])) {
        if (key === "$type" || JSON.stringify(old[key]) === JSON.stringify(plan.value[key])) continue;
        const value = plan.value[key];
        const render = v => v === undefined ? "Removed" : Array.isArray(v) ? v.length + " entries" :
            typeof v === "object" ? v.uri ?? JSON.stringify(v) : String(v);
        rows.push([key, (Object.hasOwn(old, key) ? render(old[key]) + " → " : "") + render(value)]);
    }
    section.append(el("h3", plan.existing ? "Update public record" : "Create public record"),
        facts(rows), disclosure("Complete record", plan.value));
    if (plan.existing) section.append(disclosure("Previous record", old));
    return section;
}

// A review is tied to these inputs and the current account. A redirect for
// consent restores the editable draft only. No URL or stored data can submit it.
export function editor(host, context, label, prepare) {
    const { did, client, account, signal, saveDraft, clearDraft } = context;
    const form = el("form", null, "qv-publication-form");
    const fields = el("fieldset");
    fields.append(el("legend", label));
    const submit = el("button", "Review changes");
    submit.type = "submit";
    const message = el("p");
    message.setAttribute("role", "status");
    const review = el("div", null, "qv-review");
    form.append(fields, group(submit));
    host.append(form, review, message);
    const back = () => {
        review.replaceChildren();
        message.textContent = "";
        form.hidden = false;
        fields.disabled = submit.disabled = false;
        submit.focus();
    };
    form.onsubmit = async event => {
        event.preventDefault();
        if (submit.disabled) return;
        const input = values(form);
        fields.disabled = submit.disabled = true;
        message.textContent = "Checking your draft…";
        try {
            const result = await prepare(input);
            if (signal.aborted || !form.isConnected) return;
            if (!result) { message.textContent = ""; return; }
            const plans = [result].flat();
            if (!plans.length || plans.some(plan => plan.repo !== did)) throw new Error("Check the destination account.");
            form.hidden = true;
            const needed = [...new Set(plans.map(p => p.collection).filter(c => !account.permitted(c)))];
            const cancel = button("Back to draft", back);
            const destination = el("p", "Publishing makes these records public. Check the account and any version or claim identifiers.", "qv-field-hint");
            const confirm = button(needed.length ? "Grant permission" : "Publish changes", async () => {
                cancel.disabled = confirm.disabled = true;
                try {
                    if (needed.length) {
                        saveDraft(input);
                        await account.request(did, needed);
                        return;
                    }
                    message.textContent = "Publishing…";
                    while (plans.length) {
                        const plan = plans[0];
                        const saved = await commitRecord(plan, account, client, signal);
                        plans.shift();
                        if (signal.aborted) return;
                        if (plans.length) {
                            const ref = plans[0].value[plan.collection.split(".").at(-1)];
                            if (ref?.uri !== saved.uri || ref.cid !== "(dry run)") throw new Error("Check the release reference.");
                            ref.cid = saved.cid;
                        }
                        const receipt = el("p", "Published ");
                        receipt.append(el("code", saved.uri));
                        review.prepend(receipt);
                    }
                    clearDraft();
                    message.textContent = "Saved. Refresh the index to read the published records.";
                    destination.remove();
                    review.replaceChildren(...review.querySelectorAll(":scope > p"), button("Refresh index", () => location.reload()));
                } catch (error) {
                    message.textContent = error.message;
                    cancel.disabled = confirm.disabled = false;
                }
            });
            review.replaceChildren(el("h2", "Review changes"), destination, facts([["Account", context.publisherName(did)], ["DID", did]]),
                ...plans.map(recordPreview), group(confirm, cancel));
            message.textContent = needed.length ? "Grant access, then review the restored draft before publishing." : "";
            cancel.focus();
        } catch (error) {
            message.textContent = error.message || "Unable to prepare this record.";
        } finally {
            if (!form.hidden) fields.disabled = submit.disabled = false;
        }
    };
    return { fields, form, submit, message };
}

export function describe(uri, name) {
    const { did, rkey } = recordParts(uri);
    const release = releaseReference(uri), named = release ?? reference(uri);
    return (named ? named.name + (release ? " " + release.version : "") : rkey.replace(":", " ")) + " · " + name(did);
}
