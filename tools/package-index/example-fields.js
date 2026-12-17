import { EXAMPLE, EXAMPLE_LIMIT } from "./catalog.js";
import { el } from "./dom.js";

// The examples of a package in reading order, as its metadata record lists
// them. A release whose qvr.toml lists its examples decides the order, and
// the field then shows that list without controls. Otherwise each name is
// moved with buttons, and a name is added from the release's example files,
// or typed and checked against them when the source host cannot list them.
export function exampleFields() {
    const fieldset = el("fieldset", null, "qv-example-fields");
    const hint = el("p", "", "qv-field-hint");
    hint.id = "qv-examples-hint";
    fieldset.setAttribute("aria-describedby", hint.id);
    const list = el("ol", null, "qv-example-list");
    list.setAttribute("aria-label", "Examples in reading order");
    const adder = el("div", null, "qv-example-add");
    const status = el("p", "", "qv-field-hint qv-example-status");
    status.setAttribute("role", "status");
    fieldset.append(el("legend", "Examples"), hint, list, adder, status);
    let names = [], files = null, check = null, version = "", editable = false, dirty = false;

    function announce(text) { status.textContent = text; }
    function change(next, focus) {
        names = next;
        dirty = true;
        render(focus);
    }
    function move(index, step) {
        const next = [...names];
        const [name] = next.splice(index, 1);
        next.splice(index + step, 0, name);
        change(next, { name, action: step < 0 ? "up" : "down" });
        announce(name + " moved to position " + (index + step + 1) + " of " + next.length + ".");
    }
    function add(name) {
        change([...names, name], { name: "", action: "add" });
        announce(name + " added at position " + names.length + ".");
    }
    function row(name, index) {
        const item = el("li", null, "qv-example-row");
        const label = el("span", null, "qv-example-name");
        label.append(el("code", name));
        if (files && !files.includes(name)) label.append(el("small", "No file in " + version));
        item.append(label);
        if (!editable) return item;
        const actions = el("div", null, "qv-example-actions");
        const button = (text, action, run, disabled) => {
            const control = el("button", text);
            control.type = "button";
            control.dataset.action = action;
            control.setAttribute("aria-label", text + " " + name);
            control.disabled = disabled;
            control.onclick = run;
            actions.append(control);
        };
        button("Move up", "up", () => move(index, -1), index === 0);
        button("Move down", "down", () => move(index, 1), index === names.length - 1);
        button("Remove", "remove", () => {
            change(names.filter(other => other !== name), { index, action: "remove" });
            announce(name + " removed.");
        }, false);
        item.dataset.name = name;
        item.append(actions);
        return item;
    }
    function render(focus) {
        list.replaceChildren(...names.map(row));
        list.hidden = !names.length;
        adder.replaceChildren();
        if (editable) adder.append(...addControls());
        if (!focus) return;
        // Keep the keyboard on the row that moved, or on its neighbor.
        const rows = [...list.children];
        if (focus.action === "up" || focus.action === "down") {
            const moved = rows.find(item => item.dataset.name === focus.name);
            const control = moved?.querySelector(`[data-action="${focus.action}"]`);
            (control && !control.disabled ? control : moved?.querySelector(`[data-action="${focus.action === "up" ? "down" : "up"}"]`))?.focus();
        } else if (focus.action === "remove") {
            (rows[Math.min(focus.index, rows.length - 1)]?.querySelector('[data-action="remove"]') ??
                adder.querySelector("select, input"))?.focus();
        } else adder.querySelector("select, input")?.focus();
    }
    function addControls() {
        const full = names.length >= EXAMPLE_LIMIT;
        if (files) {
            const remaining = files.filter(name => !names.includes(name));
            if (!remaining.length) return [];
            const label = el("label", "Add an example");
            const choice = el("select");
            choice.id = "qv-example-choice";
            label.htmlFor = choice.id;
            for (const name of remaining) {
                const option = el("option", name);
                option.value = name;
                choice.append(option);
            }
            const confirm = el("button", "Add example");
            confirm.type = "button";
            confirm.disabled = choice.disabled = full;
            confirm.onclick = () => add(choice.value);
            const line = el("div", null, "qv-example-add-row");
            line.append(choice, confirm);
            return [label, line];
        }
        const label = el("label", "Example name");
        const input = el("input");
        input.id = "qv-example-name";
        input.maxLength = 128;
        input.autocomplete = "off";
        input.spellcheck = false;
        input.placeholder = "movement";
        label.htmlFor = input.id;
        const confirm = el("button", "Add example");
        confirm.type = "button";
        confirm.disabled = input.disabled = full;
        const submit = async () => {
            const name = input.value.trim();
            if (!EXAMPLE.test(name)) return announce("Enter an identifier: letters, digits, and underscores, not starting with a digit.");
            if (names.includes(name)) return announce(name + " is already listed.");
            confirm.disabled = true;
            announce("Checking examples/" + name + ".qvr.md…");
            const found = await check(name).catch(() => undefined);
            confirm.disabled = false;
            if (!fieldset.isConnected) return;
            if (found === undefined) return announce("The release's files could not be read. Try again.");
            if (!found) return announce(version + " has no examples/" + name + ".qvr.md.");
            add(name);
        };
        confirm.onclick = submit;
        input.onkeydown = event => {
            if (event.key !== "Enter") return;
            event.preventDefault();
            void submit();
        };
        const line = el("div", null, "qv-example-add-row");
        line.append(input, confirm);
        return [label, line];
    }
    return {
        fieldset,
        // fields: { names, manifest, files, check, version, release }.
        load(fields) {
            ({ files = null, check = null, version = "" } = fields);
            dirty = false;
            announce("");
            if (fields.manifest) {
                editable = false;
                names = fields.manifest;
                files = null;
                hint.textContent = names.length ? "The qvr.toml of " + fields.release + " lists these examples. Change the order there." :
                    "The qvr.toml of " + fields.release + " lists no examples.";
            } else if (!fields.readable) {
                editable = false;
                names = fields.names;
                hint.textContent = "The files of " + fields.release + " could not be read, so its examples cannot be ordered here.";
            } else {
                editable = true;
                names = fields.names;
                hint.textContent = files ? (files.length ?
                    "Readers see the examples in this order. Without a list the index orders them by name." :
                    version + " has no example files.") :
                    "The examples of " + version + " could not be listed. Enter a name to add examples/<name>.qvr.md; it is checked against the release's files.";
            }
            render();
        },
        edited: () => dirty ? [...names] : undefined,
    };
}
