import { el } from "./dom.js";

// At most this many module and example pages are read at once, across package pages.
const LIMIT = 3;
const waiting = [];
let running = 0;
function next() {
    while (running < LIMIT && waiting.length) {
        const { task, resolve, reject } = waiting.shift();
        running++;
        task().then(resolve, reject).finally(() => { running--; next(); });
    }
}
function queued(task, signal) {
    return new Promise((resolve, reject) => {
        const entry = { task, resolve, reject };
        waiting.push(entry);
        signal.addEventListener("abort", () => {
            const index = waiting.indexOf(entry);
            if (index >= 0) waiting.splice(index, 1);
            reject(signal.reason);
        }, { once: true });
        next();
    });
}

// A public module always links by import path, even if its file is missing.
export function moduleList({ docs, modules, current, href, signal }) {
    const list = el("ul", null, "qv-page-list");
    const entries = modules.map(name => {
        const row = el("li");
        const link = el("a", name);
        link.href = href(name);
        if (name === current) link.setAttribute("aria-current", "page");
        row.append(link);
        list.append(row);
        return { name, row };
    });
    void docs.then(reader => {
        if (signal.aborted) return;
        for (const { name, row } of entries) {
            void queued(() => reader.moduleDescription(name), signal).then(description => {
                if (description) row.append(el("p", description, "qv-page-description"));
            }).catch(() => {});
        }
    }).catch(() => {});
    return list;
}

// The examples of a release, below its public modules. The release's qvr.toml
// decides their order when it lists them; otherwise the publisher's metadata
// record does; otherwise the release's example files, by name, when its
// source host lists them. A listed name with no file is left out.
export function exampleNavigation({ docs, recorded, current, href, shown, signal }) {
    const navigation = el("nav", null, "qv-examples");
    const details = el("details", null, "qv-examples-details");
    details.open = current.startsWith("examples/");
    const heading = el("summary", "Examples");
    heading.id = "qv-examples-heading";
    navigation.setAttribute("aria-labelledby", heading.id);
    const list = el("ol", null, "qv-page-list");
    details.append(heading, list);
    navigation.append(details);
    navigation.hidden = true;
    let reader, rendered, listing;

    function show(names) {
        const key = JSON.stringify(names);
        if (key === rendered) return;
        rendered = key;
        list.replaceChildren(...names.map(name => {
            const row = el("li");
            const route = "examples/" + name + ".qvr.md";
            const link = el("a", name, "qv-example-title");
            link.href = href(route);
            if (route === current) link.setAttribute("aria-current", "page");
            row.append(link);
            void queued(() => reader.example(name), signal).then(({ title, description }) => {
                if (title) link.textContent = title;
                if (description) row.append(el("p", description, "qv-page-description"));
            }).catch(error => {
                // The row may not be in the document yet; it only has to be in this list.
                if (error?.status !== 404 || row.parentNode !== list) return;
                row.remove();
                navigation.hidden = !list.children.length;
                shown(names.filter(other => other !== name));
            });
            return row;
        }));
        navigation.hidden = !names.length;
        shown(names);
    }
    function refresh() {
        if (!reader || signal.aborted) return;
        const own = reader.catalog.examples ?? (recorded()?.length ? recorded() : null);
        if (own) return show(own);
        listing ??= reader.examples().catch(() => []);
        void listing.then(names => {
            if (signal.aborted || reader.catalog.examples || recorded()?.length) return;
            show(names);
        });
    }
    void docs.then(value => { reader = value; refresh(); }).catch(() => {});
    return { element: navigation, refresh };
}
