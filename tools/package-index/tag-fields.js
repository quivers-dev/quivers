import { readText, wikidataEntityURI } from "./catalog.js";
import { el } from "./dom.js";

export async function findWikidata(query, signal, fetcher = fetch) {
    const lang = /^(?:[a-z]{2,3})$/.test(navigator.language?.split("-")[0]) ?
        navigator.language.split("-")[0] : "en";
    const params = new URLSearchParams({ action: "wbsearchentities", search: query,
        language: lang, uselang: lang, type: "item", limit: "6", format: "json", origin: "*" });
    const result = JSON.parse(await readText(fetcher, "https://www.wikidata.org/w/api.php?" + params, signal, 40_000));
    if (!Array.isArray(result.search)) throw new Error("Invalid Wikidata search response");
    return result.search.slice(0, 6).flatMap(item => {
        const uri = wikidataEntityURI(item?.id);
        if (!uri || typeof item.label !== "string" || !item.label) return [];
        return [{ id: item.id, uri, label: item.label.slice(0, 128),
            description: typeof item.description === "string" ? item.description.slice(0, 256) : "" }];
    });
}

export function tagFields(signal) {
    const fieldset = el("fieldset", null, "qv-tag-fields");
    const rows = el("div"), add = el("button", "Add tag");
    const fields = new Map();
    let dirty = false;
    add.type = "button";
    fieldset.addEventListener("input", () => { dirty = true; });

    function append(tag = {}, index) {
        const row = el("div", null, "qv-tag-row");
        const label = el("input"), uri = el("input");
        const caption = el("label", "Tag label"), address = el("label", "Concept link or Wikidata ID (optional)");
        const lookup = el("button", "Find on Wikidata"), remove = el("button", "Remove tag");
        lookup.type = remove.type = "button";
        label.value = typeof tag.label === "string" ? tag.label : "";
        uri.value = typeof tag.uri === "string" ? tag.uri : "";
        uri.placeholder = "Q8162 or https://…";
        label.maxLength = 128;
        uri.maxLength = 2048;
        caption.append(label);
        address.append(uri);
        const actions = el("div", null, "qv-tag-actions");
        const hits = el("ul", null, "qv-wikidata-hits");
        hits.hidden = true;
        hits.setAttribute("aria-label", "Wikidata results");
        const status = el("p", "", "qv-field-hint");
        status.setAttribute("role", "status");
        let request;
        function clearSearch() {
            request?.abort();
            hits.replaceChildren();
            hits.hidden = true;
            status.textContent = "";
        }
        label.addEventListener("input", clearSearch);
        lookup.onclick = async () => {
            clearSearch();
            const query = label.value.trim();
            if (!query) {
                status.textContent = "Enter a tag label to search Wikidata.";
                label.focus();
                return;
            }
            request = new AbortController();
            const active = AbortSignal.any([signal, request.signal]);
            status.textContent = "Searching Wikidata…";
            try {
                const matches = await findWikidata(query, active);
                if (active.aborted || !row.isConnected) return;
                hits.hidden = !matches.length;
                status.textContent = matches.length ? "Choose a Wikidata item." : "No Wikidata items matched.";
                for (const match of matches) {
                    const hit = el("li"), choose = el("button", match.label + " (" + match.id + ")");
                    choose.type = "button";
                    if (match.description) choose.append(el("small", match.description));
                    choose.onclick = () => {
                        uri.value = match.uri;
                        dirty = true;
                        clearSearch();
                        uri.focus();
                    };
                    hit.append(choose);
                    hits.append(hit);
                }
            } catch {
                if (!active.aborted && row.isConnected) status.textContent = "Wikidata search is unavailable. You can paste a QID or concept link.";
            }
        };
        remove.onclick = () => {
            clearSearch();
            dirty = true;
            const next = row.nextElementSibling ?? row.previousElementSibling;
            row.remove();
            fields.delete(row);
            add.disabled = false;
            (next?.querySelector("input") ?? add).focus();
        };
        actions.append(lookup, remove);
        row.append(caption, address, actions, status, hits);
        rows.append(row);
        fields.set(row, { label, uri, index, clearSearch });
        add.disabled = fields.size >= 12;
        return label;
    }
    add.onclick = () => { dirty = true; append().focus(); };
    fieldset.append(el("legend", "Tags"), rows, add);
    return {
        fieldset,
        load(tags) {
            for (const { clearSearch } of fields.values()) clearSearch();
            fields.clear();
            rows.replaceChildren();
            add.disabled = false;
            if (Array.isArray(tags)) tags.slice(0, 12).forEach((tag, index) => append(tag ?? {}, index));
            dirty = false;
        },
        edited: () => dirty ? [...fields.values()].map(({ label, uri, index }) =>
            ({ label: label.value, uri: uri.value, index })) : undefined,
    };
}
