import { handleName, identity, publicURL, readText } from "./catalog.js";
import { shortDescription } from "./discovery.js";
import { el, initials } from "./dom.js";

const TYPEAHEAD = "https://public.api.bsky.app/xrpc/app.bsky.actor.searchActorsTypeahead";

async function suggestions(query, signal) {
    const url = TYPEAHEAD + "?" + new URLSearchParams({ q: query, limit: 8 });
    const { actors } = JSON.parse(await readText(fetch, url, signal, 100_000));
    const found = new Map();
    for (const actor of Array.isArray(actors) ? actors.slice(0, 8) : []) {
        const handle = handleName(actor?.handle);
        if (!handle || !identity(actor.did)) continue;
        const avatar = publicURL(actor.avatar);
        found.set(handle, {
            handle,
            displayName: shortDescription(actor.displayName, 64),
            avatar: avatar?.hostname === "cdn.bsky.app" ? avatar.href : null,
        });
    }
    return [...found.values()];
}

export function handleInput(input, signal) {
    const group = el("div", null, "qv-handle-field");
    const label = el("label", "AT Protocol handle");
    const results = el("div", null, "qv-handle-results");
    const hint = el("p", "You can also enter a DID.");
    const list = el("ul", null, "qv-handle-options");
    list.id = "qv-handle-options";
    list.hidden = true;
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-label", "Suggested accounts");
    input.id = "qv-sign-in-handle";
    label.htmlFor = input.id;
    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-controls", list.id);
    input.setAttribute("aria-expanded", "false");
    results.append(hint, list);
    group.append(label, input, results);

    let pending, timer, active = -1;
    function close() {
        clearTimeout(timer);
        pending?.abort();
        list.replaceChildren();
        list.hidden = true;
        hint.hidden = false;
        active = -1;
        input.setAttribute("aria-expanded", "false");
        input.removeAttribute("aria-activedescendant");
    }

    function select(handle) {
        input.value = handle;
        close();
        input.focus();
    }

    function show(entries) {
        for (const { handle, displayName, avatar } of entries) {
            const option = el("li");
            option.id = list.id + "-" + list.childElementCount;
            option.dataset.handle = handle;
            option.setAttribute("role", "option");
            option.setAttribute("aria-label", displayName ? displayName + " @" + handle : "@" + handle);
            option.setAttribute("aria-selected", "false");
            const fallback = el("span", initials(displayName || handle), "qv-avatar");
            fallback.setAttribute("aria-hidden", "true");
            if (avatar) {
                const image = el("img", null, "qv-avatar");
                image.alt = "";
                image.referrerPolicy = "no-referrer";
                image.addEventListener("load", () => fallback.replaceWith(image), { once: true });
                image.src = avatar;
            }
            const name = el("span", null, "qv-handle-name");
            if (displayName) name.append(el("strong", displayName));
            name.append(el("span", "@" + handle));
            option.append(fallback, name);
            option.addEventListener("pointerdown", event => event.preventDefault());
            option.addEventListener("click", () => select(handle));
            list.append(option);
        }
        list.hidden = !entries.length;
        hint.hidden = !list.hidden;
        input.setAttribute("aria-expanded", String(!list.hidden));
    }

    function refresh() {
        close();
        const query = input.value.trim().replace(/^@/, "");
        if (!/^[a-z0-9.-]{2,253}$/i.test(query)) return;
        timer = setTimeout(async () => {
            const request = new AbortController();
            pending = request;
            try {
                const entries = await suggestions(query, AbortSignal.any([request.signal, signal]));
                if (!request.signal.aborted && !signal.aborted && document.activeElement === input) show(entries);
            } catch {
                // A complete handle or DID can still be submitted.
            }
        }, 230);
    }

    input.addEventListener("input", refresh, { signal });
    input.addEventListener("blur", close, { signal });
    input.addEventListener("keydown", event => {
        if (event.isComposing) return;
        if (event.key === "Escape" && !list.hidden) {
            event.preventDefault();
            event.stopPropagation();
            close();
        } else if (!list.hidden && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
            event.preventDefault();
            const count = list.childElementCount;
            const step = event.key === "ArrowDown" ? 1 : -1;
            active = active < 0 ? (step > 0 ? 0 : count - 1) : (active + step + count) % count;
            for (const [i, option] of Array.from(list.children).entries()) {
                option.setAttribute("aria-selected", String(i === active));
            }
            const option = list.children[active];
            input.setAttribute("aria-activedescendant", option.id);
            option.scrollIntoView({ block: "nearest" });
        } else if (event.key === "Enter" && !list.hidden && active >= 0) {
            event.preventDefault();
            select(list.children[active].dataset.handle);
        } else if (event.key === "ArrowDown" && list.hidden) {
            refresh();
        }
    }, { signal });
    signal.addEventListener("abort", close, { once: true });
    return { group, close };
}
