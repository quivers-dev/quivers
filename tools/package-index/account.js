import { avatarIcon, el, initials } from "./dom.js";
import { handleInput } from "./handle-input.js";
import { handleName, identity, METADATA, PROFILE, reference } from "./catalog.js";
import { editCollections, recordEditScope, recordWriteCollections } from "./record-edit.js";

const ACCOUNT_KEY = "qv-index-account";

function storedAccount(did) {
    try {
        if (did === undefined) return localStorage.getItem(ACCOUNT_KEY);
        if (did) localStorage.setItem(ACCOUNT_KEY, did);
        else localStorage.removeItem(ACCOUNT_KEY);
    } catch {
        // Signing in can still work if the browser restricts this preference.
    }
    return null;
}

function editTarget(state) {
    if (identity(state)) return { did: state, collection: PROFILE };
    const query = new URLSearchParams(state);
    if (identity(query.get("manage")) && editCollections.includes(query.get("collection")))
        return { did: query.get("manage"), collection: query.get("collection"), manage: true };
    const pack = reference(query.get("package"));
    if (!pack) return null;
    const version = query.get("version");
    return { ...pack, collection: METADATA, version: /^\d+\.\d+\.\d+$/.test(version ?? "") ? version : undefined };
}

export function indexAccount({ root, registry, load, publisherRoute, packageRoute, navigate, changed, signal }) {
    const host = el("div", null, "qv-index-account");
    const header = document.querySelector(".md-header__inner");
    const repository = header?.querySelector(".md-header__source");
    if (header) header.insertBefore(host, repository ?? null);
    else root.prepend(host);
    const docsLink = root.querySelector(".qv-return-docs");
    const docsHome = docsLink?.parentElement;
    if (header && docsLink) host.before(docsLink);
    const notice = el("p", "", "qv-account-notice");
    notice.setAttribute("role", "status");
    notice.hidden = true;
    root.prepend(notice);
    const dialog = el("dialog", null, "qv-sign-in");
    dialog.setAttribute("aria-label", "Sign in to Quivers");
    const form = el("form");
    const identifier = el("input");
    identifier.type = "text";
    identifier.spellcheck = false;
    identifier.autocapitalize = "none";
    identifier.required = true;
    identifier.placeholder = "you.example";
    identifier.autocomplete = "username";
    const handle = handleInput(identifier, signal);
    dialog.addEventListener("close", handle.close, { signal });
    const actions = el("div", null, "qv-form-actions");
    const submit = el("button", "Continue");
    submit.type = "submit";
    const cancel = el("button", "Cancel");
    cancel.type = "button";
    cancel.onclick = () => dialog.close();
    const message = el("p", "");
    message.setAttribute("role", "status");
    actions.append(submit, cancel);
    form.append(el("h2", "Sign in to Quivers"), handle.group, actions, message);
    dialog.append(form);
    root.append(dialog);

    let session, writable = new Set(), boot;
    function notify(text) {
        notice.textContent = text;
        notice.hidden = !text;
    }
    function initialize() {
        if (!boot) boot = load().catch(error => { boot = undefined; throw error; });
        return boot;
    }
    function button(name, action) {
        const element = el("button", name);
        element.type = "button";
        element.onclick = action;
        return element;
    }
    function login() {
        message.textContent = "";
        dialog.showModal();
        identifier.focus();
    }
    function paint() {
        if (!session) {
            host.replaceChildren(button("Sign in", login));
            return;
        }
        const did = session.sub;
        const menu = el("details", null, "qv-account-menu");
        const summary = el("summary");
        summary.setAttribute("aria-label", "Account menu");
        const fallback = avatarIcon(did, registry.avatar(did));
        summary.append(fallback);
        const links = el("div");
        const profile = el("a", "Publisher profile");
        profile.href = publisherRoute(did);
        profile.onclick = event => {
            if (event.button || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
            event.preventDefault();
            event.stopPropagation();
            menu.open = false;
            navigate(profile.getAttribute("href"), ".qv-publisher h1");
        };
        links.append(profile, button("Manage publications", () => {
            menu.open = false;
            navigate("?view=manage", ".qv-manage h1");
        }), button("Sign out", async () => {
            const previous = session;
            session = undefined;
            writable = new Set();
            storedAccount(null);
            paint();
            changed();
            host.querySelector("button")?.focus();
            try { await previous.signOut(); }
            catch { notify("Signed out here. The publisher’s server did not confirm sign-out."); }
        }));
        menu.append(summary, links);
        host.replaceChildren(menu);
        menu.addEventListener("keydown", event => {
            if (event.key === "Escape" && menu.open) {
                menu.open = false;
                summary.focus();
            }
        });
        void registry.handle(did).then(handle => {
            if (!menu.isConnected || !handle) return;
            fallback.textContent = initials(handle);
            summary.setAttribute("aria-label", "Account menu for @" + handle);
        });
    }

    async function signIn(subject, collection, state = "") {
        const { client } = await initialize();
        const grants = collection ? new Set([...writable, ...[collection].flat()]) : new Set();
        await client.signIn(subject, { scope: recordEditScope(grants), state });
    }
    function authorize(did, collection, state) {
        if (session?.sub !== did) return;
        const label = collection === PROFILE ? "profile" : "description";
        void signIn(did, collection, state).catch(() =>
            notify("Could not request " + label + " editing permission. Try again."));
    }
    form.onsubmit = async event => {
        event.preventDefault();
        handle.close();
        const input = identifier.value.trim().replace(/^@/, "");
        const subject = handleName(input) || (identity(input) && input);
        if (!subject) {
            message.textContent = "Enter a valid handle or DID.";
            return;
        }
        submit.disabled = true;
        message.textContent = "Connecting to your account…";
        try {
            const manage = new URLSearchParams(location.search).get("view") === "manage";
            await signIn(subject, undefined, manage ? "manage-login" : "");
        }
        catch {
            message.textContent = "Could not start sign-in. Check the handle and try again.";
            submit.disabled = false;
        }
    };
    paint();
    const callback = new URLSearchParams(location.hash.slice(1));
    const previousAccount = storedAccount();
    if (previousAccount || (callback.has("state") && (callback.has("code") || callback.has("error")))) {
        void initialize().then(async ({ restored, error }) => {
            if (signal.aborted) return;
            const incoming = restored?.session;
            const entering = restored?.state === "manage-login";
            const target = !entering && restored?.state && editTarget(restored.state);
            if (!identity(incoming?.sub) || (!entering && restored.state && target?.did !== incoming.sub)) {
                storedAccount(null);
                if (error || incoming) notify("Sign-in did not complete. Check your account and try again.");
                return;
            }
            try {
                writable = recordWriteCollections((await incoming.getTokenInfo()).scope);
            } catch {
                storedAccount(null);
                notify("The account session expired. Sign in again.");
                return;
            }
            if (signal.aborted) return;
            session = incoming;
            storedAccount(session.sub);
            paint();
            const permittedTarget = target && writable.has(target.collection) ? target : undefined;
            changed(permittedTarget);
            if (error || (target && !permittedTarget))
                notify("Editing permission was not granted.");
            if (entering || target?.manage) navigate("?view=manage", ".qv-manage h1");
            else if (target?.collection === METADATA)
                navigate(packageRoute(target.uri, target.version), permittedTarget ? undefined : ".qv-package-head h1");
            else if (target?.collection === PROFILE)
                navigate(publisherRoute(session.sub), permittedTarget ? undefined : ".qv-publisher h1");
        }).catch(() => {
            if (!signal.aborted) notify("Could not restore the account session. Sign in again.");
        });
    }
    signal.addEventListener("abort", () => {
        if (docsLink && docsHome) docsHome.append(docsLink);
        host.remove();
        notice.remove();
        dialog.remove();
    }, { once: true });

    return {
        session: () => session,
        login,
        permitted: collection => writable.has(collection),
        request: async (did, collections) => {
            if (session?.sub !== did || !collections.length || collections.some(c => !editCollections.includes(c)))
                throw new Error("Sign in as the record owner.");
            await signIn(did, collections, new URLSearchParams({ manage: did, collection: collections[0] }).toString());
        },
        editable: did => session?.sub === did && writable.has(PROFILE),
        editableDescription: did => session?.sub === did && writable.has(METADATA),
        authorize: did => authorize(did, PROFILE, did),
        authorizeDescription: (pack, version) => authorize(pack.did, METADATA,
            new URLSearchParams({ package: pack.uri, version }).toString()),
    };
}
