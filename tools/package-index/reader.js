import { dollarMath } from "./math.js";
// Load this chunk only when a reader opens documentation. The version
// record pins the Git commit. No package code, includes or HTML execute.
import MarkdownIt from "markdown-it";
import { parse } from "smol-toml";
import { catalogDescription, EXAMPLE, exampleNames, identity, publicURL, readText, resolveHandle } from "./catalog.js";
import { shortDescription } from "./discovery.js";

function safePath(path) {
    if (typeof path !== "string" || /[\\%?#\u0000-\u001f]/.test(path) || path.startsWith("/")) return null;
    const parts = [];
    for (const segment of path.split("/")) {
        if (!segment || segment === ".") continue;
        if (segment === "..") {
            if (!parts.length) return null;
            parts.pop();
        } else parts.push(segment);
    }
    return parts.map(encodeURIComponent).join("/");
}

export function source(release) {
    const url = publicURL(release.git);
    if (!url || url.search || url.hash || !["github.com", "tangled.org"].includes(url.hostname)) return null;
    const repository = url.pathname.slice(1).replace(/\/$/, "").replace(/\.git$/, "");
    const match = /^([a-zA-Z0-9_.:-]+)\/([a-zA-Z0-9_.-]+)$/.exec(repository);
    const tangled = url.hostname === "tangled.org";
    if ((!match && !(tangled && identity(repository))) ||
        !/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/i.test(release.commit)) return null;
    const root = safePath(release.subdir);
    if (root === null) return null;
    const prefix = "/" + release.commit + "/" + (root ? root + "/" : "");
    return {
        raw: tangled ? null : "https://raw.githubusercontent.com/" + repository + prefix,
        github: tangled ? null : repository,
        tangled: tangled ? repository : null,
        root,
        view: url.origin + "/" + repository + "/blob" + prefix,
    };
}

// Tangled distinguishes the account DID from the repository DID. Its web
// UI redirects raw file requests, so use the CORS-enabled XRPC service.
const api = "https://api.tangled.org/xrpc/org.tangled.";
export async function repositoryDID(repository, fetcher, signal) {
    if (identity(repository)) return repository;
    const [account, name] = repository.split("/");
    const json = async url => JSON.parse(await readText(fetcher, url, signal, 128_000));
    const owner = identity(account) ? account : await resolveHandle(fetcher, account.toLowerCase(), signal);
    if (!identity(owner)) throw new Error("Invalid Tangled owner");
    const { uri, value } = await json(api + "repo.getRepoByName?" + new URLSearchParams({ owner, name }));
    const did = /^at:\/\/([^/]+)\/org\.tangled\.repo\.manifest\/self$/.exec(uri)?.[1];
    if (!identity(did) || value?.$type !== "org.tangled.repo.manifest" ||
        value.declaration?.name !== name || value.declaration?.owner !== owner)
        throw new Error("Mismatched Tangled repository");
    return did;
}

export function files(manifest, release) {
    const pkg = parse(manifest).package;
    if (!pkg || pkg.name !== release.name || pkg.version !== release.version) throw new Error("Manifest mismatch");
    const root = safePath(pkg.source ?? ".");
    if (root === null) throw new Error("Invalid source root");
    const prefix = root ? root + "/" : "";
    const result = new Map([["", "README.md"]]);
    for (const name of release.modules) {
        result.set(name, prefix + name.replaceAll(".", "/") + ".qvr.md");
    }
    // The manifest's own catalog fields: a description the index shows, and
    // the examples in reading order (null when the manifest lists none).
    const catalog = { description: catalogDescription(pkg.description), examples: exampleNames(pkg.examples) };
    return { paths: result, examples: prefix + release.name + "/examples/", catalog };
}

// The examples a release has, read from its source host's directory listing.
// GitHub lists a directory at a commit through its REST API (60 requests an
// hour for each address without credentials); Tangled through its XRPC tree.
// A missing directory has no examples; any other failure is an error.
export async function listExamples(urls, directory, commit, repo, fetcher, signal) {
    const path = (urls.root ? urls.root + "/" : "") + directory.replace(/\/$/, "");
    let entries;
    try {
        if (repo) {
            const listing = JSON.parse(await readText(fetcher, api + "temp.git.getTree?" + new URLSearchParams({
                repo, ref: commit, path: decodeURIComponent(path),
            }), signal, 1_000_000));
            if (!Array.isArray(listing?.entries)) throw new Error("Invalid tree listing");
            entries = listing.entries.map(entry => ({ name: entry?.name, file: typeof entry?.mode === "string" && entry.mode.startsWith("0100") }));
        } else {
            const listing = JSON.parse(await readText(fetcher, "https://api.github.com/repos/" + urls.github +
                "/contents/" + path + "?" + new URLSearchParams({ ref: commit }), signal, 1_000_000));
            if (!Array.isArray(listing)) throw new Error("Invalid directory listing");
            entries = listing.map(entry => ({ name: entry?.name, file: entry?.type === "file" }));
        }
    } catch (error) {
        if (error.status === 404 || error.code === "PathNotFound") return [];
        throw error;
    }
    return entries.flatMap(({ name, file }) => {
        const match = file && typeof name === "string" && /^(.+)\.qvr\.md$/.exec(name);
        return match && EXAMPLE.test(match[1]) ? [match[1]] : [];
    }).sort();
}

// The title and opening of a literate page: its first heading and the first
// sentence of its first paragraph, as plain text.
export function pageSummary(text) {
    const tokens = new MarkdownIt({ html: true, linkify: false, maxNesting: 32 }).parse(text, {});
    const plain = inline => (inline?.children ?? []).map(token => {
        if (token.type === "text" || token.type === "code_inline") return token.content;
        return token.type === "softbreak" || token.type === "hardbreak" ? " " : "";
    }).join("");
    let title = "", opening = "";
    for (let i = 0; i < tokens.length - 1 && !(title && opening); i++) {
        if (!title && tokens[i].type === "heading_open") title = shortDescription(plain(tokens[i + 1]), 120);
        if (!opening && tokens[i].type === "paragraph_open" && tokens[i].level === 0) {
            const paragraph = shortDescription(plain(tokens[i + 1]), 400);
            const sentence = /^.+?[.!?](?=\s+[\p{Lu}\p{N}]|\s*$)/u.exec(paragraph)?.[0] ?? paragraph;
            if (/\p{L}/u.test(sentence)) opening = shortDescription(sentence, 240);
        }
    }
    return { title, summary: opening };
}

const { escapeHtml } = new MarkdownIt().utils;

const languages = new Map([
    ["qvr", "qvr"], ["python", "python"], ["py", "python"], ["json", "json"],
    ["bash", "bash"], ["sh", "bash"], ["shell", "bash"], ["zsh", "bash"],
]);

function listing(content, label, language) {
    const classes = language ? "qv-source language-" + language + " highlight" : "qv-source";
    const marker = language ? ' data-language="' + language + '"' : "";
    return '<div class="' + classes + '"' + marker + '>' +
        (label ? "<small>" + escapeHtml(label) + "</small>" : "") +
        '<pre tabindex="0"><code>' + escapeHtml(content) + "</code></pre></div>";
}

export function render(text, location, links, sourceRoot, navigate, example = () => null) {
    const md = new MarkdownIt({ html: false, linkify: false, maxNesting: 32 }).use(dollarMath);
    const headings = new Set();
    const sections = [];
    md.renderer.rules.heading_open = (tokens, i) => {
        const level = Number(tokens[i].tag.slice(1));
        const depth = Math.min(level + 1, 6);
        const heading = tokens[i + 1];
        const title = heading.children.map(token => token.content).join("");
        const name = heading.content.toLowerCase().replace(/[^\p{Letter}\p{Number}]+/gu, "-").replace(/^-|-$/g, "") || "section";
        let id = name, n = 1;
        while (headings.has(id)) id = name + "-" + ++n;
        headings.add(id);
        if (level <= 3) sections.push({ id, title, level });
        return `<h${depth} id="qvr-doc-${id}">`;
    };
    md.renderer.rules.heading_close = (tokens, i) => `</h${Math.min(Number(tokens[i].tag.slice(1)) + 1, 6)}>`;
    md.renderer.rules.table_open = () => '<div class="qv-table" tabindex="0" role="region" aria-label="Scrollable table"><table>';
    md.renderer.rules.table_close = () => "</table></div>";
    // No remote images, raw HTML, implicit links, embedded media or arbitrary protocols.
    md.renderer.rules.image = (tokens, i) => md.utils.escapeHtml(tokens[i].content);
    md.renderer.rules.link_open = (tokens, i) => {
        const target = tokens[i].attrGet("href") || "";
        let href = publicURL(target)?.href;
        if (!href && !/^(?:\/|[a-z][a-z+.-]*:)/i.test(target)) {
            const [relative, anchor] = target.split("#", 2);
            const path = !relative ? location : safePath(location.slice(0, location.lastIndexOf("/") + 1) + relative);
            if (path && links.has(path)) href = navigate(links.get(path), anchor);
            else if (path && example(path)) href = navigate(example(path), anchor);
            else if (path) href = sourceRoot + path + (anchor ? "#" + encodeURIComponent(anchor) : "");
        }
        if (!href) return "<a>";
        const external = !href.startsWith("?");
        return '<a href="' + md.utils.escapeHtml(href) + '"' +
            (external ? ' target="_blank" rel="noopener noreferrer nofollow ugc"' : "") + ">";
    };
    md.renderer.rules.fence = (tokens, i) => {
        const { info, content } = tokens[i];
        const tag = info.trim();
        const language = languages.get(tag.split(/\s+/, 1)[0].toLowerCase());
        const label = /^qvr\s+example(?:\s|$)/i.test(tag) ? "Example" :
            ({ qvr: "QVR", python: "Python", json: "JSON", bash: "Shell" })[language] ?? tag.slice(0, 40);
        return listing(content, label, language);
    };
    const html = md.render(text);
    return { html, sections };
}

export function readmeDescription(text) {
    // Parse inline Markdown to take the prose from the first descriptive paragraph.
    // Raw HTML tokens, image badges and blocks do not contribute any text.
    const markdown = new MarkdownIt({ html: true, linkify: false, maxNesting: 32 });
    const tokens = markdown.parse(text, {});
    for (let i = 0; i < tokens.length - 1; i++) {
        if (tokens[i].type !== "paragraph_open" || tokens[i].level !== 0) continue;
        const children = tokens[i + 1].children ?? [];
        const plain = children.map(token => {
            if (token.type === "text" || token.type === "code_inline") return token.content;
            return token.type === "softbreak" || token.type === "hardbreak" ? " " : "";
        }).join("");
        const description = shortDescription(plain);
        if (description.length >= 24 && /\p{L}/u.test(description)) return description;
    }
    return "";
}

export async function reader(release, signal, fetcher = fetch) {
    const urls = source(release);
    if (!urls) throw new Error("No supported source host");
    const repo = urls.tangled && await repositoryDID(urls.tangled, fetcher, signal);
    const load = (path, bytes) => readText(fetcher, repo ? api + "temp.git.getBlob?" + new URLSearchParams({
        repo, ref: release.commit, path: decodeURIComponent((urls.root ? urls.root + "/" : "") + path),
    }) : urls.raw + path, signal, bytes);
    const manifest = await load("qvr.toml");
    const { paths, examples: prefix, catalog } = files(manifest, release);
    // Example modules are ordinary private source files. Follow links to them
    // without adding them to the list of modules a client can import.
    function example(path) {
        if (!path.startsWith(prefix)) return null;
        const file = path.slice(prefix.length);
        return /^[a-zA-Z_]\w*\.qvr\.md$/.test(file) ? "examples/" + file : null;
    }
    const links = new Map();
    for (const [name, path] of paths) {
        links.set(path, name);
        if (name) links.set(path.slice(0, -3), name);
    }
    async function read(name) {
        let path = paths.get(name);
        if (!path && name.startsWith("examples/")) {
            const candidate = prefix + name.slice("examples/".length);
            if (example(candidate) === name) path = candidate;
        }
        if (!path) throw new Error("Unknown module");
        let text;
        try {
            text = await load(path);
        } catch (error) {
            if (!name || !error.message.includes("(404)")) throw error;
            path = path.slice(0, -3);
            text = await load(path);
        }
        return { path, text };
    }

    // Share in-flight reads between the article and its import graph without
    // retaining the source of every module explored during a browsing session.
    const pending = new Map(), imports = new Map();
    function file(name) {
        if (!pending.has(name)) {
            pending.set(name, read(name).finally(() => pending.delete(name)));
        }
        return pending.get(name);
    }
    let exampleFiles;
    const pages = new Map();
    return {
        catalog,
        async readme() { return readmeDescription(await load("README.md", 256_000)); },
        // The names of the release's example files, sorted; read once.
        examples() {
            exampleFiles ??= listExamples(urls, prefix, release.commit, repo, fetcher, signal)
                .catch(error => { exampleFiles = undefined; throw error; });
            return exampleFiles;
        },
        // An example's title and opening sentence; a missing file rejects with status 404.
        example(name) {
            if (!EXAMPLE.test(name)) return Promise.reject(new Error("Unknown module"));
            if (!pages.has(name)) pages.set(name, file("examples/" + name + ".qvr.md").then(({ text }) => pageSummary(text))
                .catch(error => { if (error.status !== 404) pages.delete(name); throw error; }));
            return pages.get(name);
        },
        imports(name, parse) {
            if (!paths.has(name) || !name) throw new Error("Unknown module");
            if (!imports.has(name)) {
                imports.set(name, file(name).then(({ path, text }) =>
                    parse(text, path.endsWith(".md") ? "literate" : "imports")
                ).catch(error => { imports.delete(name); throw error; }));
            }
            return imports.get(name);
        },
        async open(name, navigate) {
            const { path, text } = await file(name);
            const page = path.endsWith(".md") ? render(text, path, links, urls.view, navigate, example) :
                { html: listing(text, "QVR", "qvr"), sections: [] };
            return { ...page, url: urls.view + path };
        },
    };
}
