import { dollarMath } from "./math.js";
// Load this chunk only when a reader opens documentation. The version
// record pins the Git commit. No package code, includes or HTML execute.
import MarkdownIt from "markdown-it";
import { parse } from "smol-toml";
import { isMap, isScalar, parseDocument } from "yaml";
import { catalogDescription, EXAMPLE, exampleNames, identity, publicURL, readText, resolveHandle } from "./catalog.js";
import { shortDescription } from "./discovery.js";
import { verifyMember } from "./workspace-view.js";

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
    if (!pkg || pkg.name !== release.member || pkg.version !== release.version) throw new Error("Manifest mismatch");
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
    return { paths: result, examples: prefix + release.member + "/examples/", catalog };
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

// Only a closed header at the start of a literate file can describe it.
// Read scalar nodes directly. Never resolve aliases or construct tagged objects.
function frontMatter(text) {
    const empty = { body: text, title: "", description: "" };
    const header = /^\uFEFF?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/.exec(text);
    if (!header) return empty;
    const body = text.slice(header[0].length);
    const ignored = { ...empty, body };
    // Keep ordinary Markdown between two thematic breaks intact.
    if (!/^(?:title|description)[ \t]*:/m.test(header[1])) return empty;
    if (header[1].length > 16_384) return ignored;
    try {
        const doc = parseDocument(header[1], { resolveKnownTags: false, logLevel: "silent" });
        if (doc.errors.length || !isMap(doc.contents)) return ignored;
        const field = (name, limit) => {
            const node = doc.get(name, true);
            return isScalar(node) && !node.tag ? shortDescription(node.value, limit) : "";
        };
        return { body, title: field("title", Infinity), description: field("description", 240) };
    } catch {
        return ignored;
    }
}

export function pageSummary(text) {
    const { body, title, description } = frontMatter(text);
    if (title) return { title: shortDescription(title, 120), description };
    const tokens = new MarkdownIt({ html: true, linkify: false, maxNesting: 32 }).parse(body, {});
    const heading = tokens.findIndex(token => token.type === "heading_open");
    const plain = heading < 0 ? "" : tokens[heading + 1].children.map(token => {
        if (token.type === "text" || token.type === "code_inline") return token.content;
        return token.type === "softbreak" || token.type === "hardbreak" ? " " : "";
    }).join("");
    return { title: shortDescription(plain, 120), description };
}

const { escapeHtml } = new MarkdownIt().utils;

const languages = new Map([
    ["qvr", "qvr"], ["python", "python"], ["py", "python"], ["json", "json"],
    ["bash", "bash"], ["sh", "bash"], ["shell", "bash"], ["zsh", "bash"],
]);

function listing(content, label, language, diagram = false) {
    const classes = language ? "qv-source language-" + language + " highlight" : "qv-source";
    const marker = diagram ? " data-qv-mermaid" : language ? ' data-language="' + language + '"' : "";
    return '<div class="' + classes + '"' + marker + '>' +
        (label ? "<small>" + escapeHtml(label) + "</small>" : "") +
        '<pre tabindex="0"><code>' + escapeHtml(content) + "</code></pre></div>";
}

// Changelogs keep the document's own order and identifiers. Only conventional
// release headings and categories get special treatment.
const releaseHeading = /^(\d+\.\d+\.\d+) - (\d{4}-\d{2}-\d{2})$/;
const category = /^(Added|Changed|Deprecated|Removed|Fixed|Security)$/;

export function render(text, location, links, sourceRoot, navigate, example = () => null, memberPath = () => false) {
    const changelog = location === "CHANGELOG.md";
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
        if (level <= (changelog ? 2 : 3)) sections.push({ id, title, level });
        if (changelog && !tokens[i].level) {
            if (level === 2) {
                const release = releaseHeading.exec(heading.content);
                if (release) {
                    // GitHub drops the periods and keeps all three hyphens.
                    // The pattern admits only digits, dots and hyphens in these fields.
                    const [, version, date] = release;
                    const github = version.replaceAll(".", "") + "---" + date;
                    heading.children = [];
                    return `<h3 id="qvr-doc-${id}" class="qv-change-version" data-qv-github="${github}">` +
                        `<span>${version}</span> <time datetime="${date}">${date}</time>`;
                }
                return `<h3 id="qvr-doc-${id}" class="qv-change-version">`;
            }
            if (level === 3 && category.test(heading.content))
                return `<h4 id="qvr-doc-${id}" class="qv-change-category">`;
        }
        return `<h${depth} id="qvr-doc-${id}">`;
    };
    md.renderer.rules.heading_close = (tokens, i) => `</h${Math.min(Number(tokens[i].tag.slice(1)) + 1, 6)}>`;
    if (changelog) {
        md.renderer.rules.strong_open = (tokens, i) => tokens[i + 1]?.content === "Breaking" &&
            tokens[i + 2]?.type === "strong_close" ? '<strong class="qv-breaking">' : "<strong>";
    }
    md.renderer.rules.table_open = () => '<div class="qv-table" tabindex="0" role="region" aria-label="Scrollable table"><table>';
    md.renderer.rules.table_close = () => "</table></div>";
    // No remote images, raw HTML, implicit links, embedded media or arbitrary protocols.
    md.renderer.rules.image = (tokens, i) => md.utils.escapeHtml(tokens[i].content);
    md.renderer.rules.link_open = (tokens, i) => {
        const target = tokens[i].attrGet("href") || "";
        let href = publicURL(target)?.href;
        if (!href && !/^(?:\/|[a-z][a-z+.-]*:)/i.test(target)) {
            const [relative, fragment] = target.split("#", 2);
            let anchor;
            try { anchor = fragment && decodeURIComponent(fragment); } catch { return "<a>"; }
            const file = !relative ? location : location.slice(0, location.lastIndexOf("/") + 1) + relative;
            const path = safePath(file);
            // A link between a workspace and its members stays inert until
            // the publisher's snapshot and the member pins have been checked.
            if ((path === null && file.split("/").includes("..")) || (path && memberPath(path)))
                return '<a data-qv-relative="' + escapeHtml(file + (fragment ? "#" + fragment : "")) + '">';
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
        const kind = tag.split(/\s+/, 1)[0].toLowerCase();
        const language = languages.get(kind);
        const label = /^qvr\s+example(?:\s|$)/i.test(tag) ? "Example" :
            ({ qvr: "QVR", python: "Python", json: "JSON", bash: "Shell" })[language] ?? tag.slice(0, 40);
        return listing(content, label, language, kind === "mermaid");
    };
    const { body, title } = location.endsWith(".qvr.md") ? frontMatter(text) : { body: text };
    const env = {};
    const tokens = md.parse(body, env);
    if (title) {
        // Insert a plain text heading through the usual anchor and outline rules.
        // A leading Markdown H1 already occupies the document title position.
        const heading = md.parse("# Title", {});
        heading[1].content = heading[1].children[0].content = title;
        const replace = tokens[0]?.type === "heading_open" && tokens[0].tag === "h1";
        tokens.splice(0, replace ? 3 : 0, ...heading);
    }
    const html = md.renderer.render(tokens, md.options, env);
    return { html, sections, changelog };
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

// A package release can occur in several workspace snapshots. Do not
// guess the newest one: it may pin different versions of the other members.
export function workspaceLinks(release, publication, workspaces, context, packages) {
    const candidates = [];
    for (const work of workspaces) {
        if (work.did !== publication.did) continue;
        for (const version of work.versions) {
            if (context && work.uri !== context.uri) continue;
            if (context?.version && context.version !== version.version) continue;
            const member = version.members.find(entry => entry.uri === publication.uri);
            if (!member || member.release.cid !== release.cid) continue;
            if (verifyMember(member, publication).release?.uri !== release.uri) continue;
            candidates.push({ work, version, member });
        }
    }
    const here = source(release);
    const exact = candidates.filter(({ version, member }) => {
        const workspace = source(version);
        return workspace && here && workspace.view + (member.path === "." ? "" : safePath(member.path) + "/") === here.view;
    });
    const matches = exact.length ? exact : candidates;
    if (matches.length !== 1) return null;
    const { work, version, member } = matches[0];
    return snapshotLinks(work, version, packages, member.path);
}

function memberPaths(version, path) {
    return version.members.filter(entry => {
        const prefix = safePath(entry.path);
        return prefix !== null && (!prefix || path.startsWith(prefix + "/"));
    });
}

function snapshotLinks(work, version, packages, directory) {
    const workspace = { uri: work.uri, version: version.version };
    return relative => {
        const [file, fragment] = relative.split("#", 2);
        const path = safePath(directory ? directory + "/" + file : file);
        let section;
        try { section = fragment && decodeURIComponent(fragment); } catch { return null; }
        if (!path) return null;
        // Resolve against the member path in this snapshot. Its pinned
        // package may have been published earlier, under a different path.
        if (path === "README.md" || path === "CHANGELOG.md") return { workspace, document: path, section };
        const members = memberPaths(version, path);
        if (members.length !== 1) return null;
        const [target] = members;
        const pkg = packages.get(target.uri);
        const pin = verifyMember(target, pkg).release;
        if (!pin) return null;
        const document = target.path === "." ? path : path.slice(safePath(target.path).length + 1);
        if (document !== "README.md" && document !== "CHANGELOG.md" && !document.endsWith(".qvr.md")) return null;
        return { workspace, pkg, pin, document, section };
    };
}

export async function reader(release, signal, fetcher = fetch) {
    const urls = source(release);
    if (!urls) throw new Error("No supported source host");
    const repo = urls.tangled && await repositoryDID(urls.tangled, fetcher, signal);
    const load = (path, bytes) => readText(fetcher, repo ? api + "temp.git.getBlob?" + new URLSearchParams({
        repo, ref: release.commit, path: decodeURIComponent((urls.root ? urls.root + "/" : "") + path),
    }) : urls.raw + path, signal, bytes);
    // A workspace has no package manifest. Only its two root documents and
    // the literate entry point of an external client are readable here.
    if (release.members) {
        const links = new Map([["README.md", ""], ["CHANGELOG.md", "CHANGELOG.md"]]);
        const client = path => /^examples\/([a-z_]\w*)\/src\/\1\.qvr\.md$/.test(path) ? path : null;
        const member = path => path.startsWith("packages/") || (!links.has(path) && memberPaths(release, path).length > 0);
        return {
            workspaceLinks: (work, _workspaces, _context, packages) => snapshotLinks(work, release, packages),
            async open(name, navigate) {
                const path = !name ? "README.md" : name === "CHANGELOG.md" ? name : client(name);
                if (!path) throw new Error("Unknown workspace document");
                const page = render(await load(path), path, links, urls.view, navigate, client, member);
                return { ...page, url: urls.view + path };
            },
        };
    }
    const manifest = await load("qvr.toml");
    const { paths, examples: prefix, catalog } = files(manifest, release);
    // Example modules are ordinary private source files. Follow links to them
    // without adding them to the list of modules a client can import.
    function example(path) {
        if (!path.startsWith(prefix)) return null;
        const file = path.slice(prefix.length);
        return /^[a-zA-Z_]\w*\.qvr\.md$/.test(file) ? "examples/" + file : null;
    }
    const links = new Map([["CHANGELOG.md", "CHANGELOG.md"]]);
    for (const [name, path] of paths) {
        links.set(path, name);
        if (name) links.set(path.slice(0, -3), name);
    }
    // Navigation reads Markdown only. The reader and import graph share
    // in-flight reads with it and can also fall back to a plain QVR file.
    const pending = new Map(), imports = new Map();
    function sourceText(path) {
        if (!pending.has(path)) pending.set(path, load(path).finally(() => pending.delete(path)));
        return pending.get(path);
    }
    async function file(name) {
        let path = name === "CHANGELOG.md" ? name : paths.get(name);
        if (!path && name.startsWith("examples/")) {
            const candidate = prefix + name.slice("examples/".length);
            if (example(candidate) === name) path = candidate;
        }
        if (!path) throw new Error("Unknown module");
        try {
            return { path, text: await sourceText(path) };
        } catch (error) {
            if (!path.endsWith(".qvr.md") || error.status !== 404) throw error;
            path = path.slice(0, -3);
            return { path, text: await sourceText(path) };
        }
    }

    let exampleFiles;
    const pages = new Map();
    function metadata(path, extract) {
        if (!pages.has(path)) pages.set(path, sourceText(path).then(extract)
            .catch(error => { if (error.status !== 404) pages.delete(path); throw error; }));
        return pages.get(path);
    }
    return {
        catalog,
        workspaceLinks: (publication, workspaces, context, packages) =>
            workspaceLinks(release, publication, workspaces, context, packages),
        destination: path => links.get(path) ?? example(path),
        async readme() { return readmeDescription(await load("README.md", 256_000)); },
        // The names of the release's example files, sorted; read once.
        examples() {
            exampleFiles ??= listExamples(urls, prefix, release.commit, repo, fetcher, signal)
                .catch(error => { exampleFiles = undefined; throw error; });
            return exampleFiles;
        },
        // Cache only the fields shown in navigation, never the source or body.
        moduleDescription(name) {
            if (!name || !paths.has(name)) return Promise.reject(new Error("Unknown module"));
            return metadata(paths.get(name), text => frontMatter(text).description);
        },
        example(name) {
            if (!EXAMPLE.test(name)) return Promise.reject(new Error("Unknown module"));
            return metadata(prefix + name + ".qvr.md", pageSummary);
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
