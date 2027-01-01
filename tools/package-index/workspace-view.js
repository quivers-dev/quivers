import { el, packageLabel, timestamp } from "./dom.js";
import { standingLabel } from "./official.js";

export function workspaceRows(items, { open, publisherLink, standing }) {
    const list = el("ul", null, "qv-catalog qv-workspace-list");
    for (const item of items) {
        const release = item.versions[0];
        const row = el("li", null, "qv-workspace-row");
        const main = el("div", null, "qv-list-main");
        const heading = el("div", null, "qv-list-heading");
        const name = open(item, release);
        name.className = "qv-workspace-title";
        heading.append(name, publisherLink(item.did));
        main.append(heading);
        if (item.description) main.append(el("p", item.description));
        const details = el("div", null, "qv-list-meta");
        const count = release.members.length;
        const status = standing(item.uri);
        details.append(el("span", release.version, "qv-version"),
            el("span", standingLabel(status), status ? "qv-granted" : ""),
            el("span", count + (count === 1 ? " member" : " members")));
        row.append(main, details);
        list.append(row);
    }
    return list;
}

export function verifyMember(member, item) {
    if (!item) return { unavailable: true };
    if (item.uri !== member.uri || item.cid !== member.cid) return { mismatch: true };
    const release = item.versions.find(version => version.version === member.version);
    if (!release) return { unavailable: true };
    if (release.uri !== member.release.uri || release.cid !== member.release.cid) return { mismatch: true };
    return { release };
}

export function workspaceRelease(item, release, options) {
    const page = el("article", null, "qv-workspace");
    page.dataset.release = release.uri;
    const header = el("header", null, "qv-workspace-head");
    const title = el("div");
    const heading = el("h1", item.displayName || item.name);
    heading.tabIndex = -1;
    title.append(heading, el("span", options.standing, options.official ? "qv-granted" : "qv-standing"), " · ",
        options.publisherLink(item.did));
    if (item.displayName && item.displayName !== item.name) title.append(el("code", item.name));
    const label = el("label", "Workspace version");
    const select = el("select");
    for (const version of item.versions) {
        const option = el("option", version.version);
        option.value = version.version;
        option.selected = release.version === version.version;
        select.append(option);
    }
    select.onchange = () => options.changeVersion(select.value);
    label.append(select);
    header.append(title, label);
    if (item.description) header.append(el("p", item.description, "qv-workspace-description"));
    const disclosure = el("details", null, "qv-release");
    disclosure.open = Boolean(options.sourcesOpen);
    const body = el("div", null, "qv-release-body");
    const sources = el("section", null, "qv-release-history");
    const links = el("div", null, "qv-release-links");
    links.append(options.anchor("Source repository", release.git));
    if (release.documentation) links.append(options.anchor("Release documentation", release.documentation));
    const pins = el("dl", null, "qv-release-pins");
    const commit = el("dd");
    commit.append(el("code", release.commit));
    pins.append(el("dt", "Commit"), commit);
    if (release.createdAt) {
        const published = el("dd");
        published.append(timestamp(release.createdAt));
        pins.append(el("dt", "Published"), published);
    }
    sources.append(el("h3", "Source"), links, pins);
    body.append(sources);
    if (options.provenance) body.append(options.provenance);
    disclosure.append(el("summary", "Dependencies and source"), body);
    page.append(options.anchor("‹ Workspaces", "?view=workspaces"), header, options.install, disclosure);
    if (options.provenance) {
        // The workspace graph draws the claims above as edges between
        // workspace releases, and the pinned members on request.
        const toggle = el("details", null, "qv-workspace-graph");
        toggle.append(el("summary", "Workspace graph"), el("div"));
        // Opening the details, by the reader or here, fires its toggle event.
        toggle.ontoggle = () => {
            options.toggleGraph(toggle.open);
            if (toggle.open) void options.graph(toggle.lastElementChild);
        };
        toggle.open = Boolean(options.graphOpen);
        page.append(toggle);
    }
    page.append(options.navigation);
    if (options.documentFirst) page.append(options.article);
    page.append(el("h2", "Members"));

    const list = el("ul", null, "qv-members");
    for (const member of release.members) {
        const row = el("li", null, "qv-member");
        const pkg = options.packageRecord(member.uri);
        const { release: pinned, mismatch } = verifyMember(member, pkg);
        // A member whose record is gone has no page to open and no release to add.
        if (!pinned && !mismatch && options.read) continue;
        const name = pinned ? options.memberLink(member, item, release) : el("strong");
        name.replaceChildren(packageLabel(member.name));
        const identification = el("span", null, "qv-member-id");
        identification.append(name, el("span", member.version, "qv-version"));
        const path = el("code", member.path, "qv-member-path");
        row.append(identification, path);
        const description = pinned && options.summary(pkg, pinned);
        if (description) row.append(el("p", description, "qv-member-description"));
        const note = mismatch ? "Record pin mismatch" : pinned?.yanked ? "Yanked version" :
            !pinned ? options.finished ? "Version unavailable" : "Checking version…" : "";
        if (note) row.append(el("small", note, "qv-member-note"));
        else row.append(options.memberInstall(member));
        list.append(row);
    }
    page.append(list);
    if (!options.documentFirst) page.append(options.article);
    return page;
}
