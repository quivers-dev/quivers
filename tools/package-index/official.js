// What an index makes official. A grant names a standalone package or a
// workspace; a granted workspace makes each package its releases list official.
import { lineages } from "./provenance.js";

// The standing of every official package and workspace, by URI. An entry keeps
// its grant's status, and a member's entry names the workspace that lists it.
export function officialStanding(grants, workspaceGrants, workspaces, successions = []) {
    const packages = new Map([...grants].map(([uri, { status }]) => [uri, { status }]));
    const granted = new Map();
    const { byURI } = lineages([...workspaces.values()], successions, "workspace");
    for (const [uri, { status }] of workspaceGrants) {
        // A workspace that moved keeps its name under its current publisher.
        const head = byURI.get(uri)?.head.uri ?? uri;
        granted.set(uri, { status });
        granted.set(head, { status });
        for (const release of workspaces.get(head)?.versions ?? [])
            for (const member of release.members) packages.set(member.uri, { status, workspace: head });
    }
    return { packages, workspaces: granted };
}

export function standingLabel(status) {
    return status === "active" ? "Official" : status ? "Official · " + status : "Community";
}

// The name a reference gives a publication: an official one by its own name,
// any other under its publisher's handle or DID.
export function installName(item, status, publisher) {
    return status ? item.name : "@" + publisher + "/" + item.name;
}
