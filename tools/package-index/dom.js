export function el(tag, text, classes) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (classes) node.className = classes;
    return node;
}

export function timestamp(value) {
    const iso = new Date(value).toISOString();
    const time = el("time", iso.slice(0, 19).replace("T", " ") + " UTC");
    time.dateTime = iso;
    return time;
}

const icons = {
    pencil: "M4 20l4-1L20 7l-3-3L5 16l-1 4zM14.5 6.5l3 3",
    plus: "M5 12h14M12 5v14",
    move: "M10 4H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h5M9 12h12m-5-5 5 5-5 5",
    eye: "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12Zm13 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    tag: "M3 4a1 1 0 0 1 1-1h7l10 10-8 8L3 11Zm5 3.5a.5.5 0 1 1-1 0 .5.5 0 1 1 1 0",
    download: "M12 3v12m-5-5 5 5 5-5M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4",
    members: "M9 3h6v5H9zM3 16h6v5H3zm12 0h6v5h-6zM12 8v4m-6 4v-4h12v4",
};

export function iconAction(control, icon, label) {
    control.classList.add("qv-edit-button");
    control.setAttribute("aria-label", label);
    control.title = label;
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("viewBox", "0 0 24 24");
    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("d", icons[icon]);
    svg.append(path);
    control.replaceChildren(svg);
    return control;
}

export function editButton(label) {
    const button = iconAction(el("button"), "pencil", label);
    button.type = "button";
    button.setAttribute("aria-expanded", "false");
    return button;
}

export function initials(label) {
    const words = label.replace(/^@/, "").match(/[\p{L}\p{N}]+/gu) ?? [];
    if (label.startsWith("did:") || !words.length) return "?";
    return (words.length > 1 ? Array.from(words[0])[0] + Array.from(words[1])[0] :
        Array.from(words[0]).slice(0, 2).join("")).toUpperCase();
}

export function avatarIcon(label, source) {
    const fallback = el("span", initials(label), "qv-avatar");
    fallback.setAttribute("aria-hidden", "true");
    void source.then(avatar => {
        if (!avatar || !fallback.isConnected) return;
        const image = el("img", null, "qv-avatar");
        image.alt = "";
        image.referrerPolicy = "no-referrer";
        const blob = typeof avatar !== "string";
        const url = blob ? URL.createObjectURL(avatar) : avatar;
        image.onload = () => {
            fallback.replaceWith(image);
            if (blob) URL.revokeObjectURL(url);
        };
        image.onerror = () => { if (blob) URL.revokeObjectURL(url); };
        image.src = url;
    });
    return fallback;
}

export function facts(rows) {
    const list = el("dl", null, "qv-claim-facts");
    for (const [term, value] of rows) {
        if (value === undefined || value === "") continue;
        const detail = el("dd");
        detail.append(value);
        list.append(el("dt", term), detail);
    }
    return list;
}
