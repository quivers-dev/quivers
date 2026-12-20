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

export function editButton(label) {
    const button = el("button", null, "qv-edit-button");
    button.type = "button";
    button.title = label;
    button.setAttribute("aria-label", label);
    button.setAttribute("aria-expanded", "false");
    const svgNS = "http://www.w3.org/2000/svg";
    const icon = document.createElementNS(svgNS, "svg");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("viewBox", "0 0 24 24");
    const pencil = document.createElementNS(svgNS, "path");
    pencil.setAttribute("d", "M4 20l4-1L20 7l-3-3L5 16l-1 4zM14.5 6.5l3 3");
    icon.append(pencil);
    button.append(icon);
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
