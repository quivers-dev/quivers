export function el(tag, text, classes) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (classes) node.className = classes;
    return node;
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
