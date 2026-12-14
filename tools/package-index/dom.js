export function el(tag, text, classes) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (classes) node.className = classes;
    return node;
}

export function initials(label) {
    const words = label.replace(/^@/, "").match(/[\p{L}\p{N}]+/gu) ?? [];
    if (label.startsWith("did:") || !words.length) return "?";
    return (words.length > 1 ? Array.from(words[0])[0] + Array.from(words[1])[0] :
        Array.from(words[0]).slice(0, 2).join("")).toUpperCase();
}
