export function el(tag, text, classes) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (classes) node.className = classes;
    return node;
}
