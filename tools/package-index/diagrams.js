import { createMermaid } from "mermaid";

const mermaid = createMermaid();
mermaid.initialize({
    startOnLoad: false,
    securityLevel: "stricter",
    output: { cssVariables: false },
});

let diagramId = 0;

function accessibleLabel(svg) {
    const root = new DOMParser().parseFromString(svg, "image/svg+xml").documentElement;
    const title = root.querySelector(":scope > title")?.textContent;
    const description = root.querySelector(":scope > desc")?.textContent;
    return [title, description].filter(Boolean).join(". ") || "Mermaid diagram";
}

export function renderDiagrams(content, signal) {
    if (signal.aborted || !content.isConnected) return;
    const diagrams = Array.from(content.querySelectorAll("[data-qv-mermaid]"), block => ({
        block,
        source: block.querySelector("code").textContent,
        id: "qv-package-diagram-" + ++diagramId,
    }));
    const body = document.body;
    let revision = 0;
    let theme;

    async function render() {
        if (!content.isConnected) {
            observer.disconnect();
            return;
        }
        const palette = body.dataset.mdColorScheme === "slate" ? "dark" : "default";
        if (palette === theme) return;
        theme = palette;
        const current = ++revision;
        for (const { block, source, id } of diagrams) {
            if (signal.aborted || current !== revision || !content.isConnected) return;
            try {
                const { svg, width, height } = await mermaid.render(id, source, { config: { theme: palette } });
                if (signal.aborted || current !== revision || !content.isConnected) return;
                // Publisher diagrams enter the page as images. The SVG and its
                // interactions never become part of the reader's document.
                const image = new Image();
                image.alt = accessibleLabel(svg);
                image.width = Math.ceil(width);
                image.height = Math.ceil(height);
                image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
                await image.decode();
                if (signal.aborted || current !== revision || !content.isConnected) return;
                block.replaceChildren(image);
                block.className = "qv-package-diagram";
            } catch {
                // Keep the source visible if this diagram could not render.
            }
        }
    }

    const observer = new MutationObserver(() => { void render(); });
    observer.observe(body, { attributeFilter: ["data-md-color-scheme"] });
    signal.addEventListener("abort", () => observer.disconnect(), { once: true });
    void render();
}
