// An open supported code listing or module graph loads the worker.
// A failed parse leaves the escaped source intact.
export function syntaxClient(signal) {
    const pending = new Map();
    let worker, next = 0, unavailable = false;
    function stop() {
        unavailable = true;
        worker?.terminate();
        worker = null;
        for (const request of pending.values()) request.reject(new Error("Parser unavailable"));
        pending.clear();
    }
    signal.addEventListener("abort", stop, { once: true });
    return async (source, operation) => {
        signal.throwIfAborted();
        if (unavailable) throw new Error("Parser unavailable");
        if (!worker) {
            worker = new Worker(new URL("./syntax-worker.js", import.meta.url), { type: "module" });
            worker.onerror = worker.onmessageerror = stop;
            worker.onmessage = ({ data: { id, result, error } }) => {
                const request = pending.get(id);
                pending.delete(id);
                if (error) request.reject(new Error("Unable to parse source"));
                else request.resolve(result);
            };
        }
        return new Promise((resolve, reject) => {
            const id = next++;
            pending.set(id, { resolve, reject });
            worker.postMessage({ source, operation, id });
        });
    };
}

export async function highlight(content, parse) {
    for (const code of content.querySelectorAll(".qv-source[data-language] pre > code")) {
        if (!content.isConnected) return;
        const source = code.textContent;
        try {
            const language = code.closest("[data-language]").dataset.language;
            const spans = await parse(source, language === "qvr" ? "tokens" : "tokens:" + language);
            if (!content.isConnected) return;
            const fragment = document.createDocumentFragment();
            let offset = 0;
            for (const [start, end, style] of spans) {
                if (start > offset) fragment.append(source.slice(offset, start));
                const span = document.createElement("span");
                span.className = style;
                span.textContent = source.slice(start, end);
                fragment.append(span);
                offset = end;
            }
            fragment.append(source.slice(offset));
            code.replaceChildren(fragment);
        } catch { /* The original source remains readable. */ }
    }
}
