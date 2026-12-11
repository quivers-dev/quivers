import { createSyntax } from "./syntax.js";
import runtime from "web-tree-sitter/web-tree-sitter.wasm";
import grammar from "./build/qvr.wasm";

let parse;
self.onmessage = async ({ data: { id, source, operation } }) => {
    try {
        parse ??= createSyntax(new URL(grammar, import.meta.url).href, new URL(runtime, import.meta.url).href);
        self.postMessage({ id, result: (await parse)(source, operation) });
    } catch {
        self.postMessage({ id, error: true });
    }
};
