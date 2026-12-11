// Run the same parser and ordered token rules as QvrLexer. The offsets in
// web-tree-sitter are UTF-16 code units, just like String.slice in the reader.
import { Parser, Language } from "web-tree-sitter";
import styles from "./build/styles.json" with { type: "json" };

const css = styles.context;
function compile(rules) {
    return rules.map(([style, names, parents, fields]) =>
        [style, new Set(names), new Set(parents), new Set(fields)]);
}
const identifier = compile(styles.identifier), leaf = compile(styles.leaf);

function classify(kind, text, parent, field) {
    const id = kind === "identifier";
    for (const [style, names, parents, fields] of id ? identifier : leaf) {
        if (names.size && !names.has(id ? text : kind)) continue;
        if (parents.size && !parents.has(parent)) continue;
        if (fields.size && !fields.has(field)) continue;
        return style;
    }
}

// These cases in QvrLexer._contextual_token_parts need more than one leaf.
function context(node, text, parent, field, add) {
    const dot = text.lastIndexOf(".");
    if (parent === "qiec_effect_request" && field === "target" && dot !== -1) {
        add(css.variable, text.slice(0, dot));
        add(css.punctuation, ".");
        add(css.function, text.slice(dot + 1));
        return true;
    }
    if (parent === "let_postfix" && field === "member") {
        const parts = text.split("."), member = parts.pop();
        for (const part of parts) {
            add(css.attribute, part);
            add(css.punctuation, ".");
        }
        let next = node.nextSibling;
        while (next?.isExtra) next = next.nextSibling;
        add(next?.type === "(" ? css.function : css.attribute, member);
        return true;
    }
    if (parent === "qiec_index_name" || parent === "qiec_type_name") {
        let owner = node.parent;
        while (owner && owner.type !== "interpretation_decl") owner = owner.parent;
        const carrier = owner?.childForFieldName("carrier");
        if (carrier && carrier.startIndex <= node.startIndex && node.startIndex < carrier.endIndex) {
            const entries = owner.childForFieldName("options")?.namedChildren ?? [];
            const mapped = entries.find(e => e.childForFieldName("key")?.text === "mapped");
            if (mapped?.childForFieldName("value")?.text === text) {
                add(css.parameter, text);
                return true;
            }
        }
    }
    if (parent === "option_entry" || parent === "pragma_entry") {
        const group = node.parent.parent, key = node.parent.childForFieldName("key")?.text;
        if ((group?.type === "lexicon_pragma" && key === "entry") ||
            (group?.type === "option_block" && group.parent?.type === "interpretation_decl" &&
                (key === "reindex" || key === "mapped"))) {
            add(field === "key" ? css.decorator : key === "mapped" ? css.parameter : css.function, text);
            return true;
        }
    }
    return false;
}

function tokens(tree, source) {
    const result = [];
    let offset = 0;
    function add(style, text) {
        if (text && style) result.push([offset, offset + text.length, style]);
        offset += text.length;
    }
    const cursor = tree.walk();
    try {
        do {
            while (cursor.gotoFirstChild()) { /* descend to a leaf */ }
            const node = cursor.currentNode;
            if (node.endIndex > node.startIndex) {
                offset = node.startIndex;
                const text = source.slice(offset, node.endIndex);
                const parent = node.parent?.type, field = cursor.currentFieldName;
                if (node.type !== "identifier" || !context(node, text, parent, field, add))
                    add(classify(node.type, text, parent, field), text);
                if (result.length > 20000) throw new Error("Too many tokens to display");
            }
            while (!cursor.gotoNextSibling()) if (!cursor.gotoParent()) return result;
        } while (true);
    } finally { cursor.delete(); }
}

// Restrict imports to the code that the literate loader would compile.
// scan_blocks exports its fence syntax and modes with the token rules.
const fence = new RegExp(styles.blocks.fence, "gms");
const marker = new RegExp(styles.blocks.marker);
const include = new RegExp("^" + styles.blocks.include + "$");

function moduleSource(text) {
    const blocks = [];
    for (const match of text.matchAll(fence)) {
        const { indent, body, example } = match.groups;
        if (example || include.test(body.trim())) continue;
        const previous = text.slice(text.lastIndexOf("\n", match.index - 2) + 1, match.index);
        const mode = marker.exec(previous.trim());
        if (mode && !styles.blocks.cumulative.includes(mode[1])) continue;
        blocks.push(body.split("\n").map(line =>
            (line.startsWith(indent) ? line.slice(indent.length) : line).trimEnd()).join("\n"));
    }
    return blocks.join("\n");
}

export async function createSyntax(grammar, runtime) {
    await Parser.init(runtime ? { locateFile: () => runtime } : undefined);
    const parser = new Parser();
    parser.setLanguage(await Language.load(grammar));
    return (source, operation) => {
        if (operation === "literate") source = moduleSource(source);
        const deadline = performance.now() + 1000;
        const tree = parser.parse(source, null, { progressCallback: () => performance.now() > deadline });
        if (!tree) {
            parser.reset();
            throw new Error("Incomplete parse");
        }
        try {
            if (operation === "imports" || operation === "literate") {
                const root = tree.rootNode;
                if (root.hasError) throw new Error("Incomplete module");
                return root.namedChildren.filter(n => n.type === "import_decl")
                    .map(n => n.childForFieldName("path")?.text).filter(Boolean);
            }
            return tokens(tree, source);
        } finally { tree.delete(); }
    };
}
