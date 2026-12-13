import Prism from "prismjs/components/prism-core.js";
import "prismjs/components/prism-python.js";
import "prismjs/components/prism-json.js";
import "prismjs/components/prism-bash.js";

// The docs theme uses Pygments token classes, including in its dark code panels.
const styles = {
    boolean: "kc", builtin: "nb", "class-name": "nc", comment: "c1", constant: "kc",
    decorator: "nd", function: "nf", keyword: "k", number: "m", operator: "o",
    property: "na", punctuation: "p", regex: "sr", string: "s", "triple-quoted-string": "sd",
    variable: "nv",
};

export function standardTokens(source, language) {
    if (!["python", "json", "bash"].includes(language) || source.length > 65_536) return [];
    const spans = [];
    let offset = 0;
    function append(token, style) {
        if (typeof token === "string") {
            const end = offset + token.length;
            if (style && end > offset) spans.push([offset, end, style]);
            offset = end;
        } else if (Array.isArray(token)) {
            for (const child of token) append(child, style);
        } else {
            const primary = styles[token.type];
            const alias = [token.alias].flat().map(item => styles[item]).find(Boolean);
            append(token.content, primary || alias || style);
        }
    }
    append(Prism.tokenize(source, Prism.languages[language]));
    return spans;
}
