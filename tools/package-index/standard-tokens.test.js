import assert from "node:assert/strict";
import { test } from "node:test";
import { standardTokens } from "./standard-tokens.js";

test("Python, JSON, and shell tokens use the docs palette and preserve character offsets", () => {
    const examples = [
        ["python", 'from copy import deepcopy\nname = "𝟙"\nvalue = 42\n',
            [["from", "k"], ["import", "k"], ['"𝟙"', "s"], ["42", "m"]]],
        ["json", '{"providers": ["core"], "offline": true}',
            [['"providers"', "na"], ['"core"', "s"], ["true", "kc"]]],
        ["bash", "python -m pip install -e '.[checkpoints]'\nqvr build --offline",
            [["'.[checkpoints]'", "s"]]],
    ];
    for (const [language, source, expected] of examples) {
        const spans = standardTokens(source, language);
        const tokens = spans.map(([start, end, style]) => [source.slice(start, end), style]);
        for (const token of expected) assert(tokens.some(value => value[0] === token[0] && value[1] === token[1]),
            JSON.stringify({ language, token, tokens }));
        let offset = 0;
        for (const [start, end] of spans) {
            assert(start >= offset && end > start && end <= source.length);
            offset = end;
        }
    }
    assert.deepEqual(standardTokens("qvr test", "text"), []);
});
