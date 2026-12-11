import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { test } from "node:test";
import { createSyntax } from "./syntax.js";

const parse = await createSyntax("./build/qvr.wasm");

test("browser spans reproduce QvrLexer and HtmlFormatter, including UTF-16 offsets", () => {
    const cases = [
        '#! A definition\nimport grammar as G\nobject Word : FinSet 2\n',
        'export deduction signature Chart\n    atoms S, span\n    rule a : span(I, K, S) |- span(I, K, S)\n',
        'test "𝟙 and <script>π</script>" =\n    expect 42 == 42\n',
        'program count : Word -> Score\n    let chart = parse(Copy, sentence)\n    score n = chart.goal_weight()\n    return n\n',
        'define x() : String !{} =\n    return "𝟙"\n',
        'expect false\n', 'import __proto__ as constructor\n', 'export deduction signature',
    ];
    const expected = JSON.parse(execFileSync("python", ["-c", `
import json, sys
from pygments.formatters.html import HtmlFormatter
from quivers.dsl.pygments_lexer import QvrLexer
style = HtmlFormatter()._get_css_classes
lexer = QvrLexer()
print(json.dumps([[(style(t), part) for _, t, part in lexer.get_tokens_unprocessed(code)
                   if part and style(t)] for code in json.load(sys.stdin)]))
`], { input: JSON.stringify(cases), encoding: "utf8" }));
    for (const [i, text] of cases.entries()) {
        const actual = parse(text, "tokens").map(([from, to, style]) => [style, text.slice(from, to)]);
        assert.deepEqual(actual, expected[i], text);
    }
});

test("the import graph excludes example code, noncumulative blocks, comments and strings", () => {
    const fence = "```";
    const text = ["# import ignored", "", fence + "qvr", "# import skipped",
        "import inside.one as A", fence, "", "<!-- compile: standalone -->",
        fence + "qvr", "import skipped", fence, "", fence + "qvr example [numbers=float64]",
        "import skipped", fence, "", "<!-- compile: false, because illustrative -->",
        fence + "qvr", "import skipped", fence, "", "<!-- compile: cumulative -->",
        "    " + fence + "qvr", "    import inside.two (A, B)", "    " + fence,
        fence + "qvr", 'define x() : String !{} =', '    return "import skipped"', fence,
    ].join("\n");
    assert.deepEqual(parse(text, "literate"), ["inside.one", "inside.two"]);
    assert.deepEqual(parse("import inside.one hiding (A)\nopen inside.one\n", "imports"), ["inside.one"]);
    assert.throws(() => parse("import \n", "imports"), /Incomplete/);
});
