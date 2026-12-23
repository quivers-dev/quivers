"""The `quote_string` primitive writes a string as an injective literal.

A deduction renders an item to compare it with another and to key its
learned weights, writing a string field through ``quote_string``: the
string between double quotes, each backslash and double quote escaped.
The rendering is injective only if a quoted string can be read back from
any text that follows it, which the property tests below check over
generated strings (quotes, backslashes, newlines and non-ASCII included).
Every QIEC runtime tables the primitive, and each one is run here on the
same strings and must agree with the reference machine byte for byte.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

import quivers.transpile as transpile_package
from quivers.qiec.primitives import IMPLEMENTATIONS, PRIMITIVES
from quivers.qiec.types import STRING
from tests.transpile._tools import require_scheme, require_tool

RUNTIMES = Path(transpile_package.__file__).resolve().parent

#: The strings every runtime is run on: the escaped characters alone and
#: together, line breaks, non-ASCII text, and the empty string.
SAMPLES = (
    "",
    "a",
    'say "hi"',
    "back\\slash",
    '\\"',
    '"\\',
    "line\nbreak",
    "tab\there",
    "héllo",
    "語",
    "emoji 🙂",
    "a','b",
    '""',
)

#: The separator between the results a runtime prints; no sample holds it.
SEPARATOR = "\x01"


def quote(text: str) -> str:
    """The reference machine's ``quote_string``.

    Parameters
    ----------
    text : str
        The string.

    Returns
    -------
    str
        The literal.
    """
    signature = PRIMITIVES["quote_string"]
    assert signature.parameters == (STRING,) and signature.result == STRING
    written = IMPLEMENTATIONS["quote_string"](None, text)
    assert isinstance(written, str)
    return written


def read_quoted(text: str) -> tuple[str, int]:
    """Read one quoted string from the start of a text.

    Parameters
    ----------
    text : str
        Text that starts with a quoted string.

    Returns
    -------
    tuple[str, int]
        The string and the index just past its closing quote.
    """
    assert text[0] == '"'
    out: list[str] = []
    index = 1
    while text[index] != '"':
        if text[index] == "\\":
            index += 1
        out.append(text[index])
        index += 1
    return "".join(out), index + 1


@given(st.text(), st.text())
def test_a_quoted_string_is_read_back_from_any_continuation(
    text: str, rest: str
) -> None:
    """Prefix freedom: the literal ends at its own closing quote, whatever
    follows, so a rendering that writes strings among other text is
    injective.

    Mutation caught: an escape dropped for the backslash or the quote.
    """
    literal = quote(text)
    assert read_quoted(literal + rest) == (text, len(literal))


@given(st.text(), st.text())
def test_two_strings_quote_alike_exactly_when_equal(left: str, right: str) -> None:
    assert (quote(left) == quote(right)) == (left == right)


def test_strings_that_would_collide_unescaped_render_apart() -> None:
    """Under a rendering that only wrapped strings in quotes, the two pairs
    below would both read ``"a","b","c"``; quoting keeps them apart.
    """
    first = quote('a","b') + "," + quote("c")
    second = quote("a") + "," + quote('b","c')
    assert '"' + 'a","b' + '","' + "c" + '"' == '"' + "a" + '","' + 'b","c' + '"'
    assert first != second


def test_the_reference_machine_escapes_exactly_two_characters() -> None:
    assert quote('a"b\\c\nd') == '"a\\"b\\\\c\nd"'
    assert quote("語") == '"語"'


def _extract(runtime: str, pattern: str) -> str:
    """The source of one runtime's ``quote_string`` helper.

    Parameters
    ----------
    runtime : str
        The runtime file's name.
    pattern : str
        A regular expression matching the helper's definition.

    Returns
    -------
    str
        The definition.
    """
    found = re.search(pattern, (RUNTIMES / runtime).read_text(), re.DOTALL)
    assert found is not None, runtime
    return found.group(0)


def _run(command: list[str], program: str, suffix: str, tmp_path: Path) -> list[str]:
    """Run a program over the samples and split its printed results.

    Parameters
    ----------
    command : list[str]
        The interpreter and its flags.
    program : str
        The program's text.
    suffix : str
        The program file's extension.
    tmp_path : Path
        A scratch directory.

    Returns
    -------
    list[str]
        One printed result per sample.
    """
    script = tmp_path / f"quote{suffix}"
    script.write_text(program, encoding="utf-8")
    done = subprocess.run(
        [*command, str(script)], capture_output=True, check=True, timeout=300
    )
    return done.stdout.decode("utf-8").split(SEPARATOR)[:-1]


def _literal(text: str, dollar: bool = False) -> str:
    """Write a sample as a double-quoted literal of a C-like language.

    Parameters
    ----------
    text : str
        The sample.
    dollar : bool
        Whether ``$`` is escaped too, as Julia interpolates it.

    Returns
    -------
    str
        The literal.
    """
    body = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    if dollar:
        body = body.replace("$", "\\$")
    return f'"{body}"'


EXPECTED = [quote(text) for text in SAMPLES]


def test_the_python_runtime_agrees() -> None:
    helper = _extract(
        "runtime_qiec.py", r"def _qvr_qiec_quote_string\(text\):.*?\+ '\"'\n"
    )
    namespace: dict[str, object] = {}
    exec(helper, namespace)
    function = namespace["_qvr_qiec_quote_string"]
    assert callable(function)
    assert [function(text) for text in SAMPLES] == EXPECTED


def test_the_javascript_runtime_agrees(tmp_path: Path) -> None:
    helper = _extract("runtime_qiec.js", r"var _qvr_qiec_quote_string = .*?\n};\n")
    calls = "".join(
        f'process.stdout.write(_qvr_qiec_quote_string({_literal(text)}) + "\\u0001");\n'
        for text in SAMPLES
    )
    printed = _run([require_tool("node")], helper + calls, ".js", tmp_path)
    assert printed == EXPECTED


def test_the_julia_runtime_agrees(tmp_path: Path) -> None:
    helper = _extract("runtime_qiec.jl", r"_qvr_qiec_quote_string\(text\) = [^\n]*\n")
    calls = "".join(
        f'print(_qvr_qiec_quote_string({_literal(text, dollar=True)}), "\\x01")\n'
        for text in SAMPLES
    )
    printed = _run(
        [require_tool("julia"), "--startup-file=no"], helper + calls, ".jl", tmp_path
    )
    assert printed == EXPECTED


def test_the_scheme_runtime_agrees(tmp_path: Path) -> None:
    helper = _extract(
        "runtime_qiec.scm", r"\(define \(_qvr-qiec-quote-string text\).*?\"\\\"\"\)\)\n"
    )
    calls = "".join(
        f"(display (_qvr-qiec-quote-string {_literal(text)}))"
        "(display (integer->char 1))\n"
        for text in SAMPLES
    )
    printed = _run([require_scheme(), "--script"], helper + calls, ".ss", tmp_path)
    assert printed == EXPECTED


def test_every_runtime_tables_the_primitive() -> None:
    entries = {
        "runtime_qiec.py": '"quote_string": _qvr_qiec_quote_string',
        "runtime_qiec.js": "quote_string: function(a)",
        "runtime_qiec.jl": '"quote_string" => _qvr_qiec_quote_string',
        "runtime_qiec.scm": '(cons "quote_string" _qvr-qiec-quote-string)',
    }
    for runtime, entry in entries.items():
        assert entry in (RUNTIMES / runtime).read_text(), runtime
