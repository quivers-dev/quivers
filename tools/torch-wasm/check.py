"""Compare browser execution against the existing QVR and PyTorch fixtures."""

import ast
import sys
from pathlib import Path

import blake3
import torch
from quivers import special
from quivers.dsl import loads


def check():
    """Run against the same files in the checkout and the worker file system."""
    if sys.platform == "emscripten":
        from quivers.core.relations.engine.arcweight_backend import arcweight_module

        # WORKERFS reads may request a whole page at the end of a file.
        # A range must end at EOF even when its neighbor starts mid-page.
        import quivers

        # Loading a current package needs no historical grammar checkout.
        from quivers.packages import load_package_file
        from quivers.cli.migrations import _vcs

        assert callable(load_package_file)
        try:
            _vcs._open_repo()
        except FileNotFoundError as error:
            assert "migration schema history is unavailable" in str(error)
        else:
            raise AssertionError("The default worker included migration history")

        with Path(quivers.__file__).open("rb") as stream:
            stream.seek(-1, 2)
            assert stream.read(8192) == b"\n"
            assert not stream.read(1)
        sysroot = Path(torch.__file__).parent / "_inductor/wasm/sysroot/include"
        assert (sysroot / "compat/arm_neon.h").stat().st_size > 0
        # A failed extension import must not turn this check into an optional skip.
        aw = arcweight_module()
        assert aw is not None
        fst = aw.Fst("tropical")
        src, dst = fst.add_states(2)
        fst.start = src
        fst.add_arc(src, 1, 1, 2.0, dst)
        fst.set_final(dst, 0.0)
        assert aw.shortest_distance(fst).tolist() == [0.0, 2.0]
        # The join planner calls HiGHS in the deployed runtime. The test
        # archive and its optional dependencies are absent in this worker.
        from scipy.optimize import linprog

        cover = linprog(
            [1, 1, 1],
            A_ub=[[-1, -1, 0], [-1, 0, -1], [0, -1, -1]],
            b_ub=[-1, -1, -1],
            method="highs",
        )
        assert cover.success and cover.fun == 1.5
        tests = Path("/tests")
        # Exercise the actual worker before scheduling the browser matrix.
        import runpy

        controls = runpy.run_path(str(tests / "_worker_stack.py"))
        controls["check_deferred_cleanup"]()
    else:
        tests = Path(__file__).resolve().parents[2] / "tests"
    sys.path.insert(0, str(tests / "qiec"))
    sys.path.insert(0, str(tests / "dsl/theories"))
    from _sources import BOOLEANS
    from tensor_example import SOURCE, case, reference

    program = loads(
        BOOLEANS
        + "\nview additive : Monoid -> Semiring\n  unit => zero\n  mul => plus\n"
    )
    obligations = program.theory_layer.views["additive"].obligations
    assert len(obligations) == 3
    for obligation in obligations:
        assert obligation.status == "established"
        assert obligation.checked_in == ("Booleans",)
        assert obligation.witness is not None
    assert blake3.blake3(b"").hexdigest() == (
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    )
    # Read the fixture without requiring pytest or the native CLI in the worker.
    suite = ast.parse((tests / "qiec/test_wasm.py").read_text())
    handler = next(
        ast.literal_eval(stmt.value)
        for stmt in suite.body
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "HANDLER"
    )
    value = loads(handler).run("mix", [-1.0, 2.0, 3.0], [1.0, 2.0, 5.0], 0.5).value
    torch.testing.assert_close(
        torch.as_tensor(value).double(),
        torch.tensor([1.0, 4.0, 17.0], dtype=torch.float64),
    )

    x = torch.tensor([0.25, 0.75], requires_grad=True)
    a = torch.full_like(x, 2.0)
    y = special.betainc(a, a, x)
    torch.testing.assert_close(y, x.square() * (3 - 2 * x))
    (dx,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(dx, 6 * x * (1 - x))

    sizes, data = case(5, 7, 4, 2, 5, 9)
    params = [t.requires_grad_() for t in data.values() if t.is_floating_point()]
    compiled = loads(SOURCE).compile_tensor("transform", static_arguments=sizes)
    actual = compiled(*data.values())
    expected = reference(data)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), params),
        torch.autograd.grad(expected.square().sum(), params),
    )
    print(
        f"Verified theories, hashing, effects, betainc, attention and {len(params)} gradients."
    )


check()
