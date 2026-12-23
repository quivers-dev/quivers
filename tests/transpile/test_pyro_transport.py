"""Browser comparisons run the pinned Pyro trace driver in an isolated scope."""

import json
import random

import pytest


@pytest.mark.parametrize("fail", [False, True])
def test_pyro_comparisons_restore_the_callers_state(tmp_path, fail):
    import numpy as np
    import pyro
    import torch

    from tests.transpile._docker import _browser_pyro

    source = """
pyro.set_rng_seed(194)
torch.set_default_dtype(torch.float64)
def model():
    assert "outer" not in pyro.get_param_store()
    pyro.param("inner", torch.tensor(0.5))
    return pyro.sample("x", pyro.distributions.Normal(0., 1.))
"""
    if fail:
        source += 'raise ValueError("probe failure")'
    (tmp_path / "source.py").write_text(source)
    (tmp_path / "points.json").write_text(json.dumps([{"params": {"x": 0.0}}]))
    with pyro.get_param_store().scope():
        original = pyro.param("outer", torch.tensor(1.0))
        state = pyro.util.get_rng_state()
        dtype = torch.get_default_dtype()
        if fail:
            with pytest.raises(RuntimeError, match="probe failure"):
                _browser_pyro(tmp_path)
        else:
            _browser_pyro(tmp_path)
            result = json.loads((tmp_path / "result.json").read_bytes())
            assert result["log_densities"] == pytest.approx([-0.91893853])
        assert pyro.param("outer") is original
        assert "inner" not in pyro.get_param_store()
        assert torch.get_default_dtype() == dtype
        assert torch.equal(torch.get_rng_state(), state["torch"])
        assert random.getstate() == state["random"]
        np.testing.assert_equal(np.random.get_state(), state["numpy"])
