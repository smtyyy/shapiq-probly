"""Core imports remain usable when probly and neural-network backends are absent."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap


def test_public_imports_do_not_require_probly_torch_or_jax():
    code = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class MissingOptionalPackages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'probly', 'torch', 'jax', 'flax'}:
                    raise ModuleNotFoundError(fullname, name=fullname)
                return None

        sys.meta_path.insert(0, MissingOptionalPackages())
        import numpy as np
        import shapiq
        from shapiq.plot import member_plot
        from shapiq.probly import summarize_explanations
        assert 'shapiq_games' not in sys.modules
        explanation = shapiq.InteractionValues(
            {(0,): 1.0}, index="SV", n_players=1, min_order=1, max_order=1,
        )
        ax = member_plot({"a": explanation, "b": explanation})
        assert len(ax.collections) == 3
        try:
            summarize_explanations({"a": explanation})
        except ImportError as error:
            assert 'shapiq[probly]' in str(error), str(error)
        else:
            raise AssertionError('A summary must explain its missing dependency')
        import shapiq_games
        from shapiq_games.probly import ImageProblyGame, ProblyGame, ProblyPredictor, torch_cpu_context

        for name in ("ImageProblyGame", "ProblyGame", "ProblyPredictor", "torch_cpu_context"):
            assert not hasattr(shapiq_games, name)
        assert not any(name.split('.')[0] in {'probly', 'torch', 'jax', 'flax'} for name in sys.modules)
        try:
            ProblyPredictor(lambda x: x)(np.zeros((1, 1)))
        except ImportError as error:
            assert 'probly' in str(error).lower(), str(error)
        else:
            raise AssertionError('A default probly predictor must explain its missing dependency')
        """
    )
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
