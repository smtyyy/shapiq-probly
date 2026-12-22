"""Small synthetic repositories, analyzed without importing their code."""

from __future__ import annotations

import argparse
import json
import textwrap
from typing import TYPE_CHECKING

import pytest

from .. import cli, queries
from ..analysis import analyze
from ..phases import classify

if TYPE_CHECKING:
    from pathlib import Path


class TestAnalysis:
    """Preserve the distinction between static references, uses and declarations."""

    @pytest.fixture(autouse=True)
    def _prepare(self, tmp_path: Path) -> None:
        self.root = tmp_path

    def _put(self, rel: str, source: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(source).lstrip("\n"), encoding="utf-8")

    def test_decorated_definition_keeps_declaration_and_source_range(self) -> None:
        """Declaration links and source ranges preserve decorator positions."""
        self._put(
            "src/item.py",
            """
            class Item:
                @property
                def score(self):
                    return 0
        """,
        )
        self._index()
        score = self.lookup["item.Item.score"]
        assert score["property"]
        assert (score["start"], score["line"], score["end"]) == (2, 3, 4)

    def _index(self) -> None:
        self.graph = analyze({"probly": self.root})
        self.nodes = self.graph["nodes"]
        self.files = self.graph["files"]
        self.lookup = {n["q"]: n for n in self.nodes}
        self.links = [
            (self.nodes[a]["q"], self.nodes[b]["q"], typ, line)
            for a, b, typ, line in self.graph["edges"]
        ]
        self.refs = [
            (self.nodes[n]["q"], self.files[f]["path"], line) for n, f, line in self.graph["refs"]
        ]
        for i, n in enumerate(self.nodes):
            assert i == n["id"]
            assert n["line"] >= 1
            assert n["line"] <= n["end"]
            assert n["end"] <= max(1, len(self.files[n["file"]]["source"].splitlines()))
            if n["parent"] is not None:
                assert n["parent"] in range(len(self.nodes))
        json.dumps(self.graph, allow_nan=False)

    def test_definitions_and_aliases(self) -> None:
        """Follow imports, re-exports and inherited calls without importing code."""
        self._put(
            "src/demo/__init__.py",
            """
            from .core import Runner
            Alias = Runner
            __all__ = ["Runner", "Alias"]
        """,
        )
        self._put(
            "src/demo/core.py",
            """
            from abc import ABC, abstractmethod
            class Base[T](ABC):
                @abstractmethod
                def run(self, x: T): ...
                def ping(self): return 1
            class Runner(Base[int]):
                def run(self, x: int = 0) -> int:
                    def _nested():
                        return self.ping()
                    return _nested() + super().ping()
            async def _outer():
                class Private:
                    async def _inner(self): pass
            raise RuntimeError("never import")
        """,
        )
        self._put(
            "src/demo/client.py",
            """
            import demo as d
            from . import Alias as Renamed
            def explain():
                obj = Renamed()
                return obj.run() + d.Runner().ping()
        """,
        )
        self._put(
            "tests/test_demo.py",
            """
            from demo import Alias
            def test_run():
                assert Alias().run()
        """,
        )
        self._put("examples/show.py", "import demo as d\nd.Alias().ping()\n")
        self._put("docs/tutorial.rst", "Example\n=======\n:class:`~demo.Runner`\n")
        self._put("src/demo/config.yml", "name: example\n")
        self._index()
        assert self.lookup["demo.core.Base"]["abstract"]
        assert self.lookup["demo.core.Base.run"]["abstract"]
        assert not self.lookup["demo.core.Runner"]["abstract"]
        assert self.lookup["demo.core.Runner.run"]["sig"] == "def run(self, x: int=0) -> int"
        assert self.lookup["demo.core.Runner.run._nested"]["kind"] == "function"
        assert self.lookup["demo.core._outer.Private._inner"]["kind"] == "method"
        assert ("demo", "demo.core.Runner", "reexport", 2) in self.links
        assert self.lookup["demo.core.Runner"]["aliases"] == ["demo.Alias", "demo.Runner"]
        assert ("demo.core.Runner", "demo.core.Base", "inherit", 6) in self.links
        assert ("demo.core.Runner.run", "demo.core.Base.ping", "call", 10) in self.links
        assert ("demo.core.Runner.run._nested", "demo.core.Base.ping", "call", 9) in self.links
        assert ("demo.client.explain", "demo.core.Runner.run", "call", 5) in self.links
        assert ("demo.client.explain", "demo.core.Base.ping", "call", 5) in self.links
        assert ("demo.core.Runner.run", "tests/test_demo.py", 3) in self.refs
        assert ("demo.core.Base.ping", "examples/show.py", 2) in self.refs
        assert ("demo.core.Runner", "docs/tutorial.rst", 3) in self.refs
        assert "src/demo/config.yml" in [f["path"] for f in self.files if f["role"] == "other"]
        assert self.graph == analyze({"probly": self.root})

    def test_unknown_dynamic_dispatch_and_shadowing(self) -> None:
        """A hidden local binding must not produce an edge to a global function."""
        self._put(
            "src/demo.py",
            """
            def compute(): pass
            def run(compute, obj):
                compute()
                obj.compute()
                [compute() for compute in obj]
                fn = compute if obj else obj.compute
                fn()
            def caller():
                return compute()
        """,
        )
        self._index()
        assert not any(src == "demo.run" for src, *_ in self.links)
        assert self.lookup["demo.run"]["unresolved"] == [
            ["compute", 3],
            ["obj.compute", 4],
            ["compute", 5],
            ["fn", 7],
        ]
        assert ("demo.caller", "demo.compute", "call", 9) in self.links

    def test_overloads_and_repeat_definitions(self) -> None:
        """Keep repeated definitions distinct and resolve overloads to their implementation."""
        self._put(
            "src/demo.py",
            """
            from typing import overload, Protocol
            class P(Protocol): pass
            @overload
            def run(x: int): ...
            @overload
            def run(x: str): ...
            def run(x): return x
            def _(): pass
            def _(): pass
            run(1)
            _()
        """,
        )
        self._index()
        assert self.lookup["demo.P"]["abstract"]
        assert len([n for n in self.nodes if n["name"] == "_"]) == 2
        assert [self.nodes[b]["line"] for _, b, t, _ in self.graph["edges"] if t == "call"] == [7]
        assert ["_", 11] in self.lookup["demo"]["unresolved"]

    def test_native_includes_and_binding(self) -> None:
        """A Python extension entry can link to its unique C++ definition."""
        self._put("src/demo/__init__.py", "from .cext import show\nshow()")
        self._put(
            "src/demo/cext/cext.cc",
            """
            #include "../common.hpp"
            static PyMethodDef methods[] = {
                {"show", kernel, METH_VARARGS, "Run kernel."},
                // {"old", kernel, METH_VARARGS, "Stale reference."},
            };
        """,
        )
        self._put(
            "src/demo/common.hpp",
            """
            // static void unparsed() { }
            static PyObject *kernel(PyObject *self, PyObject *args)
            {
                return PyUnicode_FromString("}");
            }
        """,
        )
        self._index()
        assert ("demo.cext", "demo.common.kernel", "binding", 3) in self.links
        assert ("demo.cext", "demo.common.kernel", "binding", 4) not in self.links
        assert ("demo", "demo.common.kernel", "call", 2) in self.links
        assert "demo.common.unparsed" not in self.lookup
        assert self.lookup["demo.common.kernel"]["end"] == 5

    def test_bad_file_and_notebook(self) -> None:
        """Report syntax errors without publishing notebook output."""
        self._put("src/testlib/__init__.py", "def useful(): pass\n")
        self._put("src/testlib/broken.py", "def :\n")
        self._put(
            "examples/sample.ipynb",
            json.dumps(
                {
                    "cells": [
                        {
                            "cell_type": "code",
                            "source": ["from testlib import useful\n", "useful()"],
                            "outputs": ["do not embed"],
                        },
                    ]
                }
            ),
        )
        self._index()
        assert self.files[self.lookup["testlib.broken"]["file"]]["error"] != ""
        assert ("testlib.useful", "examples/sample.ipynb", 3) in self.refs
        assert "do not embed" not in json.dumps(self.graph)

    def test_registration_is_not_a_call_and_docs_keep_line_offsets(self) -> None:
        """Distinguish dispatch registrations from calls and preserve source offsets."""
        self._put(
            "src/demo/__init__.py",
            """
            def measure(x):
                def local(): pass
            @measure.register(float)
            def special(x): pass
            def app():
                measure.local()
                return measure(0) + measure(1)
        """,
        )
        self._put(
            "docs/howto.rst",
            """
            Code
            ====
            .. code-block:: python

                from demo import measure as score
                score(2.0)
        """,
        )
        self._index()
        assert ("demo.special", "demo.measure", "register", 3) in self.links
        assert ("demo.measure", "demo.special", "call", 3) not in self.links
        assert self.lookup["demo.app"]["unresolved"] == [["measure.local", 6]]
        assert self.links.count(("demo.app", "demo.measure", "call", 7)) == 2
        assert ("demo.measure", "docs/howto.rst", 6) in self.refs

    def test_multiple_inheritance_and_slots(self) -> None:
        """Respect known method resolution order and abstract slot overrides."""
        self._put(
            "src/demo.py",
            """
            from abc import ABC, abstractmethod
            from dataclasses import dataclass, field
            class Base(ABC):
                @abstractmethod
                def run(self): pass
            class Left(Base): pass
            class Right(Base):
                def run(self): return 42
            class Together(Left, Right):
                def check(self): return self.run() + super().run()
            class Facade:
                @abstractmethod
                def choose(self): raise NotImplementedError()
            class Data(ABC):
                @property
                @abstractmethod
                def array(self): pass
            @dataclass(slots=True)
            class Concrete(Data):
                array: list = field()
            class Incomplete(Data):
                array: list
            class First(Right, External):
                def check(self): return super().run()
            class Opaque(External, Right):
                def check(self): return super().run()
        """,
        )
        self._index()
        for cls in ["Base", "Left", "Data", "Incomplete"]:
            assert self.lookup["demo." + cls]["abstract"]
        for cls in ["Together", "Right", "Facade", "Concrete"]:
            assert not self.lookup["demo." + cls]["abstract"]
        assert self.lookup["demo.Facade.choose"]["abstract"]
        assert self.links.count(("demo.Together.check", "demo.Right.run", "call", 10)) == 2
        assert ("demo.First.check", "demo.Right.run", "call", 24) in self.links
        assert ["super().run", 26] in self.lookup["demo.Opaque.check"]["unresolved"]

    def test_usage_preserves_negative_examples(self) -> None:
        """Imports and expected exceptions are different from successful usage examples."""
        self._put("src/demo/__init__.py", "def score(x): return x")
        self._put(
            "tests/test_score.py",
            """
            from demo import score
            with pytest.raises(TypeError):
                score(None)
            score(
                0.1
            )
        """,
        )
        self._index()
        sites = [(line, end, negative) for _, _, line, end, negative in self.graph["usage"]]
        assert sites == [(3, 3, True), (4, 6, False)]
        assert ("demo.score", "tests/test_score.py", 1) in self.refs

    def test_sphinx_and_demo_references(self) -> None:
        """Resolve Sphinx links, runnable snippets and textual mentions in demo files."""
        self._put("src/demo/__init__.py", "from .core import score")
        self._put("src/demo/core.py", "def score(x): return x")
        self._put(
            "docs/source/guide.rst",
            """
            .. currentmodule:: demo
            .. autosummary::
               :nosignatures:

               score

            :func:`risk <score>`
            .. jupyter-execute::
               :hide-code:

               from demo import score as risk
               risk(0.5)
        """,
        )
        self._put("docs/source/demos/one/assets/demo.js", "// demo.score(0.5)")
        self._put("docs/tutorial.md", "```python\nfrom demo import score\nscore(1)\n```")
        self._index()
        for line in (5, 7, 11, 12):
            assert ("demo.core.score", "docs/source/guide.rst", line) in self.refs
        assert ("demo.core.score", "docs/source/demos/one/assets/demo.js", 1) in self.refs
        sites = sorted((self.files[f]["path"], line) for _, f, line, _, _ in self.graph["usage"])
        assert sites == [("docs/source/guide.rst", 12), ("docs/tutorial.md", 3)]

    def test_experiment_notebooks_keep_their_role_in_queries(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Show notebooks as experiments while preserving nested tests and gallery examples."""
        self._put("src/demo/__init__.py", "def score(): pass")
        source = "from demo import score\nscore()"
        self._put("examples/show.py", source)
        self._put("experiments/tests/test_score.py", source)
        self._put(
            "experiments/demo/run.ipynb",
            json.dumps({"cells": [{"cell_type": "code", "source": source}]}),
        )
        self._index()
        monkeypatch.setattr(queries, "load", lambda _: {**self.graph, "basis": "fixture"})
        parser = argparse.ArgumentParser()
        cli.configure(parser)
        cli.run(self.root, parser.parse_args(["grep", "score()"]))
        results = json.loads(capsys.readouterr().out)["items"]
        notebook = next(hit for hit in results if hit["path"].endswith(".ipynb"))
        assert (notebook["role"], notebook["cell"], notebook["cell_line"]) == ("experiment", 1, 2)
        cli.run(self.root, parser.parse_args(["examples", "demo.score"]))
        sites = json.loads(capsys.readouterr().out)["items"]
        calls = [hit for hit in sites if hit["kind"] == "call"]
        assert [hit["role"] for hit in calls] == ["example", "experiment", "test"]

    def test_notebook_cells_and_magic(self) -> None:
        """Keep notebook cell numbers and imports across code cells, dropping outputs."""
        self._put("src/demo/__init__.py", "def score(x): return x")
        self._put(
            "examples/show.ipynb",
            json.dumps(
                {
                    "cells": [
                        {"cell_type": "markdown", "source": "private notes"},
                        {
                            "cell_type": "code",
                            "source": "%matplotlib inline\nfrom demo import score",
                        },
                        {"cell_type": "code", "source": ["score(1)"], "outputs": ["output marker"]},
                    ]
                }
            ),
        )
        self._index()
        file = next(f for f in self.files if f["path"] == "examples/show.ipynb")
        assert file["error"] == ""
        assert file["cells"] == [
            {"cell": 2, "start": 2, "end": 3},
            {"cell": 3, "start": 6, "end": 6},
        ]
        assert ("demo.score", "examples/show.ipynb", 6) in self.refs
        assert "private notes" not in file["source"]
        assert "output marker" not in file["source"]

    def test_cross_project_call_and_unassigned_module(self) -> None:
        """Do not hide a new area behind a default phase in its parent package."""
        other = self.root / "other"
        self._put("src/probly/__init__.py", "from .quantification import measure")
        self._put("src/probly/quantification.py", "def measure(x): return x")
        self._put(
            "other/src/shapiq/game.py",
            "from probly import measure\ndef score(x): return measure(x)",
        )
        self._put("other/src/shapiq/new_topic.py", "def f(): pass")
        graph = analyze({"shapiq": other, "probly": self.root})
        symbols = {item["q"]: item for item in graph["nodes"]}
        score = symbols["shapiq.game.score"]
        measure = symbols["probly.quantification.measure"]
        assert score["phases"] == ["s2"]
        assert measure["phases"] == ["p3"]
        assert [score["id"], measure["id"], "call", 2] in graph["edges"]
        assert symbols["shapiq.new_topic.f"]["phases"] == []
        assert graph == analyze({"probly": self.root, "shapiq": other})

    def test_phase_roles_and_backend(self) -> None:
        """Keep shared roles and classify explicit implementations independently."""
        roles, why, backend = classify(
            "probly",
            "src/probly/conformal_scores/torch.py",
            "probly.conformal_scores.torch",
            "module",
        )
        assert roles == ["p1", "p2"]
        assert why
        assert backend == "PyTorch"
        roles, _, _ = classify(
            "shapiq",
            "src/shapiq/interaction_values.py",
            "shapiq.interaction_values.InteractionValues.plot_bar",
            "method",
        )
        assert roles == ["s5", "s4"]

    def test_callable_export_shadows_same_named_submodule(self) -> None:
        """A re-export can mask a submodule, as in probly.method.dropout."""
        self._put("src/demo/__init__.py", "from .dropout import dropout")
        self._put("src/demo/dropout/__init__.py", "from .impl import dropout")
        self._put("src/demo/dropout/impl.py", "def dropout(): pass")
        self._put("src/demo/user.py", "import demo.dropout\nfrom demo import dropout\ndropout()")
        self._put("examples/show.py", "from demo import dropout\ndropout()")
        self._index()
        assert ("demo.user", "demo.dropout", "import", 1) in self.links
        assert ("demo.user", "demo.dropout.impl.dropout", "call", 3) in self.links
        assert ("demo.dropout.impl.dropout", "examples/show.py", 2) in self.refs
        assert self.lookup["demo.dropout.impl.dropout"]["aliases"] == [
            "demo.dropout",
            "demo.dropout.dropout",
        ]

    def test_invalid_notebook_cannot_publish_outputs(self) -> None:
        """Reject a malformed notebook, including a non-list cells field."""
        self._put("src/demo.py", "def score(): pass")
        self._put("experiments/demo/invalid.ipynb", '{"cells": {}, "outputs": ["secret"]}')
        self._put("experiments/demo/tests/test_example.py", "from demo import score\nscore()")
        self._index()
        invalid = next(f for f in self.files if f["path"].endswith(".ipynb"))
        assert invalid["error"]
        assert invalid["source"] == ""
        assert "secret" not in json.dumps(self.graph)
        test = next(f for f in self.files if f["path"].endswith("test_example.py"))
        assert test["role"] == "test"
