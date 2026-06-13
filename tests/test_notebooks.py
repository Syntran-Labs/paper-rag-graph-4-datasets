"""
Smoke-tests for the Graph RAG notebook series.

Each test extracts all code cells from one notebook and executes them in a
fresh namespace, with plt.show() replaced by plt.close() so there is no
display dependency.  A test passes if no exception is raised.
"""
import json
import pathlib
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, safe in CI

import pytest

REPO = pathlib.Path(__file__).parent.parent
NOTEBOOKS = [
    "01_knowledge_graph_model.ipynb",
    "02_source_profiling.ipynb",
    "03_query_generation.ipynb",
    "04_ranking_and_explainability.ipynb",
    "05_full_pipeline.ipynb",
]


def _run_notebook(name: str) -> None:
    nb_path = REPO / name
    with nb_path.open(encoding="utf-8") as f:
        nb = json.load(f)
    code = "\n\n".join(
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell["cell_type"] == "code"
    )
    code = code.replace("plt.show()", "plt.close()")
    exec(compile(code, name, "exec"), {})  # fresh namespace per notebook


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_executes(notebook):
    _run_notebook(notebook)
