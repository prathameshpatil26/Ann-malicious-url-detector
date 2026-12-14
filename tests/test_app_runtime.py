"""Guard the Streamlit runtime contract: app.py must run on requirements.txt alone.

Streamlit Community Cloud installs only requirements.txt, so anything that pulls a
training-only package (torch, matplotlib, scikit-learn, seaborn, onnx) into the app
process is a deployment blocker. The imports are blocked at the meta-path level and
the whole app script is executed headlessly with streamlit.testing.v1.AppTest.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
FORBIDDEN = ("torch", "matplotlib", "sklearn", "seaborn", "onnx")


class _ImportBlocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in FORBIDDEN:
            raise ImportError(f"import of {name!r} is blocked: not a runtime dependency")
        return None


@pytest.fixture()
def runtime_only():
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in FORBIDDEN}
    for name in saved:
        del sys.modules[name]
    blocker = _ImportBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)


def test_app_runs_with_runtime_dependencies_only(runtime_only):
    at = AppTest.from_file(str(APP_PATH), default_timeout=240)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    imported = {name.split(".")[0] for name in sys.modules} & set(FORBIDDEN)
    assert not imported, f"app pulled training-only packages: {sorted(imported)}"


def test_app_exposes_three_tabs(runtime_only):
    at = AppTest.from_file(str(APP_PATH), default_timeout=240)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.tabs) == 3
