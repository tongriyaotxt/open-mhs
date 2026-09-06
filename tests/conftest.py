import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from viz import ArmViz, DuckViz  # noqa: E402


@pytest.fixture
def make_duck_viz(request):
    """Factory: DuckViz recorder auto-named after the test (GIF in tests/artifacts/)."""
    def _mk(duck, server, goal=None):
        return DuckViz(duck, server, request.node.name, goal=goal)
    return _mk


@pytest.fixture
def make_arm_viz(request):
    """Factory: ArmViz recorder auto-named after the test."""
    def _mk(arm, goal=None):
        return ArmViz(arm, request.node.name, goal=goal)
    return _mk
