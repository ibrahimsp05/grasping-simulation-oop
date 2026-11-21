import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.simulation import SimulationConfig, SimulationEnvironment  # noqa: E402


@pytest.fixture(scope="session")
def fast_config():
    """Shorter timings so the suite runs in seconds (procedure is unchanged)."""
    return SimulationConfig(hold_seconds=1.0, lift_seconds=1.0, close_seconds=1.0)


@pytest.fixture
def env(fast_config):
    with SimulationEnvironment(gui=False, config=fast_config) as e:
        yield e
