import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def small_model():
    from treeheight.models import JointFlowDisparityNet

    return JointFlowDisparityNet(variant="small", pretrained="", corr_levels=4, corr_radius=3, iters_flow=2, iters_disp=2)
