# pyright: reportAttributeAccessIssue=false
# (mujoco's bindings are a compiled module without type stubs.)

import mujoco

from robot_world_models import __version__
from robot_world_models.cli import main


def test_version() -> None:
    assert __version__


def test_cli_help_exits_cleanly() -> None:
    assert main([]) == 0


def test_mujoco_steps_on_cpu() -> None:
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/><geom size='0.1'/></body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    assert data.time > 0
