"""
The GPSR demonstration for the real HSR gives Giskard only actions it knows.
"""

from __future__ import annotations

# %% imports
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from coraplex.plans.context_extensions import RobotAccess
from cramph.context import StatechartContext
from cramspeech.planning_core.plan_language import GiveStep, PersonName
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Human,
    Milk,
)

pytestmark = pytest.mark.skipif(
    not HSRB.is_description_installed(),
    reason="The description of the HSR is not installed",
)


@pytest.fixture
def real_demo() -> ModuleType:
    """
    The ``real_demo`` module, its folder put on the path for the ``demo`` it imports.
    """
    folder = Path(__file__).parents[2] / "coraplex" / "demos" / "coraplex_gpsr_demo"
    specification = importlib.util.spec_from_file_location(
        "real_gpsr_demo", folder / "real_demo.py"
    )
    module = importlib.util.module_from_spec(specification)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        patch.delitem(sys.modules, "demo", raising=False)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
        yield module


def test_the_hand_over_consists_of_actions_giskard_knows(
    real_demo: ModuleType,
) -> None:
    """
    Giskard runs in a process of its own and cannot load classes of the demonstration.

    The sentence is the exception, since the executor replaces it before it sends the
    plan.
    """
    demo = sys.modules["demo"]
    demonstration = demo.GpsrDemonstration(
        scene=demo.SceneName.KITCHEN.create_scene(), plan_model=None
    )
    world = demonstration.build_simulated_world()
    [robot] = world.get_semantic_annotations_by_type(HSRB)
    [milk] = world.get_semantic_annotations_by_type(Milk)
    [operator] = world.get_semantic_annotations_by_type(Human)
    with world.modify_world():
        world.move_branch(milk.root, robot.all_arms[0].end_effector.tool_frame)
    named_world = demo.NamedWorld.from_world(world=world, world_identifier="test")
    mapper = real_demo.HSRStepMapper(
        named_world=named_world,
        robot=robot,
        operator=operator,
        location_identifier=named_world.snapshot.robot_location,
    )

    actions = mapper.create_actions(
        step=GiveStep(item_name="milk", person=PersonName.OPERATOR),
        context=StatechartContext.with_extensions(
            world=world, extensions=[RobotAccess(robot=robot)]
        ),
    )

    demonstration_modules = {demo.__name__, real_demo.__name__}
    assert {
        type(action)
        for action in actions
        if type(action).__module__ in demonstration_modules
    } == {demo.Say}
