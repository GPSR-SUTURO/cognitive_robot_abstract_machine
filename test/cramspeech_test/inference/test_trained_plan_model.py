"""
Whether a trained plan model plans a simple instruction, run on its real GGUF file.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from cramspeech.inference.plan_model import PlanModel
from cramspeech.planning_core.plan_language import InstructionPlan
from cramspeech.planning_core.world import WorldGraph, WorldSnapshot

from ...pytest_environment import PytestEnvironmentVariable


# %% trained model
@pytest.mark.skipif(
    PytestEnvironmentVariable.PLAN_MODEL not in os.environ,
    reason=f"{PytestEnvironmentVariable.PLAN_MODEL} names no trained plan model",
)
def test_trained_model_brings_an_object_from_another_room(
    command_world: WorldGraph,
) -> None:
    """
    The model looks up where the apple is, fetches it there and gives it to the
    operator.
    """
    plan_model = PlanModel(
        model_path=Path(os.environ[PytestEnvironmentVariable.PLAN_MODEL])
    )

    conversation = plan_model.plan_instruction(
        instruction="Bring me the apple.",
        snapshot=WorldSnapshot(
            world_graph=command_world, robot_location="living_room_1"
        ),
    )

    assert conversation.plan_turn.plan == InstructionPlan.from_python_text(
        text='navigate(location="side_table_1")\n'
        'find(object="apple")\n'
        'pick_up(object="apple")\n'
        'navigate(person="operator")\n'
        'give(object="apple", person="operator")'
    )
