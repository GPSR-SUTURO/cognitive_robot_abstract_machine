"""
The HSR carries out the plans of a stand-in planner in the kitchen.
"""

from __future__ import annotations

# %% imports
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import numpy
import pytest
from typing_extensions import Any, Iterator

from cramspeech.piper import Speaker
from cramspeech.planning_core.conversation import (
    InstructionPlanner,
    PlanningConversation,
    PlanTurn,
)
from cramspeech.planning_core.plan_language import InstructionPlan, SayToken
from cramspeech.planning_core.world import WorldGraph, WorldSnapshot
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import Transcript
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cereal,
    Human,
    Milk,
)
from semantic_digital_twin.world import World

pytestmark = pytest.mark.skipif(
    not HSRB.is_description_installed(),
    reason="The description of the HSR is not installed",
)


# %% stand-ins for the plan model, the loudspeaker and the microphone
def find_identifier(*, graph: WorldGraph, label: str) -> str:
    """:return: The identifier of the first one the graph holds."""
    names = {place.label: place.identifier for place in reversed(graph.places)}
    names |= {room.kind: room.identifier for room in graph.rooms}
    return names[label]


@dataclass(kw_only=True)
class ScriptedPlanner(InstructionPlanner):
    """
    Writes a given plan for each instruction.
    """

    plans: dict[str, list[str]]
    """
    The calls of the plan for each instruction, in order.

    A room or piece of furniture is named by its words in braces, such as
    ``{dining_table}``.
    """

    heard_instructions: list[str] = field(default_factory=list)
    """
    The instructions the planner was asked to plan, in order.
    """

    def plan_instruction(
        self, *, instruction: str, snapshot: WorldSnapshot
    ) -> PlanningConversation:
        self.heard_instructions.append(instruction)
        graph = snapshot.world_graph
        labels = {
            *(place.label for place in graph.places),
            *(room.kind for room in graph.rooms),
        }
        identifiers = {
            label.replace(" ", "_"): find_identifier(graph=graph, label=label)
            for label in labels
        }
        plan = InstructionPlan.read_python_text(
            text="\n".join(self.plans[instruction]).format(**identifiers)
        )
        return PlanningConversation(
            instruction=instruction,
            robot_location=snapshot.robot_location,
            exchanges=(),
            plan_turn=PlanTurn(plan=plan),
        )


@dataclass(kw_only=True)
class RecordingSpeaker(Speaker):
    """
    Remembers what it is told to say instead of speaking.
    """

    said: list[str] = field(default_factory=list)
    """
    The sentences, in order.
    """

    def say(self, *, text: str) -> None:
        self.said.append(text)


@dataclass(kw_only=True)
class OperatorHearingSentences(SpeechRecognizer):
    """
    Hears one given sentence each time it listens, and silence once they are used up.
    """

    sentences: list[str]
    """
    What the operator says, one sentence for each time the robot listens.
    """

    def hear_utterances_until_quiet(self, *, timeout: float) -> Iterator[Transcript]:
        if self.sentences:
            yield Transcript(text=self.sentences.pop(0))


# %% the demonstration, run in the kitchen
@pytest.fixture(scope="module")
def gpsr_demo() -> ModuleType:
    """
    The ``demo`` module of the GPSR demonstration.
    """
    folder = Path(__file__).parents[2] / "coraplex" / "demos" / "coraplex_gpsr_demo"
    specification = importlib.util.spec_from_file_location(
        "gpsr_demo", folder / "demo.py"
    )
    module = importlib.util.module_from_spec(specification)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


@dataclass(kw_only=True)
class GpsrRun:
    """
    A finished run of the demonstration.
    """

    demonstration: Any
    """
    The demonstration that ran.
    """

    world: World
    """
    The world the demonstration acted on.
    """

    planner: ScriptedPlanner
    """
    The planner the robot asked for plans.
    """

    speaker: RecordingSpeaker
    """
    What the robot said.
    """

    @property
    def operator(self) -> Human:
        """:return: The person who gave the instructions."""
        [operator] = self.world.get_semantic_annotations_by_type(Human)
        return operator

    @property
    def robot(self) -> HSRB:
        """:return: The HSR."""
        [robot] = self.world.get_semantic_annotations_by_type(HSRB)
        return robot


def run_in_kitchen(
    *,
    gpsr_demo: ModuleType,
    plans: dict[str, list[str]],
    written_instructions: list[str] | None = None,
    recognizer: SpeechRecognizer | None = None,
) -> GpsrRun:
    """:return: The finished run."""
    planner = ScriptedPlanner(plans=plans)
    speaker = RecordingSpeaker()
    demonstration = gpsr_demo.GpsrDemonstration(
        scene=gpsr_demo.SceneName.KITCHEN.create_scene(),
        plan_model=planner,
        written_instructions=written_instructions,
        recognizer=recognizer,
        speaker=speaker,
        headless=True,
    )
    return GpsrRun(
        demonstration=demonstration,
        world=demonstration.run(),
        planner=planner,
        speaker=speaker,
    )


BRING_THE_MILK = "Bring me the milk."
PUT_THE_CEREAL_ON_THE_TABLE = "Put the cereal on the table."
COUNT_THE_BOWLS = "How many bowls are on the table?"
NAME_THE_BIGGEST_OBJECT = "What is the biggest object on the coffee table?"
BRING_A_UNICORN = "Bring me a unicorn."


@pytest.fixture(scope="module")
def written_run(gpsr_demo: ModuleType) -> GpsrRun:
    """
    The robot given four written instructions one after the other.
    """
    return run_in_kitchen(
        gpsr_demo=gpsr_demo,
        written_instructions=[
            BRING_THE_MILK,
            PUT_THE_CEREAL_ON_THE_TABLE,
            COUNT_THE_BOWLS,
            NAME_THE_BIGGEST_OBJECT,
        ],
        plans={
            BRING_THE_MILK: [
                'navigate(location="{counter_top}")',
                'find(object="milk")',
                'pick_up(object="milk")',
                'give(object="milk", person="operator")',
            ],
            PUT_THE_CEREAL_ON_THE_TABLE: [
                'navigate(location="{dining_table}")',
                'find(object="cereal")',
                'pick_up(object="cereal")',
                'navigate(location="{coffee_table}")',
                'place(object="cereal", location="{coffee_table}")',
                'navigate(location="{dining_table}")',
                'find(object="cereal")',
            ],
            COUNT_THE_BOWLS: [
                'navigate(location="{coffee_table}")',
                'count(object="bowls")',
                'say(text="<result>")',
            ],
            NAME_THE_BIGGEST_OBJECT: [
                'navigate(location="{coffee_table}")',
                'find(object="object", superlative="biggest")',
                'say(text="<result>")',
            ],
        },
    )


@pytest.fixture(scope="module")
def voice_run(gpsr_demo: ModuleType) -> GpsrRun:
    """
    The robot asked by voice for something that is not there.
    """
    return run_in_kitchen(
        gpsr_demo=gpsr_demo,
        recognizer=OperatorHearingSentences(sentences=[BRING_A_UNICORN]),
        plans={
            BRING_A_UNICORN: [
                'find(object="unicorn")',
                'pick_up(object="unicorn")',
                'give(object="unicorn", person="operator")',
            ]
        },
    )


# %% written instructions
def test_the_operator_gets_the_milk_in_front_of_them(written_run: GpsrRun) -> None:
    """
    The milk ends in front of the operator, within reach, and the robot's hand is empty,
    although the plan does not drive back to the operator.
    """
    world = written_run.world
    [milk] = world.get_semantic_annotations_by_type(Milk)
    milk_in_operator_frame = world.transform(
        milk.root.global_pose.position, written_run.operator.root
    )
    [arm] = written_run.robot.all_arms

    assert 0 < float(milk_in_operator_frame.x) < 1.0
    assert abs(float(milk_in_operator_frame.y)) < 0.5
    assert milk.root not in arm.end_effector.held_bodies


def test_the_cereal_ends_on_the_furniture_the_plan_names(
    written_run: GpsrRun, gpsr_demo: ModuleType
) -> None:
    """
    The cereal that the robot put down is on the table the plan names.
    """
    named_world = gpsr_demo.NamedWorld.from_world(
        world=written_run.world, world_identifier="test"
    )
    [cereal] = written_run.world.get_semantic_annotations_by_type(Cereal)

    assert named_world.item_nodes[cereal].place_identifier == find_identifier(
        graph=named_world.snapshot.world_graph, label="coffee table"
    )


def test_the_robot_does_not_find_the_cereal_where_it_took_it_from(
    written_run: GpsrRun, gpsr_demo: ModuleType
) -> None:
    """
    The robot looks for the cereal on the dining table after it put it elsewhere, and
    says it is not there.
    """
    assert gpsr_demo.create_sentence(text=SayToken.NOT_FOUND, result=None) in (
        written_run.speaker.said
    )


def test_the_robot_counts_bowls_asked_for_in_the_plural(
    written_run: GpsrRun, gpsr_demo: ModuleType
) -> None:
    """
    The one bowl on the table is counted although the plan asks for ``bowls``.
    """
    assert gpsr_demo.create_sentence(text=SayToken.RESULT, result="1") in (
        written_run.speaker.said
    )


def test_the_robot_names_the_biggest_object(
    written_run: GpsrRun, gpsr_demo: ModuleType
) -> None:
    """
    The cereal is bigger than the bowl it was put next to.
    """
    assert gpsr_demo.create_sentence(text=SayToken.RESULT, result="cereal") in (
        written_run.speaker.said
    )


# %% instructions by voice
def test_the_robot_says_it_cannot_find_what_is_not_there(
    voice_run: GpsrRun, gpsr_demo: ModuleType
) -> None:
    """
    The robot asks, hears the instruction, says it did not find the unicorn, asks again
    and hears nothing, and ends.
    """
    question = voice_run.demonstration.question

    assert voice_run.speaker.said == [
        question,
        gpsr_demo.create_sentence(text=SayToken.NOT_FOUND, result=None),
        question,
    ]
    assert voice_run.planner.heard_instructions == [BRING_A_UNICORN]


def test_the_robot_does_nothing_else_than_drive_to_the_operator(
    voice_run: GpsrRun,
) -> None:
    """
    After the refusal the robot still stands with the operator and holds nothing.
    """
    robot_position = voice_run.robot.root.global_pose.position.to_np()[:2]
    operator_position = voice_run.operator.root.global_pose.position.to_np()[:2]
    [arm] = voice_run.robot.all_arms

    assert numpy.linalg.norm(robot_position - operator_position) < 1.5
    assert not arm.end_effector.held_bodies


def test_the_recognizer_listens_for_the_words_of_the_home(voice_run: GpsrRun) -> None:
    """
    The words of the objects in the home are the hotwords of the recognizer.
    """
    assert "milk" in voice_run.demonstration.recognizer.transcriber.hotwords
