"""
The official GPSR and EGPSR commands, written about a world and turned into goals.
"""

from __future__ import annotations

import json
from dataclasses import replace
from random import Random

import pytest

from cramspeech.plan_dataset.commands import (
    BoundCommand,
    CommandBinder,
    CommandCatalog,
)
from cramspeech.plan_dataset.domain import (
    ClothingColor,
    ClothingItem,
    GuestName,
    PersonGesture,
    PersonPosture,
    PersonState,
    SymbolicState,
)
from cramspeech.plan_dataset.plan_language import PersonName, PlanAction, SayToken
from cramspeech.plan_dataset.planning import (
    AStarPlanner,
    CompletedPlan,
    EntityFoundGoal,
    InstructionGoal,
    ObjectPlacedGoal,
    PersonEscortedGoal,
    PlanVerifier,
    RobotAtGoal,
    SpeechDeliveredGoal,
)
from cramspeech.plan_dataset.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
)

from ..dataset.dataset_files import OfficialCommandFile


# %% world
@pytest.fixture(scope="module")
def catalog() -> CommandCatalog:
    """
    :return: The commands of the command file.
    """
    return CommandCatalog.from_resource()


@pytest.fixture
def command_world() -> WorldGraph:
    """
    :return: A kitchen with a side table, a fridge and a trash can with a bottle in it,
        a bedroom with a desk, and a living room with a sofa and a ball on the floor.
    """
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    return WorldGraph(
        world_identifier="three_rooms",
        source_digest="",
        rooms=(
            RoomNode(identifier="kitchen_1", kind=RoomKind.KITCHEN),
            RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),
            RoomNode(identifier="living_room_1", kind=RoomKind.LIVING_ROOM),
        ),
        places=(
            PlaceNode(
                identifier="side_table_1",
                label="side table",
                room_identifier="kitchen_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="fridge_1",
                label="fridge",
                room_identifier="kitchen_1",
                capabilities=surface | {PlaceCapability.OPENABLE},
            ),
            PlaceNode(
                identifier="trash_can_1",
                label="trash can",
                room_identifier="kitchen_1",
                capabilities=frozenset({PlaceCapability.TRASH_RECEPTACLE}),
            ),
            PlaceNode(
                identifier="desk_1",
                label="desk",
                room_identifier="bedroom_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="sofa_1",
                label="sofa",
                room_identifier="living_room_1",
                capabilities=frozenset({PlaceCapability.SEAT}),
            ),
            PlaceNode(
                identifier="floor_1",
                label="floor",
                room_identifier="living_room_1",
                capabilities=frozenset({PlaceCapability.FLOOR}),
            ),
        ),
        objects=(
            ObjectNode(
                identifier="apple_1",
                label="apple",
                category_labels=("fruit",),
                place_identifier="side_table_1",
            ),
            ObjectNode(
                identifier="knife_1",
                label="knife",
                category_labels=("cutlery",),
                place_identifier="side_table_1",
            ),
            ObjectNode(
                identifier="bottle_1",
                label="bottle",
                category_labels=("container",),
                place_identifier="trash_can_1",
            ),
            ObjectNode(
                identifier="tomato_1",
                label="tomato",
                category_labels=("fruit",),
                place_identifier="fridge_1",
                is_enclosed=True,
            ),
            ObjectNode(
                identifier="orange_1",
                label="orange",
                category_labels=("fruit",),
                place_identifier="desk_1",
            ),
            ObjectNode(
                identifier="cup_1",
                label="cup",
                category_labels=("tableware",),
                place_identifier="desk_1",
            ),
            ObjectNode(
                identifier="ball_1",
                label="ball",
                category_labels=("toy",),
                place_identifier="floor_1",
            ),
        ),
    )


@pytest.fixture
def command_state(command_world: WorldGraph) -> SymbolicState:
    """
    :return: The robot in the living room, the operator at the fridge, Angel waving at
        the desk, Jane on the sofa, Robin in the open kitchen, and Axel at the side
        table, who walks to the bedroom once met.
    """
    start = SymbolicState.from_world_graph(
        world_graph=command_world,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    guests = (
        PersonState(
            name=GuestName.ANGEL,
            location_identifier="desk_1",
            posture=PersonPosture.STANDING,
            gesture=PersonGesture.WAVING,
            clothing_color=ClothingColor.RED,
            clothing_item=ClothingItem.JACKET,
        ),
        PersonState(
            name=GuestName.JANE,
            location_identifier="sofa_1",
            posture=PersonPosture.SITTING,
            clothing_color=ClothingColor.ORANGE,
            clothing_item=ClothingItem.COAT,
        ),
        PersonState(
            name=GuestName.ROBIN,
            location_identifier="kitchen_1",
            posture=PersonPosture.STANDING,
            gesture=PersonGesture.RAISING_RIGHT_ARM,
            clothing_color=ClothingColor.BLACK,
            clothing_item=ClothingItem.SWEATER,
        ),
        PersonState(
            name=GuestName.AXEL,
            location_identifier="side_table_1",
            posture=PersonPosture.STANDING,
            gesture=PersonGesture.POINTING_LEFT,
            clothing_color=ClothingColor.BLUE,
            clothing_item=ClothingItem.SHIRT,
            location_after_meeting="bedroom_1",
        ),
    )
    return replace(start, people=(*start.people, *guests))


# %% helpers
def bind_commands(
    *,
    catalog: CommandCatalog,
    world_graph: WorldGraph,
    state: SymbolicState,
    path: tuple[str, ...],
    seed_count: int = 40,
) -> list[BoundCommand]:
    """
    :param catalog: The commands.
    :param world_graph: The world the commands are about.
    :param state: The truth the commands describe.
    :param path: A template path.
    :param seed_count: How many random choices to try.
    :return: The commands the path binds to under each choice that binds it.
    """
    commands = (
        CommandBinder(
            catalog=catalog,
            world_graph=world_graph,
            state=state,
            random_number_generator=Random(seed),
        ).bind_command(path=path)
        for seed in range(seed_count)
    )
    return [command for command in commands if command is not None]


def allowed_identifiers(
    *, world_graph: WorldGraph, state: SymbolicState, command: BoundCommand
) -> frozenset[str]:
    """
    :param world_graph: A world.
    :param state: The truth of an episode.
    :param command: The command of the episode.
    :return: The rooms, the places, the objects the map shows, the operator, and the
        people the command names.
    """
    return frozenset(
        {
            PersonName.OPERATOR,
            *(room.identifier for room in world_graph.rooms),
            *(place.identifier for place in world_graph.places),
            *(
                location.object_identifier
                for location in state.believed_object_locations
            ),
            *command.goal.vocabulary.person_names,
        }
    )


# %% templates
def test_template_paths_are_those_of_the_official_generator(
    catalog: CommandCatalog,
) -> None:
    """
    The command file completes the 22 templates with the 13 follow-ups exactly as the
    official generator does.
    """
    official_paths = {
        tuple(path)
        for path in json.loads(OfficialCommandFile.GPSR_TEMPLATE_PATHS.read_text())
    }

    assert set(catalog.gpsr_paths) == official_paths
    assert len(catalog.gpsr_paths) == len(official_paths)


def test_a_person_can_request_every_gpsr_command_in_egpsr(
    catalog: CommandCatalog,
) -> None:
    """
    A person who waits with a request asks for any GPSR command, and the floor holds one
    piece of trash.
    """
    assert catalog.egpsr_paths == (
        *(("personRequest", *path) for path in catalog.gpsr_paths),
        ("trashOnFloor",),
    )


# %% binding
@pytest.mark.parametrize(
    "path",
    CommandCatalog.from_resource().gpsr_paths
    + CommandCatalog.from_resource().egpsr_paths,
    ids=" ".join,
)
def test_every_path_binds_to_a_goal_that_its_plan_reaches(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
    path: tuple[str, ...],
) -> None:
    """
    Each path binds under some choice, its sentence has every slot filled, and the plan
    A* finds under the belief reaches the goal on the truth.
    """
    commands = bind_commands(
        catalog=catalog, world_graph=command_world, state=command_state, path=path
    )
    assert commands
    for command in commands:
        goal = InstructionGoal(commands=(command.goal,))
        identifiers = allowed_identifiers(
            world_graph=command_world, state=command_state, command=command
        )
        plan = AStarPlanner(world_graph=command_world).plan_instruction(
            goal=goal, state=command_state, allowed_identifiers=identifiers
        )

        assert "{" not in command.sentence
        assert PlanVerifier(world_graph=command_world).verify_plan(
            plan_text=plan.to_python_text(),
            goal=goal,
            state=command_state,
            allowed_identifiers=identifiers,
        ) == CompletedPlan(
            step_count=len(plan.steps), reached_command_count=1, command_count=1
        )


def test_named_person_in_a_room_stands_in_the_open_room(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    A plan may go straight to a person the command names, so a name with a room is only
    said of Robin, who stands in the kitchen and at no furniture.
    """
    commands = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        path=("meetPrsAtBeac", "followPrs"),
    )

    assert {command.goal.stages for command in commands} == {
        (
            (
                PersonEscortedGoal(
                    person_names=frozenset({GuestName.ROBIN}),
                    action=PlanAction.FOLLOW,
                ),
            ),
        )
    }


def test_person_who_walks_is_met_then_found_in_the_room_they_walked_to(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    Only Axel walks once met.

    The planner assumes that he does, and the goal asks to meet him first and to stand
    beside him in the bedroom last.
    """
    (command, *_) = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        path=("meetNameAtLocThenFindInRm",),
    )

    assert command.sentence.startswith("meet Axel at the side table then ")
    assert command.sentence.endswith(" them in the bedroom")
    assert command.goal.stages == (
        (EntityFoundGoal(entity_identifiers=frozenset({GuestName.AXEL})),),
        (RobotAtGoal(target_identifiers=frozenset({GuestName.AXEL})),),
    )
    assert command.goal.assumed_people == (
        PersonState(
            name=GuestName.AXEL,
            location_identifier="side_table_1",
            location_after_meeting="bedroom_1",
        ),
    )


def test_second_location_differs_from_the_first(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    The person at the second location is another than the person at the first, which
    leaves Angel at the desk and Jane on the sofa.
    """
    commands = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        path=("tellPrsInfoAtLocToPrsAtLoc",),
    )

    assert {
        tuple(person.location_identifier for person in command.goal.assumed_people)
        for command in commands
    } == {("desk_1", "sofa_1"), ("sofa_1", "desk_1")}


def test_person_at_furniture_is_the_only_one_their_room_shows(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    With Paris standing in the living room, a search from the room for *person* finds
    her before Jane on the sofa, so the person at the sofa is never asked for, and
    neither is Axel at the side table, who walks away once met.
    """
    state = replace(
        command_state,
        people=(
            *command_state.people,
            PersonState(
                name=GuestName.PARIS,
                location_identifier="living_room_1",
                posture=PersonPosture.STANDING,
            ),
        ),
    )

    commands = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=state,
        path=("tellPrsInfoInLoc",),
    )

    assert {
        person.location_identifier
        for command in commands
        for person in command.goal.assumed_people
    } == {"bedroom_1", "desk_1", "living_room_1"}


def test_object_already_in_the_trash_is_never_thrown_away(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    A goal that holds from the start asks for nothing, so the bottle in the trash can of
    the kitchen is never the object to throw away.
    """
    commands = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        path=("findObjInRoom", "takeObj", "putObjInTrash"),
    )

    assert {
        atom.object_identifiers
        for command in commands
        for stage in command.goal.stages
        for atom in stage
        if isinstance(atom, ObjectPlacedGoal)
    } == {
        frozenset({"apple_1"}),
        frozenset({"knife_1"}),
        frozenset({"orange_1"}),
        frozenset({"cup_1"}),
        frozenset({"ball_1"}),
    }


def test_result_is_a_text_only_the_truth_says(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    The pose or name of a person counts as said only as the result of finding it out, so
    a plan may never say it as a literal text.
    """
    commands = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        path=("tellPrsInfoInLoc",),
    )

    assert {command.goal.vocabulary.texts for command in commands} == {frozenset()}
    assert all(
        SayToken.RESULT in atom.texts
        for command in commands
        for stage in command.goal.stages
        for atom in stage
        if isinstance(atom, SpeechDeliveredGoal)
    )


def test_article_fits_the_word_after_it(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    The article of an object is *an* before a vowel and *a* before anything else.
    """
    commands = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        path=("bringMeObjFromPlcmt",),
    )

    assert {
        command.sentence.split(" me ")[1].split(" from ")[0] for command in commands
    } == {
        "an apple",
        "a knife",
        "an orange",
        "a cup",
    }
