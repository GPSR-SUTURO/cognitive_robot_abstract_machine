"""
The official GPSR and EGPSR commands, written about a world and turned into goals.
"""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import islice, product
from random import Random

import pytest

from cramspeech.plan_dataset.commands import (
    BoundCommand,
    ChoiceBalance,
    CommandBinder,
    CommandCatalog,
    InstructionDrawer,
    SyntheticGoalComposer,
    UtteranceStyle,
)
from cramspeech.plan_dataset.domain import (
    ClothingColor,
    ClothingItem,
    GuestName,
    PersonGesture,
    PersonPosture,
    PersonState,
    Situation,
    SituationKind,
    SymbolicState,
)
from cramspeech.plan_dataset.plan_language import (
    AnswerQuestionStep,
    FindObjectStep,
    GiveStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    OpenStep,
    PersonName,
    PickUpStep,
    PlanAction,
    SayStep,
    SayToken,
)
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
            *(
                identifier
                for identifier in (state.held_object_identifier,)
                if identifier is not None
            ),
            *command.goal.vocabulary.person_names,
        }
    )


def verified_plan(
    *,
    world_graph: WorldGraph,
    state: SymbolicState,
    command: BoundCommand,
) -> InstructionPlan:
    """
    :param world_graph: A world.
    :param state: The truth of an episode.
    :param command: The only command of the episode.
    :return: The plan A* finds under the belief, after the truth accepted it.
    """
    goal = InstructionGoal(commands=(command.goal,))
    identifiers = allowed_identifiers(
        world_graph=world_graph, state=state, command=command
    )
    plan = AStarPlanner(world_graph=world_graph).plan_instruction(
        goal=goal, state=state, allowed_identifiers=identifiers
    )
    assert PlanVerifier(world_graph=world_graph).verify_plan(
        plan_text=plan.to_python_text(),
        goal=goal,
        state=state,
        allowed_identifiers=identifiers,
    ) == CompletedPlan(
        step_count=len(plan.steps), reached_command_count=1, command_count=1
    )
    return plan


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


# %% household commands
@pytest.fixture
def holding_state(command_state: SymbolicState) -> SymbolicState:
    """
    :return: The state in which the robot holds the apple.
    """
    apple = command_state.object_places["apple_1"]
    return replace(
        command_state,
        held_object_identifier="apple_1",
        object_locations=command_state.object_locations - {apple},
        believed_object_locations=command_state.believed_object_locations - {apple},
    )


@pytest.fixture
def open_fridge_state(command_state: SymbolicState) -> SymbolicState:
    """
    :return: The state in which the fridge stands open and the map shows its contents.
    """
    return replace(
        command_state,
        open_containers=frozenset({"fridge_1"}),
        believed_object_locations=command_state.object_locations,
    )


@pytest.mark.parametrize(
    "path", CommandCatalog.from_resource().household_paths, ids=" ".join
)
def test_every_household_path_binds_to_a_goal_that_its_plan_reaches(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
    holding_state: SymbolicState,
    open_fridge_state: SymbolicState,
    path: tuple[str, ...],
) -> None:
    """
    Each household command binds in the world, and its A* plan reaches the goal on the
    truth, with the apple in the hand for the command that puts it down and the fridge
    open for the command that closes it.
    """
    state = {
        ("placeHeldObj",): holding_state,
        ("closeContainer",): open_fridge_state,
    }.get(path, command_state)
    commands = bind_commands(
        catalog=catalog, world_graph=command_world, state=state, path=path
    )

    assert commands
    for command in commands:
        assert "{" not in command.sentence
        verified_plan(world_graph=command_world, state=state, command=command)


def test_container_in_the_wanted_state_and_object_that_is_not_held_are_never_bound(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
    open_fridge_state: SymbolicState,
) -> None:
    """
    A goal that holds from the start asks for nothing, so the open fridge is not opened
    again, the closed one is not closed, and no object is put down while the hand is
    empty.
    """
    assert not bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=open_fridge_state,
        path=("openContainer",),
    )
    for path in (("closeContainer",), ("placeHeldObj",)):
        assert not bind_commands(
            catalog=catalog, world_graph=command_world, state=command_state, path=path
        )


def test_command_that_needs_the_hand_is_not_bound_while_the_robot_holds_an_object(
    catalog: CommandCatalog, command_world: WorldGraph, holding_state: SymbolicState
) -> None:
    """
    A plan cannot open a container, nor take another object, with a full hand.
    """
    for path in (
        ("openContainer",),
        ("bringMeObj",),
        ("findObjInRoom", "takeObj", "deliverObjToMe"),
        ("findObjInRoom", "takeObj", "putObjInTrash"),
        ("findObjInRoom", "takeObj", "placeObjOnPlcmt"),
    ):
        assert not bind_commands(
            catalog=catalog,
            world_graph=command_world,
            state=holding_state,
            path=path,
        )


def test_impossible_request_is_answered_with_cannot_do(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    The robot goes to the operator and says it cannot do what it is asked for.
    """
    commands = bind_commands(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        path=("takeFurniture",),
    )

    assert commands
    for command in commands:
        assert verified_plan(
            world_graph=command_world, state=command_state, command=command
        ).steps == (
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            SayStep(text=SayToken.CANNOT_DO),
        )


def test_missing_object_is_answered_with_not_found(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    No apple is left in the world, so a request for an apple ends with the robot telling
    the operator that it did not find one.
    """
    apple = command_state.object_places["apple_1"]
    state = replace(
        command_state,
        object_locations=command_state.object_locations - {apple},
        believed_object_locations=command_state.believed_object_locations - {apple},
    )
    situation = Situation(
        kind=SituationKind.UNFULFILLABLE_TARGET,
        state=state,
        changed_identifier="apple_1",
    )
    command = CommandBinder(
        catalog=catalog,
        world_graph=command_world,
        state=state,
        random_number_generator=Random(0),
        situation=situation,
    ).bind_command(path=("bringMeObj",))

    assert command.sentence.endswith(" me an apple")
    assert verified_plan(
        world_graph=command_world, state=state, command=command
    ).steps == (
        NavigateToPersonStep(person_name=PersonName.OPERATOR),
        SayStep(text=SayToken.NOT_FOUND),
    )


def test_object_without_a_known_place_is_looked_for_in_the_most_plausible_room(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    The map lacks the orange on the desk of the bedroom.

    Two other fruits are mapped there and only one in the kitchen, so the robot looks in
    the bedroom, once.
    """
    world_graph = replace(
        command_world,
        objects=(
            *command_world.objects,
            ObjectNode(
                identifier="pear_1",
                label="pear",
                category_labels=("fruit",),
                place_identifier="desk_1",
            ),
            ObjectNode(
                identifier="plum_1",
                label="plum",
                category_labels=("fruit",),
                place_identifier="desk_1",
            ),
        ),
    )
    full_state = SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    state = replace(
        full_state,
        believed_object_locations=full_state.believed_object_locations
        - {full_state.object_places["orange_1"]},
    )
    commands = [
        command
        for command in bind_commands(
            catalog=catalog,
            world_graph=world_graph,
            state=state,
            path=("bringMeObj",),
        )
        if command.sentence.endswith(" an orange")
    ]

    assert commands
    for command in commands:
        assert verified_plan(
            world_graph=world_graph, state=state, command=command
        ).steps == (
            NavigateToLocationStep(location_name="bedroom_1"),
            FindObjectStep(object_name="orange"),
            PickUpStep(object_name="orange"),
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            GiveStep(object_name="orange", person_name=PersonName.OPERATOR),
        )


def test_furniture_label_repeated_in_the_house_is_spoken_with_its_room(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    With a cabinet in the kitchen and another in the bedroom, a sentence names them by
    their rooms, and never by the bare label.
    """
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    world_graph = replace(
        command_world,
        places=(
            *command_world.places,
            PlaceNode(
                identifier="cabinet_1",
                label="cabinet",
                room_identifier="kitchen_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="cabinet_2",
                label="cabinet",
                room_identifier="bedroom_1",
                capabilities=surface,
            ),
        ),
        objects=(
            *command_world.objects,
            ObjectNode(
                identifier="lemon_1", label="lemon", place_identifier="cabinet_1"
            ),
            ObjectNode(identifier="plum_1", label="plum", place_identifier="cabinet_2"),
        ),
    )
    state = SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location="living_room_1",
        operator_location="fridge_1",
    )
    commands = bind_commands(
        catalog=catalog,
        world_graph=world_graph,
        state=state,
        path=("bringMeObjFromPlcmt",),
    )
    places = {
        command.sentence.split(" from the ")[1]
        for command in commands
        if "cabinet" in command.sentence
    }

    assert places == {"cabinet in the kitchen", "cabinet in the bedroom"}


def test_two_commands_of_one_instruction_assume_nothing_of_the_same_name(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    With an empty map, every object and every described person is assumed, and no two
    assumptions of the commands that one binder writes share a name.
    """
    state = replace(command_state, believed_object_locations=frozenset())
    binder = CommandBinder(
        catalog=catalog,
        world_graph=command_world,
        state=state,
        random_number_generator=Random(0),
    )
    commands = [
        next(
            command
            for command in (binder.bind_command(path=path) for _ in range(50))
            if command is not None
        )
        for path in (
            ("findPrsInRoom", "followPrs"),
            ("bringMeObjFromPlcmt",),
            ("findPrsInRoom", "followPrs"),
            ("bringMeObjFromPlcmt",),
        )
    ]
    names = [
        *(
            person.name
            for command in commands
            for person in command.goal.assumed_people
        ),
        *(
            item.identifier
            for command in commands
            for item in command.goal.assumed_objects
        ),
    ]

    assert len(names) == 4
    assert len(set(names)) == len(names)


def test_object_the_map_shows_elsewhere_or_not_at_all_is_found_where_the_sentence_says(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    The apple lies on the desk but the map still shows it on the side table, or does not
    show it at all, and a plan that follows the sentence still finds it on the desk.
    """
    apple = command_state.object_places["apple_1"]
    unmapped_state = replace(
        command_state,
        believed_object_locations=command_state.believed_object_locations - {apple},
    )
    stale_state = replace(
        command_state,
        object_locations=command_state.object_locations - {apple}
        | {replace(apple, location_identifier="desk_1")},
    )
    for state, path in product(
        (unmapped_state, stale_state),
        (("bringMeObjFromPlcmt",), ("takeObjFromPlcmt", "putObjInTrash")),
    ):
        commands = [
            command
            for command in bind_commands(
                catalog=catalog, world_graph=command_world, state=state, path=path
            )
            if " an apple from the " in command.sentence
        ]

        assert commands
        for command in commands:
            verified_plan(world_graph=command_world, state=state, command=command)


# %% composition
def test_composed_command_is_planned_as_one_and_reaches_both_goals(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> None:
    """
    Opening the fridge and answering the operator are merged, so that the plan has one
    command that does both, and a command of two stages cannot be merged.
    """
    binder = CommandBinder(
        catalog=catalog,
        world_graph=command_world,
        state=command_state,
        random_number_generator=Random(0),
    )
    composer = SyntheticGoalComposer()
    opening = binder.bind_command(path=("openContainer",))
    answering = binder.bind_command(path=("answerMyQuestion",))
    meeting = next(
        command
        for command in (
            binder.bind_command(path=("meetNameAtLocThenFindInRm",)) for _ in range(50)
        )
        if command is not None
    )
    composed = composer.compose(first=opening, second=answering)
    plan = verified_plan(
        world_graph=command_world, state=command_state, command=composed
    )

    assert len(plan.commands) == 1
    assert {OpenStep, AnswerQuestionStep} <= {type(step) for step in plan.steps}
    assert composed.sentence == f"{opening.sentence} and {answering.sentence}"
    assert composer.compose(first=meeting, second=answering) is None


# %% balance
def test_balance_ranks_the_choice_furthest_below_its_share_first() -> None:
    """
    Of three choices that want half, three tenths and a fifth, the second is furthest
    below its share after the counts 5, 1 and 1, and the third is next.
    """
    balance = ChoiceBalance(
        shares={"first": 0.5, "second": 0.3, "third": 0.2},
    )
    for choice, count in (("first", 5), ("second", 1), ("third", 1)):
        for _ in range(count):
            balance.record_choice(choice=choice)

    assert balance.rank_choices(random_number_generator=Random(0)) == [
        "second",
        "third",
        "first",
    ]


# %% styles
def test_styles_write_the_sentence_as_official_polite_or_transcribed() -> None:
    """
    The official style leaves the sentence, the polite style wraps it in the request
    pattern, and the transcribed style has no capitals and no punctuation.
    """
    sentence = "Go to the kitchen, then find an apple."
    pattern = "Could you {command}, please?"

    assert UtteranceStyle.OFFICIAL.write(
        sentence=sentence, request_pattern=pattern
    ) == (sentence)
    assert UtteranceStyle.POLITE.write(sentence=sentence, request_pattern=pattern) == (
        f"Could you {sentence}, please?"
    )
    assert UtteranceStyle.TRANSCRIBED.write(
        sentence=sentence, request_pattern=pattern
    ) == ("go to the kitchen then find an apple")


# %% stream
def test_stream_yields_only_instructions_the_truth_accepts(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    Every drawn instruction has a plan that reaches the goal of each of its commands.
    """
    drawer = InstructionDrawer(catalog=catalog, random_number_generator=Random(0))
    instructions = list(islice(drawer.stream(world_graph=command_world), 30))

    assert len(instructions) == 30
    for instruction in instructions:
        assert PlanVerifier(world_graph=command_world).verify_plan(
            plan_text=instruction.plan.to_python_text(),
            goal=instruction.goal,
            state=instruction.state,
            allowed_identifiers=instruction.allowed_identifiers,
        ) == CompletedPlan(
            step_count=len(instruction.plan.steps),
            reached_command_count=len(instruction.goal.commands),
            command_count=len(instruction.goal.commands),
        )


def test_instruction_without_a_query_names_nothing_but_the_operator(
    catalog: CommandCatalog, command_world: WorldGraph
) -> None:
    """
    When the draw wants no query, no command names a room, a place, an object or a
    person, so the plan only speaks to the operator.
    """
    drawer = InstructionDrawer(
        catalog=catalog,
        random_number_generator=Random(0),
        query_free_share=1.0,
    )
    drawer.command_count_balance = ChoiceBalance.from_equal_shares(choices=[1, 2])
    instructions = list(islice(drawer.stream(world_graph=command_world), 10))
    world_identifiers = {
        *(room.identifier for room in command_world.rooms),
        *(place.identifier for place in command_world.places),
        *(item.identifier for item in command_world.objects),
    }

    assert instructions
    for instruction in instructions:
        assert not instruction.needs_world_query
        assert not any(
            identifier in instruction.plan.to_python_text()
            for identifier in world_identifiers
        )
