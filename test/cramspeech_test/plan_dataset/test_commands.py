"""
The official GPSR and EGPSR commands, written about a world and turned into goals.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from collections import Counter
from dataclasses import replace
from itertools import product
from random import Random

import pytest
from cramspeech.plan_dataset.command_binder import (
    BoundCommand,
    ChoiceBalance,
    CommandBinder,
    DrawnInstruction,
    InstructionDrawer,
    UtteranceStyle,
)
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
    CommandFamily,
)
from cramspeech.plan_dataset.planner import (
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
from cramspeech.plan_dataset.simulation import (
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
from cramspeech.planning_core.plan_language import (
    AnswerQuestionStep,
    CloseStep,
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
from cramspeech.planning_core.world import (
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    RoomKind,
    RoomNode,
    WorldGraph,
)

from ..dataset.dataset_files import OfficialCommandFile


# %% states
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
@pytest.fixture
def bind(
    catalog: CommandCatalog, command_world: WorldGraph, command_state: SymbolicState
) -> Callable[..., list[BoundCommand]]:
    """
    :return: A function that binds a template path to the commands it yields under each
        of many random choices, in the command world and its state unless it is given
        others.
    """

    def bind_path(
        *,
        path: tuple[str, ...],
        state: SymbolicState = command_state,
        world_graph: WorldGraph = command_world,
        seed_count: int = 40,
    ) -> list[BoundCommand]:
        """
        :param path: A template path.
        :param state: The truth the commands describe.
        :param world_graph: The world the commands are about.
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

    return bind_path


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
def test_template_paths_are_those_of_the_official_generator_and_egpsr_asks_for_each(
    catalog: CommandCatalog,
) -> None:
    """
    The command file completes the 22 templates with the 13 follow-ups exactly as the
    official generator does.

    A person who waits with a request asks for any GPSR command, and the floor holds one
    piece of trash.
    """
    official_paths = {
        tuple(path)
        for path in json.loads(OfficialCommandFile.GPSR_TEMPLATE_PATHS.read_text())
    }

    assert set(catalog.gpsr_paths) == official_paths
    assert len(catalog.gpsr_paths) == len(official_paths)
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
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
    path: tuple[str, ...],
) -> None:
    """
    Each path binds under some choice, its sentence has every slot filled, and the plan
    A* finds under the belief reaches the goal on the truth.
    """
    commands = bind(path=path)

    assert commands
    for command in commands:
        assert "{" not in command.sentence
        verified_plan(world_graph=command_world, state=command_state, command=command)


def test_people_are_bound_where_the_truth_puts_them(
    bind: Callable[..., list[BoundCommand]],
    command_state: SymbolicState,
) -> None:
    """
    A name with a room is only said of Robin, who stands in no furniture.

    Only Axel walks once met. The second location differs from the first. A search from
    a room finds Paris before Jane on the sofa, so Jane and Axel are never asked for.
    """
    crowded_state = replace(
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
    named = bind(path=("meetPrsAtBeac", "followPrs"))
    (meeting, *_) = bind(path=("meetNameAtLocThenFindInRm",))
    two_locations = bind(path=("tellPrsInfoAtLocToPrsAtLoc",))
    in_room = bind(path=("tellPrsInfoInLoc",), state=crowded_state)

    assert {command.goal.stages for command in named} == {
        (
            (
                PersonEscortedGoal(
                    person_names=frozenset({GuestName.ROBIN}),
                    action=PlanAction.FOLLOW,
                ),
            ),
        )
    }
    assert meeting.sentence.startswith("meet Axel at the side table then ")
    assert meeting.sentence.endswith(" them in the bedroom")
    assert meeting.goal.stages == (
        (EntityFoundGoal(entity_identifiers=frozenset({GuestName.AXEL})),),
        (RobotAtGoal(target_identifiers=frozenset({GuestName.AXEL})),),
    )
    assert meeting.goal.assumed_people == (
        PersonState(
            name=GuestName.AXEL,
            location_identifier="side_table_1",
            location_after_meeting="bedroom_1",
        ),
    )
    assert {
        tuple(person.location_identifier for person in command.goal.assumed_people)
        for command in two_locations
    } == {("desk_1", "sofa_1"), ("sofa_1", "desk_1")}
    assert {
        person.location_identifier
        for command in in_room
        for person in command.goal.assumed_people
    } == {"bedroom_1", "desk_1", "living_room_1"}


def test_objects_and_texts_are_bound_by_what_the_truth_says(
    bind: Callable[..., list[BoundCommand]],
) -> None:
    """
    The bottle already in the trash is never the object to throw away.

    The result of finding a person out is never said as a literal text. An object takes
    *an* before a vowel and *a* before anything else.
    """
    thrown_away = bind(path=("findObjInRoom", "takeObj", "putObjInTrash"))
    telling = bind(path=("tellPrsInfoInLoc",))
    bringing = bind(path=("bringMeObjFromPlcmt",))

    assert {
        atom.object_identifiers
        for command in thrown_away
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
    assert {command.goal.vocabulary.texts for command in telling} == {frozenset()}
    assert all(
        SayToken.RESULT in atom.texts
        for command in telling
        for stage in command.goal.stages
        for atom in stage
        if isinstance(atom, SpeechDeliveredGoal)
    )
    assert {
        command.sentence.split(" me ")[1].split(" from ")[0] for command in bringing
    } == {"an apple", "a knife", "an orange", "a cup", "a tomato"}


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
    bind: Callable[..., list[BoundCommand]],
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
    commands = bind(path=path, state=state)

    assert commands
    for command in commands:
        assert "{" not in command.sentence
        verified_plan(world_graph=command_world, state=state, command=command)


def test_held_object_is_placed_by_its_word(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    holding_state: SymbolicState,
) -> None:
    """
    The plan names the held apple by its word, since no chat shows its identifier.
    """
    commands = bind(path=("placeHeldObj",), state=holding_state)
    assert commands
    for command in commands:
        plan = verified_plan(
            world_graph=command_world, state=holding_state, command=command
        )
        assert 'place(object="apple", ' in plan.to_python_text()


def test_goal_that_already_holds_or_needs_the_hand_is_never_bound(
    bind: Callable[..., list[BoundCommand]],
    command_state: SymbolicState,
    open_fridge_state: SymbolicState,
    holding_state: SymbolicState,
) -> None:
    """
    A goal that holds from the start asks for nothing, so the open fridge is not opened
    again, the closed one is not closed, and no object is put down while the hand is
    empty.

    A plan cannot open a container, nor take another object, with a full hand.
    """
    for state, paths in (
        (open_fridge_state, [("openContainer",)]),
        (command_state, [("closeContainer",), ("placeHeldObj",)]),
        (
            holding_state,
            [
                ("openContainer",),
                ("bringMeObj",),
                ("findObjInRoom", "takeObj", "deliverObjToMe"),
                ("findObjInRoom", "takeObj", "putObjInTrash"),
                ("findObjInRoom", "takeObj", "placeObjOnPlcmt"),
            ],
        ),
    ):
        for path in paths:
            assert not bind(path=path, state=state)


def test_impossible_request_and_missing_object_are_answered_to_the_operator(
    bind: Callable[..., list[BoundCommand]],
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The robot goes to the operator and says it cannot do what it is asked for.

    No apple is left in the world, so a request for an apple ends with the robot telling
    the operator that it did not find one.
    """
    impossible = bind(path=("takeFurniture",))
    apple = command_state.object_places["apple_1"]
    state = replace(
        command_state,
        object_locations=command_state.object_locations - {apple},
        believed_object_locations=command_state.believed_object_locations - {apple},
    )
    command = CommandBinder(
        catalog=catalog,
        world_graph=command_world,
        state=state,
        random_number_generator=Random(0),
        situation=Situation(
            kind=SituationKind.UNFULFILLABLE_TARGET,
            state=state,
            changed_identifier="apple_1",
        ),
    ).bind_command(path=("bringMeObj",))

    assert impossible
    for impossible_command in impossible:
        assert verified_plan(
            world_graph=command_world, state=command_state, command=impossible_command
        ).steps == (
            NavigateToPersonStep(person=PersonName.OPERATOR),
            SayStep(text=SayToken.CANNOT_DO),
        )
    assert command.sentence.endswith(" me an apple")
    assert verified_plan(
        world_graph=command_world, state=state, command=command
    ).steps == (
        NavigateToPersonStep(person=PersonName.OPERATOR),
        SayStep(text=SayToken.NOT_FOUND),
    )


def test_object_without_a_known_place_is_looked_for_in_the_most_plausible_room(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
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
        for command in bind(path=("bringMeObj",), state=state, world_graph=world_graph)
        if command.sentence.endswith(" an orange")
    ]

    assert commands
    for command in commands:
        assert verified_plan(
            world_graph=world_graph, state=state, command=command
        ).steps == (
            NavigateToLocationStep(location="bedroom_1"),
            FindObjectStep(item_name="orange"),
            PickUpStep(item_name="orange"),
            NavigateToPersonStep(person=PersonName.OPERATOR),
            GiveStep(item_name="orange", person=PersonName.OPERATOR),
        )


def test_furniture_label_repeated_in_the_house_is_spoken_with_its_room(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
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
    commands = bind(path=("bringMeObjFromPlcmt",), state=state, world_graph=world_graph)
    places = {
        command.sentence.split(" from the ")[1]
        for command in commands
        if "cabinet" in command.sentence
    }

    assert places == {"cabinet in the kitchen", "cabinet in the bedroom"}


def test_two_commands_of_one_instruction_assume_nothing_of_the_same_name(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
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
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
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
            for command in bind(path=path, state=state)
            if " an apple from the " in command.sentence
        ]

        assert commands
        for command in commands:
            verified_plan(world_graph=command_world, state=state, command=command)


# %% composition
def test_composed_command_is_planned_as_one_and_reaches_both_goals(
    catalog: CommandCatalog,
    command_world: WorldGraph,
    command_state: SymbolicState,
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
    opening = binder.bind_command(path=("openContainer",))
    answering = binder.bind_command(path=("answerMyQuestion",))
    meeting = next(
        command
        for command in (
            binder.bind_command(path=("meetNameAtLocThenFindInRm",)) for _ in range(50)
        )
        if command is not None
    )
    composed = opening.compose(second=answering)
    plan = verified_plan(
        world_graph=command_world, state=command_state, command=composed
    )

    assert len(plan.commands) == 1
    assert {OpenStep, AnswerQuestionStep} <= {type(step) for step in plan.steps}
    assert composed.sentence == f"{opening.sentence} and {answering.sentence}"
    assert meeting.compose(second=answering) is None


# %% containers and rooms of one kind
def test_object_in_a_closed_container_is_taken_between_opening_and_closing_it(
    bind: Callable[..., list[BoundCommand]],
    command_world: WorldGraph,
    command_state: SymbolicState,
) -> None:
    """
    The tomato inside the closed fridge is named by a take command, and its plan opens
    the fridge, finds and takes the tomato, and closes the fridge again.
    """
    commands = [
        command
        for command in bind(path=("takeObjFromPlcmt", "deliverObjToMe"), seed_count=200)
        if "tomato" in command.sentence
    ]

    assert commands
    step_types = [
        type(step)
        for step in verified_plan(
            world_graph=command_world, state=command_state, command=commands[0]
        ).steps
    ]
    opened = step_types.index(OpenStep)
    assert step_types[opened + 1 : opened + 3] == [FindObjectStep, PickUpStep]
    assert step_types[opened + 3] is CloseStep


@pytest.fixture
def two_bedroom_world() -> WorldGraph:
    """
    :return: Two bedrooms with an apple each and a book only in the second one.
    """
    surface = frozenset({PlaceCapability.SUPPORTING_SURFACE})
    return WorldGraph(
        world_identifier="two_bedrooms",
        source_digest="",
        rooms=(
            RoomNode(identifier="bedroom_1", kind=RoomKind.BEDROOM),
            RoomNode(identifier="bedroom_2", kind=RoomKind.BEDROOM),
        ),
        places=(
            PlaceNode(
                identifier="desk_1",
                label="desk",
                room_identifier="bedroom_1",
                capabilities=surface,
            ),
            PlaceNode(
                identifier="shelf_1",
                label="shelf",
                room_identifier="bedroom_2",
                capabilities=surface,
            ),
        ),
        objects=(
            ObjectNode(identifier="apple_1", label="apple", place_identifier="desk_1"),
            ObjectNode(identifier="apple_2", label="apple", place_identifier="shelf_1"),
            ObjectNode(identifier="book_1", label="book", place_identifier="shelf_1"),
        ),
    )


def test_room_of_a_repeated_kind_is_named_only_where_the_object_resolves_it(
    bind: Callable[..., list[BoundCommand]],
    two_bedroom_world: WorldGraph,
) -> None:
    """
    Of two bedrooms, the sentence names "the bedroom" only for the book, which one of
    them holds, never for the apple that both hold.
    """
    state = SymbolicState.from_world_graph(
        world_graph=two_bedroom_world,
        robot_location="bedroom_1",
        operator_location="bedroom_1",
    )
    commands = bind(
        path=("findObjInRoom", "takeObj", "deliverObjToMe"),
        state=state,
        world_graph=two_bedroom_world,
        seed_count=100,
    )

    assert commands
    for command in commands:
        assert "book" in command.sentence
        verified_plan(world_graph=two_bedroom_world, state=state, command=command)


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


def test_drawer_splits_family_shares_over_paths_and_counts_only_kept_instructions(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    The EGPSR paths take part in the draw, and each family splits its share evenly over
    its paths.

    A draw that the dataset may still throw away, such as a repeated sentence, leaves
    the balances alone, so that only kept instructions steer the next draws.
    """
    family_shares = {
        CommandFamily.GPSR: 0.5,
        CommandFamily.EGPSR: 0.3,
        CommandFamily.HOUSEHOLD: 0.2,
    }
    drawer = InstructionDrawer(
        catalog=catalog,
        random_number_generator=Random(0),
        family_shares=family_shares,
    )
    drawn_instruction = next(
        drawn
        for drawn in (drawer.draw(world_graph=command_world) for _ in range(20))
        if drawn is not None
    )

    for family, share in family_shares.items():
        paths = catalog.paths_by_family[family]
        assert {drawer.path_balance.shares[path] for path in paths} == {
            share / len(paths)
        }
    assert drawer.situation_balance.counts == Counter()
    drawer.record_kept_instruction(drawn_instruction=drawn_instruction)
    assert drawer.situation_balance.counts == Counter(
        {drawn_instruction.situation_kind: 1}
    )
    assert drawer.path_balance.counts == Counter(drawn_instruction.command_paths)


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


# %% drawing
def draw_instructions(
    *, drawer: InstructionDrawer, world_graph: WorldGraph, count: int
) -> list[DrawnInstruction]:
    """
    :param drawer: Draws the instructions.
    :param world_graph: The world the instructions are about.
    :param count: How many instructions to keep.
    :return: The first instructions the drawer draws, each recorded as kept.
    """
    instructions: list[DrawnInstruction] = []
    while len(instructions) < count:
        drawn_instruction = drawer.draw(world_graph=world_graph)
        if drawn_instruction is not None:
            drawer.record_kept_instruction(drawn_instruction=drawn_instruction)
            instructions.append(drawn_instruction)
    return instructions


def test_stream_yields_only_instructions_the_truth_accepts(
    catalog: CommandCatalog,
    command_world: WorldGraph,
) -> None:
    """
    Every drawn instruction has a plan that reaches the goal of each of its commands.
    """
    drawer = InstructionDrawer(catalog=catalog, random_number_generator=Random(0))
    instructions = draw_instructions(drawer=drawer, world_graph=command_world, count=30)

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
    catalog: CommandCatalog,
    command_world: WorldGraph,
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
    instructions = draw_instructions(drawer=drawer, world_graph=command_world, count=10)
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
