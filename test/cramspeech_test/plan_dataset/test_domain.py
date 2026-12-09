"""
Running the steps of a plan on symbolic states, and the situations an episode starts in.
"""

from __future__ import annotations

from dataclasses import replace
from random import Random

import pytest

from krrood.utils import recursive_subclasses

from cramspeech.plan_dataset.domain import (
    ActionTransitionEngine,
    BeliefOracle,
    ClothingColor,
    ClothingItem,
    Discovery,
    EscortRecord,
    FailureKind,
    GuestName,
    GuestSpawner,
    ObjectLocation,
    PerceptionOracle,
    PersonGesture,
    PersonPosture,
    PersonState,
    SituationKind,
    SituationPerturber,
    SpokenRecord,
    SymbolicState,
    TruthOracle,
)
from cramspeech.plan_dataset.exceptions import SeveralObjectsHeld
from cramspeech.plan_dataset.plan_language import (
    AnswerQuestionStep,
    CloseStep,
    CountObjectsStep,
    CountPeopleStep,
    FindObjectStep,
    FindOutStep,
    FindPersonStep,
    FollowStep,
    GiveStep,
    GuideStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonFeature,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanAction,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    WorldGraph,
)


# %% helpers
@pytest.fixture
def start_state(world_graph: WorldGraph) -> SymbolicState:
    """
    :return: The robot in the kitchen and the operator in the bedroom.
    """
    return SymbolicState.from_world_graph(
        world_graph=world_graph,
        robot_location="kitchen_1",
        operator_location="bedroom_1",
    )


def reveal_everything(*, world_graph: WorldGraph) -> frozenset[str]:
    """
    :param world_graph: A world.
    :return: Every identifier of the world and the operator.
    """
    return frozenset(
        (
            PersonName.OPERATOR,
            *(room.identifier for room in world_graph.rooms),
            *(place.identifier for place in world_graph.places),
            *(item.identifier for item in world_graph.objects),
        )
    )


def run_steps(
    *,
    engine: ActionTransitionEngine,
    state: SymbolicState,
    steps: list[PlanStep],
    allowed_identifiers: frozenset[str],
) -> SymbolicState | FailureKind:
    """
    :param engine: Runs the steps.
    :param state: The moment before the first step.
    :param steps: Steps of which all but the last have to succeed.
    :param allowed_identifiers: The identifiers the steps may name.
    :return: The outcome of the last step.
    """
    current = state
    for step in steps[:-1]:
        current = engine.apply_step(
            state=current, step=step, allowed_identifiers=allowed_identifiers
        )
        assert isinstance(current, SymbolicState), (step, current)
    return engine.apply_step(
        state=current, step=steps[-1], allowed_identifiers=allowed_identifiers
    )


# %% first moment
def test_map_hides_what_a_closed_container_holds(start_state: SymbolicState) -> None:
    """
    The tomato in the fridge is real, but the map does not show it.
    """
    tomato = ObjectLocation(
        object_identifier="tomato_1", location_identifier="fridge_1", is_enclosed=True
    )
    assert tomato in start_state.object_locations
    assert start_state.believed_object_locations == start_state.object_locations - {
        tomato
    }
    assert start_state.people == (
        PersonState(name=PersonName.OPERATOR, location_identifier="bedroom_1"),
    )


def test_robot_starts_with_the_object_it_holds(world_graph: WorldGraph) -> None:
    """
    A world read from a robot that holds a cup starts with the cup in the hand.
    """
    held = HouseholdItemNode(identifier="cup_1", label="cup")

    state = SymbolicState.from_world_graph(
        world_graph=replace(world_graph, held_objects=(held,)),
        robot_location="kitchen_1",
        operator_location="kitchen_1",
    )

    assert state.held_object_identifier == held.identifier


def test_robot_holding_two_objects_raises(world_graph: WorldGraph) -> None:
    """
    A plan can carry only one object.
    """
    with pytest.raises(SeveralObjectsHeld):
        SymbolicState.from_world_graph(
            world_graph=replace(
                world_graph,
                held_objects=(
                    HouseholdItemNode(identifier="cup_1", label="cup"),
                    HouseholdItemNode(identifier="cup_2", label="cup"),
                ),
            ),
            robot_location="kitchen_1",
            operator_location="kitchen_1",
        )


# %% steps that run
def test_fetching_from_a_closed_fridge(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    The robot opens the fridge, takes the tomato, closes the fridge and hands the tomato
    to the operator.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=start_state,
        steps=[
            NavigateToLocationStep(location_name="fridge_1"),
            OpenStep(location_name="fridge_1"),
            FindObjectStep(object_name="tomato"),
            PickUpStep(object_name="tomato"),
            CloseStep(location_name="fridge_1"),
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            GiveStep(object_name="tomato", person_name=PersonName.OPERATOR),
            SayStep(text="here you are"),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    in_fridge = start_state.object_places["tomato_1"]
    given = ObjectLocation(
        object_identifier="tomato_1", location_identifier=PersonName.OPERATOR
    )
    assert state == replace(
        start_state,
        robot_location="bedroom_1",
        object_locations=start_state.object_locations - {in_fridge} | {given},
        believed_object_locations=start_state.believed_object_locations | {given},
        person_beside_robot=PersonName.OPERATOR,
        discovered_objects=frozenset(
            {Discovery(words="tomato", found_identifiers=("tomato_1",))}
        ),
        speech_log=(
            SpokenRecord(listener_name=PersonName.OPERATOR, text="here you are"),
        ),
    )


def test_object_placed_into_an_open_container_is_enclosed_there(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    The truth and the map both move the apple from the table into the fridge, where it
    is hidden again once the fridge closes.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=start_state,
        steps=[
            NavigateToLocationStep(location_name="fridge_1"),
            OpenStep(location_name="fridge_1"),
            NavigateToLocationStep(location_name="side_table_1"),
            PickUpStep(object_name="apple_1"),
            NavigateToLocationStep(location_name="fridge_1"),
            PlaceStep(object_name="apple_1", location_name="fridge_1"),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    on_table = start_state.object_places["apple_1"]
    in_fridge = ObjectLocation(
        object_identifier="apple_1", location_identifier="fridge_1", is_enclosed=True
    )
    assert state.held_object_identifier is None
    assert state.object_locations == start_state.object_locations - {on_table} | {
        in_fridge
    }
    assert state.believed_object_locations == start_state.believed_object_locations - {
        on_table
    } | {in_fridge}


def test_robot_says_the_count_once(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    Standing in the bedroom, the robot counts the fruit at every place of the room.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=start_state,
        steps=[
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            CountObjectsStep(object_name="fruit"),
            SayStep(text=SayToken.RESULT),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.speech_log == (
        SpokenRecord(listener_name=PersonName.OPERATOR, text="1"),
    )
    assert state.last_result is None


def test_comparing_search_leaves_the_type_of_the_object_it_found(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    The robot also walks from the room to the table the knife lies on.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=start_state,
        steps=[
            FindObjectStep(object_name="knife", superlative=ObjectSuperlative.BIGGEST)
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.last_result == world_graph.objects_by_identifier["knife_1"].label
    assert state.robot_location == "side_table_1"


def test_search_finds_objects_in_the_order_of_the_world(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    With the fridge open, a search for food in the kitchen finds the apple first and
    then the tomato, as the world lists them, in every run.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=start_state,
        steps=[
            NavigateToLocationStep(location_name="fridge_1"),
            OpenStep(location_name="fridge_1"),
            NavigateToLocationStep(location_name="kitchen_1"),
            FindObjectStep(object_name="food"),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.discovered_objects == {
        Discovery(words="food", found_identifiers=("apple_1", "tomato_1"))
    }


def test_object_held_at_the_start_can_be_found_once_put_down(
    world_graph: WorldGraph,
) -> None:
    """
    The cup the robot starts with lies on the table after the robot put it there.
    """
    held_world = replace(
        world_graph,
        held_objects=(HouseholdItemNode(identifier="cup_1", label="cup"),),
    )
    engine = ActionTransitionEngine(world_graph=held_world, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=SymbolicState.from_world_graph(
            world_graph=held_world,
            robot_location="kitchen_1",
            operator_location="kitchen_1",
        ),
        steps=[
            NavigateToLocationStep(location_name="side_table_1"),
            PlaceStep(object_name="cup_1", location_name="side_table_1"),
            CountObjectsStep(object_name="cup"),
        ],
        allowed_identifiers=reveal_everything(world_graph=held_world) | {"cup_1"},
    )

    assert state.last_result == "1"


# %% steps that cannot run
@pytest.mark.parametrize(
    ("oracle", "steps", "unrevealed", "expected_failure"),
    [
        pytest.param(
            TruthOracle(),
            [NavigateToLocationStep(location_name="desk_1")],
            {"desk_1"},
            FailureKind.UNREVEALED_ENTITY,
            id="navigate to an unrevealed place",
        ),
        pytest.param(
            TruthOracle(),
            [PickUpStep(object_name="tomato_1")],
            {"tomato_1"},
            FailureKind.UNREVEALED_ENTITY,
            id="pick up an unrevealed object",
        ),
        pytest.param(
            TruthOracle(),
            [NavigateToPersonStep(person_name="alice")],
            set(),
            FailureKind.UNKNOWN_ENTITY,
            id="navigate to an unknown person",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                OpenStep(location_name="side_table_1"),
            ],
            set(),
            FailureKind.NOT_OPENABLE,
            id="open a table",
        ),
        pytest.param(
            TruthOracle(),
            [OpenStep(location_name="fridge_1")],
            set(),
            FailureKind.WRONG_LOCATION,
            id="open from afar",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                PickUpStep(object_name="apple_1"),
                NavigateToLocationStep(location_name="fridge_1"),
                OpenStep(location_name="fridge_1"),
            ],
            set(),
            FailureKind.HAND_NOT_EMPTY,
            id="open with a full hand",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="fridge_1"),
                OpenStep(location_name="fridge_1"),
                OpenStep(location_name="fridge_1"),
            ],
            set(),
            FailureKind.CONTAINER_ALREADY_OPEN,
            id="open twice",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="fridge_1"),
                CloseStep(location_name="fridge_1"),
            ],
            set(),
            FailureKind.CONTAINER_CLOSED,
            id="close a closed fridge",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="fridge_1"),
                FindObjectStep(object_name="tomato"),
            ],
            set(),
            FailureKind.OBJECT_NOT_FOUND,
            id="find inside a closed fridge",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                PickUpStep(object_name="apple_1"),
                PickUpStep(object_name="knife_1"),
            ],
            set(),
            FailureKind.HAND_NOT_EMPTY,
            id="pick up with a full hand",
        ),
        pytest.param(
            TruthOracle(),
            [PickUpStep(object_name="fruit")],
            set(),
            FailureKind.OBJECT_NOT_DISCOVERED,
            id="pick up words no search bound",
        ),
        pytest.param(
            BeliefOracle(),
            [
                NavigateToLocationStep(location_name="fridge_1"),
                OpenStep(location_name="fridge_1"),
                PickUpStep(object_name="tomato_1"),
            ],
            set(),
            FailureKind.OBJECT_NOT_FOUND,
            id="pick up what the map does not show",
        ),
        pytest.param(
            TruthOracle(),
            [PickUpStep(object_name="apple_1")],
            set(),
            FailureKind.WRONG_LOCATION,
            id="pick up from afar",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="fridge_1"),
                PickUpStep(object_name="tomato_1"),
            ],
            set(),
            FailureKind.CONTAINER_CLOSED,
            id="pick up through a closed door",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="fridge_1"),
                OpenStep(location_name="fridge_1"),
                PickUpStep(object_name="tomato_1"),
            ],
            set(),
            FailureKind.OBJECT_MAPPED_ELSEWHERE,
            id="pick up an object known only by chance",
        ),
        pytest.param(
            TruthOracle(),
            [PlaceStep(object_name="apple_1", location_name="kitchen_1")],
            set(),
            FailureKind.NOT_HOLDING_OBJECT,
            id="place with an empty hand",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                PickUpStep(object_name="apple_1"),
                PlaceStep(object_name="knife_1", location_name="side_table_1"),
            ],
            set(),
            FailureKind.NOT_HOLDING_OBJECT,
            id="place another object than the held one",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                PickUpStep(object_name="apple_1"),
                PlaceStep(object_name="apple_1", location_name="kitchen_1"),
            ],
            set(),
            FailureKind.NOT_A_PLACE,
            id="place into a room",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                PickUpStep(object_name="apple_1"),
                PlaceStep(object_name="apple_1", location_name="desk_1"),
            ],
            set(),
            FailureKind.WRONG_LOCATION,
            id="place from afar",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                PickUpStep(object_name="apple_1"),
                NavigateToLocationStep(location_name="fridge_1"),
                PlaceStep(object_name="apple_1", location_name="fridge_1"),
            ],
            set(),
            FailureKind.CONTAINER_CLOSED,
            id="place into a closed fridge",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="side_table_1"),
                PickUpStep(object_name="apple_1"),
                GiveStep(object_name="apple_1", person_name=PersonName.OPERATOR),
            ],
            set(),
            FailureKind.WRONG_LOCATION,
            id="give from afar",
        ),
        pytest.param(
            TruthOracle(),
            [SayStep(text=SayToken.GREETING)],
            set(),
            FailureKind.NO_LISTENER,
            id="say to nobody",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToPersonStep(person_name=PersonName.OPERATOR),
                SayStep(text=SayToken.RESULT),
            ],
            set(),
            FailureKind.MISSING_RESULT,
            id="say a result before there is one",
        ),
    ],
)
def test_step_that_cannot_run_names_the_reason(
    world_graph: WorldGraph,
    start_state: SymbolicState,
    oracle: PerceptionOracle,
    steps: list[PlanStep],
    unrevealed: set[str],
    expected_failure: FailureKind,
) -> None:
    """
    Every step but the last runs.

    The robot starts in the kitchen with an empty hand.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=oracle)

    outcome = run_steps(
        engine=engine,
        state=start_state,
        steps=steps,
        allowed_identifiers=reveal_everything(world_graph=world_graph) - unrevealed,
    )

    assert outcome is expected_failure


def test_location_that_does_not_exist_counts_as_unrevealed(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    Even when the plan was told of it, a garage the world lacks cannot be reached.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    outcome = engine.apply_step(
        state=start_state,
        step=NavigateToLocationStep(location_name="garage_1"),
        allowed_identifiers=reveal_everything(world_graph=world_graph) | {"garage_1"},
    )

    assert outcome is FailureKind.UNREVEALED_ENTITY


# %% situations
@pytest.fixture
def perturber(world_graph: WorldGraph) -> SituationPerturber:
    """
    :return: Makes situations in the shared world.
    """
    return SituationPerturber(world_graph=world_graph)


def perturb(
    *, perturber: SituationPerturber, state: SymbolicState, kind: SituationKind
) -> SymbolicState:
    """
    :param perturber: Makes the situation.
    :param state: The clean first moment.
    :param kind: The situation to make.
    :return: The first moment of the situation, which the world allows.
    """
    situation = perturber.perturb_state(
        state=state, kind=kind, random_number_generator=Random(0)
    )
    assert situation is not None
    assert situation.kind is kind
    return situation.state


def test_clean_map_changes_nothing(
    perturber: SituationPerturber, start_state: SymbolicState
) -> None:
    """
    The map already shows the truth.
    """
    state = perturb(
        perturber=perturber, state=start_state, kind=SituationKind.CLEAN_MAP
    )

    assert state == start_state


def test_open_container_shows_what_it_holds(
    perturber: SituationPerturber, start_state: SymbolicState
) -> None:
    """
    The fridge is the only container that holds something.
    """
    state = perturb(
        perturber=perturber, state=start_state, kind=SituationKind.OPEN_CONTAINER
    )

    assert state.open_containers == {"fridge_1"}
    assert state.believed_object_locations == start_state.object_locations


def test_only_objects_in_plain_sight_are_changed(
    world_graph: WorldGraph,
    perturber: SituationPerturber,
    start_state: SymbolicState,
) -> None:
    """
    The bowl on top of the fridge and the tomato inside it stay as they are.
    """
    movable = perturber.find_movable_objects(state=start_state)

    places = world_graph.places_by_identifier
    assert set(movable) == {
        location
        for location in start_state.object_locations
        if places[location.location_identifier].has_open_surface
    }


def test_stale_object_is_elsewhere_than_the_map_shows(
    perturber: SituationPerturber, start_state: SymbolicState
) -> None:
    """
    The object stands on other furniture in plain sight, and the map is unchanged.
    """
    situation = perturber.perturb_state(
        state=start_state,
        kind=SituationKind.STALE_OBJECT_LOCATION,
        random_number_generator=Random(0),
    )

    moved = situation.changed_identifier
    true_place = situation.state.object_places[moved].location_identifier
    assert perturber.world_graph.places_by_identifier[true_place].has_open_surface
    assert true_place != start_state.object_places[moved].location_identifier
    assert situation.state.believed_object_places == start_state.believed_object_places


def test_unmapped_object_is_missing_only_from_the_map(
    perturber: SituationPerturber, start_state: SymbolicState
) -> None:
    """
    The object is still where it was.
    """
    situation = perturber.perturb_state(
        state=start_state,
        kind=SituationKind.UNMAPPED_OBJECT,
        random_number_generator=Random(0),
    )

    missing = start_state.object_places[situation.changed_identifier]
    assert situation.state.object_locations == start_state.object_locations
    assert (
        situation.state.believed_object_locations
        == start_state.believed_object_locations - {missing}
    )


def test_held_object_is_at_no_place(
    perturber: SituationPerturber, start_state: SymbolicState
) -> None:
    """
    The object is in the hand, and neither the truth nor the map puts it anywhere.
    """
    situation = perturber.perturb_state(
        state=start_state,
        kind=SituationKind.ROBOT_HOLDING_OBJECT,
        random_number_generator=Random(0),
    )

    held = start_state.object_places[situation.changed_identifier]
    assert situation.state.held_object_identifier == held.object_identifier
    assert situation.state.object_locations == start_state.object_locations - {held}
    assert (
        situation.state.believed_object_locations
        == start_state.believed_object_locations - {held}
    )


def test_unfulfillable_target_removes_every_object_of_its_type(
    world_graph: WorldGraph,
) -> None:
    """
    Both apples are gone, and only the tomato hidden in the fridge is left.
    """
    apples = replace(
        world_graph,
        objects=(
            ObjectNode(
                identifier="apple_1", label="apple", place_identifier="side_table_1"
            ),
            ObjectNode(identifier="apple_2", label="apple", place_identifier="desk_1"),
            world_graph.objects_by_identifier["tomato_1"],
        ),
    )
    state = SymbolicState.from_world_graph(
        world_graph=apples, robot_location="kitchen_1", operator_location="kitchen_1"
    )

    situation = SituationPerturber(world_graph=apples).perturb_state(
        state=state,
        kind=SituationKind.UNFULFILLABLE_TARGET,
        random_number_generator=Random(0),
    )

    assert situation.state.object_locations == {state.object_places["tomato_1"]}
    assert situation.state.believed_object_locations == frozenset()


@pytest.mark.parametrize(
    "kind",
    [
        SituationKind.OPEN_CONTAINER,
        SituationKind.STALE_OBJECT_LOCATION,
        SituationKind.UNMAPPED_OBJECT,
        SituationKind.ROBOT_HOLDING_OBJECT,
        SituationKind.UNFULFILLABLE_TARGET,
    ],
)
def test_world_without_objects_allows_only_a_clean_map(
    world_graph: WorldGraph, kind: SituationKind
) -> None:
    """
    Every situation but the clean map needs an object or a filled container.
    """
    empty_world = replace(world_graph, objects=())
    state = SymbolicState.from_world_graph(
        world_graph=empty_world,
        robot_location="kitchen_1",
        operator_location="kitchen_1",
    )

    situation = SituationPerturber(world_graph=empty_world).perturb_state(
        state=state, kind=kind, random_number_generator=Random(0)
    )

    assert situation is None


# %% people
@pytest.fixture
def guest_state(start_state: SymbolicState) -> SymbolicState:
    """
    :return: The start with three guests the map does not show: Angel waving at the
        desk in the bedroom, Jane in the open kitchen, and Axel at the kitchen table,
        who walks to the bedroom once met.
    """
    return replace(
        start_state,
        people=(
            *start_state.people,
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
                location_identifier="kitchen_1",
                posture=PersonPosture.STANDING,
                clothing_color=ClothingColor.ORANGE,
                clothing_item=ClothingItem.COAT,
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
        ),
    )


def test_every_step_has_a_transition(world_graph: WorldGraph) -> None:
    """
    A step of the plan language that the engine cannot run would fail only in a plan
    that uses it.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    assert set(engine.step_transitions) == set(recursive_subclasses(PlanStep))


@pytest.mark.parametrize(
    ("name", "expected_words"),
    [
        pytest.param(
            GuestName.ANGEL,
            {
                "angel",
                "person",
                "waving person",
                "waving persons",
                "standing person",
                "standing persons",
                "person wearing a red jacket",
                "people wearing red jackets",
            },
            id="waving guest",
        ),
        pytest.param(
            GuestName.JANE,
            {
                "jane",
                "person",
                "standing person",
                "standing persons",
                "person wearing an orange coat",
                "people wearing orange coats",
            },
            id="guest without a gesture",
        ),
        pytest.param(PersonName.OPERATOR, {"operator"}, id="operator"),
    ],
)
def test_words_that_fit_a_person(
    guest_state: SymbolicState, name: str, expected_words: set[str]
) -> None:
    """
    The descriptions are those of the official command generator.
    """
    assert guest_state.people_by_name[name].spoken_names == expected_words


def test_robot_tells_the_operator_what_a_guest_wears(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    Finding the guest binds the words, and the clothing becomes the result.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[
            NavigateToLocationStep(location_name="bedroom_1"),
            FindPersonStep(person_descriptor="waving person"),
            FindOutStep(person_name="waving person", feature=PersonFeature.CLOTHING),
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            SayStep(text=SayToken.RESULT),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state == replace(
        guest_state,
        robot_location="bedroom_1",
        person_beside_robot=PersonName.OPERATOR,
        discovered_people=frozenset(
            {Discovery(words="waving person", found_identifiers=(GuestName.ANGEL,))}
        ),
        speech_log=(
            SpokenRecord(listener_name=PersonName.OPERATOR, text="red jacket"),
        ),
    )


def test_guest_walks_away_once_met(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    The robot goes to Axel at the table, and Axel leaves for the bedroom to stay there.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[FindPersonStep(person_descriptor="person pointing to the left")],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    axel = guest_state.people_by_name[GuestName.AXEL]
    assert state.robot_location == axel.location_identifier
    assert state.person_beside_robot is None
    assert state.people_by_name[GuestName.AXEL] == replace(
        axel, location_identifier="bedroom_1", location_after_meeting=None
    )


@pytest.mark.parametrize(
    ("escort", "expected_record", "expected_location"),
    [
        pytest.param(
            GuideStep(
                person_name="person wearing an orange coat", destination="bedroom_1"
            ),
            EscortRecord(
                person_name=GuestName.JANE,
                action=PlanAction.GUIDE,
                destination="bedroom_1",
            ),
            "bedroom_1",
            id="guide",
        ),
        pytest.param(
            FollowStep(person_name="person wearing an orange coat"),
            EscortRecord(person_name=GuestName.JANE, action=PlanAction.FOLLOW),
            "kitchen_1",
            id="follow without a destination",
        ),
    ],
)
def test_escorted_guest_arrives_with_the_robot(
    world_graph: WorldGraph,
    guest_state: SymbolicState,
    escort: PlanStep,
    expected_record: EscortRecord,
    expected_location: str,
) -> None:
    """
    Jane stays beside the robot, at the destination if the step names one.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[
            FindPersonStep(person_descriptor="person wearing an orange coat"),
            escort,
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.escort_log == (expected_record,)
    assert state.robot_location == expected_location
    assert state.people_by_name[GuestName.JANE].location_identifier == expected_location
    assert state.person_beside_robot == GuestName.JANE


@pytest.mark.parametrize(
    ("descriptor", "expected_count"),
    [
        pytest.param("person", "2", id="anyone"),
        pytest.param("people wearing orange coats", "1", id="clothing"),
        pytest.param("lying persons", "0", id="nobody"),
    ],
)
def test_robot_counts_the_people_of_its_room(
    world_graph: WorldGraph,
    guest_state: SymbolicState,
    descriptor: str,
    expected_count: str,
) -> None:
    """
    In the kitchen, Jane stands in the open and Axel at the table.

    Angel is in the bedroom.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[CountPeopleStep(person_descriptor=descriptor)],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.last_result == expected_count


def test_found_person_takes_an_object(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    The words a search bound name the person who receives the apple.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[
            NavigateToLocationStep(location_name="side_table_1"),
            PickUpStep(object_name="apple_1"),
            NavigateToLocationStep(location_name="kitchen_1"),
            FindPersonStep(person_descriptor="person wearing an orange coat"),
            GiveStep(
                object_name="apple_1", person_name="person wearing an orange coat"
            ),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.object_places["apple_1"] == ObjectLocation(
        object_identifier="apple_1", location_identifier=GuestName.JANE
    )
    assert state.person_beside_robot == GuestName.JANE


def test_robot_answers_the_question_of_the_operator(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    The answered person stays beside the robot.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[
            NavigateToPersonStep(person_name=PersonName.OPERATOR),
            AnswerQuestionStep(person_name=PersonName.OPERATOR),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.answered_people == (PersonName.OPERATOR,)
    assert state.person_beside_robot == PersonName.OPERATOR


@pytest.mark.parametrize(
    ("oracle", "steps", "revealed", "expected_failure"),
    [
        pytest.param(
            TruthOracle(),
            [NavigateToPersonStep(person_name=GuestName.ANGEL)],
            set(),
            FailureKind.UNREVEALED_ENTITY,
            id="navigate to a guest the instruction did not name",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="bedroom_1"),
                FindPersonStep(person_descriptor="lying person"),
            ],
            set(),
            FailureKind.PERSON_NOT_FOUND,
            id="find nobody",
        ),
        pytest.param(
            BeliefOracle(),
            [FindPersonStep(person_descriptor="person")],
            set(),
            FailureKind.PERSON_NOT_FOUND,
            id="find a guest the map does not show",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="bedroom_1"),
                FindPersonStep(person_descriptor="person pointing to the left"),
            ],
            set(),
            FailureKind.PERSON_NOT_FOUND,
            id="find a guest in another room",
        ),
        pytest.param(
            TruthOracle(),
            [
                FindPersonStep(person_descriptor="person pointing to the left"),
                SayStep(text="hello"),
            ],
            set(),
            FailureKind.NO_LISTENER,
            id="talk to a guest who walked away",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToLocationStep(location_name="bedroom_1"),
                FindOutStep(person_name="waving person", feature=PersonFeature.NAME),
            ],
            set(),
            FailureKind.UNKNOWN_ENTITY,
            id="find out about words no search bound",
        ),
        pytest.param(
            TruthOracle(),
            [FindOutStep(person_name=GuestName.ANGEL, feature=PersonFeature.NAME)],
            {GuestName.ANGEL},
            FailureKind.WRONG_LOCATION,
            id="find out from afar",
        ),
        pytest.param(
            TruthOracle(),
            [
                FindPersonStep(person_descriptor="person wearing an orange coat"),
                FindOutStep(
                    person_name="person wearing an orange coat",
                    feature=PersonFeature.GESTURE,
                ),
            ],
            set(),
            FailureKind.FEATURE_UNKNOWN,
            id="find out the gesture of a person who makes none",
        ),
        pytest.param(
            TruthOracle(),
            [AnswerQuestionStep(person_name=PersonName.OPERATOR)],
            set(),
            FailureKind.WRONG_LOCATION,
            id="answer from afar",
        ),
        pytest.param(
            TruthOracle(),
            [FollowStep(person_name=GuestName.ANGEL)],
            {GuestName.ANGEL},
            FailureKind.WRONG_LOCATION,
            id="follow from afar",
        ),
        pytest.param(
            TruthOracle(),
            [GuideStep(person_name=GuestName.ANGEL, destination="kitchen_1")],
            {GuestName.ANGEL},
            FailureKind.WRONG_LOCATION,
            id="guide from afar",
        ),
        pytest.param(
            TruthOracle(),
            [
                NavigateToPersonStep(person_name=GuestName.ANGEL),
                GuideStep(person_name=GuestName.ANGEL, destination="garage_1"),
            ],
            {GuestName.ANGEL, "garage_1"},
            FailureKind.UNREVEALED_ENTITY,
            id="guide to a room that does not exist",
        ),
    ],
)
def test_people_step_that_cannot_run_names_the_reason(
    world_graph: WorldGraph,
    guest_state: SymbolicState,
    oracle: PerceptionOracle,
    steps: list[PlanStep],
    revealed: set[str],
    expected_failure: FailureKind,
) -> None:
    """
    Every step but the last runs.

    The robot starts in the kitchen, and the instruction names only the guests in
    *revealed*.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=oracle)

    outcome = run_steps(
        engine=engine,
        state=guest_state,
        steps=steps,
        allowed_identifiers=reveal_everything(world_graph=world_graph) | revealed,
    )

    assert outcome is expected_failure


# %% guests
@pytest.mark.parametrize(
    ("capability", "expected_posture"),
    [
        pytest.param(PlaceCapability.SEAT, PersonPosture.SITTING, id="seat"),
        pytest.param(PlaceCapability.BED, PersonPosture.LAYING, id="bed"),
        pytest.param(
            PlaceCapability.SUPPORTING_SURFACE, PersonPosture.STANDING, id="table"
        ),
    ],
)
def test_guest_takes_the_posture_the_place_suits(
    capability: PlaceCapability, expected_posture: PersonPosture
) -> None:
    """
    A guest sits on a seat, lies on a bed, and stands at anything else.
    """
    place = PlaceNode(
        identifier="place_1",
        label="place",
        room_identifier="kitchen_1",
        capabilities=frozenset({capability}),
    )

    assert GuestSpawner.suited_posture(place=place) is expected_posture


def test_guests_stay_where_people_can_be(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    Every guest name is used once, and every guest met at a place walks to the other
    room.

    Nobody waits at the fridge, and the map shows only the operator.
    """
    spawner = GuestSpawner(
        world_graph=world_graph,
        minimum_guest_count=len(GuestName),
        maximum_guest_count=len(GuestName),
        walking_guest_probability=1.0,
    )

    state = spawner.spawn_guests(state=start_state, random_number_generator=Random(0))

    guests = state.people[len(start_state.people) :]
    places = world_graph.places_by_identifier
    assert {guest.name for guest in guests} == set(GuestName)
    assert {guest.location_identifier for guest in guests} <= {
        "kitchen_1",
        "bedroom_1",
        "side_table_1",
        "desk_1",
    }
    for guest in guests:
        place = places.get(guest.location_identifier)
        assert guest.location_after_meeting == (
            None
            if place is None
            else ({"kitchen_1", "bedroom_1"} - {place.room_identifier}).pop()
        )
    assert state.believed_people == start_state.believed_people


def test_new_search_replaces_the_old_one_for_the_same_words(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    The words then name the person the robot found in the bedroom, not Jane.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[
            FindPersonStep(person_descriptor="standing person"),
            NavigateToLocationStep(location_name="bedroom_1"),
            FindPersonStep(person_descriptor="standing person"),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.discovered_people == {
        Discovery(words="standing person", found_identifiers=(GuestName.ANGEL,))
    }


def test_map_follows_a_guided_person(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    When the map shows every guest, guiding Jane moves her on the map as in the truth.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=BeliefOracle())

    state = run_steps(
        engine=engine,
        state=replace(guest_state, believed_people=guest_state.people),
        steps=[
            FindPersonStep(person_descriptor="person wearing an orange coat"),
            GuideStep(
                person_name="person wearing an orange coat", destination="bedroom_1"
            ),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph),
    )

    assert state.believed_people == state.people
    assert (
        state.believed_people_by_name[GuestName.JANE].location_identifier == "bedroom_1"
    )


def test_person_asked_for_a_feature_hears_the_result(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    The robot comes to the desk without a search, asks Angel the name and says it back.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=TruthOracle())

    state = run_steps(
        engine=engine,
        state=guest_state,
        steps=[
            NavigateToLocationStep(location_name="desk_1"),
            FindOutStep(person_name=GuestName.ANGEL, feature=PersonFeature.NAME),
            SayStep(text=SayToken.RESULT),
        ],
        allowed_identifiers=reveal_everything(world_graph=world_graph)
        | {GuestName.ANGEL},
    )

    assert state.speech_log == (
        SpokenRecord(listener_name=GuestName.ANGEL, text=GuestName.ANGEL),
    )
