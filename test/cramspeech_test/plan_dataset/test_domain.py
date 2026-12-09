"""
Running the steps of a plan on symbolic states, and the situations an episode starts in.
"""

from __future__ import annotations

from dataclasses import replace
from random import Random

import pytest

from cramspeech.plan_dataset.domain import (
    ActionTransitionEngine,
    BeliefOracle,
    FailureKind,
    ObjectDiscovery,
    ObjectLocation,
    PerceptionOracle,
    PersonState,
    SituationKind,
    SituationPerturber,
    SpokenRecord,
    SymbolicState,
    TruthOracle,
)
from cramspeech.plan_dataset.exceptions import SeveralObjectsHeld
from cramspeech.plan_dataset.plan_language import (
    CloseStep,
    CountObjectsStep,
    FindObjectStep,
    GiveStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    OpenStep,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.plan_dataset.world import HouseholdItemNode, ObjectNode, WorldGraph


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
            {ObjectDiscovery(words="tomato", object_identifiers=("tomato_1",))}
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
