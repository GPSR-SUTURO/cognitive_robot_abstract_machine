"""
Running the steps of a plan on symbolic states, and the situations an episode starts in.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from random import Random

import pytest
from cramspeech.plan_dataset.actions import (
    ActionDefinition,
    ActionTransitionEngine,
)
from cramspeech.plan_dataset.exceptions import (
    SeveralObjectsHeld,
)
from cramspeech.plan_dataset.simulation import (
    BeliefOracle,
    Discovery,
    EscortRecord,
    FailureKind,
    FoundOutRecord,
    GuestName,
    GuestSpawner,
    ObjectLocation,
    PerceptionOracle,
    PersonPosture,
    PersonState,
    SituationKind,
    SituationPerturber,
    SpokenRecord,
    SymbolicState,
    TruthOracle,
)
from cramspeech.planning_core.plan_language import (
    PersonFeature,
    PersonName,
    PlanAction,
    PlanStep,
    SayToken,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceCapability,
    PlaceNode,
    WorldGraph,
)
from krrood.utils import recursive_subclasses

from .conftest import reveal_everything


# %% helpers
def run_plan(
    *,
    oracle: PerceptionOracle,
    world_graph: WorldGraph,
    state: SymbolicState,
    plan: str,
    hidden: frozenset[str] = frozenset(),
) -> SymbolicState | FailureKind:
    """
    :param oracle: Tells the robot what it perceives.
    :param world_graph: The world the plan runs in.
    :param state: The moment before the first step.
    :param plan: Lines of plan text, of which all but the last have to succeed.
    :param hidden: Identifiers of the world the plan may not name.
    :return: The outcome of the last step.
    """
    engine = ActionTransitionEngine(world_graph=world_graph, oracle=oracle)
    allowed_identifiers = (
        reveal_everything(world_graph=world_graph) | {*GuestName, "garage_1", "cup_1"}
    ) - hidden
    steps = [PlanStep.parse_call(line=line) for line in plan.splitlines()]
    current = state
    for step in steps[:-1]:
        current = engine.apply_step(
            state=current, step=step, allowed_identifiers=allowed_identifiers
        )
        assert isinstance(current, SymbolicState), (step, current)
    return engine.apply_step(
        state=current, step=steps[-1], allowed_identifiers=allowed_identifiers
    )


def update_person(
    *, state: SymbolicState, name: str, **changes: object
) -> tuple[PersonState, ...]:
    """
    :param state: A moment with people.
    :param name: The person to change.
    :param changes: The fields of the person to replace.
    :return: The people of the moment, with the named person changed.
    """
    return tuple(
        replace(person, **changes) if person.name == name else person
        for person in state.people
    )


def located(*, object_identifier: str, location_identifier: str) -> ObjectLocation:
    """
    :param object_identifier: An object.
    :param location_identifier: The place or person that holds it.
    :return: The object at the location, enclosed if the location is the fridge.
    """
    return ObjectLocation(
        object_identifier=object_identifier,
        location_identifier=location_identifier,
        is_enclosed=location_identifier == "fridge_1",
    )


def discovered(*, words: str, found: tuple[str, ...]) -> frozenset[Discovery]:
    """
    :param words: The words of a search.
    :param found: The identifiers the search bound.
    :return: The one discovery of the moment.
    """
    return frozenset({Discovery(words=words, found_identifiers=found)})


# %% first moment
def test_first_moment_of_a_world(
    world_graph: WorldGraph, start_state: SymbolicState
) -> None:
    """
    The map hides what a closed container holds, a held object starts in the hand and
    can be put down and found, and a second held object is refused.
    """
    cup = HouseholdItemNode(identifier="cup_1", label="cup")
    held_world = replace(world_graph, held_objects=(cup,))
    held_state = SymbolicState.from_world_graph(
        world_graph=held_world,
        robot_location="kitchen_1",
        operator_location="kitchen_1",
    )

    after_putting_down = run_plan(
        oracle=TruthOracle(),
        world_graph=held_world,
        state=held_state,
        plan='navigate(location="side_table_1")\n'
        'place(object="cup_1", location="side_table_1")\n'
        'count(object="cup")',
    )

    tomato = located(object_identifier="tomato_1", location_identifier="fridge_1")
    assert start_state.object_places["tomato_1"] == tomato
    assert start_state.believed_object_locations == start_state.object_locations - {
        tomato
    }
    assert start_state.people == (
        PersonState(name=PersonName.OPERATOR, location_identifier="bedroom_1"),
    )
    assert held_state.held_object_identifier == cup.identifier
    assert after_putting_down.last_result == "1"
    with pytest.raises(SeveralObjectsHeld):
        SymbolicState.from_world_graph(
            world_graph=replace(
                world_graph,
                held_objects=(cup, HouseholdItemNode(identifier="cup_2", label="cup")),
            ),
            robot_location="kitchen_1",
            operator_location="kitchen_1",
        )


# %% object actions
@pytest.mark.parametrize(
    ("plan", "expected_after"),
    [
        pytest.param(
            'navigate(location="fridge_1")\n'
            'open(location="fridge_1")\n'
            'find(object="tomato")\n'
            'pick_up(object="tomato")\n'
            'close(location="fridge_1")\n'
            'navigate(person="operator")\n'
            'give(object="tomato", person="operator")\n'
            'say(text="here you are")',
            lambda start: replace(
                start,
                robot_location="bedroom_1",
                object_locations=start.object_locations
                - {start.object_places["tomato_1"]}
                | {
                    located(
                        object_identifier="tomato_1",
                        location_identifier=PersonName.OPERATOR,
                    )
                },
                believed_object_locations=start.believed_object_locations
                | {
                    located(
                        object_identifier="tomato_1",
                        location_identifier=PersonName.OPERATOR,
                    )
                },
                person_beside_robot=PersonName.OPERATOR,
                discovered_objects=discovered(words="tomato", found=("tomato_1",)),
                speech_log=(
                    SpokenRecord(
                        listener_name=PersonName.OPERATOR, text="here you are"
                    ),
                ),
            ),
            id="fetch from a closed fridge and hand over",
        ),
        pytest.param(
            'navigate(location="fridge_1")\n'
            'open(location="fridge_1")\n'
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'navigate(location="fridge_1")\n'
            'place(object="apple_1", location="fridge_1")',
            lambda start: replace(
                start,
                robot_location="fridge_1",
                open_containers=frozenset({"fridge_1"}),
                object_locations=start.object_locations
                - {start.object_places["apple_1"]}
                | {
                    located(object_identifier="apple_1", location_identifier="fridge_1")
                },
                believed_object_locations=start.believed_object_locations
                - {start.object_places["apple_1"]}
                | {
                    located(object_identifier="apple_1", location_identifier="fridge_1")
                },
            ),
            id="place into an open container",
        ),
        pytest.param(
            'navigate(person="operator")\ncount(object="fruit")\nsay(text="<result>")',
            lambda start: replace(
                start,
                robot_location="bedroom_1",
                person_beside_robot=PersonName.OPERATOR,
                speech_log=(SpokenRecord(listener_name=PersonName.OPERATOR, text="1"),),
            ),
            id="count and say the count once",
        ),
        pytest.param(
            'find(object="knife", superlative="biggest")',
            lambda start: replace(
                start,
                robot_location="side_table_1",
                last_result="knife",
                discovered_objects=discovered(words="knife", found=("knife_1",)),
            ),
            id="comparing search walks to the object",
        ),
        pytest.param(
            'navigate(location="fridge_1")\n'
            'open(location="fridge_1")\n'
            'navigate(location="kitchen_1")\n'
            'find(object="food")',
            lambda start: replace(
                start,
                robot_location="side_table_1",
                open_containers=frozenset({"fridge_1"}),
                discovered_objects=discovered(
                    words="food", found=("apple_1", "tomato_1")
                ),
            ),
            id="search finds objects in the order of the world",
        ),
    ],
)
def test_object_step_changes_the_state(
    world_graph: WorldGraph,
    start_state: SymbolicState,
    plan: str,
    expected_after: Callable[[SymbolicState], SymbolicState],
) -> None:
    """
    The steps leave the state as the expected one, the truth and the map moving
    together.
    """
    state = run_plan(
        oracle=TruthOracle(), world_graph=world_graph, state=start_state, plan=plan
    )

    assert state == expected_after(start_state)


@pytest.mark.parametrize(
    ("plan", "truth_result"),
    [
        pytest.param(
            'navigate(location="desk_1")\ncount(object="fruit")',
            "1",
            id="count objects",
        ),
        pytest.param(
            'navigate(location="desk_1")\ncount(person="person")',
            "1",
            id="count people",
        ),
        pytest.param(
            'navigate(person="operator")\nfind_out(person="operator", feature="name")',
            PersonName.OPERATOR,
            id="find out",
        ),
        pytest.param(
            'find(object="knife", superlative="biggest")',
            "knife",
            id="comparing search",
        ),
    ],
)
@pytest.mark.parametrize(
    ("oracle", "is_truth"),
    [
        pytest.param(TruthOracle(), True, id="truth"),
        pytest.param(BeliefOracle(), False, id="belief"),
    ],
)
def test_result_is_the_real_value_only_under_the_truth(
    world_graph: WorldGraph,
    guest_state: SymbolicState,
    oracle: PerceptionOracle,
    is_truth: bool,
    plan: str,
    truth_result: str,
) -> None:
    """
    Where the robot counts, compares or finds out, the truth leaves what is there and
    the belief leaves the token for a result it cannot know.
    """
    state = run_plan(
        oracle=oracle, world_graph=world_graph, state=guest_state, plan=plan
    )

    assert state.last_result == (truth_result if is_truth else SayToken.RESULT)


# %% steps that cannot run
@pytest.mark.parametrize(
    ("plan", "expected_failure"),
    [
        ('navigate(location="garage_1")', FailureKind.UNREVEALED_ENTITY),
        (
            'navigate(person="Angel")\nguide(person="Angel", destination="garage_1")',
            FailureKind.UNREVEALED_ENTITY,
        ),
        ('navigate(person="alice")', FailureKind.UNKNOWN_ENTITY),
        (
            'navigate(location="bedroom_1")\n'
            'find_out(person="waving person", feature="name")',
            FailureKind.UNKNOWN_ENTITY,
        ),
        (
            'navigate(location="side_table_1")\nopen(location="side_table_1")',
            FailureKind.NOT_OPENABLE,
        ),
        ('open(location="fridge_1")', FailureKind.WRONG_LOCATION),
        ('pick_up(object="apple_1")', FailureKind.WRONG_LOCATION),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'place(object="apple_1", location="desk_1")',
            FailureKind.WRONG_LOCATION,
        ),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'give(object="apple_1", person="operator")',
            FailureKind.WRONG_LOCATION,
        ),
        ('find_out(person="Angel", feature="name")', FailureKind.WRONG_LOCATION),
        ('answer_question(person="operator")', FailureKind.WRONG_LOCATION),
        ('follow(person="Angel")', FailureKind.WRONG_LOCATION),
        ('guide(person="Angel", destination="kitchen_1")', FailureKind.WRONG_LOCATION),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'navigate(location="fridge_1")\n'
            'open(location="fridge_1")',
            FailureKind.HAND_NOT_EMPTY,
        ),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'pick_up(object="knife_1")',
            FailureKind.HAND_NOT_EMPTY,
        ),
        (
            'navigate(location="fridge_1")\nopen(location="fridge_1")\nopen(location="fridge_1")',
            FailureKind.CONTAINER_ALREADY_OPEN,
        ),
        (
            'navigate(location="fridge_1")\nclose(location="fridge_1")',
            FailureKind.CONTAINER_CLOSED,
        ),
        (
            'navigate(location="fridge_1")\npick_up(object="tomato_1")',
            FailureKind.CONTAINER_CLOSED,
        ),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'navigate(location="fridge_1")\n'
            'place(object="apple_1", location="fridge_1")',
            FailureKind.CONTAINER_CLOSED,
        ),
        (
            'navigate(location="fridge_1")\nfind(object="tomato")',
            FailureKind.OBJECT_NOT_FOUND,
        ),
        ('pick_up(object="fruit")', FailureKind.OBJECT_NOT_DISCOVERED),
        (
            'navigate(location="fridge_1")\n'
            'open(location="fridge_1")\n'
            'pick_up(object="tomato_1")',
            FailureKind.OBJECT_MAPPED_ELSEWHERE,
        ),
        (
            'place(object="apple_1", location="kitchen_1")',
            FailureKind.NOT_HOLDING_OBJECT,
        ),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'place(object="knife_1", location="side_table_1")',
            FailureKind.NOT_HOLDING_OBJECT,
        ),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'navigate(location="desk_1")\n'
            'find(object="fruit")\n'
            'place(object="fruit", location="desk_1")',
            FailureKind.NOT_HOLDING_OBJECT,
        ),
        (
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'place(object="apple_1", location="kitchen_1")',
            FailureKind.NOT_A_PLACE,
        ),
        ('say(text="<greeting>")', FailureKind.NO_LISTENER),
        (
            'find(person="person pointing to the left")\nsay(text="hello")',
            FailureKind.NO_LISTENER,
        ),
        (
            'navigate(person="operator")\nsay(text="<result>")',
            FailureKind.MISSING_RESULT,
        ),
        (
            'navigate(location="bedroom_1")\nfind(person="lying person")',
            FailureKind.PERSON_NOT_FOUND,
        ),
        (
            'navigate(location="bedroom_1")\nfind(person="person pointing to the left")',
            FailureKind.PERSON_NOT_FOUND,
        ),
        (
            'find(person="person wearing an orange coat")\n'
            'find_out(person="person wearing an orange coat", feature="gesture")',
            FailureKind.FEATURE_UNKNOWN,
        ),
    ],
)
def test_step_that_cannot_run_names_the_reason(
    world_graph: WorldGraph,
    guest_state: SymbolicState,
    plan: str,
    expected_failure: FailureKind,
) -> None:
    """
    Every step but the last runs.

    The robot starts in the kitchen with an empty hand, and the instruction names every
    place, person and object. A word names the fruit a search found last, not the fruit
    in the hand.
    """
    outcome = run_plan(
        oracle=TruthOracle(), world_graph=world_graph, state=guest_state, plan=plan
    )

    assert outcome is expected_failure


@pytest.mark.parametrize(
    ("oracle", "hidden", "plan", "expected_failure"),
    [
        pytest.param(
            TruthOracle(),
            {"desk_1"},
            'navigate(location="desk_1")',
            FailureKind.UNREVEALED_ENTITY,
            id="navigate to an unrevealed place",
        ),
        pytest.param(
            TruthOracle(),
            {"tomato_1"},
            'pick_up(object="tomato_1")',
            FailureKind.UNREVEALED_ENTITY,
            id="pick up an unrevealed object",
        ),
        pytest.param(
            TruthOracle(),
            {GuestName.ANGEL},
            'navigate(person="Angel")',
            FailureKind.UNREVEALED_ENTITY,
            id="navigate to a guest the instruction did not name",
        ),
        pytest.param(
            BeliefOracle(),
            set(),
            'navigate(location="fridge_1")\n'
            'open(location="fridge_1")\n'
            'pick_up(object="tomato_1")',
            FailureKind.OBJECT_NOT_FOUND,
            id="pick up what the map does not show",
        ),
        pytest.param(
            BeliefOracle(),
            set(),
            'find(person="person")',
            FailureKind.PERSON_NOT_FOUND,
            id="find a guest the map does not show",
        ),
    ],
)
def test_step_cannot_run_on_what_is_hidden_from_it(
    world_graph: WorldGraph,
    guest_state: SymbolicState,
    oracle: PerceptionOracle,
    hidden: set[str],
    plan: str,
    expected_failure: FailureKind,
) -> None:
    """
    A step fails on an entity the instruction did not name, or the map does not show.
    """
    outcome = run_plan(
        oracle=oracle,
        world_graph=world_graph,
        state=guest_state,
        plan=plan,
        hidden=frozenset(hidden),
    )

    assert outcome is expected_failure


def test_every_step_has_an_action_definition() -> None:
    """
    A step of the plan language without a definition would fail only in a plan that uses
    it.
    """
    assert set(ActionDefinition.definitions_by_step_type) == set(
        recursive_subclasses(PlanStep)
    )


# %% situations
@pytest.fixture
def perturber(world_graph: WorldGraph) -> SituationPerturber:
    """
    :return: Makes situations in the shared world.
    """
    return SituationPerturber(world_graph=world_graph)


@pytest.mark.parametrize(
    ("kind", "expected_after"),
    [
        pytest.param(
            SituationKind.CLEAN_MAP, lambda start, moved: start, id="clean map"
        ),
        pytest.param(
            SituationKind.OPEN_CONTAINER,
            lambda start, moved: replace(
                start,
                open_containers=frozenset({"fridge_1"}),
                believed_object_locations=start.object_locations,
            ),
            id="open container shows what it holds",
        ),
        pytest.param(
            SituationKind.UNMAPPED_OBJECT,
            lambda start, moved: replace(
                start,
                believed_object_locations=start.believed_object_locations - {moved},
            ),
            id="unmapped object is missing only from the map",
        ),
        pytest.param(
            SituationKind.ROBOT_HOLDING_OBJECT,
            lambda start, moved: replace(
                start,
                held_object_identifier=moved.object_identifier,
                object_locations=start.object_locations - {moved},
                believed_object_locations=start.believed_object_locations - {moved},
            ),
            id="held object is at no place",
        ),
        pytest.param(
            SituationKind.OCCUPIED_HAND,
            lambda start, moved: replace(
                start,
                held_object_identifier=moved.object_identifier,
                object_locations=start.object_locations - {moved},
                believed_object_locations=start.believed_object_locations - {moved},
            ),
            id="object in the way is at no place",
        ),
    ],
)
def test_situation_changes_the_state_as_it_means(
    perturber: SituationPerturber,
    start_state: SymbolicState,
    kind: SituationKind,
    expected_after: Callable[[SymbolicState, ObjectLocation | None], SymbolicState],
) -> None:
    """
    Each situation changes the truth and the map in its own way and nothing else.
    """
    situation = perturber.perturb_state(
        state=start_state, kind=kind, random_number_generator=Random(0)
    )

    assert situation.kind is kind
    moved = start_state.object_places.get(situation.changed_identifier)
    assert situation.state == expected_after(start_state, moved)


def test_stale_object_is_elsewhere_than_the_map_shows(
    world_graph: WorldGraph, perturber: SituationPerturber, start_state: SymbolicState
) -> None:
    """
    Only objects in plain sight move, to other furniture in plain sight, and the map is
    unchanged.
    """
    situation = perturber.perturb_state(
        state=start_state,
        kind=SituationKind.STALE_OBJECT_LOCATION,
        random_number_generator=Random(0),
    )

    places = world_graph.places_by_identifier
    moved = situation.changed_identifier
    true_place = situation.state.object_places[moved].location_identifier
    assert set(perturber.find_movable_objects(state=start_state)) == {
        location
        for location in start_state.object_locations
        if places[location.location_identifier].has_open_surface
    }
    assert places[true_place].has_open_surface
    assert true_place != start_state.object_places[moved].location_identifier
    assert situation.state.believed_object_places == start_state.believed_object_places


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
        SituationKind.OCCUPIED_HAND,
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


@pytest.mark.parametrize(
    ("plan", "expected_after"),
    [
        pytest.param(
            'navigate(location="bedroom_1")\n'
            'find(person="waving person")\n'
            'find_out(person="waving person", feature="clothing")\n'
            'navigate(person="operator")\n'
            'say(text="<result>")',
            lambda start: replace(
                start,
                robot_location="bedroom_1",
                person_beside_robot=PersonName.OPERATOR,
                discovered_people=discovered(
                    words="waving person", found=(GuestName.ANGEL,)
                ),
                speech_log=(
                    SpokenRecord(listener_name=PersonName.OPERATOR, text="red jacket"),
                ),
                found_out_log=(
                    FoundOutRecord(
                        person_name=GuestName.ANGEL, feature=PersonFeature.CLOTHING
                    ),
                ),
            ),
            id="tell the operator what a guest wears",
        ),
        pytest.param(
            'find(person="person pointing to the left")',
            lambda start: replace(
                start,
                robot_location="side_table_1",
                discovered_people=discovered(
                    words="person pointing to the left", found=(GuestName.AXEL,)
                ),
                people=update_person(
                    state=start,
                    name=GuestName.AXEL,
                    location_identifier="bedroom_1",
                    location_after_meeting=None,
                ),
            ),
            id="a guest walks away once met",
        ),
        pytest.param(
            'find(person="person wearing an orange coat")\n'
            'guide(person="person wearing an orange coat", destination="bedroom_1")',
            lambda start: replace(
                start,
                robot_location="bedroom_1",
                person_beside_robot=GuestName.JANE,
                discovered_people=discovered(
                    words="person wearing an orange coat", found=(GuestName.JANE,)
                ),
                people=update_person(
                    state=start, name=GuestName.JANE, location_identifier="bedroom_1"
                ),
                escort_log=(
                    EscortRecord(
                        person_name=GuestName.JANE,
                        action=PlanAction.GUIDE,
                        destination="bedroom_1",
                    ),
                ),
            ),
            id="guide a guest to a destination",
        ),
        pytest.param(
            'find(person="person wearing an orange coat")\n'
            'follow(person="person wearing an orange coat")',
            lambda start: replace(
                start,
                person_beside_robot=GuestName.JANE,
                discovered_people=discovered(
                    words="person wearing an orange coat", found=(GuestName.JANE,)
                ),
                escort_log=(
                    EscortRecord(person_name=GuestName.JANE, action=PlanAction.FOLLOW),
                ),
            ),
            id="follow a guest without a destination",
        ),
        pytest.param(
            'navigate(location="side_table_1")\n'
            'pick_up(object="apple_1")\n'
            'navigate(location="kitchen_1")\n'
            'find(person="person wearing an orange coat")\n'
            'give(object="apple_1", person="person wearing an orange coat")',
            lambda start: replace(
                start,
                robot_location="kitchen_1",
                person_beside_robot=GuestName.JANE,
                object_locations=start.object_locations
                - {start.object_places["apple_1"]}
                | {
                    located(
                        object_identifier="apple_1", location_identifier=GuestName.JANE
                    )
                },
                believed_object_locations=start.believed_object_locations
                - {start.object_places["apple_1"]}
                | {
                    located(
                        object_identifier="apple_1", location_identifier=GuestName.JANE
                    )
                },
                discovered_people=discovered(
                    words="person wearing an orange coat", found=(GuestName.JANE,)
                ),
            ),
            id="give an object to a found guest",
        ),
        pytest.param(
            'navigate(person="operator")\nanswer_question(person="operator")',
            lambda start: replace(
                start,
                robot_location="bedroom_1",
                person_beside_robot=PersonName.OPERATOR,
                answered_people=(PersonName.OPERATOR,),
            ),
            id="answer the question of the operator",
        ),
        pytest.param(
            'find(person="standing person")\n'
            'navigate(location="bedroom_1")\n'
            'find(person="standing person")',
            lambda start: replace(
                start,
                robot_location="desk_1",
                person_beside_robot=GuestName.ANGEL,
                discovered_people=discovered(
                    words="standing person", found=(GuestName.ANGEL,)
                ),
            ),
            id="a new search replaces the old one for the same words",
        ),
        pytest.param(
            'navigate(location="desk_1")\n'
            'find_out(person="Angel", feature="name")\n'
            'say(text="<result>")',
            lambda start: replace(
                start,
                robot_location="desk_1",
                person_beside_robot=GuestName.ANGEL,
                speech_log=(
                    SpokenRecord(listener_name=GuestName.ANGEL, text=GuestName.ANGEL),
                ),
                found_out_log=(
                    FoundOutRecord(
                        person_name=GuestName.ANGEL, feature=PersonFeature.NAME
                    ),
                ),
            ),
            id="a guest asked for a feature hears the result",
        ),
        pytest.param(
            'count(person="person")',
            lambda start: replace(start, last_result="2"),
            id="count anyone in the room",
        ),
        pytest.param(
            'count(person="people wearing orange coats")',
            lambda start: replace(start, last_result="1"),
            id="count by clothing",
        ),
        pytest.param(
            'count(person="lying persons")',
            lambda start: replace(start, last_result="0"),
            id="count nobody",
        ),
    ],
)
def test_people_step_changes_the_state(
    world_graph: WorldGraph,
    guest_state: SymbolicState,
    plan: str,
    expected_after: Callable[[SymbolicState], SymbolicState],
) -> None:
    """
    The robot starts in the kitchen, where Jane stands in the open and Axel at the
    table, and the steps leave the state as the expected one.
    """
    state = run_plan(
        oracle=TruthOracle(), world_graph=world_graph, state=guest_state, plan=plan
    )

    assert state == expected_after(guest_state)


# %% guests
def test_map_follows_a_guided_guest(
    world_graph: WorldGraph, guest_state: SymbolicState
) -> None:
    """
    When the map shows every guest, guiding Jane moves her on the map as in the truth.
    """
    state = run_plan(
        oracle=BeliefOracle(),
        world_graph=world_graph,
        state=replace(guest_state, believed_people=guest_state.people),
        plan='find(person="person wearing an orange coat")\n'
        'guide(person="person wearing an orange coat", destination="bedroom_1")',
    )

    assert state.believed_people == state.people
    assert (
        state.believed_people_by_name[GuestName.JANE].location_identifier == "bedroom_1"
    )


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
