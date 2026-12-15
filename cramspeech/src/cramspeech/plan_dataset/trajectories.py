"""
The conversations of an oracle that plans an instruction with the world query tool and
asks only with words a model could know.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from random import Random

from krrood.entity_query_language.verbalization.morphology import ensure_plural
from typing_extensions import Sequence

from cramspeech.plan_dataset.command_binder import DrawnInstruction
from cramspeech.planning_core.conversation import (
    PlanningConversation,
    PlanTurn,
    QueryExchange,
    QueryTurn,
)
from cramspeech.planning_core.eql import EqlQuery, QueryVariable, WorldQueryEngine
from cramspeech.planning_core.plan_language import (
    FindObjectStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PickUpStep,
    PlaceStep,
    PlanKeyword,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.planning_core.world import PlaceCapability, PlaceNode, WorldGraph


# %% vocabulary
class QueryStrategy(StrEnum):
    """
    How the oracle asks for what it needs to know.
    """

    ONE_BY_ONE = "one_by_one"
    """
    One query per turn, with the words of the instruction and of the answers so far.
    """

    BATCHED = "batched"
    """
    All lookups that the instruction alone allows in one turn.
    """

    SPECIFIC = "specific"
    """
    One query per turn, with every condition the instruction gives for the lookup.
    """

    RECOVERING = "recovering"
    """
    One query per turn, where one lookup first asks a wrong query that finds nothing.
    """


class QueryPath(StrEnum):
    """
    The attributes a test of a query is about.
    """

    ROOM_NAMES = "room.names"
    """
    The names of a room.
    """

    PLACE_NAMES = "place.names"
    """
    The names of a place.
    """

    PLACE_ROOM_NAMES = "place.room.names"
    """
    The names of the room of a place.
    """

    PLACE_CAPABILITIES = "place.capabilities"
    """
    What a place can be used for, whose values the tool defines.
    """

    ITEM_NAMES = "item.names"
    """
    The names of an object.
    """

    ITEM_PLACE_NAMES = "item.place.names"
    """
    The names of the place of an object.
    """

    ITEM_ROOM_NAMES = "item.room.names"
    """
    The names of the room of an object.
    """


# %% queries
@dataclass(frozen=True, kw_only=True)
class QueryTest:
    """
    One condition of a query: a word among the values of an attribute.
    """

    path: QueryPath
    """
    The attribute that has to hold the word.
    """

    word: str
    """
    The word to look for.
    """

    @property
    def text(self) -> str:
        """
        The condition as the query writes it.
        """
        return f"contains({self.path}, '{self.word}')"

    def is_read_in(self, *, text: str) -> bool:
        """
        :param text: Everything the model has read, in lower case.
        :return: Whether the word or its plural is in the text. A capability is part of
            the tool and needs no reading.
        """
        return (
            self.path is QueryPath.PLACE_CAPABILITIES
            or self.word.casefold() in text
            or ensure_plural(self.word).casefold() in text
        )


@dataclass(frozen=True, kw_only=True)
class CandidateQuery:
    """
    A query the oracle may ask: what it ranges over and the conditions it sets.
    """

    variable: QueryVariable
    """
    The kind of thing the query asks for.
    """

    tests: tuple[QueryTest, ...] = ()
    """
    The conditions, none for every thing of the kind.
    """

    @property
    def query(self) -> EqlQuery:
        """
        The query text.
        """
        conditions = ", ".join(test.text for test in self.tests)
        where = f".where({conditions})" if conditions else ""
        return EqlQuery(eql=f"an(entity({self.variable}){where})")

    def is_read_in(self, *, text: str) -> bool:
        """
        :param text: Everything the model has read, in lower case.
        :return: Whether every word of the query is in the text.
        """
        return all(test.is_read_in(text=text) for test in self.tests)

    def mistakes(self) -> tuple[CandidateQuery, ...]:
        """
        :return: Queries that go wrong with the first word: its plural, and the word
            asked of what it does not name.
        """
        if not self.tests or self.tests[0].path is QueryPath.PLACE_CAPABILITIES:
            return ()
        first, *others = self.tests
        wrong_variable, wrong_path = {
            QueryVariable.ITEM: (QueryVariable.PLACE, QueryPath.PLACE_NAMES),
            QueryVariable.PLACE: (QueryVariable.ITEM, QueryPath.ITEM_NAMES),
            QueryVariable.ROOM: (QueryVariable.PLACE, QueryPath.PLACE_NAMES),
        }[self.variable]
        return (
            replace(
                self, tests=(replace(first, word=ensure_plural(first.word)), *others)
            ),
            CandidateQuery(
                variable=wrong_variable,
                tests=(QueryTest(path=wrong_path, word=first.word),),
            ),
        )


@dataclass(frozen=True, kw_only=True)
class Lookup:
    """
    Something the oracle has to find out before the plan names it.
    """

    candidates: tuple[CandidateQuery, ...]
    """
    The queries that may find it out, the first that works wins.
    """

    location: str | None = None
    """
    The room or place the answer has to name, or none if any answer does.
    """


# %% oracle
@dataclass(kw_only=True)
class OracleTrajectoryBuilder:
    """
    Writes the conversation of a model that knows the plan and asks for each location
    of it before the plan names it, with words it has read.
    """

    world_graph: WorldGraph
    """
    The world as the map of the episode shows it.
    """

    strategy: QueryStrategy = QueryStrategy.ONE_BY_ONE
    """
    How the oracle asks.
    """

    maximum_turn_query_count: int = 4
    """
    The most queries of one turn, as many as the grammar of the inference allows.
    """

    maximum_places_per_capability: int = 3
    """
    The most places a capability may name to single out few places.
    """

    def build_conversation(
        self, *, drawn_instruction: DrawnInstruction
    ) -> PlanningConversation:
        """
        :param drawn_instruction: An instruction about the world, with its plan.
        :return: The queries of the strategy for each location the plan names that no
            earlier answer named, and for what a refusal needs, and then the plan.
        """
        state = drawn_instruction.state
        engine = WorldQueryEngine.from_snapshot(
            snapshot=state.to_believed_snapshot(world_graph=self.world_graph)
        )
        if self.is_openable(location=state.robot_location):
            engine.revealed_location_identifiers.discard(state.robot_location)
        lookups = self.collect_lookups(drawn_instruction=drawn_instruction)
        exchanges: list[QueryExchange] = []
        asked: list[CandidateQuery] = []
        while True:
            text = "\n".join(
                [
                    drawn_instruction.sentence,
                    state.robot_location,
                    *(
                        response
                        for exchange in exchanges
                        for response in exchange.responses
                    ),
                ]
            ).casefold()
            candidates = self.choose_candidates(
                lookups=[
                    lookup
                    for lookup in lookups
                    if not self.is_answered(lookup=lookup, engine=engine, asked=asked)
                ],
                engine=engine,
                text=text,
            )
            if not candidates:
                break
            asked += candidates
            exchanges.append(
                QueryExchange(
                    turn=QueryTurn(queries=tuple(c.query for c in candidates)),
                    responses=tuple(
                        engine.execute_query(query=candidate.query).text
                        for candidate in candidates
                    ),
                )
            )
        if self.strategy is QueryStrategy.RECOVERING:
            exchanges = self.insert_mistake(
                exchanges=exchanges,
                asked=asked,
                engine=engine,
                random_number_generator=Random(drawn_instruction.sentence),
            )
        return PlanningConversation(
            instruction=drawn_instruction.sentence,
            robot_location=state.robot_location,
            exchanges=tuple(exchanges),
            plan_turn=PlanTurn(plan=drawn_instruction.plan),
        )

    # %% what to find out
    def collect_lookups(self, *, drawn_instruction: DrawnInstruction) -> list[Lookup]:
        """
        :param drawn_instruction: An instruction about the world, with its plan.
        :return: For each command, the locations its steps name in order, and where its
            plan refuses, the locations its words mention and for a missing object each
            of its words. Where the plan first puts down what the robot holds, also the
            object it takes instead, since only an answer about objects names the held one.
        """
        lookups = []
        commands = zip(
            drawn_instruction.plan.commands,
            drawn_instruction.command_mentions,
            strict=True,
        )
        for command_plan, mentions in commands:
            steps = command_plan.steps
            for index, step in enumerate(steps):
                object_word = self.searched_object_word(later_steps=steps[index + 1 :])
                lookups += [
                    self.locate(location=location, object_word=object_word)
                    for location in self.location_identifiers(step=step)
                ]
                if (
                    isinstance(step, PlaceStep)
                    and step.item_name == drawn_instruction.state.held_object_identifier
                ):
                    [taken_object, *_] = [
                        later_step
                        for later_step in steps[index + 1 :]
                        if isinstance(later_step, PickUpStep)
                    ]
                    lookups.append(
                        self.ask_for_object(word=self.object_word(step=taken_object))
                    )
            refusals = {step.text for step in steps if isinstance(step, SayStep)}
            if refusals & {SayToken.NOT_FOUND, SayToken.CANNOT_DO}:
                lookups += [
                    self.locate(location=location, object_word=None)
                    for location in sorted(mentions.location_identifiers)
                ]
            if SayToken.NOT_FOUND in refusals:
                lookups += [
                    self.ask_for_object(word=word)
                    for word in sorted(mentions.object_names)
                ]
        return lookups

    @staticmethod
    def ask_for_object(*, word: str) -> Lookup:
        """
        :param word: A word for an object.
        :return: The lookup that asks for the word, whatever the answer is.
        """
        return Lookup(
            candidates=(
                CandidateQuery(
                    variable=QueryVariable.ITEM,
                    tests=(QueryTest(path=QueryPath.ITEM_NAMES, word=word),),
                ),
            )
        )

    @staticmethod
    def location_identifiers(*, step: PlanStep) -> tuple[str, ...]:
        """
        :param step: A step of a plan.
        :return: The rooms and places the step names.
        """
        return tuple(
            value
            for keyword, value in step.keyword_arguments().items()
            if keyword in (PlanKeyword.LOCATION, PlanKeyword.DESTINATION)
        )

    def searched_object_word(self, *, later_steps: Sequence[PlanStep]) -> str | None:
        """
        :param later_steps: The steps after a step that names a location.
        :return: The type of the first object the plan finds or takes before the robot
            moves on, or none.
        """
        for step in later_steps:
            if isinstance(step, (NavigateToLocationStep, NavigateToPersonStep)):
                return None
            if not isinstance(step, (FindObjectStep, PickUpStep)):
                continue
            return self.object_word(step=step)
        return None

    def object_word(self, *, step: FindObjectStep | PickUpStep) -> str:
        """
        :param step: A step that finds or takes an object.
        :return: The type of the object, or the words the step names it by.
        """
        item = self.world_graph.objects_by_identifier.get(step.item_name)
        return step.item_name if item is None else item.label

    def is_openable(self, *, location: str) -> bool:
        """
        :param location: A room or place.
        :return: Whether it is a place with doors or drawers.
        """
        return (
            location in self.world_graph.places_by_identifier
            and PlaceCapability.OPENABLE
            in self.world_graph.places_by_identifier[location].capabilities
        )

    # %% how to ask
    def locate(self, *, location: str, object_word: str | None) -> Lookup:
        """
        :param location: A room or place the plan names.
        :param object_word: The type of the object the plan looks for there, if any.
        :return: The lookup of the location, whose candidates run from the object and
            the names of the location to the capabilities of a place and last to every
            room. With the specific strategy, the candidates with the conditions of
            the instruction come first.
        """
        graph = self.world_graph
        if location in graph.rooms_by_identifier:
            kind = graph.rooms_by_identifier[location].kind
            object_context = QueryTest(path=QueryPath.ITEM_ROOM_NAMES, word=kind)
            named = [
                CandidateQuery(
                    variable=QueryVariable.ROOM,
                    tests=(QueryTest(path=QueryPath.ROOM_NAMES, word=kind),),
                )
            ]
            specific_named = []
            capabilities = []
        else:
            place = graph.places_by_identifier[location]
            kind = graph.rooms_by_identifier[place.room_identifier].kind
            object_context = QueryTest(
                path=QueryPath.ITEM_PLACE_NAMES, word=place.label
            )
            label = QueryTest(path=QueryPath.PLACE_NAMES, word=place.label)
            room = QueryTest(path=QueryPath.PLACE_ROOM_NAMES, word=kind)
            named = [
                CandidateQuery(variable=QueryVariable.PLACE, tests=tests)
                for tests in ((label,), (label, room))
            ]
            specific_named = named[1:]
            capabilities = [
                CandidateQuery(
                    variable=QueryVariable.PLACE,
                    tests=(
                        QueryTest(path=QueryPath.PLACE_CAPABILITIES, word=capability),
                    ),
                )
                for capability in self.selective_capabilities(place=place)
            ]
        object_queries, specific_object_queries = [], []
        if object_word is not None:
            object_test = QueryTest(path=QueryPath.ITEM_NAMES, word=object_word)
            object_queries = [
                CandidateQuery(variable=QueryVariable.ITEM, tests=(object_test,))
            ]
            specific_object_queries = [
                CandidateQuery(
                    variable=QueryVariable.ITEM, tests=(object_test, object_context)
                )
            ]
        specific = (
            [*specific_object_queries, *specific_named]
            if self.strategy is QueryStrategy.SPECIFIC
            else []
        )
        return Lookup(
            location=location,
            candidates=(
                *specific,
                *object_queries,
                *named,
                *capabilities,
                CandidateQuery(variable=QueryVariable.ROOM),
            ),
        )

    def selective_capabilities(self, *, place: PlaceNode) -> list[PlaceCapability]:
        """
        :param place: A place.
        :return: Its capabilities that few places have, the trash receptacle first.
        """
        return [
            capability
            for capability in sorted(
                place.capabilities,
                key=lambda capability: (
                    capability is not PlaceCapability.TRASH_RECEPTACLE,
                    capability,
                ),
            )
            if sum(
                capability in other.capabilities for other in self.world_graph.places
            )
            <= self.maximum_places_per_capability
        ]

    @staticmethod
    def is_answered(
        *, lookup: Lookup, engine: WorldQueryEngine, asked: Sequence[CandidateQuery]
    ) -> bool:
        """
        :param lookup: Something to find out.
        :param engine: The query tool of the conversation.
        :param asked: The queries asked so far.
        :return: Whether an answer named the location, or a query has asked for the
            word.
        """
        if lookup.location is not None:
            return lookup.location in engine.revealed_location_identifiers
        word = lookup.candidates[0].tests[0].word
        return any(test.word == word for query in asked for test in query.tests)

    def choose_candidates(
        self, *, lookups: Sequence[Lookup], engine: WorldQueryEngine, text: str
    ) -> list[CandidateQuery]:
        """
        :param lookups: What is still to find out, in order.
        :param engine: The query tool of the conversation.
        :param text: Everything the model has read so far, in lower case.
        :return: The queries of the next turn: one, or with the batched strategy as
            many as the instruction alone allows, the query for every room only where
            nothing else can be asked. For each lookup the first query whose words
            were read and whose answer names the location.
        """
        limit = (
            self.maximum_turn_query_count
            if self.strategy is QueryStrategy.BATCHED
            else 1
        )
        for with_every_room in dict.fromkeys(
            (self.strategy is not QueryStrategy.BATCHED, True)
        ):
            chosen: list[CandidateQuery] = []
            named: set[str] = set()
            for lookup in lookups:
                if len(chosen) == limit:
                    break
                if lookup.location in named:
                    continue
                for candidate in lookup.candidates:
                    if not (
                        (candidate.tests or with_every_room)
                        and candidate.is_read_in(text=text)
                    ):
                        continue
                    locations = engine.answer_query(
                        query=candidate.query
                    ).location_identifiers
                    if lookup.location is None or lookup.location in locations:
                        if candidate not in chosen:
                            chosen.append(candidate)
                        named |= locations
                        break
            if chosen:
                return chosen
        return []

    @staticmethod
    def insert_mistake(
        *,
        exchanges: list[QueryExchange],
        asked: Sequence[CandidateQuery],
        engine: WorldQueryEngine,
        random_number_generator: Random,
    ) -> list[QueryExchange]:
        """
        :param exchanges: The turns of the conversation, one query each.
        :param asked: The query of each turn.
        :param engine: The query tool of the conversation.
        :param random_number_generator: Chooses the lookup that goes wrong and how.
        :return: The turns with a wrong query that finds nothing in front of one of
            them, or the turns themselves if no query can go wrong.
        """
        mistakes = [
            (index, mistake.query)
            for index, candidate in enumerate(asked)
            for mistake in candidate.mistakes()
            if mistake.query.is_well_formed
            and not engine.answer_query(query=mistake.query).location_identifiers
        ]
        if not mistakes:
            return exchanges
        index, query = random_number_generator.choice(mistakes)
        return [
            *exchanges[:index],
            QueryExchange(
                turn=QueryTurn(queries=(query,)),
                responses=(engine.answer_query(query=query).text,),
                is_mistake=True,
            ),
            *exchanges[index:],
        ]
