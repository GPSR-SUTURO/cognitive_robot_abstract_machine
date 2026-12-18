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
    PlanKeyword,
    PlanStep,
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
    One query per turn, which asks for a place in the room the instruction names.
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

    def first_position_in(self, *, text: str) -> int:
        """
        :param text: A text in lower case.
        :return: Where the text first holds the word or its plural, or the length of the
            text if it holds neither.
        """
        positions = (
            text.find(form.casefold()) for form in (self.word, ensure_plural(self.word))
        )
        return min(
            (position for position in positions if position >= 0), default=len(text)
        )

    def is_read_in(self, *, text: str) -> bool:
        """
        :param text: Everything the model has read, in lower case.
        :return: Whether the word or its plural is in the text. A capability is part of
            the tool and needs no reading.
        """
        return self.path is QueryPath.PLACE_CAPABILITIES or self.first_position_in(
            text=text
        ) < len(text)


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
    Something the oracle has to find out before it plans.
    """

    candidates: tuple[CandidateQuery, ...]
    """
    The queries that may find it out, the first that works wins.
    """

    location: str | None = None
    """
    The room or place an answer has to name, or none if the first query has to be asked
    whatever its answer is.
    """


# %% oracle
@dataclass(kw_only=True)
class OracleTrajectoryBuilder:
    """
    Writes the conversation of a model that first asks for everything the instruction
    names, whatever the map shows, and then for what else the plan names, with words it
    has read.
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
        :return: The queries of the strategy for what the instruction names, then for
            each location of the plan that no earlier answer named, and then the plan.
        """
        state = drawn_instruction.state
        engine = WorldQueryEngine.from_snapshot(
            snapshot=state.to_believed_snapshot(world_graph=self.world_graph)
        )
        engine.revealed_location_identifiers.discard(state.robot_location)
        sentence = drawn_instruction.sentence.casefold()
        mentioned = self.look_up_mentions(drawn_instruction=drawn_instruction)
        planned = self.look_up_plan_locations(drawn_instruction=drawn_instruction)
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
                lookups=mentioned, engine=engine, asked=asked, text=sentence
            ) or self.choose_candidates(
                lookups=planned, engine=engine, asked=asked, text=text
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
    def look_up_mentions(self, *, drawn_instruction: DrawnInstruction) -> list[Lookup]:
        """
        :param drawn_instruction: An instruction about the world, with its plan.
        :return: The lookup of each object, room and place the sentence names, in its
            order and whatever the map shows. Only an answer about objects names the
            held one, and only one about a room names every place in it.
        """
        sentence = drawn_instruction.sentence.casefold()
        mentions = drawn_instruction.command_mentions
        object_names = set().union(*(mention.object_names for mention in mentions))
        locations = set().union(*(mention.location_identifiers for mention in mentions))
        lookups = [
            *(self.ask_for_object(word=word) for word in sorted(object_names)),
            *(self.locate_by_name(location=location) for location in sorted(locations)),
        ]
        return sorted(
            lookups,
            key=lambda lookup: (
                lookup.candidates[0].tests[0].first_position_in(text=sentence)
            ),
        )

    def look_up_plan_locations(
        self, *, drawn_instruction: DrawnInstruction
    ) -> list[Lookup]:
        """
        :param drawn_instruction: An instruction about the world, with its plan.
        :return: The lookup of each location the plan names, in its order, without the
            one the robot stands at unless it opens.
        """
        robot_location = drawn_instruction.state.robot_location
        return [
            self.locate(location=location)
            for command_plan in drawn_instruction.plan.commands
            for step in command_plan.steps
            for location in self.location_identifiers(step=step)
            if location != robot_location or self.is_openable(location=location)
        ]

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
    def locate_by_name(self, *, location: str) -> Lookup:
        """
        :param location: A room or place the instruction names.
        :return: The query for a room of its kind, which is always asked, or the queries
            that name the place, of which the specific strategy prefers the one that
            also names its room.
        """
        graph = self.world_graph
        if location in graph.rooms_by_identifier:
            kind = graph.rooms_by_identifier[location].kind
            test = QueryTest(path=QueryPath.ROOM_NAMES, word=kind)
            return Lookup(
                candidates=(CandidateQuery(variable=QueryVariable.ROOM, tests=(test,)),)
            )
        place = graph.places_by_identifier[location]
        kind = graph.rooms_by_identifier[place.room_identifier].kind
        label = QueryTest(path=QueryPath.PLACE_NAMES, word=place.label)
        room = QueryTest(path=QueryPath.PLACE_ROOM_NAMES, word=kind)
        conditions = [(label,), (label, room)]
        if self.strategy is QueryStrategy.SPECIFIC:
            conditions.reverse()
        return Lookup(
            location=location,
            candidates=tuple(
                CandidateQuery(variable=QueryVariable.PLACE, tests=tests)
                for tests in conditions
            ),
        )

    def locate(self, *, location: str) -> Lookup:
        """
        :param location: A room or place the plan names.
        :return: The lookup of the location, whose candidates run from its names to the
            capabilities of a place and last to every room.
        """
        place = self.world_graph.places_by_identifier.get(location)
        capabilities = [] if place is None else self.selective_capabilities(place=place)
        return Lookup(
            location=location,
            candidates=(
                *self.locate_by_name(location=location).candidates,
                *(
                    CandidateQuery(
                        variable=QueryVariable.PLACE,
                        tests=(
                            QueryTest(
                                path=QueryPath.PLACE_CAPABILITIES, word=capability
                            ),
                        ),
                    )
                    for capability in capabilities
                ),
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
        :return: Whether an answer named the location, or the query was asked that has to
            be asked anyway.
        """
        if lookup.location is None:
            return lookup.candidates[0] in asked
        return lookup.location in engine.revealed_location_identifiers

    def choose_candidates(
        self,
        *,
        lookups: Sequence[Lookup],
        engine: WorldQueryEngine,
        asked: Sequence[CandidateQuery],
        text: str,
    ) -> list[CandidateQuery]:
        """
        :param lookups: What to find out, in order.
        :param engine: The query tool of the conversation.
        :param asked: The queries asked so far.
        :param text: What the words of the queries may come from, in lower case.
        :return: The queries of the next turn: one, or with the batched strategy one for
            each open lookup, the query for every room only where nothing else can be
            asked. For each lookup the first query whose words were read and whose
            answer names the location.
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
            for lookup in lookups:
                if len(chosen) == limit:
                    break
                if self.is_answered(lookup=lookup, engine=engine, asked=asked):
                    continue
                for candidate in lookup.candidates:
                    if not (
                        (candidate.tests or with_every_room)
                        and candidate.is_read_in(text=text)
                    ):
                        continue
                    if (
                        lookup.location is None
                        or lookup.location
                        in engine.answer_query(
                            query=candidate.query
                        ).location_identifiers
                    ):
                        if candidate not in chosen:
                            chosen.append(candidate)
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
