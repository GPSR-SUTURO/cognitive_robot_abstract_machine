"""
The conversations a plan model learns from: an instruction, the queries the model asks
about the world, their answers, and the plan, in the chat format of Qwen.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields, replace
from enum import StrEnum

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from typing_extensions import Self

from cramspeech.plan_dataset.commands import DrawnInstruction
from cramspeech.plan_dataset.exceptions import MalformedToolCall, PlanLanguageError
from cramspeech.plan_dataset.plan_language import (
    FindObjectStep,
    InstructionPlan,
    NavigateToLocationStep,
    NavigateToPersonStep,
    PickUpStep,
    PlanKeyword,
    PlanStep,
)
from cramspeech.plan_dataset.world import (
    PlaceCapability,
    WorldGraph,
    WorldQuery,
    WorldQueryEngine,
)


# %% vocabulary
class ChatRole(StrEnum):
    """
    Who writes a message of a conversation, in the chat format of Qwen.
    """

    SYSTEM = "system"
    """
    The instructions in front of the conversation.
    """

    USER = "user"
    """
    The operator who gives the instruction, and the tool whose answers come back.
    """

    ASSISTANT = "assistant"
    """
    The plan model.
    """


class ReasoningFormat(StrEnum):
    """
    Whether an assistant turn may begin with the reasoning that leads to it.
    """

    NONE = "none"
    """
    The turn holds only its tool calls or its plan.
    """

    THINK_TAGS = "think_tags"
    """
    The turn may begin with its reasoning between think tags.
    """


class ChatMarkup(StrEnum):
    """
    The tags that mark the messages of a conversation and the parts of an assistant
    turn, in the chat format of Qwen.
    """

    THINK_START = "<think>"
    """
    Opens the reasoning of a turn.
    """

    THINK_END = "</think>"
    """
    Closes the reasoning of a turn.
    """

    TOOL_CALL_START = "<tool_call>"
    """
    Opens one tool call.
    """

    TOOL_CALL_END = "</tool_call>"
    """
    Closes one tool call.
    """

    TOOL_RESPONSE_START = "<tool_response>"
    """
    Opens the answer to one tool call.
    """

    TOOL_RESPONSE_END = "</tool_response>"
    """
    Closes the answer to one tool call.
    """

    MESSAGE_START = "<|im_start|>"
    """
    Opens a message, followed by its role.
    """

    MESSAGE_END = "<|im_end|>"
    """
    Closes a message.
    """


class ToolName(StrEnum):
    """
    The tools a plan model calls.
    """

    QUERY_WORLD = "query_world"
    """
    Asks for the places of the world that pass the filters of a :class:`WorldQuery`.
    """


class ToolCallField(StrEnum):
    """
    The keys of the JSON object of one tool call.
    """

    NAME = "name"
    """
    The called tool.
    """

    ARGUMENTS = "arguments"
    """
    The arguments of the call, by name.
    """


class TurnTextPart(StrEnum):
    """
    The parts of the text of an assistant turn, as the groups of the patterns that read
    it.
    """

    REASONING = "reasoning"
    """
    The text between the think tags.
    """

    BODY = "body"
    """
    The tool calls or the plan after the reasoning.
    """

    ARGUMENTS = "arguments"
    """
    Every argument of one tool call.
    """

    ARGUMENT_NAME = "argument_name"
    """
    The name of one argument of a tool call.
    """

    ARGUMENT_VALUE = "argument_value"
    """
    The quoted value of one argument of a tool call.
    """


# %% assistant turns
@dataclass(frozen=True, kw_only=True)
class AssistantTurn(ABC):
    """
    One answer of the model in a conversation: tool calls or the final plan.
    """

    reasoning: str | None = None
    """
    What the model thought before it answered, if it wrote that down.
    """

    @abstractmethod
    def render_body(self) -> str:
        """
        :return: The tool calls or the plan of the turn, without the reasoning.
        """

    @classmethod
    @abstractmethod
    def read_body(cls, *, body: str, reasoning: str | None) -> Self | PlanLanguageError:
        """
        :param body: The tool calls or the plan of a turn, without the reasoning.
        :param reasoning: The reasoning in front of the body, if any.
        :return: The turn, or why the body is not one.
        """

    def render_text(
        self, *, reasoning_format: ReasoningFormat = ReasoningFormat.NONE
    ) -> str:
        """
        :param reasoning_format: Whether the text may hold the reasoning. Without it,
            the reasoning is left out.
        :return: The turn as the model writes it.
        """
        if reasoning_format is ReasoningFormat.NONE or self.reasoning is None:
            return self.render_body()
        return (
            f"{ChatMarkup.THINK_START}\n{self.reasoning}\n{ChatMarkup.THINK_END}\n"
            f"{self.render_body()}"
        )

    @classproperty
    @memoize
    def reasoning_pattern(cls) -> re.Pattern[str]:
        """
        A turn that begins with its reasoning between think tags.
        """
        return re.compile(
            rf"{re.escape(ChatMarkup.THINK_START)}\n"
            rf"(?P<{TurnTextPart.REASONING}>.*?)\n"
            rf"{re.escape(ChatMarkup.THINK_END)}\n"
            rf"(?P<{TurnTextPart.BODY}>.*)",
            re.DOTALL,
        )

    @classmethod
    def read_text(
        cls, *, text: str, reasoning_format: ReasoningFormat = ReasoningFormat.NONE
    ) -> AssistantTurn | PlanLanguageError:
        """
        :param text: One turn as the model wrote it.
        :param reasoning_format: Whether the text may begin with reasoning.
        :return: The turn, or why the text is not one.
        """
        reasoning, body = None, text
        thought = cls.reasoning_pattern.fullmatch(text)
        if reasoning_format is ReasoningFormat.THINK_TAGS and thought is not None:
            reasoning = thought[TurnTextPart.REASONING]
            body = thought[TurnTextPart.BODY]
        if body.startswith(ChatMarkup.TOOL_CALL_START):
            return QueryTurn.read_body(body=body, reasoning=reasoning)
        return PlanTurn.read_body(body=body, reasoning=reasoning)


@dataclass(frozen=True, kw_only=True)
class QueryTurn(AssistantTurn):
    """
    A turn that calls the world query tool, once per query.
    """

    queries: tuple[WorldQuery, ...]
    """
    The queries in the order the model asks them.
    """

    def render_body(self) -> str:
        return "\n".join(self.render_tool_call(query=query) for query in self.queries)

    @staticmethod
    def render_tool_call(*, query: WorldQuery) -> str:
        """
        :param query: A query of the turn.
        :return: The call of the world query tool with the filters the query sets, as
            the chat template of Qwen writes it.
        """
        arguments = {
            name: value for name, value in asdict(query).items() if value is not None
        }
        call = json.dumps(
            {
                ToolCallField.NAME: ToolName.QUERY_WORLD,
                ToolCallField.ARGUMENTS: arguments,
            },
            ensure_ascii=False,
        )
        return f"{ChatMarkup.TOOL_CALL_START}\n{call}\n{ChatMarkup.TOOL_CALL_END}"

    @classproperty
    @memoize
    def call_pattern(cls) -> re.Pattern[str]:
        """
        The JSON line of one call of the world query tool, with string arguments.
        """
        start = re.escape(
            f'{{"{ToolCallField.NAME}": "{ToolName.QUERY_WORLD}", '
            f'"{ToolCallField.ARGUMENTS}": {{'
        )
        argument = rf'"\w+": {PlanStep.quoted_value_pattern}'
        return re.compile(
            rf"{start}(?P<{TurnTextPart.ARGUMENTS}>{argument}(?:, {argument})*)?\}}\}}"
        )

    @classproperty
    @memoize
    def argument_pattern(cls) -> re.Pattern[str]:
        """
        One argument of a call of the world query tool.
        """
        return re.compile(
            rf'"(?P<{TurnTextPart.ARGUMENT_NAME}>\w+)": '
            rf"(?P<{TurnTextPart.ARGUMENT_VALUE}>{PlanStep.quoted_value_pattern})"
        )

    @classmethod
    def read_body(cls, *, body: str, reasoning: str | None) -> Self | PlanLanguageError:
        lines = body.split("\n")
        if (
            len(lines) % 3
            or any(line != ChatMarkup.TOOL_CALL_START for line in lines[0::3])
            or any(line != ChatMarkup.TOOL_CALL_END for line in lines[2::3])
        ):
            return MalformedToolCall(tool_call_text=body)
        queries = [cls.read_call(line=line) for line in lines[1::3]]
        if None in queries:
            return MalformedToolCall(tool_call_text=body)
        return cls(reasoning=reasoning, queries=tuple(queries))

    @classmethod
    def read_call(cls, *, line: str) -> WorldQuery | None:
        """
        :param line: The JSON line of one tool call.
        :return: The query it asks, or none if it is no call of the world query tool
            with distinct filters of :class:`WorldQuery`.
        """
        call = cls.call_pattern.fullmatch(line)
        if call is None:
            return None
        matches = list(
            cls.argument_pattern.finditer(call[TurnTextPart.ARGUMENTS] or "")
        )
        arguments = {
            match[TurnTextPart.ARGUMENT_NAME]: json.loads(
                match[TurnTextPart.ARGUMENT_VALUE]
            )
            for match in matches
        }
        if len(arguments) != len(matches) or not arguments.keys() <= {
            query_field.name for query_field in fields(WorldQuery)
        }:
            return None
        query = WorldQuery(**arguments)
        if query.capability is None:
            return query
        if query.capability not in PlaceCapability:
            return None
        return replace(query, capability=PlaceCapability(query.capability))


@dataclass(frozen=True, kw_only=True)
class PlanTurn(AssistantTurn):
    """
    The last turn, which gives the plan for the instruction.
    """

    plan: InstructionPlan
    """
    The plan the model settled on.
    """

    def render_body(self) -> str:
        return self.plan.to_python_text()

    @classmethod
    def read_body(cls, *, body: str, reasoning: str | None) -> Self | PlanLanguageError:
        plan = InstructionPlan.read_python_text(text=body)
        if isinstance(plan, PlanLanguageError):
            return plan
        return cls(reasoning=reasoning, plan=plan)


# %% conversations
@dataclass(frozen=True, kw_only=True)
class QueryExchange:
    """
    A turn of tool calls and the answers that come back to it.
    """

    turn: QueryTurn
    """
    The tool calls of the model.
    """

    responses: tuple[str, ...]
    """
    The text of the answer to each call, in the order of the calls.
    """


@dataclass(frozen=True, kw_only=True)
class PlanningConversation:
    """
    How a model turns one instruction into a plan: it asks about the world until it
    knows enough, then it gives the plan.
    """

    instruction: str
    """
    What the operator says.
    """

    exchanges: tuple[QueryExchange, ...]
    """
    The queries and their answers, in order.
    """

    plan_turn: PlanTurn
    """
    The last turn, with the plan.
    """


@dataclass(kw_only=True)
class MultiTurnChatFormatter:
    """
    Writes conversations as the chat template of Qwen writes them.
    """

    system_prompt: str | None = None
    """
    The system message in front of the conversation, or none to leave it out.
    """

    reasoning_format: ReasoningFormat = ReasoningFormat.NONE
    """
    Whether the assistant turns hold their reasoning.
    """

    def render_conversation(self, *, conversation: PlanningConversation) -> str:
        """
        :param conversation: The conversation to write.
        :return: Every message, each closed by its end tag and a line feed. The answers
            to the calls of one turn share one user message.
        """
        messages = (
            []
            if self.system_prompt is None
            else [(ChatRole.SYSTEM, self.system_prompt)]
        )
        messages.append((ChatRole.USER, conversation.instruction))
        for exchange in conversation.exchanges:
            messages.append(
                (
                    ChatRole.ASSISTANT,
                    exchange.turn.render_text(reasoning_format=self.reasoning_format),
                )
            )
            messages.append(
                (
                    ChatRole.USER,
                    "\n".join(
                        f"{ChatMarkup.TOOL_RESPONSE_START}\n{response}\n"
                        f"{ChatMarkup.TOOL_RESPONSE_END}"
                        for response in exchange.responses
                    ),
                )
            )
        messages.append(
            (
                ChatRole.ASSISTANT,
                conversation.plan_turn.render_text(
                    reasoning_format=self.reasoning_format
                ),
            )
        )
        return "".join(
            f"{ChatMarkup.MESSAGE_START}{role}\n{text}{ChatMarkup.MESSAGE_END}\n"
            for role, text in messages
        )


# %% oracle
@dataclass(kw_only=True)
class OracleTrajectoryBuilder:
    """
    Writes the conversation of a model that knows the plan and asks for each location
    of it before the plan names it.
    """

    world_graph: WorldGraph
    """
    The world as the map of the episode shows it.
    """

    def build_conversation(
        self, *, drawn_instruction: DrawnInstruction
    ) -> PlanningConversation:
        """
        :param drawn_instruction: An instruction about the world, with its plan.
        :return: One query per location of the plan that no earlier answer named, in
            the order the plan names them, and then the plan.
        """
        engine = WorldQueryEngine(
            world_graph=self.world_graph,
            open_containers=drawn_instruction.state.open_containers,
        )
        steps = drawn_instruction.plan.steps
        exchanges = []
        for index, step in enumerate(steps):
            for location in self.location_identifiers(step=step):
                if location in engine.revealed_location_identifiers:
                    continue
                query = self.choose_query(
                    engine=engine, location=location, later_steps=steps[index + 1 :]
                )
                exchanges.append(
                    QueryExchange(
                        turn=QueryTurn(queries=(query,)),
                        responses=(engine.execute_query(query=query).text,),
                    )
                )
        return PlanningConversation(
            instruction=drawn_instruction.sentence,
            exchanges=tuple(exchanges),
            plan_turn=PlanTurn(plan=drawn_instruction.plan),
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

    def choose_query(
        self,
        *,
        engine: WorldQueryEngine,
        location: str,
        later_steps: tuple[PlanStep, ...],
    ) -> WorldQuery:
        """
        :param engine: The query tool of the conversation.
        :param location: A room or place that no answer has named yet.
        :param later_steps: The steps after the one that names the location.
        :return: The first query of :meth:`candidate_queries` whose answer names the
            location.
        """
        return next(
            query
            for query in self.candidate_queries(
                location=location, later_steps=later_steps
            )
            if location
            in {
                identifier
                for match in engine.find_matches(query=query)[
                    : engine.maximum_returned_places
                ]
                for identifier in (match.room.identifier, match.place.identifier)
            }
        )

    def candidate_queries(
        self, *, location: str, later_steps: tuple[PlanStep, ...]
    ) -> list[WorldQuery]:
        """
        :param location: A room or place to reveal.
        :param later_steps: The steps after the one that names the location.
        :return: The object the plan looks for or takes there, then the words for the
            location from its type to its identifier, which always reveals it.
        """
        queries = []
        object_word = self.searched_object_word(later_steps=later_steps)
        if object_word is not None:
            queries.append(WorldQuery(object_name=object_word))
        if location in self.world_graph.rooms_by_identifier:
            room = self.world_graph.rooms_by_identifier[location]
            return [*queries, WorldQuery(room=room.kind), WorldQuery(room=location)]
        place = self.world_graph.places_by_identifier[location]
        room = self.world_graph.rooms_by_identifier[place.room_identifier]
        return [
            *queries,
            WorldQuery(place=place.label),
            WorldQuery(room=room.kind, place=place.label),
            WorldQuery(place=location),
        ]

    def searched_object_word(self, *, later_steps: tuple[PlanStep, ...]) -> str | None:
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
            if step.object_name in self.world_graph.objects_by_identifier:
                return self.world_graph.objects_by_identifier[step.object_name].label
            return step.object_name
        return None
