"""
The conversations a plan model learns from: an instruction, the queries the model asks
about the world, their answers, and the plan, in the chat format of Qwen.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from random import Random

from krrood.adapters.json_field import JSONField
from krrood.adapters.json_serializer import from_json, to_json
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from krrood.utils import get_full_class_name
from typing_extensions import Any, Iterable, Self, Sequence

from cramspeech.plan_dataset.commands import (
    CommandCatalog,
    DrawnInstruction,
    InstructionDrawer,
)
from cramspeech.plan_dataset.exceptions import (
    MalformedToolCall,
    PlanLanguageError,
    TooFewWorlds,
)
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
    QuerySignature,
    WorldGraph,
    WorldLookup,
    WorldQuery,
    WorldQueryEngine,
    WorldResponseFormat,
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


class PromptHeader(StrEnum):
    """
    The labels of the lines in front of the instruction in the first user message.
    """

    ROBOT_LOCATION = "Robot location"
    """
    The room or place the robot stands at when the instruction is given.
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
    Asks for the places of the world that a :class:`WorldLookup` selects.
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
    def read_body(
        cls,
        *,
        body: str,
        reasoning: str | None,
        lookup_type: type[WorldLookup],
    ) -> Self | PlanLanguageError:
        """
        :param body: The tool calls or the plan of a turn, without the reasoning.
        :param reasoning: The reasoning in front of the body, if any.
        :param lookup_type: The arguments a call of the world query tool takes.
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
        cls,
        *,
        text: str,
        reasoning_format: ReasoningFormat = ReasoningFormat.NONE,
        lookup_type: type[WorldLookup] = WorldQuery,
    ) -> AssistantTurn | PlanLanguageError:
        """
        :param text: One turn as the model wrote it.
        :param reasoning_format: Whether the text may begin with reasoning.
        :param lookup_type: The arguments a call of the world query tool takes.
        :return: The turn, or why the text is not one.
        """
        reasoning, body = None, text
        thought = cls.reasoning_pattern.fullmatch(text)
        if reasoning_format is ReasoningFormat.THINK_TAGS and thought is not None:
            reasoning = thought[TurnTextPart.REASONING]
            body = thought[TurnTextPart.BODY]
        if body.startswith(ChatMarkup.TOOL_CALL_START):
            return QueryTurn.read_body(
                body=body, reasoning=reasoning, lookup_type=lookup_type
            )
        return PlanTurn.read_body(
            body=body, reasoning=reasoning, lookup_type=lookup_type
        )


@dataclass(frozen=True, kw_only=True)
class QueryTurn(AssistantTurn):
    """
    A turn that calls the world query tool, once per query.
    """

    queries: tuple[WorldLookup, ...]
    """
    The queries in the order the model asks them.
    """

    def render_body(self) -> str:
        return "\n".join(self.render_tool_call(query=query) for query in self.queries)

    @staticmethod
    def render_tool_call(*, query: WorldLookup) -> str:
        """
        :param query: A query of the turn.
        :return: The call of the world query tool with the arguments the query sets,
            as the chat template of Qwen writes it.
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
    def read_body(
        cls,
        *,
        body: str,
        reasoning: str | None,
        lookup_type: type[WorldLookup],
    ) -> Self | PlanLanguageError:
        lines = body.split("\n")
        if (
            len(lines) % 3
            or any(line != ChatMarkup.TOOL_CALL_START for line in lines[0::3])
            or any(line != ChatMarkup.TOOL_CALL_END for line in lines[2::3])
        ):
            return MalformedToolCall(tool_call_text=body)
        queries = [
            cls.read_call(line=line, lookup_type=lookup_type) for line in lines[1::3]
        ]
        if None in queries:
            return MalformedToolCall(tool_call_text=body)
        return cls(reasoning=reasoning, queries=tuple(queries))

    @classmethod
    def read_call(
        cls, *, line: str, lookup_type: type[WorldLookup]
    ) -> WorldLookup | None:
        """
        :param line: The JSON line of one tool call.
        :param lookup_type: The arguments a call of the world query tool takes.
        :return: The query it asks, or none if it is no call of the world query tool
            with distinct arguments that make a lookup of that type.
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
        if len(arguments) != len(matches):
            return None
        return lookup_type.from_arguments(arguments=arguments)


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
    def read_body(
        cls,
        *,
        body: str,
        reasoning: str | None,
        lookup_type: type[WorldLookup],
    ) -> Self | PlanLanguageError:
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

    robot_location: str
    """
    The room or place the robot stands at when the instruction is given.
    """

    exchanges: tuple[QueryExchange, ...]
    """
    The queries and their answers, in order.
    """

    plan_turn: PlanTurn
    """
    The last turn, with the plan.
    """

    @property
    def queries(self) -> tuple[WorldLookup, ...]:
        """
        Every query of the conversation, in the order the model asks them.
        """
        return tuple(
            query for exchange in self.exchanges for query in exchange.turn.queries
        )


class InstructionPlanner(ABC):
    """
    Turns an instruction into a plan after it has looked up the world.
    """

    @abstractmethod
    def plan_instruction(
        self,
        *,
        instruction: str,
        world_graph: WorldGraph,
        robot_location: str,
        open_containers: frozenset[str] = frozenset(),
    ) -> PlanningConversation | PlanLanguageError:
        """
        :param instruction: The spoken instruction.
        :param world_graph: The world as the map shows it.
        :param robot_location: The room or place the robot stands at.
        :param open_containers: The places that stand open.
        :return: The queries, their answers and the plan, or why a turn is no tool call
            and no plan.
        """


class QuestionAnswerer(ABC):
    """
    Answers a question that has nothing to do with planning.
    """

    @abstractmethod
    def answer_question(self, *, question: str) -> str:
        """
        :param question: A question in a chat without the header of a planning prompt.
        :return: The answer as text.
        """


@dataclass(frozen=True, kw_only=True)
class ChatMessage:
    """
    One message of a chat.
    """

    role: ChatRole
    """
    Who writes the message.
    """

    text: str
    """
    What the message says.
    """


@dataclass(frozen=True, kw_only=True)
class ChatTextPart:
    """
    A piece of the text of a chat, and whether a model learns to write it.
    """

    text: str
    """
    The piece of text.
    """

    is_learned: bool
    """
    Whether the piece is written by the assistant, so that training counts its tokens
    in the loss.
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
        :return: The prompt of :meth:`render_prompt` followed by the plan turn and its
            end tag and a line feed.
        """
        return "".join(
            part.text
            for part in self.render_parts(
                messages=self.conversation_messages(conversation=conversation)
            )
        )

    def render_prompt(
        self,
        *,
        instruction: str,
        robot_location: str,
        exchanges: tuple[QueryExchange, ...],
    ) -> str:
        """
        :param instruction: What the operator says.
        :param robot_location: The room or place the robot stands at.
        :param exchanges: The queries so far and their answers.
        :return: Every message so far, each closed by its end tag and a line feed, and
            the opening of the next assistant turn.
        """
        return self.render_chat_prompt(
            messages=self.prompt_messages(
                instruction=instruction,
                robot_location=robot_location,
                exchanges=exchanges,
            )
        )

    def render_chat_prompt(self, *, messages: Sequence[ChatMessage]) -> str:
        """
        :param messages: The messages so far, without the system message.
        :return: The text of :meth:`render_parts` and the opening of the next assistant
            turn.
        """
        return (
            "".join(part.text for part in self.render_parts(messages=messages))
            + f"{ChatMarkup.MESSAGE_START}{ChatRole.ASSISTANT}\n"
        )

    def conversation_messages(
        self, *, conversation: PlanningConversation
    ) -> list[ChatMessage]:
        """
        :param conversation: A conversation.
        :return: The messages of :meth:`prompt_messages` and the plan turn.
        """
        return [
            *self.prompt_messages(
                instruction=conversation.instruction,
                robot_location=conversation.robot_location,
                exchanges=conversation.exchanges,
            ),
            ChatMessage(
                role=ChatRole.ASSISTANT,
                text=conversation.plan_turn.render_text(
                    reasoning_format=self.reasoning_format
                ),
            ),
        ]

    def prompt_messages(
        self,
        *,
        instruction: str,
        robot_location: str,
        exchanges: tuple[QueryExchange, ...],
    ) -> list[ChatMessage]:
        """
        :param instruction: What the operator says.
        :param robot_location: The room or place the robot stands at.
        :param exchanges: The queries so far and their answers.
        :return: The user message that names where the robot stands and the
            instruction, then each turn of queries and one user message with the
            answers to its calls.
        """
        messages = [
            ChatMessage(
                role=ChatRole.USER,
                text=f"{PromptHeader.ROBOT_LOCATION}: {robot_location}\n{instruction}",
            )
        ]
        for exchange in exchanges:
            messages.append(
                ChatMessage(
                    role=ChatRole.ASSISTANT,
                    text=exchange.turn.render_text(
                        reasoning_format=self.reasoning_format
                    ),
                )
            )
            messages.append(
                ChatMessage(
                    role=ChatRole.USER,
                    text="\n".join(
                        f"{ChatMarkup.TOOL_RESPONSE_START}\n{response}\n"
                        f"{ChatMarkup.TOOL_RESPONSE_END}"
                        for response in exchange.responses
                    ),
                )
            )
        return messages

    def render_parts(self, *, messages: Sequence[ChatMessage]) -> list[ChatTextPart]:
        """
        :param messages: Messages of a chat, without the system message.
        :return: The system message, if any, and the messages, each opened by its tag
            and role and closed by its end tag and a line feed. Only the text and the
            end tag of an assistant message are learned.
        """
        system_messages = (
            ()
            if self.system_prompt is None
            else (ChatMessage(role=ChatRole.SYSTEM, text=self.system_prompt),)
        )
        return [
            part
            for message in (*system_messages, *messages)
            for part in (
                ChatTextPart(
                    text=f"{ChatMarkup.MESSAGE_START}{message.role}\n",
                    is_learned=False,
                ),
                ChatTextPart(
                    text=f"{message.text}{ChatMarkup.MESSAGE_END}",
                    is_learned=message.role is ChatRole.ASSISTANT,
                ),
                ChatTextPart(text="\n", is_learned=False),
            )
        ]


# %% oracle
@dataclass(kw_only=True)
class OracleTrajectoryBuilder:
    """
    Writes the conversation of a model that knows the plan and asks for each location
    of it before the plan names it, apart from where the robot stands.
    """

    world_graph: WorldGraph
    """
    The world as the map of the episode shows it.
    """

    query_signature: QuerySignature = QuerySignature.FILTERS
    """
    The arguments the world query tool takes.
    """

    response_format: WorldResponseFormat = WorldResponseFormat.COMPACT_ROOM_LINES
    """
    How the answers of the world query tool look.
    """

    def build_conversation(
        self, *, drawn_instruction: DrawnInstruction
    ) -> PlanningConversation:
        """
        :param drawn_instruction: An instruction about the world, with its plan.
        :return: One query per location of the plan that no earlier answer named, in
            the order the plan names them, and then the plan.
        """
        robot_location = drawn_instruction.state.robot_location
        engine = WorldQueryEngine(
            world_graph=self.world_graph,
            open_containers=drawn_instruction.state.open_containers,
            response_formatter=self.response_format.formatter,
            revealed_location_identifiers={robot_location},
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
            robot_location=robot_location,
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
    ) -> WorldLookup:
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
    ) -> list[WorldLookup]:
        """
        :param location: A room or place to reveal.
        :param later_steps: The steps after the one that names the location.
        :return: The object the plan looks for or takes there, then the words for the
            location from its type to its identifier, which always reveals it.
        """
        lookup_type = self.query_signature.lookup_type
        queries = []
        object_word = self.searched_object_word(later_steps=later_steps)
        if object_word is not None:
            queries.append(lookup_type.from_object_word(word=object_word))
        if location in self.world_graph.rooms_by_identifier:
            room = self.world_graph.rooms_by_identifier[location]
            return [
                *queries,
                lookup_type.from_room_word(word=room.kind),
                lookup_type.from_room_word(word=location),
            ]
        place = self.world_graph.places_by_identifier[location]
        room = self.world_graph.rooms_by_identifier[place.room_identifier]
        return [
            *queries,
            lookup_type.from_place_words(place_word=place.label),
            lookup_type.from_place_words(place_word=place.label, room_word=room.kind),
            lookup_type.from_place_words(place_word=location),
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


# %% episodes
class DatasetSplit(StrEnum):
    """
    The parts of a dataset, each with worlds of its own.
    """

    TRAIN = "train"
    """
    The episodes a model learns from.
    """

    VALIDATION = "validation"
    """
    The episodes that choose among the checkpoints of a training run.
    """

    TEST = "test"
    """
    The episodes that measure the final model in houses like the training houses.
    """

    OUT_OF_DISTRIBUTION = "out_of_distribution"
    """
    The episodes that measure the final model in worlds unlike the training houses.
    """

    BENCHMARK = "benchmark"
    """
    The fixed episodes that decide between the variants of a training run.
    """


class DatasetFileName(StrEnum):
    """
    The names of the files of an exported dataset.
    """

    MANIFEST = "manifest.json"
    """
    What the export asked for and what it wrote.
    """

    EPISODE_SUFFIX = ".jsonl"
    """
    The end of the name of the file of a split, which holds one episode per line.
    """


@dataclass(frozen=True, kw_only=True)
class TaskBundle:
    """
    One episode: a world, an instruction about it with its goal and plan, and the
    conversation of an oracle that plans it.
    """

    world_graph: WorldGraph
    """
    The world as the map shows it.
    """

    drawn_instruction: DrawnInstruction
    """
    The instruction with the state it starts in, its goal and its shortest plan.
    """

    conversation: PlanningConversation
    """
    The queries of the oracle, their answers and the plan.
    """

    def shown_identifiers(self, *, queries: Sequence[WorldLookup]) -> frozenset[str]:
        """
        :param queries: The queries of a planner, in order.
        :return: The identifiers a plan may name after them: those of the drawn
            instruction, without the rooms and places that no answer showed and the
            robot does not stand at.
        """
        state = self.drawn_instruction.state
        engine = WorldQueryEngine(
            world_graph=self.world_graph,
            open_containers=state.open_containers,
            revealed_location_identifiers={state.robot_location},
        )
        for query in queries:
            engine.execute_query(query=query)
        hidden_locations = (
            self.world_graph.rooms_by_identifier.keys()
            | self.world_graph.places_by_identifier.keys()
        ) - engine.revealed_location_identifiers
        return self.drawn_instruction.allowed_identifiers - hidden_locations

    def to_json_line(self) -> str:
        """
        :return: The episode as one line of JSON, the same bytes for an equal episode.
        """
        return (
            json.dumps(
                self.sort_set_items(data=to_json(self)),
                ensure_ascii=False,
            )
            + "\n"
        )

    @classmethod
    def sort_set_items(cls, *, data: Any) -> Any:
        """
        :param data: JSON data as :func:`to_json` writes it.
        :return: The data with the items of every set sorted, since a set keeps no
            order of its own.
        """
        if isinstance(data, list):
            return [cls.sort_set_items(data=item) for item in data]
        if not isinstance(data, dict):
            return data
        sorted_data = {
            key: cls.sort_set_items(data=value) for key, value in data.items()
        }
        if sorted_data.get(JSONField.COLLECTION_TYPE) in (
            get_full_class_name(set),
            get_full_class_name(frozenset),
        ):
            sorted_data[JSONField.ITEMS] = sorted(
                sorted_data[JSONField.ITEMS],
                key=lambda item: json.dumps(item, sort_keys=True),
            )
        return sorted_data

    @classmethod
    def read_json_lines(cls, *, path: Path) -> list[TaskBundle]:
        """
        :param path: The file of a split.
        :return: Its episodes, in order.
        """
        return [
            from_json(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]


@dataclass(kw_only=True)
class EpisodeGenerator:
    """
    Draws the episodes of the splits of a dataset, so that no world and no instruction
    belongs to two splits.
    """

    catalog: CommandCatalog
    """
    The commands the instructions are made of.
    """

    seed: int
    """
    Makes the episodes of each split the same on every run.
    """

    episodes_per_world: int = 2
    """
    The most episodes one world gives.
    """

    maximum_draws_per_world: int = 20
    """
    How often an instruction is drawn in one world before the next world is taken.
    """

    maximum_expanded_states: int = 2000
    """
    How many nodes the search for the plan of one command expands before the draw is
    given up.
    """

    split_by_world: dict[str, DatasetSplit] = field(default_factory=dict)
    """
    The split each world so far belongs to, by the digest of the world.
    """

    split_by_instruction: dict[str, DatasetSplit] = field(default_factory=dict)
    """
    The split each instruction so far belongs to, by its sentence in lower case.
    """

    def generate_split(
        self,
        *,
        split: DatasetSplit,
        world_graphs: Iterable[WorldGraph],
        episode_count: int,
    ) -> list[TaskBundle]:
        """
        :param split: The split to draw.
        :param world_graphs: The worlds of the split, of which those of another split
            are passed over.
        :param episode_count: How many episodes the split gets.
        :return: The episodes, in the order of their worlds.
        :raises TooFewWorlds: If the worlds give fewer episodes.
        """
        drawer = InstructionDrawer(
            catalog=self.catalog,
            random_number_generator=Random(f"{self.seed}:{split}"),
            maximum_expanded_states=self.maximum_expanded_states,
        )
        episodes = []
        for world_graph in world_graphs:
            if (
                self.split_by_world.setdefault(world_graph.source_digest, split)
                != split
            ):
                continue
            episodes += self.draw_world_episodes(
                split=split,
                world_graph=world_graph,
                drawer=drawer,
                episode_count=min(
                    self.episodes_per_world, episode_count - len(episodes)
                ),
            )
            if len(episodes) == episode_count:
                return episodes
        raise TooFewWorlds(
            split_name=split,
            episode_count=episode_count,
            generated_count=len(episodes),
        )

    def draw_world_episodes(
        self,
        *,
        split: DatasetSplit,
        world_graph: WorldGraph,
        drawer: InstructionDrawer,
        episode_count: int,
    ) -> list[TaskBundle]:
        """
        :param split: The split the episodes belong to.
        :param world_graph: The world of the episodes.
        :param drawer: Draws the instructions of the split.
        :param episode_count: How many episodes the world gives at most.
        :return: Episodes with different instructions that no other split has.
        """
        episodes: list[TaskBundle] = []
        sentences: set[str] = set()
        for _ in range(self.maximum_draws_per_world):
            if len(episodes) == episode_count:
                break
            drawn_instruction = drawer.draw(world_graph=world_graph)
            if drawn_instruction is None:
                continue
            sentence = drawn_instruction.sentence.casefold()
            if (
                sentence in sentences
                or self.split_by_instruction.setdefault(sentence, split) != split
            ):
                continue
            sentences.add(sentence)
            episodes.append(
                TaskBundle(
                    world_graph=world_graph,
                    drawn_instruction=drawn_instruction,
                    conversation=OracleTrajectoryBuilder(
                        world_graph=world_graph
                    ).build_conversation(drawn_instruction=drawn_instruction),
                )
            )
        return episodes


# %% export
@dataclass(frozen=True, kw_only=True)
class SplitSource:
    """
    The worlds of one split and how many episodes they give.
    """

    split: DatasetSplit
    """
    The split.
    """

    world_graphs: Iterable[WorldGraph]
    """
    The worlds the split draws its episodes in, in order.
    """

    episode_count: int
    """
    How many episodes the split gets.
    """


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """
    What an export asked for and what it wrote.
    """

    seed: int
    """
    The seed of the episodes.
    """

    episode_counts: dict[DatasetSplit, int]
    """
    How many episodes each split holds.
    """

    file_digests: dict[DatasetSplit, str]
    """
    The SHA-256 digest of the file of each split, which proves that it is unchanged.
    """


@dataclass(kw_only=True)
class DatasetExporter:
    """
    Writes the splits of a dataset into a folder, one file per split and a manifest.
    """

    output_directory: Path
    """
    The folder the files go into.
    """

    generator: EpisodeGenerator
    """
    Draws the episodes.
    """

    def export(self, *, split_sources: Sequence[SplitSource]) -> DatasetManifest:
        """
        :param split_sources: The worlds of the splits, in the order they are drawn,
            so that an earlier split keeps a world or an instruction that a later one
            draws too. The episodes of several sources of one split share its file.
        :return: The manifest, which is written next to the files of the splits.
        """
        episodes_by_split: dict[DatasetSplit, list[TaskBundle]] = {}
        for source in split_sources:
            episodes_by_split.setdefault(source.split, []).extend(
                self.generator.generate_split(
                    split=source.split,
                    world_graphs=source.world_graphs,
                    episode_count=source.episode_count,
                )
            )
        self.output_directory.mkdir(parents=True, exist_ok=True)
        file_digests = {}
        for split, episodes in episodes_by_split.items():
            text = "".join(episode.to_json_line() for episode in episodes)
            (
                self.output_directory / f"{split}{DatasetFileName.EPISODE_SUFFIX}"
            ).write_text(text, encoding="utf-8")
            file_digests[split] = sha256(text.encode()).hexdigest()
        manifest = DatasetManifest(
            seed=self.generator.seed,
            episode_counts={
                split: len(episodes) for split, episodes in episodes_by_split.items()
            },
            file_digests=file_digests,
        )
        (self.output_directory / DatasetFileName.MANIFEST).write_text(
            json.dumps(to_json(manifest), indent=2), encoding="utf-8"
        )
        return manifest
