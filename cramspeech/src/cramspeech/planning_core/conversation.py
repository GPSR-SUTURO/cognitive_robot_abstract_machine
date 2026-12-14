"""
The conversation of a plan model: an instruction, the queries the model asks about
the world, their answers, and the plan, in the chat format of Qwen.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from enum import StrEnum

from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from typing_extensions import Self, Sequence

from cramspeech.planning_core.exceptions import (
    MalformedToolCall,
    PlanLanguageError,
)
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
    PlanStep,
)
from cramspeech.planning_core.world import (
    WorldGraph,
    WorldLookup,
    WorldQuery,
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
            instruction, then each turn of queries and one user
            message with the answers to its calls.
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
