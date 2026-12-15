"""
Turning a spoken instruction into a plan with a language model that looks up the world
over several turns, held by a grammar to tool calls and plans that name only locations
it has seen.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from llama_cpp import Llama, LlamaGrammar, llama_supports_gpu_offload

from cramspeech.planning_core.conversation import (
    AssistantTurn,
    ChatMarkup,
    ChatMessage,
    ChatRole,
    InstructionPlanner,
    MultiTurnChatFormatter,
    PlanningConversation,
    PlanTurn,
    QueryExchange,
    QuestionAnswerer,
    ReasoningFormat,
    ToolCallField,
    ToolName,
)
from cramspeech.planning_core.eql import EqlQuery, WorldQueryEngine
from cramspeech.planning_core.exceptions import (
    PlanLanguageError,
)
from cramspeech.planning_core.plan_language import (
    InstructionPlan,
    PlanKeyword,
    PlanStep,
)
from cramspeech.planning_core.world import WorldSnapshot


# %% Completions
class CompletionKey(StrEnum):
    """
    The keys of a completion as llama.cpp returns it.
    """

    CHOICES = "choices"
    """
    The generated alternatives, of which the plan model asks for one.
    """

    TEXT = "text"
    """
    What the model wrote, without the prompt.
    """


# %% Grammar
class GrammarRule(StrEnum):
    """
    The names of the fixed rules of a turn grammar.
    """

    ROOT = "root"
    """
    The whole turn.
    """

    BODY = "body"
    """
    The tool calls or the plan after the reasoning.
    """

    THINK = "think"
    """
    The reasoning between think tags.
    """

    TOOL_CALLS = "tool-calls"
    """
    One or more calls of the world query tool.
    """

    QUERY = "query"
    """
    The query text of one call of the world query tool.
    """

    PLAN = "plan"
    """
    Command plans separated by a blank line.
    """

    COMMAND = "command"
    """
    The steps of one command, one per line.
    """

    STEP = "step"
    """
    One call of the plan language.
    """

    LOCATION = "location"
    """
    A room or place an answer has shown, as a quoted string.
    """

    STRING = "string"
    """
    Any quoted JSON string.
    """


@dataclass(frozen=True, kw_only=True)
class AgentTurnGrammar:
    """
    The llama.cpp grammar of the next assistant turn: optional reasoning, then calls of
    the world query tool or a plan whose locations are all known.
    """

    revealed_location_identifiers: frozenset[str]
    """
    The rooms and places a plan may name. At least one.
    """

    allow_thinking: bool = False
    """
    Whether the turn may begin with reasoning between think tags.
    """

    allow_queries: bool = True
    """
    Whether the turn may call the world query tool instead of giving the plan.
    """

    maximum_command_step_count: int = 16
    """
    The most steps one command of the plan has, so that a turn always ends.
    """

    maximum_turn_query_count: int = 4
    """
    The most calls of the world query tool in one turn, so that a turn always ends.
    """

    @staticmethod
    def literal(*, text: str) -> str:
        """
        :param text: Text the turn writes as it is.
        :return: The text as a quoted grammar literal.
        """
        return json.dumps(text, ensure_ascii=False)

    def to_gbnf_text(self) -> str:
        """
        :return: The grammar in the GBNF format of llama.cpp.
        """
        line_feed = self.literal(text="\n")
        blank_line = self.literal(text="\n\n")
        think_start = self.literal(text=f"{ChatMarkup.THINK_START}\n")
        think_end = self.literal(text=f"\n{ChatMarkup.THINK_END}\n")
        rules = {
            GrammarRule.ROOT: (
                f"{GrammarRule.THINK}? {GrammarRule.BODY}"
                if self.allow_thinking
                else GrammarRule.BODY
            ),
            GrammarRule.BODY: (
                f"{GrammarRule.TOOL_CALLS} | {GrammarRule.PLAN}"
                if self.allow_queries
                else GrammarRule.PLAN
            ),
            GrammarRule.THINK: f"{think_start} [^<]* {think_end}",
            GrammarRule.TOOL_CALLS: self.tool_call_rule(),
            GrammarRule.QUERY: EqlQuery.grammar_rule(
                literal=lambda text: self.literal(text=text)
            ),
            GrammarRule.PLAN: (
                f"{GrammarRule.COMMAND} ({blank_line} {GrammarRule.COMMAND})"
                f"{{0,{InstructionPlan.maximum_command_count - 1}}}"
            ),
            GrammarRule.COMMAND: (
                f"{GrammarRule.STEP} ({line_feed} {GrammarRule.STEP})"
                f"{{0,{self.maximum_command_step_count - 1}}}"
            ),
            GrammarRule.STEP: " | ".join(
                self.step_rule(step_class=step_class)
                for step_class in PlanStep.parse_table.values()
            ),
            GrammarRule.LOCATION: " | ".join(
                self.literal(text=json.dumps(identifier, ensure_ascii=False))
                for identifier in sorted(self.revealed_location_identifiers)
            ),
            GrammarRule.STRING: (
                r'"\"" ([^"\\\x00-\x1f] | "\\" (["\\bfnrt] | "u" '
                r'[0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""'
            ),
        }
        return "\n".join(f"{name} ::= {rule}" for name, rule in rules.items()) + "\n"

    def tool_call_rule(self) -> str:
        """
        :return: One to :attr:`maximum_turn_query_count` calls of the world query tool, one
            per tagged block.
        """
        start = self.literal(
            text=f'{ChatMarkup.TOOL_CALL_START}\n{{"{ToolCallField.NAME}": '
            f'"{ToolName.QUERY_WORLD}", "{ToolCallField.ARGUMENTS}": '
            f'{{"{ToolCallField.EQL}": "'
        )
        end = self.literal(text=f'"}}}}\n{ChatMarkup.TOOL_CALL_END}')
        line_feed = self.literal(text="\n")
        call = f"{start} {GrammarRule.QUERY} {end}"
        return f"{call} ({line_feed} {call}){{0,{self.maximum_turn_query_count - 1}}}"

    def step_rule(self, *, step_class: type[PlanStep]) -> str:
        """
        :param step_class: A step of the plan language.
        :return: Its call, the first keyword required, the others as the step declares
            them, locations restricted to :attr:`revealed_location_identifiers`.
        """
        keyword_fields = step_class.keyword_fields()
        required = step_class.required_keywords()
        separator = self.literal(text=", ")
        first_keyword, *other_keywords = keyword_fields
        arguments = self.argument_rule(keyword=first_keyword)
        for keyword in other_keywords:
            argument = f"{separator} {self.argument_rule(keyword=keyword)}"
            arguments += f" {argument}" if keyword in required else f" ({argument})?"
        return (
            f"({self.literal(text=f'{step_class.action_name}(')} {arguments} "
            f"{self.literal(text=')')})"
        )

    def argument_rule(self, *, keyword: PlanKeyword) -> str:
        """
        :param keyword: A keyword of a step.
        :return: The keyword with its value: a known location, a member of a closed
            enumeration, or any string.
        """
        name = self.literal(text=f"{keyword}=")
        if keyword in (PlanKeyword.LOCATION, PlanKeyword.DESTINATION):
            return f"{name} {GrammarRule.LOCATION}"
        if keyword in PlanStep.closed_keyword_enums:
            members = " | ".join(
                self.literal(text=json.dumps(member.value))
                for member in PlanStep.closed_keyword_enums[keyword]
            )
            return f"{name} ({members})"
        return f"{name} {GrammarRule.STRING}"


# %% Plan model
class ComputeDevice(IntEnum):
    """
    Where the language model runs, as the number of its layers llama.cpp moves to the
    graphics card.
    """

    GPU = -1
    """
    Every layer on the graphics card, or on the CPU where llama.cpp was built without
    graphics card support.
    """

    CPU = 0
    """
    Every layer on the CPU.
    """


@dataclass(kw_only=True)
class PlanModel(InstructionPlanner, QuestionAnswerer):
    """
    Turns a spoken instruction into a plan with a language model in GGUF format, which
    looks up the world before it names a location.
    """

    model_path: Path
    """
    The GGUF file of the model.
    """

    device: ComputeDevice = ComputeDevice.GPU
    """
    Where the model runs.
    """

    context_token_count: int = 8192
    """
    The most tokens the whole conversation may hold.
    """

    maximum_turn_token_count: int = 1024
    """
    The most tokens the model writes in one turn. A turn cut off here is no tool call
    and no plan, which ends planning.
    """

    maximum_answer_token_count: int = 256
    """
    The most tokens the model writes in the answer to a question.
    """

    maximum_query_turn_count: int = 8
    """
    How many turns may query the world before the model has to give the plan.
    """

    reasoning_format: ReasoningFormat = ReasoningFormat.NONE
    """
    Whether a turn may begin with reasoning.
    """

    planning_temperature: float = 0.0
    """
    The temperature the turns of a plan are sampled at. Zero always takes the likeliest
    token, so an instruction always gives the same plan.
    """

    @classproperty
    def greedy_temperature(cls) -> float:
        """
        :return: The sampling temperature that always takes the likeliest token, so an
            instruction always gives the same plan.
        """
        return 0.0

    @classproperty
    def no_repetition_penalty(cls) -> float:
        """
        :return: The repetition penalty that leaves the token scores unchanged, since a
            plan repeats the words of the instruction on purpose.
        """
        return 1.0

    @cached_property
    def language_model(self) -> Llama:
        """
        :return: The loaded model, with a warning in the log if it runs on the CPU
            although :attr:`device` is the graphics card.
        """
        if self.device is ComputeDevice.GPU and not llama_supports_gpu_offload():
            logging.getLogger(__name__).warning(
                "llama-cpp-python was installed without graphics card support, so the "
                "model runs on the CPU. The README of cramspeech says how to rebuild it."
            )
        return Llama(
            model_path=str(self.model_path),
            n_gpu_layers=self.device,
            n_ctx=self.context_token_count,
            verbose=False,
        )

    @cached_property
    def formatter(self) -> MultiTurnChatFormatter:
        """
        :return: Writes the conversation as the model was trained on it.
        """
        return MultiTurnChatFormatter(reasoning_format=self.reasoning_format)

    def plan_instruction(
        self,
        *,
        instruction: str,
        snapshot: WorldSnapshot,
    ) -> PlanningConversation | PlanLanguageError:
        engine = WorldQueryEngine.from_snapshot(snapshot=snapshot)
        exchanges: tuple[QueryExchange, ...] = ()
        while True:
            turn = self.write_turn(
                prompt=self.formatter.render_prompt(
                    instruction=instruction,
                    robot_location=snapshot.robot_location,
                    exchanges=exchanges,
                ),
                grammar=AgentTurnGrammar(
                    revealed_location_identifiers=frozenset(
                        engine.revealed_location_identifiers
                    ),
                    allow_thinking=self.reasoning_format is ReasoningFormat.THINK_TAGS,
                    allow_queries=len(exchanges) < self.maximum_query_turn_count,
                ),
            )
            if isinstance(turn, PlanLanguageError):
                return turn
            if isinstance(turn, PlanTurn):
                return PlanningConversation(
                    instruction=instruction,
                    robot_location=snapshot.robot_location,
                    exchanges=exchanges,
                    plan_turn=turn,
                )
            exchanges += (
                QueryExchange(
                    turn=turn,
                    responses=tuple(
                        engine.execute_query(query=query).text for query in turn.queries
                    ),
                ),
            )

    def write_turn(
        self, *, prompt: str, grammar: AgentTurnGrammar
    ) -> AssistantTurn | PlanLanguageError:
        """
        :param prompt: The conversation so far, ending where the next turn begins.
        :param grammar: What the turn may write.
        :return: The turn the model writes, or why its text is cut off.
        """
        return AssistantTurn.read_text(
            text=self.complete_text(
                prompt=prompt,
                maximum_token_count=self.maximum_turn_token_count,
                temperature=self.planning_temperature,
                grammar=LlamaGrammar.from_string(grammar.to_gbnf_text(), verbose=False),
            ),
            reasoning_format=self.reasoning_format,
        )

    def answer_question(self, *, question: str) -> str:
        return self.complete_text(
            prompt=self.formatter.render_chat_prompt(
                messages=[ChatMessage(role=ChatRole.USER, text=question)]
            ),
            maximum_token_count=self.maximum_answer_token_count,
            temperature=self.greedy_temperature,
        )

    def complete_text(
        self,
        *,
        prompt: str,
        maximum_token_count: int,
        temperature: float,
        grammar: LlamaGrammar | None = None,
        seed: int | None = None,
    ) -> str:
        """
        :param prompt: The chat so far, ending where the next assistant message begins.
        :param maximum_token_count: The most tokens the model writes.
        :param temperature: How far the sampling strays from the likeliest token.
        :param grammar: What the model may write, or none to let it write anything.
        :param seed: Makes sampling the same on every run, or none for a random seed.
        :return: What the model writes until the message ends.
        """
        completion = self.language_model.create_completion(
            prompt=prompt,
            max_tokens=maximum_token_count,
            temperature=temperature,
            repeat_penalty=self.no_repetition_penalty,
            grammar=grammar,
            stop=[ChatMarkup.MESSAGE_END],
            seed=seed,
        )
        [choice] = completion[CompletionKey.CHOICES]
        return choice[CompletionKey.TEXT]
