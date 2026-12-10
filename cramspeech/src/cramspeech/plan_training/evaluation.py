"""
Measures a plan model: how often its plans reach the goals of the episodes of a dataset,
and how many general questions it still answers.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from statistics import fmean

import yaml
from krrood.adapters.json_serializer import to_json
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Sequence

from cramspeech.inference.plan_model import PlanModel
from cramspeech.plan_dataset.dataset import (
    DatasetFileName,
    DatasetSplit,
    InstructionPlanner,
    PlanningConversation,
    QuestionAnswerer,
    TaskBundle,
)
from cramspeech.plan_dataset.exceptions import PlanLanguageError
from cramspeech.plan_dataset.planning import (
    CompletedPlan,
    PlanRewardScorer,
    PlanVerifier,
    UnreadablePlan,
    VerificationReport,
)
from cramspeech.plan_dataset.world import (
    QuerySignature,
    WorldQueryEngine,
    WorldResponseFormat,
)
from cramspeech.plan_training.command_line import CommandLineSettings


# %% episodes
@dataclass(frozen=True, kw_only=True)
class EpisodeEvaluation:
    """
    How the plan of a planner for one episode turned out.
    """

    report: VerificationReport
    """
    What running the plan on the truth of the world showed.
    """

    reward: float
    """
    The reward of the plan.
    """

    conversation: PlanningConversation | PlanLanguageError
    """
    What the planner wrote, or why a turn was no tool call and no plan.
    """

    query_count: int
    """
    How many queries the planner made, zero if a turn was no tool call and no plan.
    """

    @property
    def is_goal_reached(self) -> bool:
        """
        Whether the plan reaches the goal of every command.
        """
        return isinstance(self.report, CompletedPlan) and self.report.is_goal_reached


@dataclass(frozen=True, kw_only=True)
class EvaluationSummary:
    """
    How a planner did on a set of episodes.
    """

    episode_evaluations: tuple[EpisodeEvaluation, ...]
    """
    One per episode, in the order of the episodes.
    """

    @property
    def goal_success_share(self) -> float:
        """
        The share of episodes whose plan reaches every goal.
        """
        return fmean(
            evaluation.is_goal_reached for evaluation in self.episode_evaluations
        )

    @property
    def mean_reward(self) -> float:
        """
        The reward of a plan on average.
        """
        return fmean(evaluation.reward for evaluation in self.episode_evaluations)

    @property
    def mean_query_count(self) -> float:
        """
        The queries of an episode on average.
        """
        return fmean(evaluation.query_count for evaluation in self.episode_evaluations)


@dataclass(kw_only=True)
class InteractiveEpisodeEvaluator:
    """
    Lets a planner plan episodes with the world query tool and runs its plans on the
    truth of each world.
    """

    planner: InstructionPlanner
    """
    The planner to measure.
    """

    reward_scorer: PlanRewardScorer = field(default_factory=PlanRewardScorer)
    """
    Turns the report of a plan into its reward.
    """

    def evaluate_episodes(self, *, episodes: Sequence[TaskBundle]) -> EvaluationSummary:
        """
        :param episodes: The episodes to plan, at least one.
        :return: How the plan of each episode turned out.
        """
        return EvaluationSummary(
            episode_evaluations=tuple(
                self.evaluate_episode(episode=episode) for episode in episodes
            )
        )

    def evaluate_episode(self, *, episode: TaskBundle) -> EpisodeEvaluation:
        """
        :param episode: The episode to plan.
        :return: The report and the reward of the plan, which may make as many queries
            as the oracle conversation of the episode without losing reward.
        """
        drawn_instruction = episode.drawn_instruction
        conversation = self.planner.plan_instruction(
            instruction=drawn_instruction.sentence,
            world_graph=episode.world_graph,
            robot_location=drawn_instruction.state.robot_location,
            open_containers=drawn_instruction.state.open_containers,
        )
        report = self.verify_conversation(episode=episode, conversation=conversation)
        query_count = (
            0
            if isinstance(conversation, PlanLanguageError)
            else len(conversation.queries)
        )
        return EpisodeEvaluation(
            report=report,
            reward=self.reward_scorer.score_plan(
                report=report,
                optimal_step_count=len(drawn_instruction.plan.steps),
                query_count=query_count,
                query_budget=len(episode.conversation.queries),
            ),
            query_count=query_count,
            conversation=conversation,
        )

    @staticmethod
    def verify_conversation(
        *,
        episode: TaskBundle,
        conversation: PlanningConversation | PlanLanguageError,
    ) -> VerificationReport:
        """
        :param episode: The episode the conversation plans.
        :param conversation: What the planner wrote.
        :return: What running its plan on the truth of the world showed, where a step
            that names a room or place no answer of the conversation showed, and not
            where the robot stands, names something unrevealed.
        """
        if isinstance(conversation, PlanLanguageError):
            return UnreadablePlan(error=conversation)
        drawn_instruction = episode.drawn_instruction
        world_graph = episode.world_graph
        engine = WorldQueryEngine(
            world_graph=world_graph,
            open_containers=drawn_instruction.state.open_containers,
            revealed_location_identifiers={drawn_instruction.state.robot_location},
        )
        for query in conversation.queries:
            engine.execute_query(query=query)
        hidden_locations = (
            world_graph.rooms_by_identifier.keys()
            | world_graph.places_by_identifier.keys()
        ) - engine.revealed_location_identifiers
        return PlanVerifier(world_graph=world_graph).verify_plan(
            plan_text=conversation.plan_turn.plan.to_python_text(),
            goal=drawn_instruction.goal,
            state=drawn_instruction.state,
            allowed_identifiers=drawn_instruction.allowed_identifiers
            - hidden_locations,
        )


# %% general questions
class EvaluationResourcePath(PathEnumeration):
    """
    The data files of the evaluation.
    """

    GENERAL_QUESTIONS = Path(__file__).parent / "resources" / "general_questions.yaml"
    """
    The questions that show whether a model forgot what it knew before training.
    """


class GeneralQuestionKey(StrEnum):
    """
    The keys of a question in the question file.
    """

    QUESTION = "question"
    """
    What the model is asked.
    """

    ACCEPTED_ANSWERS = "accepted_answers"
    """
    The words of which a right answer holds one.
    """


@dataclass(frozen=True, kw_only=True)
class GeneralQuestion:
    """
    A question without the header of a planning prompt, with the words that make an
    answer right.
    """

    question: str
    """
    What the model is asked.
    """

    accepted_answers: tuple[str, ...]
    """
    The words of which a right answer holds one, in any case.
    """

    def is_answered_by(self, *, answer: str) -> bool:
        """
        :param answer: What a model answered.
        :return: Whether the answer holds one of :attr:`accepted_answers` as whole
            words.
        """
        return any(
            re.search(rf"\b{re.escape(accepted)}\b", answer, re.IGNORECASE)
            for accepted in self.accepted_answers
        )


@dataclass(frozen=True, kw_only=True)
class GeneralQuestionSuite:
    """
    General knowledge questions and indirect household requests, whose answers show
    whether training made a model forget what it knew.
    """

    questions: tuple[GeneralQuestion, ...]
    """
    The questions, at least one.
    """

    @classmethod
    def from_resource(cls) -> GeneralQuestionSuite:
        """
        :return: The questions of the question file of this package.
        """
        return cls(
            questions=tuple(
                GeneralQuestion(
                    question=item[GeneralQuestionKey.QUESTION],
                    accepted_answers=tuple(item[GeneralQuestionKey.ACCEPTED_ANSWERS]),
                )
                for item in yaml.safe_load(
                    EvaluationResourcePath.GENERAL_QUESTIONS.read_text()
                )
            )
        )

    def measure_correct_share(self, *, answerer: QuestionAnswerer) -> float:
        """
        :param answerer: The model to ask.
        :return: The share of questions it answers right.
        """
        return fmean(
            question.is_answered_by(
                answer=answerer.answer_question(question=question.question)
            )
            for question in self.questions
        )


# %% command line
@dataclass(frozen=True, kw_only=True)
class ModelEvaluationResult:
    """
    How a GGUF model did on the episodes of a split and on the general questions.
    """

    settings: EvaluationCommandLine
    """
    What was evaluated.
    """

    goal_success_share: float
    """
    The share of episodes whose plan reaches every goal.
    """

    mean_reward: float
    """
    The reward of a plan on average.
    """

    mean_query_count: float
    """
    The queries of an episode on average.
    """

    mean_token_count: float
    """
    The tokens of a finished conversation on average.
    """

    report_counts: dict[str, int]
    """
    How many plans ended with each kind of verification report, by its class name.
    """

    seconds_per_episode: float
    """
    The planning time of an episode on average.
    """

    general_question_share: float
    """
    The share of general questions the model answers right.
    """


@dataclass(frozen=True, kw_only=True)
class EvaluationCommandLine(CommandLineSettings):
    """
    Evaluate a GGUF plan model on a split of the plan dataset and on general questions.
    """

    dataset_directory: Path
    """
    The directory the plan dataset was exported to.
    """

    model_path: Path
    """
    The GGUF file of the model.
    """

    output_path: Path
    """
    The JSON file the result goes into.
    """

    split: DatasetSplit = DatasetSplit.BENCHMARK
    """
    The split whose episodes the model plans.
    """

    query_signature: QuerySignature = QuerySignature.FILTERS
    """
    The arguments the world query tool takes, as the model was trained on them.
    """

    response_format: WorldResponseFormat = WorldResponseFormat.COMPACT_ROOM_LINES
    """
    How the answers of the world query tool look, as the model was trained on them.
    """

    @classmethod
    def run(cls) -> None:
        """
        Read the settings from the command line, evaluate the model and write the
        result.
        """
        logging.basicConfig(level=logging.INFO)
        settings = cls.from_command_line(arguments=sys.argv[1:])
        result = settings.evaluate_model()
        settings.output_path.write_text(
            json.dumps(to_json(result), indent=2) + "\n", encoding="utf-8"
        )
        logging.getLogger(__name__).info(
            "Goal success %.3f, mean reward %.3f, general questions %.3f, written to %s.",
            result.goal_success_share,
            result.mean_reward,
            result.general_question_share,
            settings.output_path,
        )

    def evaluate_model(self) -> ModelEvaluationResult:
        """
        :return: How the model did on the split and on :class:`GeneralQuestionSuite`.
        """
        plan_model = PlanModel(
            model_path=self.model_path,
            query_signature=self.query_signature,
            response_format=self.response_format,
        )
        episodes = TaskBundle.read_json_lines(
            path=self.dataset_directory
            / f"{self.split}{DatasetFileName.EPISODE_SUFFIX}"
        )
        started_at = time.monotonic()
        summary = InteractiveEpisodeEvaluator(planner=plan_model).evaluate_episodes(
            episodes=episodes
        )
        planning_seconds = time.monotonic() - started_at
        token_counts = [
            len(
                plan_model.language_model.tokenize(
                    plan_model.formatter.render_conversation(
                        conversation=evaluation.conversation
                    ).encode(),
                    add_bos=False,
                    special=True,
                )
            )
            for evaluation in summary.episode_evaluations
            if isinstance(evaluation.conversation, PlanningConversation)
        ]
        return ModelEvaluationResult(
            settings=self,
            goal_success_share=summary.goal_success_share,
            mean_reward=summary.mean_reward,
            mean_query_count=summary.mean_query_count,
            mean_token_count=fmean(token_counts) if token_counts else 0.0,
            report_counts=dict(
                Counter(
                    type(evaluation.report).__name__
                    for evaluation in summary.episode_evaluations
                )
            ),
            seconds_per_episode=planning_seconds / len(episodes),
            general_question_share=GeneralQuestionSuite.from_resource().measure_correct_share(
                answerer=plan_model
            ),
        )
