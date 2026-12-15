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
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from statistics import fmean

import yaml
from krrood.adapters.json_serializer import to_json
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Callable, Self, Sequence, TypeVar

from cramspeech.inference.plan_model import PlanModel
from cramspeech.plan_dataset.command_binder import DrawnInstruction
from cramspeech.plan_dataset.commands import CommandCatalog, CommandFamily
from cramspeech.plan_dataset.dataset import (
    DatasetFileName,
    DatasetSplit,
    TaskBundle,
)
from cramspeech.plan_dataset.simulation import FailureKind, SituationKind
from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.exceptions import TooFewEpisodes
from cramspeech.plan_training.scoring import (
    ConversationScorer,
    EpisodeEvaluation,
    PlanOutcome,
)
from cramspeech.planning_core.conversation import (
    InstructionPlanner,
    PlanningConversation,
    QuestionAnswerer,
)


# %% breakdown
GroupType = TypeVar("GroupType", CommandFamily, SituationKind, int)


@dataclass(frozen=True, kw_only=True)
class GoalSuccessCount:
    """
    How many episodes of a group ended with every goal reached.
    """

    reached_count: int
    """
    The episodes whose plan reaches every goal.
    """

    episode_count: int
    """
    All episodes of the group.
    """

    @classmethod
    def from_evaluations(cls, *, evaluations: Sequence[EpisodeEvaluation]) -> Self:
        """
        :param evaluations: How the episodes of the group turned out.
        :return: The counts of the group.
        """
        return cls(
            reached_count=sum(evaluation.is_goal_reached for evaluation in evaluations),
            episode_count=len(evaluations),
        )


@dataclass(frozen=True, kw_only=True)
class GoalSuccessBreakdown:
    """
    Which kinds of episodes a planner is good at and which not.
    """

    by_command_family: dict[CommandFamily, GoalSuccessCount]
    """
    The episodes with a command of each family, so an episode can count for several.
    """

    by_situation: dict[SituationKind, GoalSuccessCount]
    """
    The episodes of each situation.
    """

    by_command_count: dict[int, GoalSuccessCount]
    """
    The episodes with each number of commands.
    """

    @classmethod
    def from_evaluations(
        cls, *, evaluations: Sequence[EpisodeEvaluation], catalog: CommandCatalog
    ) -> Self:
        """
        :param evaluations: How the episodes turned out.
        :param catalog: The commands the instructions are made of.
        :return: The counts of every group that has an episode.
        """
        return cls(
            by_command_family=cls.count_by_group(
                evaluations=evaluations,
                find_groups=lambda instruction: {
                    catalog.family_by_path[path] for path in instruction.command_paths
                },
            ),
            by_situation=cls.count_by_group(
                evaluations=evaluations,
                find_groups=lambda instruction: {instruction.situation_kind},
            ),
            by_command_count=cls.count_by_group(
                evaluations=evaluations,
                find_groups=lambda instruction: {len(instruction.goal.commands)},
            ),
        )

    @staticmethod
    def count_by_group(
        *,
        evaluations: Sequence[EpisodeEvaluation],
        find_groups: Callable[[DrawnInstruction], set[GroupType]],
    ) -> dict[GroupType, GoalSuccessCount]:
        """
        :param evaluations: How the episodes turned out.
        :param find_groups: Gives the groups an instruction belongs to.
        :return: The counts of each group, in the order of the groups.
        """
        evaluations_by_group: defaultdict[GroupType, list[EpisodeEvaluation]] = (
            defaultdict(list)
        )
        for evaluation in evaluations:
            for group in find_groups(evaluation.episode.drawn_instruction):
                evaluations_by_group[group].append(evaluation)
        return {
            group: GoalSuccessCount.from_evaluations(
                evaluations=evaluations_by_group[group]
            )
            for group in sorted(evaluations_by_group)
        }


@dataclass(frozen=True, kw_only=True)
class FailedEpisode:
    """
    An episode whose goal the planner did not reach, for a person to read.
    """

    instruction: str
    """
    What the operator said.
    """

    robot_location: str
    """
    Where the robot stood.
    """

    situation: SituationKind
    """
    How the map differed from the truth.
    """

    outcome: PlanOutcome | FailureKind
    """
    What went wrong.
    """

    queries: tuple[str, ...]
    """
    What the planner asked, in order.
    """

    plan_text: str
    """
    The plan the planner wrote, or why it wrote none.
    """

    expected_plan_text: str
    """
    The shortest plan that reaches the goal.
    """

    @classmethod
    def from_evaluation(cls, *, evaluation: EpisodeEvaluation) -> Self:
        """
        :param evaluation: How an episode turned out.
        :return: The episode with what the planner did.
        """
        drawn_instruction = evaluation.episode.drawn_instruction
        conversation = evaluation.conversation
        wrote_plan = isinstance(conversation, PlanningConversation)
        return cls(
            instruction=drawn_instruction.sentence,
            robot_location=drawn_instruction.state.robot_location,
            situation=drawn_instruction.situation_kind,
            outcome=evaluation.outcome,
            queries=(
                tuple(query.eql for query in conversation.queries) if wrote_plan else ()
            ),
            plan_text=(
                conversation.plan_turn.plan.to_python_text()
                if wrote_plan
                else conversation.error_message()
            ),
            expected_plan_text=drawn_instruction.plan.to_python_text(),
        )


# %% episodes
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

    @property
    def outcome_counts(self) -> dict[PlanOutcome | FailureKind, int]:
        """
        How many plans turned out in each way, the most frequent first.
        """
        return dict(
            Counter(
                evaluation.outcome for evaluation in self.episode_evaluations
            ).most_common()
        )

    @property
    def failed_episodes(self) -> tuple[FailedEpisode, ...]:
        """
        Every episode whose plan misses a goal, in the order of the episodes.
        """
        return tuple(
            FailedEpisode.from_evaluation(evaluation=evaluation)
            for evaluation in self.episode_evaluations
            if not evaluation.is_goal_reached
        )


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

    conversation_scorer: ConversationScorer = field(default_factory=ConversationScorer)
    """
    Runs the plan of a conversation on the truth of its world and rewards it.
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
            snapshot=drawn_instruction.state.to_believed_snapshot(
                world_graph=episode.world_graph
            ),
        )
        return self.conversation_scorer.score_conversation(
            episode=episode, conversation=conversation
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

    outcome_counts: dict[PlanOutcome | FailureKind, int]
    """
    How many plans turned out in each way, the most frequent first.
    """

    goal_success_breakdown: GoalSuccessBreakdown
    """
    Which kinds of episodes the model is good at and which not.
    """

    failed_episodes: tuple[FailedEpisode, ...]
    """
    Every episode whose plan misses a goal.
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

    episode_count: int | None = None
    """
    How many episodes of :attr:`split`, the first ones, the model plans, or none for
    all of them.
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
        :raises TooFewEpisodes: If the split holds fewer episodes than asked for.
        """
        plan_model = PlanModel(model_path=self.model_path)
        episodes = TaskBundle.read_json_lines(
            path=self.dataset_directory
            / f"{self.split}{DatasetFileName.EPISODE_SUFFIX}"
        )
        if self.episode_count is not None and len(episodes) < self.episode_count:
            raise TooFewEpisodes(
                needed_count=self.episode_count, available_count=len(episodes)
            )
        episodes = episodes[: self.episode_count]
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
            outcome_counts=summary.outcome_counts,
            goal_success_breakdown=GoalSuccessBreakdown.from_evaluations(
                evaluations=summary.episode_evaluations,
                catalog=CommandCatalog.from_resource(),
            ),
            failed_episodes=summary.failed_episodes,
            seconds_per_episode=planning_seconds / len(episodes),
            general_question_share=GeneralQuestionSuite.from_resource().measure_correct_share(
                answerer=plan_model
            ),
        )
