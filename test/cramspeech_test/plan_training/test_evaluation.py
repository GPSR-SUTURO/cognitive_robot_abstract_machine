"""
The evaluation of a planner on episodes of a dataset and of a model on general
questions.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest
from cramspeech.plan_dataset.command_binder import DrawnInstruction
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
)
from cramspeech.plan_dataset.dataset import (
    DatasetSplit,
    EpisodeGenerator,
    TaskBundle,
)
from cramspeech.plan_dataset.planner import (
    FailedStep,
)
from cramspeech.plan_dataset.simulation import (
    FailureKind,
)
from cramspeech.plan_training.evaluation import (
    EvaluationSummary,
    FailedEpisode,
    GeneralQuestion,
    GeneralQuestionSuite,
    GoalSuccessBreakdown,
    GoalSuccessCount,
    InteractiveEpisodeEvaluator,
)
from cramspeech.plan_training.scoring import (
    ConversationScorer,
    EpisodeEvaluation,
    PlanOutcome,
    PlanRewardScorer,
)
from cramspeech.planning_core.plan_language import InstructionPlan
from cramspeech.planning_core.world import (
    WorldGraph,
)
from krrood.adapters.json_serializer import from_json, to_json

from ..dataset.planner_stand_ins import (
    AnswererRepeatingAnswers,
    PlannerRepeatingConversations,
    PlannerWritingNothing,
)


# %% episodes
@pytest.fixture
def episodes(catalog: CommandCatalog, command_world: WorldGraph) -> list[TaskBundle]:
    """
    :return: Two episodes in the command world, each with the conversation of the
        oracle.
    """
    return EpisodeGenerator(catalog=catalog, seed=0).generate_split(
        split=DatasetSplit.TRAIN, world_graphs=[command_world], episode_count=2
    )


def test_planner_repeating_the_oracle_reaches_every_goal(
    episodes: list[TaskBundle],
) -> None:
    """
    The conversations of the oracle reach every goal with the best reward.
    """
    planner = PlannerRepeatingConversations(
        conversations_by_instruction={
            episode.drawn_instruction.sentence: episode.conversation
            for episode in episodes
        }
    )

    summary = InteractiveEpisodeEvaluator(planner=planner).evaluate_episodes(
        episodes=episodes
    )

    assert summary.goal_success_share == 1.0
    assert summary.mean_reward == PlanRewardScorer().highest_success_reward


def test_planner_writing_nothing_reaches_no_goal(episodes: list[TaskBundle]) -> None:
    """
    A turn that is no tool call and no plan reaches no goal and gets the reward of
    unreadable text.
    """
    summary = InteractiveEpisodeEvaluator(
        planner=PlannerWritingNothing()
    ).evaluate_episodes(episodes=episodes)

    assert summary.goal_success_share == 0.0
    assert summary.mean_reward == PlanRewardScorer().unreadable_reward


def test_plan_naming_a_location_no_answer_showed_fails(
    episodes: list[TaskBundle],
) -> None:
    """
    The plan of the oracle without its queries names a location the planner never looked
    up.
    """
    episode = next(episode for episode in episodes if episode.conversation.exchanges)
    planner = PlannerRepeatingConversations(
        conversations_by_instruction={
            episode.drawn_instruction.sentence: replace(
                episode.conversation, exchanges=()
            )
        }
    )

    evaluation = InteractiveEpisodeEvaluator(planner=planner).evaluate_episode(
        episode=episode
    )

    assert isinstance(evaluation.report, FailedStep)
    assert evaluation.report.failure is FailureKind.UNREVEALED_ENTITY
    assert evaluation.reward == PlanRewardScorer().unrevealed_reward


# %% failure report
@pytest.fixture
def evaluations(episodes: list[TaskBundle]) -> list[EpisodeEvaluation]:
    """
    :return: The first episode planned by the oracle, the second by nobody.
    """
    reached, failed = episodes
    scorer = ConversationScorer()
    return [
        scorer.score_conversation(episode=reached, conversation=reached.conversation),
        scorer.score_conversation(
            episode=failed,
            conversation=PlannerWritingNothing().plan_instruction(
                instruction=failed.drawn_instruction.sentence,
                snapshot=failed.drawn_instruction.state.to_believed_snapshot(
                    world_graph=failed.world_graph
                ),
            ),
        ),
    ]


def test_plan_that_runs_past_the_goal_misses_it(episodes: list[TaskBundle]) -> None:
    """
    A plan that only goes to the operator runs but does nothing that was asked for.
    """
    episode = episodes[0]
    conversation = replace(
        episode.conversation,
        plan_turn=replace(
            episode.conversation.plan_turn,
            plan=InstructionPlan.from_python_text(text='navigate(person="operator")'),
        ),
    )

    evaluation = ConversationScorer().score_conversation(
        episode=episode, conversation=conversation
    )

    assert evaluation.outcome is PlanOutcome.GOAL_MISSED


def test_breakdown_counts_an_episode_in_each_of_its_groups(
    evaluations: list[EpisodeEvaluation], catalog: CommandCatalog
) -> None:
    """
    Each group holds its episodes and how many of them reach every goal, and an episode
    counts once for a family, however many commands it has of it.
    """

    def count_groups(groups_by_episode: list[set]) -> dict:
        """
        :param groups_by_episode: The groups of the reached and of the failed episode.
        :return: The counts of each group.
        """
        reached_groups, failed_groups = groups_by_episode
        episode_counts = Counter([*reached_groups, *failed_groups])
        return {
            group: GoalSuccessCount(
                reached_count=int(group in reached_groups), episode_count=episode_count
            )
            for group, episode_count in episode_counts.items()
        }

    instructions: list[DrawnInstruction] = [
        evaluation.episode.drawn_instruction for evaluation in evaluations
    ]

    breakdown = GoalSuccessBreakdown.from_evaluations(
        evaluations=evaluations, catalog=catalog
    )

    assert breakdown == GoalSuccessBreakdown(
        by_command_family=count_groups(
            [
                {catalog.family_by_path[path] for path in instruction.command_paths}
                for instruction in instructions
            ]
        ),
        by_situation=count_groups(
            [{instruction.situation_kind} for instruction in instructions]
        ),
        by_command_count=count_groups(
            [{len(instruction.goal.commands)} for instruction in instructions]
        ),
    )


def test_summary_lists_the_failed_episode_and_reads_back(
    evaluations: list[EpisodeEvaluation],
) -> None:
    """
    Only the failed episode is listed, with the plan that was expected, and its report
    survives JSON.
    """
    summary = EvaluationSummary(episode_evaluations=tuple(evaluations))
    failed_instruction = evaluations[1].episode.drawn_instruction

    assert summary.outcome_counts == {
        PlanOutcome.GOAL_REACHED: 1,
        PlanOutcome.UNREADABLE: 1,
    }
    [failed_episode] = summary.failed_episodes
    assert failed_episode == FailedEpisode(
        instruction=failed_instruction.sentence,
        robot_location=failed_instruction.state.robot_location,
        situation=failed_instruction.situation_kind,
        outcome=PlanOutcome.UNREADABLE,
        queries=(),
        plan_text=evaluations[1].conversation.error_message(),
        expected_plan_text=failed_instruction.plan.to_python_text(),
    )
    assert from_json(json.loads(json.dumps(to_json(failed_episode)))) == failed_episode


# %% general questions
@pytest.fixture(scope="module")
def suite() -> GeneralQuestionSuite:
    """
    :return: The questions of the question file.
    """
    return GeneralQuestionSuite.from_resource()


def test_answerer_knowing_every_answer_answers_all(
    suite: GeneralQuestionSuite,
) -> None:
    """
    An answer that holds an accepted answer within a sentence is right.
    """
    answerer = AnswererRepeatingAnswers(
        answers_by_question={
            question.question: f"I would say {question.accepted_answers[0]}."
            for question in suite.questions
        }
    )

    assert suite.measure_correct_share(answerer=answerer) == 1.0


def test_answerer_saying_nothing_answers_none(suite: GeneralQuestionSuite) -> None:
    """
    An empty answer is wrong.
    """
    answerer = AnswererRepeatingAnswers(
        answers_by_question={question.question: "" for question in suite.questions}
    )

    assert suite.measure_correct_share(answerer=answerer) == 0.0


def test_accepted_answer_inside_a_longer_word_is_wrong() -> None:
    """
    An accepted answer counts only as a whole word.
    """
    question = GeneralQuestion(
        question="How many legs does a spider have?", accepted_answers=("eight",)
    )

    assert not question.is_answered_by(answer="eighteen")
