"""
The evaluation of a planner on episodes of a dataset and of a model on general
questions.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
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
    GeneralQuestion,
    GeneralQuestionSuite,
    InteractiveEpisodeEvaluator,
)
from cramspeech.plan_training.scoring import (
    PlanRewardScorer,
)
from cramspeech.planning_core.world import (
    WorldGraph,
)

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
