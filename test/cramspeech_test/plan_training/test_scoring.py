"""
The reward of the verdict on a plan text.
"""

from __future__ import annotations

import pytest
from cramspeech.plan_dataset.planner import (
    CompletedPlan,
    ContainersLeftOpen,
    FailedStep,
    UnreadablePlan,
    VerificationReport,
)
from cramspeech.plan_dataset.simulation import FailureKind
from cramspeech.plan_training.scoring import PlanRewardScorer
from cramspeech.planning_core.exceptions import MalformedPlanStatement
from typing_extensions import Callable


# %% helpers
@pytest.fixture
def scorer() -> PlanRewardScorer:
    """
    :return: The scorer with its default rewards.
    """
    return PlanRewardScorer()


def score_with_optimum(
    *,
    scorer: PlanRewardScorer,
    report: VerificationReport,
    optimal_step_count: int = 4,
    query_count: int = 0,
    query_budget: int = 0,
) -> float:
    """
    :return: The reward of the report, for a plan whose optimum is four steps and that
        queried nothing within a budget of none.
    """
    return scorer.score_plan(
        report=report,
        optimal_step_count=optimal_step_count,
        query_count=query_count,
        query_budget=query_budget,
    )


def completed(*, step_count: int, reached: int = 1, commands: int = 1) -> CompletedPlan:
    """
    :return: The verdict on a plan that ran to its end.
    """
    return CompletedPlan(
        step_count=step_count,
        reached_command_count=reached,
        command_count=commands,
    )


# %% reward
@pytest.mark.parametrize(
    ("report", "query_count", "query_budget", "expected_reward"),
    [
        pytest.param(
            UnreadablePlan(error=MalformedPlanStatement(statement_text="")),
            0,
            0,
            lambda scorer: scorer.unreadable_reward,
            id="unreadable plan",
        ),
        pytest.param(
            ContainersLeftOpen(container_identifiers=frozenset({"fridge_1"})),
            0,
            0,
            lambda scorer: scorer.containers_left_open_reward,
            id="container left open",
        ),
        pytest.param(
            completed(step_count=4, reached=0, commands=3),
            0,
            0,
            lambda scorer: 0.0,
            id="no command reached",
        ),
        pytest.param(
            completed(step_count=4, reached=1, commands=2),
            0,
            0,
            lambda scorer: scorer.incomplete_reward_ceiling / 2,
            id="one command of two reached",
        ),
        pytest.param(
            completed(step_count=4, reached=2, commands=3),
            0,
            0,
            lambda scorer: scorer.incomplete_reward_ceiling * 2 / 3,
            id="two commands of three reached",
        ),
        pytest.param(
            completed(step_count=4),
            5,
            5,
            lambda scorer: scorer.highest_success_reward,
            id="optimal plan",
        ),
        pytest.param(
            completed(step_count=6),
            5,
            5,
            lambda scorer: (
                scorer.highest_success_reward - 2 * scorer.extra_step_penalty
            ),
            id="extra steps",
        ),
        pytest.param(
            completed(step_count=4),
            8,
            5,
            lambda scorer: (
                scorer.highest_success_reward - 3 * scorer.extra_query_penalty
            ),
            id="extra queries",
        ),
        pytest.param(
            completed(step_count=6),
            8,
            5,
            lambda scorer: (
                scorer.highest_success_reward
                - 2 * scorer.extra_step_penalty
                - 3 * scorer.extra_query_penalty
            ),
            id="extra steps and queries",
        ),
        pytest.param(
            completed(step_count=2),
            0,
            5,
            lambda scorer: scorer.highest_success_reward,
            id="below the optimum earns no bonus",
        ),
        pytest.param(
            completed(step_count=100),
            100,
            0,
            lambda scorer: scorer.lowest_success_reward,
            id="many extras stop at the floor",
        ),
    ],
)
def test_report_earns_its_reward(
    scorer: PlanRewardScorer,
    report: VerificationReport,
    query_count: int,
    query_budget: int,
    expected_reward: Callable[[PlanRewardScorer], float],
) -> None:
    """
    The reward follows the kind of the report, the share of the commands reached, and
    the steps and queries beyond the optimum and the budget.
    """
    reward = score_with_optimum(
        scorer=scorer,
        report=report,
        query_count=query_count,
        query_budget=query_budget,
    )

    assert reward == pytest.approx(expected_reward(scorer))


@pytest.mark.parametrize("failure", list(FailureKind))
def test_failed_step_earns_less_if_it_needed_clairvoyance(
    scorer: PlanRewardScorer, failure: FailureKind
) -> None:
    """
    Naming what the robot was never shown, or taking an object from where only chance
    puts it, is worse than any other failure.
    """
    report = FailedStep(step_index=0, failure=failure)

    expected = (
        scorer.unrevealed_reward
        if failure
        in (FailureKind.UNREVEALED_ENTITY, FailureKind.OBJECT_MAPPED_ELSEWHERE)
        else scorer.failed_step_reward
    )
    assert score_with_optimum(scorer=scorer, report=report) == expected


def test_failed_step_earns_more_the_more_commands_were_finished_before_it(
    scorer: PlanRewardScorer,
) -> None:
    """
    The reward rises from that of a plan that fails at once to that of a plan that runs
    to its end but leaves a container open, and no further.
    """
    rewards = [
        score_with_optimum(
            scorer=scorer,
            report=FailedStep(
                step_index=5,
                failure=FailureKind.WRONG_LOCATION,
                reached_command_share=share,
            ),
        )
        for share in (0.0, 0.5, 1.0)
    ]

    assert rewards == pytest.approx(
        [
            scorer.failed_step_reward,
            (scorer.failed_step_reward + scorer.containers_left_open_reward) / 2,
            scorer.containers_left_open_reward,
        ]
    )


def test_the_intervals_of_the_reports_never_overlap(scorer: PlanRewardScorer) -> None:
    """
    Each kind of report scores above every kind that is worse, whatever the plan.
    """
    failures = [
        scorer.unrevealed_reward,
        scorer.failed_step_reward,
        scorer.containers_left_open_reward,
    ]

    assert -1.0 <= scorer.unreadable_reward < min(failures)
    assert max(failures) < 0.0
    assert scorer.incomplete_reward_ceiling < scorer.lowest_success_reward
    assert scorer.highest_success_reward <= 1.0
    assert scorer.unrevealed_reward <= scorer.failed_step_reward
    assert scorer.failed_step_reward <= scorer.containers_left_open_reward
