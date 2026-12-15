"""
The chats a plan model is fine-tuned on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
)
from cramspeech.plan_dataset.dataset import (
    DatasetFileName,
    DatasetSplit,
    EpisodeGenerator,
    TaskBundle,
)
from cramspeech.plan_dataset.planner import (
    PlanVerifier,
)
from cramspeech.plan_training.exceptions import TooFewGeneralChats
from cramspeech.plan_training.scoring import (
    PlanRewardScorer,
)
from cramspeech.plan_training.training_chats import (
    GeneralChat,
    PlanTurnReward,
    PlanTurnTask,
    TokenizedChat,
    TokenizedChatSelection,
    TrainingChat,
    TrainingChatCommandLine,
    TrainingChatMix,
)
from cramspeech.planning_core.conversation import (
    ChatMarkup,
    MultiTurnChatFormatter,
)
from cramspeech.planning_core.world import WorldGraph

from ..dataset.rollout_stand_ins import CharacterOffsetTokenizer


# %% mix
@pytest.fixture
def episodes(catalog: CommandCatalog, command_world: WorldGraph) -> list[TaskBundle]:
    """
    :return: Two episodes in the command world.
    """
    return EpisodeGenerator(catalog=catalog, seed=0).generate_split(
        split=DatasetSplit.TRAIN, world_graphs=[command_world], episode_count=2
    )


@pytest.fixture
def general_chats() -> list[GeneralChat]:
    """
    :return: Two questions with their answers.
    """
    return [
        GeneralChat(question="What is the capital of France?", answer="Paris."),
        GeneralChat(question="How many legs does a spider have?", answer="Eight."),
    ]


def render_general_chats(*, chats: list[GeneralChat]) -> list[TrainingChat]:
    """
    :param chats: General chats.
    :return: The chats as the model is trained on them.
    """
    formatter = MultiTurnChatFormatter()
    return [
        TrainingChat(parts=tuple(formatter.render_parts(messages=chat.messages)))
        for chat in chats
    ]


def test_mix_holds_the_oracle_conversations_and_its_share_of_chats(
    episodes: list[TaskBundle], general_chats: list[GeneralChat]
) -> None:
    """
    Each episode is written by the oracle, and the general chats make up their share of
    all chats.
    """
    mix = TrainingChatMix(
        episodes=episodes,
        general_chats=general_chats,
        general_chat_share=1 / 3,
    )
    formatter = MultiTurnChatFormatter()

    texts = ["".join(part.text for part in chat.parts) for chat in mix.render_chats()]

    assert texts == [
        *(
            formatter.render_conversation(conversation=episode.conversation)
            for episode in episodes
        ),
        "".join(
            part.text
            for part in formatter.render_parts(messages=general_chats[0].messages)
        ),
    ]


def test_training_chats_read_back_to_themselves(
    episodes: list[TaskBundle], general_chats: list[GeneralChat], tmp_path: Path
) -> None:
    """
    The file of training chats holds every part with whether it is learned.
    """
    chats = TrainingChatMix(
        episodes=episodes, general_chats=general_chats, general_chat_share=0.5
    ).render_chats()
    path = tmp_path / "chats.jsonl"

    TrainingChat.write_json_lines(path=path, records=chats)

    assert TrainingChat.read_json_lines(path=path) == chats


def test_command_line_writes_the_chats_of_the_chosen_split(
    episodes: list[TaskBundle],
    general_chats: list[GeneralChat],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The chats come from the split the command line names, not from the training split.
    """
    (
        tmp_path / f"{DatasetSplit.VALIDATION}{DatasetFileName.EPISODE_SUFFIX}"
    ).write_text("".join(episode.to_json_line() for episode in episodes))
    GeneralChat.write_json_lines(
        path=tmp_path / "general_chats.jsonl", records=general_chats
    )
    output_path = tmp_path / "chats.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpsr-training-chats",
            "--dataset-directory",
            str(tmp_path),
            "--general-chat-path",
            str(tmp_path / "general_chats.jsonl"),
            "--output-path",
            str(output_path),
            "--split",
            DatasetSplit.VALIDATION.value,
            "--episode-count",
            str(len(episodes)),
            "--general-chat-share",
            "0",
        ],
    )

    TrainingChatCommandLine.run()

    assert (
        TrainingChat.read_json_lines(path=output_path)
        == TrainingChatMix(
            episodes=episodes, general_chats=general_chats, general_chat_share=0.0
        ).render_chats()
    )


def test_general_chat_learns_only_the_answer(general_chats: list[GeneralChat]) -> None:
    """
    The model learns the answer of the base model, not the question.
    """
    parts = MultiTurnChatFormatter().render_parts(messages=general_chats[0].messages)

    assert [part.text for part in parts if part.is_learned] == ["Paris.<|im_end|>"]


def test_mix_short_of_general_chats_raises(
    episodes: list[TaskBundle], general_chats: list[GeneralChat]
) -> None:
    """
    A share that needs more general chats than given is refused.
    """
    mix = TrainingChatMix(
        episodes=episodes, general_chats=general_chats, general_chat_share=0.75
    )

    with pytest.raises(TooFewGeneralChats):
        mix.render_chats()


# %% tokens
def test_only_the_tokens_of_learned_parts_are_learned(
    general_chats: list[GeneralChat],
) -> None:
    """
    The model learns the tokens of the answer and of the end of its message.
    """
    [chat] = render_general_chats(chats=general_chats[:1])
    tokenizer = CharacterOffsetTokenizer()

    tokenized_chat = TokenizedChat.from_chat(chat=chat, tokenizer=tokenizer)

    assert tokenized_chat == TokenizedChat(
        input_ids=[ord(character) for part in chat.parts for character in part.text],
        assistant_mask=[int(part.is_learned) for part in chat.parts for _ in part.text],
    )


def test_chat_over_the_maximum_length_is_left_out_whole(
    general_chats: list[GeneralChat],
) -> None:
    """
    A chat one token too long is counted and left out, not cut, and the other stays.
    """
    chats = render_general_chats(chats=general_chats)
    tokenizer = CharacterOffsetTokenizer()
    tokenized_chats = [
        TokenizedChat.from_chat(chat=chat, tokenizer=tokenizer) for chat in chats
    ]
    [shorter, longer] = sorted(tokenized_chats, key=lambda chat: len(chat.input_ids))

    selection = TokenizedChatSelection.from_chats(
        chats=chats,
        tokenizer=tokenizer,
        maximum_token_count=len(longer.input_ids) - 1,
    )

    assert selection == TokenizedChatSelection(chats=(shorter,), left_out_count=1)


# %% plan turns
def test_plan_turn_prompt_is_the_oracle_conversation_up_to_its_plan(
    episodes: list[TaskBundle],
) -> None:
    """
    The prompt of a plan turn followed by the plan of the oracle is the whole oracle
    conversation.
    """
    episode = episodes[0]
    conversation = episode.conversation

    task = PlanTurnTask.from_episode(episode=episode)

    assert MultiTurnChatFormatter().render_conversation(conversation=conversation) == (
        f"{task.prompt}{conversation.plan_turn.render_text()}{ChatMarkup.MESSAGE_END}\n"
    )


def test_plan_reward_is_the_reward_of_the_verified_plan(
    episodes: list[TaskBundle],
) -> None:
    """
    A written plan gets the reward its verification on the truth of the world gives,
    with the identifiers the queries of the oracle showed.
    """
    episode = episodes[0]
    drawn_instruction = episode.drawn_instruction
    conversation = episode.conversation
    oracle_plan = drawn_instruction.plan.to_python_text()
    completions = [
        oracle_plan,
        "\n".join(oracle_plan.splitlines()[:-1]),
        "navigate(",
    ]
    scorer = PlanRewardScorer()

    rewards = PlanTurnReward(
        tasks=[PlanTurnTask.from_episode(episode=episode)], scorer=scorer
    ).score_completions(completions=completions, task_index=[0, 0, 0])

    assert rewards == [
        scorer.score_plan(
            report=PlanVerifier(world_graph=episode.world_graph).verify_plan(
                plan_text=completion,
                goal=drawn_instruction.goal,
                state=drawn_instruction.state,
                allowed_identifiers=episode.shown_identifiers(
                    queries=conversation.queries
                ),
            ),
            optimal_step_count=len(drawn_instruction.plan.steps),
            query_count=0,
            query_budget=0,
        )
        for completion in completions
    ]
    assert rewards[0] > rewards[1]


def test_plan_turn_tasks_read_back_to_themselves(
    episodes: list[TaskBundle], tmp_path: Path
) -> None:
    """
    The file of plan turns holds each task with its world and instruction.
    """
    tasks = [PlanTurnTask.from_episode(episode=episode) for episode in episodes]
    path = tmp_path / "tasks.jsonl"

    PlanTurnTask.write_json_lines(path=path, records=tasks)

    assert [
        task.score_plan_text(
            text=episode.drawn_instruction.plan.to_python_text(),
            scorer=PlanRewardScorer(),
        )
        for task, episode in zip(PlanTurnTask.read_json_lines(path=path), episodes)
    ] == [1.0, 1.0]
    assert [task.prompt for task in PlanTurnTask.read_json_lines(path=path)] == [
        task.prompt for task in tasks
    ]
