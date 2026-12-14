"""
Reinforces a fine-tuned plan model with Dr. GRPO: the model writes a group of answers
for one prompt, and each is rewarded by running its plan on the truth of the world.
It reinforces either the plan turn after the queries of an oracle or whole
conversations with its own queries. It needs Unsloth like :mod:`sft`::

    python -m cramspeech.plan_training.rl conversation --help
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
from datasets import Dataset
from krrood.adapters.json_serializer import to_json
from krrood.patterns.called_positionally import called_positionally
from peft import PeftModel
from transformers import PreTrainedTokenizerBase
from transformers.trainer_utils import SaveStrategy, SchedulerType
from trl import GRPOConfig, GRPOTrainer
from typing_extensions import Any, Callable, Sequence
from unsloth import FastLanguageModel

from cramspeech.plan_dataset.dataset import (
    DatasetFileName,
    DatasetSplit,
    TaskBundle,
)
from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.conversation_rollout import (
    ConversationRolloutRunner,
    TextTokenizer,
    TurnGenerator,
)
from cramspeech.plan_training.exceptions import RunDirectoryExists, TooFewEpisodes
from cramspeech.plan_training.sft import (
    EnvironmentVariable,
    ExperimentTracker,
    GgufQuantization,
    RunDirectoryEntry,
    TrainingOptimizer,
)
from cramspeech.plan_training.training_chats import PlanTurnReward, PlanTurnTask
from cramspeech.planning_core.world import (
    QuerySignature,
    WorldResponseFormat,
)


# %% settings
class PolicyLoss(StrEnum):
    """
    The policy losses of the trainer, as it names them.
    """

    DR_GRPO = "dr_grpo"
    """
    GRPO without the division by the length of a completion and by the spread of the
    rewards of its group.
    """


@dataclass(frozen=True, kw_only=True)
class ReinforcementConfiguration(CommandLineSettings):
    """
    Reinforce a fine-tuned plan model and export it as GGUF.
    """

    adapter_directory: Path
    """
    The LoRA adapter of the fine-tuning run to start from.
    """

    run_directory: Path
    """
    The directory the run writes to, which must not exist yet.
    """

    maximum_sequence_length: int = 2048
    """
    The most tokens of a prompt and its completion.
    """

    group_size: int = 4
    """
    The answers the model writes for one prompt, whose rewards are compared.
    """

    prompts_per_step: int = 4
    """
    The prompts of one optimizer step.
    """

    maximum_completion_token_count: int = 256
    """
    The most tokens the model writes in one turn.
    """

    sampling_temperature: float = 1.0
    """
    The temperature the answers are sampled at.
    """

    optimizer: TrainingOptimizer = TrainingOptimizer.ADAMW_TORCH
    """
    The optimizer that updates the LoRA matrices.
    """

    learning_rate: float = 5e-6
    """
    The learning rate after warmup, decayed along a cosine to zero.
    """

    warmup_share: float = 0.03
    """
    The share of all steps over which the learning rate rises from zero.
    """

    maximum_step_count: int = 200
    """
    The optimizer steps of the run.
    """

    logging_interval_steps: int = 5
    """
    The optimizer steps between two logged mean rewards.
    """

    seed: int = 0
    """
    Seeds the sampling and the order of the prompts.
    """

    export_gguf: bool = True
    """
    Whether the model is exported as a GGUF file.
    """

    gguf_quantization: GgufQuantization = GgufQuantization.Q4_K_M
    """
    The number format of the exported GGUF file.
    """


@dataclass(frozen=True, kw_only=True)
class PlanTurnReinforcementConfiguration(ReinforcementConfiguration):
    """
    Reinforce the plan turn after the queries of an oracle.
    """

    task_path: Path
    """
    The file of plan turns, as :class:`PlanTurnTaskCommandLine` writes it.
    """


@dataclass(frozen=True, kw_only=True)
class ConversationReinforcementConfiguration(ReinforcementConfiguration):
    """
    Reinforce whole conversations in which the model asks for the world itself.
    """

    dataset_directory: Path
    """
    The directory the plan dataset was exported to.
    """

    first_episode: int = 500
    """
    The first episode of the training split to use, after those of fine-tuning.
    """

    episode_count: int = 1000
    """
    How many episodes to use.
    """

    query_signature: QuerySignature = QuerySignature.FILTERS
    """
    The arguments the world query tool takes, as the model was fine-tuned on them.
    """

    response_format: WorldResponseFormat = WorldResponseFormat.COMPACT_ROOM_LINES
    """
    How the answers of the world query tool look, as the model was fine-tuned on them.
    """

    maximum_query_turn_count: int = 8
    """
    The most turns of queries before the model has to write the plan.
    """


class ReinforcedPart(StrEnum):
    """
    What of a planning conversation the model writes and is rewarded for.
    """

    PLAN_TURN = "plan_turn"
    """
    The plan after the queries and answers of the oracle.
    """

    CONVERSATION = "conversation"
    """
    The whole conversation, with the queries of the model and their real answers.
    """

    def build_reinforcement(
        self, *, arguments: Sequence[str]
    ) -> PlanModelReinforcement:
        """
        :param arguments: The command line flags of the run.
        :return: The run that reinforces this part.
        """
        if self is ReinforcedPart.PLAN_TURN:
            return PlanTurnReinforcement(
                configuration=PlanTurnReinforcementConfiguration.from_command_line(
                    arguments=arguments
                )
            )
        return ConversationReinforcement(
            configuration=ConversationReinforcementConfiguration.from_command_line(
                arguments=arguments
            )
        )


class TaskColumn(StrEnum):
    """
    The columns of the dataset the trainer reads.
    """

    PROMPT = "prompt"
    """
    The chat up to where the model writes.
    """

    TASK_INDEX = "task_index"
    """
    The position of the plan turn in the task file, which its reward reads.
    """


class RolloutKey(StrEnum):
    """
    The keys of what a custom rollout returns to the trainer.
    """

    PROMPT_IDS = "prompt_ids"
    """
    The tokens of each prompt.
    """

    COMPLETION_IDS = "completion_ids"
    """
    The tokens after each prompt.
    """

    LOGPROBS = "logprobs"
    """
    The log probabilities of the sampled tokens, none to let the trainer compute them.
    """

    ENVIRONMENT_MASK = "env_mask"
    """
    One for each token after a prompt the model wrote, zero for each other.
    """

    CONVERSATION_REWARD = "conversation_reward"
    """
    The reward of each conversation, which the reward function reads.
    """


class TrainerLogKey(StrEnum):
    """
    The keys of the log entries of the trainer.
    """

    REWARD = "reward"
    """
    The mean reward since the last log.
    """


# %% summary
@dataclass(frozen=True, kw_only=True)
class ReinforcementSummary:
    """
    What a reinforcement run did.
    """

    configuration: ReinforcementConfiguration
    """
    The settings of the run.
    """

    task_count: int
    """
    How many prompts the model could be given.
    """

    step_count: int
    """
    The optimizer steps taken.
    """

    seconds_per_step: float
    """
    The time per optimizer step, sampling included.
    """

    peak_gpu_memory_gigabytes: float
    """
    The most graphics card memory PyTorch held at once.
    """

    mean_rewards: tuple[float, ...]
    """
    The logged mean rewards, in order.
    """


# %% conversation rollouts
@dataclass(kw_only=True)
class HuggingFaceTextTokenizer(TextTokenizer):
    """
    The tokenizer of a Hugging Face model.
    """

    tokenizer: PreTrainedTokenizerBase
    """
    The tokenizer.
    """

    def encode_text(self, *, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def decode_tokens(self, *, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


@dataclass(kw_only=True)
class TrainerTurnGenerator(TurnGenerator):
    """
    Samples turns with the model a GRPO trainer trains, in its generation settings.
    """

    trainer: GRPOTrainer
    """
    The trainer.
    """

    def generate_turns(self, *, token_prefixes: Sequence[list[int]]) -> list[list[int]]:
        completion_ids, _ = self.trainer._generate_single_turn(
            list(token_prefixes), None, {}, 1
        )
        return completion_ids


@dataclass(kw_only=True)
class ConversationRollouts:
    """
    The rollout of the trainer and its reward for whole conversations.
    """

    runner: ConversationRolloutRunner
    """
    Lets the model plan an episode and scores the conversation.
    """

    episodes_by_prompt: dict[str, TaskBundle]
    """
    The episode of each first prompt.
    """

    @called_positionally
    def roll_out(self, prompts: Sequence[str], trainer: GRPOTrainer) -> dict[str, Any]:
        """
        :param prompts: The first prompts of the conversations, one per conversation.
        :param trainer: The trainer whose model writes the turns.
        :return: The tokens of each conversation, which of them the model wrote, and
            its reward.
        """
        runner = self.runner
        rollouts = runner.roll_out(
            episodes=[self.episodes_by_prompt[prompt] for prompt in prompts],
            generator=TrainerTurnGenerator(trainer=trainer),
        )
        return {
            RolloutKey.PROMPT_IDS: [rollout.prompt_token_ids for rollout in rollouts],
            RolloutKey.COMPLETION_IDS: [
                rollout.completion_token_ids for rollout in rollouts
            ],
            RolloutKey.LOGPROBS: None,
            RolloutKey.ENVIRONMENT_MASK: [
                rollout.model_token_mask for rollout in rollouts
            ],
            RolloutKey.CONVERSATION_REWARD: [
                runner.score_rollout(rollout=rollout).reward for rollout in rollouts
            ],
        }

    @staticmethod
    def read_rewards(
        *, conversation_reward: Sequence[float], **trainer_inputs: Any
    ) -> list[float]:
        """
        :param conversation_reward: The rewards :meth:`roll_out` gave.
        :param trainer_inputs: The other inputs the trainer passes, which do not count.
        :return: The rewards.
        """
        return list(conversation_reward)


# %% reinforcement
@dataclass(kw_only=True)
class PlanModelReinforcement(ABC):
    """
    One reinforcement run from a fine-tuned adapter to the new adapter, the summary and
    the GGUF file in the run directory.
    """

    configuration: ReinforcementConfiguration
    """
    The settings of the run.
    """

    @abstractmethod
    def build_dataset(self, *, tokenizer: PreTrainedTokenizerBase) -> Dataset:
        """
        :param tokenizer: The tokenizer of the model.
        :return: The prompts of the run, with a column :attr:`TaskColumn.PROMPT`.
        """

    @abstractmethod
    def build_reward_functions(self) -> list[Callable[..., list[float]]]:
        """
        :return: The functions that reward the answers to the prompts.
        """

    def build_rollout_function(
        self,
    ) -> Callable[[Sequence[str], GRPOTrainer], dict[str, Any]] | None:
        """
        :return: What writes the answers of the model, or none for single completions.
        """
        return None

    def run(self) -> ReinforcementSummary:
        """
        :return: The summary the run wrote.
        :raises RunDirectoryExists: If the run directory exists already.
        """
        configuration = self.configuration
        run_directory = configuration.run_directory
        if run_directory.exists():
            raise RunDirectoryExists(run_directory=run_directory)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(configuration.adapter_directory),
            max_seq_length=configuration.maximum_sequence_length,
            load_in_4bit=True,
        )
        dataset = self.build_dataset(tokenizer=tokenizer)
        run_directory.mkdir(parents=True)
        os.environ[EnvironmentVariable.TENSORBOARD_LOGGING_DIR] = str(
            run_directory / RunDirectoryEntry.TENSORBOARD
        )
        trainer = self.build_trainer(model=model, tokenizer=tokenizer, dataset=dataset)
        started_at = time.monotonic()
        trainer.train()
        training_seconds = time.monotonic() - started_at
        model.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        tokenizer.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        summary = ReinforcementSummary(
            configuration=configuration,
            task_count=len(dataset),
            step_count=trainer.state.global_step,
            seconds_per_step=training_seconds / trainer.state.global_step,
            peak_gpu_memory_gigabytes=torch.cuda.max_memory_allocated() / 2**30,
            mean_rewards=tuple(
                entry[TrainerLogKey.REWARD]
                for entry in trainer.state.log_history
                if TrainerLogKey.REWARD in entry
            ),
        )
        (run_directory / RunDirectoryEntry.SUMMARY).write_text(
            json.dumps(to_json(summary), indent=2) + "\n"
        )
        if configuration.export_gguf:
            model.save_pretrained_gguf(
                str(run_directory / RunDirectoryEntry.MERGED_MODEL),
                tokenizer,
                quantization_method=configuration.gguf_quantization.value,
            )
        return summary

    def build_trainer(
        self,
        *,
        model: PeftModel,
        tokenizer: PreTrainedTokenizerBase,
        dataset: Dataset,
    ) -> GRPOTrainer:
        """
        :param model: The fine-tuned model to reinforce.
        :param tokenizer: Its tokenizer.
        :param dataset: The prompts of the run.
        :return: A trainer that samples a group of answers per prompt and reinforces
            them by their reward for a fixed number of steps.
        """
        configuration = self.configuration
        return GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=self.build_reward_functions(),
            rollout_func=self.build_rollout_function(),
            train_dataset=dataset,
            args=GRPOConfig(
                output_dir=str(
                    configuration.run_directory / RunDirectoryEntry.CHECKPOINTS
                ),
                loss_type=PolicyLoss.DR_GRPO.value,
                num_generations=configuration.group_size,
                per_device_train_batch_size=configuration.group_size,
                gradient_accumulation_steps=configuration.prompts_per_step,
                max_completion_length=configuration.maximum_completion_token_count,
                temperature=configuration.sampling_temperature,
                max_steps=configuration.maximum_step_count,
                learning_rate=configuration.learning_rate,
                lr_scheduler_type=SchedulerType.COSINE,
                warmup_steps=configuration.warmup_share,
                optim=configuration.optimizer.value,
                save_strategy=SaveStrategy.NO,
                logging_steps=configuration.logging_interval_steps,
                report_to=[ExperimentTracker.TENSORBOARD.value],
                seed=configuration.seed,
                data_seed=configuration.seed,
            ),
        )


@dataclass(kw_only=True)
class PlanTurnReinforcement(PlanModelReinforcement):
    """
    Reinforces the plan turn after the queries and answers of an oracle.
    """

    configuration: PlanTurnReinforcementConfiguration
    """
    The settings of the run.
    """

    tasks: Sequence[PlanTurnTask] = ()
    """
    The plan turns of the run, read by :meth:`build_dataset`.
    """

    def build_dataset(self, *, tokenizer: PreTrainedTokenizerBase) -> Dataset:
        self.tasks = PlanTurnTask.read_json_lines(path=self.configuration.task_path)
        return Dataset.from_dict(
            {
                TaskColumn.PROMPT.value: [task.prompt for task in self.tasks],
                TaskColumn.TASK_INDEX.value: list(range(len(self.tasks))),
            }
        )

    def build_reward_functions(self) -> list[Callable[..., list[float]]]:
        return [PlanTurnReward(tasks=self.tasks).score_completions]


@dataclass(kw_only=True)
class ConversationReinforcement(PlanModelReinforcement):
    """
    Reinforces whole conversations in which the model asks for the world itself.
    """

    configuration: ConversationReinforcementConfiguration
    """
    The settings of the run.
    """

    rollouts: ConversationRollouts | None = None
    """
    The rollout and reward of the run, built by :meth:`build_dataset`.
    """

    def build_dataset(self, *, tokenizer: PreTrainedTokenizerBase) -> Dataset:
        """
        :raises TooFewEpisodes: If the training split holds fewer episodes than asked
            for.

        .. note:: Of episodes with the same first prompt, only the first is kept.
        """
        configuration = self.configuration
        episodes = TaskBundle.read_json_lines(
            path=configuration.dataset_directory
            / f"{DatasetSplit.TRAIN}{DatasetFileName.EPISODE_SUFFIX}"
        )
        last_episode = configuration.first_episode + configuration.episode_count
        if len(episodes) < last_episode:
            raise TooFewEpisodes(
                needed_count=last_episode, available_count=len(episodes)
            )
        runner = ConversationRolloutRunner(
            tokenizer=HuggingFaceTextTokenizer(tokenizer=tokenizer),
            query_signature=configuration.query_signature,
            response_format=configuration.response_format,
            maximum_query_turn_count=configuration.maximum_query_turn_count,
        )
        episodes_by_prompt: dict[str, TaskBundle] = {}
        for episode in episodes[configuration.first_episode : last_episode]:
            episodes_by_prompt.setdefault(
                runner.render_first_prompt(episode=episode), episode
            )
        self.rollouts = ConversationRollouts(
            runner=runner, episodes_by_prompt=episodes_by_prompt
        )
        return Dataset.from_dict({TaskColumn.PROMPT.value: list(episodes_by_prompt)})

    def build_reward_functions(self) -> list[Callable[..., list[float]]]:
        return [self.rollouts.read_rewards]

    def build_rollout_function(
        self,
    ) -> Callable[[Sequence[str], GRPOTrainer], dict[str, Any]]:
        return self.rollouts.roll_out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    finished_summary = (
        ReinforcedPart(sys.argv[1]).build_reinforcement(arguments=sys.argv[2:]).run()
    )
    logging.getLogger(__name__).info(
        "Finished: %s", json.dumps(to_json(finished_summary), indent=2)
    )
