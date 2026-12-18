"""
Reinforces a fine-tuned plan model: it plans every episode several times with its own
queries, each conversation is rewarded by running its plan on the truth of the world,
and the better ones of a group become more likely (GRPO). It needs Unsloth like
:mod:`sft` and runs in the same folder::

    python -m cramspeech.plan_training.rl
"""

from __future__ import annotations

# Unsloth changes the other training libraries, so it has to be imported before them.
from unsloth import FastLanguageModel

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from datasets import Dataset
from krrood.patterns.called_positionally import called_positionally
from peft import PeftModel
from transformers import PreTrainedTokenizerBase
from trl import GRPOConfig, GRPOTrainer
from typing_extensions import Any, Sequence

from cramspeech.plan_dataset.dataset import DatasetSplit, TaskBundle
from cramspeech.plan_training.conversation_rollout import (
    ConversationRolloutRunner,
    TextTokenizer,
    TurnGenerator,
)
from cramspeech.plan_training.training_run import (
    PlanModelTraining,
    TrainingConfiguration,
    TrainingMetric,
)


# %% settings
class PolicyLoss(StrEnum):
    """
    How the losses of the tokens of a conversation are added up, as the trainer names
    it.
    """

    GRPO = "grpo"
    """
    The mean over the conversation, which favours short conversations.
    """

    DR_GRPO = "dr_grpo"
    """
    The sum over the conversation, so that its length does not count.
    """


@dataclass(frozen=True, kw_only=True)
class ReinforcementConfiguration(TrainingConfiguration):
    """
    Reinforce a fine-tuned plan model and export it as GGUF.
    """

    adapter_directory: Path = Path("fine_tuning/lora_adapter")
    """
    The LoRA adapter of the fine-tuning run to start from.
    """

    dataset_directory: Path = Path("gpsr_planner_dataset")
    """
    The directory the plan dataset was exported to.
    """

    run_directory: Path = Path("reinforcement")
    """
    The directory the run writes to, which must not exist yet.
    """

    first_episode: int = 4500
    """
    The first episode of the training split to use, after those of fine-tuning.
    """

    episode_count: int = 1000
    """
    How many episodes to use.
    """

    validation_episode_count: int = 200
    """
    How many episodes of the validation split the model plans once at each validation.
    """

    oracle_writes_queries: bool = False
    """
    Whether the model writes only the plan, after the queries and answers of the oracle.
    """

    policy_loss: PolicyLoss = PolicyLoss.DR_GRPO
    """
    The loss of the trainer.
    """

    group_size: int = 4
    """
    The conversations the model writes for one episode, whose rewards are compared.
    """

    episodes_per_step: int = 4
    """
    The episodes of one optimizer step.
    """

    maximum_completion_token_count: int = 256
    """
    The most tokens the model writes in one turn.
    """

    learning_rate: float = 5e-6
    """
    The learning rate after warmup, decayed along a cosine to zero.
    """

    maximum_step_count: int = 200
    """
    The most optimizer steps of the run.
    """

    validation_interval_steps: int = 50
    """
    The optimizer steps between two measurements of the validation reward.
    """

    early_stopping_patience: int = 2
    """
    How many validations in a row may bring no higher reward before the run stops.
    """


class PromptColumn(StrEnum):
    """
    The columns of the dataset the trainer reads.
    """

    PROMPT = "prompt"
    """
    The chat up to where the model writes.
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


# %% model in training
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


# %% reinforcement
@dataclass(kw_only=True)
class PlanModelReinforcement(PlanModelTraining[ReinforcementConfiguration]):
    """
    Makes the conversations of the model that reach the goals more likely.
    """

    episodes_by_prompt: dict[str, TaskBundle] = field(default_factory=dict)
    """
    The episode of each first prompt, for training and validation.
    """

    @property
    def metric(self) -> TrainingMetric:
        return TrainingMetric.REWARD

    def load_model(self) -> tuple[PeftModel, PreTrainedTokenizerBase]:
        return FastLanguageModel.from_pretrained(
            model_name=str(self.configuration.adapter_directory),
            max_seq_length=self.configuration.maximum_sequence_length,
            load_in_4bit=True,
        )

    def build_trainer(
        self, *, model: PeftModel, tokenizer: PreTrainedTokenizerBase
    ) -> GRPOTrainer:
        configuration = self.configuration
        return GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[self.read_rewards],
            rollout_func=self.roll_out,
            train_dataset=self.build_dataset(
                tokenizer=tokenizer,
                split=DatasetSplit.TRAIN,
                first_episode=configuration.first_episode,
                episode_count=configuration.episode_count,
            ),
            eval_dataset=self.build_dataset(
                tokenizer=tokenizer,
                split=DatasetSplit.VALIDATION,
                first_episode=0,
                episode_count=configuration.validation_episode_count,
            ),
            args=GRPOConfig(
                **self.build_trainer_settings(),
                eval_on_start=True,
                loss_type=configuration.policy_loss.value,
                # Dividing by the spread of a group would make one extra step weigh as
                # much as a missed goal.
                scale_rewards=False,
                num_generations=configuration.group_size,
                num_generations_eval=1,
                per_device_train_batch_size=configuration.group_size,
                per_device_eval_batch_size=configuration.group_size,
                gradient_accumulation_steps=configuration.episodes_per_step,
                max_completion_length=configuration.maximum_completion_token_count,
            ),
            callbacks=self.build_callbacks(),
        )

    def build_dataset(
        self,
        *,
        tokenizer: PreTrainedTokenizerBase,
        split: DatasetSplit,
        first_episode: int,
        episode_count: int,
    ) -> Dataset:
        """
        :param tokenizer: The tokenizer of the model.
        :param split: The split to read episodes from.
        :param first_episode: The position of the first one in the split.
        :param episode_count: How many episodes to read.
        :return: The first prompt of each episode, which :attr:`episodes_by_prompt`
            remembers. Of episodes with the same prompt, only the first is kept.
        """
        runner = self.build_runner(tokenizer=tokenizer)
        episodes_by_prompt: dict[str, TaskBundle] = {}
        for episode in TaskBundle.read_split(
            dataset_directory=self.configuration.dataset_directory,
            split=split,
            first_episode=first_episode,
            episode_count=episode_count,
        ):
            episodes_by_prompt.setdefault(
                runner.render_first_prompt(episode=episode), episode
            )
        self.episodes_by_prompt.update(episodes_by_prompt)
        return Dataset.from_dict({PromptColumn.PROMPT.value: list(episodes_by_prompt)})

    def build_runner(
        self, *, tokenizer: PreTrainedTokenizerBase
    ) -> ConversationRolloutRunner:
        """
        :param tokenizer: The tokenizer of the model.
        :return: What lets the model plan an episode and scores the conversation.
        """
        return ConversationRolloutRunner(
            tokenizer=HuggingFaceTextTokenizer(tokenizer=tokenizer),
            oracle_writes_queries=self.configuration.oracle_writes_queries,
        )

    @called_positionally
    def roll_out(self, prompts: Sequence[str], trainer: GRPOTrainer) -> dict[str, Any]:
        """
        :param prompts: The first prompts of the conversations, one per conversation.
        :param trainer: The trainer whose model writes the turns.
        :return: The tokens of each conversation, which of them the model wrote, and
            its reward.
        """
        runner = self.build_runner(tokenizer=trainer.processing_class)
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


if __name__ == "__main__":
    PlanModelReinforcement.run_command_line()
