"""
Reinforces the plan turn of a fine-tuned plan model with Dr. GRPO: after the queries
and answers of an oracle, the model writes a group of plans, and each is rewarded by
running it on the truth of the world. It needs Unsloth like :mod:`sft`::

    python -m cramspeech.plan_training.rl --help
"""

from __future__ import annotations

from unsloth import FastLanguageModel

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
from datasets import Dataset
from krrood.adapters.json_serializer import to_json
from peft import PeftModel
from transformers import PreTrainedTokenizerBase
from transformers.trainer_utils import SaveStrategy, SchedulerType
from trl import GRPOConfig, GRPOTrainer
from typing_extensions import Sequence

from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.exceptions import RunDirectoryExists
from cramspeech.plan_training.sft import (
    EnvironmentVariable,
    ExperimentTracker,
    GgufQuantization,
    RunDirectoryEntry,
    TrainingOptimizer,
)
from cramspeech.plan_training.training_chats import PlanTurnReward, PlanTurnTask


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
    Reinforce the plan turn of a fine-tuned plan model and export it as GGUF.
    """

    task_path: Path
    """
    The file of plan turns, as :class:`PlanTurnTaskCommandLine` writes it.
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

    group_size: int = 8
    """
    The plans the model writes for one prompt, whose rewards are compared.
    """

    prompts_per_step: int = 2
    """
    The prompts of one optimizer step.
    """

    maximum_completion_token_count: int = 256
    """
    The most tokens of one plan.
    """

    sampling_temperature: float = 1.0
    """
    The temperature the plans are sampled at.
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


class TaskColumn(StrEnum):
    """
    The columns of the dataset the trainer reads.
    """

    PROMPT = "prompt"
    """
    The chat up to the plan turn.
    """

    TASK_INDEX = "task_index"
    """
    The position of the task in the task file, which the reward reads.
    """


class TrainerLogKey(StrEnum):
    """
    The keys of the log entries of the trainer.
    """

    REWARD = "reward"
    """
    The mean reward of the plans since the last log.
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
    How many plan turns the model could be asked.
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


# %% reinforcement
@dataclass(kw_only=True)
class PlanModelReinforcement:
    """
    One reinforcement run from a fine-tuned adapter to the new adapter, the summary and
    the GGUF file in the run directory.
    """

    configuration: ReinforcementConfiguration
    """
    The settings of the run.
    """

    def run(self) -> ReinforcementSummary:
        """
        :return: The summary the run wrote.
        :raises RunDirectoryExists: If the run directory exists already.
        """
        configuration = self.configuration
        run_directory = configuration.run_directory
        if run_directory.exists():
            raise RunDirectoryExists(run_directory=run_directory)
        tasks = PlanTurnTask.read_json_lines(path=configuration.task_path)
        run_directory.mkdir(parents=True)
        os.environ[EnvironmentVariable.TENSORBOARD_LOGGING_DIR] = str(
            run_directory / RunDirectoryEntry.TENSORBOARD
        )
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(configuration.adapter_directory),
            max_seq_length=configuration.maximum_sequence_length,
            load_in_4bit=True,
        )
        trainer = self.build_trainer(
            model=model,
            tokenizer=tokenizer,
            tasks=tasks,
        )
        started_at = time.monotonic()
        trainer.train()
        training_seconds = time.monotonic() - started_at
        model.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        tokenizer.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        summary = ReinforcementSummary(
            configuration=configuration,
            task_count=len(tasks),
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
        tasks: Sequence[PlanTurnTask],
    ) -> GRPOTrainer:
        """
        :param model: The fine-tuned model to reinforce.
        :param tokenizer: Its tokenizer.
        :param tasks: The plan turns to reinforce.
        :return: A trainer that samples a group of plans per prompt and reinforces
            them by their reward for a fixed number of steps.
        """
        configuration = self.configuration
        return GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[PlanTurnReward(tasks=tasks).score_completions],
            train_dataset=Dataset.from_dict(
                {
                    TaskColumn.PROMPT.value: [task.prompt for task in tasks],
                    TaskColumn.TASK_INDEX.value: list(range(len(tasks))),
                }
            ),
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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    finished_summary = PlanModelReinforcement(
        configuration=ReinforcementConfiguration.from_command_line(
            arguments=sys.argv[1:]
        )
    ).run()
    logging.getLogger(__name__).info(
        "Finished: %s", json.dumps(to_json(finished_summary), indent=2)
    )
