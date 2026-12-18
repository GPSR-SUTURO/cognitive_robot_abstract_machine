"""
What every training run of a plan model shares: its settings, its validation with early
stopping, and the adapter, summary and GGUF file it writes. A module that trains has to
import Unsloth before this one.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
from krrood.adapters.json_serializer import to_json
from krrood.patterns.path_enumeration import PathEnumeration
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from peft import PeftModel
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    EarlyStoppingCallback,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
)
from transformers.integrations import TensorBoardCallback
from transformers.trainer_utils import IntervalStrategy, SaveStrategy, SchedulerType
from transformers.training_args import OptimizerNames
from typing_extensions import Any, Generic, TypeVar

from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.exceptions import RunDirectoryExists
from cramspeech.plan_training.graphics_card import GraphicsCard


# %% settings
@dataclass(frozen=True, kw_only=True)
class TrainingConfiguration(CommandLineSettings):
    """
    The settings every training run has.
    """

    run_directory: Path
    """
    The directory the run writes to, which must not exist yet.
    """

    learning_rate: float
    """
    The learning rate after warmup, decayed along a cosine to zero.
    """

    maximum_step_count: int
    """
    The most optimizer steps of the run.
    """

    validation_interval_steps: int
    """
    The optimizer steps between two validations.
    """

    early_stopping_patience: int
    """
    How many validations in a row may bring no improvement before the run stops.
    """

    maximum_sequence_length: int = 2048
    """
    The most tokens of a chat.
    """

    warmup_share: float = 0.03
    """
    The share of all steps over which the learning rate rises from zero.
    """

    logging_interval_steps: int = 10
    """
    The optimizer steps between two logged training metrics.
    """

    seed: int = 0
    """
    Seeds everything the run draws at random.
    """

    export_gguf: bool = True
    """
    Whether the model is exported as a GGUF file.
    """


class TrainingMetric(StrEnum):
    """
    What tells how good a model in training is, as the logs of the trainer name it.
    """

    LOSS = "loss"
    """
    How unlikely the model finds the turns it learns to write, the lower the better.
    """

    REWARD = "reward"
    """
    The mean reward of what the model writes, the higher the better.
    """

    @property
    def validation_name(self) -> str:
        """
        The name of the metric on the validation data.
        """
        return f"eval_{self}"


class GgufQuantization(StrEnum):
    """
    The number format of the exported GGUF file, as Unsloth names it.
    """

    Q4_K_M = "q4_k_m"
    """
    Four bits for most weights, six bits for half of the most sensitive ones.
    """


# %% results
class RunDirectoryEntry(PathEnumeration):
    """
    What a run writes into its run directory.
    """

    CHECKPOINTS = Path("checkpoints")
    """
    The best and the last adapter of the trainer.
    """

    TENSORBOARD = Path("tensorboard")
    """
    The TensorBoard logs of the metrics and the learning rate.
    """

    LORA_ADAPTER = Path("lora_adapter")
    """
    The LoRA adapter with its tokenizer.
    """

    MERGED_MODEL = Path("merged_model")
    """
    The model merged into the base model at 16 bits, from which Unsloth converts the
    GGUF file into the sibling directory ``merged_model_gguf``.
    """

    SUMMARY = Path("summary.json")
    """
    The :class:`TrainingSummary` of the run.
    """


@dataclass(frozen=True, kw_only=True)
class TrainingSummary:
    """
    What a training run did.
    """

    configuration: TrainingConfiguration
    """
    The settings of the run.
    """

    graphics_card: GraphicsCard
    """
    The card the run trained on.
    """

    step_count: int
    """
    The optimizer steps taken, fewer than allowed if the run stopped early.
    """

    kept_step: int
    """
    The optimizer step whose adapter the run saved and exported.
    """

    seconds_per_step: float
    """
    The time per optimizer step, validation included.
    """

    peak_gpu_memory_gigabytes: float
    """
    The most graphics card memory PyTorch held at once.
    """

    metric: TrainingMetric
    """
    What the run improved.
    """

    training_values: tuple[float, ...]
    """
    The logged values of :attr:`metric` in training, in order.
    """

    validation_values: tuple[float, ...]
    """
    The values of :attr:`metric` on the validation data, in order, for a reinforcement
    starting with the one before the first step.
    """


# %% training
ConfigurationType = TypeVar("ConfigurationType", bound=TrainingConfiguration)


@dataclass(kw_only=True)
class PlanModelTraining(Generic[ConfigurationType], SubClassSafeGeneric, ABC):
    """
    One training run, which stops once the validation no longer improves and keeps the
    adapter that did best on it.
    """

    configuration: ConfigurationType
    """
    The settings of the run.
    """

    graphics_card: GraphicsCard
    """
    The card to train on.
    """

    @property
    @abstractmethod
    def metric(self) -> TrainingMetric:
        """
        What the run improves.
        """

    @abstractmethod
    def load_model(self) -> tuple[PeftModel, PreTrainedTokenizerBase]:
        """
        :return: The model to train, with its LoRA matrices, and its tokenizer.
        """

    @abstractmethod
    def build_trainer(
        self, *, model: PeftModel, tokenizer: PreTrainedTokenizerBase
    ) -> Trainer:
        """
        :param model: The model to train.
        :param tokenizer: Its tokenizer.
        :return: The trainer with its training and validation data, with
            :meth:`build_trainer_settings` and :meth:`build_callbacks`.
        """

    @classmethod
    def run_command_line(cls) -> None:
        """
        Read the settings from the command line, train and log the summary.
        """
        logging.basicConfig(level=logging.INFO)
        configuration_class = cls.get_type_of_generic_parameter(
            parameter=ConfigurationType
        )
        summary = cls(
            configuration=configuration_class.from_command_line(arguments=sys.argv[1:]),
            graphics_card=GraphicsCard.detect(),
        ).run()
        logging.getLogger(__name__).info(
            "Finished: %s", json.dumps(to_json(summary), indent=2)
        )

    def run(self) -> TrainingSummary:
        """
        :return: The summary the run wrote.
        :raises RunDirectoryExists: If the run directory exists already.
        """
        run_directory = self.configuration.run_directory
        if run_directory.exists():
            raise RunDirectoryExists(run_directory=run_directory)
        logging.getLogger(__name__).info("Training on %s.", self.graphics_card)
        model, tokenizer = self.load_model()
        trainer = self.build_trainer(model=model, tokenizer=tokenizer)
        started_at = time.monotonic()
        trainer.train()
        summary = self.summarize(
            trainer=trainer, training_seconds=time.monotonic() - started_at
        )
        model.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        tokenizer.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        (run_directory / RunDirectoryEntry.SUMMARY).write_text(
            json.dumps(to_json(summary), indent=2) + "\n"
        )
        if self.configuration.export_gguf:
            model.save_pretrained_gguf(
                str(run_directory / RunDirectoryEntry.MERGED_MODEL),
                tokenizer,
                quantization_method=GgufQuantization.Q4_K_M.value,
            )
        return summary

    def build_trainer_settings(self) -> dict[str, Any]:
        """
        :return: The arguments of the trainer that do not depend on how the model
            learns. Validation and checkpoints share their interval, so that the trainer
            can go back to the best adapter.
        """
        configuration = self.configuration
        return dict(
            output_dir=str(configuration.run_directory / RunDirectoryEntry.CHECKPOINTS),
            max_steps=configuration.maximum_step_count,
            learning_rate=configuration.learning_rate,
            lr_scheduler_type=SchedulerType.COSINE,
            warmup_steps=configuration.warmup_share,
            optim=OptimizerNames.ADAMW_TORCH,
            logging_steps=configuration.logging_interval_steps,
            eval_strategy=IntervalStrategy.STEPS,
            eval_steps=configuration.validation_interval_steps,
            save_strategy=SaveStrategy.STEPS,
            save_steps=configuration.validation_interval_steps,
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model=self.metric.validation_name,
            greater_is_better=self.metric is TrainingMetric.REWARD,
            seed=configuration.seed,
            data_seed=configuration.seed,
        )

    def build_callbacks(self) -> list[TrainerCallback]:
        """
        :return: What stops the run early and what logs it, which creates the run
            directory.
        """
        configuration = self.configuration
        return [
            EarlyStoppingCallback(
                early_stopping_patience=configuration.early_stopping_patience
            ),
            TensorBoardCallback(
                SummaryWriter(
                    str(configuration.run_directory / RunDirectoryEntry.TENSORBOARD)
                )
            ),
        ]

    def summarize(
        self, *, trainer: Trainer, training_seconds: float
    ) -> TrainingSummary:
        """
        :param trainer: The trainer after the run.
        :param training_seconds: How long the run took.
        :return: What the run did.
        """
        state = trainer.state
        return TrainingSummary(
            configuration=self.configuration,
            graphics_card=self.graphics_card,
            step_count=state.global_step,
            kept_step=state.best_global_step or state.global_step,
            seconds_per_step=training_seconds / state.global_step,
            peak_gpu_memory_gigabytes=torch.cuda.max_memory_allocated() / 2**30,
            metric=self.metric,
            training_values=tuple(
                entry[self.metric]
                for entry in state.log_history
                if self.metric in entry
            ),
            validation_values=tuple(
                entry[self.metric.validation_name]
                for entry in state.log_history
                if self.metric.validation_name in entry
            ),
        )
