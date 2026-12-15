"""
Fine-tunes a language model with QLoRA on oracle conversations and general chats,
learning only the assistant turns, and exports it as GGUF for
:class:`cramspeech.inference.plan_model.PlanModel`. It needs Unsloth in an environment
of its own, as ``cramspeech/README.md`` describes::

    python -m cramspeech.plan_training.sft --help
"""

from __future__ import annotations

# Unsloth changes the other training libraries, so it has to be imported before them.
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
from krrood.patterns.path_enumeration import PathEnumeration
from peft import PeftModel
from transformers import PreTrainedTokenizerBase
from transformers.trainer_utils import IntervalStrategy, SaveStrategy, SchedulerType
from trl import SFTConfig, SFTTrainer

from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.exceptions import RunDirectoryExists
from cramspeech.plan_training.graphics_card import GraphicsCard
from cramspeech.plan_training.training_chats import (
    TokenizedChatSelection,
    TrainingChat,
)


# %% settings
class GgufQuantization(StrEnum):
    """
    The number formats of the exported GGUF file, as Unsloth names them.
    """

    Q4_K_M = "q4_k_m"
    """
    Four bits for most weights, six bits for half of the most sensitive ones.
    """

    Q8_0 = "q8_0"
    """
    Eight bits for every weight.
    """


class TrainingOptimizer(StrEnum):
    """
    The optimizers a run can update the LoRA matrices with, as the trainer names them.
    """

    ADAMW_TORCH = "adamw_torch"
    """
    The AdamW of PyTorch, which runs on ROCm as well as on CUDA.
    """


class ExperimentTracker(StrEnum):
    """
    The integrations the trainer reports its logs to.
    """

    TENSORBOARD = "tensorboard"
    """
    TensorBoard event files.
    """


class LoraTargetModule(StrEnum):
    """
    The linear layers of a Qwen2.5 decoder layer that LoRA adapts.
    """

    QUERY_PROJECTION = "q_proj"
    """
    The query projection of attention.
    """

    KEY_PROJECTION = "k_proj"
    """
    The key projection of attention.
    """

    VALUE_PROJECTION = "v_proj"
    """
    The value projection of attention.
    """

    OUTPUT_PROJECTION = "o_proj"
    """
    The output projection of attention.
    """

    GATE_PROJECTION = "gate_proj"
    """
    The gate projection of the feed-forward block.
    """

    UP_PROJECTION = "up_proj"
    """
    The up projection of the feed-forward block.
    """

    DOWN_PROJECTION = "down_proj"
    """
    The down projection of the feed-forward block.
    """


@dataclass(frozen=True, kw_only=True)
class FineTuningConfiguration(CommandLineSettings):
    """
    Fine-tune a plan model with QLoRA and export it as GGUF.
    """

    chat_path: Path
    """
    The file of chats to learn, as :class:`TrainingChatCommandLine` writes it.
    """

    run_directory: Path
    """
    The directory the run writes to, which must not exist yet.
    """

    base_model_name: str = "unsloth/Qwen2.5-3B-Instruct"
    """
    The Hugging Face name of the model to fine-tune.
    """

    maximum_sequence_length: int = 2048
    """
    The most tokens of one chat. A longer chat is left out.
    """

    lora_rank: int = 16
    """
    The rank of the LoRA matrices.
    """

    lora_alpha: int = 32
    """
    Scales what LoRA adds to a layer by this value over :attr:`lora_rank`.
    """

    lora_dropout: float = 0.05
    """
    The share of LoRA inputs dropped during training.
    """

    optimizer: TrainingOptimizer = TrainingOptimizer.ADAMW_TORCH
    """
    The optimizer that updates the LoRA matrices.
    """

    learning_rate: float = 2e-4
    """
    The learning rate after warmup, decayed along a cosine to zero.
    """

    warmup_share: float = 0.03
    """
    The share of all steps over which the learning rate rises from zero.
    """

    weight_decay: float = 0.01
    """
    The decoupled weight decay of the optimizer.
    """

    training_batch_size: int = 4
    """
    The chats of one forward pass.
    """

    gradient_accumulation_steps: int = 2
    """
    The forward passes whose gradients make one optimizer step.
    """

    maximum_step_count: int = 200
    """
    The optimizer steps of the run.
    """

    logging_interval_steps: int = 10
    """
    The optimizer steps between two logged training losses.
    """

    validation_chat_path: Path | None = None
    """
    Chats the model never learns, whose loss shows whether it learns the chats by
    heart. With them, the run keeps the adapter of the lowest validation loss.
    """

    validation_interval_steps: int = 50
    """
    The optimizer steps between two measurements of the validation loss.
    """

    seed: int = 0
    """
    Seeds the LoRA initialization and the order of training.
    """

    export_gguf: bool = True
    """
    Whether the model is exported as a GGUF file.
    """

    gguf_quantization: GgufQuantization = GgufQuantization.Q4_K_M
    """
    The number format of the exported GGUF file.
    """


# %% run directory
class RunDirectoryEntry(PathEnumeration):
    """
    What a run writes into its run directory.
    """

    CHECKPOINTS = Path("checkpoints")
    """
    The working directory of the trainer.
    """

    TENSORBOARD = Path("tensorboard")
    """
    The TensorBoard logs of loss and learning rate.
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
    The :class:`FineTuningSummary` of the run.
    """


class EnvironmentVariable(StrEnum):
    """
    The environment variables a run sets for the libraries it uses.
    """

    TENSORBOARD_LOGGING_DIR = "TENSORBOARD_LOGGING_DIR"
    """
    Where the trainer writes its TensorBoard logs.
    """


class DatasetColumn(StrEnum):
    """
    The columns of the dataset the trainer reads.
    """

    INPUT_IDS = "input_ids"
    """
    The tokens of a chat.
    """

    ASSISTANT_MASKS = "assistant_masks"
    """
    One for every token the model learns to write, zero for every other.
    """


class TrainerLogKey(StrEnum):
    """
    The keys of the log entries of the trainer.
    """

    TRAINING_LOSS = "loss"
    """
    The training loss of the steps since the last log.
    """

    VALIDATION_LOSS = "eval_loss"
    """
    The loss on the validation chats.
    """


# %% summary
@dataclass(frozen=True, kw_only=True)
class FineTuningSummary:
    """
    What a fine-tuning run did.
    """

    configuration: FineTuningConfiguration
    """
    The settings of the run.
    """

    graphics_card: GraphicsCard
    """
    The card the run trained on.
    """

    chat_count: int
    """
    How many chats the model learned, episodes and general chats.
    """

    left_out_chat_count: int
    """
    How many chats, those for validation included, were too long to use.
    """

    step_count: int
    """
    The optimizer steps taken.
    """

    seconds_per_step: float
    """
    The training time per optimizer step.
    """

    peak_gpu_memory_gigabytes: float
    """
    The most graphics card memory PyTorch held at once.
    """

    training_losses: tuple[float, ...]
    """
    The logged training losses, in order.
    """

    validation_losses: tuple[float, ...]
    """
    The measured validation losses, in order, none without validation chats.
    """

    kept_step: int
    """
    The optimizer step whose adapter the run saved and exported.
    """


# %% fine-tuning
@dataclass(kw_only=True)
class PlanModelFineTuning:
    """
    One fine-tuning run from the dataset to the LoRA adapter, the summary and the GGUF
    file in the run directory.
    """

    configuration: FineTuningConfiguration
    """
    The settings of the run.
    """

    graphics_card: GraphicsCard
    """
    The card to train on.
    """

    def run(self) -> FineTuningSummary:
        """
        :return: The summary the run wrote.
        :raises RunDirectoryExists: If the run directory exists already.
        """
        configuration = self.configuration
        run_directory = configuration.run_directory
        if run_directory.exists():
            raise RunDirectoryExists(run_directory=run_directory)
        logging.getLogger(__name__).info("Training on %s.", self.graphics_card)
        run_directory.mkdir(parents=True)
        os.environ[EnvironmentVariable.TENSORBOARD_LOGGING_DIR] = str(
            run_directory / RunDirectoryEntry.TENSORBOARD
        )
        model, tokenizer = self.load_model()
        training_chats = self.tokenize_chats(
            path=configuration.chat_path, tokenizer=tokenizer
        )
        validation_chats = (
            None
            if configuration.validation_chat_path is None
            else self.tokenize_chats(
                path=configuration.validation_chat_path, tokenizer=tokenizer
            )
        )
        trainer = self.build_trainer(
            model=model,
            tokenizer=tokenizer,
            training_chats=training_chats,
            validation_chats=validation_chats,
        )
        started_at = time.monotonic()
        trainer.train()
        training_seconds = time.monotonic() - started_at
        model.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        tokenizer.save_pretrained(run_directory / RunDirectoryEntry.LORA_ADAPTER)
        summary = FineTuningSummary(
            configuration=configuration,
            graphics_card=self.graphics_card,
            chat_count=len(training_chats.chats),
            left_out_chat_count=training_chats.left_out_count
            + (0 if validation_chats is None else validation_chats.left_out_count),
            step_count=trainer.state.global_step,
            seconds_per_step=training_seconds / trainer.state.global_step,
            peak_gpu_memory_gigabytes=torch.cuda.max_memory_allocated() / 2**30,
            training_losses=tuple(
                entry[TrainerLogKey.TRAINING_LOSS]
                for entry in trainer.state.log_history
                if TrainerLogKey.TRAINING_LOSS in entry
            ),
            validation_losses=tuple(
                entry[TrainerLogKey.VALIDATION_LOSS]
                for entry in trainer.state.log_history
                if TrainerLogKey.VALIDATION_LOSS in entry
            ),
            kept_step=trainer.state.best_global_step or trainer.state.global_step,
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

    def load_model(self) -> tuple[PeftModel, PreTrainedTokenizerBase]:
        """
        :return: The base model in four bits with fresh LoRA matrices, and its
            tokenizer.
        """
        configuration = self.configuration
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=configuration.base_model_name,
            max_seq_length=configuration.maximum_sequence_length,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=configuration.lora_rank,
            lora_alpha=configuration.lora_alpha,
            lora_dropout=configuration.lora_dropout,
            target_modules=[module.value for module in LoraTargetModule],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=configuration.seed,
        )
        return model, tokenizer

    def build_trainer(
        self,
        *,
        model: PeftModel,
        tokenizer: PreTrainedTokenizerBase,
        training_chats: TokenizedChatSelection,
        validation_chats: TokenizedChatSelection | None,
    ) -> SFTTrainer:
        """
        :param model: The model to train.
        :param tokenizer: Its tokenizer.
        :param training_chats: The chats to learn.
        :param validation_chats: The chats to measure the validation loss on.
        :return: A trainer that learns only the masked tokens for a fixed number of
            steps and, given validation chats, ends with the adapter of their lowest
            loss.
        """
        configuration = self.configuration
        validation_interval = (
            IntervalStrategy.NO if validation_chats is None else IntervalStrategy.STEPS
        )
        return SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=self.build_dataset(selection=training_chats),
            eval_dataset=(
                None
                if validation_chats is None
                else self.build_dataset(selection=validation_chats)
            ),
            args=SFTConfig(
                output_dir=str(
                    configuration.run_directory / RunDirectoryEntry.CHECKPOINTS
                ),
                max_length=configuration.maximum_sequence_length,
                per_device_train_batch_size=configuration.training_batch_size,
                gradient_accumulation_steps=configuration.gradient_accumulation_steps,
                max_steps=configuration.maximum_step_count,
                learning_rate=configuration.learning_rate,
                lr_scheduler_type=SchedulerType.COSINE,
                warmup_steps=configuration.warmup_share,
                weight_decay=configuration.weight_decay,
                optim=configuration.optimizer.value,
                padding_free=self.graphics_card.padding_free_batching,
                eval_strategy=validation_interval,
                eval_steps=configuration.validation_interval_steps,
                per_device_eval_batch_size=configuration.training_batch_size,
                save_strategy=SaveStrategy(validation_interval.value),
                save_steps=configuration.validation_interval_steps,
                load_best_model_at_end=validation_chats is not None,
                metric_for_best_model=TrainerLogKey.VALIDATION_LOSS.value,
                greater_is_better=False,
                logging_steps=configuration.logging_interval_steps,
                report_to=[ExperimentTracker.TENSORBOARD.value],
                seed=configuration.seed,
                data_seed=configuration.seed,
            ),
        )

    def tokenize_chats(
        self, *, path: Path, tokenizer: PreTrainedTokenizerBase
    ) -> TokenizedChatSelection:
        """
        :param path: A file of chats.
        :param tokenizer: The tokenizer of the model.
        :return: The chats of the file that fit into the model.
        """
        return TokenizedChatSelection.from_chats(
            chats=TrainingChat.read_json_lines(path=path),
            tokenizer=tokenizer,
            maximum_token_count=self.configuration.maximum_sequence_length,
        )

    @staticmethod
    def build_dataset(*, selection: TokenizedChatSelection) -> Dataset:
        """
        :param selection: The chats of a dataset.
        :return: The dataset as the trainer reads it.
        """
        return Dataset.from_dict(
            {
                DatasetColumn.INPUT_IDS.value: [
                    chat.input_ids for chat in selection.chats
                ],
                DatasetColumn.ASSISTANT_MASKS.value: [
                    chat.assistant_mask for chat in selection.chats
                ],
            }
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    finished_summary = PlanModelFineTuning(
        configuration=FineTuningConfiguration.from_command_line(arguments=sys.argv[1:]),
        graphics_card=GraphicsCard.detect(),
    ).run()
    logging.getLogger(__name__).info(
        "Finished: %s", json.dumps(to_json(finished_summary), indent=2)
    )
