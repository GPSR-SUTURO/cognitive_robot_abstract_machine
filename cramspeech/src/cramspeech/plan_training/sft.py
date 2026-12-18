"""
Fine-tunes a language model with QLoRA on oracle conversations and general chats,
learning only the assistant turns, and exports it as GGUF for
:class:`cramspeech.inference.plan_model.PlanModel`. It needs Unsloth in an environment
of its own, as ``cramspeech/README.md`` describes, and runs in the folder with the
chats::

    python -m cramspeech.plan_training.sft
"""

from __future__ import annotations

# Unsloth changes the other training libraries, so it has to be imported before them.
from unsloth import FastLanguageModel

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

from cramspeech.plan_training.training_chats import (
    TokenizedChatSelection,
    TrainingChat,
)
from cramspeech.plan_training.training_run import (
    PlanModelTraining,
    TrainingConfiguration,
    TrainingMetric,
)


# %% settings
@dataclass(frozen=True, kw_only=True)
class FineTuningConfiguration(TrainingConfiguration):
    """
    Fine-tune a plan model with QLoRA and export it as GGUF.
    """

    chat_path: Path = Path("chats.jsonl")
    """
    The file of chats to learn, as :class:`TrainingChatCommandLine` writes it.
    """

    validation_chat_path: Path = Path("validation_chats.jsonl")
    """
    Chats the model never learns, whose loss shows whether it learns the chats by heart.
    """

    run_directory: Path = Path("fine_tuning")
    """
    The directory the run writes to, which must not exist yet.
    """

    base_model_name: str = "unsloth/Qwen2.5-3B-Instruct"
    """
    The Hugging Face name of the model to fine-tune.
    """

    lora_rank: int = 16
    """
    The rank of the LoRA matrices, whose output is scaled by two.
    """

    lora_dropout: float = 0.05
    """
    The share of LoRA inputs dropped during training.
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

    learning_rate: float = 2e-4
    """
    The learning rate after warmup, decayed along a cosine to zero.
    """

    maximum_step_count: int = 1320
    """
    The most optimizer steps, about two passes over the chats of 4500 episodes.
    """

    validation_interval_steps: int = 100
    """
    The optimizer steps between two measurements of the validation loss.
    """

    early_stopping_patience: int = 3
    """
    How many validations in a row may bring no lower loss before the run stops.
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


# %% fine-tuning
@dataclass(kw_only=True)
class PlanModelFineTuning(PlanModelTraining[FineTuningConfiguration]):
    """
    Teaches the base model the assistant turns of the chats.
    """

    @property
    def metric(self) -> TrainingMetric:
        return TrainingMetric.LOSS

    def load_model(self) -> tuple[PeftModel, PreTrainedTokenizerBase]:
        configuration = self.configuration
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=configuration.base_model_name,
            max_seq_length=configuration.maximum_sequence_length,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=configuration.lora_rank,
            lora_alpha=2 * configuration.lora_rank,
            lora_dropout=configuration.lora_dropout,
            random_state=configuration.seed,
        )
        return model, tokenizer

    def build_trainer(
        self, *, model: PeftModel, tokenizer: PreTrainedTokenizerBase
    ) -> SFTTrainer:
        configuration = self.configuration
        return SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=self.build_dataset(
                path=configuration.chat_path, tokenizer=tokenizer
            ),
            eval_dataset=self.build_dataset(
                path=configuration.validation_chat_path, tokenizer=tokenizer
            ),
            args=SFTConfig(
                **self.build_trainer_settings(),
                max_length=configuration.maximum_sequence_length,
                per_device_train_batch_size=configuration.training_batch_size,
                per_device_eval_batch_size=configuration.training_batch_size,
                gradient_accumulation_steps=configuration.gradient_accumulation_steps,
                weight_decay=configuration.weight_decay,
                padding_free=self.graphics_card.padding_free_batching,
            ),
            callbacks=self.build_callbacks(),
        )

    def build_dataset(
        self, *, path: Path, tokenizer: PreTrainedTokenizerBase
    ) -> Dataset:
        """
        :param path: A file of chats.
        :param tokenizer: The tokenizer of the model.
        :return: The chats that fit into the model, as the trainer reads them.
        """
        chats = TokenizedChatSelection.from_chats(
            chats=TrainingChat.read_json_lines(path=path),
            tokenizer=tokenizer,
            maximum_token_count=self.configuration.maximum_sequence_length,
        ).chats
        return Dataset.from_dict(
            {
                DatasetColumn.INPUT_IDS.value: [chat.input_ids for chat in chats],
                DatasetColumn.ASSISTANT_MASKS.value: [
                    chat.assistant_mask for chat in chats
                ],
            }
        )


if __name__ == "__main__":
    PlanModelFineTuning.run_command_line()
