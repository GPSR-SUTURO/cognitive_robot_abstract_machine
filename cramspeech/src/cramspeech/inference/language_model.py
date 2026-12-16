"""
Running a language model in GGUF format with llama.cpp, its output held to a format by a
grammar where one is given.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from llama_cpp import Llama, LlamaGrammar, llama_supports_gpu_offload

from cramspeech.planning_core.conversation import ChatMarkup


# %% Completions
class CompletionKey(StrEnum):
    """
    The keys of a completion as llama.cpp returns it.
    """

    CHOICES = "choices"
    """
    The generated alternatives, of which a model here asks for one.
    """

    TEXT = "text"
    """
    What the model wrote, without the prompt.
    """


# %% Compute device
class ComputeDevice(IntEnum):
    """
    Where the language model runs, as the number of its layers llama.cpp moves to the
    graphics card.
    """

    GPU = -1
    """
    Every layer on the graphics card, or on the CPU where llama.cpp was built without
    graphics card support.
    """

    CPU = 0
    """
    Every layer on the CPU.
    """


# %% Local language model
@dataclass(kw_only=True)
class LocalLanguageModel:
    """
    A language model in GGUF format that runs on this computer.
    """

    model_path: Path
    """
    The GGUF file of the model.
    """

    device: ComputeDevice = ComputeDevice.GPU
    """
    Where the model runs.
    """

    context_token_count: int = 2048
    """
    The most tokens the prompt and the output may hold together.
    """

    @classproperty
    def greedy_temperature(cls) -> float:
        """
        :return: The sampling temperature that always takes the likeliest token, so a
            prompt always gives the same answer.
        """
        return 0.0

    @classproperty
    def no_repetition_penalty(cls) -> float:
        """
        :return: The repetition penalty that leaves the token scores unchanged, since an
            answer repeats the words of the prompt on purpose.
        """
        return 1.0

    @cached_property
    def language_model(self) -> Llama:
        """
        :return: The loaded model, with a warning in the log if it runs on the CPU
            although :attr:`device` is the graphics card.
        """
        if self.device is ComputeDevice.GPU and not llama_supports_gpu_offload():
            logging.getLogger(__name__).warning(
                "llama-cpp-python was installed without graphics card support, so the "
                "model runs on the CPU. The README of cramspeech says how to rebuild it."
            )
        return Llama(
            model_path=str(self.model_path),
            n_gpu_layers=self.device,
            n_ctx=self.context_token_count,
            verbose=False,
        )

    def complete_text(
        self,
        *,
        prompt: str,
        maximum_token_count: int,
        temperature: float,
        grammar: LlamaGrammar | None = None,
        seed: int | None = None,
    ) -> str:
        """
        :param prompt: The chat so far, ending where the next assistant message begins.
        :param maximum_token_count: The most tokens the model writes.
        :param temperature: How far the sampling strays from the likeliest token.
        :param grammar: What the model may write, or none to let it write anything.
        :param seed: Makes sampling the same on every run, or none for a random seed.
        :return: What the model writes until the message ends.
        """
        completion = self.language_model.create_completion(
            prompt=prompt,
            max_tokens=maximum_token_count,
            temperature=temperature,
            repeat_penalty=self.no_repetition_penalty,
            grammar=grammar,
            stop=[ChatMarkup.MESSAGE_END],
            seed=seed,
        )
        [choice] = completion[CompletionKey.CHOICES]
        return choice[CompletionKey.TEXT]
