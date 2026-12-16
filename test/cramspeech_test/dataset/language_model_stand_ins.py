"""
Stand-ins for the language models of the plan and introduction models, so tests run
without a model file.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

from cramspeech.inference.language_model import CompletionKey
from typing_extensions import Any


# %% Language model
@dataclass(kw_only=True)
class LanguageModelWritingTurns:
    """
    Takes the place of :class:`llama_cpp.Llama`: writes the given turns one per prompt.
    """

    turns: list[str]
    """
    What the model writes, in order.
    """

    prompts: list[str] = field(default_factory=list)
    """
    The prompt of each :meth:`create_completion` call, in call order.
    """

    temperatures: list[float] = field(default_factory=list)
    """
    The sampling temperature of each :meth:`create_completion` call, in call order.
    """

    def create_completion(
        self, *, prompt: str, temperature: float, **settings: Any
    ) -> dict[str, Any]:
        """
        :return: The next turn as the one choice of a completion, in the shape
            llama.cpp returns it.
        """
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        return {CompletionKey.CHOICES: [{CompletionKey.TEXT: self.turns.pop(0)}]}
