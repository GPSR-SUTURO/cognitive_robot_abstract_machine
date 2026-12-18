"""
The graphics card a training run uses, and the settings that depend on its maker. To
see which card a run would use::

    python -m cramspeech.plan_training.graphics_card
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum

import torch
from typing_extensions import Self

from cramspeech.plan_training.exceptions import NoGraphicsCard


class GraphicsCardVendor(StrEnum):
    """
    The makers of graphics cards PyTorch trains on.
    """

    NVIDIA = "nvidia"
    """
    Cards PyTorch reaches through CUDA.
    """

    AMD = "amd"
    """
    Cards PyTorch reaches through ROCm.
    """


@dataclass(frozen=True, kw_only=True)
class GraphicsCard:
    """
    The graphics card PyTorch trains on.
    """

    vendor: GraphicsCardVendor
    """
    Who makes the card.
    """

    model_name: str
    """
    What the maker calls the card.
    """

    memory_gigabytes: float
    """
    The memory of the card.
    """

    @classmethod
    def detect(cls) -> Self:
        """
        :return: The first card PyTorch reaches.
        :raises NoGraphicsCard: If PyTorch reaches none.
        """
        if not torch.cuda.is_available():
            raise NoGraphicsCard(pytorch_version=torch.__version__)
        properties = torch.cuda.get_device_properties(0)
        return cls(
            vendor=(
                GraphicsCardVendor.NVIDIA
                if torch.version.hip is None
                else GraphicsCardVendor.AMD
            ),
            model_name=properties.name,
            memory_gigabytes=properties.total_memory / 2**30,
        )

    @property
    def padding_free_batching(self) -> bool | None:
        """
        Whether the trainer joins the chats of a batch instead of padding them, or none
        to let Unsloth choose what is fastest.

        .. warning:: Joined chats crash the backward pass of Qwen2.5 on ROCm.
        """
        return False if self.vendor is GraphicsCardVendor.AMD else None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info("Training would run on %s.", GraphicsCard.detect())
