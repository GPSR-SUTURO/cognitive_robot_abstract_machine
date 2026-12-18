"""
The graphics card a training run finds through PyTorch, and what depends on its maker.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip(
    "torch", reason="needs PyTorch, which only training installs"
)

from cramspeech.plan_training.exceptions import NoGraphicsCard  # noqa: E402
from cramspeech.plan_training.graphics_card import (  # noqa: E402
    GraphicsCard,
    GraphicsCardVendor,
)


# %% detection
@pytest.mark.parametrize(
    ("hip_version", "cuda_version", "expected_card", "expected_padding_free"),
    [
        pytest.param(
            None,
            "13.0",
            GraphicsCard(
                vendor=GraphicsCardVendor.NVIDIA,
                model_name="NVIDIA GeForce RTX 4070",
                memory_gigabytes=12.0,
            ),
            None,
            id="nvidia",
        ),
        pytest.param(
            "7.2.53211",
            None,
            GraphicsCard(
                vendor=GraphicsCardVendor.AMD,
                model_name="AMD Radeon RX 6950 XT",
                memory_gigabytes=16.0,
            ),
            False,
            id="amd",
        ),
    ],
)
def test_card_is_detected_with_the_batching_it_supports(
    monkeypatch: pytest.MonkeyPatch,
    hip_version: str | None,
    cuda_version: str | None,
    expected_card: GraphicsCard,
    expected_padding_free: bool | None,
) -> None:
    """
    PyTorch is built for one maker, which tells the maker of the card.

    Only an AMD card switches padding-free batches off.
    """
    monkeypatch.setattr(torch.version, "hip", hip_version, raising=False)
    monkeypatch.setattr(torch.version, "cuda", cuda_version)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            name=expected_card.model_name,
            total_memory=int(expected_card.memory_gigabytes * 2**30),
        ),
    )

    card = GraphicsCard.detect()

    assert card == expected_card
    assert card.padding_free_batching is expected_padding_free


def test_computer_without_a_usable_card_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A run ends before it starts where PyTorch reaches no graphics card.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(NoGraphicsCard):
        GraphicsCard.detect()
