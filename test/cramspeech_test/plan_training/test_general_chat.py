"""
The general chats the base model writes for fine-tuning.
"""

from __future__ import annotations

from pathlib import Path

from cramspeech.inference.plan_model import PlanModel
from cramspeech.plan_training.general_chat import GeneralChatWriter
from cramspeech.plan_training.training_chats import GeneralChat

from ..dataset.language_model_stand_ins import LanguageModelWritingTurns


# %% writing
def test_writer_skips_repeated_excluded_and_unasked_questions() -> None:
    """
    A question asked before, an excluded question and text without a question mark give
    no chat, and every kept question is answered.
    """
    plan_model = PlanModel(model_path=Path("base.gguf"))
    plan_model.language_model = LanguageModelWritingTurns(
        turns=[
            "Why is the sky blue?",
            "Because of Rayleigh scattering.",
            "Why is the sky blue?",
            "What is the capital of France?",
            "Tell me a joke.",
            "What is a kettle?",
            "A pot that boils water.",
        ]
    )
    writer = GeneralChatWriter(
        plan_model=plan_model,
        excluded_questions=frozenset({"what is the capital of france?"}),
    )

    chats = writer.write_chats(chat_count=2, seed=0)

    assert chats == [
        GeneralChat(
            question="Why is the sky blue?", answer="Because of Rayleigh scattering."
        ),
        GeneralChat(question="What is a kettle?", answer="A pot that boils water."),
    ]
