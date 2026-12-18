"""
Writes the general chats of fine-tuning with the unchanged base model: it asks everyday
questions and answers them, so that training keeps how it answers.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from cramspeech.inference.plan_model import PlanModel
from cramspeech.plan_training.command_line import CommandLineSettings
from cramspeech.plan_training.evaluation import GeneralQuestionSuite
from cramspeech.plan_training.training_chats import GeneralChat
from cramspeech.planning_core.conversation import (
    ChatMessage,
    ChatRole,
)


# %% writer
@dataclass(kw_only=True)
class GeneralChatWriter:
    """
    Lets a base model ask questions by sampling and answer them greedily.
    """

    plan_model: PlanModel
    """
    The unchanged base model.
    """

    excluded_questions: frozenset[str] = frozenset()
    """
    Questions, in lower case, that no chat may ask, such as those of an evaluation.
    """

    question_request: str = (
        "Ask one question that a person at home might ask a voice assistant, about "
        "general knowledge, science, history, language, cooking, health or everyday "
        "life. Write only the question."
    )
    """
    What the model is asked to write a question for.
    """

    question_temperature: float = 1.0
    """
    How far the sampling of a question strays from the likeliest token.
    """

    maximum_question_token_count: int = 64
    """
    The most tokens of one question.
    """

    maximum_attempts_per_chat: int = 4
    """
    How many questions are drawn per wanted chat before the writer gives up.
    """

    def write_chats(self, *, chat_count: int, seed: int) -> list[GeneralChat]:
        """
        :param chat_count: How many chats to write.
        :param seed: Makes the questions the same on every run.
        :return: At most that many chats with different questions that end in a
            question mark and are not excluded.
        """
        chats: list[GeneralChat] = []
        asked = set(self.excluded_questions)
        prompt = self.plan_model.formatter.render_chat_prompt(
            messages=[ChatMessage(role=ChatRole.USER, text=self.question_request)]
        )
        for attempt in range(chat_count * self.maximum_attempts_per_chat):
            if len(chats) == chat_count:
                break
            question = self.plan_model.complete_text(
                prompt=prompt,
                maximum_token_count=self.maximum_question_token_count,
                temperature=self.question_temperature,
                seed=seed + attempt,
            ).strip()
            if not question.endswith("?") or question.casefold() in asked:
                continue
            asked.add(question.casefold())
            chats.append(
                GeneralChat(
                    question=question,
                    answer=self.plan_model.answer_question(question=question).strip(),
                )
            )
        return chats


# %% command line
@dataclass(frozen=True, kw_only=True)
class GeneralChatCommandLine(CommandLineSettings):
    """
    Write general chats of the base model for fine-tuning.
    """

    model_path: Path
    """
    The GGUF file of the unchanged base model.
    """

    output_path: Path
    """
    The file the chats go into, one per line.
    """

    chat_count: int = 150
    """
    How many chats to write.
    """

    seed: int = 0
    """
    Makes the questions the same on every run.
    """

    maximum_answer_token_count: int = 1024
    """
    The most tokens of one answer.
    """

    @classmethod
    def run(cls) -> None:
        """
        Read the settings from the command line and write the chats, leaving out the
        questions of :class:`GeneralQuestionSuite`.
        """
        logging.basicConfig(level=logging.INFO)
        settings = cls.from_command_line(arguments=sys.argv[1:])
        chats = GeneralChatWriter(
            plan_model=PlanModel(
                model_path=settings.model_path,
                maximum_answer_token_count=settings.maximum_answer_token_count,
            ),
            excluded_questions=frozenset(
                question.question.casefold()
                for question in GeneralQuestionSuite.from_resource().questions
            ),
        ).write_chats(chat_count=settings.chat_count, seed=settings.seed)
        GeneralChat.write_json_lines(path=settings.output_path, records=chats)
        logging.getLogger(__name__).info(
            "Wrote %s chats into %s.", len(chats), settings.output_path
        )
