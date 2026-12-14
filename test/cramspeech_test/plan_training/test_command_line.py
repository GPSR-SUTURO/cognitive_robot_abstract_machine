"""
Settings read from a command line.
"""

from __future__ import annotations

from pathlib import Path

from cramspeech.plan_dataset.dataset import (
    DatasetSplit,
)
from cramspeech.plan_training.evaluation import EvaluationCommandLine
from cramspeech.planning_core.world import (
    WorldResponseFormat,
)


# %% flags
def test_flags_set_their_fields_and_the_others_keep_their_defaults() -> None:
    """
    A path, an enumeration given by its value and the defaults of the flags not given.
    """
    settings = EvaluationCommandLine.from_command_line(
        arguments=[
            "--dataset-directory",
            "data",
            "--model-path",
            "model.gguf",
            "--output-path",
            "result.json",
            "--response-format",
            WorldResponseFormat.JSON.value,
        ]
    )

    assert settings == EvaluationCommandLine(
        dataset_directory=Path("data"),
        model_path=Path("model.gguf"),
        output_path=Path("result.json"),
        split=DatasetSplit.BENCHMARK,
        response_format=WorldResponseFormat.JSON,
    )
