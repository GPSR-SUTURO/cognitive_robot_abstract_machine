"""
The order in which the training modules import Unsloth, read from their source, since
the workspace has no Unsloth.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from cramspeech import plan_training


@pytest.mark.parametrize("module_name", ["sft", "rl"])
def test_unsloth_is_imported_before_the_libraries_it_changes(module_name: str) -> None:
    """
    Unsloth replaces parts of the other training libraries when it is imported.

    A trainer imported before it picks a number format that some graphics cards lack.
    """
    source_path = Path(plan_training.__file__).parent / f"{module_name}.py"
    imported_packages = [
        node.module.split(".")[0]
        for node in ast.parse(source_path.read_text()).body
        if isinstance(node, ast.ImportFrom)
    ]

    changed_libraries = {"peft", "transformers", "trl"}
    first_changed_library = min(
        imported_packages.index(library) for library in changed_libraries
    )

    assert imported_packages.index("unsloth") < first_changed_library
