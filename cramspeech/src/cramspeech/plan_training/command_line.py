"""
Settings that a command line fills, one flag per field.
"""

from __future__ import annotations

import argparse
from dataclasses import MISSING, dataclass, fields
from enum import Enum

from typing_extensions import Any, Self, Sequence, get_args, get_type_hints


# %% settings
@dataclass(frozen=True, kw_only=True)
class CommandLineSettings:
    """
    Settings whose fields a command line sets, with the default of a field for every
    flag not given.

    A field without a default is a required flag.
    """

    @classmethod
    def from_command_line(cls, *, arguments: Sequence[str]) -> Self:
        """
        :param arguments: The command line after the program name.
        :return: The settings the flags describe.
        """
        parser = argparse.ArgumentParser(description=cls.__doc__)
        field_types = get_type_hints(cls)
        for settings_field in fields(cls):
            is_required = settings_field.default is MISSING
            parser.add_argument(
                f"--{settings_field.name.replace('_', '-')}",
                dest=settings_field.name,
                required=is_required,
                default=argparse.SUPPRESS,
                help=None if is_required else f"default: {settings_field.default}",
                **cls.flag_settings(field_type=field_types[settings_field.name]),
            )
        return cls(**vars(parser.parse_args(arguments)))

    @staticmethod
    def flag_settings(*, field_type: Any) -> dict[str, Any]:
        """
        :param field_type: The type of a field, a flag, a number, a string, a path, an
            enumeration, or one of them or none.
        :return: The :meth:`argparse.ArgumentParser.add_argument` settings that read it.
        """
        if field_type is bool:
            return {"action": argparse.BooleanOptionalAction}
        value_types = [
            argument for argument in get_args(field_type) if argument is not type(None)
        ]
        value_type = value_types[0] if value_types else field_type
        if isinstance(value_type, type) and issubclass(value_type, Enum):
            return {"type": value_type, "choices": list(value_type)}
        return {"type": value_type}
