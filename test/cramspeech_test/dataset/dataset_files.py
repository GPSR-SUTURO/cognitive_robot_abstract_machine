"""
The data files of the cramspeech tests.
"""

from __future__ import annotations

# %% Imports
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration


# %% Piper voices
class DownloadedVoiceFile(PathEnumeration):
    """
    The files of a Piper voice as the voice repository serves them, its model left out
    since tests never run it.
    """

    MODEL = Path(__file__).parent / "voice.onnx"
    """
    The model of a voice that speaks at 22050 Hz, like the HSR's voice.
    """

    CONFIGURATION = Path(__file__).parent / "voice.onnx.json"
    """
    The configuration of :attr:`MODEL`.
    """


# %% ProcTHOR houses
class ProcthorHouseFile(PathEnumeration):
    """
    Handwritten houses in the format of the ProcTHOR archives, one house per line.
    """

    FURNISHED_HOUSE_AND_BOXES = Path(__file__).parent / "procthor_houses.jsonl"
    """
    A house with four rooms, and a bedroom with three boxes of which only the first one
    holds an object.
    """

    UNKNOWN_ROOM = Path(__file__).parent / "procthor_house_with_unknown_room.jsonl"
    """
    A house whose only room is an observatory.
    """


# %% Official commands
class OfficialCommandFile(PathEnumeration):
    """
    What the official RoboCup@Home command generator writes, kept so that tests check
    against it without the generator.
    """

    GPSR_TEMPLATE_PATHS = Path(__file__).parent / "official_gpsr_template_paths.json"
    """
    Every path of a GPSR template and its follow-ups at commit ``fa8b9ad``, as a list of
    lists of names.
    """
