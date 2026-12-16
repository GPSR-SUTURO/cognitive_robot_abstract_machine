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
