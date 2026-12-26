"""
Tests for answering a GPSR query for a kind of object, such as ``milk``.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from unittest.mock import MagicMock

import numpy
import pytest
import torch
from py_trees.blackboard import Blackboard
from py_trees.common import Status
from robokudo.annotators import open_vocabulary_object_detection_annotator
from robokudo.annotators.open_vocabulary_object_detection_annotator import (
    DetectionResultField,
    OpenVocabularyObjectDetectionAnnotator,
    Owlv2ForObjectDetection,
    Owlv2Processor,
)
from robokudo.cas import CASViews
from robokudo.descriptors.analysis_engines.gpsr.gpsr_implementation import (
    AnalysisEngine,
)
from robokudo.descriptors.analysis_engines.object_detection import (
    AnalysisEngine as ObjectDetectionEngine,
)
from robokudo.identifier import BBIdentifier
from robokudo.pipeline import Pipeline
from robokudo.types.cv import ColorToDepthRatio
from typing_extensions import TYPE_CHECKING

from .._perception_world import wait_until
from ._gpsr_routing import gpsr_query, scheduler_of
from ._gpsr_scene import GpsrScene

if TYPE_CHECKING:
    from rclpy.node import Node
    from robokudo.annotators.outputs import AnnotatorOutputPerPipelineMap
    from robokudo.tree_components.query_based_task_scheduler import QueryBasedScheduler
    from robokudo_msgs.msg import ObjectDesignator
    from semantic_digital_twin.world import World


# %% asking the GPSR tree about one camera image
@dataclass(kw_only=True)
class ObjectInFrontOfAWall:
    """
    A GPSR tree whose camera sees a wall and an object in front of its middle.

    The detection and segmentation models are stand-ins.
    """

    scheduler: QueryBasedScheduler
    """
    The scheduler of the GPSR tree.
    """

    world: World
    """
    The world the camera is posed in.
    """

    object_distance: float = 1.0
    """
    How far the object is from the camera, half as far as the wall, in meters.
    """

    def ask(self, *, kind: str, found_words: list[str]) -> list[ObjectDesignator]:
        """
        :param kind: The kind of object to ask for.
        :param found_words: The words the detector finds the object by, empty if it does
            not find it.
        :return: The objects the tree answers with.
        """
        scene = GpsrScene(query=gpsr_query(kind), world_body=self.world.root)
        search = self.scheduler.tasks[self.scheduler.filter_function(scene.query)]
        search.parent = None
        pipeline = Pipeline("ObjectInFrontOfAWall", children=[search])
        pipeline.world = self.world
        pipeline.setup()

        image = scene.color_image()
        height, width = image.shape[:2]
        box = [width // 4, height // 4, 3 * width // 4, 3 * height // 4]
        mask = numpy.zeros((height, width), dtype=numpy.uint8)
        mask[box[1] : box[3], box[0] : box[2]] = 1
        distance_in_millimeters = numpy.uint16(self.object_distance * 1000)
        cas = pipeline.get_cas()
        cas.set(view_name=CASViews.QUERY, value=scene.query)
        cas.set(view_name=CASViews.COLOR_IMAGE, value=image)
        cas.set(
            view_name=CASViews.DEPTH_IMAGE,
            value=(2 - mask.astype(numpy.uint16)) * distance_in_millimeters,
        )
        cas.set(view_name=CASViews.CLOUD, value=None)
        cas.color_to_depth_ratio = ColorToDepthRatio(horizontal=1.0, vertical=1.0)
        cas.camera_observation = scene.camera_observation()

        [detector] = [
            behaviour
            for behaviour in search.iterate()
            if isinstance(behaviour, OpenVocabularyObjectDetectionAnnotator)
        ]
        searched_words = ObjectDetectionEngine.describe_kind(kind=kind)
        detector.processor.post_process_grounded_object_detection.return_value = [
            {
                DetectionResultField.BOXES: torch.Tensor([box for _ in found_words]),
                DetectionResultField.SCORES: torch.Tensor([0.6 for _ in found_words]),
                DetectionResultField.LABELS: torch.tensor(
                    [searched_words.index(words) for words in found_words]
                ),
            }
        ]
        [segmentation] = detector.segment_anything_model.predict.return_value = [
            MagicMock()
        ]
        segmentation.masks.data.cpu.return_value.numpy.return_value = mask[None]

        assert wait_until(
            lambda: pipeline.tick_once() or pipeline.status != Status.RUNNING
        )
        assert pipeline.status == Status.SUCCESS
        return Blackboard().get(BBIdentifier.QUERY_ANSWER).res


@pytest.fixture
def object_in_front_of_a_wall(
    node: Node,
    placeholder_subtrees: None,
    annotator_output_buffer: AnnotatorOutputPerPipelineMap,
    perception_world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> ObjectInFrontOfAWall:
    """
    :return: The GPSR tree in which only the search for a kind of object is real.
    """
    monkeypatch.setattr(Owlv2Processor, "from_pretrained", MagicMock())
    monkeypatch.setattr(Owlv2ForObjectDetection, "from_pretrained", MagicMock())
    monkeypatch.setattr(
        open_vocabulary_object_detection_annotator, "SegmentAnythingModel", MagicMock()
    )
    return ObjectInFrontOfAWall(
        scheduler=scheduler_of(AnalysisEngine().implementation()),
        world=perception_world,
    )


# %% the answer
@pytest.mark.parametrize(
    "kind, found_words",
    [
        ("milk", "milk carton"),
        ("saltcontainer", "salt container"),
        ("toothpaste", "toothpaste box"),
    ],
)
def test_a_found_object_is_answered_as_the_queried_kind_at_its_place(
    object_in_front_of_a_wall: ObjectInFrontOfAWall, kind: str, found_words: str
) -> None:
    """
    The wall behind the object does not shift the answered place.
    """
    [found] = object_in_front_of_a_wall.ask(kind=kind, found_words=[found_words])

    position = found.pose[0].pose.position
    assert found.type == kind
    numpy.testing.assert_allclose(
        [position.x, position.y, position.z],
        [0.0, 0.0, object_in_front_of_a_wall.object_distance],
        atol=0.01,
    )


def test_an_object_that_is_not_found_gives_an_empty_answer(
    object_in_front_of_a_wall: ObjectInFrontOfAWall,
) -> None:
    """
    The query is answered rather than aborted.
    """
    assert object_in_front_of_a_wall.ask(kind="milk", found_words=[]) == []


def test_each_query_is_answered_for_its_own_kind(
    object_in_front_of_a_wall: ObjectInFrontOfAWall,
) -> None:
    """
    Nothing of an earlier query is left when the next one is asked.
    """
    kinds = ["milk", "cola", "milk"]

    answers = [
        object_in_front_of_a_wall.ask(kind=kind, found_words=[f"{kind} bottle"])
        for kind in kinds
    ]

    assert [[found.type for found in answer] for answer in answers] == [
        [kind] for kind in kinds
    ]
