"""
The HSR carries out the instructions of an operator in a kitchen.
"""

from __future__ import annotations

# %% import
import logging
from argparse import ArgumentParser, BooleanOptionalAction
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import coraplex
import numpy
from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.locations.locations import NavigableLocation, ReachabilityLocation
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.searching import (
    SearchRoomAction,
    SearchSurfaceAction,
)
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.plan_transformations import (
    GetReadyToDriveToPickUp,
    LiftHandAboveSupportBeforePickUp,
)
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.node import StatechartNode, SucceedsOnObservingTrue
from cramph.statechart import Statechart
from cramph.threaded_nodes import ThreadedNode
from cramspeech.inference.plan_model import PlanModel
from cramspeech.inference.world_reader import ReadWorld, WorldGraphReader
from cramspeech.piper import Speaker
from cramspeech.planning_core.conversation import InstructionPlanner
from cramspeech.planning_core.exceptions import PlanLanguageError
from cramspeech.planning_core.plan_language import (
    CommandPlan,
    CountObjectsStep,
    FindObjectStep,
    GiveStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.planning_core.world import (
    HouseholdItemNode,
    ObjectNode,
    PlaceNode,
    WorldSnapshot,
)
from cramspeech.speech_recognizer import SpeechRecognizer
from huggingface_hub import hf_hub_download
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.verbalization.morphology import singular
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point2,
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.reasoning.queries import (
    sort_annotations_by_volume,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasCounterTop,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Cup,
    Floor,
    Human,
    Milk,
    Room,
    Spoon,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Callable, Iterator

logger = logging.getLogger(__name__)


# %% files
class ModelFile(PathEnumeration):
    """
    The meshes of the objects and the model of the operator.
    """

    OBJECTS = Path(coraplex.__file__).parents[2] / "resources" / "objects"
    """
    The directory of the models.
    """

    BOWL = OBJECTS / "bowl.stl"
    """
    A bowl.
    """

    CEREAL = OBJECTS / "cereal_box.glb"
    """
    A box of corn flakes.
    """

    CUP = OBJECTS / "jeroen_cup.stl"
    """
    A cup.
    """

    MILK = OBJECTS / "milk_carton.glb"
    """
    A milk carton.
    """

    SPOON = OBJECTS / "spoon.stl"
    """
    A spoon.
    """

    HUMAN = OBJECTS / "human" / "human.urdf"
    """
    The rigid human, whose meshes lie beside it.
    """

    def object_specification(
        self, *, annotation_type: type[SemanticAnnotation]
    ) -> SemanticAnnotationWithRootSpecification:
        """
        :return: The specification of a loose object of the kind with this mesh, named
            after the member.
        """
        name = self._name_.lower()
        return annotation_type.get_annotation_specification(
            name=name,
            root_specification=BodySpecification.mesh(
                name,
                str(self),
                connection_specification=Connection6DoFSpecification(),
            ),
        )


# %% surfaces
def find_supporting_surface(*, location: HasRootBody) -> HasSupportingSurface | None:
    """
    :param location: A piece of furniture.
    :return: Its counter top if it has one, else the furniture itself, None if nothing
        can stand on it.
    """
    if isinstance(location, HasCounterTop) and location.counter_top is not None:
        return location.counter_top
    if isinstance(location, HasSupportingSurface):
        return location
    return None


# %% scenes
@dataclass(kw_only=True)
class GpsrScene:
    """
    A home with objects, and an operator who gives the robot instructions in it.
    """

    world_source: WorldSource
    """
    The rooms of the home, with the furniture they come with.
    """

    robot_start: HomogeneousTransformationMatrix
    """
    Where the robot starts, away from the operator.
    """

    operator_pose: HomogeneousTransformationMatrix
    """
    Where the operator stands, with the x axis pointing where they look.
    """

    objects: dict[str, SemanticAnnotationWithRootSpecification]
    """
    The specification of the object that stands on each piece of furniture.
    """

    def populate(self, *, world: World) -> None:
        """
        Stand each object in the middle of its surface and add the operator.
        """
        for surface_name, specification in self.objects.items():
            placed = specification.spawn(world)
            surface_box, object_box = [
                body.collision.as_bounding_box_collection_in_frame(frame).bounding_box()
                for body, frame in (
                    (world.get_body_by_name(surface_name), world.root),
                    (placed.root, placed.root),
                )
            ]
            placed.root.parent_connection.origin = (
                HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=surface_box.center.x,
                    y=surface_box.center.y,
                    z=surface_box.max_z - object_box.min_z,
                    reference_frame=world.root,
                )
            )
        operator_world = URDFParser.from_file(
            str(ModelFile.HUMAN),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(ModelFile.HUMAN.parent)]
            ),
        ).create_world()
        operator_root = operator_world.root
        world.merge_world(
            operator_world,
            root_connection=FixedConnection(
                parent=world.root,
                child=operator_root,
                parent_T_connection_expression=self.operator_pose,
            ),
        )
        with world.modify_world():
            world.add_semantic_annotation(Human(root=operator_root))


class SceneName(StrEnum):
    """
    The scenes the demonstration can run in, as the command line names them.
    """

    KITCHEN = "kitchen"
    """
    The kitchen environment with milk, a spoon, a bowl, a cup and cereal.
    """

    REARRANGED_KITCHEN = "rearranged-kitchen"
    """
    The kitchen environment with the objects on other furniture.
    """

    def create_scene(self) -> GpsrScene:
        """:return: A new scene of this name."""
        match self:
            case SceneName.KITCHEN:
                return GpsrScene(
                    world_source=KitchenEnvironment(),
                    robot_start=HomogeneousTransformationMatrix.from_xyz_rpy(),
                    operator_pose=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=4.63, y=-1.135, yaw=numpy.pi
                    ),
                    objects={
                        "counter_top": ModelFile.MILK.object_specification(
                            annotation_type=Milk
                        ),
                        "sideboard": ModelFile.SPOON.object_specification(
                            annotation_type=Spoon
                        ),
                        "coffee_table": ModelFile.BOWL.object_specification(
                            annotation_type=Bowl
                        ),
                        "cooking_table": ModelFile.CUP.object_specification(
                            annotation_type=Cup
                        ),
                        "dining_table": ModelFile.CEREAL.object_specification(
                            annotation_type=Cereal
                        ),
                    },
                )
            case SceneName.REARRANGED_KITCHEN:
                return GpsrScene(
                    world_source=KitchenEnvironment(),
                    robot_start=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=1.6, y=-0.9
                    ),
                    operator_pose=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=1.6, y=3.1, yaw=-numpy.pi / 2
                    ),
                    objects={
                        "dining_table": ModelFile.CEREAL.object_specification(
                            annotation_type=Cereal
                        ),
                        "coffee_table": ModelFile.BOWL.object_specification(
                            annotation_type=Bowl
                        ),
                        "desk": ModelFile.MILK.object_specification(
                            annotation_type=Milk
                        ),
                    },
                )


# %% speech
def create_sentence(*, text: SayToken | str, result: str | None) -> str:
    """
    :param text: The text of a say step.
    :param result: What the last search or count found out, None if there was none.
    :return: The sentence the robot speaks.
    """
    now = datetime.now()
    tomorrow = now + timedelta(days=1)
    sentences = {
        SayToken.RESULT: (
            "I have no result to report."
            if result is None
            else f"The answer is: {result}."
        ),
        SayToken.GREETING: "Hello, I am Toya.",
        SayToken.TIME: f"It is {now:%H:%M}.",
        SayToken.TODAY: f"Today is {now:%A, %B} {now.day}.",
        SayToken.TOMORROW: f"Tomorrow is {tomorrow:%A, %B} {tomorrow.day}.",
        SayToken.ABOUT_MYSELF: (
            "I am Toya, the household robot of team SUTURO from the University "
            "of Bremen."
        ),
        SayToken.TEAM_NAME: "My team is called SUTURO.",
        SayToken.TEAM_COUNTRY: "My team is from Germany.",
        SayToken.TEAM_AFFILIATION: "My team is from the University of Bremen.",
        SayToken.WEEKDAY: f"Today is {now:%A}.",
        SayToken.DAY_OF_MONTH: f"Today is day {now.day} of the month.",
        SayToken.NOT_FOUND: "I am sorry, I could not find that.",
        SayToken.CANNOT_DO: "I am sorry, I cannot do that.",
    }
    return sentences.get(text, text)


@dataclass(eq=False, repr=False, kw_only=True)
class Say(SucceedsOnObservingTrue, ThreadedNode):
    """
    Says a sentence once, in the log and out loud if there is a speaker.
    """

    text: str
    """
    The sentence.
    """

    speaker: Speaker | None = None
    """
    Speaks the sentence, None to only log it.
    """

    def run(self) -> None:
        logger.info("Robot: %s", self.text)
        if self.speaker is not None:
            self.speaker.say(text=self.text)

    def on_tick(self) -> ObservationStateValue:
        """
        Wait for the sentence to be spoken.

        :raises BaseException: What speaking raised.
        """
        self.wait_until_finished()
        if self._error is not None:
            raise self._error
        return ObservationStateValue.TRUE


# %% names
@dataclass(kw_only=True)
class NamedWorld:
    """
    What the names in a plan stand for.
    """

    reader: WorldGraphReader
    """
    Reads the world.
    """

    read_world: ReadWorld
    """
    The rooms, furniture and objects that were read.
    """

    furniture_by_identifier: dict[str, HasRootBody]
    """
    The furniture each name stands for.
    """

    snapshot: WorldSnapshot
    """
    The world as the plan model sees it.
    """

    @classmethod
    def from_world(cls, *, world: World, world_identifier: str) -> NamedWorld:
        """
        Furniture is named after its body, such as ``coffee_table_1``, since the plan
        model gets lost when people say coffee table and the world says ``table_1``.

        :param world: The world plans are written for.
        :param world_identifier: The name of the world.
        :return: What the names in those plans stand for.
        """
        reader = WorldGraphReader(world=world)
        read_world = reader.read_world()
        snapshot = reader.read_snapshot(world_identifier=world_identifier)
        names = {
            place.identifier: furniture.root.name.name
            for furniture, place in read_world.furniture_places.items()
        }
        identifiers = {identifier: f"{name}_1" for identifier, name in names.items()}
        graph = snapshot.world_graph
        places = tuple(
            replace(
                place,
                identifier=identifiers[place.identifier],
                label=names[place.identifier].replace("_", " "),
                category_labels=(place.label, *place.category_labels),
            )
            if place.identifier in names
            else place
            for place in graph.places
        )
        objects = tuple(
            replace(
                item,
                place_identifier=identifiers.get(
                    item.place_identifier, item.place_identifier
                ),
            )
            for item in graph.objects
        )
        return cls(
            reader=reader,
            read_world=read_world,
            furniture_by_identifier={
                identifiers[place.identifier]: furniture
                for furniture, place in read_world.furniture_places.items()
            },
            snapshot=replace(
                snapshot,
                world_graph=replace(graph, places=places, objects=objects),
                open_containers=frozenset(
                    identifiers[container] for container in snapshot.open_containers
                ),
            ),
        )

    @cached_property
    def locations_by_identifier(self) -> dict[str, Room | HasRootBody]:
        """
        The room or the piece of furniture each identifier in a plan stands for.

        The identifier of a floor stands for its room.
        """
        rooms = {
            identifier: room
            for room, floor in self.read_world.floors.items()
            for identifier in (floor.room_identifier, floor.identifier)
        }
        return rooms | self.furniture_by_identifier

    @cached_property
    def item_nodes(self) -> dict[IsGraspable, HouseholdItemNode]:
        """
        The node of each object, which is a held node while the robot holds it.
        """
        items = self.reader.objects
        held = [item for item in items if self.reader.is_held(item=item)]
        standing = [item for item in items if item not in held]
        graph = self.snapshot.world_graph
        return dict(zip(standing, graph.objects)) | dict(zip(held, graph.held_objects))

    @property
    def vocabulary(self) -> list[str]:
        """
        Words for objects, furniture and rooms, the objects first.
        """
        graph = self.snapshot.world_graph
        words = (
            *(item.label for item in graph.objects),
            *(place.label for place in graph.places),
            *(room.kind for room in graph.rooms),
        )
        return list(dict.fromkeys(words))

    def find_room_identifier(self, *, item: HasRootBody) -> str:
        """:return: The identifier of the room the item is in."""
        return self.read_world.floors[self.reader.find_room(item=item)].room_identifier

    def get_floor(self, *, identifier: str) -> Floor:
        """:return: The floor of the room the identifier names or the place lies in."""
        place = self.snapshot.world_graph.places_by_identifier.get(identifier)
        room_identifier = identifier if place is None else place.room_identifier
        return self.locations_by_identifier[room_identifier].floor

    def find_places(self, *, identifier: str) -> list[PlaceNode]:
        """:return: The place, or every place in the room."""
        location = self.locations_by_identifier[identifier]
        graph = self.snapshot.world_graph
        if not isinstance(location, Room):
            return [graph.places_by_identifier[identifier]]
        room_identifier = self.read_world.floors[location].room_identifier
        return [
            place for place in graph.places if place.room_identifier == room_identifier
        ]

    def find_objects(
        self,
        *,
        words: str,
        location_identifier: str,
        superlative: ObjectSuperlative | None = None,
    ) -> list[IsGraspable]:
        """:return: The objects there that go by the words."""
        place_identifiers = {
            place.identifier
            for place in self.find_places(identifier=location_identifier)
        }
        matches = [
            item
            for item, node in self.item_nodes.items()
            if isinstance(node, ObjectNode)
            and node.place_identifier in place_identifiers
            and singular(words.casefold()) in node.names
        ]
        if superlative is None:
            return matches
        if superlative is ObjectSuperlative.THINNEST:
            return sorted(
                matches, key=lambda item: item.root.combined_mesh.extents.min()
            )
        return list(
            sort_annotations_by_volume(
                annotations=matches,
                order=superlative
                in (ObjectSuperlative.SMALLEST, ObjectSuperlative.LIGHTEST),
            ).evaluate()
        )


# %% mapping
@dataclass(kw_only=True)
class StepMapper:
    """
    Turns plan steps into actions.

    .. warning:: Map a step only after the one before it was carried out.
    """

    named_world: NamedWorld
    """
    What the names in the plans stand for.
    """

    robot: AbstractRobot
    """
    The robot that carries out the plans.
    """

    operator: Human
    """
    The person who gives the instructions.
    """

    location_identifier: str
    """
    The room or place the robot is at.
    """

    speaker: Speaker | None = None
    """
    Speaks what the robot says, None to only log it.
    """

    operator_distance: float = 1.1
    """
    How far in front of the operator the robot stands, in meters.
    """

    driving_clearance: float = 0.1
    """
    How far the base keeps from obstacles beyond its radius while it drives, in meters.
    """

    standing_clearance: float = 0.15
    """
    How far the base keeps from obstacles where it stops, more than it keeps driving.
    """

    reaching_clearance: float = 0.1
    """
    How far the base keeps from obstacles where the arm reaches for furniture.
    """

    hand_over_distance: float = 0.45
    """
    How far in front of the operator the robot lets go of what it gives, in meters.
    """

    hand_over_height: float = 0.9
    """
    How high above the floor the robot lets go of what it gives, in meters.
    """

    found_object: IsGraspable | None = None
    """
    The object the last search found.
    """

    result: str | None = None
    """
    What the last comparing search or count found out.
    """

    @property
    def action_creators(
        self,
    ) -> dict[
        type[PlanStep], Callable[[PlanStep, StatechartContext], list[StatechartNode]]
    ]:
        """
        Creates the actions of each kind of step the robot can carry out.
        """
        return {
            NavigateToLocationStep: self.create_drive_to_location,
            NavigateToPersonStep: self.create_drive_to_operator,
            FindObjectStep: self.create_search,
            PickUpStep: self.create_pick_up,
            PlaceStep: self.create_placing,
            GiveStep: self.create_hand_over,
            CountObjectsStep: self.create_count,
            SayStep: self.create_saying,
        }

    @property
    def arm(self) -> Arm:
        """
        The arm the robot picks up with.
        """
        return self.robot.all_arms[0]

    @property
    def held_object(self) -> IsGraspable | None:
        """
        The object the robot holds in the world, None if its hand is empty.
        """
        held_bodies = self.arm.end_effector.held_bodies
        return next(
            (item for item in self.named_world.item_nodes if item.root in held_bodies),
            None,
        )

    def is_supported(self, *, step: PlanStep) -> bool:
        """
        :return: Whether the robot can carry out this kind of step, which for a person
            means the operator.
        """
        if isinstance(step, (NavigateToPersonStep, GiveStep)):
            return step.person == PersonName.OPERATOR
        return type(step) in self.action_creators

    def find_unsupported_steps(self, *, command: CommandPlan) -> list[PlanStep]:
        """:return: The steps of the command the robot cannot carry out."""
        return [step for step in command.steps if not self.is_supported(step=step)]

    def find_refusal(self, *, step: PlanStep) -> SayToken | None:
        """
        :return: What to say instead of the step, None if nothing speaks against it.
        """
        match step:
            case FindObjectStep() | PickUpStep() if (
                self.choose_object(step=step) is None
            ):
                return SayToken.NOT_FOUND
            case GiveStep() if self.held_object is None:
                return SayToken.CANNOT_DO
            case PlaceStep() if self.choose_placing_pose(step=step) is None:
                return SayToken.CANNOT_DO
            case _:
                return None

    def choose_object(self, *, step: FindObjectStep | PickUpStep) -> IsGraspable | None:
        """:return: The object at the robot's place the step is about, None if none."""
        matches = self.named_world.find_objects(
            words=step.item_name,
            location_identifier=self.location_identifier,
            superlative=step.superlative if isinstance(step, FindObjectStep) else None,
        )
        if isinstance(step, PickUpStep) and self.found_object in matches:
            return self.found_object
        return matches[0] if matches else None

    def create_actions(
        self, *, step: PlanStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """:return: The actions that carry out the step, in order."""
        return self.action_creators[type(step)](step=step, context=context)

    # %% driving

    def create_drive_to_location(
        self, *, step: NavigateToLocationStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """:return: The drive to the free place closest to the middle, facing it."""
        location = self.named_world.locations_by_identifier[step.location]
        floor = self.named_world.get_floor(identifier=step.location)
        target = (floor if isinstance(location, Room) else location).root
        middle = (
            target.collision.as_bounding_box_collection_in_frame(context.world.root)
            .bounding_box()
            .center
        )
        standing_point = self.find_standing_point(
            floor=floor,
            close_to=Point2(x=middle.x, y=middle.y, reference_frame=context.world.root),
        )
        return self.create_drive(
            goal=Pose2D(
                standing_point,
                yaw=numpy.arctan2(
                    float(middle.y - standing_point.y),
                    float(middle.x - standing_point.x),
                ),
            ),
            goal_location_identifier=step.location,
        )

    def create_drive_to_operator(
        self, *, step: NavigateToPersonStep | GiveStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """:return: The drive to the front of the operator, facing them."""
        in_front_of_operator = (
            self.operator.root.global_pose.homogeneous_matrix
            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                x=self.operator_distance, yaw=numpy.pi
            )
        )
        return self.create_drive(
            goal=Pose2D.from_pose(in_front_of_operator.pose),
            goal_location_identifier=self.named_world.find_room_identifier(
                item=self.operator
            ),
        )

    def create_drive(
        self, *, goal: Pose2D, goal_location_identifier: str
    ) -> list[StatechartNode]:
        """:return: The drive there around the furniture, with the arm held close."""
        start = Pose2D(
            self.find_standing_point(
                floor=self.named_world.get_floor(identifier=self.location_identifier),
                close_to=Point2.from_pose(self.robot.root.global_pose),
            ),
            yaw=float(self.robot.root.global_pose.yaw),
        )
        self.location_identifier = goal_location_identifier
        return [
            ParkArmsAction(arms=self.robot.all_arms),
            NavigateAction(planar_goal_pose=start),
            PathPlanningNavigateAction(
                start=start,
                planar_goal_pose=goal,
                obstacle_clearance=self.driving_clearance,
            ),
        ]

    def find_standing_point(self, *, floor: Floor, close_to: Point2) -> Point2:
        """:return: The point of the free floor closest to the given one."""
        free_space = floor.navigable_space(
            robot=self.robot, margin=self.standing_clearance
        )
        world = floor.root._world
        return world.transform(
            free_space.nearest_free_point(point=close_to), world.root
        )

    # %% looking

    def create_search(
        self, *, step: FindObjectStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """:return: The search of the place or room the object is in."""
        named_world = self.named_world
        item = self.choose_object(step=step)
        if step.superlative is not None:
            self.result = named_world.item_nodes[item].label
        self.found_object = item
        location = named_world.locations_by_identifier[self.location_identifier]
        place_identifier = named_world.item_nodes[item].place_identifier
        self.location_identifier = place_identifier
        park = ParkArmsAction(arms=self.robot.all_arms)
        if isinstance(location, Room):
            return [
                park,
                SearchRoomAction(
                    object_type=type(item),
                    room=location,
                    detects_only_in_room=True,
                    obstacle_clearance=self.driving_clearance,
                ),
            ]
        return [
            park,
            SearchSurfaceAction(
                object_type=type(item),
                surface=find_supporting_surface(location=location),
                floors=[self.named_world.get_floor(identifier=place_identifier)],
                obstacle_clearance=self.driving_clearance,
            ),
        ]

    def create_count(
        self, *, step: CountObjectsStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        Keep how many objects are at the place as the result.

        :return: An action that only parks the arm.
        """
        items = self.named_world.find_objects(
            words=step.item_name, location_identifier=self.location_identifier
        )
        self.result = str(len(items))
        return [ParkArmsAction(arms=self.robot.all_arms)]

    # %% handling objects

    def create_pick_up(
        self, *, step: PickUpStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """:return: The pick-up from where the object can be reached."""
        return [
            MoveAndPickUpAction.from_graspable_by_closest_grasps(
                graspable=self.choose_object(step=step),
                arm=self.arm,
                context=context,
                free_floor_clearance=self.reaching_clearance,
            ),
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    def create_placing(
        self, *, step: PlaceStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """:return: The placing at the chosen pose."""
        self.location_identifier = step.location
        goal_pose = self.choose_placing_pose(step=step)
        standing_position = variable(
            Pose2D,
            domain=NavigableLocation(
                location=ReachabilityLocation(
                    target_pose=goal_pose, arm=self.arm, context=context
                ),
                context=context,
                floors=context.world.get_semantic_annotations_by_type(Floor),
                obstacle_clearance=self.reaching_clearance,
            ),
        )
        return [
            a(MoveAndPlaceAction)(
                carry=a(CarryAction)(
                    navigate=a(NavigateAction)(planar_goal_pose=standing_position),
                    holding_arms=[self.arm],
                ),
                face_and_look_at=a(FaceAndLookAtAction)(
                    face_at=a(FaceAtAction)(look_target=goal_pose),
                    look_at=a(LookAtAction)(look_target=goal_pose),
                ),
                place=a(PlaceAction)(
                    arm=self.arm, graspable=self.held_object, goal_pose=goal_pose
                ),
            ),
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    def find_free_spot(
        self,
        *,
        surface: HasSupportingSurface,
        placed_object: IsGraspable,
        margin: float = 0.04,
        spacing: float = 0.02,
        rim_height: float = 0.02,
    ) -> Point3 | None:
        """
        :return: Where the origin of the object is when it stands on the spot closest to
            the robot that is clear of the edge and of everything reaching above the
            surface by more than the rim height, None if there is no such spot.
        """
        world = surface.root._world
        if surface.supporting_surface is None:
            with world.modify_world():
                surface.calculate_supporting_surface()
        mesh = placed_object.root.combined_mesh
        radius = mesh.extents[:2].max() / 2 + margin
        top = surface.supporting_surface.area.as_bounding_box_collection_in_frame(
            world.root
        ).bounding_box()
        ignored_bodies = {*placed_object.bodies, surface.root, *self.robot.bodies}
        obstacles = [
            box
            for box in (
                body.collision.as_bounding_box_collection_in_frame(
                    world.root
                ).bounding_box()
                for body in world.bodies_with_collision
                if body not in ignored_bodies
            )
            if top.max_z + rim_height < box.max_z
            and box.min_z < top.max_z + mesh.extents[2]
        ]
        spots = [
            numpy.array([x, y])
            for x in numpy.arange(top.min_x + radius, top.max_x - radius, spacing)
            for y in numpy.arange(top.min_y + radius, top.max_y - radius, spacing)
            if not any(
                box.min_x - radius <= x <= box.max_x + radius
                and box.min_y - radius <= y <= box.max_y + radius
                for box in obstacles
            )
        ]
        robot_position = self.robot.root.global_pose.position.to_np()[:2]
        if not spots:
            return None
        x, y = min(spots, key=lambda spot: numpy.linalg.norm(spot - robot_position))
        return Point3(
            x=float(x),
            y=float(y),
            z=float(top.max_z - mesh.bounds[0][2]),
            reference_frame=world.root,
        )

    def choose_placing_pose(self, *, step: PlaceStep) -> Pose | None:
        """
        :return: The free spot closest to the robot on the place or on open furniture of
            the room, None if there is none or the hand is empty.
        """
        placed_object = self.held_object
        if placed_object is None:
            return None
        robot_position = self.robot.root.global_pose.position
        for surface in self.find_surfaces(identifier=step.location):
            spot = self.find_free_spot(surface=surface, placed_object=placed_object)
            if spot is not None:
                return self.turn_to_approach(
                    position=spot,
                    placed_object=placed_object,
                    heading=numpy.arctan2(
                        float(spot.y - robot_position.y),
                        float(spot.x - robot_position.x),
                    ),
                )
        return None

    def create_hand_over(
        self, *, step: GiveStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :return: The drive to the operator, letting go of the object in front of them,
            and saying so.

        .. warning:: The robot does not feel whether the operator took hold of it.
        """
        given_object = self.held_object
        label = self.named_world.item_nodes[given_object].label
        return [
            *self.create_drive_to_operator(step=step, context=context),
            PlaceAction(
                arm=self.arm,
                graspable=given_object,
                goal_pose=self.choose_hand_over_pose(),
            ),
            Say(text=f"Here is the {label}.", speaker=self.speaker),
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    def choose_hand_over_pose(self) -> Pose:
        """
        :return: Where the robot holds what it gives, in front of the operator.
        """
        operator_pose = self.operator.root.global_pose
        hands = (
            operator_pose.homogeneous_matrix
            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                x=self.hand_over_distance, z=self.hand_over_height
            )
        ).position
        return self.turn_to_approach(
            position=Point3(
                x=hands.x,
                y=hands.y,
                z=hands.z,
                reference_frame=self.operator.root._world.root,
            ),
            placed_object=self.held_object,
            heading=float(operator_pose.yaw) + numpy.pi,
        )

    def find_surfaces(self, *, identifier: str) -> list[HasSupportingSurface]:
        """:return: The surface of the place, or of the open furniture in the room."""
        locations_by_identifier = self.named_world.locations_by_identifier
        location = locations_by_identifier[identifier]
        locations = (
            [
                locations_by_identifier[place.identifier]
                for place in self.named_world.find_places(identifier=identifier)
                if place.has_open_surface
            ]
            if isinstance(location, Room)
            else [location]
        )
        surfaces = (find_supporting_surface(location=item) for item in locations)
        return [surface for surface in surfaces if surface is not None]

    def turn_to_approach(
        self, *, position: Point3, placed_object: IsGraspable, heading: float
    ) -> Pose:
        """:return: The upright pose, turned so the gripper points along the heading."""
        object_V_approach = placed_object.root._world.transform(
            self.arm.end_effector.approach_axis, placed_object.root
        ).to_np()[:2]
        if numpy.linalg.norm(object_V_approach) < 0.5:
            yaw = float(placed_object.root.global_pose.yaw)
        else:
            yaw = heading - numpy.arctan2(object_V_approach[1], object_V_approach[0])
        return Pose.from_xyz_rpy(
            x=float(position.x),
            y=float(position.y),
            z=float(position.z),
            yaw=yaw,
            reference_frame=position.reference_frame,
        )

    # %% speaking

    def create_saying(
        self, *, step: SayStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """:return: The sentence of the step."""
        return [
            Say(
                text=create_sentence(text=step.text, result=self.result),
                speaker=self.speaker,
            )
        ]


# %% demonstration
@dataclass(kw_only=True)
class GpsrDemonstration(RobotDemonstration):
    """
    The HSR carries out the instructions of an operator.
    """

    scene: GpsrScene
    """
    The home the robot is in.
    """

    plan_model: InstructionPlanner
    """
    Writes the plan for an instruction.
    """

    written_instructions: list[str] | None = None
    """
    What the operator asks for, None to listen with the recognizer instead.
    """

    recognizer: SpeechRecognizer | None = None
    """
    Hears the operator when there are no :attr:`written_instructions`.
    """

    mapper_type: type[StepMapper] = StepMapper
    """
    Turns the steps of the plans into actions.
    """

    question: str = "What can I do for you?"
    """
    What the robot asks the operator before it listens.
    """

    listening_timeout: float = 60.0
    """
    Seconds of silence after which the demonstration ends.
    """

    speaker: Speaker | None = None
    """
    Speaks the sentences of the robot, None to only log them.
    """

    collision_avoidance: bool = True
    """
    Whether the motions of the robot keep clear of the furniture.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot of the demonstration.
    """

    ros_node_name: str = "gpsr_demo"
    """
    The name of the ROS node of this demonstration.
    """

    # %% scene

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=self.scene.world_source)

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            odometry_T_robot_start=self.scene.robot_start,
        )

    @called_positionally
    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(Human))

    @called_positionally
    def populate_scene(self, world: World) -> None:
        """
        Adds the objects of the scene and the operator.
        """
        self.scene.populate(world=world)

    @called_positionally
    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        return [
            RobotAccess(robot=robot),
            PlanRewriting(
                transformations=[
                    GetReadyToDriveToPickUp(),
                    LiftHandAboveSupportBeforePickUp(),
                ]
            ),
        ]

    def acquire_world(self) -> World:
        """
        Differs from :meth:`RobotDemonstration.acquire_world` in letting the robot be
        close to the floors it stands on, and its wrists to the objects its hands grasp.
        """
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        floor.root
                        for floor in world.get_semantic_annotations_by_type(Floor)
                    ],
                )
            )
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=[
                        arm.end_effector.root.parent_connection.parent
                        for arm in robot.all_arms
                    ],
                    body_group_b=[
                        graspable.root
                        for graspable in world.get_semantic_annotations_by_type(
                            IsGraspable
                        )
                    ],
                )
            )
        return world

    # %% instructions

    @called_positionally
    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        :return: An empty statechart, since each step of a plan gets a statechart of its
            own in :meth:`perform_step`.
        """
        return Statechart(context=context)

    @called_positionally
    def perform_plan(self, world: World) -> None:
        """
        Drive to the operator, then carry out the instructions the operator gives, one
        after the other.
        """
        mapper = self.create_mapper(world=world)
        self.perform_step(
            step=NavigateToPersonStep(person=PersonName.OPERATOR),
            mapper=mapper,
            world=world,
        )
        for instruction in self.receive_instructions(mapper=mapper, world=world):
            self.perform_instruction(instruction=instruction, world=world)

    def create_mapper(self, *, world: World) -> StepMapper:
        """:return: The mapper of steps to actions for the world as it is now."""
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        [operator] = world.get_semantic_annotations_by_type(Human)
        named_world = NamedWorld.from_world(
            world=world, world_identifier=self.ros_node_name
        )
        return self.mapper_type(
            named_world=named_world,
            robot=robot,
            operator=operator,
            location_identifier=named_world.snapshot.robot_location,
            speaker=self.speaker,
        )

    def receive_instructions(
        self, *, mapper: StepMapper, world: World
    ) -> Iterator[str]:
        """
        Give the next instruction once the robot is done with the one before.

        By voice, the robot asks, and the microphone is closed again while it acts, so
        it never hears itself.

        :return: What the operator asks for, until the operator has nothing more.
        """
        if self.recognizer is None:
            yield from self.written_instructions
            return
        self.recognizer.transcriber.hotwords = mapper.named_world.vocabulary
        while True:
            self.perform_step(
                step=SayStep(text=self.question), mapper=mapper, world=world
            )
            with closing(
                self.recognizer.hear_utterances_until_quiet(
                    timeout=self.listening_timeout
                )
            ) as transcripts:
                instruction = next(
                    (heard.text for heard in transcripts if heard.text), None
                )
            if instruction is None:
                return
            yield instruction

    def perform_instruction(self, *, instruction: str, world: World) -> None:
        """
        Have the plan model plan the instruction in the world as it is now, and carry
        out each of its commands.
        """
        logger.info("Instruction: %s", instruction)
        mapper = self.create_mapper(world=world)
        conversation = self.plan_model.plan_instruction(
            instruction=instruction, snapshot=mapper.named_world.snapshot
        )
        if isinstance(conversation, PlanLanguageError):
            logger.warning("The plan model wrote no plan: %s", conversation)
            self.refuse(reason=SayToken.CANNOT_DO, mapper=mapper, world=world)
            return
        plan = conversation.plan_turn.plan
        logger.info("Plan:\n%s", plan.to_python_text())
        for command in plan.commands:
            self.perform_command(command=command, mapper=mapper, world=world)

    def perform_command(
        self, *, command: CommandPlan, mapper: StepMapper, world: World
    ) -> None:
        """
        Carry out the plan of one command.

        If the robot cannot carry out all of its steps it starts none, and if a step
        cannot be carried out it leaves out the rest. Either way it tells the operator.
        """
        unsupported_steps = mapper.find_unsupported_steps(command=command)
        if unsupported_steps:
            logger.warning(
                "No action for: %s",
                ", ".join(step.render_call() for step in unsupported_steps),
            )
            self.refuse(reason=SayToken.CANNOT_DO, mapper=mapper, world=world)
            return
        for step in command.steps:
            mapper.named_world = NamedWorld.from_world(
                world=world, world_identifier=self.ros_node_name
            )
            refusal = mapper.find_refusal(step=step)
            if refusal is None and not self.perform_step(
                step=step, mapper=mapper, world=world
            ):
                refusal = SayToken.CANNOT_DO
            if refusal is not None:
                logger.warning("Gave up at: %s", step.render_call())
                self.refuse(reason=refusal, mapper=mapper, world=world)
                return

    def refuse(self, *, reason: SayToken, mapper: StepMapper, world: World) -> None:
        """
        Tell the operator what the robot cannot do, where it is.
        """
        self.perform_step(step=SayStep(text=reason), mapper=mapper, world=world)

    def perform_step(self, *, step: PlanStep, mapper: StepMapper, world: World) -> bool:
        """
        Carry out one step in a statechart of its own, made for the world as it is now.

        :return: Whether the step succeeded.
        """
        logger.info("Step: %s", step.render_call())

        def build_step(context: StatechartContext) -> Statechart:
            """:return: The actions of the step, one after the other."""
            statechart = Statechart(context=context)
            statechart.add_node(
                node=Sequence(nodes=mapper.create_actions(step=step, context=context))
            )
            return statechart

        executor = self.create_executor(world)
        executor.compile(statechart=build_step(executor.context))
        outcome = executor.attempt()
        executor.close()
        if not outcome.succeeded:
            logger.warning("The step failed: %s", outcome.failure)
        return outcome.succeeded


# %% command line
def create_argument_parser(*, description: str) -> ArgumentParser:
    """
    :param description: What the demonstration does.
    :return: A parser of the options every GPSR demonstration has.
    """
    parser = ArgumentParser(description=description)
    parser.add_argument(
        "--scene",
        type=SceneName,
        choices=list(SceneName),
        default=SceneName.KITCHEN,
        help="where the operator and the objects are",
    )
    parser.add_argument(
        "--instruction",
        action="append",
        help="an instruction, can be given several times, heard from the microphone "
        "if left out",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="the GGUF file of the plan model, downloaded if left out",
    )
    return parser


def load_plan_model(*, model_path: Path | None) -> PlanModel:
    """
    :param model_path: The GGUF file of the model, None to download it.
    :return: The model that writes the plans.
    """
    return PlanModel(
        model_path=model_path
        or Path(
            hf_hub_download(
                repo_id="wijan/better-plan-v2", filename="plan_model_q4_k_m.gguf"
            )
        )
    )


def main() -> None:
    """
    Run the demonstration in simulation as the command line asks.
    """
    logging.getLogger().setLevel(logging.INFO)
    parser = create_argument_parser(
        description="The simulated HSR carries out spoken instructions."
    )
    parser.add_argument(
        "--speak", action=BooleanOptionalAction, help="speak on the loudspeaker"
    )
    arguments = parser.parse_args()
    GpsrDemonstration(
        scene=arguments.scene.create_scene(),
        plan_model=load_plan_model(model_path=arguments.model),
        written_instructions=arguments.instruction,
        recognizer=None if arguments.instruction else SpeechRecognizer(),
        speaker=Speaker() if arguments.speak else None,
    ).run()


if __name__ == "__main__":
    main()
