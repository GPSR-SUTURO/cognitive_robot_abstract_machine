"""
Turns the steps of a plan of cramspeech's plan model into coraplex actions.
"""

from __future__ import annotations

# %% import
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import cached_property
from itertools import groupby

import numpy
from coraplex.locations.locations import NavigableLocation, ReachabilityLocation
from coraplex.robot_plans.actions.base import Action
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
    GetReadyToDriveAction,
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.actions.core.speech import TalkAction
from coraplex.robot_plans.task_definitions import Command, Step
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramspeech.inference.world_reader import ReadWorld, WorldGraphReader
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
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.verbalization.morphology import singular
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point2,
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.reasoning.queries import (
    sort_annotations_by_volume,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasCounterTop,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Floor,
    Human,
    Room,
)
from semantic_digital_twin.world import World
from typing_extensions import Callable


# %% the surfaces of the furniture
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


# %% what the robot says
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


# %% what the names in a plan stand for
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

    def get_room(self, *, identifier: str) -> Room:
        """:return: The room the identifier names or the place lies in."""
        place = self.snapshot.world_graph.places_by_identifier.get(identifier)
        room_identifier = identifier if place is None else place.room_identifier
        return self.locations_by_identifier[room_identifier]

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


# %% turning plan steps into actions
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
    The room or place the last step was about.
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

    hand_over_height: float = 0.75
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

    gave_up: bool = False
    """
    Whether the robot leaves out the rest of the command.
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

    def find_locations(self, *, command: CommandPlan) -> list[str]:
        """:return: The room or place each step of the command is carried out at."""
        location = self.location_identifier
        locations = []
        for step in command.steps:
            match step:
                case NavigateToLocationStep() | PlaceStep():
                    location = step.location
                case NavigateToPersonStep() | GiveStep():
                    location = self.named_world.find_room_identifier(item=self.operator)
            locations.append(location)
        return locations

    def split_by_room(self, *, command: CommandPlan, instruction: str) -> Command:
        """
        :return: The command, split into the stays in rooms it takes the robot.
        """
        rooms = [
            type(self.named_world.get_room(identifier=location))
            for location in self.find_locations(command=command)
        ]
        stays = [
            StayInRoom(
                rooms={room},
                plan_steps=[step for _, step in steps_in_room],
                mapper=self,
            )
            for room, steps_in_room in groupby(
                zip(rooms, command.steps), key=lambda step_in_room: step_in_room[0]
            )
        ]
        return Command(instruction=instruction, steps=stays)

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
        floor = self.named_world.get_room(identifier=step.location).floor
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
        """
        :return: The drive there around the furniture, with the arm held close and low.
        """
        start = Pose2D(
            self.find_standing_point(
                floor=self.named_world.get_room(
                    identifier=self.named_world.snapshot.robot_location
                ).floor,
                close_to=Point2.from_pose(self.robot.root.global_pose),
            ),
            yaw=float(self.robot.root.global_pose.yaw),
        )
        self.location_identifier = goal_location_identifier
        return [
            GetReadyToDriveAction(),
            ParkArmsAction(arms=self.robot.all_arms),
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
                floors=[self.named_world.get_room(identifier=place_identifier).floor],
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
        """
        :return: The placing at the chosen pose, driving there with the arm parked rather
            than holding the object upright.
        """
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
                    holding_arms=[],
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
            TalkAction(sentence=f"Here is the {label}."),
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
            TalkAction(sentence=create_sentence(text=step.text, result=self.result))
        ]


# %% ordering the steps by room
@dataclass(kw_only=True, eq=False)
class StayInRoom(Step):
    """
    Consecutive steps of one command that the robot carries out in the same room.
    """

    actions: list[Action] = field(default_factory=list)
    """
    Empty, since :attr:`mapper` creates the actions once the robot gets to them.
    """

    plan_steps: list[PlanStep]
    """
    The steps in the order the robot carries them out.
    """

    mapper: StepMapper
    """
    Turns the steps of the command into actions.
    """
